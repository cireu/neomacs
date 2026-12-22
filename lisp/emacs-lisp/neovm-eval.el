;;; neovm-eval.el --- 自举字节码 Elisp 求值器（单循环扁平 VM 与 1-Shot 续体支持） -*- lexical-binding: t; -*-

;;; Commentary:
;;
;; 本文件为 Neomacs Phase 3 的自举字节码求值器，编译为 `neovm-eval.elc` 并随
;; `loadup.el` 预载进 `neomacs.pdump`。
;;
;; 核心设计：
;; 1. 使用真实 GNU 解释型闭包（`make-interpreted-closure` / `neovm--closure-parts`），
;;    与原生字节码、`closurep`、`functionp`、`advice` 及 C 回调 100% 互通；
;; 2. 所有动态绑定（动态作用域 `let`/`let*`/形参以及词法作用域下的 `special-variable-p`
;;    与局部 `defvar` 变量）均通过浅绑定原语 `neovm--with-specbinds` 落入原生 `specpdl`，
;;    与 buffer-local、C forwarder、`variable-watcher` 以及 1-shot 续体
;;    `swap_out`/`swap_in` 无缝协作；
;; 3. 尾位置（`progn`/`if`/`cond`/`and`/`or`/宏展开）通过显式 `while` 循环原地迭代，
;;    嵌套调用与未编译闭包均运行在单一迭代字节码 VM 帧栈上，零 Rust 原生栈增长，
;;    使未编译 `(lambda ...)` 与 `eval` 可直接参与 `neovm-call-with-prompt` /
;;    `neovm-suspend-to-prompt` / `neovm-call-in-continuation`。

;;; Code:

(declare-function neovm--closure-parts "neovm-eval" (object))
(declare-function neovm--with-specbinds "neovm-eval" (bindings thunk))

;;; 词法环境辅助（对齐 GNU `internal-interpreter-environment` 约定）

(defun neovm--lexenv-lookup (sym env)
  "在词法环境 ENV 中查找符号 SYM 的绑定单元 `(SYM . VAL)'。
若在命中词法绑定前遇到裸符号 SYM（局部 `defvar' 标记）或到达末尾，返回 nil。"
  (let ((cur env)
        (found nil))
    (while (consp cur)
      (let ((entry (car cur)))
        (cond
         ((eq entry sym)
          ;; 局部 defvar 声明：此符号在当前作用域强制走动态变量。
          (setq cur nil))
         ((and (consp entry) (eq (car entry) sym))
          (setq found entry
                cur nil))
         (t
          (setq cur (cdr cur))))))
    found))

(defun neovm--dynamic-var-p (sym env)
  "判断符号 SYM 在当前环境 ENV 下是否必须走 GNU 动态绑定（`specbind'）。"
  (or (null env)
      (special-variable-p sym)
      (and (memq sym env) t)))

(defun neovm--eval-var (sym env)
  "在环境 ENV 中读取变量 SYM 的值。"
  (cond
   ((or (eq sym nil) (eq sym t) (keywordp sym))
    sym)
   ((null env)
    (symbol-value sym))
   (t
    (let ((cell (neovm--lexenv-lookup sym env)))
      (if cell
          (cdr cell)
        (symbol-value sym))))))

;;; 闭包构造与函数体解析

(defun neovm--make-lambda (tail env)
  "依据 GNU Emacs 31 规则，从 `(ARGLIST . BODY)' 与环境 ENV 构造真实解释型闭包。"
  (unless (consp tail)
    (signal 'invalid-function (list (cons 'lambda tail))))
  (let ((arglist (car tail))
        (body (cdr tail))
        (doc nil)
        (iform nil))
    ;; 提取可选文档字符串（若整个函数体仅有一个字符串，则是返回值而非 docstring）。
    (when (and (consp body)
               (stringp (car body))
               (consp (cdr body)))
      (setq doc (car body)
            body (cdr body)))
    ;; 跳过前置 `(declare ...)' 并提取 `(interactive ...)'。
    (let ((scanning t))
      (while (and scanning (consp body) (consp (car body)))
        (let ((head (caar body)))
          (cond
           ((eq head 'declare)
            (setq body (cdr body)))
           ((and (eq head 'interactive) (null iform))
            (setq iform (car body)
                  body (cdr body)))
           (t
            (setq scanning nil))))))
    ;; 对齐 GNU src/eval.c:614-615：剥离 header 后空函数体必须补为 (nil)，
    ;; 否则 make-interpreted-closure 的 CHECK_CONS 会抛出 (wrong-type-argument consp nil)。
    (when (null body)
      (setq body (list nil)))
    (if (and env
             (boundp 'internal-make-interpreted-closure-function)
             internal-make-interpreted-closure-function)
        (funcall internal-make-interpreted-closure-function arglist body env doc iform)
      (make-interpreted-closure arglist body env doc iform))))

(defun neovm--strip-lambda-header (body)
  "跳过直接执行原始 `(lambda ...)' 列表体前的 docstring、`declare' 与 `interactive'。"
  (let ((cur body))
    (when (and (consp cur)
               (stringp (car cur))
               (consp (cdr cur)))
      (setq cur (cdr cur)))
    (let ((scanning t))
      (while (and scanning (consp cur) (consp (car cur)))
        (let ((head (caar cur)))
          (if (or (eq head 'declare) (eq head 'interactive))
              (setq cur (cdr cur))
            (setq scanning nil)))))
    cur))

;;; 原生条件栈辅助（对齐 GNU `condition-case' 与 `debug-on-error' 语义）

(defconst neovm--cc-caught-tag (make-symbol "neovm--cc-caught")
  "内部私有未驻留标记，用于区分被 `neovm--try-condition-case' 捕获的异常与普通返回值。")

(defconst neovm--try-condition-case
  ;; 参数签名 (TAG PATTERN CLAUSE-BODY THUNK)，词法形参掩码 #x0404 (4 必选参)。
  ;; 字节码对应原生 `Op::PushConditionCaseRaw'（opcode 49），将运行时动态 PATTERN 直接压入
  ;; 内核 `condition_stack'：
  ;;   0: stack-ref 2            ; 压入 PATTERN
  ;;   1: pushconditioncase -> 8 ; 弹出 PATTERN，注册原生 ConditionCase 帧
  ;;   4: stack-ref 0            ; 压入 THUNK
  ;;   5: call 0                 ; 调用 (funcall THUNK)
  ;;   6: pophandler             ; 正常返回时弹出帧
  ;;   7: return                 ; 返回 THUNK 的原始结果（热路径零分配）
  ;;   8: (handler)              ; 异常命中且内核已完成 debug 判定后退栈至此，栈顶为 ERR
  ;;      stack-ref 4            ; 压入 TAG
  ;;      stack-ref 3            ; 压入 CLAUSE-BODY
  ;;      stack-ref 2            ; 压入 ERR
  ;;      cons                   ; (CLAUSE-BODY . ERR)
  ;;      cons                   ; (TAG CLAUSE-BODY . ERR)
  ;;      return
  (make-byte-code
   #x0404
   (unibyte-string 2 49 8 0 0 32 48 135 4 3 2 66 66 135)
   []
   8)
  "通过原生 `pushconditioncase' 将动态条件 PATTERN 注册到内核异常栈执行 THUNK。")

;;; 核心求值器辅助函数

(defun neovm--eval-list (forms env)
  "按从左到右顺序在 ENV 中求值参数列表 FORMS，返回结果列表。"
  (let ((head nil)
        (tail nil)
        (cur forms))
    (while (consp cur)
      (let ((node (cons (neovm--eval (car cur) env) nil)))
        (if head
            (setcdr tail node)
          (setq head node))
        (setq tail node)
        (setq cur (cdr cur))))
    head))

(defun neovm--eval-progn (forms env)
  "在 ENV 中顺序求值 FORMS，返回最后一个表达式的值（空表返回 nil）。"
  (if (null forms)
      nil
    (let ((cur forms))
      (while (consp (cdr cur))
        (neovm--eval (car cur) env)
        (setq cur (cdr cur)))
      (neovm--eval (car cur) env))))

(defun neovm--eval-let (bindings body env)
  "在 ENV 中按 GNU 语义求值 `(let BINDINGS . BODY)'。
所有初始化表达式先在旧 ENV 中从左到右求值，再分别进入词法扩展环境与原生 `specbind'。"
  (let ((cur bindings)
        (new-env env)
        (dyn-binds nil))
    (while (consp cur)
      (let* ((spec (car cur))
             (var (if (consp spec) (car spec) spec))
             (val (if (and (consp spec) (consp (cdr spec)))
                      (neovm--eval (cadr spec) env)
                    nil)))
        (unless (symbolp var)
          (signal 'wrong-type-argument (list 'symbolp var)))
        (if (neovm--dynamic-var-p var env)
            (setq dyn-binds (cons (cons var val) dyn-binds))
          (setq new-env (cons (cons var val) new-env))))
      (setq cur (cdr cur)))
    (if dyn-binds
        (neovm--with-specbinds
         (nreverse dyn-binds)
         (lambda () (neovm--eval-progn body new-env)))
      (neovm--eval-progn body new-env))))

(defun neovm--eval-let* (bindings body env)
  "在 ENV 中按 GNU 语义求值 `(let* BINDINGS . BODY)'。
遇到动态绑定立即建立浅绑定帧，使前一项动态绑定对后续初始化表达式立即生效。"
  (let ((cur bindings)
        (cur-env env)
        (done nil)
        (result nil))
    (while (and (not done) (consp cur))
      (let* ((spec (car cur))
             (rest (cdr cur))
             (var (if (consp spec) (car spec) spec))
             (val (if (and (consp spec) (consp (cdr spec)))
                      (neovm--eval (cadr spec) cur-env)
                    nil)))
        (unless (symbolp var)
          (signal 'wrong-type-argument (list 'symbolp var)))
        (if (neovm--dynamic-var-p var cur-env)
            (progn
              (setq result
                    (neovm--with-specbinds
                     (list (cons var val))
                     (lambda () (neovm--eval-let* rest body cur-env))))
              (setq done t))
          (setq cur-env (cons (cons var val) cur-env)
                cur rest))))
    (if done
        result
      (neovm--eval-progn body cur-env))))

(defun neovm--eval-setq (tail env)
  "在 ENV 中求值 `(setq SYM VAL ...)'。"
  (let ((cur tail)
        (val nil))
    (while (consp cur)
      (let ((sym (car cur)))
        (unless (symbolp sym)
          (signal 'wrong-type-argument (list 'symbolp sym)))
        (unless (consp (cdr cur))
          (signal 'wrong-number-of-arguments (list 'setq (length tail))))
        (setq val (neovm--eval (cadr cur) env))
        (let ((cell (and env (neovm--lexenv-lookup sym env))))
          (if cell
              (setcdr cell val)
            (set sym val))))
      (setq cur (cddr cur)))
    val))

(defun neovm--eval-setq-default (tail env)
  "在 ENV 中求值 `(setq-default SYM VAL ...)'。"
  (let ((cur tail)
        (val nil))
    (while (consp cur)
      (let ((sym (car cur)))
        (unless (symbolp sym)
          (signal 'wrong-type-argument (list 'symbolp sym)))
        (setq val (neovm--eval (cadr cur) env))
        (set-default sym val))
      (setq cur (cddr cur)))
    val))

(defun neovm--eval-condition-case (tail env)
  "在 ENV 中按 GNU 语义求值 `(condition-case VAR BODYFORM . HANDLERS)'。
每个非 `:success' 子句经由原生 `pushconditioncase' 逐层注册（首子句最内层），
确保内核在退栈前以原始调用栈判定 `(debug ...)' 与 `debug-on-error'，
未匹配异常直接透传不截断栈帧，命中子句体在全部 handler 弹出后执行。"
  (let* ((var (car tail))
         (bodyform (cadr tail))
         (handlers (cddr tail))
         (success-body nil)
         (has-success nil)
         (thunk (lambda () (neovm--eval bodyform env))))
    ;; 顺序遍历 handlers：首个子句最先包裹 bodyform（位于最内层，最先匹配），
    ;; 后续子句逐层包在外侧；命中后返回私有标记对象，使全部外层 handler 正常弹出。
    (let ((cur handlers))
      (while (consp cur)
        (let ((clause (car cur)))
          (when (consp clause)
            (if (eq (car clause) :success)
                (unless has-success
                  (setq has-success t
                        success-body (cdr clause)))
              (let ((pat (car clause))
                    (hbody (cdr clause))
                    (inner thunk))
                (setq thunk
                      (lambda ()
                        (funcall neovm--try-condition-case
                                 neovm--cc-caught-tag pat hbody inner)))))))
        (setq cur (cdr cur))))
    (let ((res (funcall thunk)))
      (if (and (consp res) (eq (car res) neovm--cc-caught-tag))
          (let ((matched-body (cadr res))
                (caught-err (cddr res)))
            (if var
                (if (neovm--dynamic-var-p var env)
                    (neovm--with-specbinds
                     (list (cons var caught-err))
                     (lambda () (neovm--eval-progn matched-body env)))
                  (neovm--eval-progn matched-body (cons (cons var caught-err) env)))
              (neovm--eval-progn matched-body env)))
        (if has-success
            (if var
                (if (neovm--dynamic-var-p var env)
                    (neovm--with-specbinds
                     (list (cons var res))
                     (lambda () (neovm--eval-progn success-body env)))
                  (neovm--eval-progn success-body (cons (cons var res) env)))
              (neovm--eval-progn success-body env))
          res)))))

;;; 解释型闭包形参绑定与调用（VM 扁平化入口 `neovm--apply-interpreted'）

(defun neovm--apply-interpreted (func args)
  "在自举字节码求值器内应用解释型函数 FUNC（真实 Closure、lambda 列表或符号）到参数列表 ARGS。
此函数自身经字节码编译，可被 `Vm' 平铺进单层迭代帧栈，使未编译函数零 Rust 栈运行并支持 1-shot 挂起。"
  (let ((orig func)
        (resolved func)
        (hops 0))
    ;; 沿符号函数链解析真实目标（支持 autoload）。
    (while (and (symbolp resolved) (< hops 16))
      (let ((def (symbol-function resolved)))
        (when (null def)
          (signal 'void-function (list resolved)))
        (when (and (consp def) (eq (car def) 'autoload))
          (autoload-do-load def resolved)
          (setq def (symbol-function resolved)))
        (setq resolved def
              hops (1+ hops))))
    (let ((parts (neovm--closure-parts resolved)))
      (if (null parts)
          ;; 已解析为字节码或原生 subr：直接通过 `apply'（由 VM 扁平转发）调用。
          (apply resolved args)
        (let* ((arglist (car parts))
               (raw-body (cadr parts))
               (base-env (nth 2 parts))
               (body (if (consp resolved)
                         (neovm--strip-lambda-header raw-body)
                       raw-body))
               (call-env base-env)
               (dyn-binds nil)
               (p arglist)
               (a args)
               (mode 'req)
               (arg-count (length args)))
          ;; 按 GNU 形参规则绑定必选、`&optional' 与 `&rest' 参数。
          (while (consp p)
            (let ((param (car p)))
              (cond
               ((eq param '&optional)
                (setq mode 'opt
                      p (cdr p)))
               ((eq param '&rest)
                (setq p (cdr p))
                (unless (and (consp p) (symbolp (car p)))
                  (signal 'invalid-function (list orig)))
                (let ((rvar (car p)))
                  (if (neovm--dynamic-var-p rvar call-env)
                      (setq dyn-binds (cons (cons rvar a) dyn-binds))
                    (setq call-env (cons (cons rvar a) call-env)))
                  (setq a nil
                        p (cdr p))))
               (t
                (unless (symbolp param)
                  (signal 'invalid-function (list orig)))
                (let ((val nil))
                  (if (consp a)
                      (setq val (car a)
                            a (cdr a))
                    (if (eq mode 'req)
                        (signal 'wrong-number-of-arguments (list orig arg-count))
                      (setq val nil)))
                  (if (neovm--dynamic-var-p param call-env)
                      (setq dyn-binds (cons (cons param val) dyn-binds))
                    (setq call-env (cons (cons param val) call-env)))
                  (setq p (cdr p)))))))
          (when (consp a)
            (signal 'wrong-number-of-arguments (list orig arg-count)))
          (if dyn-binds
              (neovm--with-specbinds
               (nreverse dyn-binds)
               (lambda () (neovm--eval-progn body call-env)))
            (neovm--eval-progn body call-env)))))))

;;; 主求值循环（尾位置原地迭代，无额外栈帧消耗）

(defun neovm--eval (form env)
  "在环境 ENV 下求值表达式 FORM。
尾位置分支（`if'、`progn'、`cond'、`and'、`or'、宏展开）原地更新 FORM 迭代执行。"
  (let ((done nil)
        (result nil))
    (while (not done)
      (cond
       ;; 1. 符号查值
       ((symbolp form)
        (setq result (neovm--eval-var form env)
              done t))
       ;; 2. 自求值原子（整数、浮点、字符串、向量、字节码、闭包等）
       ((not (consp form))
        (setq result form
              done t))
       ;; 3. 列表表单：特殊表单 / 宏展开 / 函数调用
       (t
        (let ((head (car form))
              (tail (cdr form)))
          (cond
           ((eq head 'quote)
            (setq result (car tail)
                  done t))

           ((eq head 'function)
            (let ((arg (car tail)))
              (setq result
                    (if (and (consp arg) (eq (car arg) 'lambda))
                        (neovm--make-lambda (cdr arg) env)
                      arg)
                    done t)))

           ((eq head 'lambda)
            (setq result (neovm--make-lambda tail env)
                  done t))

           ((eq head 'if)
            (if (neovm--eval (car tail) env)
                (setq form (cadr tail))
              (let ((else-forms (cddr tail)))
                (if (null else-forms)
                    (setq result nil done t)
                  (while (consp (cdr else-forms))
                    (neovm--eval (car else-forms) env)
                    (setq else-forms (cdr else-forms)))
                  (setq form (car else-forms))))))

           ((eq head 'progn)
            (if (null tail)
                (setq result nil done t)
              (let ((cur tail))
                (while (consp (cdr cur))
                  (neovm--eval (car cur) env)
                  (setq cur (cdr cur)))
                (setq form (car cur)))))

           ((eq head 'prog1)
            (let ((first-val (neovm--eval (car tail) env)))
              (neovm--eval-progn (cdr tail) env)
              (setq result first-val
                    done t)))

           ((eq head 'prog2)
            (neovm--eval (car tail) env)
            (let ((second-val (neovm--eval (cadr tail) env)))
              (neovm--eval-progn (cddr tail) env)
              (setq result second-val
                    done t)))

           ((eq head 'and)
            (if (null tail)
                (setq result t done t)
              (let ((cur tail)
                    (failed nil))
                (while (and (consp (cdr cur)) (not failed))
                  (unless (neovm--eval (car cur) env)
                    (setq failed t))
                  (setq cur (cdr cur)))
                (if failed
                    (setq result nil done t)
                  (setq form (car cur))))))

           ((eq head 'or)
            (if (null tail)
                (setq result nil done t)
              (let ((cur tail)
                    (hit nil))
                (while (and (consp (cdr cur)) (not hit))
                  (let ((v (neovm--eval (car cur) env)))
                    (when v
                      (setq hit t result v)))
                  (setq cur (cdr cur)))
                (if hit
                    (setq done t)
                  (setq form (car cur))))))

           ((eq head 'cond)
            (let ((cur tail)
                  (matched nil))
              (while (and (consp cur) (not matched))
                (let* ((clause (car cur))
                       (test-val (neovm--eval (car clause) env)))
                  (when test-val
                    (setq matched t)
                    (let ((body (cdr clause)))
                      (if (null body)
                          (setq result test-val done t)
                        (while (consp (cdr body))
                          (neovm--eval (car body) env)
                          (setq body (cdr body)))
                        (setq form (car body))))))
                (setq cur (cdr cur)))
              (unless matched
                (setq result nil done t))))

           ((eq head 'while)
            (let ((cond-form (car tail))
                  (body (cdr tail)))
              (while (neovm--eval cond-form env)
                (neovm--eval-progn body env))
              (setq result nil
                    done t)))

           ((eq head 'let)
            (setq result (neovm--eval-let (car tail) (cdr tail) env)
                  done t))

           ((eq head 'let*)
            (setq result (neovm--eval-let* (car tail) (cdr tail) env)
                  done t))

           ((eq head 'setq)
            (setq result (neovm--eval-setq tail env)
                  done t))

           ((eq head 'setq-default)
            (setq result (neovm--eval-setq-default tail env)
                  done t))

           ((eq head 'catch)
            (let ((tag-val (neovm--eval (car tail) env)))
              (setq result (catch tag-val (neovm--eval-progn (cdr tail) env))
                    done t)))

           ((eq head 'unwind-protect)
            (let ((bodyform (car tail))
                  (cleanups (cdr tail)))
              (setq result
                    (unwind-protect
                        (neovm--eval bodyform env)
                      (neovm--eval-progn cleanups env))
                    done t)))

           ((eq head 'condition-case)
            (setq result (neovm--eval-condition-case tail env)
                  done t))

           ((eq head 'save-excursion)
            (setq result (save-excursion (neovm--eval-progn tail env))
                  done t))

           ((eq head 'save-current-buffer)
            (setq result (save-current-buffer (neovm--eval-progn tail env))
                  done t))

           ((eq head 'save-restriction)
            (setq result (save-restriction (neovm--eval-progn tail env))
                  done t))

           ((eq head 'defvar)
            (let ((sym (car tail)))
              (unless (symbolp sym)
                (signal 'wrong-type-argument (list 'symbolp sym)))
              (if (null (cdr tail))
                  (internal--define-uninitialized-variable sym)
                (when (cdddr tail)
                  (error "Too many arguments"))
                ;; 对齐 GNU src/eval.c:919-943：穿透 specpdl 检查顶层绑定而非 default-boundp，
                ;; 并先声明 special 与 docstring，顶层未绑定时再求值并写入顶层默认槽。
                (let ((init-form (cadr tail))
                      (doc (nth 2 tail))
                      (toplevel-bound
                       (condition-case nil
                           (progn (default-toplevel-value sym) t)
                         (void-variable nil))))
                  (if doc
                      (internal--define-uninitialized-variable sym doc)
                    (internal--define-uninitialized-variable sym))
                  (unless toplevel-bound
                    (set-default-toplevel-value sym (neovm--eval init-form env)))))
              (setq result sym
                    done t)))

           ((eq head 'defconst)
            (let ((sym (car tail))
                  (val (neovm--eval (cadr tail) env))
                  (doc (nth 2 tail)))
              (if doc
                  (defconst-1 sym val doc)
                (defconst-1 sym val))
              (setq result sym
                    done t)))

           ((eq head 'interactive)
            (setq result nil done t))

           ((eq head 'declare)
            (setq result nil done t))

           ;; 符号头：解析函数定义 / 宏展开 / 特殊表单兜底
           ((symbolp head)
            (let ((def (symbol-function head))
                  (hops 0))
              (while (and (symbolp def) (< hops 16))
                (setq def (symbol-function def)
                      hops (1+ hops)))
              (when (and (consp def) (eq (car def) 'autoload))
                (autoload-do-load def head)
                (setq def (symbol-function head)))
              (cond
               ((null def)
                (signal 'void-function (list head)))
               ;; 宏调用：展开后原地继续主循环求值！
               ((and (consp def) (eq (car def) 'macro))
                (setq form (apply (cdr def) tail)))
               ;; 未在上方列举的原生特殊表单（如 `defalias` 之外的 `track-mouse` 等）：交由原生 `eval`
               ((and (subrp def) (eq (cdr (subr-arity def)) 'unevalled))
                (setq result (eval form (or env nil))
                      done t))
               ;; 解释型函数（Closure / lambda 列表）：扁平调用 `neovm--apply-interpreted`
               ((neovm--closure-parts def)
                (let ((evaled-args (neovm--eval-list tail env)))
                  (setq result (neovm--apply-interpreted def evaled-args)
                        done t)))
               ;; 字节码函数或原生 subr：求值实参后通过 `apply`（VM 扁平转发）调用
               (t
                (let ((evaled-args (neovm--eval-list tail env)))
                  (setq result (apply def evaled-args)
                        done t))))))

           ;; 直接列表函数头：`((lambda (x) ...) arg1 ...)`
           ((and (consp head) (eq (car head) 'lambda))
            (let ((fn (neovm--make-lambda (cdr head) env))
                  (evaled-args (neovm--eval-list tail env)))
              (setq result (neovm--apply-interpreted fn evaled-args)
                    done t)))

           (t
            (signal 'invalid-function (list head))))))))
    result))

;;;###autoload
(defun neovm--eval-form (form &optional lexical)
  "自举字节码求值器公开入口，等价于 `(eval FORM LEXICAL)'。
LEXICAL 为 nil 时使用动态作用域，为 t 时使用空词法环境 `(t)'，为 alist 时使用该词法环境。"
  (let ((env (cond
              ((null lexical) nil)
              ((consp lexical) lexical)
              (t (list t)))))
    (neovm--eval form env)))

(provide 'neovm-eval)

;;; neovm-eval.el ends here
