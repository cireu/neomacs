;;; neomacs-ime.el --- Native smart IME management for Neomacs -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Neomacs Contributors

;; Keywords: i18n, convenience, frames

;;; Commentary:

;; 本模块为 Neomacs 提供零外部进程的原生系统输入法智能切换能力，与 Emacs 内置
;; 输入法（如 `pyim' / `quail' / `current-input-method'）完全正交、互不干扰：
;;
;; 1. 窗口焦点自动管理（渲染/UI 线程本地 50ms 防抖）：
;;    Neomacs 窗口获焦时保存并关闭 Windows 系统 IME；所有 Neomacs 窗口失焦超过
;;    防抖时间（或进程退出前）自动恢复原系统 IME 状态，内部切 frame 不闪烁。
;;
;; 2. 前缀键自动切英护盾（基于栈托管 CML `NackGuard'）：
;;    按下任意前缀键（`C-c'、`C-x'、`C-h'、`M-g'、用户自定义 mode 前缀键等）
;;    进入键序列续读态时，立即取消组合串并切换系统 IME 为英文，支持：
;;    - `restore-after-command': 命令完成且回到可编辑普通缓冲区后自动恢复中文；
;;      在 `minibuffer'、只读缓冲区（如 dired/help/magit）或瞬态键映射
;;      （`C-u'/`repeat-mode'/`transient'）激活期间自动保持英文。
;;    - `keep-ascii': 切英后保持英文，由用户自行按需切回中文。
;;
;; 3. Minibuffer 与 Isearch 场景自动切英（可选）：
;;    进入 minibuffer 或 isearch 时保存快照并切英，退出后按策略恢复。
;;
;; 默认全部关闭以保持 100% GNU Emacs 兼容；在配置中启用：
;;
;;   (require 'neomacs-ime)
;;   (neomacs-ime-smart-mode 1)

;;; Code:

(defgroup neomacs-ime nil
  "Neomacs 原生系统输入法智能切换配置。"
  :group 'i18n
  :prefix "neomacs-ime-")

(defcustom neomacs-ime-focus-auto-ascii t
  "非 nil 时，Neomacs 窗口获焦自动保存并关闭系统 IME，全失焦或退出时自动恢复。"
  :type 'boolean
  :group 'neomacs-ime)

(defcustom neomacs-ime-focus-restore-delay 50
  "全部 Neomacs 窗口失焦后延迟恢复系统 IME 的防抖毫秒数（防止内部切窗闪烁）。"
  :type 'natnum
  :group 'neomacs-ime)

(defcustom neomacs-ime-prefix-policy 'restore-after-command
  "前缀键等待态自动切英策略。
- `restore-after-command': 前缀键切英，命令结束后若回到普通可写缓冲区则恢复原中文态。
- `keep-ascii': 前缀键切英后保持英文态。
- nil: 关闭前缀键自动切英。"
  :type '(choice (const :tag "命令结束后按上下文恢复" restore-after-command)
                 (const :tag "切英后保持英文" keep-ascii)
                 (const :tag "禁用" nil))
  :group 'neomacs-ime)

(defcustom neomacs-ime-ascii-strategy :close-and-clear-native
  "Windows 系统 IME 切换至英文/ASCII 态的底层 IMM32 策略。
- `:close-and-clear-native': 同时清除 `IME_CMODE_NATIVE' 并关闭 OpenStatus（兼容微软拼音与小狼毫）。
- `:close-open-status': 仅关闭 IME OpenStatus。
- `:clear-native-bit': 仅清除 `IME_CMODE_NATIVE' 位。
- `(LANG-ID . LAYOUT-ID)': 若上述清除后仍停留在中文态，回退切换到指定英文键盘布局。"
  :type '(choice (const :tag "清 NATIVE 位并关 OpenStatus（推荐）" :close-and-clear-native)
                 (const :tag "仅关闭 OpenStatus" :close-open-status)
                 (const :tag "仅清除 NATIVE 位" :clear-native-bit)
                 (cons :tag "指定兜底英文 HKL (LANG . LAYOUT)" integer integer))
  :group 'neomacs-ime)

(defcustom neomacs-ime-minibuffer-auto-ascii t
  "非 nil 时，进入 minibuffer 自动保存并切换系统 IME 为英文，退出时恢复。"
  :type 'boolean
  :group 'neomacs-ime)

(defcustom neomacs-ime-isearch-auto-ascii t
  "非 nil 时，进入 isearch 自动保存并切换系统 IME 为英文，退出时恢复。"
  :type 'boolean
  :group 'neomacs-ime)

(defvar neomacs-prefix-key-enter-hook nil
  "进入前缀键系统 IME 英文护盾时触发的异常安全钩子。")

(defvar neomacs-prefix-key-exit-hook nil
  "退出前缀键系统 IME 英文护盾（取消或命令结算完毕）时触发的异常安全钩子。")

(defvar neomacs-ime--minibuffer-stack nil
  "嵌套 minibuffer 入口保存的系统 IME 快照栈。")

(defvar neomacs-ime--isearch-saved nil
  "进入 isearch 前保存的系统 IME 快照。")

(defun neomacs-ime--native-p (snap)
  "判断快照 SNAP 是否处于中文/本土输入态（严格判断 `:native'，避免把微软拼音英文态 `:open t :native nil' 误判为中文）。"
  (and (listp snap)
       (plist-get snap :native)))

(defun neomacs-ime--minibuffer-setup ()
  "进入 minibuffer 时保存系统 IME 快照并切英。"
  (when (and neomacs-ime-minibuffer-auto-ascii
             (fboundp 'neomacs-w32-ime-state)
             (fboundp 'neomacs-w32-set-ime-state))
    (let ((snap (neomacs-w32-ime-state)))
      (push snap neomacs-ime--minibuffer-stack)
      (when (neomacs-ime--native-p snap)
        (neomacs-w32-set-ime-state :ascii nil neomacs-ime-ascii-strategy t)))))

(defun neomacs-ime--minibuffer-exit ()
  "退出 minibuffer 时按策略恢复进入前的系统 IME 快照。"
  (let ((snap (pop neomacs-ime--minibuffer-stack)))
    (when (and neomacs-ime-minibuffer-auto-ascii
               (eq neomacs-ime-prefix-policy 'restore-after-command)
               (neomacs-ime--native-p snap)
               (not buffer-read-only)
               (fboundp 'neomacs-w32-set-ime-state))
      (neomacs-w32-set-ime-state snap))))

(defun neomacs-ime--isearch-enter ()
  "进入 isearch 时保存系统 IME 快照并切英。"
  (when (and neomacs-ime-isearch-auto-ascii
             (fboundp 'neomacs-w32-ime-state)
             (fboundp 'neomacs-w32-set-ime-state))
    (let ((snap (neomacs-w32-ime-state)))
      (setq neomacs-ime--isearch-saved snap)
      (when (neomacs-ime--native-p snap)
        (neomacs-w32-set-ime-state :ascii nil neomacs-ime-ascii-strategy t)))))

(defun neomacs-ime--isearch-exit ()
  "退出 isearch 时按策略恢复进入前的系统 IME 快照。"
  (let ((snap neomacs-ime--isearch-saved))
    (setq neomacs-ime--isearch-saved nil)
    (when (and neomacs-ime-isearch-auto-ascii
               (eq neomacs-ime-prefix-policy 'restore-after-command)
               (neomacs-ime--native-p snap)
               (not buffer-read-only)
               (fboundp 'neomacs-w32-set-ime-state))
      (neomacs-w32-set-ime-state snap))))

(defun neomacs-ime-apply-settings ()
  "将当前 `neomacs-ime-*' 自定义项同步下发至 Neomacs 原生运行时。"
  (interactive)
  (when (fboundp 'neomacs-w32-set-focus-ime-policy)
    (neomacs-w32-set-focus-ime-policy
     (and neomacs-ime-smart-mode neomacs-ime-focus-auto-ascii)
     neomacs-ime-focus-restore-delay
     neomacs-ime-ascii-strategy))
  (when (fboundp 'neomacs-ime-set-prefix-policy)
    (neomacs-ime-set-prefix-policy
     (if neomacs-ime-smart-mode neomacs-ime-prefix-policy nil)
     neomacs-ime-ascii-strategy)))

;;;###autoload
(define-minor-mode neomacs-ime-smart-mode
  "全局启用 Neomacs 原生智能系统输入法管理。
包含焦点自动关/防抖恢复系统 IME、前缀键（`C-c'/`C-x' 等）自动切英护盾，
以及可选的 minibuffer / isearch 自动切英；不干扰 Emacs 内部 `pyim' 等输入法。"
  :global t
  :init-value nil
  :group 'neomacs-ime
  (if neomacs-ime-smart-mode
      (progn
        (add-hook 'minibuffer-setup-hook #'neomacs-ime--minibuffer-setup)
        (add-hook 'minibuffer-exit-hook #'neomacs-ime--minibuffer-exit)
        (add-hook 'isearch-mode-hook #'neomacs-ime--isearch-enter)
        (add-hook 'isearch-mode-end-hook #'neomacs-ime--isearch-exit)
        (neomacs-ime-apply-settings))
    (remove-hook 'minibuffer-setup-hook #'neomacs-ime--minibuffer-setup)
    (remove-hook 'minibuffer-exit-hook #'neomacs-ime--minibuffer-exit)
    (remove-hook 'isearch-mode-hook #'neomacs-ime--isearch-enter)
    (remove-hook 'isearch-mode-end-hook #'neomacs-ime--isearch-exit)
    (setq neomacs-ime--minibuffer-stack nil
          neomacs-ime--isearch-saved nil)
    (neomacs-ime-apply-settings)))

(provide 'neomacs-ime)
;;; neomacs-ime.el ends here
