//! DirectWrite system-collection change notification.
//!
//! 参照 GNU Emacs 31.1（`src/w32dwrite.c` 不轮询 `GetSystemFontCollection`，`src/macfont.m`
//! 仅靠系统事件回调失效缓存）：Windows 上 `IDWriteFactory::GetSystemFontCollection(TRUE)`
//! 每次调用都会同步重扫系统/用户字体目录与注册表，在带文件过滤驱动（安全/加密 Hook）的环境
//! 中每 5 秒轮询会直接引发内核 `ERESOURCE` 锁争用、GUI 假死与页错误风暴。
//!
//! 本模块改为纯事件驱动：
//! - 后台轻量监听线程使用 `RegNotifyChangeKeyValue` 异步阻塞监听 `HKLM` 与 `HKCU` 的
//!   `SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts` 注册表键，平时 0% CPU、零磁盘 I/O；
//! - `poll()` 稳态仅做原子读（零系统调用、零 DirectWrite 扫盘）；
//! - 仅当收到真实的字体安装/卸载注册表变更事件，或 Lisp 显式调用 `(clear-font-cache)`
//!   触发 `force_refresh()` 时，才执行一次 `FontCollection::get_system(true)` 刷新快照。

use crate::font::catalog::{FontCatalogChange, FontCatalogChangeCounter, FontCatalogChangeCursor};
use dwrote::FontCollection;
use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static CATALOG_CHANGES: FontCatalogChangeCounter = FontCatalogChangeCounter::new();
/// 后台注册表监听线程每次观察到 `HKLM`/`HKCU` 字体键变化后递增的原子纪元。
static REGISTRY_CHANGE_EPOCH: AtomicU64 = AtomicU64::new(0);
static WATCHER_INSTALLED: OnceLock<()> = OnceLock::new();

/// 安装一整套多字重字体家族时，合并连续注册表写入的防抖窗口。
const REGISTRY_CHANGE_DEBOUNCE: Duration = Duration::from_millis(150);

type HKEY = *mut c_void;
type HANDLE = *mut c_void;

const HKEY_CURRENT_USER: HKEY = 0x8000_0001usize as HKEY;
const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002usize as HKEY;
const KEY_NOTIFY: u32 = 0x0010;
const REG_NOTIFY_CHANGE_NAME: u32 = 0x0000_0001;
const REG_NOTIFY_CHANGE_LAST_SET: u32 = 0x0000_0004;
const ERROR_SUCCESS: i32 = 0;
const WAIT_OBJECT_0: u32 = 0x0000_0000;
const INFINITE: u32 = 0xFFFF_FFFF;

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        h_key: HKEY,
        lp_sub_key: *const u16,
        ul_options: u32,
        sam_desired: u32,
        phk_result: *mut HKEY,
    ) -> i32;
    fn RegNotifyChangeKeyValue(
        h_key: HKEY,
        b_watch_subtree: i32,
        dw_notify_filter: u32,
        h_event: HANDLE,
        f_asynchronous: i32,
    ) -> i32;
    fn RegCloseKey(h_key: HKEY) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(
        lp_event_attributes: *mut c_void,
        b_manual_reset: i32,
        b_initial_state: i32,
        lp_name: *const u16,
    ) -> HANDLE;
    fn WaitForMultipleObjects(
        n_count: u32,
        lp_handles: *const HANDLE,
        b_wait_all: i32,
        dw_milliseconds: u32,
    ) -> u32;
    fn CloseHandle(h_object: HANDLE) -> i32;
}

struct WatchedRegKey {
    root: HKEY,
    hkey: HKEY,
    event: HANDLE,
}

// SAFETY: `HKEY` 与 `HANDLE` 仅在专属后台监听线程内创建、等待和关闭，跨线程边界不会并发访问。
unsafe impl Send for WatchedRegKey {}

impl Drop for WatchedRegKey {
    fn drop(&mut self) {
        if !self.hkey.is_null() {
            // SAFETY: `self.hkey` 由 `RegOpenKeyExW` 成功返回且仅在此处关闭一次。
            unsafe {
                let _ = RegCloseKey(self.hkey);
            }
            self.hkey = ptr::null_mut();
        }
        if !self.event.is_null() {
            // SAFETY: `self.event` 由 `CreateEventW` 成功返回且仅在此处关闭一次。
            unsafe {
                let _ = CloseHandle(self.event);
            }
            self.event = ptr::null_mut();
        }
    }
}

fn fonts_subkey_utf16() -> Vec<u16> {
    "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Fonts\0"
        .encode_utf16()
        .collect()
}

fn open_watched_key(root: HKEY, subkey: &[u16]) -> Option<WatchedRegKey> {
    let mut hkey: HKEY = ptr::null_mut();
    // SAFETY: `subkey` 为 NUL 结尾 UTF-16 字符串，`&mut hkey` 为有效输出指针。
    let status = unsafe { RegOpenKeyExW(root, subkey.as_ptr(), 0, KEY_NOTIFY, &mut hkey) };
    if status != ERROR_SUCCESS || hkey.is_null() {
        return None;
    }
    // SAFETY: 自动重置、初始非信号状态的匿名事件对象。
    let event = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
    if event.is_null() {
        // SAFETY: 打开成功但事件创建失败，立即释放注册表句柄避免泄漏。
        unsafe {
            let _ = RegCloseKey(hkey);
        }
        return None;
    }
    Some(WatchedRegKey { root, hkey, event })
}

fn arm_registry_watch(key: &WatchedRegKey) -> bool {
    // SAFETY: `key.hkey` 与 `key.event` 均为本线程持有的有效内核句柄，异步监听仅在键变化时置位事件。
    let status = unsafe {
        RegNotifyChangeKeyValue(
            key.hkey,
            0,
            REG_NOTIFY_CHANGE_NAME | REG_NOTIFY_CHANGE_LAST_SET,
            key.event,
            1,
        )
    };
    status == ERROR_SUCCESS
}

fn install_registry_watcher() {
    WATCHER_INSTALLED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("neomacs-dw-font-watch".to_string())
            .spawn(run_registry_watch_loop);
    });
}

fn run_registry_watch_loop() {
    let subkey = fonts_subkey_utf16();
    let mut keys: Vec<WatchedRegKey> = [HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER]
        .into_iter()
        .filter_map(|root| open_watched_key(root, &subkey))
        .collect();
    if keys.is_empty() {
        return;
    }

    keys.retain(arm_registry_watch);
    if keys.is_empty() {
        return;
    }

    loop {
        let handles: Vec<HANDLE> = keys.iter().map(|k| k.event).collect();
        // SAFETY: `handles` 包含 `keys.len()` 个有效事件句柄，线程阻塞等待直到字体注册表键发生真实写入。
        let wait = unsafe {
            WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, INFINITE)
        };
        let Some(idx) = wait.checked_sub(WAIT_OBJECT_0).map(|i| i as usize) else {
            break;
        };
        if idx >= keys.len() {
            break;
        }

        // 合并批量安装同一字体家族时的连续注册表写入，避免连续多次刷新 DirectWrite 集合。
        std::thread::sleep(REGISTRY_CHANGE_DEBOUNCE);
        REGISTRY_CHANGE_EPOCH.fetch_add(1, Ordering::Release);

        // 重新挂接触发键；若键句柄失效则尝试重开一次，防止异常退出或空转。
        if !arm_registry_watch(&keys[idx]) {
            let root = keys[idx].root;
            if let Some(reopened) = open_watched_key(root, &subkey)
                && arm_registry_watch(&reopened)
            {
                keys[idx] = reopened;
            } else {
                keys.remove(idx);
                if keys.is_empty() {
                    break;
                }
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct DirectWriteCatalogMonitor {
    changes: FontCatalogChangeCursor,
    observed_registry_epoch: u64,
    snapshot: DirectWriteCatalogSnapshot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DirectWriteCatalogSnapshot {
    collection_identity: usize,
    family_count: u32,
}

impl Default for DirectWriteCatalogMonitor {
    fn default() -> Self {
        install_registry_watcher();
        Self {
            changes: CATALOG_CHANGES.cursor(),
            observed_registry_epoch: REGISTRY_CHANGE_EPOCH.load(Ordering::Acquire),
            snapshot: DirectWriteCatalogSnapshot::capture(false),
        }
    }
}

impl DirectWriteCatalogMonitor {
    pub(super) fn published_generation(&self) -> u64 {
        let _ = self;
        CATALOG_CHANGES.current()
    }

    pub(super) fn poll(&mut self) -> FontCatalogChange {
        if let FontCatalogChange::Changed = self.changes.poll(&CATALOG_CHANGES) {
            // 同伴服务已触发并发布了新集合：推进本地基线且不重复扫盘。
            self.observed_registry_epoch = REGISTRY_CHANGE_EPOCH.load(Ordering::Acquire);
            self.snapshot = DirectWriteCatalogSnapshot::capture(false);
            return FontCatalogChange::Changed;
        }

        let reg_epoch = REGISTRY_CHANGE_EPOCH.load(Ordering::Acquire);
        if reg_epoch == self.observed_registry_epoch {
            return FontCatalogChange::Unchanged;
        }

        // 仅在内核注册表监听报告真实字体变更时，才向 DirectWrite 请求一次集合更新。
        self.observed_registry_epoch = reg_epoch;
        let current = DirectWriteCatalogSnapshot::capture(true);
        let changed = current != self.snapshot;
        self.snapshot = current;
        if changed {
            CATALOG_CHANGES.mark_changed();
            self.changes.poll(&CATALOG_CHANGES)
        } else {
            FontCatalogChange::Unchanged
        }
    }

    pub(super) fn force_refresh(&mut self) -> FontCatalogChange {
        self.observed_registry_epoch = REGISTRY_CHANGE_EPOCH.load(Ordering::Acquire);
        self.snapshot = DirectWriteCatalogSnapshot::capture(true);
        CATALOG_CHANGES.mark_changed();
        self.changes.poll(&CATALOG_CHANGES)
    }
}

impl DirectWriteCatalogSnapshot {
    fn capture(check_for_updates: bool) -> Self {
        let collection = FontCollection::get_system(check_for_updates);
        Self {
            collection_identity: collection_identity(&collection),
            family_count: collection.get_font_family_count(),
        }
    }
}

fn collection_identity(collection: &FontCollection) -> usize {
    // SAFETY: `as_ptr` only observes the live collection's COM identity for
    // the duration of this call. The pointer is never dereferenced or used as
    // ownership; DirectWrite documents stable cached collection objects until
    // `GetSystemFontCollection(TRUE)` detects a replacement.
    unsafe { collection.as_ptr().cast::<()>() as usize }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_state_poll_is_unchanged_and_force_refresh_broadcasts_once() {
        let mut primary = DirectWriteCatalogMonitor::default();
        let mut peer = DirectWriteCatalogMonitor::default();
        let gen0 = primary.published_generation();

        // 稳态下连续 poll 走纯原子短路路径，绝不触发虚报变更。
        assert_eq!(primary.poll(), FontCatalogChange::Unchanged);
        assert_eq!(peer.poll(), FontCatalogChange::Unchanged);
        assert_eq!(primary.published_generation(), gen0);

        // 显式 (clear-font-cache) 触发 force_refresh 推进代际并仅向同伴广播一次。
        assert_eq!(primary.force_refresh(), FontCatalogChange::Changed);
        assert!(primary.published_generation() > gen0);
        assert_eq!(primary.poll(), FontCatalogChange::Unchanged);
        assert_eq!(peer.poll(), FontCatalogChange::Changed);
        assert_eq!(peer.poll(), FontCatalogChange::Unchanged);
    }
}
