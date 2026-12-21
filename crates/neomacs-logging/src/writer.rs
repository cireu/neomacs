//! 有界大小轮转文件写器（配合 `tracing_appender::non_blocking` 在后台线程运行）。
//!
//! `tracing-appender` 内置仅支持按时间（日/小时）轮转，无法防止长时间开启高频 debug 日志撑爆磁盘。
//! 本写器在单文件超过 `max_bytes` 时自动将 `<path>` 轮转为 `<path>.1` 并重新打开 `<path>`，
//! 磁盘占用严格受限于 `<= 2 * max_bytes`；当 `max_bytes == 0` 时退化为普通追加文件（兼容既有行为）。

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// 按字节上限执行双文件环形轮转（`<file>` + `<file>.1`）的 `io::Write` 实现。
pub(crate) struct SizeCappedRollingWriter {
    path: PathBuf,
    backup_path: PathBuf,
    max_bytes: u64,
    written: u64,
    file: File,
}

impl SizeCappedRollingWriter {
    /// 打开目标日志文件；若 `max_bytes > 0`，当累计写入达到上限时自动轮转到 `<path>.1`。
    pub(crate) fn open(path: &Path, max_bytes: u64) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let initial_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut backup_os = path.as_os_str().to_os_string();
        backup_os.push(".1");
        Ok(Self {
            path: path.to_path_buf(),
            backup_path: PathBuf::from(backup_os),
            max_bytes,
            written: initial_len,
            file,
        })
    }

    fn rotate_if_needed(&mut self, incoming: usize) -> io::Result<()> {
        if self.max_bytes == 0 {
            return Ok(());
        }
        if self.written.saturating_add(incoming as u64) <= self.max_bytes {
            return Ok(());
        }
        let _ = self.file.flush();
        // Windows 下重命名前需先释放当前句柄；若目标 .1 已存在先删除。
        // 先用临时占位确保 Drop 时安全关闭，随后重新创建主文件。
        let _ = std::fs::remove_file(&self.backup_path);
        // 用 OpenOptions 拿到一个临时只读空句柄难以跨平台，直接在 Unix/Windows 通过先替换文件实现：
        #[cfg(windows)]
        {
            // Windows 无法 rename 已打开文件：先尝试拷贝截断，失败时直接截断主文件以保证永不阻塞。
            if std::fs::copy(&self.path, &self.backup_path).is_ok() {
                let _ = self.file.set_len(0);
                self.written = 0;
                return Ok(());
            }
            let _ = self.file.set_len(0);
            self.written = 0;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            if std::fs::rename(&self.path, &self.backup_path).is_ok()
                && let Ok(fresh) = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&self.path)
            {
                self.file = fresh;
                self.written = 0;
                return Ok(());
            }
            let _ = self.file.set_len(0);
            self.written = 0;
            Ok(())
        }
    }
}

impl Write for SizeCappedRollingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = self.rotate_if_needed(buf.len());
        let n = self.file.write(buf)?;
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
