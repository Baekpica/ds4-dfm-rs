//! Read-only file mmap for GGUF metadata.
//!
//! The mapping is the file. Callers store offsets; they do not slurp the
//! GGUF into `Vec<u8>`. `unsafe` stays in this adapter.

use std::fs::File;
use std::io;
use std::path::Path;
use std::ptr;

#[cfg(unix)]
use std::os::unix::io::AsRawFd;

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn sysconf(name: c_int) -> i64;
    }

    pub const _SC_PAGESIZE: c_int = 30;

    pub fn map_failed(p: *mut c_void) -> bool {
        p == !0 as *mut c_void
    }
}

pub struct MappedFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open_ro(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "model file is too small to be GGUF",
            ));
        }
        if len > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "model file is too large to map",
            ));
        }
        let len = len as usize;
        #[cfg(unix)]
        {
            let ptr = unsafe {
                sys::mmap(
                    ptr::null_mut(),
                    len,
                    sys::PROT_READ,
                    sys::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if sys::map_failed(ptr) {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "GGUF mmap is unix-only",
            ))
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// C `sysconf(_SC_PAGESIZE)` with the same 4096 fallback as `model_open_split`.
pub fn page_size() -> u64 {
    #[cfg(unix)]
    {
        let n = unsafe { sys::sysconf(sys::_SC_PAGESIZE) };
        if n > 0 {
            return n as u64;
        }
    }
    4096
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = sys::munmap(self.ptr as *mut _, self.len);
        }
    }
}

/// Stream the part without competing with resident GPU weights for page cache.
#[cfg(target_os = "linux")]
pub(crate) fn direct_digest(
    path: &std::path::Path,
    mut inspect: impl FnMut(u64, &[u8]) -> Result<(), crate::TensorError>,
) -> Result<Option<Vec<u8>>, crate::TensorError> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    const DIRECT_ALIGN: usize = 4096;
    const DIRECT_CHUNK: usize = 16 << 20;
    let Ok(mut file) = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
    else {
        return Ok(None);
    };
    let mut raw = vec![0u8; DIRECT_CHUNK + DIRECT_ALIGN];
    let start = raw.as_ptr().align_offset(DIRECT_ALIGN);
    let buf = &mut raw[start..start + DIRECT_CHUNK];
    let mut hasher = Sha256::new();
    let mut pos = 0u64;
    loop {
        match file.read(buf) {
            Ok(0) => return Ok(Some(hasher.finalize().to_vec())),
            Ok(n) => {
                hasher.update(&buf[..n]);
                inspect(pos, &buf[..n])?;
                pos += n as u64;
                // A final partial direct read leaves the file offset unaligned.
                if n < buf.len() && file.metadata().map_err(crate::GgufError::Io)?.len() == pos {
                    return Ok(Some(hasher.finalize().to_vec()));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Ok(None),
        }
    }
}
