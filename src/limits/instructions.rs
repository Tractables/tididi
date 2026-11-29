//! This thread's user instructions, read from a hardware counter where the
//! `testing` feature is on, on Linux x86-64; zero elsewhere. For the table
//! statistics' instruction counts.

#[cfg(all(feature = "testing", target_os = "linux", target_arch = "x86_64"))]
mod counter {
    use std::cell::RefCell;
    use std::io::Read;
    use std::os::fd::FromRawFd;

    fn open() -> Option<std::fs::File> {
        // perf_event_attr: size 64, type hardware, config instructions,
        // exclude_kernel and exclude_hv.
        let mut attr = [0u64; 8];
        attr[0] = 64u64 << 32;
        attr[1] = 1;
        attr[5] = (1 << 5) | (1 << 6);
        let fd: i64;
        // Safety: perf_event_open(&attr, 0, -1, -1, 0) reads 64 bytes of `attr`.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") 298i64 => fd,
                in("rdi") attr.as_ptr(),
                in("rsi") 0i64,
                in("rdx") -1i64,
                in("r10") -1i64,
                in("r8") 0i64,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        // Safety: a descriptor this thread just opened and owns alone.
        (fd >= 0).then(|| unsafe { std::fs::File::from_raw_fd(fd as i32) })
    }

    thread_local! {
        static FD: RefCell<Option<std::fs::File>> = RefCell::new(open());
    }

    pub(crate) fn now() -> u64 {
        FD.try_with(|fd| {
            let mut b = [0u8; 8];
            match fd.borrow_mut().as_mut().map(|f| f.read(&mut b)) {
                Some(Ok(8)) => u64::from_le_bytes(b),
                _ => 0,
            }
        })
        .unwrap_or(0)
    }
}

#[cfg(not(all(feature = "testing", target_os = "linux", target_arch = "x86_64")))]
mod counter {
    pub(crate) fn now() -> u64 {
        0
    }
}

pub(crate) use counter::now;
