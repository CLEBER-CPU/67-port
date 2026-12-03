//! Keeps the title's address window free while NVIDIA's libraries load.
//!
//! NGX and CUDA may reserve large ranges during Streamline's
//! `slSetD3DDevice`. The title's allocations choose addresses in
//! [4 GiB, 128 GiB); keeping its free runs reserved temporarily makes those
//! driver reservations land elsewhere. This is address space only, not RAM.
//!
//! Adapted from TrustNo1-Coder/Darner's `title_window` implementation
//! (GPL-3.0-or-later, release v2026.12.02.02).

use std::sync::{RwLock, RwLockReadGuard};

/// The title's address window.
const LOWEST: usize = 4 << 30;
const HIGHEST: usize = 1 << 37;
/// Windows allocation granularity.
const GRANULE: usize = 64 << 10;

static GATE: RwLock<()> = RwLock::new(());

/// A title reservation that chooses its own address waits while the window is held.
pub fn allocating() -> RwLockReadGuard<'static, ()> {
    GATE.read().unwrap_or_else(|e| e.into_inner())
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DLSS_WINDOW_HOLD").map_or(true, |v| v.trim() != "0")
    })
}

/// The free address runs held until Streamline finishes loading.
pub(crate) struct Hold {
    runs: Vec<usize>,
    bytes: usize,
    _gate: std::sync::RwLockWriteGuard<'static, ()>,
}

/// Hold the title's address window while Streamline loads, unless disabled.
pub(crate) fn hold() -> Option<Hold> {
    if !on() {
        return None;
    }
    let gate = GATE.write().unwrap_or_else(|e| e.into_inner());
    let (runs, bytes) = reserve_free_runs();
    if bytes == 0 {
        tracing::warn!("no free title address-window runs could be held for NVIDIA library loading");
    } else {
        tracing::info!(
            runs = runs.len(),
            mb = bytes >> 20,
            "title address window held while NVIDIA's libraries load (VICTORY_DLSS_WINDOW_HOLD=1)"
        );
    }
    Some(Hold { runs, bytes, _gate: gate })
}

impl Drop for Hold {
    fn drop(&mut self) {
        release(&self.runs);
        tracing::info!(
            runs = self.runs.len(),
            mb = self.bytes >> 20,
            "title address window given back after NVIDIA library loading"
        );
    }
}

/// Free runs in [LOWEST, HIGHEST), rounded inward to allocation granules.
fn free_runs(query: impl Fn(usize) -> Option<(usize, usize, bool)>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = LOWEST;
    while at < HIGHEST {
        let Some((base, size, free)) = query(at) else { break };
        let end = base.saturating_add(size).min(HIGHEST);
        if free {
            let start = at.max(base).next_multiple_of(GRANULE);
            let stop = end / GRANULE * GRANULE;
            if stop > start {
                out.push((start, stop - start));
            }
        }
        if end <= at {
            break;
        }
        at = end;
    }
    out
}

#[cfg(windows)]
fn reserve_free_runs() -> (Vec<usize>, usize) {
    use std::ffi::c_void;
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualQuery,
    };

    let query = |at: usize| {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: query our own address space into a valid structure.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        (n != 0).then_some((
            info.BaseAddress as usize,
            info.RegionSize,
            info.State == MEM_FREE,
        ))
    };

    let (mut runs, mut bytes) = (Vec::new(), 0usize);
    for (start, len) in free_runs(query) {
        // SAFETY: this range was free in our address space immediately before the call.
        let got = unsafe {
            VirtualAlloc(
                start as *const c_void,
                len,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        if !got.is_null() {
            runs.push(got as usize);
            bytes = bytes.saturating_add(len);
        }
    }
    (runs, bytes)
}

#[cfg(not(windows))]
fn reserve_free_runs() -> (Vec<usize>, usize) {
    (Vec::new(), 0)
}

#[cfg(windows)]
fn release(runs: &[usize]) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    for &at in runs {
        // SAFETY: each address is a whole reservation made by reserve_free_runs.
        unsafe { VirtualFree(at as *mut std::ffi::c_void, 0, MEM_RELEASE) };
    }
}

#[cfg(not(windows))]
fn release(_: &[usize]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_runs_are_granule_aligned_and_stay_inside_the_title_window() {
        const G: usize = GRANULE;
        let regions = [
            (LOWEST, 10 * G, false),
            (LOWEST + 10 * G, 5 * G + 4096, true),
            (LOWEST + 15 * G + 4096, 3 * G - 4096, false),
            (LOWEST + 18 * G, HIGHEST - (LOWEST + 18 * G), true),
        ];
        let query = |at: usize| {
            regions
                .iter()
                .find(|(base, size, _)| at >= *base && at < base + size)
                .copied()
        };
        let runs = free_runs(query);
        assert_eq!(
            runs,
            [
                (LOWEST + 10 * G, 5 * G),
                (LOWEST + 18 * G, HIGHEST - LOWEST - 18 * G),
            ]
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_hold_leaves_no_free_run_and_gives_every_run_back() {
        let (runs, bytes) = reserve_free_runs();
        assert!(bytes > 0);
        let free_now: usize = free_runs(|at| {
            use std::ffi::c_void;
            use windows_sys::Win32::System::Memory::{
                MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery,
            };
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let n = unsafe {
                VirtualQuery(
                    at as *const c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            (n != 0).then_some((
                info.BaseAddress as usize,
                info.RegionSize,
                info.State == MEM_FREE,
            ))
        })
        .iter()
        .map(|run| run.1)
        .sum();
        assert!(free_now < bytes / 100, "{free_now} of {bytes} still free");
        release(&runs);
    }
}
