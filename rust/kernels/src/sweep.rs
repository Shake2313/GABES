//! Share independent rows between threads. The only place that starts threads
//! and the only place that chooses wider registers.
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub trait Kernel: Sync {
    /// Memory that one thread reuses for all its rows.
    type Work;
    /// One row: its inputs and its part of the outputs.
    type Row: Send;
    fn work(&self) -> Self::Work;
    /// Must be `#[inline(always)]`, so that it is compiled once per register width.
    fn row(&self, work: &mut Self::Work, row: Self::Row);
}

/// No fused operations are enabled, so the width changes no bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn row_avx2<K: Kernel>(kernel: &K, work: &mut K::Work, row: K::Row) {
    kernel.row(work, row)
}

fn rows<K: Kernel>(kernel: &K, work: &mut K::Work, mut next: impl FnMut() -> Option<K::Row>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        while let Some(row) = next() {
            // SAFETY: AVX2 was detected on this processor.
            unsafe { row_avx2(kernel, work, row) };
        }
        return;
    }
    while let Some(row) = next() {
        kernel.row(work, row);
    }
}

/// Starting a thread costs about this much, so each one must have more to do.
const WORTH_A_THREAD: Duration = Duration::from_micros(100);

/// Run every row on at most `threads` threads. The first row is timed on the calling thread,
/// and only as many threads start as the rest is worth.
pub fn share<K: Kernel>(kernel: &K, mut items: impl ExactSizeIterator<Item = K::Row> + Send, threads: usize) {
    let mut work = kernel.work();
    let start = Instant::now();
    let mut first = items.next();
    rows(kernel, &mut work, || first.take());
    let rest = start.elapsed() * items.len().try_into().unwrap_or(u32::MAX);
    let worth = (rest.as_nanos() / WORTH_A_THREAD.as_nanos()) as usize;
    let threads = threads.min(1 + worth).min(items.len()).max(1);
    if threads == 1 {
        return rows(kernel, &mut work, || items.next());
    }
    let queue = Mutex::new(items);
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|| rows(kernel, &mut kernel.work(), || queue.lock().unwrap().next()));
        }
        rows(kernel, &mut work, || queue.lock().unwrap().next());
    });
}
