//! Share independent rows between threads. The only place that starts threads.
use std::sync::Mutex;

/// Call `work(&mut state, item)` for every item. Each thread makes one `state` and reuses it.
pub fn share<I, S>(
    items: impl Iterator<Item = I> + Send, count: usize, threads: usize,
    state: impl Fn() -> S + Sync, work: impl Fn(&mut S, I) + Sync,
) {
    let threads = threads.clamp(1, count.max(1));
    if threads == 1 {
        let mut s = state();
        items.for_each(|item| work(&mut s, item));
        return;
    }
    let queue = Mutex::new(items);
    let worker = || {
        let mut s = state();
        loop {
            let Some(item) = queue.lock().unwrap().next() else { return };
            work(&mut s, item);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(worker);
        }
        worker();
    });
}
