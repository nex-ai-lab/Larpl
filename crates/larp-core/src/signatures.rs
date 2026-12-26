use std::fmt::{Debug, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Slot<K> {
    key: OnceLock<K>,
    count: AtomicU64,
}

pub struct SignatureCounts<K, const N: usize = 512> {
    slots: [Slot<K>; N],
    overflow: AtomicU64,
    total: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    First,
    Repeat(u64),
    Overflow(u64),
}

impl Seen {
    pub fn is_news(self) -> bool {
        matches!(self, Self::First | Self::Overflow(1))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Hex(pub u64);

impl Debug for Hex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

struct Digest(u64);

impl Write for Digest {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        for &byte in text.as_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(())
    }
}

fn digest(key: &impl Debug) -> usize {
    let mut digest = Digest(0xcbf2_9ce4_8422_2325);
    let _ = write!(digest, "{key:?}");
    (digest.0 ^ (digest.0 >> 32)) as usize
}

impl<K: Eq + Debug, const N: usize> SignatureCounts<K, N> {
    pub const fn new() -> Self {
        Self {
            slots: [const { Slot { key: OnceLock::new(), count: AtomicU64::new(0) } }; N],
            overflow: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }

    pub fn record(&self, key: K) -> Seen {
        self.total.fetch_add(1, Relaxed);
        let start = digest(&key);
        let mut key = key;
        for step in 0..N {
            let slot = &self.slots[start.wrapping_add(step) % N];
            if slot.key.get().is_none() {
                match slot.key.set(key) {
                    Ok(()) => {
                        slot.count.fetch_add(1, Relaxed);
                        return Seen::First;
                    }
                    Err(back) => key = back,
                }
            }
            if slot.key.get() == Some(&key) {
                return Seen::Repeat(slot.count.fetch_add(1, Relaxed) + 1);
            }
        }
        Seen::Overflow(self.overflow.fetch_add(1, Relaxed) + 1)
    }

    pub fn total(&self) -> u64 {
        self.total.load(Relaxed)
    }

    pub fn overflow(&self) -> u64 {
        self.overflow.load(Relaxed)
    }

    pub fn histogram(&self) -> Vec<(u64, &K)> {
        let mut rows: Vec<_> = self
            .slots
            .iter()
            .filter_map(|slot| Some((slot.count.load(Relaxed), slot.key.get()?)))
            .collect();
        rows.sort_by_cached_key(|&(count, key)| (std::cmp::Reverse(count), format!("{key:?}")));
        rows
    }

    pub fn lines(&self, label: &str, top: usize) -> Vec<String> {
        if self.total() == 0 {
            return Vec::new();
        }
        let rows = self.histogram();
        let mut lines = Vec::with_capacity(rows.len().min(top) + 2);
        lines.push(format!(
            "{label} histogram: total={} signatures={} overflow={} shown={}",
            self.total(),
            rows.len(),
            self.overflow(),
            rows.len().min(top),
        ));
        lines.extend(
            rows.iter()
                .take(top)
                .enumerate()
                .map(|(rank, (count, key))| format!("{label} #{} count={count} {key:?}", rank + 1)),
        );
        lines
    }
}

impl<K: Eq + Debug, const N: usize> Default for SignatureCounts<K, N> {
    fn default() -> Self {
        Self::new()
    }
}
