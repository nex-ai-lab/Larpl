use std::sync::atomic::{AtomicU64, Ordering};

const LOGGED: u64 = 16;

static LATE_WRITES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn late_writes() -> u64 {
    LATE_WRITES.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecordCopy {
    pub(crate) source: Option<(usize, u64)>,
    pub(crate) address: u64,
    pub(crate) at: u32,
    pub(crate) len: u32,
}

pub(crate) struct BuiltRecord {
    pub(crate) gpu: u64,
    pub(crate) block: Vec<u32>,
    pub(crate) copies: Vec<RecordCopy>,
}

#[derive(Default)]
pub(crate) struct InlineCheck {
    spans: Vec<(usize, usize, usize)>,
    kept: Vec<u8>,
    pub(crate) records: Vec<BuiltRecord>,
}

impl InlineCheck {
    pub(crate) fn hold(&mut self, address: u64, copied: &[u8]) {
        self.spans.push((address as usize, copied.len(), self.kept.len()));
        self.kept.extend_from_slice(copied);
    }

    pub(crate) fn close(&mut self) {
        let mut now = Vec::new();
        for (address, len, at) in self.spans.drain(..) {
            now.clear();
            now.resize(len, 0);
            let readable = crate::safecopy::copy_known(address as *const u8, now.as_mut_ptr(), len);
            if readable && now == self.kept[at..at + len] {
                continue;
            }
            if LATE_WRITES.fetch_add(1, Ordering::Relaxed) < LOGGED {
                tracing::warn!(address, len, readable, "inlined constants changed between their draw and the list's close");
            }
        }
        self.kept.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.spans.clear();
        self.kept.clear();
        self.records.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_spans_changed_before_the_close_count_as_late_writes() {
        let mut title = [7u8; 48];
        let address = title.as_ptr() as u64;
        let mut check = InlineCheck::default();
        let before = late_writes();
        check.hold(address, &[7; 16]);
        check.hold(address + 32, &[7; 16]);
        unsafe { title.as_mut_ptr().add(20).write_volatile(8) };
        check.close();
        assert_eq!(late_writes(), before);
        check.hold(address, &[7; 16]);
        check.hold(address + 16, &[7; 16]);
        check.close();
        assert_eq!(late_writes(), before + 1);
        check.close();
        assert_eq!(late_writes(), before + 1);
    }
}
