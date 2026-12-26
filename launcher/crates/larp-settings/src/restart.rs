use crate::*;
use std::collections::BTreeSet;
#[derive(Default)]
pub struct RestartState {
    pub boot: Map<Value>,
    pub applied: Map<Value>,
    pub draft: Map<Value>,
    pub saved: Map<Value>,
    pub start: BTreeSet<String>,
    pub later_hash: Option<String>,
    arm: Option<(String, u64)>,
}
impl RestartState {
    pub fn pending(&self) -> Map<Option<&Value>> {
        self.start
            .iter()
            .filter(|k| self.draft.get(*k) != self.boot.get(*k))
            .map(|k| (k.clone(), self.draft.get(k)))
            .collect()
    }
    pub fn pending_hash(&self) -> Option<String> {
        let p = self.pending();
        (!p.is_empty()).then(|| digest(&canonical(&p).unwrap()))
    }
    pub fn later(&mut self) {
        self.later_hash = self.pending_hash()
    }
    pub fn prompt(&self) -> bool {
        self.pending_hash()
            .is_some_and(|v| Some(v) != self.later_hash)
    }
    pub fn cancel(&mut self) {
        self.arm = None
    }
    pub fn press(&mut self, action: &str, now_ms: u64, repeat: bool) -> bool {
        if repeat {
            return false;
        }
        if self.arm.take().is_some_and(|(a, t)| {
            a == action && now_ms.checked_sub(t).is_some_and(|d| d > 0 && d < 10000)
        }) {
            return true;
        }
        self.arm = Some((action.to_string(), now_ms));
        false
    }
}
#[test]
fn later_exact() {
    let mut r = RestartState::default();
    r.start.insert("fg".into());
    r.boot.insert("fg".into(), 1.into());
    r.draft = r.boot.clone();
    assert!(!r.prompt());
    r.draft.insert("fg".into(), 2.into());
    assert!(r.prompt());
    r.later();
    assert!(!r.prompt());
    r.draft.insert("fg".into(), 3.into());
    assert!(r.prompt());
    r.draft = r.boot.clone();
    assert!(r.pending().is_empty());
    assert!(!r.prompt())
}
#[test]
fn two_press() {
    let mut r = RestartState::default();
    assert!(!r.press("quit", 1, false));
    assert!(!r.press("quit", 2, true));
    assert!(!r.press("quit", 10001, false));
    r.cancel();
    assert!(!r.press("quit", 10002, false));
    assert!(r.press("quit", 10003, false))
}
