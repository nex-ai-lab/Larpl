use std::cell::RefCell;
use std::rc::Rc;
pub struct Retention<T> {
    held: Rc<RefCell<Held<T>>>,
}

struct Held<T> {
    fenced: Vec<(u64, T)>,
    unfenced: Vec<T>,
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        for (_, keep) in self.fenced.drain(..) {
            std::mem::forget(keep);
        }
        for keep in self.unfenced.drain(..) {
            std::mem::forget(keep);
        }
    }
}

impl<T> Default for Retention<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Clone for Retention<T> {
    fn clone(&self) -> Self {
        Self {
            held: Rc::clone(&self.held),
        }
    }
}

impl<T> Retention<T> {
    pub fn new() -> Self {
        Self {
            held: Rc::new(RefCell::new(Held {
                fenced: Vec::new(),
                unfenced: Vec::new(),
            })),
        }
    }

    pub fn after(&self, fence: u64, keep: T) {
        self.held.borrow_mut().fenced.push((fence, keep));
    }

    pub fn unfenced(&self, keep: T) {
        self.held.borrow_mut().unfenced.push(keep);
    }

    pub fn len(&self) -> usize {
        let held = self.held.borrow();
        held.fenced.len() + held.unfenced.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn unfenced_len(&self) -> usize {
        self.held.borrow().unfenced.len()
    }

    pub fn reclaim(&self, completed: u64) {
        let done: Vec<(u64, T)> = {
            let mut held = self.held.borrow_mut();
            let (done, live) = held.fenced.drain(..).partition(|(f, _)| *f <= completed);
            held.fenced = live;
            done
        };
        drop(done);
    }
    pub fn idle_proven(&self, completed: u64) {
        let unfenced: Vec<T> = std::mem::take(&mut self.held.borrow_mut().unfenced);
        drop(unfenced);
        self.reclaim(completed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Free,
    After(u64),
    UntilIdle,
}
pub fn disposition(last_fence: u64, completed: u64, unfenced: bool, pending: bool) -> Disposition {
    if unfenced || pending || completed == u64::MAX {
        Disposition::UntilIdle
    } else if completed >= last_fence {
        Disposition::Free
    } else {
        Disposition::After(last_fence)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    struct Counted(Rc<Cell<u32>>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    fn counter() -> Rc<Cell<u32>> {
        Rc::new(Cell::new(0))
    }

    #[test]
    fn a_fenced_object_is_dropped_only_once_its_fence_completes() {
        let drops = counter();
        let r = Retention::new();
        r.after(7, Counted(Rc::clone(&drops)));
        r.reclaim(6);
        assert_eq!((drops.get(), r.len()), (0, 1));
        r.reclaim(7);
        assert_eq!((drops.get(), r.len()), (1, 0));
    }

    #[test]
    fn an_unfenced_object_outlives_every_fence_until_an_idle_is_proven() {
        let drops = counter();
        let r = Retention::new();
        r.unfenced(Counted(Rc::clone(&drops)));
        r.after(3, Counted(Rc::clone(&drops)));
        r.reclaim(u64::MAX - 1);
        assert_eq!((drops.get(), r.unfenced_len(), r.len()), (1, 1, 1));
        r.idle_proven(10);
        assert_eq!((drops.get(), r.len()), (2, 0));
    }

    #[test]
    fn an_idle_releases_only_fences_it_covers() {
        let drops = counter();
        let r = Retention::new();
        r.after(5, Counted(Rc::clone(&drops)));
        r.after(9, Counted(Rc::clone(&drops)));
        r.idle_proven(5);
        assert_eq!((drops.get(), r.len()), (1, 1));
    }

    #[test]
    fn objects_still_held_when_the_last_handle_goes_are_leaked_not_freed() {
        let drops = counter();
        let r = Retention::new();
        let sink = r.clone();
        drop(r);
        sink.after(1, Counted(Rc::clone(&drops)));
        sink.unfenced(Counted(Rc::clone(&drops)));
        assert_eq!(sink.len(), 2);
        drop(sink);
        assert_eq!(drops.get(), 0);
        assert_eq!(Rc::strong_count(&drops), 3);
    }

    #[test]
    fn a_dropped_recorder_frees_only_proven_work() {
        assert_eq!(disposition(4, 4, false, false), Disposition::Free);
        assert_eq!(disposition(0, 0, false, false), Disposition::Free);
        assert_eq!(disposition(5, 4, false, false), Disposition::After(5));
        assert_eq!(disposition(4, 9, true, false), Disposition::UntilIdle);
        assert_eq!(disposition(4, 9, false, true), Disposition::UntilIdle);
        assert_eq!(
            disposition(4, u64::MAX, false, false),
            Disposition::UntilIdle
        );
    }
}
