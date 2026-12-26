use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

pub(crate) struct RuntimeCell<T> {
    owned: OnceLock<T>,
    published: AtomicPtr<T>,
}

impl<T> RuntimeCell<T> {
    pub(crate) const fn new() -> Self {
        Self { owned: OnceLock::new(), published: AtomicPtr::new(std::ptr::null_mut()) }
    }

    pub(crate) fn set(&self, value: T) -> Result<(), T> {
        self.owned.set(value)?;
        if let Some(owned) = self.owned.get() {
            self.published.store(std::ptr::from_ref(owned).cast_mut(), Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn get(&self) -> Option<&T> {
        self.owned.get()
    }

    /// # Safety
    /// `set` must have succeeded, or a test must have swapped in a live value.
    #[inline(always)]
    pub(crate) unsafe fn get_unchecked(&self) -> &T {
        let published = self.published.load(Ordering::Acquire);
        debug_assert!(!published.is_null(), "native entry ran before its runtime was published");
        unsafe { &*published }
    }

    #[cfg(test)]
    pub(crate) fn swap(&self, value: *mut T) -> *mut T {
        self.published.swap(value, Ordering::AcqRel)
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeCell;

    #[test]
    fn a_set_value_is_published_once_and_a_swap_restores_it() {
        static CELL: RuntimeCell<u32> = RuntimeCell::new();
        assert_eq!(CELL.get(), None);
        assert_eq!(CELL.set(7), Ok(()));
        assert_eq!(CELL.get(), Some(&7));
        assert_eq!(CELL.set(8), Err(8));
        assert_eq!(unsafe { *CELL.get_unchecked() }, 7);
        let mut other = 9u32;
        let before = CELL.swap(&raw mut other);
        assert_eq!(unsafe { *CELL.get_unchecked() }, 9);
        CELL.swap(before);
        assert_eq!(unsafe { *CELL.get_unchecked() }, 7);
    }
}
