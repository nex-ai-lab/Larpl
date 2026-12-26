//! Resolves watched descriptor words without reading GPU-owned title memory.

use crate::descriptor::View;

/// The 4-byte word's console address and the readable view size.
pub(crate) fn resolve(view: &View, byte: u32) -> Option<(u64, u32)> {
    let (base, len) = crate::descriptor::host::readable_view_range(view, byte)?;
    Some((base.checked_add(u64::from(byte))?, len))
}
