pub type DrawRow = [u32; 8];

pub const NO_ROWS: u32 = u32::MAX;
pub const UNNAMED_ROW: u32 = u32::MAX;
pub const NO_ROOT: u8 = 0xff;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshBindlessItem {
    pub flags: u32,
    pub sequence: u32,
    pub arg_offset_or_groups_x: u32,
    pub groups_y_or_stride: u16,
    pub groups_z_or_ring: u16,
    pub draw_view_va: u64,
    pub constants: [u32; 4],
    pub tables: [u32; 4],
    pub table_rows: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSharedRoots {
    pub persistent: [u64; 4],
    pub srvs: [u64; 8],
    pub constants: [u32; 16],
    pub table_roots: [u8; 4],
    pub srv_root: u8,
    pub srv_count: u8,
    pub constant_root: u8,
    pub constant_count: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct MeshBindlessBatch<'a> {
    pub command_list: usize,
    pub arg_resource: u64,
    pub roots: &'a MeshSharedRoots,
    pub items: &'a [MeshBindlessItem],
    pub rows: &'a [DrawRow],
}

pub trait MeshSink: Sync {
    fn view_heap(&self) -> Option<(u64, u32)>;
    fn material_bound(&self, owner: u64);
    fn material_settled(&self, material: usize);
    unsafe fn emit(&self, batch: &MeshBindlessBatch<'_>) -> bool;
}

const _: () = {
    assert!(size_of::<MeshBindlessItem>() == 0x40);
    assert!(align_of::<MeshBindlessItem>() == 0x40);
    assert!(std::mem::offset_of!(MeshBindlessItem, flags) == 0x00);
    assert!(std::mem::offset_of!(MeshBindlessItem, sequence) == 0x04);
    assert!(std::mem::offset_of!(MeshBindlessItem, arg_offset_or_groups_x) == 0x08);
    assert!(std::mem::offset_of!(MeshBindlessItem, groups_y_or_stride) == 0x0c);
    assert!(std::mem::offset_of!(MeshBindlessItem, groups_z_or_ring) == 0x0e);
    assert!(std::mem::offset_of!(MeshBindlessItem, draw_view_va) == 0x10);
    assert!(std::mem::offset_of!(MeshBindlessItem, constants) == 0x18);
    assert!(std::mem::offset_of!(MeshBindlessItem, tables) == 0x28);
    assert!(std::mem::offset_of!(MeshBindlessItem, table_rows) == 0x38);

    assert!(size_of::<MeshSharedRoots>() == 0xa8);
    assert!(align_of::<MeshSharedRoots>() == 8);
    assert!(std::mem::offset_of!(MeshSharedRoots, persistent) == 0x00);
    assert!(std::mem::offset_of!(MeshSharedRoots, srvs) == 0x20);
    assert!(std::mem::offset_of!(MeshSharedRoots, constants) == 0x60);
    assert!(std::mem::offset_of!(MeshSharedRoots, table_roots) == 0xa0);
    assert!(std::mem::offset_of!(MeshSharedRoots, srv_root) == 0xa4);
    assert!(std::mem::offset_of!(MeshSharedRoots, srv_count) == 0xa5);
    assert!(std::mem::offset_of!(MeshSharedRoots, constant_root) == 0xa6);
    assert!(std::mem::offset_of!(MeshSharedRoots, constant_count) == 0xa7);
};
