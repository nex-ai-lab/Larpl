use super::*;

const FILLS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeldUse {
    Constants,
    TableRead,
    RootRead { size: u64 },
    RootStore { writes: bool },
}

pub(super) struct HeldCopy {
    copy: Arc<Shadow>,
    address: u64,
    len: u64,
    used: HeldUse,
    exact_id: u32,
}

impl HeldCopy {
    pub(super) fn new(copy: &Arc<Shadow>, address: u64, len: u64, used: HeldUse) -> Self {
        Self { copy: Arc::clone(copy), address, len, used, exact_id: 0 }
    }

    pub(super) fn exact(mut self, id: u32) -> Self {
        self.exact_id = id;
        self
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn exact_id(&self) -> u32 {
        self.exact_id
    }

    pub(super) fn shows(&self, owner: u64, address: u64, len: u64, id: u32) -> bool {
        (self.copy.id(), self.address, self.len, self.exact_id) == (owner, address, len, id)
    }

    pub(super) fn ask(&self, pass: &Pass<'_>, slots: &mut ListSlots, stale: bool) {
        let (copy, address, len) = (&self.copy, self.address, self.len);
        let stores = matches!(self.used, HeldUse::RootStore { .. });
        if !stale && !stores {
            return;
        }
        match self.used {
            HeldUse::Constants => copy.refresh(pass.list, address, len, Ask::sized(Who::TableCbv, len)),
            HeldUse::TableRead => copy.refresh(pass.list, address, len, Ask::sized(Who::TableSrv, len)),
            HeldUse::RootRead { size } => refresh_root_srv(pass.list, copy, address, size, len),
            HeldUse::RootStore { writes } => {
                copy.refresh(pass.list, address, len, Ask::sizeless(Who::RootUav));
                if writes {
                    copy.gpu_writes_sizeless(pass.list, address, len);
                }
            }
        }
        slots.keep(pass.list, &copy.buffer);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WantedBy {
    Bank(usize),
    Binding { at: usize, byte_length: u32 },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WantedCopy {
    pub(super) by: WantedBy,
    pub(super) address: u64,
    pub(super) bytes: u32,
    pub(super) dwords: u32,
    pub(super) now: Option<u64>,
}

impl WantedCopy {
    pub(super) fn room(&self) -> u32 {
        page_room(self.dwords)
    }
}

pub(super) fn page_room(dwords: u32) -> u32 {
    if dwords == 0 { 0 } else { dwords.next_multiple_of(crate::pc_bindless::emit::CBV_DWORDS) }
}

pub(super) struct CardCopy {
    pub(super) bank: usize,
    pub(super) copy: Arc<Shadow>,
    pub(super) block: TitleCbv,
    pub(super) reach: u32,
    pub(super) min: u32,
}

impl CardCopy {
    pub(super) fn make(&self, fills: &mut Fills, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<u64, Failure> {
        let (va, bytes, reach) = (self.block.va(), self.block.bytes(), u64::from(self.reach));
        // Promoted slots use the preallocated list fills, never a draw-time
        // map insertion. Keep GPU copies distinct from upload snapshots.
        let promoted = self.bank >= PcCbvBank::FIRST_PROMO;
        let list = pass.list.id();
        if promoted {
            let held = fills.at(va, bytes);
            if held.card && (held.list, held.address, held.bytes, held.stamps) == (list, va, bytes, rec.stamps)
                && u64::from(held.dwords) * 4 >= reach
            {
                return Ok(held.gpu);
            }
        } else if let Some(&(gpu, room, stamps)) = rec.filled.get(&(va, bytes))
            && stamps == rec.stamps && room >= reach
        {
            return Ok(gpu);
        }
        let room = u64::from(self.block.view_bytes()).max(reach).next_multiple_of(256);
        let left = self.copy.resource_width() - self.copy.buffer_offset(va);
        let miss = InPlaceMiss::of(self.copy.gpu(va), u64::from(bytes), u64::from(self.min), left, reach)
            .unwrap_or(InPlaceMiss::Reach);
        let is_root = matches!(pass.meta.cbv_bank_sources[self.bank], PcCbvBankSource::RootCbv { .. });
        let site = if is_root { CopySite::RootBank } else { CopySite::TableBank };
        let (buffer, offset) = card_padded(rec, pass, &self.copy, (va, u64::from(bytes)), room, miss, site)
            .ok_or(Site::BankUnreadable)?;
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
        if promoted {
            *fills.at(va, bytes) = Filled {
                card: true, list, address: va, bytes, stamps: rec.stamps, dwords: (room / 4) as u32, gpu,
            };
        }
        if !promoted || crate::perf_flags::pc_material_verify() {
            rec.filled.insert((va, bytes), (gpu, room, rec.stamps));
        }
        Ok(gpu)
    }
}

#[derive(Clone, Copy, Default)]
struct Filled {
    card: bool,
    list: u64,
    address: u64,
    bytes: u32,
    dwords: u32,
    stamps: Stamps,
    gpu: u64,
}

pub(super) struct Fills([Filled; FILLS]);

impl Default for Fills {
    fn default() -> Self {
        Self([Filled::default(); FILLS])
    }
}

impl Fills {
    fn at(&mut self, address: u64, bytes: u32) -> &mut Filled {
        let mixed = (address ^ u64::from(bytes) << 40).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &mut self.0[(mixed >> 58) as usize % FILLS]
    }
}

impl NativeState {
    pub(super) fn copy_wanted(&mut self, pass: &Pass<'_>, stamps: Stamps, want: &WantedCopy) -> Result<u64, Failure> {
        let list = pass.list.id();
        let held = *self.fills.at(want.address, want.bytes);
        if !held.card && (held.list, held.address, held.bytes, held.stamps) == (list, want.address, want.bytes, stamps)
            && held.dwords >= want.dwords
        {
            return Ok(held.gpu);
        }
        let bytes = want.bytes as usize;
        let gpu = match want.now {
            Some(from) => unsafe { self.pages.constants(&mut self.tally, pass, from as *const u8, bytes, want.dwords) }?,
            None => self.pages.constants_at_close(&mut self.tally, pass, want.address, bytes, want.dwords)?,
        };
        self.tally.add(Count::CbvCopyBytes, u64::from(want.bytes));
        let filled = Filled { card: false, list, address: want.address, bytes: want.bytes, dwords: want.dwords, stamps, gpu };
        *self.fills.at(want.address, want.bytes) = filled;
        Ok(gpu)
    }
}
