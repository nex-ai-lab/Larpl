use super::Feed;

pub(in crate::emit) use larp_shader_abi::emit::rr::{
    RR_RAW_ALPHA as ALPHA, RR_RAW_CULL as CULL, RR_RAW_MATERIAL as MATERIAL,
    RR_RAW_OPAQUE as OPAQUE, RR_RAW_OPAQUE_SSR as OPAQUE_SSR,
    RR_RAW_WATER as WATER, RR_RAW_WATER_SSR as WATER_SSR,
};
pub use larp_shader_abi::emit::rr::{RR_RAW, RrRaw, rr_raw};
pub(super) const RR_RAW_TAG: u64 = 0x5252_5f52_4157_0001;

thread_local! {
    static RR_RAW_SCOPE: std::cell::Cell<Option<RrRaw>> = const { std::cell::Cell::new(None) };
}

pub(in crate::emit) fn with_rr_raw<R>(raw: RrRaw, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&RR_RAW_SCOPE, Some(raw), f)
}

pub(in crate::emit) fn scoped_rr_raw(hash: u64) -> Option<RrRaw> {
    let raw = RR_RAW_SCOPE.get()?;
    if raw == RrRaw::HASHED {
        return RrRaw::hashed_output(hash).then_some(raw);
    }
    rr_raw(hash).then_some(RrRaw {
        keep: if hash == CULL { raw.keep & 0xfff } else { 0 },
    })
}

pub(super) fn feed_rr_raw(hash: u64, f: &mut Feed) -> bool {
    let Some(raw) = scoped_rr_raw(hash) else {
        return false;
    };
    f.u64(RR_RAW_TAG);
    if hash == CULL || raw == RrRaw::HASHED {
        f.u32(u32::from(raw.keep));
    }
    true
}

pub(in crate::emit) const DITHER: [usize; 8] = [
    0x334c, 0x3408, 0x34b8, 0x3730, 0x37dc, 0x3a68, 0x3b14, 0x3bc4,
];

#[derive(Clone, Copy)]
pub(in crate::emit) struct Prepass {
    pub frame: (usize, u8),
    pub constants: usize,
    pub table: usize,
    pub cvt: [usize; 2],
}

pub(in crate::emit) fn prepass(hash: u64) -> Option<Prepass> {
    Some(match hash {
        OPAQUE => Prepass {
            frame: (0x19dc, 56),
            constants: 0x1960,
            table: 0x1aac,
            cvt: [0x1abc, 0x1ab8],
        },
        WATER => Prepass {
            frame: (0x654, 4),
            constants: 0x5c8,
            table: 0x6dc,
            cvt: [0x6e8, 0x6ec],
        },
        WATER_SSR => Prepass {
            frame: (0x7b0, 26),
            constants: 0x74c,
            table: 0x80c,
            cvt: [0x818, 0x81c],
        },
        _ => return None,
    })
}


#[derive(Clone, Copy)]
pub(in crate::emit) struct HashedPrepass {
    pub pixels: [(usize, u8); 2],
    pub attempt: (usize, u8),
    pub frame: (usize, u8),
    pub table: usize,
    pub cvt: [usize; 2],
}

pub(in crate::emit) fn hashed_prepass(hash: u64) -> Option<HashedPrepass> {
    Some(match hash {
        OPAQUE_SSR => HashedPrepass {
            pixels: [(0x195c, 25), (0x1964, 26)],
            attempt: (0x1ac8, 29),
            frame: (0x1a3c, 64),
            table: 0x1ae8,
            cvt: [0x1af8, 0x1af4],
        },
        ALPHA => HashedPrepass {
            pixels: [(0x0858, 31), (0x0860, 30)],
            attempt: (0x09c8, 61),
            frame: (0x0944, 8),
            table: 0x09e4,
            cvt: [0x09f0, 0x09f4],
        },
        WATER => HashedPrepass {
            pixels: [(0x130, 4), (0x13c, 5)],
            attempt: (0x6c0, 25),
            frame: (0x654, 4),
            table: 0x6dc,
            cvt: [0x6e8, 0x6ec],
        },
        WATER_SSR => HashedPrepass {
            pixels: [(0x130, 4), (0x13c, 5)],
            attempt: (0x7f0, 27),
            frame: (0x7b0, 26),
            table: 0x80c,
            cvt: [0x818, 0x81c],
        },
        _ => return None,
    })
}
