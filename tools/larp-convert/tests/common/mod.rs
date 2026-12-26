pub fn pe_fixture(dlls: &[&str], dll: bool) -> Vec<u8> {
    let mut bytes = vec![0; 0x1200];
    let opt = 0x98;
    let sec = opt + 0xf0;
    bytes[..2].copy_from_slice(b"MZ");
    bytes[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
    bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
    bytes[0x84..0x86].copy_from_slice(&0x8664_u16.to_le_bytes());
    bytes[0x86..0x88].copy_from_slice(&1_u16.to_le_bytes());
    bytes[0x94..0x96].copy_from_slice(&0xf0_u16.to_le_bytes());
    let flags = if dll { 0x2002_u16 } else { 2_u16 };
    bytes[0x96..0x98].copy_from_slice(&flags.to_le_bytes());
    bytes[opt..opt + 2].copy_from_slice(&0x20b_u16.to_le_bytes());
    bytes[opt + 60..opt + 64].copy_from_slice(&0x200_u32.to_le_bytes());
    bytes[opt + 108..opt + 112].copy_from_slice(&16_u32.to_le_bytes());
    bytes[sec..sec + 4].copy_from_slice(b".nvi");
    for (offset, value) in [
        (8, 0x1000_u32),
        (12, 0x1000),
        (16, 0x1000),
        (20, 0x200),
        (36, 0x6000_0020),
    ] {
        bytes[sec + offset..sec + offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    if !dlls.is_empty() {
        bytes[opt + 120..opt + 124].copy_from_slice(&0x1000_u32.to_le_bytes());
        bytes[opt + 124..opt + 128].copy_from_slice(&((dlls.len() as u32 + 1) * 20).to_le_bytes());
    }
    for (idx, dll_name) in dlls.iter().enumerate() {
        let desc = 0x200 + idx * 20;
        let offset = idx as u32 * 0x80;
        let thunk = 0x1200 + offset;
        bytes[desc..desc + 4].copy_from_slice(&thunk.to_le_bytes());
        bytes[desc + 16..desc + 20].copy_from_slice(&(thunk + 16).to_le_bytes());
        bytes[desc + 12..desc + 16].copy_from_slice(&(thunk + 32).to_le_bytes());
        let raw = 0x400 + offset as usize;
        let symbol = u64::from(thunk + 72);
        bytes[raw..raw + 8].copy_from_slice(&symbol.to_le_bytes());
        bytes[raw + 16..raw + 24].copy_from_slice(&symbol.to_le_bytes());
        bytes[raw + 32..raw + 32 + dll_name.len()].copy_from_slice(dll_name.as_bytes());
        bytes[raw + 74..raw + 79].copy_from_slice(b"Dummy");
    }
    bytes
}

pub fn subrender_title_fixture(characteristics: u32, arrays: u32) -> Vec<u8> {
    let mut title = pe_fixture(&["larp_hal.dll"], false);
    title[0x86..0x88].copy_from_slice(&2_u16.to_le_bytes());
    let sec = 0x1b0;
    title[sec..sec + 5].copy_from_slice(b".nvsr");
    for (offset, value) in [
        (8, 0x40_u32),
        (12, 0x2000),
        (16, 0x200),
        (20, 0x1200),
        (36, characteristics),
    ] {
        title[sec + offset..sec + offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    title.resize(0x1400, 0);
    title[0x1200..0x1208].copy_from_slice(b"NVISR01\0");
    title[0x1208..0x120c].copy_from_slice(&8_u32.to_le_bytes());
    title[0x120c..0x1210].copy_from_slice(&arrays.to_le_bytes());
    title
}

pub fn sga_title_fixture() -> Vec<u8> {
    let mut title = pe_fixture(&["larp_hal.dll"], false);
    title[0x44a..0x454].copy_from_slice(b"nvi_sga_a1");
    title
}

pub fn sga_hal_fixture(symbol: &str) -> Vec<u8> {
    let mut hal = pe_fixture(&[], true);
    let opt = 0x98;
    let dir = 0x400;
    for (offset, word) in [
        (opt + 112, 0x1200_u32),
        (opt + 116, 0x100),
        (dir + 16, 1),
        (dir + 20, 1),
        (dir + 24, 1),
        (dir + 28, 0x1230),
        (dir + 32, 0x1240),
        (dir + 36, 0x1250),
        (0x430, 0x1400),
        (0x440, 0x1260),
    ] {
        hal[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    hal[0x460..0x460 + symbol.len()].copy_from_slice(symbol.as_bytes());
    hal[0x600] = 0xc3;
    hal
}
