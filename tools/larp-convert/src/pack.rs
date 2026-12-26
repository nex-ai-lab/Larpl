use std::{
    collections::HashSet,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, ensure};

pub const SHADER_DATA: &str = "cache/shaders/shaders.data";
pub const SHADER_INDEX: &str = "cache/shaders/shaders.index";
pub const TEXTURE_PACK: &str = "cache/nvtex/pack.nvtex";

pub fn shaders(root: &Path) -> Result<usize> {
    let mut data = File::open(root.join(SHADER_DATA)).context("opening shaders.data")?;
    let mut index =
        BufReader::new(File::open(root.join(SHADER_INDEX)).context("opening shaders.index")?);
    let data_len = data.metadata()?.len();
    let index_len = index.get_ref().metadata()?.len();
    let mut data_header = [0; 52];
    let mut index_header = [0; 52];
    data.read_exact(&mut data_header)
        .context("reading shaders.data header")?;
    index
        .read_exact(&mut index_header)
        .context("reading shaders.index header")?;
    ensure!(
        &data_header[..16] == b"larp packdata\0\0\0",
        "shaders.data magic mismatch"
    );
    ensure!(
        &index_header[..16] == b"larp packidx\0\0\0\0",
        "shaders.index magic mismatch"
    );
    ensure!(
        data_header[16..20] == 1_u32.to_le_bytes() && data_header[16..] == index_header[16..],
        "shader pack version or scope mismatch"
    );
    ensure!(
        index_len > 52 && (index_len - 52).is_multiple_of(52),
        "shaders.index is empty or has a partial record"
    );

    let mut keys = HashSet::new();
    let mut item = [0; 52];
    let mut header = [0; 48];
    for row in 0..(index_len - 52) / 52 {
        index
            .read_exact(&mut item)
            .with_context(|| format!("reading shader index row {row}"))?;
        ensure!(
            crc32fast::hash(&item[..48]).to_le_bytes() == item[48..52],
            "shader index row {row} CRC mismatch"
        );
        let offset = read_u64(&item[32..40]);
        let len = u32::from_le_bytes(item[40..44].try_into()?);
        ensure!(
            len > 0
                && len <= 512 << 20
                && offset >= 52
                && offset
                    .checked_add(48 + u64::from(len))
                    .is_some_and(|end| end <= data_len),
            "shader index row {row} points outside shaders.data or has invalid payload length"
        );
        data.seek(SeekFrom::Start(offset))?;
        data.read_exact(&mut header)?;
        ensure!(
            &header[..4] == b"LPKR"
                && header[4..36] == item[..32]
                && header[36..44] == item[40..48]
                && crc32fast::hash(&header[..44]).to_le_bytes() == header[44..48],
            "shader index row {row} does not match the data record at {offset:#x}"
        );
        let key: [u8; 32] = item[..32].try_into()?;
        keys.insert(key);
    }
    Ok(keys.len())
}

pub const MEMORY_PACK: &str = "assets/nvds.pack";
pub const MEMORY_INDEX: &str = "assets/nvds.index";

pub fn check_version(path: &Path, v2: bool) -> Result<()> {
    let mut magic = [0; 8];
    File::open(path)?.read_exact(&mut magic)?;
    ensure!(&magic == if v2 { b"NVTEX2\0\0" } else { b"NVTEX1\0\0" }, "NVTEX magic mismatch");
    Ok(())
}

fn pc_header(header: &[u8; 64], stride: u64) -> Result<(u64,u64)> {
    let count = read_u64(&header[8..16]);
    let end = read_u64(&header[16..24]);
    let len = read_u64(&header[24..32]);
    ensure!(count > 0 && end > 64 && count.checked_mul(stride) == Some(len),
        "invalid DirectStorage pack header");
    Ok((end, len))
}

pub fn memory(root: &Path) -> Result<()> {
    let mut pack = File::open(root.join(MEMORY_PACK))?;
    let mut index = File::open(root.join(MEMORY_INDEX))?;
    let mut a = [0; 64];
    let mut b = [0; 64];
    pack.read_exact(&mut a)?;
    index.read_exact(&mut b)?;
    ensure!(a == b && &a[..8] == b"NVDS1\0\0\0", "NVDS1 headers differ or magic mismatch");
    let (end, len) = pc_header(&a, 64)?;
    ensure!(end == pack.metadata()?.len() && len.checked_add(64) == Some(index.metadata()?.len()),
        "NVDS1 length mismatch");
    Ok(())
}

pub fn textures(root: &Path) -> Result<()> {
    let mut file = File::open(root.join(TEXTURE_PACK)).context("opening pack.nvtex")?;
    let mut header = [0; 64];
    file.read_exact(&mut header)
        .context("reading NVTEX1 header")?;
    if &header[..8] == b"NVTEX2\0\0" {
        let (end, len) = pc_header(&header, 84)?;
        ensure!(end.checked_add(len) == Some(file.metadata()?.len()), "NVTEX2 length mismatch");
        return Ok(());
    }
    ensure!(
        &header[..8] == b"NVTEX1\0\0" && header[8..12] == 1_u32.to_le_bytes(),
        "NVTEX1 magic or version mismatch"
    );
    let count = read_u64(&header[16..24]);
    let offset = read_u64(&header[24..32]);
    let len = read_u64(&header[32..40]);
    ensure!(
        count != 0
            && offset >= 64
            && count.checked_mul(160).and_then(|n| n.checked_add(12)) == Some(len)
            && offset.checked_add(len) == Some(file.metadata()?.len()),
        "invalid NVTEX1 index range/count"
    );
    file.seek(SeekFrom::Start(offset))?;
    let mut index = [0; 12];
    file.read_exact(&mut index)?;
    ensure!(
        &index[..4] == b"NVIX" && read_u64(&index[4..]) == count,
        "invalid NVTEX1 index header"
    );
    Ok(())
}

fn read_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("fixed-width pack field"))
}
