#![cfg(any(windows, test))]
//! M6.1 title entries. Ring destinations are opaque write leases. All staging,
//! snapshots and callback buffers are ordinary CPU memory.

const HEADER_LEN: usize = 0xf8;
const FRAME_LEN: usize = 0x2a8;
const ITEM_LEN: usize = 0x90;
const COUNT: usize = 0x9ff00cc;
const HISTORY: usize = 0xa01ada8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadbackSite {
    /// The selection and unsuccessful-open branch at 2bc4b8e.
    DispatchResults,
    /// The read lease retained by 3dc0bf in the object at +138.
    CachedVolume,
}

#[derive(Debug, Eq, PartialEq)]
pub enum RingError {
    WriteLock,
    MissingCpuSeed,
    Staging,
    Readback,
}

#[derive(Debug)]
pub struct WriteLease<Token> {
    pub token: Token,
    pub capacity: usize,
}

/// A host must select the same member/generation as the title. The token never
/// becomes a CPU slice. A successful close with bytes performs one destination
/// copy followed by unlock. A close with None just releases the lease.
pub trait RingHost {
    type Token;

    fn open_write(&mut self, ring: usize) -> Option<WriteLease<Self::Token>>;
    /// Fill from the CPU-owned backing established at allocation and refreshed
    /// on publication for this member. Must never source the GPU upload mapping.
    fn seed_write(&mut self, lease: &WriteLease<Self::Token>, bytes: &mut [u8]) -> bool;
    fn close_write(&mut self, lease: WriteLease<Self::Token>, bytes: Option<&[u8]>);
}

/// Read sources are fence-complete READBACK mappings. A failed dispatch open
/// preserves the retail no-copy path. An existing cached lease must remain
/// readable until close, even if a newer generation completes first.
pub trait ReadbackSlot {
    fn open_dispatch(&mut self, object: usize, ring: usize) -> Option<usize>;
    fn copy_completed(&mut self, site: ReadbackSite, token: usize, out: &mut [u8]) -> bool;
    fn close_readback(&mut self, site: ReadbackSite, token: usize);
}

/// Callees retained from the retail entries. Scratch pointers in this enum
/// always name CPU memory owned by the caller for the duration of the call.
#[derive(Clone, Copy, Debug)]
enum Call {
    InitTls,
    HeaderScalar(usize),
    HeaderMid(*mut u8),
    CameraOrigin(*mut u8),
    CameraTarget(*mut u8),
    CameraScale(*mut u8),
    ActiveMember(usize),
    BindHeader(usize, usize, *const u8),
    Replay,
    ViewTexture,
    ItemBase(usize, *mut u8),
    FindItem(u32),
    ItemDetail(*mut u8, usize),
    RebaseVolume(*mut u8),
    UpdateFrame(u32),
    SkipFrame,
    FrameScalar,
    UpdateVolume(usize, usize, u8),
    VolumeIndex(u32, u32),
    FinishVolume(usize),
}

trait Title {
    fn load<const N: usize>(&mut self, address: usize) -> [u8; N];
    fn store(&mut self, address: usize, bytes: &[u8]);
    fn copy_from_cpu(&mut self, address: usize, out: &mut [u8]);
    fn call(&mut self, call: Call) -> usize;
    fn tls_vector(&mut self) -> usize;
    fn direct_tls(&mut self) -> usize;
    fn image(&self, rva: usize) -> usize;

    fn byte(&mut self, address: usize) -> u8 {
        self.load::<1>(address)[0]
    }
    fn word(&mut self, address: usize) -> u16 {
        u16::from_le_bytes(self.load(address))
    }
    fn dword(&mut self, address: usize) -> u32 {
        u32::from_le_bytes(self.load(address))
    }
    fn qword(&mut self, address: usize) -> usize {
        usize::from_le_bytes(self.load(address))
    }
    fn float(&mut self, address: usize) -> f32 {
        f32::from_bits(self.dword(address))
    }
    fn int_float(&mut self, address: usize) -> f32 {
        self.dword(address) as i32 as f32
    }
    fn put_byte(&mut self, address: usize, value: u8) {
        self.store(address, &[value]);
    }
    fn put_dword(&mut self, address: usize, value: u32) {
        self.store(address, &value.to_le_bytes());
    }
    fn put_float(&mut self, address: usize, value: f32) {
        self.put_dword(address, value.to_bits());
    }
}

// The retail image uses VRC[P]SS/PS followed by fused refinement. Preserve
// the estimate rather than substituting an exactly rounded division.
fn reciprocal_estimate(value: f32) -> f32 {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};
    // SAFETY: x86-64 guarantees SSE.
    unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(value))) }
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(bytes: &mut [u8], offset: usize, value: f32) {
    put_u32(bytes, offset, value.to_bits());
}

fn copy_cpu(t: &mut impl Title, out: &mut [u8], offset: usize, address: usize, len: usize) {
    t.copy_from_cpu(t.image(address), &mut out[offset..offset + len]);
}

// Item and frame leases can overlap. Take ownership, including through
// reentrant title calls, and retain only bounded scratch on each worker.
thread_local! {
    static SCRATCH: std::cell::RefCell<[Vec<u8>; 2]> =
        const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

struct Scratch(Vec<u8>);

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}
impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if self.0.capacity() <= 512 * 1024 {
            let _ = SCRATCH.try_with(|pool| {
                let mut pool = pool.borrow_mut();
                if let Some(slot) = pool.iter_mut().min_by_key(|v| v.capacity())
                    && self.0.capacity() > slot.capacity()
                {
                    *slot = std::mem::take(&mut self.0);
                }
            });
        }
    }
}

fn staging(len: usize) -> Result<Scratch, RingError> {
    let mut bytes = SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        pool.iter_mut()
            .filter(|v| v.capacity() >= len)
            .min_by_key(|v| v.capacity())
            .map(std::mem::take)
            .unwrap_or_default()
    });
    // All call sites fully seed/copy the span before using it.
    bytes
        .try_reserve_exact(len.saturating_sub(bytes.len()))
        .map_err(|_| RingError::Staging)?;
    bytes.resize(len, 0);
    Ok(Scratch(bytes))
}

#[repr(align(16))]
struct Vector([u8; 16]);

fn floats(bytes: [u8; 16]) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

const TLS_INDEX: usize = 0x6e08b2c;

fn ensure_tls(t: &mut impl Title) -> bool {
    let vector = t.tls_vector();
    let index = t.dword(t.image(TLS_INDEX)) as usize;
    let tls = t.qword(vector + index * 8);
    if t.byte(tls + 8) == 0 {
        t.call(Call::InitTls);
        true
    } else {
        false
    }
}

fn header_tail(t: &mut impl Title, data: &mut [u8; HEADER_LEN]) {
    let tick = t.dword(t.image(0xabbef40));
    put_u32(data, 0x74, 0);
    put_f32(data, 0x78, 1.0);
    put_f32(
        data,
        0x7c,
        (f64::from(tick) * f64::from_bits(0x3f79_bc65_c28f_5c29)) as f32,
    );
    let mut origin = Vector([0; 16]);
    let mut target = Vector([0; 16]);
    let mut scale = Vector([0; 16]);
    t.call(Call::CameraOrigin(origin.0.as_mut_ptr()));
    t.call(Call::CameraTarget(target.0.as_mut_ptr()));
    let previous = floats(origin.0);
    let target = floats(target.0);
    t.call(Call::CameraScale(scale.0.as_mut_ptr()));
    let scale_lanes = floats(scale.0);
    let projected = std::array::from_fn::<_, 2, _>(|i| {
        let estimate = reciprocal_estimate(scale_lanes[i]);
        let residual = estimate.mul_add(scale_lanes[i], -1.0);
        residual.mul_add(estimate, -estimate) * (target[i] - previous[i])
    });
    t.call(Call::CameraOrigin(origin.0.as_mut_ptr()));
    data[0x84..0x8c].copy_from_slice(&origin.0[..8]);
    put_f32(data, 0x8c, projected[0]);
    put_f32(data, 0x90, projected[1]);
    t.call(Call::CameraScale(origin.0.as_mut_ptr()));
    data[0x80..0x84].copy_from_slice(&origin.0[..4]);
    copy_cpu(t, data, 0xac, 0x9588b24, 32);
    copy_cpu(t, data, 0x94, 0xab83e78, 8);
    for (offset, value) in [(0x9c, 1.0), (0xa0, 5.0), (0xa4, 0.0), (0xa8, 0.0)] {
        put_f32(data, offset, value);
    }
    if t.byte(t.image(0x6ba7bfc)) != 1 {
        let pair = t.load::<8>(t.image(0xab4b590));
        let last = t.load::<4>(t.image(0xab4b58c));
        let third = t.load::<4>(t.image(0xab4b598));
        t.store(t.image(0x8f23554), &last);
        t.store(t.image(0x8f2354c), &pair[..4]);
        t.store(t.image(0x8f23550), &pair[4..]);
        t.store(t.image(0x8f2355c), &third);
        data[0xcc..0xd4].copy_from_slice(&pair);
        data[0xd4..0xd8].copy_from_slice(&third);
        data[0xd8..0xdc].copy_from_slice(&last);
    } else {
        copy_cpu(t, data, 0xcc, 0x8f2354c, 8);
        copy_cpu(t, data, 0xd4, 0x8f2355c, 4);
        copy_cpu(t, data, 0xd8, 0x8f23554, 4);
    }
    for (offset, value) in [
        (0xdc, 0.5),
        (0xe0, 0.01),
        (0xe4, 0.2),
        (0xe8, 3.0),
        (0xec, 0.5),
        (0xf0, 0.6),
        (0xf4, 0.4),
    ] {
        put_f32(data, offset, value);
    }
    let flags = u32::from_le_bytes(data[..4].try_into().unwrap());
    put_u32(
        data,
        0,
        flags | (u32::from(t.byte(t.image(0x8f23558))) << 3) | 4,
    );
}

fn ff9680(t: &mut impl Title, host: &mut impl RingHost) -> Result<(), RingError> {
    let ring = t.qword(t.image(0x8f05dc8));
    ensure_tls(t);
    let tls = t.direct_tls();
    let lease = host.open_write(ring).ok_or(RingError::WriteLock)?;
    if lease.capacity < HEADER_LEN {
        host.close_write(lease, None);
        return Err(RingError::Staging);
    }
    let mut data = [0; HEADER_LEN];
    put_u32(&mut data, 0, u32::from(t.byte(t.image(0x6ba7bfd))));
    put_f32(&mut data, 4, 1.5);
    put_f32(&mut data, 8, 0.4);
    copy_cpu(t, &mut data, 0x10, 0x6ba7c00, 4);
    copy_cpu(t, &mut data, 0x14, 0x6ba7c04, 4);
    let scalar_context = t.qword(t.image(0x92e32c8));
    put_u32(
        &mut data,
        0x18,
        t.call(Call::HeaderScalar(scalar_context)) as u32,
    );
    t.call(Call::HeaderMid(data.as_mut_ptr()));
    header_tail(t, &mut data);
    ensure_tls(t);
    host.close_write(lease, Some(&data));
    if ensure_tls(t) {
        ensure_tls(t);
    }
    let ring = t.qword(t.image(0x8f05dc8));
    let context = t.qword(tls + 0x12a8);
    let member = t.call(Call::ActiveMember(ring)) as u32 as usize;
    let member = t.qword(ring + member * 8);
    if member != 0 && t.word(member + 0x12).wrapping_sub(1) < t.word(t.image(0xa943ab8)) {
        t.put_byte(context + 0x121a4, 1);
        t.call(Call::BindHeader(context, member, [0xff; 6].as_ptr()));
    }
    t.call(Call::Replay);
    Ok(())
}

fn positive_reciprocal(value: f32) -> f32 {
    if value > 0.0 { 1.0 / value } else { 0.0 }
}

// 1f51ac-1f5555, with the view lookup at 1f5440 in its original position.
fn frame_header(t: &mut impl Title, data: &mut [u8]) {
    for (out, address, len) in [
        (0x00, COUNT, 4),
        (0x04, 0x9ff82d4, 4),
        (0x08, 0xabce284, 4),
        (0x0c, 0x9ff82d8, 4),
        (0x10, 0x9ff82e0, 16),
        (0x20, 0x9ff82dc, 4),
        (0x24, 0x9ff0000, 4),
        (0x28, 0x9ff82f0, 48),
        (0x58, 0xa01ad48, 12),
        (0x64, 0x9ff000c, 4),
        (0x6c, 0x9ff0014, 8),
        (0x78, 0x9ff0020, 12),
    ] {
        copy_cpu(t, data, out, address, len);
    }
    let degrees = f32::from_bits(0x3c8efa35);
    for (out, address) in [(0x68, 0x9ff0010), (0x74, 0x9ff001c), (0x84, 0x9ff002c)] {
        put_f32(data, out, t.float(t.image(address)) * degrees);
    }
    let secondary = t.qword(t.image(0x9ff82c0));
    let height = if secondary == 0 {
        0.0
    } else {
        t.float(secondary + 0x24)
    };
    let minimum = t.float(t.image(0x9ff0114));
    // MAXSS returns its second operand on equality or unordered input.
    put_f32(data, 0x88, if minimum > height { minimum } else { height });
    let flags = u32::from(t.byte(t.image(0xa01ad41))) * 2
        + u32::from(t.byte(t.image(0x9ff0004))) * 4
        + u32::from(t.byte(t.image(0x9ff0005))) * 8;
    put_u32(data, 0x8c, flags);
    copy_cpu(t, data, 0x90, 0x999f0c0, 4);
    if t.byte(t.image(0xa01ad40)) == 1 {
        put_u32(data, 0x8c, flags | 1);
    }
    let scale = t.float(t.image(0x9feffcc));
    for i in 0..3 {
        let value = t.float(t.image(0x9feffc0 + i * 4));
        put_f32(data, 0x94 + i * 4, scale * value);
        put_f32(data, 0xa0 + i * 4, value);
    }
    for (out, address, len) in [
        (0xb0, 0x9feffd4, 8),
        (0xb8, 0x9ff0040, 8),
        (0xc4, 0x9ff0058, 4),
        (0xc8, 0x9ff0060, 8),
        (0xd4, 0x9fefff0, 12),
    ] {
        copy_cpu(t, data, out, address, len);
    }
    for (out, address) in [(0xac, 0x9feffdc), (0xc0, 0x9ff0050), (0xd0, 0x9ff0070)] {
        put_f32(data, out, positive_reciprocal(t.float(t.image(address))));
    }
    let texture = t.call(Call::ViewTexture);
    let far = t.float(t.image(0x9ff0034));
    let start = t.int_float(t.image(0x9e74d90));
    let end = t.int_float(t.image(0x99aa7c8));
    let near = t.float(t.image(0x9ff0030));
    put_f32(data, 0xe0, far);
    put_f32(
        data,
        0xe4,
        if near < far { 1.0 / (far - near) } else { 0.0 },
    );
    copy_cpu(t, data, 0xe8, 0x9ff0038, 4);
    put_f32(data, 0xf4, start);
    put_f32(data, 0x100, end - start);
    let mut span_x = 0.0;
    for i in 0..2 {
        let start = t.int_float(t.image(0x99aa7b8 + i * 4));
        let span = t.int_float(t.image(0x99aa7c0 + i * 4)) - start;
        put_f32(data, 0xec + i * 4, start);
        put_f32(data, 0xf8 + i * 4, span);
        put_f32(data, 0x104 + i * 4, 1.0 / span);
        let half_texel = if texture == 0 {
            0.0
        } else {
            0.5 / f32::from(t.word(texture + 0x38 + i * 2))
        };
        put_f32(data, 0x10c + i * 4, half_texel);
        if i == 0 {
            span_x = span;
        }
    }
    put_f32(data, 0x114, (end - start) / span_x);
    copy_cpu(t, data, 0x118, 0x9feffd0, 4);
    copy_cpu(t, data, 0x11c, 0x9ff009c, 4);
}

fn rebase(t: &mut impl Title, data: &mut [u8], offset: usize) {
    t.call(Call::RebaseVolume(data[offset..offset + 0x60].as_mut_ptr()));
}

fn frame_volumes(t: &mut impl Title, data: &mut [u8]) {
    let selected = usize::from(t.byte(t.image(0x9ff02e9)));
    copy_cpu(t, data, 0x128, 0x9ff0338 + selected * 0x60, 0x60);
    copy_cpu(t, data, 0x1e8, 0x9ff03f8, 0x60);
    let secondary = t.qword(t.image(0x9ff82c0));
    if secondary == 0 {
        for offset in [0x248, 0x188] {
            for i in 0..6 {
                put_u32(data, offset + i * 4, 0x7eff_ffff);
            }
            for i in 6..9 {
                put_u32(data, offset + i * 4, 1);
            }
            for i in 9..14 {
                put_f32(data, offset + i * 4, 1.0);
            }
            data[offset + 0x5f] |= 0x80;
        }
    } else {
        let blend = t.float(secondary + 0x819c);
        let selected = usize::from(t.byte(secondary + 0x1f9));
        let source = secondary + 0x248 + selected * 0x60;
        if blend >= 0.0 {
            t.copy_from_cpu(source, &mut data[0x248..0x2a8]);
            put_f32(data, 0x124, blend);
            copy_cpu(t, data, 0x188, 0xa01ae9c, 0x60);
            rebase(t, data, 0x188);
            put_u32(data, 0x120, 0);
        } else {
            t.copy_from_cpu(source, &mut data[0x188..0x1e8]);
            put_u32(data, 0x120, t.dword(secondary + 0x819c) ^ 0x8000_0000);
            copy_cpu(t, data, 0x248, 0xa01af5c, 0x60);
            rebase(t, data, 0x248);
            put_u32(data, 0x124, 0);
        }
    }
}

fn fill_frame(t: &mut impl Title, frames: &mut [u8], items: &mut [u8]) -> Result<(), RingError> {
    frame_header(t, frames);
    let mut index = 0;
    while index < t.dword(t.image(COUNT)) as usize {
        let item = items
            .get_mut(index * ITEM_LEN..(index + 1) * ITEM_LEN)
            .ok_or(RingError::Staging)?;
        let array = t.qword(t.image(0x9ff00d0));
        let source = t.qword(array + index * 8);
        t.call(Call::ItemBase(source, item.as_mut_ptr()));
        let id = t.dword(source + 8);
        let detail = t.call(Call::FindItem(id));
        if detail != 0 {
            t.call(Call::ItemDetail(item.as_mut_ptr(), detail));
        }
        index += 1;
    }
    frame_volumes(t, frames);
    frames.copy_within(..FRAME_LEN, FRAME_LEN);
    copy_cpu(t, frames, 0x33c, HISTORY, 0x214);
    for offset in [0x3d0, 0x430, 0x4f0, 0x490] {
        rebase(t, frames, offset);
    }
    t.store(t.image(HISTORY), &frames[0x94..FRAME_LEN]);
    let len = t.dword(t.image(COUNT)) as usize * ITEM_LEN;
    let destination = t.qword(t.image(0xa01afc0));
    if len != 0 && destination == 0 {
        return Err(RingError::Staging);
    }
    t.store(destination, items.get(..len).ok_or(RingError::Staging)?);
    if t.byte(t.image(0x9feffb2)) != 0 || t.byte(t.image(0x9feffb0)) != 0 {
        frames.copy_within(..FRAME_LEN, FRAME_LEN);
        put_u32(frames, 0x3c4, 0);
    }
    Ok(())
}

fn staged_pair<H: RingHost>(
    host: &mut H,
    lease: &WriteLease<H::Token>,
    len: usize,
) -> Result<Scratch, RingError> {
    if len > lease.capacity {
        return Err(RingError::Staging);
    }
    let mut bytes = staging(len)?;
    if len != 0 && !host.seed_write(lease, &mut bytes) {
        return Err(RingError::MissingCpuSeed);
    }
    Ok(bytes)
}

fn ring_1f50b0(t: &mut impl Title, host: &mut impl RingHost) -> Result<(), RingError> {
    if t.qword(t.image(0xa01ad60)) == 0 {
        return Ok(());
    }
    let ring = t.qword(t.image(0xa01ad68));
    if ring == 0 {
        return Ok(());
    }
    let item_lease = host.open_write(ring);
    let previous = t.qword(t.image(0xa01afc0));
    let half_len = t.dword(t.image(COUNT)) as usize * ITEM_LEN;
    let (item_lease, mut items) = match item_lease {
        Some(lease) => match staged_pair(host, &lease, half_len * 2) {
            Ok(bytes) => (Some(lease), bytes),
            Err(error) => {
                host.close_write(lease, None);
                return Err(error);
            }
        },
        // At zero count the retail item copies transfer no bytes and unlock
        // of the failed Map is a no-op. The frame lock still runs.
        None if half_len == 0 => (None, Scratch(Vec::new())),
        None => return Err(RingError::WriteLock),
    };
    if previous != 0 && half_len != 0 {
        t.copy_from_cpu(previous, &mut items[half_len..]);
    }
    let ring = t.qword(t.image(0xa01ad60));
    let Some(frame_lease) = host.open_write(ring) else {
        if let Some(lease) = item_lease {
            host.close_write(lease, (previous != 0 && half_len != 0).then_some(&items));
        }
        return Err(RingError::WriteLock);
    };
    let result = staged_pair(host, &frame_lease, 2 * FRAME_LEN).and_then(|mut frames| {
        fill_frame(t, &mut frames, &mut items[..half_len])?;
        Ok(frames)
    });
    if let Some(lease) = item_lease {
        host.close_write(lease, result.as_ref().ok().map(|_| &items[..]));
    }
    host.close_write(frame_lease, result.as_deref().ok());
    result.map(|_| ())
}

fn upload_volume(
    t: &mut impl Title,
    host: &mut impl RingHost,
    object: usize,
    count_offset: usize,
    ring_offset: usize,
    published_offset: usize,
) -> Result<(), RingError> {
    t.put_dword(object + published_offset, 0);
    let count = t.dword(object + count_offset);
    if count == 0 {
        return Ok(());
    }
    t.put_dword(object + published_offset, count);
    let ring = t.qword(object + ring_offset);
    let lease = host.open_write(ring).ok_or(RingError::WriteLock)?;
    // The title re-reads the count after locking, and the source is embedded
    // normal memory. Stage the active prefix only.
    let len = t.dword(object + count_offset) as usize * 100;
    let bytes = if len <= lease.capacity {
        staging(len)
    } else {
        Err(RingError::Staging)
    };
    let result = bytes.map(|mut bytes| {
        t.copy_from_cpu(object + count_offset + 4, &mut bytes);
        bytes
    });
    host.close_write(lease, result.as_deref().ok());
    result.map(|_| ())
}

fn cached_volume(
    t: &mut impl Title,
    host: &mut impl ReadbackSlot,
    object: usize,
) -> Result<(), RingError> {
    let record = object + 0x138;
    if t.qword(record) == 0 {
        return Ok(());
    }
    let ring = t.qword(object + 0x130);
    let index = volume_index(t, ring);
    let metadata = t.qword(object + 0x180);
    let destination = t.qword(object + 0x240);
    let bytes = t.load::<16>(metadata + index);
    t.store(object + 0x230, &bytes);
    let result = if destination == 0 {
        Ok(())
    } else {
        let member = t.qword(ring);
        let len = (u32::from(t.word(member + 0xc)) & 0xfff).wrapping_mul(t.dword(member + 8));
        copy_readback(
            t,
            host,
            ReadbackSite::CachedVolume,
            record,
            destination,
            len as usize,
        )
    };
    host.close_readback(ReadbackSite::CachedVolume, record);
    t.store(record, &[0; 8]);
    result
}

fn volume_index(t: &mut impl Title, ring: usize) -> usize {
    let frame = t.dword(ring + 0x4c);
    let flags = t.dword(ring + 0x54);
    (t.call(Call::VolumeIndex(flags, frame)) as u32).wrapping_shl(4) as usize
}

fn update_volume(t: &mut impl Title, object: usize, active: bool, reuse: bool, select: u8) {
    if active {
        let flags = t.dword(object);
        if t.call(Call::UpdateFrame(flags)) as u8 != 0 {
            let frame = t.dword(object + 0x8180);
            let previous = t.dword(object + 0x8184);
            t.put_byte(object + 0x817f, u8::from(frame == previous));
            ensure_tls(t);
            let tls = t.direct_tls();
            let frame_source = if t.byte(tls + 0x12d8) & 6 == 0 {
                t.image(0xabce29c)
            } else {
                t.qword(t.image(0xabce2a8))
            };
            let frame = t.dword(frame_source);
            t.put_dword(object + 0x8180, frame);
        }
    }
    if t.call(Call::SkipFrame) as u8 != 0 {
        t.put_dword(object + 0x1f4, 0);
        return;
    }
    let time = t.call(Call::FrameScalar) as u32;
    if !active {
        t.put_dword(object + 0x1f0, time);
        let index = t.byte(object + 0x1f8);
        t.put_byte(object + 0x1f9, select ^ index);
        return;
    }
    t.put_dword(object + 0x1f4, time);
    let index = t.byte(object + 0x1f8);
    let retained = if reuse {
        let bytes = t.load::<0x60>(object + 0x248 + usize::from(index) * 0x60);
        t.store(object + 0x248 + usize::from(index ^ 1) * 0x60, &bytes);
        index
    } else {
        t.put_byte(object + 0x1f8, index ^ 1);
        index ^ 1
    };
    t.call(Call::UpdateVolume(
        object,
        object + 0x248 + usize::from(retained) * 0x60,
        1,
    ));
    let selected = select ^ t.byte(object + 0x1f8);
    t.put_byte(object + 0x1f9, selected);
    let toggle = t.byte(object + 0x1fa) ^ 1;
    t.put_byte(object + 0x1fa, toggle);
    let old = t.load::<0xc0>(object + 0x308);
    t.store(object + 0x368, &old);
    let selected = t.load::<0x60>(object + 0x248 + usize::from(selected) * 0x60);
    t.store(object + 0x308, &selected);
    let quantize = t.byte(t.image(0x9ff0006)) == 1;
    let size = t.float(t.image(0x9ff0008)) * t.float(object + 0x81bc);
    let half = size * -0.5;
    let inverse = if quantize {
        let estimate = reciprocal_estimate(size);
        let residual = size.mul_add(estimate, -1.0);
        (-residual).mul_add(estimate, estimate)
    } else {
        0.0
    };
    for i in 0..3 {
        let packed = t.dword(object + 0x18 + i * 4);
        let low = f32::from_bits(0x4b00_0000 | (packed & 0xffff));
        let high = f32::from_bits(0x5300_0000 | (packed >> 16)) - f32::from_bits(0x5300_0080);
        let position = half.mul_add(low + high, t.float(object + 0x40 + i * 4));
        let position = if quantize {
            (position * inverse).floor() * size
        } else {
            position
        };
        t.put_float(object + 0x308 + i * 4, position);
    }
    t.put_float(object + 0x338, size);
    t.put_float(object + 0x33c, 1.0 / size);
}

fn ring_1f48c0(
    t: &mut impl Title,
    host: &mut (impl RingHost + ReadbackSlot),
    object: usize,
    active: u8,
    reuse: u8,
    select: u8,
) -> Result<(), RingError> {
    update_volume(t, object, active != 0, reuse != 0, select);
    let flags = t.byte(object + 0x1fb) | t.byte(object + 4);
    t.put_byte(object + 0x1fb, flags);
    t.put_byte(object + 4, 0);
    for offset in [0x248, 0x2a8, 0x308, 0x368, 0x3c8] {
        let flags = t.byte(object + 0x1fb);
        t.call(Call::UpdateVolume(object, object + offset, flags));
    }
    let position = t.load::<12>(object + 0x80);
    t.store(object + 0x1fc, &position);
    upload_volume(t, host, object, 0x434, 0x208, 0x218)?;
    upload_volume(t, host, object, 0x1d3c, 0x210, 0x21c)?;
    cached_volume(t, host, object)?;
    let ring = t.qword(object + 0x130);
    if ring != 0 {
        let index = usize::from(t.byte(object + 0x1f8));
        let position = t.load::<12>(object + 0x248 + index * 0x60);
        let offset = volume_index(t, ring);
        let base = t.qword(object + 0x180);
        let mut row = [0; 16];
        row[..12].copy_from_slice(&position);
        row[12..].copy_from_slice(&position[..4]);
        t.store(base + offset, &row);
    }
    t.call(Call::FinishVolume(object));
    Ok(())
}

fn copy_readback(
    t: &mut impl Title,
    host: &mut impl ReadbackSlot,
    site: ReadbackSite,
    token: usize,
    destination: usize,
    len: usize,
) -> Result<(), RingError> {
    if len == 0 {
        return Ok(());
    }
    let mut bytes = staging(len)?;
    if !host.copy_completed(site, token, &mut bytes) {
        return Err(RingError::Readback);
    }
    t.store(destination, &bytes);
    Ok(())
}

fn ring_2bc4b30(
    t: &mut impl Title,
    host: &mut impl ReadbackSlot,
    object: usize,
) -> Result<(), RingError> {
    if t.byte(object + 0xd2) != 0 {
        return Ok(());
    }
    ensure_tls(t);
    let ring = t.qword(object + 0x68);
    let result = if let Some(token) = host.open_dispatch(object, ring) {
        let len = t.dword(object + 0xc4) as usize * 4;
        let destination = t.qword(object + 0xc8);
        let result = copy_readback(
            t,
            host,
            ReadbackSite::DispatchResults,
            token,
            destination,
            len,
        );
        host.close_readback(ReadbackSite::DispatchResults, token);
        result
    } else {
        Ok(())
    };
    t.put_byte(object + 0xd0, 0);
    result
}

#[cfg(windows)]
mod native {
    use super::*;
    use std::sync::OnceLock;

    /// All callbacks are synchronous. A successful open writes the token and
    /// capacity and write-only destination out parameters. A close consumes
    /// one token. On write close, a null source means unlock without publishing.
    /// A non-null source is the CPU staging already copied to the destination.
    /// The close refreshes the CPU seed from that source and unlocks the member.
    /// It must not access the upload mapping.
    #[repr(C)]
    pub struct NativeRingHost {
        /// Base of the validated retail image, including title globals.
        pub title_base: usize,
        /// Resolve the original direct TLS-slot-zero instructions using the
        /// image's selected TLS mode. The static bake remaps them to the
        /// title's allocated Windows TLS index.
        pub direct_tls: unsafe extern "win64" fn() -> usize,
        pub open_write: unsafe extern "win64" fn(usize, *mut usize, *mut usize, *mut *mut u8) -> u8,
        pub seed_write: unsafe extern "win64" fn(usize, *mut u8, usize) -> u8,
        pub close_write: unsafe extern "win64" fn(usize, *const u8, usize),
        pub open_dispatch: unsafe extern "win64" fn(usize, usize, *mut usize) -> u8,
        pub copy_completed: unsafe extern "win64" fn(ReadbackSite, usize, *mut u8, usize) -> u8,
        pub close_readback: unsafe extern "win64" fn(ReadbackSite, usize),
    }

    static HOST: OnceLock<NativeRingHost> = OnceLock::new();

    /// Install the native host before making any of the entrypoints reachable.
    ///
    /// # Safety
    /// The title base must name the exact image in the detour manifest. All
    /// call targets, global storage and host callbacks must remain valid for
    /// the process lifetime and support the title's calling threads. The host
    /// must uphold the leases, CPU-only seed and fence-complete read contracts.
    pub unsafe fn install(host: NativeRingHost) -> Result<(), NativeRingHost> {
        HOST.set(host)
    }

    struct Backend(&'static NativeRingHost);

    struct NativeWrite {
        handle: usize,
        destination: *mut u8,
    }

    impl RingHost for Backend {
        type Token = NativeWrite;

        fn open_write(&mut self, ring: usize) -> Option<WriteLease<Self::Token>> {
            let mut handle = 0;
            let mut capacity = 0;
            let mut destination = std::ptr::null_mut();
            // SAFETY: configuration is installed before entry, and out pointers are live.
            let opened =
                unsafe { (self.0.open_write)(ring, &mut handle, &mut capacity, &mut destination) };
            (opened != 0).then_some(WriteLease {
                token: NativeWrite {
                    handle,
                    destination,
                },
                capacity,
            })
        }

        fn seed_write(&mut self, lease: &WriteLease<Self::Token>, bytes: &mut [u8]) -> bool {
            // SAFETY: this is a live lease and the output is ordinary CPU staging.
            unsafe { (self.0.seed_write)(lease.token.handle, bytes.as_mut_ptr(), bytes.len()) != 0 }
        }

        fn close_write(&mut self, lease: WriteLease<Self::Token>, bytes: Option<&[u8]>) {
            let (source, len) = bytes.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
            // SAFETY: the host guarantees a write-only destination covering the leased capacity.
            // The source belongs to independent CPU staging. No reference to the destination
            // is formed, and it is used only as the destination of this single copy.
            unsafe {
                if len != 0 {
                    if len > lease.capacity || lease.token.destination.is_null() {
                        (self.0.close_write)(lease.token.handle, std::ptr::null(), 0);
                        crate::m6_bridge::fatal(
                            "write destination null or smaller than publish span",
                        );
                    }
                    std::ptr::copy_nonoverlapping(source, lease.token.destination, len);
                    std::arch::x86_64::_mm_sfence();
                }
                (self.0.close_write)(lease.token.handle, source, len);
            }
        }
    }

    impl ReadbackSlot for Backend {
        fn open_dispatch(&mut self, object: usize, ring: usize) -> Option<usize> {
            let mut token = 0;
            // SAFETY: title object and ring are live and token is a valid out parameter.
            let opened = unsafe { (self.0.open_dispatch)(object, ring, &mut token) };
            (opened != 0).then_some(token)
        }

        fn copy_completed(&mut self, site: ReadbackSite, token: usize, out: &mut [u8]) -> bool {
            // SAFETY: the token or embedded record remains live and out is CPU staging.
            unsafe { (self.0.copy_completed)(site, token, out.as_mut_ptr(), out.len()) != 0 }
        }

        fn close_readback(&mut self, site: ReadbackSite, token: usize) {
            // SAFETY: the caller has stopped consuming this live lease.
            unsafe { (self.0.close_readback)(site, token) };
        }
    }

    struct Retail(&'static NativeRingHost);

    impl Title for Retail {
        fn load<const N: usize>(&mut self, address: usize) -> [u8; N] {
            // SAFETY: each instruction-verified address names CPU-readable title memory.
            unsafe { (address as *const [u8; N]).read_unaligned() }
        }

        fn store(&mut self, address: usize, bytes: &[u8]) {
            if !bytes.is_empty() {
                // SAFETY: the source is Rust staging. The verified destination names CPU memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len())
                };
            }
        }

        fn copy_from_cpu(&mut self, address: usize, out: &mut [u8]) {
            if !out.is_empty() {
                // SAFETY: the verified source is title CPU memory. The output is Rust staging.
                unsafe {
                    std::ptr::copy_nonoverlapping(address as *const u8, out.as_mut_ptr(), out.len())
                };
            }
        }

        fn call(&mut self, call: Call) -> usize {
            macro_rules! invoke {
                ($addr:expr, $ty:ty $(, $arg:expr)*) => {{
                    // SAFETY: the image was validated before installation.
                    // The declarations below use each retail helper's Win64 ABI.
                    let entry: $ty = unsafe { std::mem::transmute(self.0.title_base + $addr) };
                    unsafe { entry($($arg),*) }
                }};
            }
            match call {
                Call::InitTls => invoke!(0x55db994, unsafe extern "win64" fn()),
                Call::HeaderScalar(context) => {
                    return invoke!(0xff9850, unsafe extern "win64" fn(usize) -> f32, context)
                        .to_bits() as usize;
                }
                Call::HeaderMid(out) => invoke!(0xff9f70, unsafe extern "win64" fn(*mut u8), out),
                Call::CameraOrigin(out) => {
                    invoke!(0x22edd0, unsafe extern "win64" fn(*mut u8), out)
                }
                Call::CameraTarget(out) => {
                    invoke!(0x22ede0, unsafe extern "win64" fn(*mut u8), out)
                }
                Call::CameraScale(out) => {
                    invoke!(0x52d3bf0, unsafe extern "win64" fn(*mut u8, u32), out, 1)
                }
                Call::ActiveMember(ring) => {
                    return invoke!(0x4e6cf90, unsafe extern "win64" fn(usize) -> u32, ring)
                        as usize;
                }
                Call::BindHeader(context, member, desc) => invoke!(
                    0x4dbce00,
                    unsafe extern "win64" fn(usize, u16, usize, *const u8, u16),
                    context,
                    0,
                    member,
                    desc,
                    0x101
                ),
                Call::Replay => invoke!(0x4fa8650, unsafe extern "win64" fn(u32), 0x10),
                Call::ViewTexture => {
                    return invoke!(0x50ce160, unsafe extern "win64" fn(u32) -> usize, 1);
                }
                Call::ItemBase(source, out) => invoke!(
                    0x1f59c0,
                    unsafe extern "win64" fn(usize, *mut u8),
                    source,
                    out
                ),
                Call::FindItem(id) => {
                    return invoke!(0x27aa70, unsafe extern "win64" fn(u32) -> usize, id);
                }
                Call::ItemDetail(out, detail) => invoke!(
                    0x1f5930,
                    unsafe extern "win64" fn(*mut u8, usize),
                    out,
                    detail
                ),
                Call::RebaseVolume(out) => {
                    invoke!(0x50b92e0, unsafe extern "win64" fn(*mut u8), out)
                }
                Call::UpdateFrame(flags) => {
                    return invoke!(0x1f4e60, unsafe extern "win64" fn(u32) -> u8, flags) as usize;
                }
                Call::SkipFrame => {
                    return invoke!(0x1f4e70, unsafe extern "win64" fn() -> u8) as usize;
                }
                Call::FrameScalar => {
                    return invoke!(0xd9f8e0, unsafe extern "win64" fn() -> f32).to_bits() as usize;
                }
                Call::UpdateVolume(object, field, flags) => invoke!(
                    0x50b9200,
                    unsafe extern "win64" fn(usize, usize, u8),
                    object,
                    field,
                    flags
                ),
                Call::VolumeIndex(flags, frame) => {
                    return invoke!(
                        0x4f244b0,
                        unsafe extern "win64" fn(u32, u32) -> u32,
                        flags,
                        frame
                    ) as usize;
                }
                Call::FinishVolume(object) => {
                    invoke!(0x50b9340, unsafe extern "win64" fn(usize), object)
                }
            }
            0
        }

        fn image(&self, rva: usize) -> usize {
            self.0.title_base + rva
        }

        fn direct_tls(&mut self) -> usize {
            // SAFETY: the initializer supplies the accessor for the active TLS mode.
            unsafe { (self.0.direct_tls)() }
        }

        fn tls_vector(&mut self) -> usize {
            let vector: usize;
            // SAFETY: Win64 GS:58 contains the thread's TLS vector pointer.
            unsafe {
                std::arch::asm!("mov {}, gs:[0x58]", out(reg) vector, options(nostack, readonly, preserves_flags))
            };
            vector
        }
    }

    fn run(entry: impl FnOnce(&mut Retail, &mut Backend) -> Result<(), RingError>) {
        let Some(host) = HOST.get() else {
            crate::m6_bridge::fatal("missing ring host");
        };
        if let Err(error) = entry(&mut Retail(host), &mut Backend(host)) {
            crate::m6_bridge::fatal(format_args!("ring boundary {error:?}"));
        }
    }

    /// # Safety
    /// Must be invoked with the title suspended from the retail instruction
    /// stream at the designated entry, after host installation.
    pub unsafe extern "win64" fn m6_ring_rmw_ff9680() {
        crate::m6_bridge::entry(0, || {
            run(ff9680);
        });
    }

    /// # Safety
    /// Same title-state and host requirements as m6_ring_rmw_ff9680.
    pub unsafe extern "win64" fn m6_ring_rmw_1f50b0() {
        crate::m6_bridge::entry(1, || {
            run(ring_1f50b0);
        });
    }

    /// # Safety
    /// Object must be the live title instance passed at retail entry 2bc4b30.
    pub unsafe extern "win64" fn m6_ring_rmw_2bc4b30(object: usize) {
        crate::m6_bridge::entry(2, || {
            run(|title, host| ring_2bc4b30(title, host, object));
        });
    }

    /// # Safety
    /// Object and flags must be the values passed at retail entry 1f48c0.
    pub unsafe extern "win64" fn m6_ring_rmw_1f48c0(
        object: usize,
        active: u8,
        reuse: u8,
        select: u8,
    ) {
        crate::m6_bridge::entry(3, || {
            run(|title, host| ring_1f48c0(title, host, object, active, reuse, select));
        });
    }
}

#[cfg(windows)]
pub use native::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::RefCell,
        collections::{BTreeMap, VecDeque},
        rc::Rc,
    };

    const OBJECT: usize = 0x100000;
    const RING: usize = 0x200000;
    const MEMBER: usize = 0x300000;
    const OUTPUT: usize = 0x400000;
    const METADATA: usize = 0x500000;
    const GPU_MEMORY: usize = 0x600000;
    const COMMAND: usize = 0x700000;
    const TLS: usize = 0x800000;
    const CPU_ITEMS: usize = 0x900000;
    const ITEM_ARRAY: usize = 0xa00000;

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Open(usize),
        Seed(usize, usize),
        Publish(usize, usize),
        Unlock(usize),
        OpenDispatch(usize, usize),
        Read(ReadbackSite, usize, usize),
        Close(ReadbackSite, usize),
        Call(&'static str, usize),
    }
    type Events = Rc<RefCell<Vec<Event>>>;

    struct Cpu {
        mem: BTreeMap<usize, u8>,
        title_base: usize,
        events: Events,
        scalar: f32,
        skip: bool,
        update: bool,
        texture: usize,
    }

    impl Cpu {
        fn new(events: Events) -> Self {
            let mut cpu = Self {
                mem: BTreeMap::new(),
                title_base: 0,
                events,
                scalar: 2.0,
                skip: false,
                update: false,
                texture: 0,
            };
            cpu.pointer(0x100, TLS);
            cpu.put_byte(TLS + 8, 1);
            cpu
        }
        fn pointer(&mut self, address: usize, value: usize) {
            self.store(address, &value.to_le_bytes());
        }
        fn check(address: usize, len: usize) {
            assert!(
                len == 0 || address + len <= GPU_MEMORY || address >= GPU_MEMORY + 0x10000,
                "CPU access to the write-only GPU mapping"
            );
        }
    }

    impl Title for Cpu {
        fn load<const N: usize>(&mut self, address: usize) -> [u8; N] {
            let mut bytes = [0; N];
            self.copy_from_cpu(address, &mut bytes);
            bytes
        }
        fn store(&mut self, address: usize, bytes: &[u8]) {
            Self::check(address, bytes.len());
            for (i, byte) in bytes.iter().copied().enumerate() {
                self.mem.insert(address + i, byte);
            }
        }
        fn copy_from_cpu(&mut self, address: usize, out: &mut [u8]) {
            Self::check(address, out.len());
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = *self.mem.get(&(address + i)).unwrap_or(&0);
            }
        }
        fn direct_tls(&mut self) -> usize {
            self.qword(0x100)
        }

        fn tls_vector(&mut self) -> usize {
            0x100
        }
        fn image(&self, rva: usize) -> usize {
            self.title_base + rva
        }
        fn call(&mut self, call: Call) -> usize {
            let (kind, arg, result) = match call {
                Call::InitTls => {
                    self.put_byte(TLS + 8, 1);
                    ("tls", 0, 0)
                }
                Call::HeaderScalar(ctx) => ("header_scalar", ctx, 3.0f32.to_bits() as usize),
                Call::HeaderMid(out) => {
                    // SAFETY: the callback receives the full CPU header record.
                    unsafe { out.add(0x1c).write_bytes(0x5a, 0x58) };
                    ("header_mid", 0, 0)
                }
                Call::CameraOrigin(out) | Call::CameraTarget(out) | Call::CameraScale(out) => {
                    let (kind, values) = match call {
                        Call::CameraOrigin(_) => ("origin", [1.0f32, 2.0, 3.0, 4.0]),
                        Call::CameraTarget(_) => ("target", [3.0f32, 6.0, 0.0, 0.0]),
                        _ => ("scale", [2.0f32, 4.0, 1.0, 1.0]),
                    };
                    // SAFETY: the callback receives a 16-byte CPU vector.
                    unsafe { out.cast::<[f32; 4]>().write_unaligned(values) };
                    (kind, 0, 0)
                }
                Call::ActiveMember(ring) => ("active", ring, 0),
                Call::BindHeader(ctx, member, data) => {
                    assert_eq!(ctx, COMMAND);
                    // SAFETY: the literal six-byte descriptor is live for this call.
                    assert_eq!(
                        unsafe { data.cast::<[u8; 6]>().read_unaligned() },
                        [0xff; 6]
                    );
                    ("bind", member, 0)
                }
                Call::Replay => ("replay", 0x10, 0),
                Call::ViewTexture => ("texture", 1, self.texture),
                Call::ItemBase(source, out) => {
                    // SAFETY: ITEM_LEN bytes are live in the CPU item array.
                    unsafe { out.write_bytes(0x12, ITEM_LEN) };
                    ("item", source, 0)
                }
                Call::FindItem(id) => ("find", id as usize, if id == 7 { MEMBER } else { 0 }),
                Call::ItemDetail(out, detail) => {
                    // SAFETY: the callback receives a live CPU item record.
                    unsafe { out.add(3).write(0x99) };
                    ("detail", detail, 0)
                }
                Call::RebaseVolume(out) => {
                    // SAFETY: the callback receives a live CPU volume descriptor.
                    unsafe { out.add(0xc).write(0x42) };
                    ("rebase", 0, 0)
                }
                Call::UpdateFrame(flags) => ("update", flags as usize, self.update as usize),
                Call::SkipFrame => ("skip", 0, self.skip as usize),
                Call::FrameScalar => ("scalar", 0, self.scalar.to_bits() as usize),
                Call::UpdateVolume(obj, field, flags) => {
                    assert_eq!(obj, OBJECT);
                    ("volume", (field - obj) * 256 + usize::from(flags), 0)
                }
                Call::VolumeIndex(flags, frame) => ("index", flags as usize, frame as usize & 1),
                Call::FinishVolume(obj) => ("finish", obj, 0),
            };
            self.events.borrow_mut().push(Event::Call(kind, arg));
            result
        }
    }

    struct Host {
        open: VecDeque<Option<WriteLease<usize>>>,
        seed: u8,
        seed_available: bool,
        writes: Vec<(usize, Vec<u8>)>,
        dispatch: Option<usize>,
        readback: Vec<u8>,
        events: Events,
    }

    impl Host {
        fn new(events: Events) -> Self {
            Self {
                open: VecDeque::new(),
                seed: 0x29,
                seed_available: true,
                writes: vec![],
                dispatch: None,
                readback: vec![],
                events,
            }
        }
        fn lease(&mut self, token: usize, capacity: usize) {
            self.open.push_back(Some(WriteLease { token, capacity }));
        }
    }
    impl RingHost for Host {
        type Token = usize;

        fn open_write(&mut self, ring: usize) -> Option<WriteLease<Self::Token>> {
            self.events.borrow_mut().push(Event::Open(ring));
            self.open.pop_front().unwrap_or(None)
        }
        fn seed_write(&mut self, lease: &WriteLease<Self::Token>, bytes: &mut [u8]) -> bool {
            self.events
                .borrow_mut()
                .push(Event::Seed(lease.token, bytes.len()));
            bytes.fill(self.seed);
            self.seed_available
        }
        fn close_write(&mut self, lease: WriteLease<Self::Token>, bytes: Option<&[u8]>) {
            if let Some(bytes) = bytes {
                assert!(bytes.len() <= lease.capacity);
                assert!(!self.writes.iter().any(|(token, _)| *token == lease.token));
                self.writes.push((lease.token, bytes.to_vec()));
                self.events
                    .borrow_mut()
                    .push(Event::Publish(lease.token, bytes.len()));
            }
            self.events.borrow_mut().push(Event::Unlock(lease.token));
        }
    }
    impl ReadbackSlot for Host {
        fn open_dispatch(&mut self, object: usize, ring: usize) -> Option<usize> {
            self.events
                .borrow_mut()
                .push(Event::OpenDispatch(object, ring));
            self.dispatch
        }
        fn copy_completed(&mut self, site: ReadbackSite, token: usize, out: &mut [u8]) -> bool {
            self.events
                .borrow_mut()
                .push(Event::Read(site, token, out.len()));
            let Some(source) = self.readback.get(..out.len()) else {
                return false;
            };
            out.copy_from_slice(source);
            true
        }
        fn close_readback(&mut self, site: ReadbackSite, token: usize) {
            self.events.borrow_mut().push(Event::Close(site, token));
        }
    }

    fn setup() -> (Cpu, Host, Events) {
        let events = Events::default();
        (Cpu::new(events.clone()), Host::new(events.clone()), events)
    }

    // Run-length encoded outputs from executing the retail entry bytes with
    // instrumented title callees, as documented in the M6.1 receipt.
    const HEADER_LIVE: &str = concat!(
        "011c0101040001c0013f01cd02cc013e0e000240585a06000180013f0700014002000180",
        "013f0300014002ff017f01bf02ff017f01bf0a000180013f020001a00140280001050106",
        "010701080109010a010b010c010d010e010f011001010102010301040300013f010a01d7",
        "0123013c01cd01cc014c013e020002400300013f019a01990119013f01cd02cc013e",
    );
    const HEADER_CACHED: &str = concat!(
        "011c0101040001c0013f01cd02cc013e0e000240585a06000180013f0700014002000180",
        "013f0300014002ff017f01bf02ff017f01bf0a000180013f020001a001403b00013f010a",
        "01d70123013c01cd01cc014c013e020002400300013f019a01990119013f01cd02cc013e",
    );
    const FRAMES_HISTORY: &str = concat!(
        "0102f90001200141020001a00141040001cd02cc013d01cd01cc014c013d140008296000",
        "03ff017e03ff017e03ff017e03ff017e03ff017e03ff017e010103000101030001010500",
        "0180013f02000180013f02000180013f02000180013f02000180013f272901a9600003ff",
        "017e03ff017e03ff017e03ff017e03ff017e03ff017e0101030001010300010105000180",
        "013f02000180013f02000180013f02000180013f02000180013f272901a901029300a076",
        "01425f7601425f7601425f7601425376",
    );
    const ITEMS: &str = concat!("03120199ff121d12ff342134",);
    const FRAMES_RESET: &str = concat!(
        "0102f90001200141020001a00141040001cd02cc013d01cd01cc014c013d140008296000",
        "03ff017e03ff017e03ff017e03ff017e03ff017e03ff017e010103000101030001010500",
        "0180013f02000180013f02000180013f02000180013f02000180013f272901a9600003ff",
        "017e03ff017e03ff017e03ff017e03ff017e03ff017e0101030001010300010105000180",
        "013f02000180013f02000180013f02000180013f02000180013f272901a90102f9000120",
        "0141020001a00141040001cd02cc013d01cd01cc014c013d14000829600003ff017e03ff",
        "017e03ff017e03ff017e03ff017e03ff017e0101030001010300010105000180013f0200",
        "0180013f02000180013f02000180013f02000180013f272901a9600003ff017e03ff017e",
        "03ff017e03ff017e03ff017e03ff017e0101030001010300010105000180013f02000180",
        "013f02000180013f02000180013f02000180013f272901a9",
    );
    const DISPATCH: &str = concat!("010b010c010d010e010f0110011101120100",);
    const DISPATCH_FLAG: &str = concat!("0100",);
    const CACHED: &str = concat!("01010102010301040105010601070108",);
    const CACHED_METADATA: &str = concat!("1052",);
    const VOLUME_META: &str =
        concat!("010101020103010401050106010701080109010a010b010c0101010201030104",);
    const VOLUME_FIRST: &str = concat!("64a1",);
    const VOLUME_SECOND: &str = concat!("c8b2",);
    fn retail_bytes(actual: &[u8], encoded: &str) {
        let mut offset = 0;
        for run in encoded.as_bytes().chunks_exact(4) {
            let hex = |digits: &[u8]| {
                u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap()
            };
            let len = usize::from(hex(&run[..2]));
            let byte = hex(&run[2..]);
            for &value in &actual[offset..offset + len] {
                assert_eq!(value, byte, "retail byte mismatch at {offset:#x}");
                offset += 1;
            }
        }
        assert_eq!(actual.len(), offset);
    }

    #[test]
    fn m6_staging_keeps_overlapping_buffers_disjoint_and_reuses_released_bytes() {
        SCRATCH.with(|pool| *pool.borrow_mut() = Default::default());
        let mut first = staging(512).unwrap();
        first.fill(0xab);
        let ptr = first.as_ptr();
        let second = staging(128).unwrap();
        assert_ne!(ptr, second.as_ptr());
        drop(first);
        let next = staging(256).unwrap();
        assert_eq!(next.as_ptr(), ptr);
        assert_eq!(next.len(), 256);
        assert_ne!(next.as_ptr(), second.as_ptr());
    }

    #[test]
    fn ff9680_header_bytes_and_callbacks() {
        for frozen in [0, 1] {
            let (mut cpu, mut host, trace) = setup();
            host.lease(GPU_MEMORY, HEADER_LEN);
            cpu.pointer(0x8f05dc8, RING);
            cpu.pointer(RING, MEMBER);
            cpu.pointer(TLS + 0x12a8, COMMAND);
            cpu.put_byte(TLS + 8, 0);
            cpu.store(MEMBER + 0x12, &[1, 0]);
            cpu.store(0xa943ab8, &[1, 0]);
            cpu.put_byte(0x6ba7bfc, frozen);
            cpu.put_byte(0x6ba7bfd, 0x10);
            cpu.put_byte(0x8f23558, 0x21);
            cpu.store(
                0xab4b58c,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            );
            assert_eq!(ff9680(&mut cpu, &mut host), Ok(()));
            retail_bytes(
                &host.writes[0].1,
                if frozen == 0 {
                    HEADER_LIVE
                } else {
                    HEADER_CACHED
                },
            );
            assert_eq!(cpu.byte(COMMAND + 0x121a4), 1);
            assert_eq!(
                *trace.borrow(),
                [
                    Event::Call("tls", 0),
                    Event::Open(RING),
                    Event::Call("header_scalar", 0),
                    Event::Call("header_mid", 0),
                    Event::Call("origin", 0),
                    Event::Call("target", 0),
                    Event::Call("scale", 0),
                    Event::Call("origin", 0),
                    Event::Call("scale", 0),
                    Event::Publish(GPU_MEMORY, HEADER_LEN),
                    Event::Unlock(GPU_MEMORY),
                    Event::Call("active", RING),
                    Event::Call("bind", MEMBER),
                    Event::Call("replay", 0x10)
                ]
            );
        }
    }

    fn assert_secondary_volume(
        blend: f32,
        heap_offset: usize,
        history_offset: usize,
        history_rva: usize,
    ) {
        let (mut cpu, mut host, _) = setup();
        cpu.title_base = 0x1_4000_0000;
        let mut secondary = vec![0; 0x81d0].into_boxed_slice();
        let heap = secondary.as_ptr() as usize;
        let record = std::array::from_fn::<_, 0x60, _>(|i| 0x80 | i as u8);
        secondary[0x1f9] = 1;
        secondary[0x248..0x2a8].fill(0x31);
        secondary[0x2a8..0x308].copy_from_slice(&record);
        secondary[0x819c..0x81a0].copy_from_slice(&blend.to_le_bytes());
        cpu.store(heap, &secondary);
        cpu.store(cpu.image(history_rva), &[0x57; 0x60]);
        // Poison the address an accidental second image rebase would read.
        cpu.store(cpu.image(heap + 0x2a8), &[0xee; 0x60]);
        cpu.pointer(cpu.image(0x9ff82c0), heap);
        cpu.pointer(cpu.image(0xa01ad60), RING);
        cpu.pointer(cpu.image(0xa01ad68), RING + 8);
        host.lease(GPU_MEMORY, 0);
        host.lease(GPU_MEMORY + 1, 2 * FRAME_LEN);

        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Ok(()));
        let frame = &host.writes[1].1;
        assert_eq!(&frame[heap_offset..heap_offset + 0x60], &record);
        let mut history = [0x57; 0x60];
        history[0xc] = 0x42; // RebaseVolume callback in the test host.
        assert_eq!(&frame[history_offset..history_offset + 0x60], &history);
    }

    #[test]
    fn secondary_volume_reads_absolute_heap_for_nonnegative_blend() {
        assert_secondary_volume(0.5, 0x248, 0x188, 0xa01ae9c);
    }

    #[test]
    fn secondary_volume_reads_absolute_heap_for_negative_blend() {
        assert_secondary_volume(-0.5, 0x188, 0x248, 0xa01af5c);
    }

    #[test]
    fn secondary_volume_reads_absolute_heap_for_unordered_blend() {
        assert_secondary_volume(f32::NAN, 0x188, 0x248, 0xa01af5c);
    }

    #[test]
    fn boot3_volume_1f48c0_then_items_and_frame_1f50b0() {
        let (mut cpu, mut host, trace) = setup();
        cpu.pointer(OBJECT + 0x208, RING + 16);
        cpu.pointer(OBJECT + 0x210, RING + 24);
        cpu.put_dword(OBJECT + 0x434, 1);
        cpu.put_dword(OBJECT + 0x1d3c, 1);
        cpu.pointer(0xa01ad60, RING);
        cpu.pointer(0xa01ad68, RING + 8);
        cpu.pointer(0xa01afc0, CPU_ITEMS);
        cpu.pointer(0x9ff00d0, ITEM_ARRAY);
        cpu.pointer(ITEM_ARRAY, MEMBER);
        cpu.put_dword(COUNT, 1);
        host.lease(GPU_MEMORY, 100);
        host.lease(GPU_MEMORY + 1, 100);
        host.lease(GPU_MEMORY + 2, 2 * ITEM_LEN);
        host.lease(GPU_MEMORY + 3, 2 * FRAME_LEN);
        ring_1f48c0(&mut cpu, &mut host, OBJECT, 0, 0, 1).unwrap();
        assert_eq!(cpu.qword(0xa01ad60), RING);
        assert_eq!(cpu.qword(0xa01ad68), RING + 8);
        ring_1f50b0(&mut cpu, &mut host).unwrap();
        let seeds: Vec<_> = trace
            .borrow()
            .iter()
            .filter_map(|event| match event {
                Event::Seed(token, len) => Some((*token, *len)),
                _ => None,
            })
            .collect();
        assert_eq!(
            seeds,
            [
                (GPU_MEMORY + 2, 2 * ITEM_LEN),
                (GPU_MEMORY + 3, 2 * FRAME_LEN)
            ]
        );
        assert_eq!(host.writes.len(), 4);
        assert_eq!(host.writes[3].1[0x2a7], 0xa9);
    }

    #[test]
    fn frame_history_clone_masks_callbacks_and_order() {
        for (blend, reset) in [
            (None, false),
            (None, true),
            (Some(0.5), false),
            (Some(-0.5), false),
            (Some(f32::NAN), false),
        ] {
            let (mut cpu, mut host, trace) = setup();
            let items = GPU_MEMORY;
            let frame = GPU_MEMORY + 1;
            host.lease(items, ITEM_LEN * 4);
            host.lease(frame, 2 * FRAME_LEN);
            cpu.pointer(0xa01ad60, RING);
            cpu.pointer(0xa01ad68, RING + 8);
            cpu.pointer(0xa01afc0, CPU_ITEMS);
            cpu.put_dword(COUNT, 2);
            cpu.put_dword(0x99aa7c0, 10);
            cpu.put_dword(0x99aa7c4, 20);
            cpu.pointer(0x9ff00d0, ITEM_ARRAY);
            cpu.pointer(ITEM_ARRAY, MEMBER);
            cpu.pointer(ITEM_ARRAY + 8, MEMBER + 0x100);
            cpu.put_dword(MEMBER + 8, 7);
            cpu.put_dword(MEMBER + 0x108, 8);
            cpu.store(CPU_ITEMS, &[0x34; 2 * ITEM_LEN]);
            cpu.store(HISTORY, &[0x76; 0x214]);
            cpu.put_byte(0x9feffb2, u8::from(reset));
            if let Some(blend) = blend {
                cpu.pointer(0x9ff82c0, OBJECT);
                cpu.put_float(OBJECT + 0x819c, blend);
                cpu.store(OBJECT + 0x248, &[0x2b; 0x60]);
                cpu.store(0xa01ae9c, &[0x15; 0x60]);
                cpu.store(0xa01af5c, &[0x39; 0x60]);
            }
            let old_history = cpu.load::<0x214>(HISTORY);
            assert_eq!(ring_1f50b0(&mut cpu, &mut host), Ok(()));
            let mut expected_items = [0x12; 4 * ITEM_LEN];
            expected_items[3] = 0x99;
            expected_items[2 * ITEM_LEN..].fill(0x34);
            assert_eq!(host.writes[0], (items, expected_items.to_vec()));
            assert_eq!(
                cpu.load::<{ ITEM_LEN * 2 }>(CPU_ITEMS),
                expected_items[..2 * ITEM_LEN]
            );
            let frames = &host.writes[1].1;
            if blend.is_none() {
                retail_bytes(frames, if reset { FRAMES_RESET } else { FRAMES_HISTORY });
                retail_bytes(&host.writes[0].1, ITEMS);
            }
            let first = &frames[..FRAME_LEN];
            assert_eq!(cpu.load::<0x214>(HISTORY), first[0x94..]);
            match blend {
                None => {
                    assert_eq!(first[0x2a7], 0xa9);
                    assert_eq!(first[0x1e7], 0xa9);
                }
                Some(blend) if blend >= 0.0 => {
                    assert_eq!(first[0x248], 0x2b);
                    assert_eq!(first[0x194], 0x42);
                }
                Some(_) => {
                    assert_eq!(first[0x188], 0x2b);
                    assert_eq!(first[0x254], 0x42);
                }
            }
            let mut expected_clone = first.to_vec();
            if reset {
                expected_clone[0x11c..0x120].fill(0);
            } else {
                expected_clone[0x94..].copy_from_slice(&old_history);
                for at in [0x3d0, 0x430, 0x4f0, 0x490] {
                    expected_clone[at - FRAME_LEN + 0xc] = 0x42;
                }
            }
            assert_eq!(&frames[FRAME_LEN..], expected_clone);
            let events = trace.borrow();
            assert_eq!(
                &events[..5],
                [
                    Event::Open(RING + 8),
                    Event::Seed(items, ITEM_LEN * 4),
                    Event::Open(RING),
                    Event::Seed(frame, 2 * FRAME_LEN),
                    Event::Call("texture", 1)
                ]
            );
            assert_eq!(
                &events[5..10],
                [
                    Event::Call("item", MEMBER),
                    Event::Call("find", 7),
                    Event::Call("detail", MEMBER),
                    Event::Call("item", MEMBER + 0x100),
                    Event::Call("find", 8)
                ]
            );
            assert_eq!(
                &events[events.len() - 4..],
                [
                    Event::Publish(items, ITEM_LEN * 4),
                    Event::Unlock(items),
                    Event::Publish(frame, 2 * FRAME_LEN),
                    Event::Unlock(frame)
                ]
            );
        }
    }

    #[test]
    fn dispatch_readback_gate_open_failure_and_exact_copy() {
        let (mut cpu, mut host, trace) = setup();
        cpu.pointer(OBJECT + 0x68, RING);
        cpu.pointer(OBJECT + 0xc8, OUTPUT);
        cpu.put_dword(OBJECT + 0xc4, 2);
        cpu.put_byte(OBJECT + 0xd0, 1);
        cpu.put_byte(OBJECT + 0xd2, 1);
        assert_eq!(ring_2bc4b30(&mut cpu, &mut host, OBJECT), Ok(()));
        assert_eq!(cpu.byte(OBJECT + 0xd0), 1);
        assert!(trace.borrow().is_empty());
        cpu.put_byte(OBJECT + 0xd2, 0);
        assert_eq!(ring_2bc4b30(&mut cpu, &mut host, OBJECT), Ok(()));
        assert_eq!(cpu.byte(OBJECT + 0xd0), 0);
        assert_eq!(*trace.borrow(), [Event::OpenDispatch(OBJECT, RING)]);
        trace.borrow_mut().clear();
        host.dispatch = Some(GPU_MEMORY);
        host.readback = (11..20).collect();
        assert_eq!(ring_2bc4b30(&mut cpu, &mut host, OBJECT), Ok(()));
        retail_bytes(&cpu.load::<9>(OUTPUT), DISPATCH);
        retail_bytes(&cpu.load::<1>(OBJECT + 0xd0), DISPATCH_FLAG);
        assert_eq!(
            *trace.borrow(),
            [
                Event::OpenDispatch(OBJECT, RING),
                Event::Read(ReadbackSite::DispatchResults, GPU_MEMORY, 8),
                Event::Close(ReadbackSite::DispatchResults, GPU_MEMORY)
            ]
        );
        host.readback.clear();
        assert_eq!(
            ring_2bc4b30(&mut cpu, &mut host, OBJECT),
            Err(RingError::Readback)
        );
        assert_eq!(cpu.load::<9>(OUTPUT), [11, 12, 13, 14, 15, 16, 17, 18, 0]);
        assert_eq!(
            trace.borrow().last(),
            Some(&Event::Close(ReadbackSite::DispatchResults, GPU_MEMORY))
        );
    }

    #[test]
    fn cached_readback_and_both_volume_uploads() {
        for want_payload in [false, true] {
            let (mut cpu, mut host, trace) = setup();
            cpu.pointer(OBJECT + 0x208, RING + 8);
            cpu.pointer(OBJECT + 0x210, RING + 16);
            cpu.put_dword(OBJECT + 0x434, 1);
            cpu.put_dword(OBJECT + 0x1d3c, 2);
            cpu.store(OBJECT + 0x438, &[0xa1; 100]);
            cpu.store(OBJECT + 0x1d40, &[0xb2; 200]);
            cpu.pointer(OBJECT + 0x130, RING);
            cpu.pointer(OBJECT + 0x138, GPU_MEMORY);
            cpu.pointer(OBJECT + 0x180, METADATA);
            cpu.pointer(RING, MEMBER);
            cpu.put_dword(RING + 0x4c, 1);
            cpu.put_dword(MEMBER + 8, 2);
            cpu.store(MEMBER + 0xc, &[4, 0xf0]);
            cpu.store(METADATA + 16, &[0x52; 16]);
            cpu.store(OBJECT + 0x248, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
            if want_payload {
                cpu.pointer(OBJECT + 0x240, OUTPUT);
            }
            host.lease(GPU_MEMORY, 100);
            host.lease(GPU_MEMORY + 1, 200);
            host.readback = (1..9).collect();
            assert_eq!(ring_1f48c0(&mut cpu, &mut host, OBJECT, 0, 0, 1), Ok(()));
            assert_eq!(cpu.float(OBJECT + 0x1f0), 2.0);
            assert_eq!(cpu.byte(OBJECT + 0x1f9), 1);
            assert_eq!(cpu.dword(OBJECT + 0x218), 1);
            assert_eq!(cpu.dword(OBJECT + 0x21c), 2);
            assert_eq!(cpu.qword(OBJECT + 0x138), 0);
            assert_eq!(cpu.load::<16>(OBJECT + 0x230), [0x52; 16]);
            assert_eq!(
                cpu.load::<16>(METADATA + 16),
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4]
            );
            assert_eq!(
                cpu.load::<8>(OUTPUT),
                if want_payload {
                    [1, 2, 3, 4, 5, 6, 7, 8]
                } else {
                    [0; 8]
                }
            );
            assert_eq!(
                host.writes,
                [
                    (GPU_MEMORY, vec![0xa1; 100]),
                    (GPU_MEMORY + 1, vec![0xb2; 200])
                ]
            );
            if want_payload {
                retail_bytes(&cpu.load::<8>(OUTPUT), CACHED);
                retail_bytes(&cpu.load::<16>(OBJECT + 0x230), CACHED_METADATA);
                retail_bytes(&cpu.load::<16>(METADATA + 16), VOLUME_META);
                retail_bytes(&host.writes[0].1, VOLUME_FIRST);
                retail_bytes(&host.writes[1].1, VOLUME_SECOND);
            }
            let mut expected = vec![
                Event::Open(RING + 8),
                Event::Publish(GPU_MEMORY, 100),
                Event::Unlock(GPU_MEMORY),
                Event::Open(RING + 16),
                Event::Publish(GPU_MEMORY + 1, 200),
                Event::Unlock(GPU_MEMORY + 1),
                Event::Call("index", 0),
            ];
            if want_payload {
                expected.push(Event::Read(ReadbackSite::CachedVolume, OBJECT + 0x138, 8));
            }
            expected.extend([
                Event::Close(ReadbackSite::CachedVolume, OBJECT + 0x138),
                Event::Call("index", 0),
                Event::Call("finish", OBJECT),
            ]);
            assert_eq!(&trace.borrow()[7..], expected);
        }
    }

    #[test]
    fn volume_cpu_state_skip_reuse_toggle_and_quantize() {
        for (skip, reuse, quantize) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let (mut cpu, mut host, trace) = setup();
            cpu.update = true;
            cpu.skip = skip;
            cpu.put_dword(OBJECT, 2);
            cpu.put_byte(OBJECT + 4, 2);
            cpu.put_byte(OBJECT + 0x1fb, 4);
            cpu.put_dword(OBJECT + 0x8180, 1);
            cpu.put_dword(OBJECT + 0x8184, 1);
            cpu.put_dword(0xabce29c, 8);
            cpu.pointer(0xabce2a8, COMMAND);
            cpu.put_dword(COMMAND, 11);
            cpu.put_byte(TLS + 0x12d8, if reuse { 2 } else { 0 });
            cpu.put_float(OBJECT + 0x81bc, 2.0);
            cpu.put_float(0x9ff0008, 1.0);
            cpu.put_byte(0x9ff0006, u8::from(quantize));
            cpu.put_float(OBJECT + 0x40, 3.5);
            cpu.store(OBJECT + 0x248, &[0x82; 0x60]);
            assert_eq!(
                ring_1f48c0(&mut cpu, &mut host, OBJECT, 1, u8::from(reuse), 1),
                Ok(())
            );
            assert_eq!(cpu.byte(OBJECT + 0x817f), 1);
            assert_eq!(cpu.dword(OBJECT + 0x8180), if reuse { 11 } else { 8 });
            assert_eq!(cpu.byte(OBJECT + 0x1fb), 6);
            assert_eq!(cpu.byte(OBJECT + 4), 0);
            if skip {
                assert_eq!(cpu.dword(OBJECT + 0x1f4), 0);
                assert_eq!(cpu.byte(OBJECT + 0x1fa), 0);
            } else {
                assert_eq!(cpu.float(OBJECT + 0x1f4), 2.0);
                assert_eq!(cpu.byte(OBJECT + 0x1fa), 1);
                assert_eq!(cpu.byte(OBJECT + 0x1f8), u8::from(!reuse));
                assert_eq!(cpu.float(OBJECT + 0x308), if quantize { 2.0 } else { 3.5 });
                assert_eq!(cpu.float(OBJECT + 0x33c), 0.5);
            }
            assert!(host.writes.is_empty());
            assert_eq!(trace.borrow().last(), Some(&Event::Call("finish", OBJECT)));
        }
    }

    #[test]
    fn absent_ring_failed_opens_and_undersized_leases() {
        let (mut cpu, mut host, trace) = setup();
        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Ok(()));
        assert!(trace.borrow().is_empty());
        cpu.pointer(0xa01ad60, RING);
        cpu.pointer(0xa01ad68, RING + 8);
        cpu.put_dword(COUNT, 1);
        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Err(RingError::WriteLock));
        assert_eq!(*trace.borrow(), [Event::Open(RING + 8)]);
        cpu.put_dword(COUNT, 0);
        host.lease(GPU_MEMORY, 0);
        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Err(RingError::WriteLock));
        assert_eq!(
            &trace.borrow()[trace.borrow().len() - 2..],
            [Event::Open(RING), Event::Unlock(GPU_MEMORY)]
        );
        host.lease(GPU_MEMORY + 1, 0);
        host.lease(GPU_MEMORY + 2, 1);
        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Err(RingError::Staging));
        assert_eq!(
            &trace.borrow()[trace.borrow().len() - 2..],
            [Event::Unlock(GPU_MEMORY + 1), Event::Unlock(GPU_MEMORY + 2)]
        );
        assert_eq!(ff9680(&mut cpu, &mut host), Err(RingError::WriteLock));
    }

    #[test]
    fn empty_items_can_fail_to_open_and_still_publish_the_frame() {
        let (mut cpu, mut host, trace) = setup();
        cpu.pointer(0xa01ad60, RING);
        cpu.pointer(0xa01ad68, RING + 8);
        cpu.pointer(0xa01afc0, CPU_ITEMS);
        cpu.put_byte(CPU_ITEMS, 0x34);
        host.open.push_back(None);
        host.lease(GPU_MEMORY, 2 * FRAME_LEN);

        assert_eq!(ring_1f50b0(&mut cpu, &mut host), Ok(()));
        assert_eq!(cpu.byte(CPU_ITEMS), 0x34);
        assert_eq!(host.writes.len(), 1);
        assert_eq!(host.writes[0].0, GPU_MEMORY);
        assert_eq!(host.writes[0].1[0x2a7], 0xa9);
        let trace = trace.borrow();
        assert_eq!(
            &trace[..3],
            [
                Event::Open(RING + 8),
                Event::Open(RING),
                Event::Seed(GPU_MEMORY, 2 * FRAME_LEN),
            ]
        );
        assert_eq!(
            &trace[trace.len() - 2..],
            [
                Event::Publish(GPU_MEMORY, 2 * FRAME_LEN),
                Event::Unlock(GPU_MEMORY),
            ]
        );
    }

    #[test]
    fn cached_readback_failure_closes_and_clears_the_embedded_record() {
        let (mut cpu, mut host, trace) = setup();
        cpu.pointer(OBJECT + 0x130, RING);
        cpu.pointer(OBJECT + 0x138, GPU_MEMORY);
        cpu.pointer(OBJECT + 0x180, METADATA);
        cpu.pointer(OBJECT + 0x240, OUTPUT);
        cpu.pointer(RING, MEMBER);
        cpu.put_dword(MEMBER + 8, 1);
        cpu.store(MEMBER + 0xc, &[4, 0]);
        cpu.store(OUTPUT, &[0xa5; 4]);
        assert_eq!(
            cached_volume(&mut cpu, &mut host, OBJECT),
            Err(RingError::Readback)
        );
        assert_eq!(cpu.qword(OBJECT + 0x138), 0);
        assert_eq!(cpu.load::<4>(OUTPUT), [0xa5; 4]);
        assert_eq!(
            *trace.borrow(),
            [
                Event::Call("index", 0),
                Event::Read(ReadbackSite::CachedVolume, OBJECT + 0x138, 4),
                Event::Close(ReadbackSite::CachedVolume, OBJECT + 0x138),
            ]
        );
    }

    #[test]
    fn frame_seed_failure_releases_in_order_and_leaves_cpu_history() {
        let (mut cpu, mut host, trace) = setup();
        cpu.pointer(0xa01ad60, RING);
        cpu.pointer(0xa01ad68, RING + 8);
        cpu.store(HISTORY, &[0xa5; 0x214]);
        host.lease(GPU_MEMORY, 0);
        host.lease(GPU_MEMORY + 1, 2 * FRAME_LEN);
        host.seed_available = false;
        assert_eq!(
            ring_1f50b0(&mut cpu, &mut host),
            Err(RingError::MissingCpuSeed)
        );
        assert_eq!(cpu.load::<0x214>(HISTORY), [0xa5; 0x214]);
        assert_eq!(
            *trace.borrow(),
            [
                Event::Open(RING + 8),
                Event::Open(RING),
                Event::Seed(GPU_MEMORY + 1, 2 * FRAME_LEN),
                Event::Unlock(GPU_MEMORY),
                Event::Unlock(GPU_MEMORY + 1),
            ]
        );
    }

    #[test]
    #[should_panic(expected = "CPU access to the write-only GPU mapping")]
    fn write_only_probe_rejects_a_payload_load() {
        let (mut cpu, _, _) = setup();
        let _ = cpu.load::<1>(GPU_MEMORY);
    }
}
