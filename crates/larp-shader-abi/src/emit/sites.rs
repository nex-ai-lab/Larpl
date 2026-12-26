/// Committed triangle source for a device-qualified translation profile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrianglePositions { Pool, Sm610, NvapiOp98 }

pub const NVAPI_REGISTER: u32 = 127;
pub const NVAPI_SPACE: u32 = 99;
const HOST_NVAPI_OP98: u8 = 16;
const HOST_INITIALIZED: u8 = 1;
const HOST_RAY_QUERIES: u8 = 2;
const HOST_TRIANGLE_POSITIONS: u8 = 4;
const HOST_COMMITTED_GUARD: u8 = 8;

// Device capabilities are published together before the runtime makes cache keys.
static HOST_RT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Records the selected device's capabilities for RT translation.
pub fn set_host_rt(queries: bool, triangle_positions: bool, committed_guard: bool) {
    set_host_rt_mode(queries, if triangle_positions { TrianglePositions::Sm610 } else { TrianglePositions::Pool }, committed_guard);
}

/// Selects an explicit source. The runtime must qualify the extension before publishing it.
pub fn set_host_rt_mode(queries: bool, positions: TrianglePositions, committed_guard: bool) {
    let bits = HOST_INITIALIZED
        | (u8::from(queries) * HOST_RAY_QUERIES)
        | (u8::from(queries && positions == TrianglePositions::Sm610) * HOST_TRIANGLE_POSITIONS)
        | (u8::from(queries && positions == TrianglePositions::NvapiOp98) * HOST_NVAPI_OP98)
        | (u8::from(queries && committed_guard) * HOST_COMMITTED_GUARD);
    HOST_RT.store(bits, std::sync::atomic::Ordering::Release);
}

/// Whether device selection has finished.
pub fn host_rt_initialized() -> bool {
    HOST_RT.load(std::sync::atomic::Ordering::Acquire) & HOST_INITIALIZED != 0
}

/// Whether listed walks become host ray queries. Offline translation assumes tier 1.1
/// and emits SM 6.6 unless an explicit device profile has been installed.
pub fn host_ray_queries() -> bool {
    static SOFTWARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let software = *SOFTWARE.get_or_init(|| std::env::var("LARP_SOFTWARE_RT").is_ok_and(|v| matches!(v.trim(), "1" | "on")));
    let host = HOST_RT.load(std::sync::atomic::Ordering::Acquire);
    !software && (host & HOST_INITIALIZED == 0 || host & HOST_RAY_QUERIES != 0)
}

/// Whether every ray of the title's misses: the host has no ray queries (a card below
/// ray-tracing tier 1.1, such as the GTX 16 series, or `LARP_SOFTWARE_RT=1`), so nothing builds
/// the title's structures and a walk of their memory finds noise or nothing at all. Listed
/// programs then translate with their sites substituted, as on a card with ray queries, and each
/// site gives what its query gives on a miss (`larp-shader` `rayquery`, `synthetic_miss`):
/// several of them do not translate with their walks, so what they write (the lamps' shadow
/// masks) was never written. A program outside the table keeps its walk, whose node tests answer
/// a miss (`intersect`). Nothing of DXR is in either. `LARP_RT_MISS=0`: the walks, as before.
pub fn rays_miss() -> bool {
    static WALKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let walks = *WALKS.get_or_init(|| walks_asked(std::env::var("LARP_RT_MISS").ok().as_deref()));
    !walks && !host_ray_queries()
}

fn walks_asked(set: Option<&str>) -> bool {
    set.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether extended RT translations fetch triangle positions from the acceleration structure.
pub fn triangle_positions_6_10() -> bool {
    HOST_RT.load(std::sync::atomic::Ordering::Acquire) & HOST_TRIANGLE_POSITIONS != 0
}

/// Offline translation can explicitly request the NVIDIA ABI. A device
/// profile, including a failed or unavailable probe, always takes precedence.
pub fn nvapi_op98() -> bool {
    let host = HOST_RT.load(std::sync::atomic::Ordering::Acquire);
    if host & HOST_INITIALIZED != 0 {
        return host & HOST_NVAPI_OP98 != 0;
    }
    static OFFLINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFFLINE.get_or_init(|| std::env::var("LARP_RT_NVAPI_NATIVE").is_ok_and(|v| v == "1"))
}

/// Guard all committed queries on affected Intel devices.
pub fn committed_guard() -> bool {
    HOST_RT.load(std::sync::atomic::Ordering::Acquire) & HOST_COMMITTED_GUARD != 0
}

/// Shared sun-shadow ray-reconstruction ABI constants (`LARP_SUN_RR`).
pub mod sun_shadows_abi {
    /// The user-data kind of the word that is [`RR_ON`] while ray reconstruction takes the frame.
    pub const USER_SUN_RR: u32 = 0x110;
    /// The user-data kind of the frame seed of the sun's white noise under ray reconstruction.
    pub const USER_SUN_SEED: u32 = 0x111;
    /// The [`USER_SUN_RR`] word while ray reconstruction takes the frame.
    pub const RR_ON: u32 = 0x5252_3173;

    /// Whether `LARP_SUN_RR` is enabled (default ON; `0`/`off`/`false`/`no` disables).
    pub fn rr_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !std::env::var("LARP_SUN_RR")
                .ok()
                .as_deref()
                .map(str::trim)
                .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        })
    }
}

/// Host structure views a program may query: the root SRVs [`SLOT_RTAS`]`..+RTAS_VIEWS`.
pub const RTAS_VIEWS: u8 = 4;
/// The root SRV `t<SLOT_RTAS + k>` in `ROOT_CBV_SPACE`: the host top-level structure for the
/// structure view `k` of the program (`k` the place of a site's view load among the
/// distinct view loads of the program's sites, [`view_slot`]: sites that trace one view
/// share its slot), the one whose table slot and dword the user-data dword of kind
/// [`USER_RTAS`]` + k` names (the shader does not read the dword).
pub const SLOT_RTAS: u8 = 248;
/// The root UAV `u<SLOT_INSTANCES + k>` in `ROOT_CBV_SPACE`, read only: the instance array of
/// the host top level bound at `t<SLOT_RTAS + k>` (`larp-gpu` `rt`: per instance index, the
/// byte offset in [`SLOT_POOL`] of the copy of its bottom level's positions, or all ones),
/// which a site that gives the committed triangle's corners reads ([`Field::TriangleVertex`]).
pub const SLOT_INSTANCES: u8 = SLOT_RTAS;
/// The root UAV `u<SLOT_POOL>` in `ROOT_CBV_SPACE`, read only: the pool of the host bottom
/// levels' copies of their triangles' positions (`larp-gpu` `rt`, `Range`).
pub const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_RT_COUNTS>`: four dwords per site at the site's ordinal in the table
/// times 4 ([`counter_site`]), where a site with a candidate body (diagnostics builds)
/// counts the lanes that traced, the candidates, the commits and the lanes that left with a
/// hit ([`has_body`]). A site without one counts nothing.
pub const SLOT_RT_COUNTS: u8 = 252;
/// Dwords of the [`SLOT_RT_COUNTS`] buffer: four for each of up to 512 site ordinals (the
/// table's sites, all programs; a test holds the table to it).
pub const RT_COUNTS: u32 = 4 * 512;
/// Spare VGPRs a program with a candidate body takes once, shared by its sites (each uses them
/// only from its loop head to its X'): the proceed flag and the candidate's field registers.
/// Each group of sites (or lone site) with committed field loads takes [`FIELD_REGS`] more
/// for its committed fields ([`check_all`]).
/// The samples of the committed hits, in the [`SLOT_RT_COUNTS`] buffer from this dword
/// (after the counters and the instance pass's misses): for each of the first
/// [`SAMPLE_SITES`] sites by ordinal, [`SITE_SAMPLES`] dwords: the count of lanes that left
/// a site with a candidate body with a hit, then up to [`SAMPLES_KEPT`] records of
/// [`SAMPLE_DWORDS`], the first such lanes since the host last read and cleared the count. A
/// record: origin x y z, direction x y z, t min, t max, then of the committed hit t,
/// instance index, instance ID, geometry index, primitive index, front face (1 or 0), then
/// two dwords 0 (a record is stored in fours).
pub const SAMPLES_AT: u32 = RT_COUNTS + 4;
pub const SAMPLE_SITES: u32 = 16;
pub const SAMPLE_DWORDS: u32 = 16;
pub const SAMPLES_KEPT: u32 = 16;
pub const SITE_SAMPLES: u32 = 1 + SAMPLES_KEPT * SAMPLE_DWORDS;
/// Dwords of the samples.
pub const SAMPLES: u32 = SAMPLE_SITES * SITE_SAMPLES;
/// `RootType::Other` code: see [`SLOT_RTAS`].
pub const USER_RTAS: u32 = 0x105;

/// Whether root SRV `slot` is one of the host structures ([`SLOT_RTAS`]).
pub fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_walks_come_back_only_when_asked() {
        for set in [None, Some(""), Some("1"), Some("on"), Some("maybe")] {
            assert!(!walks_asked(set), "{set:?}");
        }
        for set in ["0", " off ", "FALSE", "no"] {
            assert!(walks_asked(Some(set)), "{set}");
        }
    }
}
