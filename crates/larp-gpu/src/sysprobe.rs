use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_FEATURE_PRESENT_ALLOW_TEARING,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory5, IDXGIFactory6, IDXGIOutput6,
};
use windows::core::{BOOL, Interface};

/// NVIDIA GPU architecture generation detected from DXGI adapter description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvidiaGen {
    Blackwell,
    Ada,
    Ampere,
    Turing,
    Older,
}

/// Classifies an NVIDIA DXGI adapter description into its architecture generation,
/// preserving Turing (RTX 20) distinct from Ampere (RTX 30).
pub fn classify_nvidia_gen(description: &str) -> NvidiaGen {
    let upper = description.to_ascii_uppercase();
    let has_ada = upper.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "ADA");
    if (upper.contains("RTX 50") && !upper.contains("QUADRO")) || upper.contains("BLACKWELL") {
        NvidiaGen::Blackwell
    } else if has_ada || upper.contains("L40") || (upper.contains("RTX 40") && !upper.contains("QUADRO")) {
        NvidiaGen::Ada
    } else if upper.contains("RTX 30") || upper.contains("RTX A") {
        NvidiaGen::Ampere
    } else if upper.contains("RTX 20") || upper.contains("QUADRO RTX") || upper.contains("TITAN RTX") {
        NvidiaGen::Turing
    } else {
        NvidiaGen::Older
    }
}

/// What a standalone DXGI factory reports about the machine, read without creating a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayFacts {
    pub vendor_id: u32,
    pub dedicated_vram: u64,
    pub nvidia_gen: Option<NvidiaGen>,
    pub hdr_capable: Option<bool>,
    pub vrr_capable: Option<bool>,
}

/// The vendor and usable dedicated VRAM of the hardware adapter with the most VRAM.
pub fn adapter_info() -> Option<(u32, u64)> {
    let factory = factory()?;
    let (vendor, dedicated, _, _) = chosen_adapter(&factory)?;
    Some((vendor, crate::cardmem::effective_dedicated_vram(dedicated)))
}

/// The adapter facts plus an HDR output and tearing support, so the settings resolver can run
/// before the D3D12 host exists. `None` means the probe could not confirm the capability.
pub fn display_facts() -> Option<DisplayFacts> {
    let factory = factory()?;
    let (vendor_id, dedicated, nvidia_gen, adapter) = chosen_adapter(&factory)?;
    Some(DisplayFacts {
        vendor_id,
        dedicated_vram: crate::cardmem::effective_dedicated_vram(dedicated),
        nvidia_gen,
        hdr_capable: hdr_output(&adapter),
        vrr_capable: tearing(&factory),
    })
}

fn factory() -> Option<IDXGIFactory1> {
    unsafe { CreateDXGIFactory1().ok() }
}

fn chosen_adapter(factory: &IDXGIFactory1) -> Option<(u32, u64, Option<NvidiaGen>, IDXGIAdapter1)> {
    let (desc, adapter) = preferred_adapter(factory)?;
    let nvidia_gen = (desc.VendorId == 0x10DE).then(|| {
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        classify_nvidia_gen(&String::from_utf16_lossy(&desc.Description[..len]))
    });
    Some((desc.VendorId, desc.DedicatedVideoMemory as u64, nvidia_gen, adapter))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Candidate {
    luid: u64,
    vendor: u32,
    dedicated: u64,
    software: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    HighPerformance,
    Enumeration,
}

fn pick<'a>(candidates: impl IntoIterator<Item = &'a Candidate>, order: Order) -> Option<usize> {
    let mut hardware = candidates.into_iter().enumerate().filter(|(_, c)| !c.software);
    match order {
        Order::HighPerformance => hardware.next().map(|(i, _)| i),
        Order::Enumeration => hardware
            .fold(None, |best: Option<(usize, u64)>, (i, c)| match best {
                Some((_, most)) if c.dedicated <= most => best,
                _ => Some((i, c.dedicated)),
            })
            .map(|(i, _)| i),
    }
}

pub(crate) fn preferred_adapter(factory: &IDXGIFactory1) -> Option<(DXGI_ADAPTER_DESC1, IDXGIAdapter1)> {
    let (order, mut found) = adapters(factory);
    let at = pick(found.iter().map(|(c, ..)| c), order)?;
    say_choice(order, &found, at);
    let (_, desc, adapter) = found.swap_remove(at);
    Some((desc, adapter))
}

type Found = Vec<(Candidate, DXGI_ADAPTER_DESC1, IDXGIAdapter1)>;

fn adapters(factory: &IDXGIFactory1) -> (Order, Found) {
    if let Ok(factory6) = factory.cast::<IDXGIFactory6>() {
        let found = listed(|i| unsafe {
            factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        }
        .ok());
        if found.iter().any(|(c, ..)| !c.software) {
            return (Order::HighPerformance, found);
        }
    }
    (Order::Enumeration, listed(|i| unsafe { factory.EnumAdapters1(i) }.ok()))
}

fn listed(adapter_at: impl FnMut(u32) -> Option<IDXGIAdapter1>) -> Found {
    (0..)
        .map_while(adapter_at)
        .filter_map(|adapter| {
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            let candidate = Candidate {
                luid: (u64::from(desc.AdapterLuid.HighPart as u32) << 32) | u64::from(desc.AdapterLuid.LowPart),
                vendor: desc.VendorId,
                dedicated: desc.DedicatedVideoMemory as u64,
                software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
            };
            Some((candidate, desc, adapter))
        })
        .collect()
}

fn say_choice(order: Order, found: &Found, at: usize) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        for (c, ..) in found {
            tracing::info!(
                luid = format_args!("{:#018x}", c.luid),
                vendor = format_args!("{:#06x}", c.vendor),
                dedicated_mib = c.dedicated >> 20,
                software = c.software,
                "system probe: adapter candidate"
            );
        }
        if let Some((c, ..)) = found.get(at) {
            tracing::info!(
                ?order,
                luid = format_args!("{:#018x}", c.luid),
                vendor = format_args!("{:#06x}", c.vendor),
                dedicated_mib = c.dedicated >> 20,
                "system probe: adapter chosen"
            );
        }
    });
}

fn hdr_output(adapter: &IDXGIAdapter1) -> Option<bool> {
    (0..)
        .map_while(|idx| unsafe { adapter.EnumOutputs(idx) }.ok())
        .filter_map(|output| output.cast::<IDXGIOutput6>().ok().and_then(|o6| unsafe { o6.GetDesc1() }.ok()))
        .any(|desc| desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
        .then_some(true)
}

fn tearing(factory: &IDXGIFactory1) -> Option<bool> {
    let factory5 = factory.cast::<IDXGIFactory5>().ok()?;
    let mut allowed = BOOL(0);
    unsafe {
        factory5
            .CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                (&raw mut allowed).cast(),
                size_of_val(&allowed) as u32,
            )
            .ok()?;
    }
    Some(allowed.as_bool())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(luid: u64, vendor: u32, gib: u64, software: bool) -> Candidate {
        Candidate { luid, vendor, dedicated: gib << 30, software }
    }

    #[test]
    fn the_high_performance_order_wins_over_a_larger_uma_reservation() {
        let igpu = card(1, 0x1002, 64, false);
        let rtx = card(2, 0x10DE, 32, false);
        let warp = card(3, 0x1414, 0, true);
        assert_eq!(pick(&[rtx, igpu, warp], Order::HighPerformance), Some(0));
        assert_eq!(pick(&[warp, rtx, igpu], Order::HighPerformance), Some(1));
        assert_eq!(pick(&[igpu, rtx, warp], Order::Enumeration), Some(0));
        assert_eq!(pick(&[rtx, card(4, 0x8086, 32, false)], Order::Enumeration), Some(0));
        assert_eq!(pick(&[warp], Order::HighPerformance), None);
        assert_eq!(pick(&[warp], Order::Enumeration), None);
        assert_eq!(pick(std::iter::empty(), Order::Enumeration), None);
    }
}
