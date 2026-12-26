use crate::hal_bridge::{
    host_bvh_build_batched_2x, host_bvh_copy, host_bvh_ctor, host_bvh_dtor, host_bvh_prebuild_info,
    host_bvh_rehydrate_batched_2x, host_bvh_set_64bit_morton_codes,
};
use crate::{HleExport, HleModule};

pub(crate) const CONSTRUCTOR: &str = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
pub(crate) const DESTRUCTOR: &str = "??1XboxBvhBuilder@@QEAA@XZ";
pub(crate) const BUILD: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
pub(crate) const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
pub(crate) const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
pub(crate) const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
pub(crate) const MORTON_CODES: &str = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";

pub(crate) fn module() -> HleModule {
    let export = |name, address| HleExport { name, address };
    HleModule {
        name: "ray-tracing structure builder",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            export(CONSTRUCTOR, host_bvh_ctor as *const () as usize),
            export(DESTRUCTOR, host_bvh_dtor as *const () as usize),
            export(BUILD, host_bvh_build_batched_2x as *const () as usize),
            export(COPY, host_bvh_copy as *const () as usize),
            export(PREBUILD, host_bvh_prebuild_info as *const () as usize),
            export(REHYDRATE, host_bvh_rehydrate_batched_2x as *const () as usize),
            export(MORTON_CODES, host_bvh_set_64bit_morton_codes as *const () as usize),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    fn served(name: &str) -> usize {
        crate::registry::lookup("XboxBvhBuilder.dll", name).expect(name)
    }

    #[test]
    fn every_builder_call_is_served_without_the_title_dll() {
        let names = [CONSTRUCTOR, DESTRUCTOR, BUILD, COPY, PREBUILD, REHYDRATE, MORTON_CODES];
        let mut served = names.map(served);
        served.sort_unstable();
        assert!(served.windows(2).all(|pair| pair[0] != pair[1]));
        assert!(crate::registry().iter().any(|m| m.serves("XboxBvhBuilder.dll")));
    }

    #[test]
    fn the_constructor_answers_the_object_and_a_prebuild_without_host_ray_tracing_answers_no_structure() {
        type Constructor = unsafe extern "system" fn(*mut c_void, *mut c_void, u8) -> *mut c_void;
        type Prebuild = unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut c_void);
        let mut object = [0xA5u8; 64];
        let this = object.as_mut_ptr().cast::<c_void>();
        let mut sizes = [u64::MAX; 3];
        unsafe {
            let constructor: Constructor = std::mem::transmute(served(CONSTRUCTOR));
            let prebuild: Prebuild = std::mem::transmute(served(PREBUILD));
            assert_eq!(constructor(this, std::ptr::null_mut(), 0), this);
            prebuild(this, std::ptr::null(), std::ptr::null(), sizes.as_mut_ptr().cast());
            prebuild(this, std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
        }
        assert_eq!(sizes, [0; 3]);
        assert_eq!(object, [0xA5; 64]);
    }
}
