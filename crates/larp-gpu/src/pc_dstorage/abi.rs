//! Microsoft.Direct3D.DirectStorage 1.3.0 / 1.4.0, SDK 300 / 400. Win64 only.
//! Offsets and vftable indices are from clang-cl's MS ABI dumps of dstorage.h.
//! Pointer-only SDK types never dereferenced here are intentionally opaque.
use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BOX, D3D12_TILE_REGION_SIZE, D3D12_TILED_RESOURCE_COORDINATE,
};
use windows::core::GUID;
pub type Ptr = *mut c_void;
pub type GetFactory = unsafe extern "system" fn(*const GUID, *mut Ptr) -> i32;
pub type Configure = unsafe extern "system" fn(*const Configuration1) -> i32;
pub type Configure2 = unsafe extern "system" fn(*const Configuration2) -> i32;
pub const FACTORY: GUID = GUID::from_u128(0x6924ea0c_c3cd_4826_b10a_f64f4ed927c1);
pub const FILE: GUID = GUID::from_u128(0x5de95e7b_955a_4868_a73c_243b29f4b8da);
pub const STATUS: GUID = GUID::from_u128(0x82397587_7cd5_453b_a02e_31379bd64656);
pub const QUEUE2: GUID = GUID::from_u128(0xb1c9d643_3a49_44a2_b46f_653649470d18);
pub const FACTORY1: GUID = GUID::from_u128(0x1e0da17e_b6d9_4c17_91b0_e57ae9bda12e);
pub const NONE: u8 = 0;
pub const GDEFLATE: u8 = 1;
pub const CUSTOM_0: u8 = 0x80;
pub const SELECT_CUSTOM: u32 = 1;
pub const DEST_IN_UPLOAD_HEAP: u32 = 1;
pub const CUSTOM_QUEUE1: GUID = GUID::from_u128(0x0d47c6c9_e61a_4706_93b4_68bfe3f4aa4a);
pub const MEMORY: u64 = 0;
pub const MULTIPLE_SUBRESOURCES_RANGE: u64 = 5;

macro_rules! layout {
    ($t:ident,$size:literal,$align:literal,$($field:ident:$offset:literal),+ $(,)?)=>{
        const _:()={
            assert!(size_of::<$t>()==$size);
            assert!(align_of::<$t>()==$align);
            $(assert!(std::mem::offset_of!($t,$field)==$offset);)+
        };
    }
}
#[repr(C)]
#[derive(Default)]
pub struct Configuration1 {
    pub submit: u32,
    pub decompress: i32,
    pub force_mapping: i32,
    pub disable_bypass: i32,
    pub disable_telemetry: i32,
    pub disable_meta: i32,
    pub disable_gpu: i32,
    pub force_buffering: i32,
}
layout!(Configuration1,32,4,submit:0,decompress:4,force_mapping:8,disable_bypass:12,disable_telemetry:16,disable_meta:20,disable_gpu:24,force_buffering:28);
// SDK 400 repeats the eight DWORD fields verbatim, then embeds a GUID by value.
#[repr(C)]
#[derive(Default)]
pub struct Configuration2 {
    pub base: Configuration1,
    pub creator_id: GUID,
}
layout!(Configuration2,48,4,base:0,creator_id:32);
#[repr(C)]
pub struct QueueDesc {
    pub source: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const u8,
    pub device: Ptr,
}
layout!(QueueDesc,32,8,source:0,capacity:8,priority:10,name:16,device:24);
#[repr(C)]
pub struct QueueDesc1 {
    pub queue: QueueDesc,
    pub format: u8,
    pub shuffled: i32,
}
layout!(QueueDesc1,40,8,queue:0,format:32,shuffled:36);
#[repr(C)]
pub struct QueueInfo {
    desc: QueueDesc,
    empty: u16,
    auto_submit: u16,
}
layout!(QueueInfo,40,8,desc:0,empty:32,auto_submit:34);
#[repr(C)]
pub struct Options {
    pub compression: u8,
    pub reserved: [u8; 7],
    pub types: u64,
}
layout!(Options,16,8,compression:0,reserved:1,types:8);
impl Options {
    pub fn file(compression: u8, destination: u64) -> Self {
        // SourceType FILE is bit 0 = 0, DestinationType occupies bits 1..7.
        Self {
            compression,
            reserved: [0; 7],
            types: destination << 1,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceFile {
    pub file: Ptr,
    pub offset: u64,
    pub size: u32,
}
layout!(SourceFile,24,8,file:0,offset:8,size:16);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceMemory {
    source: *const c_void,
    size: u32,
}
layout!(SourceMemory,16,8,source:0,size:8);
#[repr(C)]
pub union Source {
    pub file: SourceFile,
    pub memory: SourceMemory,
}
layout!(Source,24,8,file:0,memory:0);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Memory {
    pub buffer: Ptr,
    pub size: u32,
}
layout!(Memory,16,8,buffer:0,size:8);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Buffer {
    resource: Ptr,
    offset: u64,
    size: u32,
}
layout!(Buffer,24,8,resource:0,offset:8,size:16);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextureRegion {
    resource: Ptr,
    subresource: u32,
    region: D3D12_BOX,
}
layout!(TextureRegion,40,8,resource:0,subresource:8,region:12);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Multiple {
    pub resource: Ptr,
    pub first: u32,
}
layout!(Multiple,16,8,resource:0,first:8);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Range {
    pub resource: Ptr,
    pub first: u32,
    pub count: u32,
}
layout!(Range,16,8,resource:0,first:8,count:12);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tiles {
    resource: Ptr,
    start: D3D12_TILED_RESOURCE_COORDINATE,
    size: D3D12_TILE_REGION_SIZE,
}
layout!(Tiles,40,8,resource:0,start:8,size:24);
#[repr(C)]
pub union Destination {
    pub memory: Memory,
    pub buffer: Buffer,
    pub texture: TextureRegion,
    pub multiple: Multiple,
    pub range: Range,
    pub tiles: Tiles,
}
layout!(Destination,40,8,memory:0,buffer:0,texture:0,multiple:0,range:0,tiles:0);
#[repr(C)]
pub struct Request {
    pub options: Options,
    pub source: Source,
    pub destination: Destination,
    pub size: u32,
    pub tag: u64,
    pub name: *const u8,
}
layout!(Request,104,8,options:0,source:16,destination:40,size:80,tag:88,name:96);

#[repr(C)]
pub struct ErrorRecord {
    pub failures: u32,
    padding: u32,
    pub result: i32,
    pub command: i32,
    filename: [u16; 260],
    name: [u8; 64],
    pub request: Request,
}
layout!(ErrorRecord,704,8,failures:0,result:8,command:12,filename:16,name:536,request:600);

// Every inherited prefix is embedded at zero. The C++ RTTI pointer is
// outside the COM vtable, so QueryInterface is slot 0.
#[repr(C)]
pub struct Unknown {
    pub query: unsafe extern "system" fn(Ptr, *const GUID, *mut Ptr) -> i32,
    add_ref: unsafe extern "system" fn(Ptr) -> u32,
    release: unsafe extern "system" fn(Ptr) -> u32,
}
layout!(Unknown,24,8,query:0,add_ref:8,release:16);
#[repr(C)]
pub struct Factory {
    pub base: Unknown,
    pub create_queue:
        unsafe extern "system" fn(Ptr, *const QueueDesc, *const GUID, *mut Ptr) -> i32,
    pub open: unsafe extern "system" fn(Ptr, *const u16, *const GUID, *mut Ptr) -> i32,
    pub status: unsafe extern "system" fn(Ptr, u32, *const u8, *const GUID, *mut Ptr) -> i32,
    debug: unsafe extern "system" fn(Ptr, u32),
    pub staging: unsafe extern "system" fn(Ptr, u32) -> i32,
}
layout!(Factory,64,8,base:0,create_queue:24,open:32,status:40,debug:48,staging:56);
#[repr(C)]
pub struct Factory1 {
    pub base: Factory,
    pub create_queue1:
        unsafe extern "system" fn(Ptr, *const QueueDesc1, *const GUID, *mut Ptr) -> i32,
}
layout!(Factory1,72,8,base:0,create_queue1:64);
#[repr(C)]
pub struct StorageFile {
    base: Unknown,
    close: unsafe extern "system" fn(Ptr),
    pub info: unsafe extern "system" fn(
        Ptr,
        *mut windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION,
    ) -> i32,
}
layout!(StorageFile,40,8,base:0,close:24,info:32);
#[repr(C)]
pub struct Status {
    base: Unknown,
    pub complete: unsafe extern "system" fn(Ptr, u32) -> u8,
    pub result: unsafe extern "system" fn(Ptr, u32) -> i32,
}
layout!(Status,40,8,base:0,complete:24,result:32);
#[repr(C)]
pub struct Queue {
    base: Unknown,
    pub enqueue: unsafe extern "system" fn(Ptr, *const Request),
    pub status: unsafe extern "system" fn(Ptr, Ptr, u32),
    pub signal: unsafe extern "system" fn(Ptr, Ptr, u64),
    pub submit: unsafe extern "system" fn(Ptr),
    cancel: unsafe extern "system" fn(Ptr, u64, u64),
    close: unsafe extern "system" fn(Ptr),
    pub error: unsafe extern "system" fn(Ptr) -> Ptr,
    pub retrieve: unsafe extern "system" fn(Ptr, *mut ErrorRecord),
    query: unsafe extern "system" fn(Ptr, *mut QueueInfo),
}
layout!(Queue,96,8,base:0,enqueue:24,status:32,signal:40,submit:48,cancel:56,close:64,error:72,retrieve:80,query:88);
#[repr(C)]
pub struct Queue1 {
    pub base: Queue,
    pub event: unsafe extern "system" fn(Ptr, Ptr),
}
layout!(Queue1,104,8,base:0,event:96);
#[repr(C)]
pub struct Queue2 {
    pub base: Queue1,
    pub support: unsafe extern "system" fn(Ptr, u8) -> u32,
}
layout!(Queue2,112,8,base:0,support:104);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CustomRequest {
    pub id: u64,
    pub codec: u8,
    pub reserved: [u8; 3],
    pub flags: u32,
    pub src_size: u64,
    pub src: *const u8,
    pub dst_size: u64,
    pub dst: *mut u8,
}
layout!(CustomRequest,48,8,id:0,codec:8,reserved:9,flags:12,src_size:16,src:24,dst_size:32,dst:40);

unsafe impl Send for CustomRequest {} // SDK buffers remain valid through SetRequestResults.

#[repr(C)]
pub struct CustomResult {
    pub id: u64,
    pub result: i32,
}
layout!(CustomResult,16,8,id:0,result:8);

#[repr(C)]
pub struct CustomQueue1 {
    base: Unknown,
    pub event: unsafe extern "system" fn(Ptr) -> Ptr,
    requests: unsafe extern "system" fn(Ptr, u32, *mut CustomRequest, *mut u32) -> i32,
    pub results: unsafe extern "system" fn(Ptr, u32, *mut CustomResult) -> i32,
    pub requests1: unsafe extern "system" fn(Ptr, u32, u32, *mut CustomRequest, *mut u32) -> i32,
}
layout!(CustomQueue1,56,8,base:0,event:24,requests:32,results:40,requests1:48);

#[test]
fn custom_queue1_win64_sdk_300() {
    assert_eq!(
        CUSTOM_QUEUE1,
        GUID::from_values(
            0x0d47c6c9,
            0xe61a,
            0x4706,
            [0x93, 0xb4, 0x68, 0xbf, 0xe3, 0xf4, 0xaa, 0x4a],
        )
    );
    assert_eq!(
        (NONE, CUSTOM_0, SELECT_CUSTOM, DEST_IN_UPLOAD_HEAP),
        (0, 0x80, 1, 1)
    );
    assert_eq!(size_of::<CustomRequest>(), 48);
    assert_eq!(size_of::<CustomResult>(), 16);
    assert_eq!(std::mem::offset_of!(CustomQueue1, event) / 8, 3);
    assert_eq!(std::mem::offset_of!(CustomQueue1, requests) / 8, 4);
    assert_eq!(std::mem::offset_of!(CustomQueue1, results) / 8, 5);
    assert_eq!(std::mem::offset_of!(CustomQueue1, requests1) / 8, 6);
}

#[test]
fn win64_sdk_300() {
    assert_eq!(size_of::<Request>(), 104);
    assert_eq!(size_of::<Configuration1>(), 32);
    assert_eq!(size_of::<QueueDesc>(), 32);
    assert_eq!(size_of::<QueueInfo>(), 40);
    assert_eq!(size_of::<Options>(), 16);
    assert_eq!(size_of::<Source>(), 24);
    assert_eq!(size_of::<Destination>(), 40);

    assert_eq!(
        FACTORY,
        GUID::from_u128(0x6924ea0c_c3cd_4826_b10a_f64f4ed927c1)
    );
    assert_eq!(
        FILE,
        GUID::from_u128(0x5de95e7b_955a_4868_a73c_243b29f4b8da)
    );
    assert_eq!(
        STATUS,
        GUID::from_u128(0x82397587_7cd5_453b_a02e_31379bd64656)
    );
    assert_eq!(
        QUEUE2,
        GUID::from_u128(0xb1c9d643_3a49_44a2_b46f_653649470d18)
    );

    assert_eq!(std::mem::offset_of!(Factory, create_queue) / 8, 3);
    assert_eq!(std::mem::offset_of!(Factory, open) / 8, 4);
    assert_eq!(std::mem::offset_of!(Factory, status) / 8, 5);
    assert_eq!(std::mem::offset_of!(Factory, debug) / 8, 6);
    assert_eq!(std::mem::offset_of!(Factory, staging) / 8, 7);
    assert_eq!(std::mem::offset_of!(Factory1, create_queue1) / 8, 8);
    assert_eq!(size_of::<QueueDesc1>(), 40);
    assert_eq!(std::mem::offset_of!(QueueDesc1, shuffled), 36);
    assert_eq!(
        FACTORY1,
        GUID::from_values(
            0x1e0da17e,
            0xb6d9,
            0x4c17,
            [0x91, 0xb0, 0xe5, 0x7a, 0xe9, 0xbd, 0xa1, 0x2e],
        )
    );
    assert_eq!(std::mem::offset_of!(StorageFile, close) / 8, 3);
    assert_eq!(std::mem::offset_of!(StorageFile, info) / 8, 4);
    assert_eq!(std::mem::offset_of!(Status, complete) / 8, 3);
    assert_eq!(std::mem::offset_of!(Status, result) / 8, 4);
    assert_eq!(std::mem::offset_of!(Queue, enqueue) / 8, 3);
    assert_eq!(std::mem::offset_of!(Queue, status) / 8, 4);
    assert_eq!(std::mem::offset_of!(Queue, signal) / 8, 5);
    assert_eq!(std::mem::offset_of!(Queue, submit) / 8, 6);
    assert_eq!(std::mem::offset_of!(Queue, cancel) / 8, 7);
    assert_eq!(std::mem::offset_of!(Queue, close) / 8, 8);
    assert_eq!(std::mem::offset_of!(Queue, error) / 8, 9);
    assert_eq!(std::mem::offset_of!(Queue, retrieve) / 8, 10);
    assert_eq!(std::mem::offset_of!(Queue, query) / 8, 11);
    assert_eq!(std::mem::offset_of!(Queue1, event) / 8, 12);
    assert_eq!(std::mem::offset_of!(Queue2, support) / 8, 13);

    let mem_raw = Options::file(0, MEMORY);
    assert_eq!(
        (mem_raw.compression, mem_raw.reserved, mem_raw.types),
        (0, [0; 7], 0)
    );
    let mem_gd = Options::file(GDEFLATE, MEMORY);
    assert_eq!(
        (mem_gd.compression, mem_gd.reserved, mem_gd.types),
        (1, [0; 7], 0)
    );
    let tex_gd = Options::file(GDEFLATE, MULTIPLE_SUBRESOURCES_RANGE);
    assert_eq!(
        (tex_gd.compression, tex_gd.reserved, tex_gd.types),
        (1, [0; 7], 10)
    );
}
