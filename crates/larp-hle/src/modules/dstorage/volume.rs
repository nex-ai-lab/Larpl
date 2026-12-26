use std::{
    ffi::OsString,
    fs::File,
    mem::offset_of,
    os::windows::{
        ffi::OsStringExt,
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Component, Path, Prefix},
    ptr::{null, null_mut},
};
use windows_sys::Win32::{
    Foundation::INVALID_HANDLE_VALUE,
    Storage::FileSystem::{
        BusTypeAta, BusTypeAtapi, BusTypeFileBackedVirtual, BusTypeNvme, BusTypeRAID, BusTypeSas,
        BusTypeSata, BusTypeScsi, BusTypeSpaces, BusTypeUnknown, BusTypeUsb, BusTypeVirtual,
        BusTypeiScsi, CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_LIST_DIRECTORY,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GETFINALPATHNAMEBYHANDLE_FLAGS,
        GetDriveTypeW, GetFinalPathNameByHandleW, OPEN_EXISTING, VOLUME_NAME_DOS, VOLUME_NAME_GUID,
    },
    System::{
        IO::DeviceIoControl,
        Ioctl::{
            IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery,
            STORAGE_DEVICE_DESCRIPTOR as Descriptor, STORAGE_PROPERTY_QUERY, StorageDeviceProperty,
        },
        WindowsProgramming::{DRIVE_FIXED, DRIVE_REMOTE, DRIVE_REMOVABLE},
    },
};

const SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Storage {
    PhysicalNvme,
    SlowOrVirtualStorage(String),
    Unverified(&'static str),
}

impl Storage {
    pub(super) fn reason(&self) -> Option<&str> {
        match self {
            Self::PhysicalNvme => None,
            Self::SlowOrVirtualStorage(reason) => Some(reason),
            Self::Unverified(reason) => Some(reason),
        }
    }
}

pub(super) fn warning(reason: &str) -> String {
    format!(
        "Storage warning ({reason}). Using buffered DirectStorage because physical NVMe was not confirmed. Texture streaming may be slower and pop-in more visible until you move the title to an internal NVMe SSD. Set LARP_PC_DSTORAGE_BUFFERED=0 to force unbuffered DirectStorage."
    )
}

pub(super) fn probe(dir: &Path) -> Storage {
    if super::on_wine() {
        return Storage::SlowOrVirtualStorage("Wine".into());
    }
    let Ok(file) = File::options()
        .access_mode(FILE_LIST_DIRECTORY)
        .share_mode(SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)
    else {
        return Storage::Unverified("title directory could not be opened for storage detection");
    };
    let dos = final_path(&file, VOLUME_NAME_DOS).map(|path| dos_volume(&path));
    let (drive_type, dos_device) = match dos {
        Some(DosVolume::Remote) => (DRIVE_REMOTE, None),
        Some(DosVolume::Drive { root, device }) => {
            (unsafe { GetDriveTypeW(root.as_ptr()) }, Some(device))
        }
        _ => {
            let Some(mut root) = final_path(&file, VOLUME_NAME_GUID) else {
                return Storage::Unverified("backing volume could not be resolved");
            };
            let Some(guid) = backing_volume_path(&root) else {
                return Storage::Unverified("backing volume has no recognized device path");
            };
            root.truncate(guid.len());
            root.extend([u16::from(b'\\'), 0]);
            (unsafe { GetDriveTypeW(root.as_ptr()) }, None)
        }
    };
    if drive_type != DRIVE_FIXED {
        return classify(drive_type, None, None);
    }
    let volume = open_backing_volume(&file).or_else(|| open_volume(&dos_device?));
    let Some(volume) = volume else {
        return Storage::Unverified("backing volume could not be opened for storage detection");
    };
    let mut bytes = [0; 4096];
    let descriptor = device_descriptor(&volume, &mut bytes);
    classify(drive_type, descriptor, super::volume_seek_penalty(&volume))
}

#[derive(Debug, PartialEq, Eq)]
enum DosVolume {
    Drive { root: Vec<u16>, device: Vec<u16> },
    Remote,
    Unknown,
}

fn dos_volume(path: &[u16]) -> DosVolume {
    let name = OsString::from_wide(path);
    let Some(Component::Prefix(prefix)) = Path::new(&name).components().next() else {
        return DosVolume::Unknown;
    };
    match prefix.kind() {
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => DosVolume::Remote,
        Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => {
            let letter = char::from(letter);
            DosVolume::Drive {
                root: format!("{letter}:\\\0").encode_utf16().collect(),
                device: format!("\\\\.\\{letter}:\0").encode_utf16().collect(),
            }
        }
        _ => DosVolume::Unknown,
    }
}

fn final_path(file: &File, flags: GETFINALPATHNAMEBYHANDLE_FLAGS) -> Option<Vec<u16>> {
    let mut path = vec![0; 512];
    loop {
        let size = unsafe {
            GetFinalPathNameByHandleW(
                file.as_raw_handle(),
                path.as_mut_ptr(),
                path.len() as u32,
                flags,
            )
        } as usize;
        match size {
            0 => return None,
            n if n >= path.len() => path.resize(n + 1, 0),
            n => {
                path.truncate(n);
                return Some(path);
            }
        }
    }
}

pub(super) fn open_backing_volume(file: &File) -> Option<File> {
    let mut path = final_path(file, VOLUME_NAME_GUID)?;
    path.truncate(backing_volume_path(&path)?.len());
    path.push(0);
    open_volume(&path)
}

fn open_volume(path: &[u16]) -> Option<File> {
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            0,
            SHARE_ALL,
            null(),
            OPEN_EXISTING,
            0,
            null_mut(),
        )
    };
    (handle != INVALID_HANDLE_VALUE).then(|| unsafe { File::from_raw_handle(handle) })
}

pub(super) fn backing_volume_path(path: &[u16]) -> Option<&[u16]> {
    const PREFIX: &[u8] = br"\\?\Volume{";
    let (prefix, tail) = path.split_at_checked(PREFIX.len())?;
    if !prefix
        .iter()
        .copied()
        .eq(PREFIX.iter().copied().map(u16::from))
    {
        return None;
    }
    let suffix = tail
        .iter()
        .position(|&c| c == u16::from(b'\\'))
        .unwrap_or(tail.len());
    let volume = &path[..PREFIX.len() + suffix];
    (volume.last() == Some(&u16::from(b'}'))).then_some(volume)
}

fn device_descriptor<'a>(volume: &File, bytes: &'a mut [u8]) -> Option<&'a [u8]> {
    let query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0],
    };
    let mut size = 0;
    let ok = unsafe {
        DeviceIoControl(
            volume.as_raw_handle(),
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&raw const query).cast(),
            size_of_val(&query) as u32,
            bytes.as_mut_ptr().cast(),
            bytes.len() as u32,
            &mut size,
            null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    bytes.get(..size as usize)
}

fn classify(drive_type: u32, descriptor: Option<&[u8]>, seeks: Option<bool>) -> Storage {
    let slow = |reason: &str| Storage::SlowOrVirtualStorage(reason.into());
    match drive_type {
        DRIVE_REMOTE => return slow("network drive"),
        DRIVE_REMOVABLE => return slow("removable drive"),
        DRIVE_FIXED => {}
        _ => return Storage::Unverified("drive type is not fixed"),
    }
    let Some((bus, virtual_id)) = descriptor.and_then(describe) else {
        return Storage::Unverified("storage device descriptor unavailable");
    };
    if let Some(id) = virtual_id {
        return Storage::SlowOrVirtualStorage(format!("{}/{id}", bus_name(bus)));
    }
    if bus == BusTypeUnknown {
        return Storage::Unverified("unknown storage bus");
    }
    if bus != BusTypeNvme {
        return slow(bus_name(bus));
    }
    match seeks {
        Some(false) => Storage::PhysicalNvme,
        Some(true) => slow("NVMe with a seek penalty"),
        None => Storage::Unverified("NVMe seek penalty query unavailable"),
    }
}

fn bus_name(bus: i32) -> &'static str {
    #[allow(non_upper_case_globals)]
    match bus {
        BusTypeScsi => "SCSI",
        BusTypeSas => "SAS",
        BusTypeSata => "SATA",
        BusTypeAta | BusTypeAtapi => "ATA",
        BusTypeUsb => "USB",
        BusTypeRAID => "RAID",
        BusTypeSpaces => "Storage Spaces",
        BusTypeiScsi => "iSCSI",
        BusTypeNvme => "NVMe",
        BusTypeVirtual | BusTypeFileBackedVirtual => "virtual disk",
        _ => "other storage bus",
    }
}

fn describe(bytes: &[u8]) -> Option<(i32, Option<&'static str>)> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    let bytes = bytes.get(..word(offset_of!(Descriptor, Size))? as usize)?;
    let header = offset_of!(Descriptor, RawDeviceProperties);
    bytes.get(..header)?;
    let bus = word(offset_of!(Descriptor, BusType))? as i32;
    let field = |at| {
        let offset = word(at)? as usize;
        let tail = bytes.get(offset..).filter(|_| offset >= header)?;
        let end = tail.iter().position(|&v| v == 0)?;
        Some(&tail[..end])
    };
    let virtual_id = [
        offset_of!(Descriptor, VendorIdOffset),
        offset_of!(Descriptor, ProductIdOffset),
    ]
    .into_iter()
    .filter_map(field)
    .find_map(|id| {
        [
            "QEMU",
            "VirtIO",
            "Red Hat",
            "VMware",
            "VBox",
            "MSFT Virtual",
            "virtual",
            "Xen",
        ]
        .into_iter()
        .find(|marker| {
            id.windows(marker.len())
                .any(|part| part.eq_ignore_ascii_case(marker.as_bytes()))
        })
    });
    Some((bus, virtual_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(bus: i32, vendor: &[u8], model: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; size_of::<Descriptor>()];
        let mut set =
            |at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let start = size_of::<Descriptor>();
        set(
            offset_of!(Descriptor, Size),
            (start + vendor.len() + model.len()) as u32,
        );
        set(offset_of!(Descriptor, BusType), bus as u32);
        set(offset_of!(Descriptor, VendorIdOffset), start as u32);
        set(
            offset_of!(Descriptor, ProductIdOffset),
            (start + vendor.len()) as u32,
        );
        bytes.extend_from_slice(vendor);
        bytes.extend_from_slice(model);
        bytes
    }

    #[test]
    fn only_fixed_physical_nvme_without_seeks_uses_unbuffered_directstorage() {
        let nvme = device(BusTypeNvme, b"Samsung SSD 990 PRO\0", b"SSD\0");
        assert_eq!(
            classify(DRIVE_FIXED, Some(&nvme), Some(false)),
            Storage::PhysicalNvme
        );
        for (drive_type, seeks, reason) in [
            (DRIVE_FIXED, Some(true), "NVMe with a seek penalty"),
            (DRIVE_FIXED, None, "NVMe seek penalty query unavailable"),
            (DRIVE_REMOTE, Some(false), "network drive"),
            (DRIVE_REMOVABLE, Some(false), "removable drive"),
        ] {
            let storage = classify(drive_type, Some(&nvme), seeks);
            assert_eq!(storage.reason(), Some(reason));
        }
        for (bus, reason) in [
            (BusTypeSata, "SATA"),
            (BusTypeUsb, "USB"),
            (BusTypeRAID, "RAID"),
            (BusTypeVirtual, "virtual disk"),
            (BusTypeFileBackedVirtual, "virtual disk"),
        ] {
            let disk = device(bus, b"Disk\0", b"SSD\0");
            assert_eq!(
                classify(DRIVE_FIXED, Some(&disk), Some(false)).reason(),
                Some(reason)
            );
        }
    }

    #[test]
    fn virtual_disk_ids_are_detected_even_behind_emulated_nvme() {
        for (bus, vendor, model, reason) in [
            (BusTypeScsi, "QEMU    ", "HARDDISK", "SCSI/QEMU"),
            (BusTypeNvme, "NVMe", "QEMU NVMe Ctrl", "NVMe/QEMU"),
            (
                BusTypeScsi,
                "Red Hat",
                "VirtIO Block Device",
                "SCSI/Red Hat",
            ),
            (BusTypeNvme, "NVMe", "Generic virtio SSD", "NVMe/VirtIO"),
            (BusTypeNvme, "VMware", "disk", "NVMe/VMware"),
            (BusTypeNvme, "NVMe", "VBox", "NVMe/VBox"),
            (
                BusTypeNvme,
                "NVMe",
                "MSFT Virtual Disk",
                "NVMe/MSFT Virtual",
            ),
            (BusTypeNvme, "NVMe", "Virtual Disk", "NVMe/virtual"),
            (BusTypeNvme, "Xen", "disk", "NVMe/Xen"),
        ] {
            let disk = device(
                bus,
                format!("{vendor}\0").as_bytes(),
                format!("{model}\0").as_bytes(),
            );
            let storage = classify(DRIVE_FIXED, Some(&disk), Some(false));
            assert_eq!(storage.reason(), Some(reason));
            let warning = warning(storage.reason().unwrap());
            for text in [
                reason,
                "Texture streaming",
                "pop-in",
                "internal NVMe SSD",
                "LARP_PC_DSTORAGE_BUFFERED=0",
            ] {
                assert!(warning.contains(text), "{warning}");
            }
        }
    }

    #[test]
    fn resolved_dos_path_finds_the_drive_or_network_share() {
        let wide = |path: &str| path.encode_utf16().collect::<Vec<_>>();
        assert_eq!(
            dos_volume(&wide(r"\\?\C:\larp-g\game")),
            DosVolume::Drive {
                root: wide("C:\\\0"),
                device: wide("\\\\.\\C:\0"),
            }
        );
        assert_eq!(
            dos_volume(&wide(r"\\?\UNC\server\share\game")),
            DosVolume::Remote
        );
    }

    #[test]
    fn subst_root_selects_buffering_on_the_backing_qemu_volume() {
        let dos_target = r"\??\C:\larp-g";
        let final_guid_path = r"\\?\Volume{f18e03d4-fd5b-45a6-9947-5a61f82fd000}\larp-g";
        let guid_device = r"\\?\Volume{f18e03d4-fd5b-45a6-9947-5a61f82fd000}";
        assert_eq!(
            dos_target.strip_prefix(r"\??\C:"),
            final_guid_path.strip_prefix(guid_device)
        );
        let expected: Vec<u16> = guid_device.encode_utf16().collect();
        for path in [final_guid_path, &format!(r"{guid_device}\"), guid_device] {
            let wide: Vec<u16> = path.encode_utf16().collect();
            assert_eq!(backing_volume_path(&wide), Some(expected.as_slice()));
        }
        for path in [dos_target, r"\\.\G:", r"\\?\C:\larp-g"] {
            let wide: Vec<u16> = path.encode_utf16().collect();
            assert_eq!(backing_volume_path(&wide), None);
        }

        let mut descriptor = [0; 396];
        let observed = b"\x28\x00\x00\x00\x8c\x01\x00\x00\x00\x00\x00\x01\
                         \x28\x00\x00\x00\x31\x00\x00\x00\x42\x00\x00\x00\
                         \x00\x00\x00\x00\x0a\x00\x00\x00\x00\x00\x00\x00\
                         \x00\x00\x00\x00QEMU    \0QEMU HARDDISK   \x002.5+";
        descriptor[..observed.len()].copy_from_slice(observed);
        assert_eq!(
            classify(DRIVE_FIXED, Some(&descriptor), Some(false)).reason(),
            Some("SAS/QEMU")
        );
    }

    #[test]
    fn truncated_or_unknown_descriptors_do_not_enable_unbuffered_reads() {
        let disk = device(BusTypeNvme, b"Disk\0", b"SSD\0");
        for len in 0..disk.len() {
            assert_eq!(
                classify(DRIVE_FIXED, Some(&disk[..len]), Some(false)),
                Storage::Unverified("storage device descriptor unavailable")
            );
        }
        let unknown = device(BusTypeUnknown, b"Disk\0", b"SSD\0");
        assert_eq!(
            classify(DRIVE_FIXED, Some(&unknown), Some(false)),
            Storage::Unverified("unknown storage bus")
        );
        assert_eq!(
            classify(DRIVE_FIXED, None, None),
            Storage::Unverified("storage device descriptor unavailable")
        );
    }
}
