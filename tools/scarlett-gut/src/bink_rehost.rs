use crate::named_rehost::NamedRehost;

pub const BINK: NamedRehost = NamedRehost {
    label: "Bink",
    flag: "--rehost-bink",
    dll: "Bink2Scarlett.dll",
    ilt: 0x0679_2d48,
    iat: 0x0679_41c0,
    name: 0x0679_8c1e,
    exports: &[
        "BinkClose",
        "BinkDoFrame",
        "BinkDoFrameAsyncMulti",
        "BinkDoFrameAsyncWait",
        "BinkFreeGlobals",
        "BinkGetFrameBuffersInfo",
        "BinkGetKeyFrame",
        "BinkGetPlatformInfo",
        "BinkGoto",
        "BinkNextFrame",
        "BinkOpenWithOptions",
        "BinkPause",
        "BinkRegisterFrameBuffers",
        "BinkRequestStopAsyncThreadsMulti",
        "BinkSetMemory",
        "BinkSetOSFileCallbacks",
        "BinkSetSoundSystem",
        "BinkSetVolume",
        "BinkSetWillLoop",
        "BinkShouldSkip",
        "BinkStartAsyncThread",
        "BinkWait",
        "BinkWaitStopAsyncThreadsMulti",
    ],
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_rehost::HTTP;
    use crate::named_rehost::non_windows_dlls;
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
    use crate::pe::Pe64;
    use crate::stubs::HAL_DLL_NAME;
    use crate::verify::verify_pe;
    use anyhow::{Context, Result};

    fn retail() -> Result<Option<Vec<u8>>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(path)?))
    }

    fn options(rehost_http: bool, rehost_bink: bool) -> PatchOptions {
        PatchOptions {
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::KeepIndex0,
            detours: Vec::new(),
            extra_detours: Vec::new(),
            byte_patches: Default::default(),
            allow_unpinned: true,
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http,
            rehost_bink,
        }
    }

    #[test]
    fn stacked_rehost_leaves_only_windows_and_hal_descriptors_with_raw_thunks_intact() -> Result<()>
    {
        let Some(original) = retail()? else {
            return Ok(());
        };
        let old_pe = Pe64::parse(&original)?;
        let old_imports = old_pe.parse_imports(&original)?;
        assert_eq!(
            non_windows_dlls(&old_imports).len(),
            12,
            "retail carries ten platform DLLs plus the HTTP and Bink companions"
        );

        let (mut patched, plan, _) = patch_pe(&original, &options(true, true))?;
        assert!(plan.rehost_http && plan.rehost_bink);
        let new_pe = Pe64::parse(&patched)?;
        let new_imports = new_pe.parse_imports(&patched)?;
        assert_eq!(non_windows_dlls(&new_imports), Vec::<String>::new());
        assert_eq!(
            new_imports
                .iter()
                .filter(|desc| desc.dll_name == HAL_DLL_NAME)
                .count(),
            12
        );
        for (rehost, count) in [(&HTTP, 38), (&BINK, 23)] {
            assert_eq!(rehost.exports.len(), count);
            rehost.verify(
                (&old_pe, &original, &old_imports),
                (&new_pe, &patched, &new_imports),
                &plan.input_sha256,
            )?;
        }
        let report = verify_pe(&original, &patched, Some(&plan), &Default::default(), true, true)?;
        assert!(report.passed, "{:?}", report.errors);
        assert_eq!(report.pure_windows_import_table, Some(true));
        assert_eq!(report.remaining_xbox_dll_imports, 0);

        let offset = new_pe.rva_to_offset(BINK.iat).context("Bink IAT offset")?;
        patched[offset] ^= 1;
        assert!(
            BINK.verify(
                (&old_pe, &original, &old_imports),
                (&new_pe, &patched, &new_imports),
                &plan.input_sha256,
            )
            .unwrap_err()
            .to_string()
            .contains("Bink thunk bytes changed")
        );
        assert!(BINK.select(&old_imports, "wrong digest").is_err());
        println!(
            "stacked rehost: {} retail bytes, 12 HAL descriptors, 61 raw thunks intact, no other non-Windows DLL",
            original.len()
        );
        Ok(())
    }

    #[test]
    fn strict_import_check_names_the_bink_descriptor_an_http_only_bake_leaves() -> Result<()> {
        let Some(original) = retail()? else {
            return Ok(());
        };
        assert!(
            patch_pe(&original, &options(false, true))
                .err()
                .context("Bink alone must be refused")?
                .to_string()
                .contains("--rehost-bink requires --rehost-http")
        );
        let (patched, plan, _) = patch_pe(&original, &options(true, false))?;
        let imports = Pe64::parse(&patched)?.parse_imports(&patched)?;
        assert_eq!(non_windows_dlls(&imports), ["Bink2Scarlett.dll"]);
        let lenient = verify_pe(&original, &patched, Some(&plan), &Default::default(), true, false)?;
        assert!(lenient.passed, "{:?}", lenient.errors);
        assert_eq!(lenient.pure_windows_import_table, None);
        assert!(
            verify_pe(&original, &patched, None, &Default::default(), true, true)
                .unwrap_err()
                .to_string()
                .contains("Bink2Scarlett.dll descriptor still present")
        );
        println!("strict import check: an HTTP-only bake leaves {:?}", non_windows_dlls(&imports));
        Ok(())
    }
}
