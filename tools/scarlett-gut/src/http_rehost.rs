use crate::named_rehost::NamedRehost;

pub const HTTP: NamedRehost = NamedRehost {
    label: "HTTP",
    flag: "--rehost-http",
    dll: "libHttpClient.GDK.dll",
    ilt: 0x0679_2b78,
    iat: 0x0679_3ff0,
    name: 0x0679_8bcf,
    exports: &[
        "HCCleanupAsync",
        "HCHttpCallCloseHandle",
        "HCHttpCallCreate",
        "HCHttpCallDuplicateHandle",
        "HCHttpCallGetRequestUrl",
        "HCHttpCallPerformAsync",
        "HCHttpCallRequestGetHeaderAtIndex",
        "HCHttpCallRequestGetNumHeaders",
        "HCHttpCallRequestGetRequestBodyBytes",
        "HCHttpCallRequestGetRetryAllowed",
        "HCHttpCallRequestGetRetryCacheId",
        "HCHttpCallRequestGetRetryDelay",
        "HCHttpCallRequestGetTimeout",
        "HCHttpCallRequestGetTimeoutWindow",
        "HCHttpCallRequestGetUrl",
        "HCHttpCallRequestSetHeader",
        "HCHttpCallRequestSetRequestBodyBytes",
        "HCHttpCallRequestSetRequestBodyString",
        "HCHttpCallRequestSetRetryAllowed",
        "HCHttpCallRequestSetRetryCacheId",
        "HCHttpCallRequestSetRetryDelay",
        "HCHttpCallRequestSetTimeout",
        "HCHttpCallRequestSetTimeoutWindow",
        "HCHttpCallRequestSetUrl",
        "HCHttpCallResponseGetHeader",
        "HCHttpCallResponseGetHeaderAtIndex",
        "HCHttpCallResponseGetNetworkErrorCode",
        "HCHttpCallResponseGetNumHeaders",
        "HCHttpCallResponseGetPlatformNetworkErrorMessage",
        "HCHttpCallResponseGetResponseBodyBytes",
        "HCHttpCallResponseGetResponseBodyBytesSize",
        "HCHttpCallResponseGetResponseString",
        "HCHttpCallResponseGetStatusCode",
        "HCHttpCallSetTracing",
        "HCInitialize",
        "HCSettingsGetTraceLevel",
        "HCTraceImplMessage",
        "HCTraceSetEtwEnabled",
    ],
};

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result};
    use crate::pe::Pe64;
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};

    #[test]
    fn pinned_http_rehost_preserves_raw_thunks_and_rejects_iat_tampering() -> Result<()> {
        let retail = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !retail.is_file() {
            return Ok(());
        }
        let original = std::fs::read(retail)?;
        let old_pe = Pe64::parse(&original)?;
        let old_imports = old_pe.parse_imports(&original)?;
        let options = PatchOptions {
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::KeepIndex0,
            detours: Vec::new(),
            extra_detours: Vec::new(),
            byte_patches: Default::default(),
            allow_unpinned: true,
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http: true,
            rehost_bink: false,
        };
        let (mut patched, plan, _) = patch_pe(&original, &options)?;
        let new_pe = Pe64::parse(&patched)?;
        let new_imports = new_pe.parse_imports(&patched)?;
        let verify_patched = |data: &[u8]| {
            HTTP.verify(
                (&old_pe, &original, &old_imports),
                (&new_pe, data, &new_imports),
                &plan.input_sha256,
            )
        };
        assert!(plan.rehost_http);
        verify_patched(&patched)?;

        let offset = new_pe.rva_to_offset(HTTP.iat).context("HTTP IAT offset")?;
        patched[offset] ^= 1;
        // A valid ILT still yields the original names and slots.
        let tampered = new_pe.parse_imports(&patched)?;
        assert_eq!(tampered.len(), new_imports.len());
        assert!(
            verify_patched(&patched)
                .unwrap_err()
                .to_string()
                .contains("HTTP thunk bytes changed")
        );
        assert!(HTTP.select(&old_imports, "wrong digest").is_err());
        Ok(())
    }
}
