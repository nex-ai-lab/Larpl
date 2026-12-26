//! Output is deliberately an offline PE plus verification evidence. The
//! keep-index0 HAL cannot register the new PC setters or observer slots.
use super::{
    Convert, FIXED_SHA, Input, PePlan, PeVerification, check_empty, manifest::LEGACY, patch_title, pe,
};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

pub const PLAN: &str = "cut1_plan.json";
const SHA: &str = "778af9470450afd3426df94e9cd720864c1084969ca3032dee8ea69f533de8b8";
const IMAGE: &str = "1102b4d38ebf3029fa681fbd49f168895b97542476b0e4b1c5f93a38b1e1c1b5";
const RETAIL: &str = "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993";

pub fn check_plan(plan: &PePlan) -> Result<()> {
    ensure!(
        plan.pc_cut1_sha256.as_deref() == Some(SHA)
            && plan.output_sha256 == IMAGE
            && plan.base_detours.len() == 154
            && plan.detours_baked == 546
            && plan.sga_continuation_rva.is_some_and(|r| r != 0),
        "unexpected Cut 1 PE or slot inventory"
    );
    Ok(())
}

pub fn check_report(report: &PeVerification) -> Result<()> {
    ensure!(
        report.pc_cut1_sha256.as_deref() == Some(SHA)
            && report.patched_sha256.as_deref() == Some(IMAGE)
            && report.extra_hal_iat_slots == Some(547)
            && report.extra_continuations_verified == Some(227)
            && report.tls_sites_preserved_verified == Some(53246)
            && report.remaining_xbox_dll_imports == Some(0),
        "incomplete Cut 1 verification"
    );
    Ok(())
}

pub fn emit(
    args: &Convert,
    title: &Input,
    gut: &Path,
    out: &Path,
    patches: &(Input, usize),
) -> Result<()> {
    let manifest = Input::open(&args.tools_dir.join(PLAN), PLAN)?;
    ensure!(
        title.sha == RETAIL && manifest.sha == SHA && patches.0.sha == FIXED_SHA && patches.1 == 23,
        "Cut 1 requires the pinned retail title, Cut 1 plan and 23 fixed writes"
    );
    let hal = args
        .hal_dll
        .as_deref()
        .map(|path| Input::open(path, "Cut 1 HAL"))
        .transpose()?;
    if let Some(hal) = &hal {
        pe::check_cut1_registration(&hal.path)?;
    }
    println!("Offline Cut 1 PE with 154 SGA slots, 392 extras, keep-index0 and manifest {SHA}");
    if args.dry_run {
        println!(
            "Dry run of {} patch and verify in {}",
            gut.display(),
            out.display()
        );
        return Ok(());
    }
    let parent = out.parent().context("missing output parent")?;
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".cut1-")
        .tempdir_in(parent)?;
    let root = stage.path().join("offline");
    fs::create_dir(&root)?;
    let (audit, _) = patch_title(gut, title, &root, &root, None, Some(patches), args)?;
    let image = root.join(LEGACY.title);
    if let Some(hal) = hal {
        ensure!(
            pe::audit_hal_bindings(&image, &hal.path, LEGACY.hal)?.len() == 154,
            "Cut 1 HAL export mismatch"
        );
        hal.confirm()?;
    }
    manifest.copy_to(&root.join(PLAN))?;
    fs::rename(image, root.join("larp-cut1.exe"))?;
    if check_empty(out)? {
        fs::remove_dir(out)?;
    }
    fs::rename(root, out)?;
    println!(
        "Verified {} HAL imports. Offline PE only. A Cut 1 HAL and runtime are required to launch.",
        audit.hal_imports
    );
    Ok(())
}
