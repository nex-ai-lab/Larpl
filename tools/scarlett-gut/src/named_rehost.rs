use anyhow::{Context, Result, ensure};

use crate::pe::{ImportDescriptor, Pe64, SCARLETT_SHA256, is_windows_dll};
use crate::stubs::HAL_DLL_NAME;

pub struct NamedRehost {
    pub label: &'static str,
    pub flag: &'static str,
    pub dll: &'static str,
    pub ilt: u32,
    pub iat: u32,
    pub name: u32,
    pub exports: &'static [&'static str],
}

type Image<'a> = (&'a Pe64, &'a [u8], &'a [ImportDescriptor]);

impl NamedRehost {
    pub fn select(&self, imports: &[ImportDescriptor], input_sha256: &str) -> Result<usize> {
        let (label, flag) = (self.label, self.flag);
        ensure!(
            input_sha256 == SCARLETT_SHA256,
            "{flag} requires pinned retail input"
        );
        let mut matches = imports
            .iter()
            .enumerate()
            .filter(|(_, desc)| desc.dll_name.eq_ignore_ascii_case(self.dll));
        let (index, desc) = matches
            .next()
            .with_context(|| format!("missing retail {label} descriptor"))?;
        ensure!(
            matches.next().is_none() && desc.name_rva == self.name,
            "invalid retail {label} descriptor"
        );
        self.check_slots(desc)?;
        Ok(index)
    }

    fn check_slots(&self, desc: &ImportDescriptor) -> Result<()> {
        let label = self.label;
        ensure!(
            (
                desc.original_first_thunk,
                desc.time_date_stamp,
                desc.forwarder_chain,
                desc.first_thunk
            ) == (self.ilt, 0, 0, self.iat),
            "{label} descriptor thunk addresses or metadata differ from retail"
        );
        ensure!(
            desc.symbols.len() == self.exports.len(),
            "incorrect {label} import count"
        );
        for (index, (symbol, name)) in desc.symbols.iter().zip(self.exports).enumerate() {
            let rva = self.iat + index as u32 * 8;
            ensure!(
                symbol.iat_rva == rva
                    && !symbol.by_ordinal
                    && symbol.name.as_deref() == Some(*name),
                "expected {label} import {name} at {rva:#x}"
            );
        }
        Ok(())
    }

    pub fn verify(&self, original: Image, patched: Image, input_sha256: &str) -> Result<usize> {
        let (label, dll, iat) = (self.label, self.dll, self.iat);
        let (orig_pe, orig_data, orig_imports) = original;
        let (new_pe, new_data, new_imports) = patched;
        let index = self.select(orig_imports, input_sha256)?;
        ensure!(
            new_imports
                .iter()
                .all(|desc| !desc.dll_name.eq_ignore_ascii_case(dll)),
            "{dll} descriptor still present"
        );
        let last = iat + self.exports.len() as u32 * 8 - 8;
        let mut matches = new_imports.iter().filter(|desc| {
            desc.symbols
                .iter()
                .any(|symbol| (iat..=last).contains(&symbol.iat_rva))
        });
        let desc = matches
            .next()
            .with_context(|| format!("missing {label} HAL descriptor"))?;
        ensure!(
            matches.next().is_none()
                && desc.dll_name == HAL_DLL_NAME
                && new_imports
                    .iter()
                    .any(|other| other.dll_name == HAL_DLL_NAME
                        && other.first_thunk != iat
                        && other.name_rva == desc.name_rva),
            "{label} slots must use the shared HAL descriptor name"
        );
        self.check_slots(desc)?;
        ensure!(
            desc.symbols == orig_imports[index].symbols,
            "{label} import hints changed"
        );

        let len = (self.exports.len() + 1) * 8;
        for rva in [self.ilt, iat] {
            let old = orig_pe
                .rva_to_offset(rva)
                .with_context(|| format!("unmapped retail {label} thunk table"))?;
            let new = new_pe
                .rva_to_offset(rva)
                .with_context(|| format!("unmapped patched {label} thunk table"))?;
            let old = orig_data
                .get(old..old + len)
                .with_context(|| format!("truncated retail {label} thunk table"))?;
            let new = new_data
                .get(new..new + len)
                .with_context(|| format!("truncated patched {label} thunk table"))?;
            ensure!(
                old == new && new.ends_with(&[0; 8]),
                "{label} thunk bytes changed at {rva:#x}"
            );
        }
        Ok(index)
    }
}

pub fn non_windows_dlls(imports: &[ImportDescriptor]) -> Vec<String> {
    imports
        .iter()
        .filter(|desc| desc.dll_name != HAL_DLL_NAME && !is_windows_dll(&desc.dll_name))
        .map(|desc| desc.dll_name.clone())
        .collect()
}
