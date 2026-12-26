macro_rules! rr_distant_variant {
    ($($code:tt)*) => { $($code)* };
}

pub mod distant_shadow {
    use super::{PcTranslatePlan, ShaderError, extract_pc_program, link_pc_pass, translate_pc_with_layout};
    use crate::Container;
    use larp_shader_abi::pc::PcPassLayout;
    use std::cell::Cell;

    const PROGRAMS: [u64; 2] = [0xa1b2_0bc4_7e3c_9597, 0xe8c9_6235_8d86_2e3f];

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn patch(code: &mut [u8]) {
        if !ACTIVE.get() {
            return;
        }
        let len = code.len();
        if !matches!(len, 0x55c0 | 0x6340) {
            return;
        }
        let at = match (len, super::code_key(code)) {
            (0x55c0, 0x3e83_9da5_b0de_010d) => 0x4ff4,
            (0x6340, 0x137b_85e3_b21e_102d) => 0x5d8c,
            _ => return,
        };
        let branch = &mut code[at..at + 4];
        assert_eq!(branch, &0xbf88_0136u32.to_le_bytes());
        branch.copy_from_slice(&0xbf82_0136u32.to_le_bytes());
    }

    fn with_patch<R>(
        container: &[u8],
        f: impl FnOnce() -> Result<R, ShaderError>,
    ) -> Result<R, ShaderError> {
        let c = Container::parse(container)?;
        if !PROGRAMS.contains(&super::by_hash::hash(&c)) {
            return Err(ShaderError::Malformed(
                "program has no current-frame distant shadow variant",
            ));
        }
        crate::with_translation_setting(&ACTIVE, true, f)
    }

    /// The bindings of the current-frame program, without those only its skipped history reads name.
    pub fn layout(container: &[u8], variant: u32) -> Result<PcPassLayout, ShaderError> {
        with_patch(container, || {
            let program = extract_pc_program(container, variant)?;
            link_pc_pass(program.family, variant, &[&program])
                .map_err(|_| ShaderError::Malformed("current-frame distant shadow layout does not link"))
        })
    }

    pub fn translate(
        container: &[u8],
        layout: &PcPassLayout,
    ) -> Result<PcTranslatePlan, ShaderError> {
        with_patch(container, || translate_pc_with_layout(container, layout))
    }
}
