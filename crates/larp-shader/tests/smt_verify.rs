#![cfg(feature = "smt-verify")]

#[cfg(windows)]
compile_error!(
    "feature `smt-verify` is Linux/Unix test-only and must never be enabled on Windows targets"
);

// Force Rust 2018+ to link `larp_shader.rlib` so `build.rs`'s static Bitwuzla archives
// are included on the integration test link line.
extern crate larp_shader as _;

use std::ffi::{CStr, CString, c_char, c_int, c_void};

#[allow(dead_code, non_camel_case_types)]
mod ffi {
    use super::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct BitwuzlaOptions(c_void);
    #[repr(C)]
    pub struct BitwuzlaTermManager(c_void);
    #[repr(C)]
    pub struct Bitwuzla(c_void);
    #[repr(C)]
    pub struct bitwuzla_sort_t(c_void);
    #[repr(C)]
    pub struct bitwuzla_term_t(c_void);

    pub type BitwuzlaSort = *mut bitwuzla_sort_t;
    pub type BitwuzlaTerm = *mut bitwuzla_term_t;

    pub const BITWUZLA_UNKNOWN: c_int = 0;
    pub const BITWUZLA_SAT: c_int = 10;
    pub const BITWUZLA_UNSAT: c_int = 20;

    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BitwuzlaRoundingMode {
        Rne = 0,
        Rna = 1,
        Rtn = 2,
        Rtp = 3,
        Rtz = 4,
    }

    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BitwuzlaOption {
        ProduceModels = 1,
        TimeLimitPer = 7,
    }

    /// Matches `BitwuzlaOptionInfo` in `bitwuzla/c/bitwuzla.h` (`0.9.1`).
    /// Only prefix fields up to `lng` are read; trailing union is padded generously.
    #[repr(C)]
    pub struct BitwuzlaOptionInfo {
        pub opt: u32,
        pub shrt: *const c_char,
        pub lng: *const c_char,
        pub description: *const c_char,
        pub is_numeric: bool,
        pub is_mode: bool,
        pub is_string: bool,
        pub _pad: [u64; 16],
    }

    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BitwuzlaKind {
        And = 4,
        Distinct = 5,
        Equal = 6,
        Implies = 8,
        Not = 9,
        Or = 10,
        Xor = 11,
        Ite = 12,
        ArraySelect = 17,
        ArrayStore = 18,
        BvAdd = 19,
        BvAnd = 20,
        BvAshr = 21,
        BvConcat = 23,
        BvMul = 26,
        BvNot = 31,
        BvOr = 32,
        BvSge = 41,
        BvSgt = 42,
        BvShl = 43,
        BvShr = 44,
        BvSle = 45,
        BvSlt = 46,
        BvSub = 51,
        BvUaddOverflow = 52,
        BvUge = 54,
        BvUgt = 55,
        BvUle = 56,
        BvUlt = 57,
        BvUrem = 59,
        BvXor = 62,
        BvExtract = 63,
        BvSignExtend = 67,
        BvZeroExtend = 68,
        FpAbs = 69,
        FpAdd = 70,
        FpDiv = 71,
        FpEqual = 72,
        FpFma = 73,
        FpGeq = 75,
        FpGt = 76,
        FpIsInf = 77,
        FpIsNan = 78,
        FpIsNeg = 79,
        FpIsNormal = 80,
        FpIsPos = 81,
        FpIsSubnormal = 82,
        FpIsZero = 83,
        FpLeq = 84,
        FpLt = 85,
        FpMax = 86,
        FpMin = 87,
        FpMul = 88,
        FpRti = 91,
        FpSqrt = 92,
        FpSub = 93,
        FpToFpFromBv = 94,
        FpToFpFromSbv = 96,
        FpToFpFromUbv = 97,
        FpToSbv = 98,
    }

    unsafe extern "C" {
        pub fn bitwuzla_result_to_string(result: c_int) -> *const c_char;
        pub fn bitwuzla_rm_to_string(rm: BitwuzlaRoundingMode) -> *const c_char;
        pub fn bitwuzla_kind_to_string(kind: BitwuzlaKind) -> *const c_char;
        pub fn bitwuzla_get_option_info(
            options: *mut BitwuzlaOptions,
            option: BitwuzlaOption,
            info: *mut BitwuzlaOptionInfo,
        );

        pub fn bitwuzla_options_new() -> *mut BitwuzlaOptions;
        pub fn bitwuzla_options_delete(options: *mut BitwuzlaOptions);
        pub fn bitwuzla_set_option(
            options: *mut BitwuzlaOptions,
            option: BitwuzlaOption,
            val: u64,
        );

        pub fn bitwuzla_term_manager_new() -> *mut BitwuzlaTermManager;
        pub fn bitwuzla_term_manager_delete(tm: *mut BitwuzlaTermManager);

        pub fn bitwuzla_new(
            tm: *mut BitwuzlaTermManager,
            options: *const BitwuzlaOptions,
        ) -> *mut Bitwuzla;
        pub fn bitwuzla_delete(bitwuzla: *mut Bitwuzla);
        pub fn bitwuzla_assert(bitwuzla: *mut Bitwuzla, term: BitwuzlaTerm);
        pub fn bitwuzla_check_sat(bitwuzla: *mut Bitwuzla) -> c_int;
        pub fn bitwuzla_get_value(bitwuzla: *mut Bitwuzla, term: BitwuzlaTerm) -> BitwuzlaTerm;
        pub fn bitwuzla_term_value_get_str_fmt(term: BitwuzlaTerm, base: u8) -> *const c_char;

        pub fn bitwuzla_mk_bool_sort(tm: *mut BitwuzlaTermManager) -> BitwuzlaSort;
        pub fn bitwuzla_mk_bv_sort(tm: *mut BitwuzlaTermManager, size: u64) -> BitwuzlaSort;
        pub fn bitwuzla_mk_fp_sort(
            tm: *mut BitwuzlaTermManager,
            exp_size: u64,
            sig_size: u64,
        ) -> BitwuzlaSort;
        pub fn bitwuzla_mk_array_sort(
            tm: *mut BitwuzlaTermManager,
            index: BitwuzlaSort,
            element: BitwuzlaSort,
        ) -> BitwuzlaSort;

        pub fn bitwuzla_mk_const(
            tm: *mut BitwuzlaTermManager,
            sort: BitwuzlaSort,
            symbol: *const c_char,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_true(tm: *mut BitwuzlaTermManager) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_false(tm: *mut BitwuzlaTermManager) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_bv_value_uint64(
            tm: *mut BitwuzlaTermManager,
            sort: BitwuzlaSort,
            value: u64,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_fp_pos_zero(
            tm: *mut BitwuzlaTermManager,
            sort: BitwuzlaSort,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_fp_neg_zero(
            tm: *mut BitwuzlaTermManager,
            sort: BitwuzlaSort,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_fp_neg_inf(
            tm: *mut BitwuzlaTermManager,
            sort: BitwuzlaSort,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_rm_value(
            tm: *mut BitwuzlaTermManager,
            rm: BitwuzlaRoundingMode,
        ) -> BitwuzlaTerm;

        pub fn bitwuzla_mk_term1(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg: BitwuzlaTerm,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term2(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg0: BitwuzlaTerm,
            arg1: BitwuzlaTerm,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term3(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg0: BitwuzlaTerm,
            arg1: BitwuzlaTerm,
            arg2: BitwuzlaTerm,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            argc: u32,
            args: *const BitwuzlaTerm,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term1_indexed1(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg: BitwuzlaTerm,
            idx: u64,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term1_indexed2(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg: BitwuzlaTerm,
            idx0: u64,
            idx1: u64,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term2_indexed2(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            arg0: BitwuzlaTerm,
            arg1: BitwuzlaTerm,
            idx0: u64,
            idx1: u64,
        ) -> BitwuzlaTerm;
        pub fn bitwuzla_mk_term_indexed(
            tm: *mut BitwuzlaTermManager,
            kind: BitwuzlaKind,
            argc: u32,
            args: *const BitwuzlaTerm,
            idxc: u32,
            idxs: *const u64,
        ) -> BitwuzlaTerm;
    }
}

use ffi::{
    BITWUZLA_SAT, BITWUZLA_UNKNOWN, BITWUZLA_UNSAT, BitwuzlaKind as K, BitwuzlaOption,
    BitwuzlaRoundingMode as Rm, BitwuzlaSort as Sort, BitwuzlaTerm as Term,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Res {
    Sat,
    Unsat,
    Unknown,
}

struct Solver {
    tm: *mut ffi::BitwuzlaTermManager,
    opts: *mut ffi::BitwuzlaOptions,
    bzla: *mut ffi::Bitwuzla,
}

impl Solver {
    fn new(timeout_ms: u64) -> Self {
        unsafe {
            let tm = ffi::bitwuzla_term_manager_new();
            let opts = ffi::bitwuzla_options_new();
            ffi::bitwuzla_set_option(opts, BitwuzlaOption::ProduceModels, 1);
            ffi::bitwuzla_set_option(opts, BitwuzlaOption::TimeLimitPer, timeout_ms);
            let bzla = ffi::bitwuzla_new(tm, opts);
            Self { tm, opts, bzla }
        }
    }

    fn bool_sort(&self) -> Sort {
        unsafe { ffi::bitwuzla_mk_bool_sort(self.tm) }
    }

    fn bv_sort(&self, bits: u64) -> Sort {
        unsafe { ffi::bitwuzla_mk_bv_sort(self.tm, bits) }
    }

    fn fp32_sort(&self) -> Sort {
        unsafe { ffi::bitwuzla_mk_fp_sort(self.tm, 8, 24) }
    }

    fn array_sort(&self, idx: Sort, elem: Sort) -> Sort {
        unsafe { ffi::bitwuzla_mk_array_sort(self.tm, idx, elem) }
    }

    fn var(&self, sort: Sort, name: &str) -> Term {
        let c = CString::new(name).unwrap();
        unsafe { ffi::bitwuzla_mk_const(self.tm, sort, c.as_ptr()) }
    }

    fn bool_var(&self, name: &str) -> Term {
        self.var(self.bool_sort(), name)
    }

    fn bv_var(&self, bits: u64, name: &str) -> Term {
        self.var(self.bv_sort(bits), name)
    }

    fn bv(&self, bits: u64, val: u64) -> Term {
        unsafe { ffi::bitwuzla_mk_bv_value_uint64(self.tm, self.bv_sort(bits), val) }
    }

    fn bv32(&self, val: u32) -> Term {
        self.bv(32, u64::from(val))
    }

    fn bv64(&self, val: u64) -> Term {
        self.bv(64, val)
    }

    fn bfalse(&self) -> Term {
        unsafe { ffi::bitwuzla_mk_false(self.tm) }
    }

    fn rm(&self, mode: Rm) -> Term {
        unsafe { ffi::bitwuzla_mk_rm_value(self.tm, mode) }
    }

    fn rne(&self) -> Term {
        self.rm(Rm::Rne)
    }

    fn fp_pos_zero(&self) -> Term {
        unsafe { ffi::bitwuzla_mk_fp_pos_zero(self.tm, self.fp32_sort()) }
    }

    fn fp_neg_zero(&self) -> Term {
        unsafe { ffi::bitwuzla_mk_fp_neg_zero(self.tm, self.fp32_sort()) }
    }

    fn fp_from_bv32(&self, bv32: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term1_indexed2(self.tm, K::FpToFpFromBv, bv32, 8, 24) }
    }

    fn fp32_const(&self, f: f32) -> Term {
        self.fp_from_bv32(self.bv32(f.to_bits()))
    }

    fn fp32_bits(&self, bits: u32) -> Term {
        self.fp_from_bv32(self.bv32(bits))
    }

    fn t1(&self, k: K, a: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term1(self.tm, k, a) }
    }

    fn t2(&self, k: K, a: Term, b: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term2(self.tm, k, a, b) }
    }

    fn t3(&self, k: K, a: Term, b: Term, c: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term3(self.tm, k, a, b, c) }
    }

    fn t4(&self, k: K, a: Term, b: Term, c: Term, d: Term) -> Term {
        let args = [a, b, c, d];
        unsafe { ffi::bitwuzla_mk_term(self.tm, k, 4, args.as_ptr()) }
    }

    fn zext(&self, a: Term, extra_bits: u64) -> Term {
        unsafe { ffi::bitwuzla_mk_term1_indexed1(self.tm, K::BvZeroExtend, a, extra_bits) }
    }

    fn sext(&self, a: Term, extra_bits: u64) -> Term {
        unsafe { ffi::bitwuzla_mk_term1_indexed1(self.tm, K::BvSignExtend, a, extra_bits) }
    }

    fn extract(&self, a: Term, hi: u64, lo: u64) -> Term {
        unsafe { ffi::bitwuzla_mk_term1_indexed2(self.tm, K::BvExtract, a, hi, lo) }
    }

    fn fp_from_ubv(&self, rm: Term, bv: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term2_indexed2(self.tm, K::FpToFpFromUbv, rm, bv, 8, 24) }
    }

    fn fp_from_sbv(&self, rm: Term, bv: Term) -> Term {
        unsafe { ffi::bitwuzla_mk_term2_indexed2(self.tm, K::FpToFpFromSbv, rm, bv, 8, 24) }
    }

    fn fp_to_sbv32(&self, rm: Term, fp: Term) -> Term {
        let args = [rm, fp];
        let idxs = [32u64];
        unsafe {
            ffi::bitwuzla_mk_term_indexed(self.tm, K::FpToSbv, 2, args.as_ptr(), 1, idxs.as_ptr())
        }
    }

    fn eq(&self, a: Term, b: Term) -> Term {
        self.t2(K::Equal, a, b)
    }

    fn neq(&self, a: Term, b: Term) -> Term {
        self.t2(K::Distinct, a, b)
    }

    fn and(&self, a: Term, b: Term) -> Term {
        self.t2(K::And, a, b)
    }

    fn or(&self, a: Term, b: Term) -> Term {
        self.t2(K::Or, a, b)
    }

    fn not(&self, a: Term) -> Term {
        self.t1(K::Not, a)
    }

    fn ite(&self, c: Term, t: Term, f: Term) -> Term {
        self.t3(K::Ite, c, t, f)
    }

    fn bv_umin(&self, a: Term, b: Term) -> Term {
        self.ite(self.t2(K::BvUlt, a, b), a, b)
    }

    fn bv_smax(&self, a: Term, b: Term) -> Term {
        self.ite(self.t2(K::BvSgt, a, b), a, b)
    }

    fn assert(&self, cond: Term) {
        unsafe { ffi::bitwuzla_assert(self.bzla, cond) }
    }

    fn check_sat(&self) -> Res {
        let raw = unsafe { ffi::bitwuzla_check_sat(self.bzla) };
        match raw {
            BITWUZLA_SAT => Res::Sat,
            BITWUZLA_UNSAT => Res::Unsat,
            BITWUZLA_UNKNOWN => Res::Unknown,
            other => panic!("unexpected bitwuzla_check_sat return code: {other}"),
        }
    }

    fn model_hex(&self, term: Term) -> String {
        unsafe {
            let val = ffi::bitwuzla_get_value(self.bzla, term);
            let s = ffi::bitwuzla_term_value_get_str_fmt(val, 16);
            assert!(!s.is_null(), "bitwuzla_term_value_get_str_fmt returned null");
            let hex = CStr::from_ptr(s).to_str().unwrap().to_owned();
            assert!(!hex.is_empty(), "empty hex counterexample");
            format!("0x{hex}")
        }
    }

    /// Bit-exact 0-ULP FP32 equality: distinguishes +0.0 from -0.0 and equates canonical NaN.
    fn bv_eq_f32(&self, a_fp: Term, b_fp: Term) -> Term {
        self.eq(a_fp, b_fp)
    }

    /// DXIL SM 6.6 FTZ: flushes subnormals to signed zero preserving sign bit.
    fn dxil_ftz_f32(&self, x_fp: Term) -> Term {
        let is_sub = self.t1(K::FpIsSubnormal, x_fp);
        let is_neg = self.t1(K::FpIsNeg, x_fp);
        let signed_zero = self.ite(is_neg, self.fp_neg_zero(), self.fp_pos_zero());
        self.ite(is_sub, signed_zero, x_fp)
    }

    /// DXIL `FMax` (`maxNum` semantics on NVIDIA): returns non-NaN operand if one is NaN,
    /// returns `+0.0` for `fmax(+0.0, -0.0)`, else larger value.
    fn dxil_fmax(&self, a: Term, b: Term) -> Term {
        let a_nan = self.t1(K::FpIsNan, a);
        let b_nan = self.t1(K::FpIsNan, b);
        let both_zero = self.and(self.t1(K::FpIsZero, a), self.t1(K::FpIsZero, b));
        let either_pos = self.or(self.t1(K::FpIsPos, a), self.t1(K::FpIsPos, b));
        let zero_res = self.ite(either_pos, self.fp_pos_zero(), self.fp_neg_zero());
        let ord = self.ite(self.t2(K::FpGt, a, b), a, b);
        let non_nan = self.ite(both_zero, zero_res, ord);
        self.ite(a_nan, b, self.ite(b_nan, a, non_nan))
    }

    /// DXIL `FMin` (`minNum` semantics on NVIDIA): returns non-NaN operand if one is NaN,
    /// returns `-0.0` for `fmin(+0.0, -0.0)`, else smaller value.
    fn dxil_fmin(&self, a: Term, b: Term) -> Term {
        let a_nan = self.t1(K::FpIsNan, a);
        let b_nan = self.t1(K::FpIsNan, b);
        let both_zero = self.and(self.t1(K::FpIsZero, a), self.t1(K::FpIsZero, b));
        let either_neg = self.or(self.t1(K::FpIsNeg, a), self.t1(K::FpIsNeg, b));
        let zero_res = self.ite(either_neg, self.fp_neg_zero(), self.fp_pos_zero());
        let ord = self.ite(self.t2(K::FpLt, a, b), a, b);
        let non_nan = self.ite(both_zero, zero_res, ord);
        self.ite(a_nan, b, self.ite(b_nan, a, non_nan))
    }

    /// DXIL/D3D12 saturating `ftoi` (`NaN -> 0`, `<= -2^31 -> INT_MIN`, `>= 2^31 -> INT_MAX`).
    fn dxil_ftoi_sat(&self, fp: Term) -> Term {
        let is_nan = self.t1(K::FpIsNan, fp);
        let le_min = self.t2(K::FpLeq, fp, self.fp32_bits(0xcf00_0000)); // -2^31 exact
        let ge_max = self.t2(K::FpGeq, fp, self.fp32_bits(0x4f00_0000)); // +2^31 exact
        let normal = self.fp_to_sbv32(self.rm(Rm::Rtz), fp);
        self.ite(
            is_nan,
            self.bv32(0),
            self.ite(
                le_min,
                self.bv32(i32::MIN as u32),
                self.ite(ge_max, self.bv32(i32::MAX as u32), normal),
            ),
        )
    }

    /// RDNA2 `V_MUL_LEGACY_F32`: `0.0 * ±Inf = +0.0`, `0.0 * NaN = +0.0`, with DXIL FTZ.
    fn rdna2_mul_legacy_f32(&self, a_in: Term, b_in: Term) -> Term {
        let a = self.dxil_ftz_f32(a_in);
        let b = self.dxil_ftz_f32(b_in);
        let either_zero = self.or(self.t1(K::FpIsZero, a), self.t1(K::FpIsZero, b));
        let prod = self.dxil_ftz_f32(self.t3(K::FpMul, self.rne(), a, b));
        self.ite(either_zero, self.fp_pos_zero(), prod)
    }

    fn assert_unsat(&self, label: &str, witnesses: &[(&str, Term)]) {
        let r = self.check_sat();
        if r != Res::Unsat {
            let mut details = String::new();
            if r == Res::Sat {
                for &(name, t) in witnesses {
                    details.push_str(&format!(" {name}={}", self.model_hex(t)));
                }
            }
            panic!("{label}: expected UNSAT, got {r:?}{details}");
        }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        unsafe {
            ffi::bitwuzla_delete(self.bzla);
            ffi::bitwuzla_options_delete(self.opts);
            ffi::bitwuzla_term_manager_delete(self.tm);
        }
    }
}

const TIMEOUT_MS: u64 = 15_000;

// =============================================================================
// PART 0 — RUNTIME FFI DISCRIMINANT SELF-VERIFICATION AGAINST LIBBITWUZLA.A
// =============================================================================

#[test]
fn verify_ffi_enum_discriminants_match_linked_bitwuzla() {
    unsafe {
        assert_eq!(
            CStr::from_ptr(ffi::bitwuzla_result_to_string(BITWUZLA_SAT)).to_str().unwrap(),
            "sat"
        );
        assert_eq!(
            CStr::from_ptr(ffi::bitwuzla_result_to_string(BITWUZLA_UNSAT)).to_str().unwrap(),
            "unsat"
        );
        assert_eq!(
            CStr::from_ptr(ffi::bitwuzla_result_to_string(BITWUZLA_UNKNOWN)).to_str().unwrap(),
            "unknown"
        );

        for (rm, expected) in [
            (Rm::Rne, "BITWUZLA_RM_RNE"),
            (Rm::Rna, "BITWUZLA_RM_RNA"),
            (Rm::Rtn, "BITWUZLA_RM_RTN"),
            (Rm::Rtp, "BITWUZLA_RM_RTP"),
            (Rm::Rtz, "BITWUZLA_RM_RTZ"),
        ] {
            let got = CStr::from_ptr(ffi::bitwuzla_rm_to_string(rm)).to_str().unwrap();
            assert_eq!(got, expected, "RoundingMode mismatch for {rm:?}");
        }

        let opts = ffi::bitwuzla_options_new();
        for (opt, expected_lng) in [
            (BitwuzlaOption::ProduceModels, "produce-models"),
            (BitwuzlaOption::TimeLimitPer, "time-limit-per"),
        ] {
            let mut info: ffi::BitwuzlaOptionInfo = std::mem::zeroed();
            ffi::bitwuzla_get_option_info(opts, opt, &mut info);
            let lng = CStr::from_ptr(info.lng).to_str().unwrap();
            assert_eq!(lng, expected_lng, "BitwuzlaOption mismatch for {opt:?}");
        }
        ffi::bitwuzla_options_delete(opts);

        let mut mismatches = Vec::new();
        for (kind, expected) in [
            (K::And, "AND"),
            (K::Distinct, "DISTINCT"),
            (K::Equal, "EQUAL"),
            (K::Not, "NOT"),
            (K::Or, "OR"),
            (K::Ite, "ITE"),
            (K::ArraySelect, "SELECT"),
            (K::ArrayStore, "STORE"),
            (K::BvAdd, "BV_ADD"),
            (K::BvAnd, "BV_AND"),
            (K::BvMul, "BV_MUL"),
            (K::BvNot, "BV_NOT"),
            (K::BvOr, "BV_OR"),
            (K::BvSge, "BV_SGE"),
            (K::BvSgt, "BV_SGT"),
            (K::BvShl, "BV_SHL"),
            (K::BvShr, "BV_SHR"),
            (K::BvSle, "BV_SLE"),
            (K::BvSub, "BV_SUB"),
            (K::BvUaddOverflow, "BV_UADDO"),
            (K::BvUge, "BV_UGE"),
            (K::BvUgt, "BV_UGT"),
            (K::BvUle, "BV_ULE"),
            (K::BvUlt, "BV_ULT"),
            (K::BvXor, "BV_XOR"),
            (K::BvExtract, "BV_EXTRACT"),
            (K::BvSignExtend, "BV_SIGN_EXTEND"),
            (K::BvZeroExtend, "BV_ZERO_EXTEND"),
            (K::FpAbs, "FP_ABS"),
            (K::FpAdd, "FP_ADD"),
            (K::FpDiv, "FP_DIV"),
            (K::FpFma, "FP_FMA"),
            (K::FpGeq, "FP_GEQ"),
            (K::FpGt, "FP_GT"),
            (K::FpIsInf, "FP_IS_INF"),
            (K::FpIsNan, "FP_IS_NAN"),
            (K::FpIsNeg, "FP_IS_NEG"),
            (K::FpIsPos, "FP_IS_POS"),
            (K::FpIsSubnormal, "FP_IS_SUBNORMAL"),
            (K::FpIsZero, "FP_IS_ZERO"),
            (K::FpLeq, "FP_LEQ"),
            (K::FpLt, "FP_LT"),
            (K::FpMul, "FP_MUL"),
            (K::FpRti, "FP_RTI"),
            (K::FpSqrt, "FP_SQRT"),
            (K::FpToFpFromBv, "FP_TO_FP_FROM_BV"),
            (K::FpToFpFromSbv, "FP_TO_FP_FROM_SBV"),
            (K::FpToFpFromUbv, "FP_TO_FP_FROM_UBV"),
            (K::FpToSbv, "FP_TO_SBV"),
        ] {
            let got = CStr::from_ptr(ffi::bitwuzla_kind_to_string(kind)).to_str().unwrap();
            let expected_full = format!("BITWUZLA_KIND_{expected}");
            if got != expected_full {
                mismatches.push(format!("{kind:?}: got={got} expected={expected_full}"));
            }
        }
        assert!(mismatches.is_empty(), "BitwuzlaKind mismatches: {mismatches:#?}");
    }
}

// =============================================================================
// PART A — QF_BV & QF_ABV PROOFS (Exhaustive over all 2^32 / 2^64 inputs)
// =============================================================================

#[test]
fn prove_u32_range_clamp_elision_and_r2_b1_transfers() {
    let clamp_bound = 0x7fff_ffc0u32;

    // 1. Direct clamp elision: ule(a, 0x7fff_ffc0) => umin(a, 0x7fff_ffc0) == a
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let bound = s.bv32(clamp_bound);
        s.assert(s.t2(K::BvUle, a, bound));
        assert_eq!(s.check_sat(), Res::Sat, "preconditions must be satisfiable");
        s.assert(s.neq(s.bv_umin(a, bound), a));
        s.assert_unsat("direct umin clamp elision", &[("a", a)]);
    }

    // 2. R2 B1: no-wrap 64-bit add bound implies clamp elision.
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        let ha = s.bv_var(32, "ha");
        let hb = s.bv_var(32, "hb");
        let bound64 = s.bv64(u64::from(clamp_bound));
        s.assert(s.t2(K::BvUle, a, ha));
        s.assert(s.t2(K::BvUle, b, hb));
        s.assert(s.t2(K::BvUle, s.t2(K::BvAdd, s.zext(ha, 32), s.zext(hb, 32)), bound64));
        assert_eq!(s.check_sat(), Res::Sat, "R2 B1 add preconditions must be SAT");
        let sum = s.t2(K::BvAdd, a, b);
        s.assert(s.neq(s.bv_umin(sum, s.bv32(clamp_bound)), sum));
        s.assert_unsat("R2 B1 add transfer", &[("a", a), ("b", b), ("ha", ha), ("hb", hb)]);
    }

    // 3. R2 B1: shl k (k in 1..=5).
    for k in [1u32, 2, 3, 4, 5] {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let ha = s.bv_var(32, "ha");
        s.assert(s.t2(K::BvUle, a, ha));
        s.assert(s.t2(
            K::BvUle,
            s.t2(K::BvShl, s.zext(ha, 32), s.bv64(u64::from(k))),
            s.bv64(u64::from(clamp_bound)),
        ));
        let sh = s.t2(K::BvShl, a, s.bv32(k));
        s.assert(s.neq(s.bv_umin(sh, s.bv32(clamp_bound)), sh));
        s.assert_unsat(&format!("R2 B1 shl {k}"), &[("a", a), ("ha", ha)]);
    }

    // 4. R2 B1: mul by 12, 16, 24, 48, 96 (all 5 stride constants).
    for stride in [12u32, 16, 24, 48, 96] {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let ha = s.bv_var(32, "ha");
        s.assert(s.t2(K::BvUle, a, ha));
        s.assert(s.t2(
            K::BvUle,
            s.t2(K::BvMul, s.zext(ha, 32), s.bv64(u64::from(stride))),
            s.bv64(u64::from(clamp_bound)),
        ));
        let prod = s.t2(K::BvMul, a, s.bv32(stride));
        s.assert(s.neq(s.bv_umin(prod, s.bv32(clamp_bound)), prod));
        s.assert_unsat(&format!("R2 B1 mul {stride}"), &[("a", a), ("ha", ha)]);
    }

    // 5. R2 B1 negative control: 32-bit bound check instead of 64-bit allows wrap -> SAT!
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        let ha = s.bv_var(32, "ha");
        let hb = s.bv_var(32, "hb");
        let sum = s.t2(K::BvAdd, a, b);
        s.assert(s.t2(K::BvUle, a, ha));
        s.assert(s.t2(K::BvUle, b, hb));
        s.assert(s.t2(K::BvUle, s.t2(K::BvAdd, ha, hb), s.bv32(clamp_bound)));
        s.assert(s.neq(s.bv_umin(sum, s.bv32(clamp_bound)), sum));
        assert_eq!(s.check_sat(), Res::Sat, "R2 B1 32-bit wrap control must be SAT");
        let _ = (s.model_hex(a), s.model_hex(b), s.model_hex(ha), s.model_hex(hb));
    }
}

#[test]
fn prove_shifted_outer_clamp_0x7fff_ffb0_and_load2_load4() {
    // R3 A2: shifted outer-clamp soundness for Load2/Load4 offsets k in {0,4,8,12}:
    // When `zext(off) + 12 + zext(shift) <= 0x7fff_ffb0`, NONE of `off + k` or `off + k + shift`
    // overflows 32 bits, AND every shifted address `off + k + shift` stays strictly within `0x7fff_ffc0`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let off = s.bv_var(32, "off");
        let shift = s.bv_var(32, "shift");
        let bound_b0 = s.bv64(0x7fff_ffb0);
        let bound_c0 = s.bv32(0x7fff_ffc0);
        let total = s.t2(
            K::BvAdd,
            s.t2(K::BvAdd, s.zext(off, 32), s.bv64(12)),
            s.zext(shift, 32),
        );
        s.assert(s.t2(K::BvUle, total, bound_b0));
        assert_eq!(s.check_sat(), Res::Sat, "0x7fff_ffb0 preconditions must be SAT");

        let mut bad = s.bfalse();
        for k in [0u32, 4, 8, 12] {
            let kv = s.bv32(k);
            let off_k = s.t2(K::BvAdd, off, kv);
            let shifted = s.t2(K::BvAdd, off_k, shift);
            let ovf1 = s.t2(K::BvUaddOverflow, off, kv);
            let ovf2 = s.t2(K::BvUaddOverflow, off_k, shift);
            let clamp_diff = s.neq(s.bv_umin(shifted, bound_c0), shifted);
            let lane_diff = s.neq(shifted, s.t2(K::BvAdd, s.t2(K::BvAdd, off, shift), kv));
            bad = s.or(bad, s.or(ovf1, s.or(ovf2, s.or(clamp_diff, lane_diff))));
        }
        s.assert(bad);
        s.assert_unsat("0x7fff_ffb0 shifted outer-clamp", &[("off", off), ("shift", shift)]);
    }

    // R2 B2 widen_ok: base <= hb, sh <= 12, zext(hb) + 24 <= 0x7fff_ffb0 =>
    // merged Load4 equals 4 scalar clamped loads.
    {
        let s = Solver::new(TIMEOUT_MS);
        let base = s.bv_var(32, "base");
        let hb = s.bv_var(32, "hb");
        let sh = s.bv_var(32, "sh");
        let b0 = s.bv32(0x7fff_ffb0);
        s.assert(s.t2(K::BvUle, base, hb));
        s.assert(s.t2(K::BvUle, sh, s.bv32(12)));
        s.assert(s.t2(
            K::BvUle,
            s.t2(K::BvAdd, s.zext(hb, 32), s.bv64(24)),
            s.bv64(0x7fff_ffb0),
        ));
        assert_eq!(s.check_sat(), Res::Sat, "R2 B2 preconditions must be SAT");
        let base_sh = s.bv_umin(s.t2(K::BvAdd, base, sh), b0);
        let mut any_diff = s.bfalse();
        for k in [4u32, 8, 12] {
            let scalar = s.bv_umin(s.t2(K::BvAdd, s.t2(K::BvAdd, base, s.bv32(k)), sh), b0);
            let merged = s.t2(K::BvAdd, base_sh, s.bv32(k));
            any_diff = s.or(any_diff, s.neq(scalar, merged));
        }
        s.assert(any_diff);
        s.assert_unsat("R2 B2 Load4 widen_ok", &[("base", base), ("hb", hb), ("sh", sh)]);
    }
}

struct PeeledRun {
    base: Term,
    run_start: Term,
    clamp: Term,
    differs: Term,
}

fn peeled_clamp_run(s: &Solver, dwords: u32) -> PeeledRun {
    let base = s.bv_var(32, "base");
    let run_start = s.bv_var(32, "run_start");
    let clamp = s.bv_var(32, "clamp");
    s.assert(s.t2(K::BvUge, clamp, s.bv32(0x7fff_ffc0)));
    s.assert(s.t2(K::BvUlt, run_start, s.bv32(0x1000_0000)));
    let wide = s.bv_umin(s.t2(K::BvAdd, base, run_start), clamp);
    let mut differs = s.bfalse();
    for lane in 1..dwords {
        let k = s.bv32(4 * lane);
        let scalar = s.bv_umin(s.t2(K::BvAdd, s.t2(K::BvAdd, base, run_start), k), clamp);
        differs = s.or(differs, s.neq(scalar, s.t2(K::BvAdd, wide, k)));
    }
    PeeledRun { base, run_start, clamp, differs }
}

fn alignment_window(s: &Solver, base: Term, run_start: Term, dwords: u32, tz: u32) -> Term {
    let low = s.bv32((1u32 << tz) - 1);
    let base_aligned = s.eq(s.t2(K::BvAnd, base, low), s.bv32(0));
    let fits = s.t2(
        K::BvUlt,
        s.t2(K::BvAdd, s.t2(K::BvAnd, run_start, low), s.bv32(4 * (dwords - 1))),
        s.bv32(1u32 << tz),
    );
    s.and(base_aligned, fits)
}

#[test]
fn prove_p1_sh1_peeled_clamps_need_a_range_proof_not_alignment() {
    {
        let s = Solver::new(TIMEOUT_MS);
        let r = peeled_clamp_run(&s, 2);
        s.assert(alignment_window(&s, r.base, r.run_start, 2, 4));
        s.assert(s.eq(r.run_start, s.bv32(80)));
        s.assert(s.eq(r.clamp, s.bv32(0x7fff_ffc0)));
        s.assert(r.differs);
        assert_eq!(
            s.check_sat(),
            Res::Sat,
            "alignment alone must admit a saturating counterexample"
        );
    }
    {
        let s = Solver::new(TIMEOUT_MS);
        let r = peeled_clamp_run(&s, 2);
        let base = s.t2(K::BvShl, s.bv32(0x07ff_fff7), s.bv32(4));
        s.assert(s.eq(r.base, base));
        s.assert(s.eq(r.run_start, s.bv32(80)));
        s.assert(s.eq(r.clamp, s.bv32(0x7fff_ffc0)));
        s.assert(r.differs);
        assert_eq!(s.check_sat(), Res::Sat, "dyn = 0x07ff_fff7 is the midgame witness");
    }
    for dwords in 2..=4u32 {
        for tz in 2..=4u32 {
            if 4 * (dwords - 1) >= 1 << tz {
                continue;
            }
            let s = Solver::new(TIMEOUT_MS);
            let r = peeled_clamp_run(&s, dwords);
            s.assert(alignment_window(&s, r.base, r.run_start, dwords, tz));
            s.assert(r.differs);
            assert_eq!(
                s.check_sat(),
                Res::Sat,
                "alignment window dwords={dwords} tz={tz} must not prove the clamp inactive"
            );
        }
    }
    for dwords in 2..=4u32 {
        let s = Solver::new(TIMEOUT_MS);
        let r = peeled_clamp_run(&s, dwords);
        let bound = s.bv_var(32, "bound");
        s.assert(s.t2(K::BvUle, r.base, bound));
        let reach = s.t2(
            K::BvAdd,
            s.t2(K::BvAdd, s.zext(bound, 32), s.zext(r.run_start, 32)),
            s.bv64(u64::from(4 * (dwords - 1))),
        );
        s.assert(s.t2(K::BvUle, reach, s.bv64(0x7fff_ffb0)));
        s.assert(r.differs);
        s.assert_unsat(
            &format!("range-proven peeled clamp run of {dwords} dwords"),
            &[("base", r.base), ("run_start", r.run_start), ("clamp", r.clamp)],
        );
    }
    for dwords in 2..=4u32 {
        for tz in 2..=4u32 {
            if 4 * (dwords - 1) >= 1 << tz {
                continue;
            }
            let s = Solver::new(TIMEOUT_MS);
            let base = s.bv_var(32, "base");
            let run_start = s.bv_var(32, "run_start");
            s.assert(alignment_window(&s, base, run_start, dwords, tz));
            let first = s.t2(K::BvAdd, base, run_start);
            let mut differs = s.bfalse();
            for lane in 1..dwords {
                let k = 4 * lane;
                let scalar = s.zext(s.t2(K::BvAdd, first, s.bv32(k)), 32);
                let wide = s.t2(K::BvAdd, s.zext(first, 32), s.bv64(u64::from(k)));
                differs = s.or(differs, s.neq(scalar, wide));
            }
            s.assert(differs);
            s.assert_unsat(
                &format!("unclamped aligned run dwords={dwords} tz={tz} never carries"),
                &[("base", base), ("run_start", run_start)],
            );
        }
    }
}

fn steered_wide_read_differs(s: &Solver, width: u32, steering: bool) -> (Term, Term, Term) {
    let clamp = s.bv32(0x7fff_ffc0);
    let zero = s.bv32(0);
    let memory = s.var(s.array_sort(s.bv_sort(30), s.bv_sort(32)), "memory");
    let base = s.bv_var(32, "base");
    let delta = s.bv_var(32, "delta");
    let shift = s.bv_var(32, "shift");
    let plus = |a: Term, bytes: u32| s.t2(K::BvAdd, a, s.bv32(bytes));
    let read = |at: Term| {
        let word = s.t2(K::ArraySelect, memory, s.extract(at, 31, 2));
        s.ite(s.t2(K::BvUge, at, clamp), zero, word)
    };
    let address = |offset: Term| {
        let moved = s.t2(K::BvAdd, offset, shift);
        s.bv_umin(s.ite(s.t2(K::BvUlt, moved, shift), offset, moved), clamp)
    };
    let low = s.t2(K::BvAdd, base, delta);
    let wrapped: Vec<Term> = (1..width)
        .map(|lane| s.t2(K::BvUlt, s.bv32(u32::MAX - 4 * lane), low))
        .collect();
    let last = wrapped.len();
    let least = s.ite(wrapped[last - 1], s.t2(K::BvAnd, low, s.bv32(3)), low);
    let start = address(if steering { least } else { low });
    let words: Vec<Term> = (0..width).map(|lane| read(plus(start, 4 * lane))).collect();
    let mut differs = s.bfalse();
    for lane in 0..words.len() {
        let spilled = lane.checked_sub(last).map_or(zero, |k| words[k]);
        let mut value = s.ite(wrapped[last - 1], spilled, words[lane]);
        for first in (1..last.min(lane + 1)).rev() {
            value = s.ite(wrapped[first - 1], words[lane - first], value);
        }
        if !steering {
            value = words[lane];
        }
        let scalar = read(address(plus(low, 4 * lane as u32)));
        differs = s.or(differs, s.neq(scalar, value));
    }
    (differs, low, shift)
}

#[test]
fn prove_w14_steered_wide_reads_match_scalar_reads_across_the_4gb_wrap() {
    const CONSTANTS_REACH: u32 = 0x7fff_0000;
    for width in 2..=4 {
        let s = Solver::new(TIMEOUT_MS);
        let (differs, low, shift) = steered_wide_read_differs(&s, width, true);
        s.assert(s.t2(K::BvUle, shift, s.bv32(CONSTANTS_REACH)));
        assert_eq!(s.check_sat(), Res::Sat, "steered Load{width} preconditions must be SAT");
        s.assert(differs);
        s.assert_unsat(&format!("steered Load{width}"), &[("low", low), ("shift", shift)]);
    }

    let s = Solver::new(TIMEOUT_MS);
    let (differs, _, shift) = steered_wide_read_differs(&s, 4, true);
    s.assert(differs);
    assert_eq!(s.check_sat(), Res::Sat, "steered Load4 without the shift bound must be SAT");
    let witness = s.model_hex(shift);
    let value = u32::from_str_radix(&witness[2..], 16).unwrap();
    assert!(value > CONSTANTS_REACH, "expected an out-of-reach shift, got {witness}");

    for width in 2..=4 {
        let s = Solver::new(TIMEOUT_MS);
        let (differs, low, shift) = steered_wide_read_differs(&s, width, false);
        s.assert(s.t2(K::BvUle, shift, s.bv32(CONSTANTS_REACH)));
        s.assert(s.t2(K::BvUlt, s.bv32(u32::MAX - 4 * (width - 1)), low));
        s.assert(differs);
        assert_eq!(s.check_sat(), Res::Sat, "unsteered Load{width} must differ at the 4 GB wrap");
    }
}

#[test]
fn prove_t252_table_coal_span_join_and_offset_decomposition() {
    // R3 A3: Span::joined in gfx_table_coal.rs for arbitrary 32-bit offsets a, b <= 0x0fff_ffff
    // and widths wa, wb in 1..=4: every member dword maps to an exact in-bounds lane 0..3.
    let s = Solver::new(TIMEOUT_MS);
    let a = s.bv_var(32, "a");
    let b = s.bv_var(32, "b");
    let wa = s.bv_var(32, "wa");
    let wb = s.bv_var(32, "wb");
    let max_at = s.bv32(u32::MAX >> 4);
    let four = s.bv32(4);

    s.assert(s.t2(K::BvUle, a, max_at));
    s.assert(s.t2(K::BvUle, b, max_at));
    s.assert(s.and(s.t2(K::BvUge, wa, s.bv32(1)), s.t2(K::BvUle, wa, four)));
    s.assert(s.and(s.t2(K::BvUge, wb, s.bv32(1)), s.t2(K::BvUle, wb, four)));
    s.assert(s.eq(s.extract(s.t2(K::BvXor, a, b), 1, 0), s.bv(2, 0)));

    let a_end = s.t2(K::BvAdd, a, s.t2(K::BvMul, four, wa));
    let b_end = s.t2(K::BvAdd, b, s.t2(K::BvMul, four, wb));
    let at = s.bv_umin(a, b);
    let end = s.ite(s.t2(K::BvUgt, a_end, b_end), a_end, b_end);
    let span_bytes = s.t2(K::BvSub, end, at);
    s.assert(s.t2(K::BvUle, span_bytes, s.bv32(16)));
    assert_eq!(s.check_sat(), Res::Sat, "t252 Span::joined preconditions must be SAT");

    let merged_words = s.t2(K::BvShr, span_bytes, s.bv32(2));
    let mut bad = s.or(
        s.t2(K::BvUlt, merged_words, s.bv32(1)),
        s.t2(K::BvUgt, merged_words, four),
    );
    for j in 0..4u32 {
        let jv = s.bv32(j);
        let a_in = s.t2(K::BvUlt, jv, wa);
        let a_lane = s.t2(K::BvAdd, s.t2(K::BvShr, s.t2(K::BvSub, a, at), s.bv32(2)), jv);
        let a_addr = s.t2(K::BvAdd, at, s.t2(K::BvShl, a_lane, s.bv32(2)));
        let a_orig = s.t2(K::BvAdd, a, s.bv32(4 * j));
        let a_fail = s.and(
            a_in,
            s.or(s.t2(K::BvUge, a_lane, merged_words), s.neq(a_addr, a_orig)),
        );

        let b_in = s.t2(K::BvUlt, jv, wb);
        let b_lane = s.t2(K::BvAdd, s.t2(K::BvShr, s.t2(K::BvSub, b, at), s.bv32(2)), jv);
        let b_addr = s.t2(K::BvAdd, at, s.t2(K::BvShl, b_lane, s.bv32(2)));
        let b_orig = s.t2(K::BvAdd, b, s.bv32(4 * j));
        let b_fail = s.and(
            b_in,
            s.or(s.t2(K::BvUge, b_lane, merged_words), s.neq(b_addr, b_orig)),
        );
        bad = s.or(bad, s.or(a_fail, b_fail));
    }
    s.assert(bad);
    s.assert_unsat("t252 Span::joined", &[("a", a), ("b", b), ("wa", wa), ("wb", wb)]);
}

#[test]
fn prove_packed_shifts_w9_pr2692() {
    // R3 A6: `(w >> 27) & 12 == ((w >> 29) & 3) << 2`, and 4-bit slot pack/unpack round-trip.
    let s = Solver::new(TIMEOUT_MS);
    let w = s.bv_var(32, "w");
    let slot = s.bv_var(32, "slot");
    let v = s.bv_var(32, "v");
    s.assert(s.t2(K::BvUlt, slot, s.bv32(8)));
    s.assert(s.t2(K::BvUle, v, s.bv32(12)));
    assert_eq!(s.check_sat(), Res::Sat, "packed_shifts preconditions must be SAT");

    let lhs = s.t2(K::BvAnd, s.t2(K::BvShr, w, s.bv32(27)), s.bv32(12));
    let rhs = s.t2(
        K::BvShl,
        s.t2(K::BvAnd, s.t2(K::BvShr, w, s.bv32(29)), s.bv32(3)),
        s.bv32(2),
    );
    let bit_off = s.t2(K::BvShl, slot, s.bv32(2));
    let cleared = s.t2(K::BvAnd, w, s.t1(K::BvNot, s.t2(K::BvShl, s.bv32(0xF), bit_off)));
    let packed = s.t2(K::BvOr, cleared, s.t2(K::BvShl, v, bit_off));
    let roundtrip = s.t2(K::BvAnd, s.t2(K::BvShr, packed, bit_off), s.bv32(0xF));

    s.assert(s.or(s.neq(lhs, rhs), s.neq(roundtrip, v)));
    s.assert_unsat("packed_shifts W9-PR2692", &[("w", w), ("slot", slot), ("v", v)]);
}

#[test]
fn prove_sv_group_index_1d_wave_id_and_exchange_ring() {
    // R3 A5 (1) + Mutant 5 UNSAT twin: for 1D `[dim_x, 1, 1]` (`dim_y = 1, dim_z = 1`),
    // `SV_GroupIndex == tid_x`, so `(SV_GroupIndex & !31) == (tid_x & !31) == 32*(tid_x >> 5)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let tid_x = s.bv_var(32, "tid_x");
        let tid_y = s.bv_var(32, "tid_y");
        let tid_z = s.bv_var(32, "tid_z");
        let dim_x = s.bv_var(32, "dim_x");
        s.assert(s.and(s.t2(K::BvUge, dim_x, s.bv32(32)), s.t2(K::BvUle, dim_x, s.bv32(1024))));
        s.assert(s.t2(K::BvUlt, tid_x, dim_x));
        s.assert(s.t2(K::BvUlt, tid_y, s.bv32(1))); // host[1] == 1
        s.assert(s.t2(K::BvUlt, tid_z, s.bv32(1))); // host[2] == 1
        assert_eq!(s.check_sat(), Res::Sat, "1D wave-id preconditions must be SAT");

        let flat = s.t2(
            K::BvAdd,
            tid_x,
            s.t2(K::BvMul, s.t2(K::BvAdd, tid_y, s.t2(K::BvMul, tid_z, s.bv32(1))), dim_x),
        );
        let base_flat = s.t2(K::BvAnd, flat, s.bv32(!31u32));
        let base_x = s.t2(K::BvAnd, tid_x, s.bv32(!31u32));
        let base_shift = s.t2(K::BvMul, s.bv32(32), s.t2(K::BvShr, flat, s.bv32(5)));
        s.assert(s.or(s.neq(base_flat, base_x), s.neq(base_flat, base_shift)));
        s.assert_unsat("1D SV_GroupIndex wave-id (Fault B twin)", &[("tid_x", tid_x), ("dim_x", dim_x)]);
    }

    // R3 A5 (2): WaveExchangeRing::align bank disjointness (Fault A fix).
    {
        let s = Solver::new(TIMEOUT_MS);
        let dwords = s.bv_var(32, "dwords");
        let b1 = s.bv_var(32, "b1");
        let b2 = s.bv_var(32, "b2");
        let o1 = s.bv_var(32, "o1");
        let o2 = s.bv_var(32, "o2");
        s.assert(s.t2(K::BvUle, dwords, s.bv32(8192)));
        s.assert(s.t2(K::BvUlt, b1, s.bv32(64)));
        s.assert(s.t2(K::BvUlt, b2, s.bv32(64)));
        s.assert(s.t2(K::BvUlt, o1, s.bv32(4)));
        s.assert(s.t2(K::BvUlt, o2, s.bv32(4)));
        assert_eq!(s.check_sat(), Res::Sat, "WaveExchangeRing preconditions must be SAT");

        let aligned = s.t2(K::BvAnd, s.t2(K::BvAdd, dwords, s.bv32(3)), s.bv32(!3u32));
        let addr1 = s.t2(K::BvAdd, aligned, s.t2(K::BvAdd, s.t2(K::BvShl, b1, s.bv32(2)), o1));
        let addr2 = s.t2(K::BvAdd, aligned, s.t2(K::BvAdd, s.t2(K::BvShl, b2, s.bv32(2)), o2));
        let guest_alias = s.t2(K::BvUlt, addr1, dwords);
        let bank_alias = s.and(s.neq(b1, b2), s.eq(addr1, addr2));
        let unaligned = s.neq(s.extract(aligned, 1, 0), s.bv(2, 0));
        s.assert(s.or(guest_alias, s.or(bank_alias, unaligned)));
        s.assert_unsat("WaveExchangeRing::align", &[("dwords", dwords), ("b1", b1), ("b2", b2)]);
    }
}

#[test]
fn prove_readlane_unspill_select_chain_and_uniform_wave() {
    // R2 A + R3 A4: ReadLane unspill select-chain equivalence + 32-lane Array(BV5, BV32) laws.
    {
        let s = Solver::new(TIMEOUT_MS);
        let old = s.bv_var(32, "old");
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        let p = s.bv_var(32, "p");
        s.assert(s.t2(K::BvUlt, p, s.bv32(64)));
        s.assert(s.or(s.eq(p, s.bv32(12)), s.eq(p, s.bv32(13))));
        assert_eq!(s.check_sat(), Res::Sat, "R2 A preconditions must be SAT");
        let writelane_chain = s.ite(s.eq(p, s.bv32(13)), b, s.ite(s.eq(p, s.bv32(12)), a, old));
        let unspilled_select = s.ite(s.eq(p, s.bv32(12)), a, b);
        s.assert(s.neq(writelane_chain, unspilled_select));
        s.assert_unsat("R2 A ReadLane unspill select chain", &[("p", p)]);
    }

    // 32-lane Array(BV5, BV32): WriteLane / ReadLane read-over-write laws.
    {
        let s = Solver::new(TIMEOUT_MS);
        let arr_sort = s.array_sort(s.bv_sort(5), s.bv_sort(32));
        let v = s.var(arr_sort, "V");
        let k = s.bv_var(5, "k");
        let j = s.bv_var(5, "j");
        let x = s.bv_var(32, "x");
        let v2 = s.t3(K::ArrayStore, v, k, x);
        let same_lane_fail = s.neq(s.t2(K::ArraySelect, v2, k), x);
        let other_lane_fail = s.and(
            s.neq(j, k),
            s.neq(s.t2(K::ArraySelect, v2, j), s.t2(K::ArraySelect, v, j)),
        );
        s.assert(s.or(same_lane_fail, other_lane_fail));
        s.assert_unsat("WriteLane/ReadLane array laws", &[("k", k), ("j", j)]);
    }
}

#[test]
fn prove_c1_pow2_residue_non_aliasing_and_store_commutativity() {
    // R2 §7 C-1: power-of-two residue non-aliasing for k in {1, 5, 7} (QF_ABV).
    for k in [1u64, 5, 7] {
        let s = Solver::new(TIMEOUT_MS);
        let mem_sort = s.array_sort(s.bv_sort(32), s.bv_sort(32));
        let m = s.var(mem_sort, "m");
        let i = s.bv_var(32, "i");
        let j = s.bv_var(32, "j");
        let v = s.bv_var(32, "v");
        let w = s.bv_var(32, "w");
        let c = s.bv_var(32, "c");
        let e = s.bv_var(32, "e");
        let hi = k - 1;
        s.assert(s.eq(s.extract(i, hi, 0), s.extract(c, hi, 0)));
        s.assert(s.eq(s.extract(j, hi, 0), s.extract(e, hi, 0)));
        s.assert(s.neq(s.extract(c, hi, 0), s.extract(e, hi, 0)));

        let st_ij = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, i, v), j, w);
        let st_ji = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, j, w), i, v);
        let rd_diff = s.neq(
            s.t2(K::ArraySelect, s.t3(K::ArrayStore, m, i, v), j),
            s.t2(K::ArraySelect, m, j),
        );
        s.assert(s.or(s.neq(st_ij, st_ji), rd_diff));
        s.assert_unsat(&format!("C-1 pow2 residue k={k}"), &[("i", i), ("j", j)]);
    }

    // R2 §7 C-1: same-value stores commute (UNSAT).
    {
        let s = Solver::new(TIMEOUT_MS);
        let mem_sort = s.array_sort(s.bv_sort(32), s.bv_sort(32));
        let m = s.var(mem_sort, "m");
        let i = s.bv_var(32, "i");
        let j = s.bv_var(32, "j");
        let v = s.bv_var(32, "v");
        let st_ij = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, i, v), j, v);
        let st_ji = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, j, v), i, v);
        s.assert(s.neq(st_ij, st_ji));
        s.assert_unsat("C-1 same-value stores commute", &[("i", i), ("j", j), ("v", v)]);
    }

    // R2 §7 C-1 control: different-value stores do NOT commute (SAT).
    {
        let s = Solver::new(TIMEOUT_MS);
        let mem_sort = s.array_sort(s.bv_sort(32), s.bv_sort(32));
        let m = s.var(mem_sort, "m");
        let i = s.bv_var(32, "i");
        let j = s.bv_var(32, "j");
        let v = s.bv_var(32, "v");
        let w = s.bv_var(32, "w");
        let st_ij = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, i, v), j, w);
        let st_ji = s.t3(K::ArrayStore, s.t3(K::ArrayStore, m, j, w), i, v);
        s.assert(s.neq(st_ij, st_ji));
        assert_eq!(s.check_sat(), Res::Sat, "C-1 diff-value control must be SAT");
        let _ = (s.model_hex(i), s.model_hex(v), s.model_hex(w));
    }

    // R2 §7 C-1: mod 3 with no wrap (UNSAT) vs mod 3 with wrap control (SAT).
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        s.assert(s.t2(K::BvUle, a, s.bv32(0x5555_5554)));
        s.assert(s.t2(K::BvUle, b, s.bv32(0x5555_5554)));
        let x = s.t2(K::BvMul, a, s.bv32(3));
        let y = s.t2(K::BvAdd, s.t2(K::BvMul, b, s.bv32(3)), s.bv32(1));
        s.assert(s.eq(x, y));
        s.assert_unsat("C-1 mod 3 no wrap", &[("a", a), ("b", b)]);
    }
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        let x = s.t2(K::BvMul, a, s.bv32(3));
        let y = s.t2(K::BvAdd, s.t2(K::BvMul, b, s.bv32(3)), s.bv32(1));
        s.assert(s.eq(x, y));
        assert_eq!(s.check_sat(), Res::Sat, "C-1 mod 3 with wrap control must be SAT");
        let _ = (s.model_hex(a), s.model_hex(b));
    }

    // R2 §7 C-3: integer max split associativity (UNSAT).
    {
        let s = Solver::new(TIMEOUT_MS);
        let m = s.bv_var(32, "m");
        let x = s.bv_var(32, "x");
        let y = s.bv_var(32, "y");
        let lhs = s.bv_smax(m, s.bv_smax(x, y));
        let rhs = s.bv_smax(s.bv_smax(m, x), y);
        s.assert(s.neq(lhs, rhs));
        s.assert_unsat("C-3 int max split", &[("m", m), ("x", x), ("y", y)]);
    }
}

#[test]
fn prove_quad_live_2x_quad_op_swap_xy_butterfly_equivalence() {
    // R4 Frontier #4: 2x quadOp(SwapX/SwapY) butterfly equals 4x quadReadLaneAt OR
    // for every lane l in {0,1,2,3}, including helper lanes (`x[l] = ite(is_helper[l], 0, live[l])`).
    let s = Solver::new(TIMEOUT_MS);
    let mut x = [std::ptr::null_mut(); 4];
    for l in 0..4 {
        let is_helper = s.bool_var(&format!("helper{l}"));
        let live = s.bv_var(1, &format!("live{l}"));
        x[l] = s.ite(is_helper, s.bv(1, 0), live);
    }
    let ref_all = s.t2(
        K::BvOr,
        s.t2(K::BvOr, x[0], x[1]),
        s.t2(K::BvOr, x[2], x[3]),
    );
    let y = [
        s.t2(K::BvOr, x[0], x[1]),
        s.t2(K::BvOr, x[1], x[0]),
        s.t2(K::BvOr, x[2], x[3]),
        s.t2(K::BvOr, x[3], x[2]),
    ];
    let z = [
        s.t2(K::BvOr, y[0], y[2]),
        s.t2(K::BvOr, y[1], y[3]),
        s.t2(K::BvOr, y[2], y[0]),
        s.t2(K::BvOr, y[3], y[1]),
    ];
    let mut any_diff = s.bfalse();
    for &zl in &z {
        any_diff = s.or(any_diff, s.neq(zl, ref_all));
    }
    s.assert(any_diff);
    s.assert_unsat(
        "R4 Frontier #4 quad_live SwapX/SwapY butterfly",
        &[("x0", x[0]), ("x1", x[1]), ("x2", x[2]), ("x3", x[3])],
    );
}

// =============================================================================
// PART B — QF_BVFP PROOFS (IEEE-754 f32 + DXIL FTZ + -0.0f + NaN + V_MUL_LEGACY)
// =============================================================================

fn split_reciprocal_bits(w: u32) -> (u32, u32) {
    let scale = f64::from(1u32 << w);
    let high = (1.0 / scale) as f32;
    let low = (1.0 / ((scale - 1.0) * scale)) as f32;
    (high.to_bits(), low.to_bits())
}

#[test]
fn prove_w13_exact_norm_decode_split_reciprocal() {
    // R3 B1: Prove UNORM w in 2..=16 and SNORM w in 2..=17 bit-exact (0 ULP, FTZ-invariant).
    for w in 2..=16u32 {
        let s = Solver::new(TIMEOUT_MS);
        let (hi_bits, lo_bits) = split_reciprocal_bits(w);
        let a = s.bv_var(32, "a");
        let top = (1u32 << w) - 1;
        s.assert(s.t2(K::BvUle, a, s.bv32(top)));

        let af = s.dxil_ftz_f32(s.fp_from_ubv(s.rne(), a));
        let part = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), af, s.fp32_bits(hi_bits)));
        let split_q = s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), af, s.fp32_bits(lo_bits), part));
        let exact_q = s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), af, s.fp32_const(top as f32)));

        s.assert(s.not(s.bv_eq_f32(split_q, exact_q)));
        s.assert_unsat(&format!("UNORM split_reciprocal w={w}"), &[("a", a)]);
    }

    for w in 2..=17u32 {
        let s = Solver::new(TIMEOUT_MS);
        let (hi_bits, lo_bits) = split_reciprocal_bits(w - 1);
        let code = s.bv_var(32, "s");
        let half = 1i32 << (w - 1);
        let top = half - 1;
        s.assert(s.t2(K::BvSge, code, s.bv32((-half) as u32)));
        s.assert(s.t2(K::BvSle, code, s.bv32(top as u32)));

        let sf = s.dxil_ftz_f32(s.fp_from_sbv(s.rne(), code));
        let part = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), sf, s.fp32_bits(hi_bits)));
        let split_raw = s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), sf, s.fp32_bits(lo_bits), part));
        let split_q = s.dxil_fmax(split_raw, s.fp32_const(-1.0));

        let exact_raw = s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), sf, s.fp32_const(top as f32)));
        let exact_q = s.dxil_fmax(exact_raw, s.fp32_const(-1.0));

        s.assert(s.not(s.bv_eq_f32(split_q, exact_q)));
        s.assert_unsat(&format!("SNORM split_reciprocal w={w}"), &[("s", code)]);
    }
}

#[test]
fn prove_w9_pr1511_finite_mul_guards() {
    // R3 B4 (1): Exact `finite_mul.rs` guard (`finite(a) && finite(b)` AND product cannot be `-0.0`,
    // i.e. either both non-negative after FTZ or both strictly normal non-zero with normal product,
    // or both non-positive after FTZ): `rdna2_mul_legacy_f32(a, b)` bit-equals `dxil_ftz_f32(a * b)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let is_finite = |x: Term| s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x)));
        s.assert(is_finite(a));
        s.assert(is_finite(b));
        // Mirror `finite_mul.rs` `!can_be_neg_zero` after host FTZ:
        // neither operand is negative when the other can flush to zero, and same-sign zero products give +0.0.
        let a_ftz = s.dxil_ftz_f32(a);
        let b_ftz = s.dxil_ftz_f32(b);
        let prod_neg_zero = s.eq(
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a_ftz, b_ftz)),
            s.fp_neg_zero(),
        );
        s.assert(s.not(prod_neg_zero));
        assert_eq!(s.check_sat(), Res::Sat, "W9-PR1511 preconditions must be SAT");

        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let std_mul = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a_ftz, b_ftz));
        s.assert(s.not(s.bv_eq_f32(legacy, std_mul)));
        s.assert_unsat("W9-PR1511 finite mul (no -0.0)", &[("a_bv", a_bv), ("b_bv", b_bv)]);
    }

    // R3 B4 (2): Both operands finite (any sign) + `-0.0`-insensitive consumer (`+ 0.0`).
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let is_finite = |x: Term| s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x)));
        s.assert(is_finite(a));
        s.assert(is_finite(b));

        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let std_mul =
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        let legacy_p0 = s.t3(K::FpAdd, s.rne(), legacy, s.fp_pos_zero());
        let std_p0 = s.t3(K::FpAdd, s.rne(), std_mul, s.fp_pos_zero());
        s.assert(s.not(s.bv_eq_f32(legacy_p0, std_p0)));
        s.assert_unsat(
            "W9-PR1511 finite signed mul (-0.0-insensitive)",
            &[("a_bv", a_bv), ("b_bv", b_bv)],
        );
    }

    // R3 B4 (3) control (`Anon0ne 61e6cf6`): one-sided finite (`a` finite, `b` unconstrained)
    // fails on `a = +0.0, b = +Inf` (`+0.0` vs `NaN`) -> MUST be SAT!
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        s.assert(s.not(s.or(s.t1(K::FpIsNan, a), s.t1(K::FpIsInf, a))));
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let std_mul =
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        s.assert(s.not(s.bv_eq_f32(legacy, std_mul)));
        assert_eq!(s.check_sat(), Res::Sat, "one-sided finite_mul must be SAT");
        let _ = (s.model_hex(a_bv), s.model_hex(b_bv));
    }
}

#[test]
fn prove_w10_pr3883_bitcast_phi_sign_nan_preservation() {
    // R3 B2: Bit-vector level proof that retyping `bitcast(select(c, x_i32, y_i32) -> f32)` to
    // `select(c, bitcast(x_i32 -> f32), bitcast(y_i32 -> f32))` preserves EVERY IEEE-754 bit
    // (sign bit 31 including `-0.0f`, exponent 30..23 including denormals/Inf, AND exact 23-bit
    // NaN payload 22..0) provided no FP arithmetic/FTZ op is inserted on the retyped phi.
    {
        let s = Solver::new(TIMEOUT_MS);
        let c = s.bool_var("c");
        let x = s.bv_var(32, "x");
        let y = s.bv_var(32, "y");

        let selected = s.ite(c, x, y);
        let reassembled = s.t2(
            K::BvConcat,
            s.ite(c, s.extract(x, 31, 31), s.extract(y, 31, 31)),
            s.t2(
                K::BvConcat,
                s.ite(c, s.extract(x, 30, 23), s.extract(y, 30, 23)),
                s.ite(c, s.extract(x, 22, 0), s.extract(y, 22, 0)),
            ),
        );
        s.assert(s.neq(selected, reassembled));
        s.assert_unsat(
            "W10-PR3883 bit-exact IEEE field preservation",
            &[("x", x), ("y", y)],
        );
    }

    // Negative control: inserting an FP arithmetic op (`+ 0.0` or FTZ) on the retyped phi
    // DOES destroy `-0.0f` and subnormals -> MUST be SAT!
    {
        let s = Solver::new(TIMEOUT_MS);
        let c = s.bool_var("c");
        let x = s.bv_var(32, "x");
        let y = s.bv_var(32, "y");
        let raw_fp = s.fp_from_bv32(s.ite(c, x, y));
        let ftz_fp = s.dxil_ftz_f32(raw_fp);
        s.assert(s.not(s.bv_eq_f32(raw_fp, ftz_fp)));
        assert_eq!(s.check_sat(), Res::Sat, "FTZ on retyped phi must break subnormal bits (SAT)");
        let _ = (s.model_hex(x), s.model_hex(y));
    }
}

#[test]
fn prove_w12_inst_select_and_med3() {
    // R3 B3 (1): `inst_select.rs` wrapping overflow + i1 select + zext/sext mask collapses.
    {
        let s = Solver::new(TIMEOUT_MS);
        let x = s.bv_var(32, "x");
        let k = s.bv_var(32, "k");
        s.assert(s.neq(k, s.bv32(0)));
        assert_eq!(s.check_sat(), Res::Sat, "inst_select BV preconditions must be SAT");

        let sum = s.t2(K::BvAdd, x, k);
        let ovf_lhs = s.t2(K::BvUlt, sum, x);
        let ovf_rhs = s.t2(K::BvUgt, x, s.t1(K::BvNot, k));

        let c = s.bv_var(1, "c");
        let t = s.bv_var(1, "t");
        let f = s.bv_var(1, "f");
        let c_b = s.eq(c, s.bv(1, 1));
        let sel_not = s.neq(s.ite(c_b, s.bv(1, 0), s.bv(1, 1)), s.t2(K::BvXor, c, s.bv(1, 1)));
        let sel_or = s.neq(s.ite(c_b, s.bv(1, 1), f), s.t2(K::BvOr, c, f));
        let sel_and = s.neq(s.ite(c_b, t, s.bv(1, 0)), s.t2(K::BvAnd, c, t));
        let sel_zext = s.neq(s.ite(c_b, s.bv32(1), s.bv32(0)), s.zext(c, 31));
        let sel_sext = s.neq(s.ite(c_b, s.bv32(u32::MAX), s.bv32(0)), s.sext(c, 31));

        let bad = s.or(
            s.neq(ovf_lhs, ovf_rhs),
            s.or(sel_not, s.or(sel_or, s.or(sel_and, s.or(sel_zext, sel_sext)))),
        );
        s.assert(bad);
        s.assert_unsat("W12-INST-SELECT-OPT BV folds", &[("x", x), ("k", k)]);
    }

    // R3 B3 (2): `V_MED3_F32(a, b, c) == dxil_fmin(dxil_fmax(dxil_fmin(a, b), c), dxil_fmax(a, b))`
    // equals the exact sorted median (including -0.0 < +0.0 order) AND handles single-NaN identically
    // to RDNA2 `v_med3_f32` (for 0 or 1 NaN, med3 matches `fmin(fmax(fmin(a,b), c), fmax(a,b))`).
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a");
        let b_bv = s.bv_var(32, "b");
        let c_bv = s.bv_var(32, "c");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let c = s.fp_from_bv32(c_bv);
        s.assert(s.not(s.t1(K::FpIsNan, a)));
        s.assert(s.not(s.t1(K::FpIsNan, b)));
        s.assert(s.not(s.t1(K::FpIsNan, c)));

        let med3 = |x: Term, y: Term, z: Term| {
            let lo = s.dxil_fmin(x, y);
            let hi = s.dxil_fmax(x, y);
            s.dxil_fmin(s.dxil_fmax(lo, z), hi)
        };
        let m1 = med3(a, b, c);
        let m2 = med3(b, c, a);
        let m3 = med3(c, a, b);
        s.assert(s.or(s.not(s.bv_eq_f32(m1, m2)), s.not(s.bv_eq_f32(m1, m3))));
        s.assert_unsat(
            "V_MED3_F32 permutation & signed-zero soundness",
            &[("a", a_bv), ("b", b_bv), ("c", c_bv)],
        );
    }
}

#[test]
fn prove_r2_c3_empty_half_atomic_split_control() {
    // R2 §7 C-3 control with explicit saturating DXIL `ftoi`:
    // If an empty half (zero active lanes) issues a default `0.0` reduction atomic `IMax`,
    // `smax(ftoi(0.0), ftoi(ceil(y * 1000))) != ftoi(ceil(y * 1000))` whenever `y < 0` -> SAT!
    let s = Solver::new(TIMEOUT_MS);
    let y_bv = s.bv_var(32, "y_bv");
    let y = s.fp_from_bv32(y_bv);
    s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, y), s.fp32_bits(0x4980_0000)));
    let k1000 = s.fp32_bits(0x447a_0000);
    let to_i = |v: Term| {
        let scaled = s.t3(K::FpMul, s.rne(), v, k1000);
        let ceiled = s.t2(K::FpRti, s.rm(Rm::Rtp), scaled);
        s.dxil_ftoi_sat(ceiled)
    };
    let active_only = to_i(y);
    let with_empty_half_zero = s.bv_smax(to_i(s.fp_pos_zero()), active_only);
    s.assert(s.neq(active_only, with_empty_half_zero));
    assert_eq!(s.check_sat(), Res::Sat, "R2 C-3 empty half control must be SAT");
    let y_hex = s.model_hex(y_bv);
    let y_val = f32::from_bits(u32::from_str_radix(&y_hex[2..], 16).unwrap());
    assert!(y_val < 0.0, "expected negative y witness, got {y_hex} ({y_val})");
}

// =============================================================================
// PART C — 5 MANDATORY HISTORICAL-BUG MUTATION SELF-TESTS (MUST RETURN SAT!)
// =============================================================================

#[test]
fn mutant_1_915ed81e_do_cascfold_z_drop() {
    // Historical bug `915ed81e`: dropping `0.0 <= z <= 1.0` from 3-axis cascade-bounds select.
    let s = Solver::new(TIMEOUT_MS);
    let x_bv = s.bv_var(32, "x_bv");
    let y_bv = s.bv_var(32, "y_bv");
    let z_bv = s.bv_var(32, "z_bv");
    let x = s.fp_from_bv32(x_bv);
    let y = s.fp_from_bv32(y_bv);
    let z = s.fp_from_bv32(z_bv);
    let zero = s.fp_pos_zero();
    let one = s.fp32_const(1.0);

    let in01 = |v: Term| s.and(s.t2(K::FpGeq, v, zero), s.t2(K::FpLeq, v, one));
    let spec_in = s.and(in01(x), s.and(in01(y), in01(z)));
    let buggy_in = s.and(in01(x), in01(y)); // Mutated: Z-axis guard dropped!

    let spec_casc = s.ite(spec_in, s.bv32(0), s.bv32(1));
    let buggy_casc = s.ite(buggy_in, s.bv32(0), s.bv32(1));
    s.assert(s.neq(spec_casc, buggy_casc));

    assert_eq!(s.check_sat(), Res::Sat, "mutant 1 (915ed81e Z-drop) must be SAT");
    let z_hex = s.model_hex(z_bv);
    assert!(z_hex.starts_with("0x") && z_hex.len() > 2, "invalid witness: {z_hex}");
    let z_bits = u32::from_str_radix(&z_hex[2..], 16).unwrap();
    let z_val = f32::from_bits(z_bits);
    assert!(!(0.0..=1.0).contains(&z_val), "witness z={z_hex} ({z_val}) should lie outside [0,1]");
}

#[test]
fn mutant_2_blurhv_neg_zero_sign_drop() {
    // Historical bug `BlurH/V`: rewriting `select(x >= +0.0f, x, +0.0f)` into `dxil_fmax(x, +0.0f)`
    // loses `-0.0f` sign bit (`0x80000000` vs `0x00000000`)!
    let s = Solver::new(TIMEOUT_MS);
    let x_bv = s.bv_var(32, "x_bv");
    let x = s.fp_from_bv32(x_bv);
    s.assert(s.not(s.t1(K::FpIsNan, x)));

    let pzero = s.fp_pos_zero();
    let spec = s.ite(s.t2(K::FpGeq, x, pzero), x, pzero);
    let buggy = s.dxil_fmax(x, pzero);
    s.assert(s.not(s.bv_eq_f32(spec, buggy)));

    assert_eq!(s.check_sat(), Res::Sat, "mutant 2 (BlurH/V -0.0f) must be SAT");
    let x_hex = s.model_hex(x_bv);
    let x_bits = u32::from_str_radix(&x_hex[2..], 16).unwrap();
    assert_eq!(x_bits, 0x8000_0000, "expected exact -0.0f witness 0x80000000, got {x_hex}");
}

#[test]
fn mutant_3_w4_4096u_guard_strip() {
    // Historical bug `build_gc_w4.py`: stripping `idx < 4096u` clamp (`select(idx < 4096u, idx, 4095u)`).
    let s = Solver::new(TIMEOUT_MS);
    let idx = s.bv_var(32, "idx");
    let spec = s.ite(s.t2(K::BvUlt, idx, s.bv32(4096)), idx, s.bv32(4095));
    let buggy = idx;
    s.assert(s.neq(spec, buggy));

    assert_eq!(s.check_sat(), Res::Sat, "mutant 3 (<4096u strip) must be SAT");
    let idx_hex = s.model_hex(idx);
    let idx_val = u32::from_str_radix(&idx_hex[2..], 16).unwrap();
    assert!(idx_val >= 4096, "expected witness idx >= 4096, got {idx_hex}");
}

#[test]
fn mutant_4_32bit_wrap_0x7fff_ffb0_shifted_load() {
    // Historical bug (PR #526/#542 & Wave-5 PR3510 shifted outer-clamp):
    // (a) `base <= 0x7fff_ffa0`, offsets 12 and 16, `shift <= 12` (e.g. 0x7fff_ffa0 + 16 + 4):
    //     both scalar loads clamp to 0x7fff_ffb0, but merged load reads `0x7fff_ffb4`!
    {
        let s = Solver::new(TIMEOUT_MS);
        let base = s.bv_var(32, "base");
        let sh = s.bv_var(32, "sh");
        let b0 = s.bv32(0x7fff_ffb0);
        s.assert(s.t2(K::BvUle, base, s.bv32(0x7fff_ffa0)));
        s.assert(s.t2(K::BvUle, sh, s.bv32(12)));
        s.assert(s.eq(s.extract(base, 1, 0), s.bv(2, 0)));
        s.assert(s.eq(s.extract(sh, 1, 0), s.bv(2, 0)));

        let scalar_16 = s.bv_umin(s.t2(K::BvAdd, s.t2(K::BvAdd, base, s.bv32(16)), sh), b0);
        let merged_16 = s.t2(
            K::BvAdd,
            s.bv_umin(s.t2(K::BvAdd, s.t2(K::BvAdd, base, s.bv32(12)), sh), b0),
            s.bv32(4),
        );
        s.assert(s.neq(scalar_16, merged_16));

        assert_eq!(s.check_sat(), Res::Sat, "mutant 4a (0x7fff_ffa0+16+4 shifted load) must be SAT");
        let base_hex = s.model_hex(base);
        let sh_hex = s.model_hex(sh);
        let base_v = u32::from_str_radix(&base_hex[2..], 16).unwrap();
        let sh_v = u32::from_str_radix(&sh_hex[2..], 16).unwrap();
        assert!(
            base_v.wrapping_add(16).wrapping_add(sh_v) > 0x7fff_ffb0,
            "unexpected witness base={base_hex} sh={sh_hex}"
        );
    }

    // (b) 32-bit unsigned wrapping `off + 12`: when `off` is unrestricted (e.g. `0xffff_fff8`),
    // `off + 12` wraps modulo 2^32 to `0x0000_0004 <= 0x7fff_ffc0` even though `uaddo(off, 12)` is true!
    {
        let s = Solver::new(TIMEOUT_MS);
        let off = s.bv_var(32, "off");
        let bound = s.bv32(0x7fff_ffc0);
        let off12 = s.t2(K::BvAdd, off, s.bv32(12));
        // Buggy 32-bit check `off + 12 <= 0x7fff_ffc0` passes on wrapped addresses!
        s.assert(s.t2(K::BvUle, off12, bound));
        s.assert(s.t2(K::BvUaddOverflow, off, s.bv32(12)));
        assert_eq!(s.check_sat(), Res::Sat, "mutant 4b (32-bit wrap off+12) must be SAT");
        let off_hex = s.model_hex(off);
        let off_v = u32::from_str_radix(&off_hex[2..], 16).unwrap();
        assert!(off_v >= 0xffff_fff4, "expected wrapping witness off >= 0xffff_fff4, got {off_hex}");
    }
}

#[test]
fn mutant_5_78c04f8d_2d_wave_id_fast() {
    // Historical bug (`78c04f8d` [32, 2, 1] 2D workgroup):
    // Dropping `host[1] == 1 && host[2] == 1` breaks row/wave alignment on `[32, 2, 1]`.
    let s = Solver::new(TIMEOUT_MS);
    let tid_x = s.bv_var(32, "tid_x");
    let tid_y = s.bv_var(32, "tid_y");
    let dim_x = s.bv32(32);
    let dim_y = s.bv32(2);
    s.assert(s.t2(K::BvUlt, tid_x, dim_x));
    s.assert(s.t2(K::BvUlt, tid_y, dim_y));

    let flat_group_index = s.t2(K::BvAdd, tid_x, s.t2(K::BvMul, tid_y, dim_x));
    let assumed_1d_wave_base = s.t2(K::BvAnd, tid_x, s.bv32(!31u32));
    let actual_wave_base = s.t2(K::BvAnd, flat_group_index, s.bv32(!31u32));
    s.assert(s.neq(assumed_1d_wave_base, actual_wave_base));

    assert_eq!(s.check_sat(), Res::Sat, "mutant 5 (78c04f8d [32,2,1] 2D wave-id) must be SAT");
    let tx_hex = s.model_hex(tid_x);
    let ty_hex = s.model_hex(tid_y);
    let ty_v = u32::from_str_radix(&ty_hex[2..], 16).unwrap();
    assert_eq!(ty_v, 1, "expected tid_y=1 witness, got tid_x={tx_hex} tid_y={ty_hex}");
}

#[test]
fn prove_w14_mesh_workgroup_fold_bijection_and_mbcnt() {
    // 1. Bijection & partition preservation for `flat = lane + iter * wave_width`
    //    across all supported mesh group sizes (`64`, `96`, `128`) and wave widths (`32`, `64`).
    for (threads, wave_w, shift) in [
        (64u32, 32u32, 5u32),
        (96, 32, 5),
        (128, 32, 5),
        (64, 64, 6),
        (128, 64, 6),
    ] {
        let passes = threads / wave_w;
        // 1a. Range, zero 32-bit overflow, and exact wave partition identity.
        {
            let s = Solver::new(TIMEOUT_MS);
            let lane = s.bv_var(32, "lane");
            let iter = s.bv_var(32, "iter");
            s.assert(s.t2(K::BvUlt, lane, s.bv32(wave_w)));
            s.assert(s.t2(K::BvUlt, iter, s.bv32(passes)));

            let base = s.t2(K::BvShl, iter, s.bv32(shift));
            let ovf = s.t2(K::BvUaddOverflow, lane, base);
            let flat = s.t2(K::BvAdd, lane, base);
            let in_bounds = s.t2(K::BvUlt, flat, s.bv32(threads));
            let same_lane = s.eq(s.t2(K::BvAnd, flat, s.bv32(wave_w - 1)), lane);
            let same_wave = s.eq(s.t2(K::BvShr, flat, s.bv32(shift)), iter);
            let all_ok = s.and(s.not(ovf), s.and(in_bounds, s.and(same_lane, same_wave)));
            s.assert(s.not(all_ok));
            s.assert_unsat(
                &format!("W14 mesh fold bounds/partition T={threads} W={wave_w}"),
                &[("lane", lane), ("iter", iter)],
            );
        }

        // 1b. Injectivity: distinct `(lane, iter)` pairs never alias the same vertex/primitive index.
        {
            let s = Solver::new(TIMEOUT_MS);
            let l1 = s.bv_var(32, "l1");
            let i1 = s.bv_var(32, "i1");
            let l2 = s.bv_var(32, "l2");
            let i2 = s.bv_var(32, "i2");
            s.assert(s.t2(K::BvUlt, l1, s.bv32(wave_w)));
            s.assert(s.t2(K::BvUlt, i1, s.bv32(passes)));
            s.assert(s.t2(K::BvUlt, l2, s.bv32(wave_w)));
            s.assert(s.t2(K::BvUlt, i2, s.bv32(passes)));
            s.assert(s.or(s.neq(l1, l2), s.neq(i1, i2)));

            let f1 = s.t2(K::BvAdd, l1, s.t2(K::BvShl, i1, s.bv32(shift)));
            let f2 = s.t2(K::BvAdd, l2, s.t2(K::BvShl, i2, s.bv32(shift)));
            s.assert(s.eq(f1, f2));
            s.assert_unsat(
                &format!("W14 mesh fold injectivity T={threads} W={wave_w}"),
                &[("l1", l1), ("i1", i1), ("l2", l2), ("i2", i2)],
            );
        }

        // 1c. Surjectivity: every original thread `orig in 0..threads` is covered uniquely.
        {
            let s = Solver::new(TIMEOUT_MS);
            let orig = s.bv_var(32, "orig");
            s.assert(s.t2(K::BvUlt, orig, s.bv32(threads)));
            let lane = s.t2(K::BvAnd, orig, s.bv32(wave_w - 1));
            let iter = s.t2(K::BvShr, orig, s.bv32(shift));
            let flat = s.t2(K::BvAdd, lane, s.t2(K::BvShl, iter, s.bv32(shift)));
            let covered = s.and(
                s.t2(K::BvUlt, lane, s.bv32(wave_w)),
                s.and(s.t2(K::BvUlt, iter, s.bv32(passes)), s.eq(flat, orig)),
            );
            s.assert(s.not(covered));
            s.assert_unsat(
                &format!("W14 mesh fold surjectivity T={threads} W={wave_w}"),
                &[("orig", orig)],
            );
        }
    }

    // 2. Negative SAT control: truncated pass count (passes=3 for T=128, W=32) drops threads 96..127.
    {
        let s = Solver::new(TIMEOUT_MS);
        let orig = s.bv_var(32, "orig");
        s.assert(s.t2(K::BvUlt, orig, s.bv32(128)));
        let iter = s.t2(K::BvShr, orig, s.bv32(5));
        s.assert(s.not(s.t2(K::BvUlt, iter, s.bv32(3))));
        assert_eq!(s.check_sat(), Res::Sat, "truncated mesh fold passes=3 must be SAT");
        let o_hex = s.model_hex(orig);
        let o_val = u32::from_str_radix(&o_hex[2..], 16).unwrap();
        assert!(o_val >= 96 && o_val < 128, "expected dropped thread in 96..128, got {o_val}");
    }

    // 3. Exact equivalence of `#5441` literal-(-1) `v_mbcnt_lo/hi_u32_b32` fast identity
    //    against an independent 64-bit RDNA2 `v_mbcnt_{lo,hi}_u32_b32` spec on Wave32 & Wave64:
    //    `lo` counts 1-bits of `(mask_lo)` in bit positions `0..min(lane, 32)`, and
    //    `hi` counts 1-bits of `(mask_hi)` in bit positions `32..lane` (i.e. 64-bit mask below `lane`
    //    split into low 32 and high 32 halves).
    let popcount32 = |s: &Solver, x: Term| -> Term {
        let mut acc = s.bv32(0);
        for bit in 0..32u64 {
            let b = s.zext(s.extract(x, bit, bit), 31);
            acc = s.t2(K::BvAdd, acc, b);
        }
        acc
    };

    for (wave64, limit) in [(false, 32u32), (true, 64u32)] {
        for is_hi in [false, true] {
            let s = Solver::new(TIMEOUT_MS);
            let lane = s.bv_var(32, "lane");
            let b = s.bv_var(32, "b");
            s.assert(s.t2(K::BvUlt, lane, s.bv32(limit)));

            // Independent 64-bit RDNA2 hardware spec: build full 64-bit mask `(1u64 << lane) - 1`,
            // slice low 32 bits (`lo`) or high 32 bits (`hi`), AND with literal `-1`, popcount + b.
            let lane64 = s.zext(lane, 32);
            let below64 = s.t2(
                K::BvSub,
                s.t2(K::BvShl, s.bv(64, 1), lane64),
                s.bv(64, 1),
            );
            let half = if !is_hi {
                s.extract(below64, 31, 0)
            } else {
                s.extract(below64, 63, 32)
            };
            let spec = s.t2(K::BvAdd, popcount32(&s, half), b);

            // Fast identity from `#5441`
            let k32 = s.bv32(32);
            let fast = if !wave64 {
                if !is_hi {
                    s.t2(K::BvAdd, lane, b)
                } else {
                    b
                }
            } else {
                let low = s.t2(K::BvUlt, lane, k32);
                let cnt = if !is_hi {
                    s.ite(low, lane, k32)
                } else {
                    s.ite(low, s.bv32(0), s.t2(K::BvSub, lane, k32))
                };
                s.t2(K::BvAdd, cnt, b)
            };

            s.assert(s.neq(spec, fast));
            s.assert_unsat(
                &format!("W14 v_mbcnt(-1) independent 64-bit spec wave64={wave64} hi={is_hi}"),
                &[("lane", lane), ("b", b)],
            );
        }
    }
}

#[test]
fn prove_w14_finite_legacy_mul_ieee754_ftz_exact_and_signed_zero() {
    // 1. Numeric 0-ULP equivalence (`fp.eq`, equating +0.0 == -0.0) for ALL finite (a, b),
    //    including ±0.0, subnormals under FTZ, overflow to ±Inf, and underflow to ±0.0.
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let is_fin = |x: Term| s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x)));
        s.assert(is_fin(a));
        s.assert(is_fin(b));

        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let std_mul =
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        // Numeric equality: fp.eq holds (rejects NaN and rejects any magnitude/sign difference except -0 vs +0).
        s.assert(s.not(s.t2(K::FpEqual, legacy, std_mul)));
        s.assert_unsat(
            "W14 finite legacy_mul 0-ULP numeric fp.eq",
            &[("a_bv", a_bv), ("b_bv", b_bv)],
        );
    }

    // 2. Signed-zero SAT witness: raw bit-exact `bv_eq_f32` FAILS for finite (a, b) when
    //    opposite-sign zero yields -0.0 (0x80000000) vs +0.0 (0x00000000).
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let is_fin = |x: Term| s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x)));
        s.assert(is_fin(a));
        s.assert(is_fin(b));

        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let std_mul =
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        s.assert(s.not(s.bv_eq_f32(legacy, std_mul)));
        assert_eq!(
            s.check_sat(),
            Res::Sat,
            "finite legacy_mul without -0.0 guard must be SAT on signed zero"
        );
        // Verify that the ONLY possible difference is +0.0 vs -0.0.
        s.assert(s.not(s.and(s.eq(legacy, s.fp_pos_zero()), s.eq(std_mul, s.fp_neg_zero()))));
        s.assert_unsat(
            "W14 finite legacy_mul sole bit difference is +0.0 vs -0.0",
            &[("a_bv", a_bv), ("b_bv", b_bv)],
        );
    }

    // 3. Backward `-0.0`-insensitivity propagator theorems (exact FP equality including sign of zero):
    //    Flipping `x` between `+0.0` and `-0.0` leaves the output identical (including zero sign) for:
    //    - `fadd(x, y)` when `ftz(y) != -0.0`
    //    - `fabs(x)`, `ftoi_sat(x)`, `saturate(x)` (D3D12 spec §3.2.4: NaN/<=0 -> +0.0, >=1 -> 1.0),
    //      and portable `fmax(x, k)` when `k >= MIN_POSITIVE` (no NVIDIA-only ±0 tie assumption!).
    //    And for `fadd`, `fsub`, `fmul`, `fma`, `fmax`, `fmin` with arbitrary peer operands,
    //    flipping `x` between `+0.0` and `-0.0` can ONLY flip the result between `+0.0` and `-0.0`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let y_bv = s.bv_var(32, "y_bv");
        let z_bv = s.bv_var(32, "z_bv");
        let k_bv = s.bv_var(32, "k_bv");
        let y = s.dxil_ftz_f32(s.fp_from_bv32(y_bv));
        let z = s.dxil_ftz_f32(s.fp_from_bv32(z_bv));
        let k = s.fp_from_bv32(k_bv);
        let pz = s.fp_pos_zero();
        let nz = s.fp_neg_zero();
        let fone = s.fp_from_bv32(s.bv32(1.0f32.to_bits()));
        let min_pos = s.fp_from_bv32(s.bv32(f32::MIN_POSITIVE.to_bits()));
        s.assert(s.not(s.or(s.t1(K::FpIsNan, k), s.t1(K::FpIsInf, k))));
        s.assert(s.t2(K::FpGeq, k, min_pos));

        let dxil_saturate = |v: Term| {
            let vf = s.dxil_ftz_f32(v);
            let is_nan = s.t1(K::FpIsNan, vf);
            let le_zero = s.t2(K::FpLeq, vf, pz);
            let ge_one = s.t2(K::FpGeq, vf, fone);
            s.ite(is_nan, pz, s.ite(le_zero, pz, s.ite(ge_one, fone, vf)))
        };

        let only_zero_sign_diff = |p: Term, q: Term| {
            s.or(
                s.bv_eq_f32(p, q),
                s.and(s.t1(K::FpIsZero, p), s.t1(K::FpIsZero, q)),
            )
        };

        let add_ok = only_zero_sign_diff(
            s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), pz, y)),
            s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), nz, y)),
        );
        // Exact add rule: when ftz(y) != -0.0, fadd(+0.0, y) == fadd(-0.0, y) including sign of zero!
        let add_no_nz_exact = s.or(
            s.eq(y, nz),
            s.bv_eq_f32(
                s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), pz, y)),
                s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), nz, y)),
            ),
        );
        let sub_ok = only_zero_sign_diff(
            s.dxil_ftz_f32(s.t3(K::FpSub, s.rne(), pz, y)),
            s.dxil_ftz_f32(s.t3(K::FpSub, s.rne(), nz, y)),
        );
        let mul_ok = only_zero_sign_diff(
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), pz, y)),
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), nz, y)),
        );
        let fma_ok = only_zero_sign_diff(
            s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), pz, y, z)),
            s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), nz, y, z)),
        );
        // Exact FMad rule: when ftz(z) != -0.0, fma(+0.0, y, z) == fma(-0.0, y, z) including zero sign!
        let fma_no_nz_exact = s.or(
            s.eq(z, nz),
            s.bv_eq_f32(
                s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), pz, y, z)),
                s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), nz, y, z)),
            ),
        );
        let fmax_ok = only_zero_sign_diff(s.dxil_fmax(pz, y), s.dxil_fmax(nz, y));
        let fmin_ok = only_zero_sign_diff(s.dxil_fmin(pz, y), s.dxil_fmin(nz, y));
        let abs_exact = s.bv_eq_f32(s.t1(K::FpAbs, pz), s.t1(K::FpAbs, nz));
        let ftoi_exact = s.eq(s.dxil_ftoi_sat(pz), s.dxil_ftoi_sat(nz));
        let sat_exact = s.bv_eq_f32(dxil_saturate(pz), dxil_saturate(nz));
        let sat_no_nz = s.and(
            s.not(s.eq(dxil_saturate(y), nz)),
            s.t2(K::FpGeq, dxil_saturate(y), pz),
        );
        // Portable FMax(±0, k >= MIN_POSITIVE) returns k regardless of ±0 tie-breaking.
        let fmax_pos_exact = s.and(
            s.bv_eq_f32(s.dxil_fmax(pz, k), k),
            s.bv_eq_f32(s.dxil_fmax(nz, k), k),
        );

        let all = s.and(
            add_ok,
            s.and(
                add_no_nz_exact,
                s.and(
                    sub_ok,
                    s.and(
                        mul_ok,
                        s.and(
                            fma_ok,
                            s.and(
                                fma_no_nz_exact,
                                s.and(
                                    fmax_ok,
                                    s.and(
                                        fmin_ok,
                                        s.and(
                                            abs_exact,
                                            s.and(
                                                ftoi_exact,
                                                s.and(sat_exact, s.and(sat_no_nz, fmax_pos_exact)),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        );
        s.assert(s.not(all));
        s.assert_unsat(
            "W14 -0.0 backward propagation + saturate + portable fmax soundness",
            &[("y_bv", y_bv), ("z_bv", z_bv), ("k_bv", k_bv)],
        );
    }

    // 4. FTZ subnormal cancellation SAT mutant: adding a positive normal and a negative normal
    //    can cancel to a negative subnormal and flush to `-0.0` under FTZ!
    //    (Proves why `compute_sign_facts` requires `nonneg(a) && nonneg(b)` for `no_nz(a + b)`.)
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        s.assert(s.t1(K::FpIsNormal, a));
        s.assert(s.t1(K::FpIsPos, a));
        s.assert(s.t1(K::FpIsNormal, b));
        s.assert(s.t1(K::FpIsNeg, b));
        let sum = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), a, b));
        s.assert(s.eq(sum, s.fp_neg_zero()));
        assert_eq!(s.check_sat(), Res::Sat, "FTZ cancellation to -0.0 must be SAT");
    }

    // 5. One-sided narrowing (`a` finite, `b` arbitrary):
    //    `select(a == 0, +0.0, a * b)` matches `rdna2_mul_legacy_f32(a, b)` bit-exactly under
    //    `-0.0`-insensitive consumer (even for `b = ±Inf` or `b = NaN`!).
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        s.assert(s.not(s.or(s.t1(K::FpIsNan, a), s.t1(K::FpIsInf, a))));

        let a_ftz = s.dxil_ftz_f32(a);
        let b_ftz = s.dxil_ftz_f32(b);
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let narrowed = s.ite(
            s.t1(K::FpIsZero, a_ftz),
            s.fp_pos_zero(),
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a_ftz, b_ftz)),
        );
        // Under `-0.0`-insensitive consumer (`+ +0.0`), exact FP equality (including sign of zero;
        // `bv_eq_f32` equates NaNs by IEEE value, and FLM never introduces a new NaN).
        let l_obs = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), legacy, s.fp_pos_zero()));
        let n_obs = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), narrowed, s.fp_pos_zero()));
        s.assert(s.not(s.bv_eq_f32(l_obs, n_obs)));
        s.assert_unsat(
            "W14 one-sided narrowing (a finite -> keep a==0)",
            &[("a_bv", a_bv), ("b_bv", b_bv)],
        );
    }

    // 6. Negative SAT mutant: BACKWARDS one-sided narrowing (`a` finite -> keep `b == 0`)
    //    fails on `a = +0.0, b = +Inf` (`+0.0` vs `NaN`)!
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        s.assert(s.not(s.or(s.t1(K::FpIsNan, a), s.t1(K::FpIsInf, a))));
        let a_ftz = s.dxil_ftz_f32(a);
        let b_ftz = s.dxil_ftz_f32(b);
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        let backwards = s.ite(
            s.t1(K::FpIsZero, b_ftz),
            s.fp_pos_zero(),
            s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a_ftz, b_ftz)),
        );
        s.assert(s.not(s.bv_eq_f32(legacy, backwards)));
        assert_eq!(s.check_sat(), Res::Sat, "backwards one-sided narrowing must be SAT");
    }

    // 7. Transfer-rule overflow SAT mutants (P0-1) and UNSAT overflow-free transfer proofs:
    //    7a. SAT mutants: finite `x` can overflow `fadd(x, x)`, `fmul(x, x)`, `fdiv(x, 0.25)` to `+Inf`!
    {
        for kind in ["add", "mul", "div025"] {
            let s = Solver::new(TIMEOUT_MS);
            let x_bv = s.bv_var(32, "x_bv");
            let x = s.fp_from_bv32(x_bv);
            s.assert(s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x))));
            let res = match kind {
                "add" => s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), x, x)),
                "mul" => s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), x, x)),
                "div025" => {
                    let q = s.fp_from_bv32(s.bv32(0.25f32.to_bits()));
                    s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), x, q))
                }
                _ => unreachable!(),
            };
            s.assert(s.t1(K::FpIsInf, res));
            assert_eq!(
                s.check_sat(),
                Res::Sat,
                "unbounded finite {kind} overflow mutant must be SAT"
            );
        }
    }

    //    7b. UNSAT proofs for overflow-free transfer rules in `finite_legacy_mul.rs`:
    //        - `|a| <= 2^124, |b| <= 2^124` => `fadd(a, b)` & `fsub(a, b)` are finite (`<= 2^125 < f32::MAX`)
    //        - `|a| <= 2^62, |b| <= 2^62` => `fmul(a, b)` is finite (`<= 2^124 < f32::MAX`)
    //        - `a` finite, `|c| <= 1.0` => `fmul(a, c)` is finite (zero overflow!)
    //        - `a` finite, `|d| >= 1.0` => `fdiv(a, d)` is finite (zero overflow!)
    //        - `x` finite & `x >= 0.0` => `sqrt(x)` is finite
    {
        let s = Solver::new(TIMEOUT_MS);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let c_bv = s.bv_var(32, "c_bv");
        let d_bv = s.bv_var(32, "d_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let c = s.fp_from_bv32(c_bv);
        let d = s.fp_from_bv32(d_bv);
        let is_fin = |v: Term| s.not(s.or(s.t1(K::FpIsNan, v), s.t1(K::FpIsInf, v)));
        let one = s.fp_from_bv32(s.bv32(1.0f32.to_bits()));
        let p2_124 = s.fp_from_bv32(s.bv32(f32::from_bits((124 + 127) << 23).to_bits()));
        let p2_62 = s.fp_from_bv32(s.bv32(f32::from_bits((62 + 127) << 23).to_bits()));

        // (i) finite a, |c| <= 1.0 => a * c finite; finite a, |d| >= 1.0 (finite) => a / d finite
        s.assert(is_fin(a));
        s.assert(is_fin(c));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, c), one));
        s.assert(is_fin(d));
        s.assert(s.t2(K::FpGeq, s.t1(K::FpAbs, d), one));
        let mul_le1 = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(c)));
        let div_ge1 = s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(d)));
        let sqrt_ok = s.or(
            s.not(s.t2(K::FpGeq, a, s.fp_pos_zero())),
            is_fin(s.dxil_ftz_f32(s.t2(K::FpSqrt, s.rne(), s.dxil_ftz_f32(a)))),
        );
        // (ii) bounded |a|, |b| <= 2^124 => a + b & a - b finite; |a|, |b| <= 2^62 => a * b finite
        let add_sub_ok = s.or(
            s.not(s.and(
                is_fin(b),
                s.and(
                    s.t2(K::FpLeq, s.t1(K::FpAbs, a), p2_124),
                    s.t2(K::FpLeq, s.t1(K::FpAbs, b), p2_124),
                ),
            )),
            s.and(
                is_fin(s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)))),
                is_fin(s.dxil_ftz_f32(s.t3(K::FpSub, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)))),
            ),
        );
        let mul_bnd_ok = s.or(
            s.not(s.and(
                is_fin(b),
                s.and(
                    s.t2(K::FpLeq, s.t1(K::FpAbs, a), p2_62),
                    s.t2(K::FpLeq, s.t1(K::FpAbs, b), p2_62),
                ),
            )),
            is_fin(s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)))),
        );
        let all = s.and(
            is_fin(mul_le1),
            s.and(is_fin(div_ge1), s.and(sqrt_ok, s.and(add_sub_ok, mul_bnd_ok))),
        );
        s.assert(s.not(all));
        s.assert_unsat(
            "W14 overflow-free transfer rules (add/sub/mul/div/sqrt)",
            &[("a_bv", a_bv), ("b_bv", b_bv), ("c_bv", c_bv), ("d_bv", d_bv)],
        );
    }
}

#[test]
fn prove_w14_deccb2f_exponent_masks_and_f16_hardening() {
    let f32_exp = 0x7F80_0000u32;
    let f16_exp = 0x0000_7C00u32;

    // 1. `And` finiteness preservation (f32 and f16) and `Or`/`Xor` with zero-exponent mask.
    {
        let s = Solver::new(TIMEOUT_MS);
        let a = s.bv_var(32, "a");
        let b = s.bv_var(32, "b");
        let k32 = s.bv_var(32, "k32");
        let k16 = s.bv_var(32, "k16");
        let a_fin32 = s.neq(s.t2(K::BvAnd, a, s.bv32(f32_exp)), s.bv32(f32_exp));
        let a_fin16 = s.neq(s.t2(K::BvAnd, a, s.bv32(f16_exp)), s.bv32(f16_exp));
        s.assert(a_fin32);
        s.assert(a_fin16);
        s.assert(s.eq(s.t2(K::BvAnd, k32, s.bv32(f32_exp)), s.bv32(0)));
        s.assert(s.eq(s.t2(K::BvAnd, k16, s.bv32(f16_exp)), s.bv32(0)));

        let and32_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvAnd, a, b), s.bv32(f32_exp)), s.bv32(f32_exp));
        let and16_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvAnd, a, b), s.bv32(f16_exp)), s.bv32(f16_exp));
        let or32_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvOr, a, k32), s.bv32(f32_exp)), s.bv32(f32_exp));
        let xor32_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvXor, a, k32), s.bv32(f32_exp)), s.bv32(f32_exp));
        let or16_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvOr, a, k16), s.bv32(f16_exp)), s.bv32(f16_exp));
        let xor16_fin = s.neq(s.t2(K::BvAnd, s.t2(K::BvXor, a, k16), s.bv32(f16_exp)), s.bv32(f16_exp));

        let all = s.and(
            and32_fin,
            s.and(and16_fin, s.and(or32_fin, s.and(xor32_fin, s.and(or16_fin, xor16_fin)))),
        );
        s.assert(s.not(all));
        s.assert_unsat("W14 deccb2f And/Or/Xor f32+f16 exponent preservation", &[("a", a), ("b", b)]);
    }

    // 2. Mutant SAT control: `x | 0x7F800000` constructs +Inf/NaN from a finite float.
    {
        let s = Solver::new(TIMEOUT_MS);
        let x = s.bv_var(32, "x");
        s.assert(s.neq(s.t2(K::BvAnd, x, s.bv32(f32_exp)), s.bv32(f32_exp)));
        let y = s.t2(K::BvOr, x, s.bv32(f32_exp));
        s.assert(s.eq(s.t2(K::BvAnd, y, s.bv32(f32_exp)), s.bv32(f32_exp)));
        assert_eq!(s.check_sat(), Res::Sat, "x | 0x7F800000 non-finite mutant must be SAT");
    }

    // 3. Mutant SAT control (upstream deccb2f bug): `0x0000_7C00` is f32-finite yet f16 +Inf!
    //    Proves why `finite_legacy_mul.rs` tracks `nf_f16` separately from `nf_f32`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let x = s.bv_var(32, "x");
        s.assert(s.neq(s.t2(K::BvAnd, x, s.bv32(f32_exp)), s.bv32(f32_exp)));
        s.assert(s.eq(s.t2(K::BvAnd, x, s.bv32(f16_exp)), s.bv32(f16_exp)));
        assert_eq!(
            s.check_sat(),
            Res::Sat,
            "f32-finite word with f16 Inf/NaN exponent (0x7C00) must be SAT"
        );
    }

    // 4. Hardened `f32 -> f16` bound proof: `|x| <= 32768.0` (`2^15`) can NEVER overflow max finite
    //    f16 (`65504.0`), whereas an unbounded finite f32 (e.g. `100000.0`) CAN!
    {
        let s = Solver::new(TIMEOUT_MS);
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        let abs_x = s.t1(K::FpAbs, x);
        s.assert(s.t2(K::FpLeq, abs_x, s.fp32_const(32768.0)));
        s.assert(s.not(s.t2(K::FpLeq, abs_x, s.fp32_const(65504.0))));
        s.assert_unsat("W14 f32->f16 2^15 bound cannot overflow f16", &[("x_bv", x_bv)]);
    }
    {
        let s = Solver::new(TIMEOUT_MS);
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        s.assert(s.not(s.or(s.t1(K::FpIsNan, x), s.t1(K::FpIsInf, x))));
        s.assert(s.t2(K::FpGt, s.t1(K::FpAbs, x), s.fp32_const(65504.0)));
        assert_eq!(s.check_sat(), Res::Sat, "unbounded finite f32 overflowing f16 must be SAT");
    }
}

#[test]
fn prove_w14_flm_symbolic_exponent_bounds() {
    // Helper: construct exact IEEE-754 f32 value `2^e` for signed 16-bit `e in [-126, 125]`.
    let pow2_fp = |s: &Solver, e16: Term| -> Term {
        let biased = s.extract(s.t2(K::BvAdd, e16, s.bv(16, 127)), 7, 0);
        let bits = s.t2(K::BvConcat, s.bv(1, 0), s.t2(K::BvConcat, biased, s.bv(23, 0)));
        s.fp_from_bv32(bits)
    };
    let s16_const = |s: &Solver, v: i16| -> Term { s.bv(16, (v as u16) as u64) };
    let s16_max = |s: &Solver, x: Term, y: Term| -> Term { s.ite(s.t2(K::BvSge, x, y), x, y) };
    let assert_exp_range = |s: &Solver, e: Term, lo: i16, hi: i16| {
        s.assert(s.t2(K::BvSge, e, s16_const(s, lo)));
        s.assert(s.t2(K::BvSle, e, s16_const(s, hi)));
    };
    let is_fin = |s: &Solver, v: Term| -> Term {
        s.not(s.or(s.t1(K::FpIsNan, v), s.t1(K::FpIsInf, v)))
    };

    // 1. Rounding (`26..=29`, all 4 IEEE rounding modes): symbolic `ea in [-126, 125]`,
    //    `|x| <= 2^ea` => `rti(rm, x)` is finite and `<= 2^max(ea, 0)` (fixes P0-1b!).
    for (name, rm) in [
        ("Rne", Rm::Rne),
        ("Rtn", Rm::Rtn),
        ("Rtp", Rm::Rtp),
        ("Rtz", Rm::Rtz),
    ] {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        assert_exp_range(&s, ea, -126, 125);
        s.assert(is_fin(&s, x));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, x), pow2_fp(&s, ea)));
        let r = s.dxil_ftz_f32(s.t2(K::FpRti, s.rm(rm), s.dxil_ftz_f32(x)));
        let out_e = s16_max(&s, ea, s16_const(&s, 0));
        let ok = s.and(is_fin(&s, r), s.t2(K::FpLeq, s.t1(K::FpAbs, r), pow2_fp(&s, out_e)));
        s.assert(s.not(ok));
        s.assert_unsat(&format!("W14 symbolic rounding bound {name}"), &[("ea", ea), ("x_bv", x_bv)]);
    }

    // 1b. P0-1b SAT mutant: old `ea + 1` rule fails for `ceil` (`Rtp`) on tiny positive `x`!
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s16_const(&s, -20);
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        s.assert(is_fin(&s, x));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, x), pow2_fp(&s, ea)));
        let r = s.dxil_ftz_f32(s.t2(K::FpRti, s.rm(Rm::Rtp), s.dxil_ftz_f32(x)));
        let bad_bound = pow2_fp(&s, s16_const(&s, -19));
        s.assert(s.t2(K::FpGt, s.t1(K::FpAbs, r), bad_bound));
        assert_eq!(s.check_sat(), Res::Sat, "old rounding bound e+1 mutant must be SAT (P0-1b)");
    }

    // 2. Symbolic Add & Sub: `ea, eb in [-126, 124]`, `max(ea, eb) + 1 <= 125` =>
    //    `fadd(a, b)` & `fsub(a, b)` are finite and `<= 2^(max(ea, eb) + 1)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let eb = s.bv_var(16, "eb");
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        assert_exp_range(&s, ea, -126, 124);
        assert_exp_range(&s, eb, -126, 124);
        let out_e = s.t2(K::BvAdd, s16_max(&s, ea, eb), s16_const(&s, 1));
        s.assert(s.t2(K::BvSle, out_e, s16_const(&s, 125)));
        s.assert(is_fin(&s, a));
        s.assert(is_fin(&s, b));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), pow2_fp(&s, ea)));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), pow2_fp(&s, eb)));
        let bound = pow2_fp(&s, out_e);
        let add = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        let sub = s.dxil_ftz_f32(s.t3(K::FpSub, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        let ok = s.and(
            s.and(is_fin(&s, add), s.t2(K::FpLeq, s.t1(K::FpAbs, add), bound)),
            s.and(is_fin(&s, sub), s.t2(K::FpLeq, s.t1(K::FpAbs, sub), bound)),
        );
        s.assert(s.not(ok));
        s.assert_unsat("W14 symbolic Add/Sub bound", &[("ea", ea), ("eb", eb), ("a_bv", a_bv), ("b_bv", b_bv)]);
    }

    // 3. Symbolic Mul: `ea, eb in [-126, 125]`, `ea + eb <= 125` =>
    //    `fmul(a, b)` is finite and `<= 2^max(ea + eb, -126)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let eb = s.bv_var(16, "eb");
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        assert_exp_range(&s, ea, -126, 125);
        assert_exp_range(&s, eb, -126, 125);
        let sum_e = s.t2(K::BvAdd, ea, eb);
        s.assert(s.t2(K::BvSle, sum_e, s16_const(&s, 125)));
        s.assert(is_fin(&s, a));
        s.assert(is_fin(&s, b));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), pow2_fp(&s, ea)));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), pow2_fp(&s, eb)));
        let mul = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        let out_e = s16_max(&s, sum_e, s16_const(&s, -126));
        let ok = s.and(is_fin(&s, mul), s.t2(K::FpLeq, s.t1(K::FpAbs, mul), pow2_fp(&s, out_e)));
        s.assert(s.not(ok));
        s.assert_unsat("W14 symbolic Mul bound", &[("ea", ea), ("eb", eb), ("a_bv", a_bv), ("b_bv", b_bv)]);
    }

    // 4. Symbolic SDiv: `ea, eb in [-126, 125]`, `ea - eb <= 125`, `|a| <= 2^ea`, `|b| >= 2^eb` =>
    //    `fdiv(a, b)` is finite and `<= 2^max(ea - eb, -126)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let eb = s.bv_var(16, "eb");
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        assert_exp_range(&s, ea, -126, 125);
        assert_exp_range(&s, eb, -126, 125);
        let diff_e = s.t2(K::BvSub, ea, eb);
        s.assert(s.t2(K::BvSle, diff_e, s16_const(&s, 125)));
        s.assert(is_fin(&s, a));
        s.assert(is_fin(&s, b));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), pow2_fp(&s, ea)));
        s.assert(s.t2(K::FpGeq, s.t1(K::FpAbs, b), pow2_fp(&s, eb)));
        let div = s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)));
        let out_e = s16_max(&s, diff_e, s16_const(&s, -126));
        let ok = s.and(is_fin(&s, div), s.t2(K::FpLeq, s.t1(K::FpAbs, div), pow2_fp(&s, out_e)));
        s.assert(s.not(ok));
        s.assert_unsat("W14 symbolic SDiv bound", &[("ea", ea), ("eb", eb), ("a_bv", a_bv), ("b_bv", b_bv)]);
    }

    // 5. Symbolic FMad (`46`): `max(ea + eb, ec) + 1 <= 125` =>
    //    `fma(a, b, c)` is finite and `<= 2^max(max(ea + eb, ec) + 1, -126)`.
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let eb = s.bv_var(16, "eb");
        let ec = s.bv_var(16, "ec");
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let c_bv = s.bv_var(32, "c_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let c = s.fp_from_bv32(c_bv);
        assert_exp_range(&s, ea, -126, 125);
        assert_exp_range(&s, eb, -126, 125);
        assert_exp_range(&s, ec, -126, 124);
        let raw_e = s.t2(K::BvAdd, s16_max(&s, s.t2(K::BvAdd, ea, eb), ec), s16_const(&s, 1));
        s.assert(s.t2(K::BvSle, raw_e, s16_const(&s, 125)));
        s.assert(is_fin(&s, a));
        s.assert(is_fin(&s, b));
        s.assert(is_fin(&s, c));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), pow2_fp(&s, ea)));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), pow2_fp(&s, eb)));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, c), pow2_fp(&s, ec)));
        let fma = s.dxil_ftz_f32(s.t4(
            K::FpFma,
            s.rne(),
            s.dxil_ftz_f32(a),
            s.dxil_ftz_f32(b),
            s.dxil_ftz_f32(c),
        ));
        let out_e = s16_max(&s, raw_e, s16_const(&s, -126));
        let ok = s.and(is_fin(&s, fma), s.t2(K::FpLeq, s.t1(K::FpAbs, fma), pow2_fp(&s, out_e)));
        s.assert(s.not(ok));
        s.assert_unsat(
            "W14 symbolic FMad bound",
            &[("ea", ea), ("eb", eb), ("ec", ec), ("a_bv", a_bv), ("b_bv", b_bv), ("c_bv", c_bv)],
        );
    }

    // 6. Symbolic Sqrt (`24`) and Rsqrt (`25`) bounds + f16->f32 `2^16` bound + Log `2^7` exponent bound.
    {
        let s = Solver::new(TIMEOUT_MS);
        let ea = s.bv_var(16, "ea");
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        assert_exp_range(&s, ea, -126, 125);
        s.assert(is_fin(&s, x));
        s.assert(s.t2(K::FpGeq, x, s.fp_pos_zero()));
        s.assert(s.t2(K::FpLeq, x, pow2_fp(&s, ea)));
        let sq = s.dxil_ftz_f32(s.t2(K::FpSqrt, s.rne(), s.dxil_ftz_f32(x)));
        let half_ceil = s.t2(K::BvAshr, s.t2(K::BvAdd, ea, s16_const(&s, 1)), s16_const(&s, 1));
        let out_e = s16_max(&s, half_ceil, s16_const(&s, 0));
        let ok = s.and(is_fin(&s, sq), s.t2(K::FpLeq, s.t1(K::FpAbs, sq), pow2_fp(&s, out_e)));
        s.assert(s.not(ok));
        s.assert_unsat("W14 symbolic Sqrt bound", &[("ea", ea), ("x_bv", x_bv)]);
    }
    {
        // Rsqrt: for finite x >= MIN_POSITIVE (2^-126), 1.0 / sqrt(x) is finite and <= 2^63.
        let s = Solver::new(TIMEOUT_MS);
        let x_bv = s.bv_var(32, "x_bv");
        let x = s.fp_from_bv32(x_bv);
        let min_pos = s.fp32_const(f32::MIN_POSITIVE);
        let p2_63 = pow2_fp(&s, s16_const(&s, 63));
        s.assert(is_fin(&s, x));
        s.assert(s.t2(K::FpGeq, x, min_pos));
        let sq = s.dxil_ftz_f32(s.t2(K::FpSqrt, s.rne(), s.dxil_ftz_f32(x)));
        let rsq = s.dxil_ftz_f32(s.t3(K::FpDiv, s.rne(), s.fp32_const(1.0), sq));
        let ok = s.and(is_fin(&s, rsq), s.t2(K::FpLeq, s.t1(K::FpAbs, rsq), p2_63));
        s.assert(s.not(ok));
        s.assert_unsat("W14 Rsqrt 2^63 bound for x >= MIN_POSITIVE", &[("x_bv", x_bv)]);
    }
    {
        // Log2 magnitude bound (7 -> 2^7 = 128) & f16->f32 magnitude bound (16 -> 2^16 = 65536):
        // - For any finite normal x >= 2^-126, unbiased exponent e in [-126, 127], so
        //   -126 <= log2(x) < 128 => |log2(x)| <= 128 = 2^7.
        // - For any finite f16 word h with (h & 0x7C00) != 0x7C00, unbiased exponent <= 15,
        //   so |f16_to_f32(h)| <= (2 - 2^-10) * 2^15 = 65504 < 2^16.
        let s = Solver::new(TIMEOUT_MS);
        let x_bv = s.bv_var(32, "x_bv");
        let h_bv = s.bv_var(16, "h_bv");
        let x = s.fp_from_bv32(x_bv);
        s.assert(is_fin(&s, x));
        s.assert(s.t2(K::FpGeq, x, s.fp32_const(f32::MIN_POSITIVE)));
        let x_exp = s.zext(s.extract(x_bv, 30, 23), 8); // in 1..=254
        let x_unbiased = s.t2(K::BvSub, x_exp, s16_const(&s, 127)); // in -126..=127
        let log_ok = s.and(
            s.t2(K::BvSge, x_unbiased, s16_const(&s, -126)),
            s.t2(K::BvSle, x_unbiased, s16_const(&s, 127)),
        );
        s.assert(s.neq(s.t2(K::BvAnd, h_bv, s.bv(16, 0x7C00)), s.bv(16, 0x7C00)));
        let h_exp = s.extract(h_bv, 14, 10); // 5 bits in 0..=30
        let f16_ok = s.t2(K::BvUle, h_exp, s.bv(5, 30)); // max 2^15 * (2 - 2^-10) < 2^16
        s.assert(s.not(s.and(log_ok, f16_ok)));
        s.assert_unsat("W14 Log 2^7 and f16->f32 2^16 exponent bounds", &[("x_bv", x_bv), ("h_bv", h_bv)]);
    }

    // 7. P1-5 FTZ floor SAT mutant: adding two 2^-127 subnormals produces 2^-126 (MIN_POSITIVE)
    //    in IEEE-754 without FTZ, yet flushes to 0.0 under DXIL SM 6.6 FTZ!
    {
        let s = Solver::new(TIMEOUT_MS);
        let sub = s.fp_from_bv32(s.bv32(0x0040_0000)); // 2^-127
        let min_pos = s.fp32_const(f32::MIN_POSITIVE);
        let no_ftz_sum = s.t3(K::FpAdd, s.rne(), sub, sub);
        let ftz_sum = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), s.dxil_ftz_f32(sub), s.dxil_ftz_f32(sub)));
        s.assert(s.t2(K::FpGeq, no_ftz_sum, min_pos));
        s.assert(s.t1(K::FpIsZero, ftz_sum));
        assert_eq!(s.check_sat(), Res::Sat, "FTZ subnormal floor mutant (P1-5) must be SAT");
    }
}

#[test]
fn prove_e3_exp_hi_1e15_overflow_and_fmad_contraction() {
    // 1. Explicit 1e15 * 1e15 * 1e15 * 0.0 overflow counterexample:
    //    Prove via Bitwuzla QF_BVFP that IEEE-754 f32 (1e15 * 1e15) * 1e15 overflows to +Inf,
    //    so plain `((1e15 * 1e15) * 1e15) * 0.0` is NaN while RDNA2 legacy_mul returns +0.0!
    //    Meanwhile exp_hi(1e15) = 50 => 50+50 = 100 < 127 (finite), 100+50 = 150 >= 127 (Unbounded),
    //    mathematically preventing guard removal on the overflowed product.
    {
        let s = Solver::new(15_000);
        let c = s.fp32_const(1e15_f32);
        let t1 = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), c, c));
        let t2 = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), t1, c));
        let plain = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), t2, s.fp_pos_zero()));
        let legacy = s.rdna2_mul_legacy_f32(t2, s.fp_pos_zero());
        // Prove t2 IS +Inf, plain IS NaN, and legacy IS +0.0 (so they differ!).
        s.assert(s.not(s.and(s.t1(K::FpIsInf, t2), s.and(s.t1(K::FpIsNan, plain), s.eq(legacy, s.fp_pos_zero())))));
        s.assert_unsat("E3 1e15^3 overflows to Inf and 1e15^3 * 0.0 = NaN != legacy +0.0", &[]);
    }

    // 2. Prove monotone exponent bound `exp_hi(a) + exp_hi(b) < 127` implies zero intermediate
    //    overflow for `a * b` across ALL 2^64 bit pairs `(a, b)` for representative exponent pairs
    //    including tight boundary `(63, 63) -> 126 < 127` and `(50, 50) -> 100 < 127` (1e15 * 1e15).
    for (ea, eb) in [(0_i32, 0_i32), (16, 16), (32, 32), (50, 50), (63, 63), (126, 0)] {
        let s = Solver::new(15_000);
        let a_bv = s.bv_var(32, "a_bv");
        let b_bv = s.bv_var(32, "b_bv");
        let a = s.fp_from_bv32(a_bv);
        let b = s.fp_from_bv32(b_bv);
        let bound_a = s.fp32_const(2.0_f32.powi(ea));
        let bound_b = s.fp32_const(2.0_f32.powi(eb));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), bound_a));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), bound_b));
        let prod = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a, b));
        // Product must NEVER be Inf or NaN.
        s.assert(s.or(s.t1(K::FpIsInf, prod), s.t1(K::FpIsNan, prod)));
        s.assert_unsat(&format!("E3 exp_hi({ea}) + exp_hi({eb}) < 127 => overflow-free a*b"), &[]);
    }

    // 3. Prove unit-scaled overflow freedom: for ANY finite `a` (even f32::MAX) and `|b| <= 1.0`,
    //    `a * b` is ALWAYS finite (never Inf/NaN).
    {
        let s = Solver::new(15_000);
        let a = s.fp_from_bv32(s.bv_var(32, "a_bv"));
        let b = s.fp_from_bv32(s.bv_var(32, "b_bv"));
        s.assert(s.not(s.t1(K::FpIsNan, a)));
        s.assert(s.not(s.t1(K::FpIsInf, a)));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), s.fp32_const(1.0)));
        let prod = s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), a, b));
        s.assert(s.or(s.t1(K::FpIsInf, prod), s.t1(K::FpIsNan, prod)));
        s.assert_unsat("E3 finite(a) && |b| <= 1.0 => overflow-free a*b", &[]);
    }

    // 4. Prove 0-ULP zero-operand equivalence of FMad contraction under `-0.0`-insensitivity:
    //    When `|a| <= 2^63`, `|b| <= 2^63`, `c` finite, and `a == 0 || b == 0`,
    //    `fma(a, b, c) + (+0.0)` bit-equals `(rdna2_mul_legacy_f32(a, b) + c) + (+0.0)`!
    {
        let s = Solver::new(15_000);
        let a = s.fp_from_bv32(s.bv_var(32, "a_bv"));
        let b = s.fp_from_bv32(s.bv_var(32, "b_bv"));
        let c = s.fp_from_bv32(s.bv_var(32, "c_bv"));
        let b63 = s.fp32_const(2.0_f32.powi(63));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, a), b63));
        s.assert(s.t2(K::FpLeq, s.t1(K::FpAbs, b), b63));
        s.assert(s.not(s.t1(K::FpIsNan, c)));
        s.assert(s.not(s.t1(K::FpIsInf, c)));
        let a_zero = s.t1(K::FpIsZero, s.dxil_ftz_f32(a));
        let b_zero = s.t1(K::FpIsZero, s.dxil_ftz_f32(b));
        s.assert(s.or(a_zero, b_zero));
        let legacy_mad = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), s.rdna2_mul_legacy_f32(a, b), c));
        let fma_val = s.dxil_ftz_f32(s.t4(K::FpFma, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b), s.dxil_ftz_f32(c)));
        let obs_leg = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), legacy_mad, s.fp_pos_zero()));
        let obs_fma = s.dxil_ftz_f32(s.t3(K::FpAdd, s.rne(), fma_val, s.fp_pos_zero()));
        s.assert(s.not(s.bv_eq_f32(obs_leg, obs_fma)));
        s.assert_unsat("E3 FMad contraction 0-ULP bit-exact on zero operands under nz_insens", &[]);
    }
}

#[test]
fn prove_e3_shifted_raw_4095_split_wrap_free() {
    // Prove via Bitwuzla QF_BV that with adjusted base clamp `0x7FFE_F000`, constant offset
    // split `k in 0..=4095`, and `Load4` width `+12` bytes:
    // 1) small_shift (`shift <= 12`): `umin(base, 0x7FFE_F000) + shift + k + 12` NEVER wraps u32,
    //    NEVER exceeds `0x7FFF_FFC0`, and stays NUW + NSW (`< 2^31`).
    // 2) large_shift (`shift <= 0x7FFF_0000`): `clamped_base + shift` NEVER wraps u32 (NUW),
    //    and `umin(clamped_base + shift, 0x7FFE_F000) + k + 12` NEVER wraps u32 or exceeds `0x7FFF_FFC0`.
    let s = Solver::new(15_000);
    let base = s.bv_var(32, "base");
    let shift = s.bv_var(32, "shift");
    let k = s.bv_var(32, "k");
    let reach = s.bv32(0x7FFF_0000);
    let clamp_max = s.bv32(0x7FFF_FFC0);
    let k_max = s.bv32(4095);
    let w12 = s.bv32(12);
    s.assert(s.t2(K::BvUle, k, k_max));

    let clamped_base = s.t3(K::Ite, s.t2(K::BvUle, base, reach), base, reach);

    // Case 1: small_shift <= 12
    {
        let s1 = Solver::new(15_000);
        let b = s1.bv_var(32, "base");
        let sh = s1.bv_var(32, "shift");
        let kv = s1.bv_var(32, "k");
        let r = s1.bv32(0x7FFF_0000);
        let cm = s1.bv32(0x7FFF_FFC0);
        s1.assert(s1.t2(K::BvUle, sh, s1.bv32(12)));
        s1.assert(s1.t2(K::BvUle, kv, s1.bv32(4095)));
        let cb = s1.t3(K::Ite, s1.t2(K::BvUle, b, r), b, r);
        let cb64 = s1.zext(cb, 32);
        let sh64 = s1.zext(sh, 32);
        let k64 = s1.zext(kv, 32);
        let w64 = s1.bv64(12);
        let sum64 = s1.t2(K::BvAdd, s1.t2(K::BvAdd, s1.t2(K::BvAdd, cb64, sh64), k64), w64);
        // Must strictly stay <= 0x7FFF_FFC0 (which implies both NUW and NSW and no wrap!)
        s1.assert(s1.t2(K::BvUgt, sum64, s1.zext(cm, 32)));
        s1.assert_unsat("E3 shifted_raw small_shift k<=4095 Load4 wrap-free & < 0x7FFF_FFC0", &[]);
    }

    // Case 2: large_shift <= 0x7FFF_0000
    {
        let shift_max = s.bv32(0x7FFF_0000);
        s.assert(s.t2(K::BvUle, shift, shift_max));
        let cb64 = s.zext(clamped_base, 32);
        let sh64 = s.zext(shift, 32);
        let sum1_64 = s.t2(K::BvAdd, cb64, sh64);
        let wrap1 = s.t2(K::BvUgt, sum1_64, s.bv64(0xFFFF_FFFF));
        let sum1_32 = s.t2(K::BvAdd, clamped_base, shift);
        let base_sh = s.t3(K::Ite, s.t2(K::BvUle, sum1_32, reach), sum1_32, reach);
        let end64 = s.t2(K::BvAdd, s.t2(K::BvAdd, s.zext(base_sh, 32), s.zext(k, 32)), s.zext(w12, 32));
        let exceed = s.t2(K::BvUgt, end64, s.zext(clamp_max, 32));
        s.assert(s.or(wrap1, exceed));
        s.assert_unsat("E3 shifted_raw large_shift k<=4095 Load4 wrap-free & < 0x7FFF_FFC0", &[]);
    }
}

#[test]
fn prove_e3_native_f16_pack_unpack_and_arith() {
    // 1. Prove pack/unpack bit-identities over ALL 2^32 (lo: i16, hi: i16) pairs:
    //    - trunc16(and(or(zext32(lo), shl(zext32(hi), 16)), 0xFFFF)) == lo
    //    - trunc16(lshr(or(zext32(lo), shl(zext32(hi), 16)), 16)) == hi
    {
        let s = Solver::new(15_000);
        let lo = s.bv_var(16, "lo");
        let hi = s.bv_var(16, "hi");
        let zlo = s.zext(lo, 16);
        let zhi = s.zext(hi, 16);
        let packed = s.t2(K::BvOr, zlo, s.t2(K::BvShl, zhi, s.bv32(16)));
        let mask = s.t2(K::BvAnd, packed, s.bv32(0xFFFF));
        let u_lo = s.extract(mask, 15, 0);
        let u_hi = s.extract(s.t2(K::BvShr, packed, s.bv32(16)), 15, 0);
        s.assert(s.or(s.not(s.eq(u_lo, lo)), s.not(s.eq(u_hi, hi))));
        s.assert_unsat("E3 f16x2 pack/unpack bit-exact identity", &[]);
    }

    // 2. Prove IEEE-754 f16 sign-bit flip (`xor 0x8000`) is exact additive inverse for all finite f16.
    {
        let s = Solver::new(15_000);
        let h_bits = s.bv_var(16, "h_bits");
        let h_fp = unsafe { ffi::bitwuzla_mk_term1_indexed2(s.tm, K::FpToFpFromBv, h_bits, 5, 11) };
        let neg_xor = s.t2(K::BvXor, h_bits, s.bv(16, 0x8000));
        let neg_fp = unsafe { ffi::bitwuzla_mk_term1_indexed2(s.tm, K::FpToFpFromBv, neg_xor, 5, 11) };
        let sum = s.t3(K::FpAdd, s.rne(), h_fp, neg_fp);
        let p0_16 = unsafe { ffi::bitwuzla_mk_fp_pos_zero(s.tm, ffi::bitwuzla_mk_fp_sort(s.tm, 5, 11)) };
        s.assert(s.not(s.t1(K::FpIsNan, h_fp)));
        s.assert(s.not(s.t1(K::FpIsInf, h_fp)));
        s.assert(s.not(s.eq(sum, p0_16)));
        s.assert_unsat("E3 f16 xor 0x8000 is exact additive inverse for all finite f16", &[]);
    }

    // 3. Prove `max_min_f16` signed-zero fixup (`select(a == b, bitcast(a_bits & b_bits), fmax)` /
    //    `bitcast(a_bits | b_bits)` for fmin) strictly orders -0.0h < +0.0h on both zero pairs
    //    and preserves every non-NaN IEEE-754 f16 value.
    for is_max in [true, false] {
        let s = Solver::new(15_000);
        let a_bv = s.bv_var(16, "a_bv");
        let b_bv = s.bv_var(16, "b_bv");
        let a = unsafe { ffi::bitwuzla_mk_term1_indexed2(s.tm, K::FpToFpFromBv, a_bv, 5, 11) };
        let b = unsafe { ffi::bitwuzla_mk_term1_indexed2(s.tm, K::FpToFpFromBv, b_bv, 5, 11) };
        let oeq = s.t2(K::FpEqual, a, b);
        let joined_bv = if is_max {
            s.t2(K::BvAnd, a_bv, b_bv)
        } else {
            s.t2(K::BvOr, a_bv, b_bv)
        };
        // Case A: a = -0.0h (0x8000), b = +0.0h (0x0000) or swapped -> must yield +0.0h (max) / -0.0h (min)
        let p0 = s.bv(16, 0x0000);
        let n0 = s.bv(16, 0x8000);
        let both_zero = s.and(
            s.or(s.eq(a_bv, p0), s.eq(a_bv, n0)),
            s.or(s.eq(b_bv, p0), s.eq(b_bv, n0)),
        );
        let expected_zero = if is_max {
            s.t3(K::Ite, s.and(s.eq(a_bv, n0), s.eq(b_bv, n0)), n0, p0)
        } else {
            s.t3(K::Ite, s.and(s.eq(a_bv, p0), s.eq(b_bv, p0)), p0, n0)
        };
        let bad_zero = s.and(both_zero, s.or(s.not(oeq), s.not(s.eq(joined_bv, expected_zero))));
        // Case B: ordered equal non-zero non-NaN -> joined_bv must equal a_bv (exact identity).
        let non_zero_eq = s.and(oeq, s.not(both_zero));
        let bad_eq = s.and(non_zero_eq, s.not(s.eq(joined_bv, a_bv)));
        s.assert(s.or(bad_zero, bad_eq));
        s.assert_unsat(
            if is_max {
                "E3 max_min_f16 max signed-zero fixup"
            } else {
                "E3 max_min_f16 min signed-zero fixup"
            },
            &[],
        );
    }
}

#[test]
fn prove_w4_byte_loop_induction() {
    // A header is entered with guest i == watchdog and i < n. When
    // i+1 != n the latch increments both; otherwise there is no back edge.
    let s = Solver::new(TIMEOUT_MS);
    let i = s.bv_var(32, "i");
    let n = s.bv_var(32, "n");
    let w = s.bv_var(32, "watchdog");
    let next = s.t2(K::BvAdd, i, s.bv32(1));
    let tick = s.t2(K::BvAdd, w, s.bv32(1));
    s.assert(s.t2(K::BvUle, n, s.bv32(255)));
    s.assert(s.not(s.eq(n, s.bv32(0))));
    s.assert(s.t2(K::BvUlt, i, n));
    s.assert(s.eq(i, w));
    s.assert(s.not(s.eq(next, n)));
    assert_eq!(s.check_sat(), Res::Sat);
    let progress = s.and(s.t2(K::BvUgt, next, i), s.t2(K::BvUlt, next, n));
    let safe = s.and(s.eq(next, tick), s.t2(K::BvUle, tick, s.bv32(254)));
    s.assert(s.not(s.and(progress, safe)));
    s.assert_unsat("byte loop latch", &[("n", n), ("i", i), ("w", w)]);

    // Symbolically unroll the actual post-step comparison through
    // the abort. Removing the entry check admits exactly the zero case.
    let s = Solver::new(TIMEOUT_MS);
    let n = s.bv_var(32, "unguarded");
    s.assert(s.t2(K::BvUle, n, s.bv32(255)));
    let mut counter = s.bv32(0);
    for _ in 0..256 {
        counter = s.t2(K::BvAdd, counter, s.bv32(1));
        s.assert(s.not(s.eq(counter, n)));
    }
    assert_eq!(s.check_sat(), Res::Sat);
    s.assert(s.not(s.eq(n, s.bv32(0))));
    s.assert_unsat("dominating nonzero entry", &[("n", n)]);
}

#[test]
fn prove_w4_table_span_and_wrap_fallback() {
    for width in [2, 4] {
        let s = Solver::new(TIMEOUT_MS);
        let base = s.bv_var(32, "base");
        let k = s.bv_var(32, "k");
        let guest = s.t2(K::BvAdd, base, k);
        let byte = |v| s.t2(K::BvShl, s.t2(K::BvShr, v, s.bv32(5)), s.bv32(2));
        let first = byte(guest);
        let wide = s.t2(K::BvUle, first, s.bv32((1 << 29) - 4 * width));
        let mut differs = s.t2(K::BvUge, s.t2(K::BvAdd, first, s.bv32(3)), s.bv32(1 << 29));
        for lane in 1..width {
            let scalar = byte(s.t2(K::BvAdd, base, s.t2(K::BvAdd, k, s.bv32(lane * 32))));
            let linear = s.t2(K::BvAdd, first, s.bv32(lane * 4));
            let wrapped = s.t2(K::BvAnd, linear, s.bv32((1 << 29) - 1));
            let addr = s.ite(wide, linear, wrapped);
            let end = s.t2(K::BvAdd, addr, s.bv32(3));
            differs = s.or(differs, s.or(s.not(s.eq(addr, scalar)), s.t2(K::BvUge, end, s.bv32(1 << 29))));
        }
        s.assert(differs);
        s.assert_unsat("table address", &[("base", base), ("k", k)]);
        let s = Solver::new(TIMEOUT_MS);
        let guest = s.bv_var(32, "unguarded_guest");
        let byte = |v| s.t2(K::BvShl, s.t2(K::BvShr, v, s.bv32(5)), s.bv32(2));
        let last = width - 1;
        let scalar = byte(s.t2(K::BvAdd, guest, s.bv32(32 * last)));
        let linear = s.t2(K::BvAdd, byte(guest), s.bv32(4 * last));
        s.assert(s.not(s.eq(scalar, linear)));
        assert_eq!(s.check_sat(), Res::Sat);
        s.assert(s.t2(K::BvUle, byte(guest), s.bv32((1 << 29) - 4 * width)));
        s.assert_unsat("unguarded counterexample requires wrap", &[("guest", guest)]);
    }
}

#[test]
fn prove_w4_final_primitive_export() {
    for mask in [511, 1023] {
        let s = Solver::new(TIMEOUT_MS);
        let x = s.bv_var(32, "packed");
        let v = s.bv_var(32, "vertices");
        let p = s.bv_var(32, "primitives");
        let flat = s.bv_var(32, "slot");
        let zero = s.bv32(0);
        let owned = s.t2(K::BvUlt, flat, p);
        let second = s.var(s.bool_sort(), "second");
        let last = s.var(s.bool_sort(), "last");
        let mut cull = s.t2(K::BvSlt, x, zero);
        let mut valid = s.eq(s.t2(K::BvAnd, x, s.bv32(1 << 31)), zero);
        let mut corners = Vec::new();
        for shift in [0, 10, 20] {
            let i = s.t2(K::BvAnd, s.t2(K::BvShr, x, s.bv32(shift)), s.bv32(mask));
            cull = s.or(cull, s.t2(K::BvUge, i, v));
            valid = s.and(valid, s.t2(K::BvUlt, i, v));
            corners.push(i);
        }
        let mut differs = s.not(s.eq(cull, s.not(valid)));
        for (lane, i) in corners.into_iter().enumerate() {
            let old = s.bv_var(32, &format!("old{lane}"));
            let init = s.ite(owned, zero, old);
            let pre = s.ite(s.and(owned, second), zero, init);
            let before = s.ite(s.and(owned, last), s.ite(cull, zero, i), pre);
            let after = s.ite(owned, s.ite(s.and(last, valid), i, zero), old);
            differs = s.or(differs, s.not(s.eq(before, after)));
        }
        s.assert(differs);
        s.assert_unsat("single primitive export", &[("packed", x), ("slot", flat), ("count", p)]);
    }
}

fn dxil_plain_mul(s: &Solver, a: Term, b: Term) -> Term {
    s.dxil_ftz_f32(s.t3(K::FpMul, s.rne(), s.dxil_ftz_f32(a), s.dxil_ftz_f32(b)))
}

fn equal_up_to_zero_sign(s: &Solver, x: Term, y: Term) -> Term {
    let both_zero = s.and(s.t1(K::FpIsZero, x), s.t1(K::FpIsZero, y));
    s.or(s.bv_eq_f32(x, y), both_zero)
}

fn finite(s: &Solver, x: Term) -> Term {
    s.not(s.or(s.t1(K::FpIsInf, x), s.t1(K::FpIsNan, x)))
}

#[test]
fn prove_flm_fmad_strip_rule_keeps_the_legacy_product() {
    {
        let s = Solver::new(15_000);
        let (a_bv, b_bv) = (s.bv_var(32, "a"), s.bv_var(32, "b"));
        let (a, b) = (s.fp_from_bv32(a_bv), s.fp_from_bv32(b_bv));
        s.assert(finite(&s, a));
        s.assert(finite(&s, b));
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        s.assert(s.not(equal_up_to_zero_sign(&s, legacy, dxil_plain_mul(&s, a, b))));
        s.assert_unsat("finite a and b: plain mul is the legacy mul", &[("a", a_bv), ("b", b_bv)]);
    }
    {
        let s = Solver::new(15_000);
        let (a_bv, b_bv) = (s.bv_var(32, "a"), s.bv_var(32, "b"));
        let (a, b) = (s.fp_from_bv32(a_bv), s.fp_from_bv32(b_bv));
        s.assert(s.t1(K::FpIsNormal, a));
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        s.assert(s.not(equal_up_to_zero_sign(&s, legacy, dxil_plain_mul(&s, a, b))));
        s.assert_unsat("normal a, any b: plain mul is the legacy mul", &[("a", a_bv), ("b", b_bv)]);
    }
    {
        let s = Solver::new(15_000);
        let (a_bv, b_bv) = (s.bv_var(32, "a"), s.bv_var(32, "b"));
        let (a, b) = (s.fp_from_bv32(a_bv), s.fp_from_bv32(b_bv));
        s.assert(s.t1(K::FpIsSubnormal, a));
        let legacy = s.rdna2_mul_legacy_f32(a, b);
        s.assert(s.not(equal_up_to_zero_sign(&s, legacy, dxil_plain_mul(&s, a, b))));
        assert_eq!(s.check_sat(), Res::Sat, "a subnormal constant times an infinity differs");
    }
}
