pub const PC_INLINE_PAIRS: [(u64, u64); 48] = [
    (0x043d_bac8_8f8a_b0a8, 0xc1e8_98e2_ca39_af60),
    (0x0536_180f_64d9_b0c8, 0x5b3d_f154_c0fd_b231),
    (0x0b15_0579_54f1_321e, 0x055d_d1a8_f7b0_2013),
    (0x0f50_af1b_e363_3c5d, 0xc016_7939_dc38_9778),
    (0x1911_a126_54d5_fc2a, 0xf91e_e51a_edf0_b7ba),
    (0x3839_9c46_0697_b9ae, 0x68cf_7088_c42f_c83f),
    (0x3839_9c46_0697_b9ae, 0x9485_e1e1_c66a_3180),
    (0x38ad_582f_523f_d7cf, 0xd42a_2d8a_9d2c_954a),
    (0x3983_3fb2_7f99_ac9e, 0x19ef_37d2_8ab9_8445),
    (0x3a08_7a87_f2a2_ad3c, 0x8906_9e13_1eab_ee03),
    (0x3c06_7b19_9b10_fea2, 0x3ec6_2eca_bb36_f1d2),
    (0x3ce1_5f2b_d17b_699c, 0xef11_1e39_488b_7561),
    (0x3e69_92c0_64c7_2c10, 0xee41_ebc3_eb3f_bbdc),
    (0x52db_3970_3ea0_fef6, 0x7c18_c77e_40e1_64e4),
    (0x53a2_a19c_f91c_6088, 0x2fd8_7e3b_f6ca_992f),
    (0x6220_f704_2568_8326, 0xd9df_25d9_d5b0_4921),
    (0x6937_838f_6f0a_9992, 0x2dee_c721_a63f_e8a5),
    (0x7923_14ea_e4f7_da77, 0x7bde_fdfd_e461_f6e3),
    (0x7d07_7fd8_137c_7db1, 0xe46a_44b0_855d_7f74),
    (0x7eef_b872_d56b_b1d8, 0x8c55_12c9_589f_f899),
    (0x7f7b_42a2_1c8e_68e3, 0xb564_0b10_7548_3a54),
    (0x8258_5ef9_bcdc_4f9f, 0x7941_98ca_2f7c_9b67),
    (0x8321_0228_2628_1144, 0xde41_d84c_a748_cc29),
    (0x84f2_6a52_a0d1_6172, 0xd2e6_8303_1b76_4939),
    (0x89a6_2261_7919_c92a, 0x6539_386a_badf_88c7),
    (0x8f69_0b0f_5dbb_ce02, 0x271a_87c5_4ac6_48a5),
    (0x93b7_1eca_ee34_1239, 0x41a3_abc0_10f0_e04d),
    (0x9aff_566c_a0fa_7c98, 0xade8_0bd3_184e_52df),
    (0x9bfc_2a16_c35c_b95b, 0x6590_393e_d93f_f071),
    (0x9bfc_2a16_c35c_b95b, 0x8a53_5182_2b1a_4929),
    (0xa851_1d5e_d06d_3d9e, 0x6d16_97b5_0fd1_9d1f),
    (0xab56_a3ca_a428_829c, 0xedd1_598d_58e3_3e4f),
    (0xadb3_ace5_98f9_5ee2, 0x84fa_3f0e_36ec_63f4),
    (0xb7a8_1f5b_96f4_ca93, 0x43e2_4028_d4a1_faef),
    (0xb7a8_1f5b_96f4_ca93, 0xee78_da68_6236_4ddd),
    (0xcf43_bdbf_c75c_9296, 0x573d_1857_e903_fab5),
    (0xcf43_bdbf_c75c_9296, 0x89af_edb5_b772_0e76),
    (0xdb48_35a3_6444_9a45, 0x09eb_0a73_df63_b87d),
    (0xdb48_35a3_6444_9a45, 0xc10e_7d95_d826_6d2a),
    (0xdef5_ac33_afbb_2d73, 0x0ae2_3eda_8ad2_7070),
    (0xe2bf_b468_0f41_ceec, 0x3c62_430c_3db4_2328),
    (0xea2e_adde_5509_0b27, 0x3711_fdad_4565_38a1),
    (0xecfe_2f83_17bd_a619, 0xeb07_3fab_cb49_e7b3),
    (0xf2b4_1c69_14a3_9f9f, 0xe6bc_7adb_e2d3_542b),
    (0xf607_be37_ee4f_ba77, 0x8b24_403f_3770_8a44),
    (0xfe66_0f2d_6d57_de76, 0xb0e2_93b1_b8fa_5a77),
    (0xfee7_90e8_6903_ba4b, 0x35b8_05a0_42cf_5b81),
    (0xff2a_fa5e_9a46_0ff0, 0x3084_ebdc_38f9_b9ec),
];

const _: () = {
    let mut at = 1;
    while at < PC_INLINE_PAIRS.len() {
        let (before, pair) = (PC_INLINE_PAIRS[at - 1], PC_INLINE_PAIRS[at]);
        assert!(before.0 < pair.0 || before.0 == pair.0 && before.1 < pair.1);
        at += 1;
    }
};

pub(super) fn is_inline_pair(mesh: u64, pixel: u64) -> bool {
    PC_INLINE_PAIRS.binary_search(&(mesh, pixel)).is_ok()
}
