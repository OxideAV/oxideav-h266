//! Additional JVET corpora are optional siblings of the primary directory.
use std::path::Path;

/// Visit each (bitstream, output list, selection) once. Some streams
/// exercise multiple operating points with separate output lists.
pub fn additional(parent: &Path, verify: &mut impl FnMut(&Path, &str, &str, Option<usize>)) {
    let deep = parent.join("streams-high-bitdepth");
    if deep.is_dir() {
        for name in [
            "12b400P12_A_2",
            "12b420Ivvc1_A_2",
            "12b420P12_A_2",
            "12b422P12_A_2",
            "12b444SPrlscp_A_2",
            "16b400P16_A_3",
            "16b420P16_A_2",
            "16b422P16_A_2",
            "16b444SPprrc_A_2",
        ] {
            verify(&deep, name, name, None);
        }
    }
    let revised = parent.join("streams-under-test");
    if revised.is_dir() {
        for name in [
            "ILRPL_A_Huawei_3",
            "OLS_A_Tencent_6",
            "OLS_B_Tencent_6",
            "OLS_C_Tencent_6",
            "OPI_B_Nokia_4",
            "SPATSCAL444_A_Qualcomm_3",
            "SPATSCAL_A_Qualcomm_4",
            "VPS_A_INTEL_4",
            "VPS_B_ERICSSON_2",
            "VPS_C_ERICSSON_3",
        ] {
            verify(&revised, name, name, None);
        }
    }
    let multi = parent.join("streams-multilayer");
    if multi.is_dir() {
        for name in [
            "OLSMultiProfile_A_NHK_2",
            "PPSScalWin_A_NHK_2",
            "PPSScalWin_B_NHK_2",
            "PPSScalWin_C_NHK_2",
        ] {
            verify(&multi, name, name, None);
        }
        for (name, suffix, idx) in [
            ("ILRPL_B_InterDigital_1", "_ols0", 0),
            ("ILRPL_B_InterDigital_1", "_ols1", 1),
            ("OLSMultiProfile_B_NHK_2", "0", 0),
            ("OLSMultiProfile_B_NHK_2", "1", 1),
            ("OLSMultiProfile_C_NHK_2", "1", 1),
            ("OLSMultiProfile_C_NHK_2", "2", 2),
        ] {
            verify(&multi, name, &format!("{name}{suffix}"), Some(idx));
        }
    }
}
