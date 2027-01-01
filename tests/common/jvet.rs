//! Unsupported JVET cases must fail with the expected feature diagnostic.
//! Every other stream is checked against the published output.
pub fn unsupported_feature(name: &str) -> Option<&'static str> {
    match name {
        "ACT_A_3" | "ACT_B_3" => Some("sps_act_enabled_flag"),
        "ILRPL_A_2" | "OLS_B_5" | "OLS_C_5" | "OPI_B_3" | "VPS_C_2" => {
            Some("inter-layer reference pictures")
        }
        "RPR_A_4" | "RPR_B_3" | "RPR_C_3" | "RPR_D_1" | "SPATSCAL444_A_2" | "SPATSCAL_A_3"
        | "VPS_A_3" | "VPS_B_1" => Some("reference picture resampling"),
        _ => None,
    }
}
