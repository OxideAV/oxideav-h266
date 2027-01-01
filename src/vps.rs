//! VVC Video Parameter Set parser (§7.3.2.3).
//!
//! Parsing includes the layer dependency graph, output layer sets
//! and profile-tier-level list. [`parse_vps_with_layers`] also consumes
//! the multilayer DPB parameters. HRD and extension data remain
//! unread. A single-layer bitstream with
//! `sps_video_parameter_set_id == 0` needs no VPS.

use oxideav_core::{Error, Result};

use crate::bitreader::BitReader;
use crate::ptl::{ProfileTierLevel, parse_profile_tier_level};

#[derive(Clone, Debug)]
pub struct VideoParameterSet {
    pub vps_video_parameter_set_id: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sublayers_minus1: u8,
    pub vps_default_ptl_dpb_hrd_max_tid_flag: bool,
    pub vps_all_independent_layers_flag: bool,
    /// `vps_layer_id[i]` for i in 0..=vps_max_layers_minus1.
    pub vps_layer_id: Vec<u8>,
    /// `vps_independent_layer_flag[i]` for i in 0..=vps_max_layers_minus1.
    /// Inferred to 1 when either `vps_max_layers_minus1 == 0` or
    /// `vps_all_independent_layers_flag == 1`.
    pub vps_independent_layer_flag: Vec<bool>,
    /// `vps_each_layer_is_an_ols_flag` (§7.4.3.3). Inferred to 1 when
    /// there is only one layer.
    pub vps_each_layer_is_an_ols_flag: bool,
    /// `vps_ols_mode_idc` (§7.4.3.3), when explicitly signalled.
    pub vps_ols_mode_idc: Option<u8>,
    pub vps_num_ptls_minus1: u8,
    /// Parsed PTL list; one entry per i in 0..=vps_num_ptls_minus1.
    pub profile_tier_levels: Vec<ProfileTierLevel>,
}

/// Parse a VPS NAL RBSP payload (i.e. the bytes after the 2-byte NAL header,
/// already stripped of emulation-prevention bytes).
///
/// See [`parse_vps_with_layers`] to also obtain the reference mappings.
pub fn parse_vps(rbsp: &[u8]) -> Result<VideoParameterSet> {
    Ok(parse(rbsp, false)?.0)
}

/// Reference and output layer mapping derived from a VPS. Values are
/// NAL layer IDs, which need not be consecutive.
#[derive(Debug, Clone)]
pub struct LayerSets {
    direct: std::collections::HashMap<u8, Vec<u8>>,
    output: Vec<Vec<u8>>,
    default_ols: usize,
    dpb: Vec<Option<crate::sps::DpbSublayer>>,
}

impl LayerSets {
    /// Direct reference layer IDs in `ilrp_idx` order.
    pub fn direct_refs(&self, layer: u8) -> Option<&[u8]> {
        self.direct.get(&layer).map(Vec::as_slice)
    }

    /// Output layer IDs for each OLS, indexed by `opi_ols_idx`.
    pub fn output_sets(&self) -> &[Vec<u8>] {
        &self.output
    }

    /// Buffering limits at the highest temporal sublayer for a multilayer
    /// OLS. Single-layer sets get these limits from their SPS.
    pub fn buffering(&self, idx: usize) -> Option<crate::sps::DpbSublayer> {
        self.dpb.get(idx).copied().flatten()
    }

    /// Default index when neither an external selection nor an OPI is present.
    pub fn default_ols(&self) -> usize {
        self.default_ols
    }
}

/// Parse the VPS and derive inter-layer prediction and output mappings.
pub fn parse_vps_with_layers(rbsp: &[u8]) -> Result<(VideoParameterSet, LayerSets)> {
    parse(rbsp, true)
}

fn parse(rbsp: &[u8], with_dpb: bool) -> Result<(VideoParameterSet, LayerSets)> {
    let mut br = BitReader::new(rbsp);
    let vps_video_parameter_set_id = br.u(4)? as u8;
    if vps_video_parameter_set_id == 0 {
        // §7.4.3.3: vps_video_parameter_set_id shall be > 0.
        return Err(Error::invalid(
            "h266 VPS: vps_video_parameter_set_id must be > 0 (§7.4.3.3)",
        ));
    }
    let vps_max_layers_minus1 = br.u(6)? as u8;
    let vps_max_sublayers_minus1 = br.u(3)? as u8;
    if vps_max_sublayers_minus1 > 6 {
        return Err(Error::invalid(
            "h266 VPS: vps_max_sublayers_minus1 must be <= 6",
        ));
    }
    let vps_default_ptl_dpb_hrd_max_tid_flag =
        if vps_max_layers_minus1 > 0 && vps_max_sublayers_minus1 > 0 {
            br.u1()? == 1
        } else {
            true
        };
    let vps_all_independent_layers_flag = if vps_max_layers_minus1 > 0 {
        br.u1()? == 1
    } else {
        true
    };
    let layer_count = (vps_max_layers_minus1 as usize) + 1;
    let mut vps_layer_id = Vec::with_capacity(layer_count);
    let mut vps_independent_layer_flag = Vec::with_capacity(layer_count);
    let mut direct = std::collections::HashMap::new();
    // Bit i represents layer ID i. Dependencies always refer backwards,
    // so the transitive closure is available as we read each row.
    let mut required = [0u64; 64];
    for i in 0..layer_count {
        let layer = br.u(6)? as u8;
        vps_layer_id.push(layer);
        let mut refs = Vec::new();
        let mut mask = 1u64 << layer;
        let indep = if i > 0 && !vps_all_independent_layers_flag {
            br.u1()? == 1
        } else {
            true
        };
        vps_independent_layer_flag.push(indep);
        if i > 0 && !vps_all_independent_layers_flag && !indep {
            let vps_max_tid_ref_present_flag = br.u1()? == 1;
            for &lower in &vps_layer_id[..i] {
                let vps_direct_ref_layer_flag = br.u1()? == 1;
                if vps_direct_ref_layer_flag {
                    refs.push(lower);
                    mask |= required[lower as usize];
                }
                if vps_max_tid_ref_present_flag && vps_direct_ref_layer_flag {
                    br.skip(3)?; // vps_max_tid_il_ref_pics_plus1
                }
            }
        }
        if direct.insert(layer, refs).is_some() {
            return Err(Error::invalid("h266 VPS: duplicate layer ID"));
        }
        required[layer as usize] = mask;
    }
    let vps_each_layer_is_an_ols_flag =
        layer_count == 1 || (vps_all_independent_layers_flag && br.u1()? == 1);
    let vps_ols_mode_idc = if vps_all_independent_layers_flag {
        None
    } else {
        Some(br.u(2)? as u8)
    };
    // For independent layers without the one-OLS-per-layer shortcut,
    // mode 2 is inferred and the output flags are still present.
    let mode = vps_ols_mode_idc.unwrap_or(if vps_each_layer_is_an_ols_flag { 0 } else { 2 });
    let output: Vec<Vec<u8>> = match mode {
        0 => vps_layer_id.iter().map(|&l| vec![l]).collect(),
        1 => (1..=layer_count)
            .map(|end| vps_layer_id[..end].to_vec())
            .collect(),
        2 => {
            let count = br.u(8)? as usize + 2;
            let mut output = vec![vec![vps_layer_id[0]]];
            for _ in 1..count {
                let mut set = Vec::new();
                for &layer in &vps_layer_id {
                    if br.u1()? == 1 {
                        set.push(layer);
                    }
                }
                output.push(set);
            }
            output
        }
        _ => return Err(Error::invalid("h266 VPS: reserved OLS mode")),
    };
    // Modes 0 and 1 include all layers up to the highest output layer.
    // In explicit sets, count the output layers plus their dependencies.
    let layer_count = |idx: usize| {
        if mode != 2 && !vps_each_layer_is_an_ols_flag {
            idx + 1
        } else {
            output[idx]
                .iter()
                .fold(0u64, |mask, &id| mask | required[id as usize])
                .count_ones() as usize
        }
    };
    let default_ols = (0..output.len())
        .max_by_key(|&idx| (layer_count(idx), output[idx].len(), std::cmp::Reverse(idx)))
        .unwrap_or(0);
    let multilayer: Vec<_> = (0..output.len())
        .filter(|&idx| layer_count(idx) > 1)
        .collect();
    // §7.3.2.3 — `vps_num_ptls_minus1` sits INSIDE the
    // `vps_max_layers_minus1 > 0` block; for a single-layer VPS the
    // §7.4.3.3 inference applies ("When not present, the value of
    // vps_num_ptls_minus1 is inferred to be equal to 0"). r387: the
    // parser used to read the u(8) unconditionally, desynchronising
    // every single-layer VPS by one byte (caught by a conforming
    // third-party decoder rejecting our emitted VPS).
    let vps_num_ptls_minus1 = if vps_max_layers_minus1 > 0 {
        br.u(8)? as u8
    } else {
        0
    };
    let num_ptls = (vps_num_ptls_minus1 as usize) + 1;
    let mut vps_pt_present_flag = Vec::with_capacity(num_ptls);
    let mut vps_ptl_max_tid = Vec::with_capacity(num_ptls);
    for i in 0..num_ptls {
        let pt_present = if i > 0 { br.u1()? == 1 } else { true };
        vps_pt_present_flag.push(pt_present);
        let max_tid = if !vps_default_ptl_dpb_hrd_max_tid_flag {
            br.u(3)? as u8
        } else {
            vps_max_sublayers_minus1
        };
        vps_ptl_max_tid.push(max_tid);
    }
    // vps_ptl_alignment_zero_bit(s) — pad to byte alignment.
    while !br.is_byte_aligned() {
        br.skip(1)?;
    }
    let mut profile_tier_levels = Vec::with_capacity(num_ptls);
    for i in 0..num_ptls {
        let ptl = parse_profile_tier_level(&mut br, vps_pt_present_flag[i], vps_ptl_max_tid[i])?;
        profile_tier_levels.push(ptl);
    }
    let mut dpb = vec![None; output.len()];
    if with_dpb && !vps_each_layer_is_an_ols_flag {
        if num_ptls > 1 && num_ptls != output.len() {
            br.skip(8 * output.len() as u32)?;
        }
        let minus_one = br.ue()? as usize;
        if minus_one >= multilayer.len() {
            return Err(Error::invalid("h266 VPS: too many DPB parameters"));
        }
        let per_tid = vps_max_sublayers_minus1 > 0 && br.u1()? == 1;
        let mut params = Vec::with_capacity(minus_one + 1);
        for _ in 0..=minus_one {
            let max_tid = if vps_default_ptl_dpb_hrd_max_tid_flag {
                vps_max_sublayers_minus1
            } else {
                br.u(3)? as u8
            };
            let limits = crate::sps::parse_dpb_parameters(&mut br, max_tid, per_tid)?;
            params.push(limits.sublayers.last().copied());
        }
        for (i, &idx) in multilayer.iter().enumerate() {
            br.ue()?; // width
            br.ue()?; // height
            br.skip(2)?; // chroma format
            br.ue()?; // bit depth minus 8
            let param = if params.len() == 1 {
                0
            } else if params.len() == multilayer.len() {
                i
            } else {
                br.ue()? as usize
            };
            dpb[idx] = *params
                .get(param)
                .ok_or_else(|| Error::invalid("h266 VPS: invalid DPB parameters index"))?;
        }
    }
    let sets = LayerSets {
        direct,
        output,
        default_ols,
        dpb,
    };
    Ok((
        VideoParameterSet {
            vps_video_parameter_set_id,
            vps_max_layers_minus1,
            vps_max_sublayers_minus1,
            vps_default_ptl_dpb_hrd_max_tid_flag,
            vps_all_independent_layers_flag,
            vps_layer_id,
            vps_independent_layer_flag,
            vps_each_layer_is_an_ols_flag,
            vps_ols_mode_idc,
            vps_num_ptls_minus1,
            profile_tier_levels,
        },
        sets,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Three nonconsecutive layer IDs. For dependent layers, the last
    // layer has one direct reference and one indirect reference.
    fn multilayer(mode: Option<u32>, masks: &[u32]) -> Vec<u8> {
        let mut w = crate::encoder::BitWriter::new();
        w.write_bits(1, 4);
        w.write_bits(2, 6);
        w.write_bits(0, 3);
        w.write_bit(mode.is_none() as u8);
        for (i, id) in [0, 30, 50].into_iter().enumerate() {
            w.write_bits(id, 6);
            if i > 0 && mode.is_some() {
                w.write_bit(0);
                w.write_bit(1);
                w.write_bits(1, i as u32);
                w.write_bits(1, 3);
            }
        }
        if let Some(idc) = mode {
            w.write_bits(idc, 2)
        } else {
            w.write_bit(0)
        }
        if !masks.is_empty() {
            w.write_bits(masks.len() as u32 - 1, 8);
            for &mask in masks {
                w.write_bits(mask, 3);
            }
        }
        w.write_bits(0, 8); // one PTL
        w.byte_align_zeros();
        w.write_bits(0x025ac000, 32);
        w.write_ue(0); // one set of buffering limits
        for v in [6, 4, 0] {
            w.write_ue(v);
        }
        for _ in 0..2 {
            w.write_ue(640);
            w.write_ue(480);
            w.write_bits(1, 2);
            w.write_ue(2);
        }
        w.write_bit(0);
        w.write_bit(0);
        w.rbsp_trailing_bits();
        w.into_bytes()
    }

    #[test]
    fn direct_dependencies_and_implicit_sets() {
        for mode in [0, 1] {
            let (_, sets) = parse_vps_with_layers(&multilayer(Some(mode), &[])).unwrap();
            assert_eq!(sets.direct_refs(50), Some(&[30][..]));
            assert_eq!(sets.direct_refs(30), Some(&[0][..]));
            assert_eq!(sets.direct_refs(1), None);
            assert_eq!(sets.default_ols(), 2);
            assert_eq!(
                sets.output_sets()[2],
                if mode == 0 { vec![50] } else { vec![0, 30, 50] }
            );
            assert!(sets.buffering(0).is_none());
            assert_eq!(sets.buffering(2).unwrap().max_num_reorder_pics, 4);
        }
    }

    #[test]
    fn explicit_sets_rank_dependencies_then_outputs_then_index() {
        let (_, sets) = parse_vps_with_layers(&multilayer(Some(2), &[0b001, 0b110])).unwrap();
        assert_eq!(sets.default_ols(), 1);
        // Both include the entire reference chain, the latter also
        // presents the middle layer.
        let (_, sets) = parse_vps_with_layers(&multilayer(Some(2), &[0b001, 0b011])).unwrap();
        assert_eq!(sets.default_ols(), 2);
        let (vps, sets) = parse_vps_with_layers(&multilayer(None, &[0b110, 0b011])).unwrap();
        assert!(vps.vps_all_independent_layers_flag);
        assert_eq!(vps.vps_ols_mode_idc, None);
        assert_eq!(sets.default_ols(), 1);
        assert_eq!(sets.output_sets()[1], vec![0, 30]);
        assert_eq!(sets.output_sets()[2], vec![30, 50]);
    }

    #[test]
    fn inspector_can_stop_before_multilayer_buffering_limits() {
        let mut bytes = multilayer(Some(0), &[]);
        bytes.truncate(bytes.len() - 6);
        assert!(parse_vps(&bytes).is_ok());
        assert!(parse_vps_with_layers(&bytes).is_err());
    }

    /// Hand-built minimal VPS RBSP: vps_id=1, single layer, single sublayer,
    /// single PTL with level_idc = 0x5A.
    ///
    /// Bit layout (§7.3.2.3, single-layer arm — note
    /// `vps_num_ptls_minus1` is NOT transmitted, it sits inside the
    /// `vps_max_layers_minus1 > 0` block and infers to 0):
    /// * byte 0: `0001` vps_id=1 + `0000` max_layers(hi)
    /// * byte 1: `00` max_layers(lo) + `000` max_sublayers +
    ///   `000` vps_layer_id[0](hi)
    /// * byte 2: `000` vps_layer_id[0](lo) + `00000`
    ///   vps_ptl_alignment_zero_bits
    /// * byte 3: `0000001` general_profile_idc=1 + `0` tier
    /// * byte 4: general_level_idc = 0x5A
    /// * byte 5: `1` frame_only + `0` multilayer + `0` gci_present +
    ///   `00000` gci_alignment_zero_bits
    /// * byte 6: ptl_num_sub_profiles = 0
    /// * byte 7: rbsp_stop_one_bit + padding
    #[test]
    fn minimal_vps_roundtrip() {
        let data = [0x10u8, 0x00, 0x00, 0x02, 0x5A, 0x80, 0x00, 0x80];
        let vps = parse_vps(&data).unwrap();
        assert_eq!(vps.vps_video_parameter_set_id, 1);
        assert_eq!(vps.vps_max_layers_minus1, 0);
        assert_eq!(vps.vps_max_sublayers_minus1, 0);
        assert_eq!(vps.vps_layer_id, vec![0]);
        assert_eq!(vps.vps_independent_layer_flag, vec![true]);
        assert_eq!(vps.vps_num_ptls_minus1, 0);
        assert_eq!(vps.profile_tier_levels.len(), 1);
        assert_eq!(vps.profile_tier_levels[0].general_profile_idc, 1);
        assert!(!vps.profile_tier_levels[0].general_tier_flag);
        assert_eq!(vps.profile_tier_levels[0].general_level_idc, 0x5A);
        assert!(vps.profile_tier_levels[0].ptl_frame_only_constraint_flag);
    }

    #[test]
    fn vps_id_zero_is_rejected() {
        // All zeros → vps_id = 0, which §7.4.3.3 forbids.
        let data = [0u8; 8];
        assert!(parse_vps(&data).is_err());
    }
}
