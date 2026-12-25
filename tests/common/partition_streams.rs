//! Hand-written parameter sets and slice headers for picture
//! partitioning layouts (subpictures, tiles, rectangular slices) —
//! shared by the partition-layout tests and the `slice-headers` bench
//! mode. Every coding tool is off, the CTB is 32x32, 4:2:0, 8 bit;
//! only the §7.3.2.4 subpicture block and the §7.3.2.5 partition block
//! vary.

#![allow(dead_code)]

use oxideav_h266::encoder::{BitWriter, insert_emulation_prevention, nal_header_bytes};
use oxideav_h266::nal::NalUnitType;

/// CTB size every layout here uses (`sps_log2_ctu_size_minus5 = 0`).
pub const CTB: u32 = 32;

/// `Ceil( Log2( v ) )`.
pub fn ceil_log2(v: u32) -> u32 {
    if v <= 1 {
        0
    } else {
        32 - (v - 1).leading_zeros()
    }
}

/// One subpicture rectangle in CTBs.
#[derive(Clone, Copy, Debug)]
pub struct Subpic {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// §7.3.2.4 subpicture block content.
#[derive(Clone, Debug)]
pub enum Subpics {
    /// `sps_subpic_info_present_flag = 0`.
    None,
    /// Explicit rectangles (`sps_subpic_same_size_flag = 0`). The
    /// first rectangle's position and the last one's size are not in
    /// the syntax (inferred), exactly as the standard has it.
    Explicit(Vec<Subpic>),
    /// `sps_subpic_same_size_flag = 1`: `count` subpictures of
    /// `w x h` CTBs in raster order.
    SameSize { count: u32, w: u32, h: u32 },
}

impl Subpics {
    pub fn count(&self) -> u32 {
        match self {
            Subpics::None => 1,
            Subpics::Explicit(v) => v.len() as u32,
            Subpics::SameSize { count, .. } => *count,
        }
    }
}

/// `sps_subpic_id_len_minus1 + 1` used for a subpicture count.
pub fn subpic_id_bits(count: u32) -> u32 {
    ceil_log2(count).max(1)
}

/// SPS RBSP for a `width x height` picture. `level_idc` adds a
/// `profile_tier_level()` (Main 10, main tier) with that
/// `general_level_idc`; `None` leaves the structure out.
pub fn sps_rbsp(width: u32, height: u32, level_idc: Option<u8>, subpics: &Subpics) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(0, 4); // sps_seq_parameter_set_id
    bw.write_bits(0, 4); // sps_video_parameter_set_id
    bw.write_bits(0, 3); // sps_max_sublayers_minus1
    bw.write_bits(1, 2); // sps_chroma_format_idc
    bw.write_bits(0, 2); // sps_log2_ctu_size_minus5 → 32
    bw.write_bit(level_idc.is_some() as u8); // sps_ptl_dpb_hrd_params_present_flag
    if let Some(level) = level_idc {
        bw.write_bits(1, 7); // general_profile_idc
        bw.write_bit(0); // general_tier_flag
        bw.write_bits(u32::from(level), 8); // general_level_idc
        bw.write_bit(1); // ptl_frame_only_constraint_flag
        bw.write_bit(0); // ptl_multilayer_enabled_flag
        bw.write_bit(0); // gci_present_flag
        while !bw.is_byte_aligned() {
            bw.write_bit(0);
        }
        bw.write_bits(0, 8); // ptl_num_sub_profiles
    }
    bw.write_bit(0); // sps_gdr_enabled_flag
    bw.write_bit(0); // sps_ref_pic_resampling_enabled_flag
    bw.write_ue(width);
    bw.write_ue(height);
    bw.write_bit(0); // sps_conformance_window_flag
    let w_ctbs = width.div_ceil(CTB);
    let h_ctbs = height.div_ceil(CTB);
    let (x_bits, y_bits) = (ceil_log2(w_ctbs), ceil_log2(h_ctbs));
    match subpics {
        Subpics::None => bw.write_bit(0),
        Subpics::Explicit(list) => {
            bw.write_bit(1); // sps_subpic_info_present_flag
            let n = list.len() as u32;
            bw.write_ue(n - 1); // sps_num_subpics_minus1
            if n > 1 {
                bw.write_bit(1); // sps_independent_subpics_flag
                bw.write_bit(0); // sps_subpic_same_size_flag
            }
            for (i, sp) in list.iter().enumerate() {
                let i = i as u32;
                if i > 0 && width > CTB {
                    bw.write_bits(sp.x, x_bits);
                }
                if i > 0 && height > CTB {
                    bw.write_bits(sp.y, y_bits);
                }
                if i < n - 1 && width > CTB {
                    bw.write_bits(sp.w - 1, x_bits);
                }
                if i < n - 1 && height > CTB {
                    bw.write_bits(sp.h - 1, y_bits);
                }
            }
            bw.write_ue(subpic_id_bits(n) - 1); // sps_subpic_id_len_minus1
            bw.write_bit(0); // sps_subpic_id_mapping_explicitly_signalled_flag
        }
        Subpics::SameSize { count, w, h } => {
            bw.write_bit(1); // sps_subpic_info_present_flag
            bw.write_ue(count - 1); // sps_num_subpics_minus1
            if *count > 1 {
                bw.write_bit(1); // sps_independent_subpics_flag
                bw.write_bit(1); // sps_subpic_same_size_flag
            }
            // Entry 0: only the size is in the syntax.
            if *count > 1 && width > CTB {
                bw.write_bits(w - 1, x_bits);
            }
            if *count > 1 && height > CTB {
                bw.write_bits(h - 1, y_bits);
            }
            bw.write_ue(subpic_id_bits(*count) - 1);
            bw.write_bit(0);
        }
    }
    bw.write_ue(0); // sps_bitdepth_minus8
    bw.write_bit(0); // sps_entropy_coding_sync_enabled_flag
    bw.write_bit(0); // sps_entry_point_offsets_present_flag
    bw.write_bits(4, 4); // sps_log2_max_pic_order_cnt_lsb_minus4 → 8 bits
    bw.write_bit(0); // sps_poc_msb_cycle_flag
    bw.write_bits(0, 2); // sps_num_extra_ph_bytes
    bw.write_bits(0, 2); // sps_num_extra_sh_bytes
    if level_idc.is_some() {
        bw.write_ue(0); // dpb_max_dec_pic_buffering_minus1
        bw.write_ue(0); // dpb_max_num_reorder_pics
        bw.write_ue(0); // dpb_max_latency_increase_plus1
    }
    bw.write_ue(0); // sps_log2_min_luma_coding_block_size_minus2
    bw.write_bit(0); // sps_partition_constraints_override_enabled_flag
    bw.write_ue(0); // sps_log2_diff_min_qt_min_cb_intra_slice_luma
    bw.write_ue(0); // sps_max_mtt_hierarchy_depth_intra_slice_luma
    bw.write_bit(0); // sps_qtbtt_dual_tree_intra_flag
    bw.write_ue(0); // sps_log2_diff_min_qt_min_cb_inter_slice
    bw.write_ue(0); // sps_max_mtt_hierarchy_depth_inter_slice
    // CtbSizeY is 32: no sps_max_luma_transform_size_64_flag.
    bw.write_bit(0); // sps_transform_skip_enabled_flag
    bw.write_bit(0); // sps_mts_enabled_flag
    bw.write_bit(0); // sps_lfnst_enabled_flag
    bw.write_bit(0); // sps_joint_cbcr_enabled_flag
    bw.write_bit(1); // sps_same_qp_table_for_chroma_flag
    bw.write_se(0); // sps_qp_table_start_minus26
    bw.write_ue(0); // sps_num_points_in_qp_table_minus1
    bw.write_ue(0); // sps_delta_qp_in_val_minus1
    bw.write_ue(1); // sps_delta_qp_diff_val
    bw.write_bit(0); // sps_sao_enabled_flag
    bw.write_bit(0); // sps_alf_enabled_flag
    bw.write_bit(0); // sps_lmcs_enabled_flag
    bw.write_bit(0); // sps_weighted_pred_flag
    bw.write_bit(0); // sps_weighted_bipred_flag
    bw.write_bit(0); // sps_long_term_ref_pics_flag
    bw.write_bit(0); // sps_idr_rpl_present_flag
    bw.write_bit(0); // sps_rpl1_same_as_rpl0_flag
    bw.write_ue(0); // sps_num_ref_pic_lists[0]
    bw.write_ue(0); // sps_num_ref_pic_lists[1]
    bw.write_bit(0); // sps_ref_wraparound_enabled_flag
    bw.write_bit(0); // sps_temporal_mvp_enabled_flag
    bw.write_bit(0); // sps_amvr_enabled_flag
    bw.write_bit(0); // sps_bdof_enabled_flag
    bw.write_bit(0); // sps_smvd_enabled_flag
    bw.write_bit(0); // sps_dmvr_enabled_flag
    bw.write_bit(0); // sps_mmvd_enabled_flag
    bw.write_ue(0); // sps_six_minus_max_num_merge_cand
    bw.write_bit(0); // sps_sbt_enabled_flag
    bw.write_bit(0); // sps_affine_enabled_flag
    bw.write_bit(0); // sps_bcw_enabled_flag
    bw.write_bit(0); // sps_ciip_enabled_flag
    bw.write_bit(0); // sps_gpm_enabled_flag
    bw.write_ue(0); // sps_log2_parallel_merge_level_minus2
    bw.write_bit(0); // sps_isp_enabled_flag
    bw.write_bit(0); // sps_mrl_enabled_flag
    bw.write_bit(0); // sps_mip_enabled_flag
    bw.write_bit(0); // sps_cclm_enabled_flag
    bw.write_bit(0); // sps_chroma_horizontal_collocated_flag
    bw.write_bit(0); // sps_chroma_vertical_collocated_flag
    bw.write_bit(0); // sps_palette_enabled_flag
    bw.write_bit(0); // sps_ibc_enabled_flag
    bw.write_bit(0); // sps_ladf_enabled_flag
    bw.write_bit(0); // sps_explicit_scaling_list_enabled_flag
    bw.write_bit(0); // sps_dep_quant_enabled_flag
    bw.write_bit(0); // sps_sign_data_hiding_enabled_flag
    bw.write_bit(0); // sps_virtual_boundaries_enabled_flag
    if level_idc.is_some() {
        bw.write_bit(0); // sps_timing_hrd_params_present_flag
    }
    bw.write_bit(0); // sps_field_seq_flag
    bw.write_bit(0); // sps_vui_parameters_present_flag
    bw.write_bit(0); // sps_extension_flag
    bw.rbsp_trailing_bits();
    bw.into_bytes()
}

/// §7.3.2.5 rectangular slice layout.
#[derive(Clone, Debug)]
pub enum Slices {
    /// `pps_single_slice_per_subpic_flag = 1`.
    PerSubpic,
    /// One slice per tile in tile raster order
    /// (`pps_tile_idx_delta_present_flag = 0`).
    PerTile,
    /// `count` one-tile slices whose first tile follows `deltas`
    /// (`pps_tile_idx_delta_val`, repeated cyclically) — the layout a
    /// stream uses to revisit tiles it already assigned.
    Deltas { count: u32, deltas: Vec<i32> },
}

/// PPS RBSP: uniform tiles of `tile_w x tile_h` CTBs over a
/// `width x height` picture, sliced per `slices`.
pub fn pps_rbsp(width: u32, height: u32, tile_w: u32, tile_h: u32, slices: &Slices) -> Vec<u8> {
    let w_ctbs = width.div_ceil(CTB);
    let h_ctbs = height.div_ceil(CTB);
    let cols = w_ctbs.div_ceil(tile_w);
    let rows = h_ctbs.div_ceil(tile_h);
    let mut bw = BitWriter::new();
    bw.write_bits(0, 6); // pps_pic_parameter_set_id
    bw.write_bits(0, 4); // pps_seq_parameter_set_id
    bw.write_bit(0); // pps_mixed_nalu_types_in_pic_flag
    bw.write_ue(width);
    bw.write_ue(height);
    bw.write_bit(0); // pps_conformance_window_flag
    bw.write_bit(0); // pps_scaling_window_explicit_signalling_flag
    bw.write_bit(0); // pps_output_flag_present_flag
    bw.write_bit(0); // pps_no_pic_partition_flag
    bw.write_bit(0); // pps_subpic_id_mapping_present_flag
    bw.write_bits(0, 2); // pps_log2_ctu_size_minus5
    bw.write_ue(0); // pps_num_exp_tile_columns_minus1
    bw.write_ue(0); // pps_num_exp_tile_rows_minus1
    bw.write_ue(tile_w - 1); // pps_tile_column_width_minus1[0]
    bw.write_ue(tile_h - 1); // pps_tile_row_height_minus1[0]
    let num_tiles = cols * rows;
    if num_tiles > 1 {
        bw.write_bit(0); // pps_loop_filter_across_tiles_enabled_flag
        bw.write_bit(1); // pps_rect_slice_flag
    }
    match slices {
        Slices::PerSubpic => bw.write_bit(1), // pps_single_slice_per_subpic_flag
        Slices::PerTile | Slices::Deltas { .. } => {
            bw.write_bit(0); // pps_single_slice_per_subpic_flag
            let (count, deltas): (u32, &[i32]) = match slices {
                Slices::Deltas { count, deltas } => (*count, deltas),
                _ => (num_tiles, &[]),
            };
            bw.write_ue(count - 1); // pps_num_slices_in_pic_minus1
            if count > 1 {
                bw.write_bit(!deltas.is_empty() as u8); // pps_tile_idx_delta_present_flag
            }
            let mut tile: i64 = 0;
            for i in 0..count - 1 {
                let tile_x = (tile as u32) % cols;
                let tile_y = (tile as u32) / cols;
                if tile_x != cols - 1 {
                    bw.write_ue(0); // pps_slice_width_in_tiles_minus1
                }
                if tile_y != rows - 1 && (!deltas.is_empty() || tile_x == 0) {
                    bw.write_ue(0); // pps_slice_height_in_tiles_minus1
                }
                let row_h = if tile_y == rows - 1 {
                    h_ctbs - tile_y * tile_h
                } else {
                    tile_h
                };
                if row_h > 1 {
                    bw.write_ue(0); // pps_num_exp_slices_in_tile
                }
                if deltas.is_empty() {
                    tile += 1;
                } else {
                    let d = deltas[i as usize % deltas.len()];
                    bw.write_se(d); // pps_tile_idx_delta_val
                    tile += i64::from(d);
                }
            }
        }
    }
    bw.write_bit(0); // pps_loop_filter_across_slices_enabled_flag
    bw.write_bit(0); // pps_cabac_init_present_flag
    bw.write_ue(0); // pps_num_ref_idx_default_active_minus1[0]
    bw.write_ue(0); // pps_num_ref_idx_default_active_minus1[1]
    bw.write_bit(0); // pps_rpl1_idx_present_flag
    bw.write_bit(0); // pps_weighted_pred_flag
    bw.write_bit(0); // pps_weighted_bipred_flag
    bw.write_bit(0); // pps_ref_wraparound_enabled_flag
    bw.write_se(0); // pps_init_qp_minus26
    bw.write_bit(0); // pps_cu_qp_delta_enabled_flag
    bw.write_bit(0); // pps_chroma_tool_offsets_present_flag
    bw.write_bit(0); // pps_deblocking_filter_control_present_flag
    bw.write_bit(0); // pps_rpl_info_in_ph_flag
    bw.write_bit(0); // pps_sao_info_in_ph_flag
    bw.write_bit(0); // pps_alf_info_in_ph_flag
    bw.write_bit(0); // pps_qp_delta_info_in_ph_flag
    bw.write_bit(0); // pps_picture_header_extension_present_flag
    bw.write_bit(0); // pps_slice_header_extension_present_flag
    bw.write_bit(0); // pps_extension_flag
    bw.rbsp_trailing_bits();
    bw.into_bytes()
}

/// IDR slice RBSP: the slice header for `(subpic_id, slice_address)`
/// followed by `data` as slice data. `with_ph` puts the picture header
/// (POC LSB `poc_lsb`) into the slice header. `subpic_id_bits` /
/// `address_bits` are the widths of `sh_subpic_id` /
/// `sh_slice_address` (0 = not in the syntax).
pub fn idr_slice_rbsp(
    with_ph: bool,
    poc_lsb: u32,
    subpic: Option<(u32, u32)>,
    address: (u32, u32),
    data: &[u8],
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bit(with_ph as u8); // sh_picture_header_in_slice_header_flag
    if with_ph {
        bw.write_bit(1); // ph_gdr_or_irap_pic_flag
        bw.write_bit(0); // ph_non_ref_pic_flag
        bw.write_bit(0); // ph_gdr_pic_flag
        bw.write_bit(0); // ph_inter_slice_allowed_flag
        bw.write_ue(0); // ph_pic_parameter_set_id
        bw.write_bits(poc_lsb & 0xFF, 8); // ph_pic_order_cnt_lsb
    }
    if let Some((id, bits)) = subpic {
        bw.write_bits(id, bits); // sh_subpic_id
    }
    if address.1 > 0 {
        bw.write_bits(address.0, address.1); // sh_slice_address
    }
    bw.write_bit(0); // sh_no_output_of_prior_pics_flag
    bw.write_se(0); // sh_qp_delta
    bw.byte_alignment();
    let mut out = bw.into_bytes();
    out.extend_from_slice(data);
    out
}

/// NAL unit (2-byte header + emulation-prevented payload) of an RBSP.
pub fn nal(nut: NalUnitType, rbsp: &[u8]) -> Vec<u8> {
    let mut out = nal_header_bytes(nut, 0, 1).to_vec();
    out.extend_from_slice(&insert_emulation_prevention(rbsp));
    out
}

/// Append a NAL unit with a 4-byte start code.
pub fn push_annex_b(out: &mut Vec<u8>, nut: NalUnitType, rbsp: &[u8]) {
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(&nal(nut, rbsp));
}

/// The layout of OxideAV/oxideav-h266#13: a 64x32 picture (two CTBs,
/// each a tile), `subpics` subpictures that each cover the whole
/// picture, `slices` one-tile slices alternating between the two
/// tiles. Returns `(sps, pps)` RBSPs.
pub fn tiny_picture_many_partitions(subpics: u32, slices: u32) -> (Vec<u8>, Vec<u8>) {
    let list = vec![
        Subpic {
            x: 0,
            y: 0,
            w: 2,
            h: 1,
        };
        subpics as usize
    ];
    let sps = sps_rbsp(64, 32, None, &Subpics::Explicit(list));
    let pps = pps_rbsp(
        64,
        32,
        1,
        1,
        &Slices::Deltas {
            count: slices,
            deltas: vec![1, -1],
        },
    );
    (sps, pps)
}

/// Annex-B stream of `pictures` IDR pictures over the
/// [`tiny_picture_many_partitions`] layout: two slices each (addresses
/// 0 and 1 of the last subpicture), the picture header in the first
/// slice header, two bytes of slice data per slice.
pub fn tiny_picture_stream(subpics: u32, slices: u32, pictures: u32) -> Vec<u8> {
    let (sps, pps) = tiny_picture_many_partitions(subpics, slices);
    let mut out = Vec::new();
    push_annex_b(&mut out, NalUnitType::SpsNut, &sps);
    push_annex_b(&mut out, NalUnitType::PpsNut, &pps);
    let id_bits = subpic_id_bits(subpics);
    let addr_bits = ceil_log2(slices);
    for p in 0..pictures {
        for s in 0..2u32 {
            let rbsp = idr_slice_rbsp(
                s == 0,
                p,
                Some((subpics - 1, id_bits)),
                (s, addr_bits),
                &[0x80, 0x00],
            );
            push_annex_b(&mut out, NalUnitType::IdrNLp, &rbsp);
        }
    }
    out
}

/// A conforming grid layout: `ctbs_w x ctbs_h` CTBs, every CTB a tile
/// and a slice, and one subpicture per CTB row. Returns
/// `(sps, pps)` RBSPs.
pub fn grid_layout(ctbs_w: u32, ctbs_h: u32, level_idc: Option<u8>) -> (Vec<u8>, Vec<u8>) {
    let (w, h) = (ctbs_w * CTB, ctbs_h * CTB);
    let sps = sps_rbsp(
        w,
        h,
        level_idc,
        &Subpics::SameSize {
            count: ctbs_h,
            w: ctbs_w,
            h: 1,
        },
    );
    let pps = pps_rbsp(w, h, 1, 1, &Slices::PerTile);
    (sps, pps)
}
