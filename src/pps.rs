//! VVC Picture Parameter Set parser (§7.3.2.5).
//!
//! Foundation scope: identifier + picture dimension fields, conformance
//! and scaling windows, the partition-gating flags. The tile/slice
//! layout sub-syntax (under `!pps_no_pic_partition_flag`) references
//! derived variables (`NumTilesInPic`, `SliceTopLeftTileIdx[]`, …) whose
//! population requires full SPS context; we refuse to walk it here and
//! surface an `Unsupported` error when the PPS signals per-picture
//! tiling. A single-tile / single-slice PPS is the common case for
//! conformance fixtures.

use oxideav_core::{Error, Result};

use crate::bitreader::BitReader;

/// Derived tile + slice partitioning layout (§6.5.1 + §7.3.2.5).
///
/// Populated when `pps_no_pic_partition_flag == 0`. The derived
/// quantities listed here are the minimum set the slice-header
/// parser consults to resolve `sh_slice_address` / `sh_num_tiles_in_slice_minus1`
/// emission and widths (§7.4.8). The full `CtbAddrInSlice[][]` matrix
/// — needed only by a CTU-level walker — is intentionally left out.
#[derive(Clone, Debug, Default)]
pub struct PicPartition {
    /// PPS-level CTU size. §7.4.3.5 requires this to equal the SPS's
    /// `sps_log2_ctu_size_minus5`.
    pub log2_ctu_size_minus5: u8,
    /// Raw `pps_tile_column_width_minus1[i]` values as transmitted (not
    /// expanded by the §6.5.1 uniform-replication).
    pub explicit_col_widths: Vec<u32>,
    pub explicit_row_heights: Vec<u32>,
    /// `ColWidthVal[i]` / `RowHeightVal[j]` after §6.5.1 expansion
    /// (`equations 14 / 15`). Each value is in CTB units.
    pub col_width_ctbs: Vec<u32>,
    pub row_height_ctbs: Vec<u32>,
    /// `NumTileColumns` + `NumTileRows` (§6.5.1). `num_tiles_in_pic`
    /// equals their product.
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub num_tiles_in_pic: u32,
    pub pps_loop_filter_across_tiles_enabled_flag: bool,
    /// `pps_num_slices_in_pic_minus1 + 1` when `pps_rect_slice_flag`
    /// and the explicit loop ran. Equals `num_subpics` when
    /// `pps_single_slice_per_subpic_flag == 1`.
    pub num_slices_in_pic: u32,
    /// `SliceTopLeftTileIdx[i]` for the non-single-slice rectangular
    /// layout. Length equals `num_slices_in_pic` when populated.
    pub slice_top_left_tile_idx: Vec<u32>,
    /// `NumSlicesInSubpic[i]` per §6.5.1. Indexed by subpic idx.
    pub num_slices_in_subpic: Vec<u32>,
    /// `pps_tile_idx_delta_present_flag`.
    pub tile_idx_delta_present_flag: bool,
    /// r418 — §6.5.1 eq. 21 fully derived at parse time, one entry per
    /// picture-level slice (explicit rectangular layout only; empty
    /// otherwise): `sliceWidthInTiles[i]` / `sliceHeightInTiles[i]`
    /// (1 / 1 for the sub-tile slices).
    pub slice_width_in_tiles: Vec<u32>,
    pub slice_height_in_tiles: Vec<u32>,
    /// r418 — `sliceHeightInCtus[i]`: for a slice covering one tile
    /// (or part of one), its height in CTU rows; for multi-tile
    /// slices the value is the covered tile-row sum (unused by the
    /// tile-scan derivation, which walks whole tiles then).
    pub slice_height_in_ctus: Vec<u32>,
    /// r418 — the CTU-row offset of the slice inside its tile (0 for
    /// whole-tile and multi-tile slices; the eq. 21 running `ctbY −
    /// TileRowBdVal[tileY]` for sub-tile slices).
    pub slice_ctb_row_offset_in_tile: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ConformanceWindow {
    pub left_offset: u32,
    pub right_offset: u32,
    pub top_offset: u32,
    pub bottom_offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct ScalingWindow {
    pub left_offset: i32,
    pub right_offset: i32,
    pub top_offset: i32,
    pub bottom_offset: i32,
}

/// PPS-carried subpicture-ID mapping block (§7.3.2.5, gated by
/// `pps_subpic_id_mapping_present_flag == 1`).
///
/// Semantics follow §7.4.3.5:
///
/// * `pps_num_subpics_minus1` is read **only** when
///   `pps_no_pic_partition_flag == 0`; otherwise it is inferred to 0.
/// * `pps_subpic_id_len_minus1` is constrained by §7.4.3.5 to equal
///   the active SPS's `sps_subpic_id_len_minus1`; the parser bounds it
///   to the `u(v)` field-width limit (`<= 15`).
/// * Each `pps_subpic_id[i]` is a u(v) of length
///   `pps_subpic_id_len_minus1 + 1` bits.
///
/// §7.4.3.5 also defines the eq. 75 derivation:
///
/// ```text
/// SubpicIdVal[i] = pps_subpic_id_mapping_present_flag
///                ? pps_subpic_id[i]
///                : sps_subpic_id[i]      (when sps_subpic_id_mapping_explicitly_signalled_flag == 1)
///                                        (else SubpicIdVal[i] = i)
/// ```
///
/// The cross-PS resolution (consulting the SPS, validating
/// uniqueness) is owned by a higher-level coordinator; this struct
/// carries the raw PPS-side payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PpsSubpicIdMapping {
    /// `pps_num_subpics_minus1`. Inferred to 0 when the field is
    /// skipped because `pps_no_pic_partition_flag == 1`.
    pub pps_num_subpics_minus1: u32,
    /// `pps_subpic_id_len_minus1`. Bounded to `<= 15` so the
    /// per-id `u(v)` width fits a `u32`.
    pub pps_subpic_id_len_minus1: u32,
    /// Per-subpicture IDs as transmitted. Length is
    /// `pps_num_subpics_minus1 + 1`.
    pub pps_subpic_id: Vec<u32>,
}

impl PpsSubpicIdMapping {
    /// `pps_subpic_id_len_minus1 + 1` — the §7.3.2.5 `u(v)` width
    /// used for each `pps_subpic_id[i]`.
    pub fn id_bit_width(&self) -> u32 {
        self.pps_subpic_id_len_minus1 + 1
    }
}

#[derive(Clone, Debug)]
pub struct PicParameterSet {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub pps_mixed_nalu_types_in_pic_flag: bool,
    pub pps_pic_width_in_luma_samples: u32,
    pub pps_pic_height_in_luma_samples: u32,
    pub conformance_window: Option<ConformanceWindow>,
    pub scaling_window: Option<ScalingWindow>,
    pub pps_output_flag_present_flag: bool,
    pub pps_no_pic_partition_flag: bool,
    pub pps_subpic_id_mapping_present_flag: bool,
    /// Parsed §7.3.2.5 `pps_subpic_id_mapping()` block. `Some` exactly
    /// when `pps_subpic_id_mapping_present_flag == 1`.
    pub subpic_id_mapping: Option<PpsSubpicIdMapping>,
    /// `pps_rect_slice_flag` — inferred to `true` when the partitioning
    /// block is skipped (§7.4.3.5 inference: defaults to 1 when not
    /// transmitted). `pps_no_pic_partition_flag == 1` also forces
    /// `NumTilesInPic = 1` / `pps_num_slices_in_pic_minus1 = 0`.
    pub pps_rect_slice_flag: bool,
    pub pps_single_slice_per_subpic_flag: bool,
    pub pps_loop_filter_across_slices_enabled_flag: bool,
    pub pps_cabac_init_present_flag: bool,
    pub pps_num_ref_idx_default_active_minus1: [u32; 2],
    pub pps_rpl1_idx_present_flag: bool,
    pub pps_weighted_pred_flag: bool,
    pub pps_weighted_bipred_flag: bool,
    pub pps_ref_wraparound_enabled_flag: bool,
    pub pps_pic_width_minus_wraparound_offset: u32,
    pub pps_init_qp_minus26: i32,
    pub pps_cu_qp_delta_enabled_flag: bool,
    pub pps_chroma_tool_offsets_present_flag: bool,
    pub pps_cb_qp_offset: i32,
    pub pps_cr_qp_offset: i32,
    pub pps_joint_cbcr_qp_offset_present_flag: bool,
    pub pps_joint_cbcr_qp_offset_value: i32,
    pub pps_slice_chroma_qp_offsets_present_flag: bool,
    pub pps_cu_chroma_qp_offset_list_enabled_flag: bool,
    /// §7.3.2.5 `pps_cb_qp_offset_list[i]` (§7.4.3.5). One entry per
    /// `i ∈ [0, pps_chroma_qp_offset_list_len_minus1]`; the §8.7.1
    /// `CuQpOffsetCb` term selects entry `cu_chroma_qp_offset_idx`.
    /// Empty when `pps_cu_chroma_qp_offset_list_enabled_flag == 0`.
    pub pps_cb_qp_offset_list: Vec<i32>,
    /// §7.3.2.5 `pps_cr_qp_offset_list[i]` — the `CuQpOffsetCr` source.
    pub pps_cr_qp_offset_list: Vec<i32>,
    /// §7.3.2.5 `pps_joint_cbcr_qp_offset_list[i]` — the `CuQpOffsetCbCr`
    /// source. Present only when `pps_joint_cbcr_qp_offset_present_flag`;
    /// empty otherwise.
    pub pps_joint_cbcr_qp_offset_list: Vec<i32>,
    pub pps_deblocking_filter_control_present_flag: bool,
    pub pps_deblocking_filter_override_enabled_flag: bool,
    pub pps_deblocking_filter_disabled_flag: bool,
    /// r434 — PPS-level deblocking β / tC offsets (§7.4.3.5). These are
    /// the §7.4.8 inheritance source for slices that do not carry their
    /// own deblocking parameters. 0 when not transmitted.
    pub pps_luma_beta_offset_div2: i32,
    pub pps_luma_tc_offset_div2: i32,
    pub pps_cb_beta_offset_div2: i32,
    pub pps_cb_tc_offset_div2: i32,
    pub pps_cr_beta_offset_div2: i32,
    pub pps_cr_tc_offset_div2: i32,
    pub pps_dbf_info_in_ph_flag: bool,
    /// Present only when `pps_no_pic_partition_flag == 0`; inferred to
    /// `false` otherwise (§7.4.3.5: every absent `pps_*_info_in_ph_flag`
    /// infers to 0 — the corresponding information then lives in the
    /// slice header, not the PH).
    pub pps_rpl_info_in_ph_flag: bool,
    pub pps_sao_info_in_ph_flag: bool,
    pub pps_alf_info_in_ph_flag: bool,
    pub pps_wp_info_in_ph_flag: bool,
    pub pps_qp_delta_info_in_ph_flag: bool,
    pub pps_picture_header_extension_present_flag: bool,
    pub pps_slice_header_extension_present_flag: bool,
    pub pps_extension_flag: bool,
    /// Derived partition layout. `None` when
    /// `pps_no_pic_partition_flag == 1` (single tile, single slice).
    pub partition: Option<PicPartition>,
}

/// Parse a PPS NAL RBSP payload (the bytes after the 2-byte NAL header,
/// already stripped of emulation-prevention bytes).
pub fn parse_pps(rbsp: &[u8]) -> Result<PicParameterSet> {
    let mut br = BitReader::new(rbsp);
    let pps_pic_parameter_set_id = br.u(6)? as u8;
    let pps_seq_parameter_set_id = br.u(4)? as u8;
    let pps_mixed_nalu_types_in_pic_flag = br.u1()? == 1;
    let pps_pic_width_in_luma_samples = br.ue()?;
    let pps_pic_height_in_luma_samples = br.ue()?;
    if pps_pic_width_in_luma_samples == 0
        || pps_pic_height_in_luma_samples == 0
        || pps_pic_width_in_luma_samples > 16384
        || pps_pic_height_in_luma_samples > 16384
    {
        return Err(Error::invalid(format!(
            "h266 PPS: implausible picture size {pps_pic_width_in_luma_samples}x{pps_pic_height_in_luma_samples}"
        )));
    }
    let pps_conformance_window_flag = br.u1()? == 1;
    let conformance_window = if pps_conformance_window_flag {
        Some(ConformanceWindow {
            left_offset: br.ue()?,
            right_offset: br.ue()?,
            top_offset: br.ue()?,
            bottom_offset: br.ue()?,
        })
    } else {
        None
    };
    let pps_scaling_window_explicit_signalling_flag = br.u1()? == 1;
    let scaling_window = if pps_scaling_window_explicit_signalling_flag {
        Some(ScalingWindow {
            left_offset: br.se()?,
            right_offset: br.se()?,
            top_offset: br.se()?,
            bottom_offset: br.se()?,
        })
    } else {
        None
    };
    let pps_output_flag_present_flag = br.u1()? == 1;
    let pps_no_pic_partition_flag = br.u1()? == 1;
    let pps_subpic_id_mapping_present_flag = br.u1()? == 1;
    let subpic_id_mapping = if pps_subpic_id_mapping_present_flag {
        Some(parse_pps_subpic_id_mapping(
            &mut br,
            pps_no_pic_partition_flag,
        )?)
    } else {
        None
    };

    // Partition-block state. `pps_rect_slice_flag` and
    // `pps_single_slice_per_subpic_flag` default to "1" when the block
    // is skipped (§7.4.3.5). When the block is emitted, both are
    // overwritten by the signalled values.
    let mut pps_rect_slice_flag = true;
    let mut pps_single_slice_per_subpic_flag = true;
    let mut pps_loop_filter_across_slices_enabled_flag = false;
    let mut partition: Option<PicPartition> = None;

    if !pps_no_pic_partition_flag {
        // §7.3.2.5 partition block. We need PicWidthInCtbsY /
        // PicHeightInCtbsY to bound the uniform-replication loops and
        // the sh_slice_address width.
        let log2_ctu_size_minus5 = br.u(2)? as u8;
        let ctb_log2 = log2_ctu_size_minus5 as u32 + 5;
        let ctb_size = 1u32 << ctb_log2;
        let pic_width_ctbs = (pps_pic_width_in_luma_samples + ctb_size - 1) / ctb_size;
        let pic_height_ctbs = (pps_pic_height_in_luma_samples + ctb_size - 1) / ctb_size;
        if pic_width_ctbs == 0 || pic_height_ctbs == 0 {
            return Err(Error::invalid(
                "h266 PPS: partition block with zero CTB-count picture dimensions",
            ));
        }

        let num_exp_tile_columns_minus1 = br.ue()?;
        let num_exp_tile_rows_minus1 = br.ue()?;
        if num_exp_tile_columns_minus1 >= pic_width_ctbs
            || num_exp_tile_rows_minus1 >= pic_height_ctbs
        {
            return Err(Error::invalid(format!(
                "h266 PPS: num_exp_tile_columns/rows out of range ({num_exp_tile_columns_minus1}, {num_exp_tile_rows_minus1})"
            )));
        }

        let mut explicit_col_widths: Vec<u32> =
            Vec::with_capacity(num_exp_tile_columns_minus1 as usize + 1);
        for _ in 0..=num_exp_tile_columns_minus1 {
            let w = br.ue()?;
            if w >= pic_width_ctbs {
                return Err(Error::invalid(format!(
                    "h266 PPS: pps_tile_column_width_minus1 out of range ({w})"
                )));
            }
            explicit_col_widths.push(w + 1);
        }
        let mut explicit_row_heights: Vec<u32> =
            Vec::with_capacity(num_exp_tile_rows_minus1 as usize + 1);
        for _ in 0..=num_exp_tile_rows_minus1 {
            let h = br.ue()?;
            if h >= pic_height_ctbs {
                return Err(Error::invalid(format!(
                    "h266 PPS: pps_tile_row_height_minus1 out of range ({h})"
                )));
            }
            explicit_row_heights.push(h + 1);
        }

        // §6.5.1 equations 14 / 15: repeat the last explicit width /
        // height until the picture is covered.
        let col_width_ctbs = derive_tile_sizes(&explicit_col_widths, pic_width_ctbs);
        let row_height_ctbs = derive_tile_sizes(&explicit_row_heights, pic_height_ctbs);
        let num_tile_columns = col_width_ctbs.len() as u32;
        let num_tile_rows = row_height_ctbs.len() as u32;
        let num_tiles_in_pic = num_tile_columns.saturating_mul(num_tile_rows);

        let mut pps_loop_filter_across_tiles_enabled_flag = false;
        if num_tiles_in_pic > 1 {
            pps_loop_filter_across_tiles_enabled_flag = br.u1()? == 1;
            pps_rect_slice_flag = br.u1()? == 1;
        }
        let mut pps_tile_idx_delta_present_flag = false;
        let mut slice_top_left_tile_idx: Vec<u32> = Vec::new();
        let mut slice_width_in_tiles: Vec<u32> = Vec::new();
        let mut slice_height_in_tiles: Vec<u32> = Vec::new();
        let mut slice_height_in_ctus: Vec<u32> = Vec::new();
        let mut slice_ctb_row_offset_in_tile: Vec<u32> = Vec::new();
        let mut num_slices_in_pic: u32 = 1;

        if pps_rect_slice_flag {
            pps_single_slice_per_subpic_flag = br.u1()? == 1;
        }
        if pps_rect_slice_flag && !pps_single_slice_per_subpic_flag {
            let pps_num_slices_in_pic_minus1 = br.ue()?;
            // §6.3.1: a rectangular slice holds whole tiles or whole
            // CTU rows of one tile, and the slices partition the
            // picture — so there are at most as many as there are CTU
            // rows of tiles (NumTileColumns * PicHeightInCtbsY),
            // whatever the level. The level's own limit
            // (MaxSlicesPerAu, §7.4.3.5) needs the SPS and is checked
            // when the pair is activated
            // ([`crate::tile_scan::TileScan::derive`]).
            let max_slices = u64::from(num_tile_columns) * u64::from(pic_height_ctbs);
            if u64::from(pps_num_slices_in_pic_minus1) >= max_slices {
                return Err(Error::invalid(format!(
                    "h266 PPS: pps_num_slices_in_pic_minus1 ({pps_num_slices_in_pic_minus1}) does \
                     not fit {num_tile_columns} tile columns of {pic_height_ctbs} CTU rows"
                )));
            }
            num_slices_in_pic = pps_num_slices_in_pic_minus1 + 1;
            // CTUs the slices parsed so far cover. The slices
            // partition the picture (§6.3.1), so the sum can never
            // pass PicSizeInCtbsY and ends on it.
            let pic_size_in_ctbs = u64::from(pic_width_ctbs) * u64::from(pic_height_ctbs);
            let mut covered_ctbs: u64 = 0;
            let col_bd: Vec<u32> = std::iter::once(0)
                .chain(col_width_ctbs.iter().scan(0u32, |acc, w| {
                    *acc += w;
                    Some(*acc)
                }))
                .collect();
            if num_slices_in_pic > 1 {
                pps_tile_idx_delta_present_flag = br.u1()? == 1;
            }
            // r418 — the §7.3.2.5 slice loop interleaves with the
            // §6.5.1 eq. 21 derivation: a 1x1-tile slice whose tile
            // splits into multiple slices consumes NumSlicesInTile
            // picture-level slice indices from ONE syntax iteration
            // (`i += NumSlicesInTile − 1`), and the tile-idx-delta
            // read keys on the POST-advance index. The pre-r418
            // parser skipped that advance, misaligning every later
            // field on such PPSes. Per-slice geometry
            // (sliceWidth/HeightInTiles, sliceHeightInCtus, the
            // sub-tile CTU-row offset) is derived here so the
            // §6.5.1 `CtbAddrInSlice` replay in
            // [`crate::tile_scan::TileScan`] needs no re-parse.
            let mut tile_idx: i64 = 0;
            slice_top_left_tile_idx.reserve(num_slices_in_pic as usize);
            let num_tile_cols_i = num_tile_columns as i64;
            let mut prev_height_minus1: u32 = 0;
            let mut i: u32 = 0;
            while i < num_slices_in_pic {
                if tile_idx < 0 || tile_idx >= num_tiles_in_pic as i64 {
                    return Err(Error::invalid(format!(
                        "h266 PPS: slice tile idx {tile_idx} out of range"
                    )));
                }
                let tile_x = (tile_idx % num_tile_cols_i) as u32;
                let tile_y = (tile_idx / num_tile_cols_i) as u32;
                let last_slice = i == pps_num_slices_in_pic_minus1;
                let last_col = tile_x == num_tile_columns - 1;
                let last_row = tile_y == num_tile_rows - 1;
                let (slice_w, slice_h) = if last_slice {
                    // eq. 21 — the last slice covers the remaining
                    // tile rectangle.
                    (num_tile_columns - tile_x, num_tile_rows - tile_y)
                } else {
                    // §7.4.3.5 — pps_slice_width_in_tiles_minus1 is in
                    // 0..=NumTileColumns − 1 and
                    // pps_slice_height_in_tiles_minus1 in
                    // 0..=NumTileRows − 1: checked as read, before any
                    // sum can leave the u32 range.
                    let w = if !last_col {
                        let v = br.ue()?;
                        if v >= num_tile_columns {
                            return Err(Error::invalid(format!(
                                "h266 PPS: pps_slice_width_in_tiles_minus1 out of range ({v})"
                            )));
                        }
                        v + 1
                    } else {
                        1
                    };
                    // §7.4.3.5 — absent height infers 0 on the last
                    // tile row, else inherits the previous slice's
                    // value.
                    let h = if !last_row && (pps_tile_idx_delta_present_flag || tile_x == 0) {
                        let v = br.ue()?;
                        if v >= num_tile_rows {
                            return Err(Error::invalid(format!(
                                "h266 PPS: pps_slice_height_in_tiles_minus1 out of range ({v})"
                            )));
                        }
                        prev_height_minus1 = v;
                        v + 1
                    } else if last_row {
                        1
                    } else {
                        prev_height_minus1 + 1
                    };
                    (w, h)
                };
                if tile_x + slice_w > num_tile_columns || tile_y + slice_h > num_tile_rows {
                    return Err(Error::invalid(
                        "h266 PPS: slice tile rectangle exceeds the tile grid",
                    ));
                }
                if slice_w == 1 && slice_h == 1 && row_height_ctbs[tile_y as usize] > 1 {
                    // eq. 21 — the tile may split into CTU-row slices.
                    // Explicit heights are only in the syntax for
                    // non-last slices; the last slice's count infers 0
                    // (one slice covering the whole tile).
                    let row_h = row_height_ctbs[tile_y as usize];
                    let num_exp = if last_slice { 0 } else { br.ue()? };
                    if num_exp > row_h {
                        return Err(Error::invalid(format!(
                            "h266 PPS: pps_num_exp_slices_in_tile out of range ({num_exp})"
                        )));
                    }
                    let mut heights: Vec<u32> = Vec::new();
                    if num_exp == 0 {
                        heights.push(row_h);
                    } else {
                        let mut remaining = row_h as i64;
                        for _ in 0..num_exp {
                            // pps_exp_slice_height_in_ctus_minus1 is
                            // in 0..=RowHeightVal − 1.
                            let v = br.ue()?;
                            if v >= row_h {
                                return Err(Error::invalid(format!(
                                    "h266 PPS: pps_exp_slice_height_in_ctus_minus1 out of range ({v})"
                                )));
                            }
                            let h = v + 1;
                            heights.push(h);
                            remaining -= h as i64;
                        }
                        if remaining < 0 {
                            return Err(Error::invalid(
                                "h266 PPS: explicit slice heights exceed the tile",
                            ));
                        }
                        let uniform = *heights.last().unwrap() as i64;
                        while remaining >= uniform {
                            heights.push(uniform as u32);
                            remaining -= uniform;
                        }
                        if remaining > 0 {
                            heights.push(remaining as u32);
                        }
                    }
                    let num_in_tile = heights.len() as u32;
                    if i + num_in_tile > num_slices_in_pic {
                        return Err(Error::invalid(
                            "h266 PPS: NumSlicesInTile overruns pps_num_slices_in_pic",
                        ));
                    }
                    let mut row_off = 0u32;
                    for h in &heights {
                        slice_top_left_tile_idx.push(tile_idx as u32);
                        slice_width_in_tiles.push(1);
                        slice_height_in_tiles.push(1);
                        slice_height_in_ctus.push(*h);
                        slice_ctb_row_offset_in_tile.push(row_off);
                        row_off += h;
                    }
                    prev_height_minus1 = 0;
                    i += num_in_tile;
                    covered_ctbs += u64::from(col_width_ctbs[tile_x as usize]) * u64::from(row_h);
                } else {
                    slice_top_left_tile_idx.push(tile_idx as u32);
                    slice_width_in_tiles.push(slice_w);
                    slice_height_in_tiles.push(slice_h);
                    // Covered CTU-row sum (whole tiles).
                    let h_ctus: u32 = (tile_y..tile_y + slice_h)
                        .map(|ty| row_height_ctbs[ty as usize])
                        .sum();
                    slice_height_in_ctus.push(h_ctus);
                    slice_ctb_row_offset_in_tile.push(0);
                    i += 1;
                    let w_ctus = col_bd[(tile_x + slice_w) as usize] - col_bd[tile_x as usize];
                    covered_ctbs += u64::from(w_ctus) * u64::from(h_ctus);
                }
                if covered_ctbs > pic_size_in_ctbs {
                    return Err(Error::invalid(format!(
                        "h266 PPS: the first {i} slices cover {covered_ctbs} CTUs of a picture \
                         of {pic_size_in_ctbs} (slices overlap)"
                    )));
                }
                // Tile-index advance — keyed on the POST-advance slice
                // index per the syntax loop.
                if i < num_slices_in_pic {
                    if pps_tile_idx_delta_present_flag {
                        let delta = br.se()?;
                        if delta == 0 {
                            return Err(Error::invalid(
                                "h266 PPS: pps_tile_idx_delta_val must be non-zero",
                            ));
                        }
                        tile_idx += delta as i64;
                    } else {
                        tile_idx += slice_w as i64;
                        if tile_idx % num_tile_cols_i == 0 {
                            tile_idx += (slice_h as i64 - 1) * num_tile_cols_i;
                        }
                    }
                }
            }
            if covered_ctbs != pic_size_in_ctbs {
                return Err(Error::invalid(format!(
                    "h266 PPS: the {num_slices_in_pic} slices cover {covered_ctbs} of \
                     {pic_size_in_ctbs} CTUs"
                )));
            }
        }
        if !pps_rect_slice_flag || pps_single_slice_per_subpic_flag || num_slices_in_pic > 1 {
            pps_loop_filter_across_slices_enabled_flag = br.u1()? == 1;
        }

        // NumSlicesInSubpic[]: §6.5.1 equation 23. When the SPS has no
        // subpic info, there is exactly one subpic and every slice is
        // mapped to it. Full subpic-aware derivation lives in a future
        // increment.
        let num_slices_in_subpic = if pps_single_slice_per_subpic_flag {
            // Each subpic has exactly one slice.
            vec![1u32]
        } else {
            vec![num_slices_in_pic]
        };

        partition = Some(PicPartition {
            log2_ctu_size_minus5,
            explicit_col_widths,
            explicit_row_heights,
            col_width_ctbs,
            row_height_ctbs,
            num_tile_columns,
            num_tile_rows,
            num_tiles_in_pic,
            pps_loop_filter_across_tiles_enabled_flag,
            num_slices_in_pic,
            slice_top_left_tile_idx,
            num_slices_in_subpic,
            tile_idx_delta_present_flag: pps_tile_idx_delta_present_flag,
            slice_width_in_tiles,
            slice_height_in_tiles,
            slice_height_in_ctus,
            slice_ctb_row_offset_in_tile,
        });
    }

    let pps_cabac_init_present_flag = br.u1()? == 1;
    let pps_num_ref_idx_default_active_minus1 = [br.ue()?, br.ue()?];
    let pps_rpl1_idx_present_flag = br.u1()? == 1;
    let pps_weighted_pred_flag = br.u1()? == 1;
    let pps_weighted_bipred_flag = br.u1()? == 1;
    let pps_ref_wraparound_enabled_flag = br.u1()? == 1;
    let pps_pic_width_minus_wraparound_offset = if pps_ref_wraparound_enabled_flag {
        br.ue()?
    } else {
        0
    };
    let pps_init_qp_minus26 = br.se()?;
    let pps_cu_qp_delta_enabled_flag = br.u1()? == 1;
    let pps_chroma_tool_offsets_present_flag = br.u1()? == 1;
    let mut pps_cb_qp_offset: i32 = 0;
    let mut pps_cr_qp_offset: i32 = 0;
    let mut pps_joint_cbcr_qp_offset_present_flag = false;
    let mut pps_joint_cbcr_qp_offset_value: i32 = 0;
    let mut pps_slice_chroma_qp_offsets_present_flag = false;
    let mut pps_cu_chroma_qp_offset_list_enabled_flag = false;
    let mut pps_cb_qp_offset_list: Vec<i32> = Vec::new();
    let mut pps_cr_qp_offset_list: Vec<i32> = Vec::new();
    let mut pps_joint_cbcr_qp_offset_list: Vec<i32> = Vec::new();
    if pps_chroma_tool_offsets_present_flag {
        pps_cb_qp_offset = br.se()?;
        pps_cr_qp_offset = br.se()?;
        pps_joint_cbcr_qp_offset_present_flag = br.u1()? == 1;
        if pps_joint_cbcr_qp_offset_present_flag {
            pps_joint_cbcr_qp_offset_value = br.se()?;
        }
        pps_slice_chroma_qp_offsets_present_flag = br.u1()? == 1;
        pps_cu_chroma_qp_offset_list_enabled_flag = br.u1()? == 1;
        if pps_cu_chroma_qp_offset_list_enabled_flag {
            let len_minus1 = br.ue()?;
            // §7.4.3.5: pps_chroma_qp_offset_list_len_minus1 ∈ [0, 5].
            if len_minus1 > 5 {
                return Err(Error::invalid(format!(
                    "h266 PPS: pps_chroma_qp_offset_list_len_minus1 out of range ({len_minus1})"
                )));
            }
            for _ in 0..=len_minus1 {
                pps_cb_qp_offset_list.push(br.se()?); // pps_cb_qp_offset_list[i]
                pps_cr_qp_offset_list.push(br.se()?); // pps_cr_qp_offset_list[i]
                if pps_joint_cbcr_qp_offset_present_flag {
                    // pps_joint_cbcr_qp_offset_list[i]
                    pps_joint_cbcr_qp_offset_list.push(br.se()?);
                }
            }
        }
    }
    let pps_deblocking_filter_control_present_flag = br.u1()? == 1;
    let mut pps_deblocking_filter_override_enabled_flag = false;
    let mut pps_deblocking_filter_disabled_flag = false;
    // §7.4.3.5: "When not present, the value of pps_dbf_info_in_ph_flag
    // is inferred to be equal to 0" — deblocking info then lives in the
    // slice header, NOT the PH. (r387 fix: this used to infer to 1,
    // desynchronising every emitted / parsed PH + SH against conforming
    // implementations whenever pps_no_pic_partition_flag == 1.)
    let mut pps_dbf_info_in_ph_flag = false;
    let mut pps_luma_beta_offset_div2 = 0i32;
    let mut pps_luma_tc_offset_div2 = 0i32;
    let mut pps_cb_beta_offset_div2 = 0i32;
    let mut pps_cb_tc_offset_div2 = 0i32;
    let mut pps_cr_beta_offset_div2 = 0i32;
    let mut pps_cr_tc_offset_div2 = 0i32;
    if pps_deblocking_filter_control_present_flag {
        pps_deblocking_filter_override_enabled_flag = br.u1()? == 1;
        pps_deblocking_filter_disabled_flag = br.u1()? == 1;
        // §7.3.2.5: pps_dbf_info_in_ph_flag is transmitted only when
        // `!pps_no_pic_partition_flag && pps_deblocking_filter_override_enabled_flag`.
        if !pps_no_pic_partition_flag && pps_deblocking_filter_override_enabled_flag {
            pps_dbf_info_in_ph_flag = br.u1()? == 1;
        }
        if !pps_deblocking_filter_disabled_flag {
            pps_luma_beta_offset_div2 = br.se()?;
            pps_luma_tc_offset_div2 = br.se()?;
            if pps_chroma_tool_offsets_present_flag {
                pps_cb_beta_offset_div2 = br.se()?;
                pps_cb_tc_offset_div2 = br.se()?;
                pps_cr_beta_offset_div2 = br.se()?;
                pps_cr_tc_offset_div2 = br.se()?;
            } else {
                // §7.4.3.5 — chroma offsets inherit the luma pair when
                // pps_chroma_tool_offsets_present_flag == 0.
                pps_cb_beta_offset_div2 = pps_luma_beta_offset_div2;
                pps_cb_tc_offset_div2 = pps_luma_tc_offset_div2;
                pps_cr_beta_offset_div2 = pps_luma_beta_offset_div2;
                pps_cr_tc_offset_div2 = pps_luma_tc_offset_div2;
            }
        }
    }

    // `if (!pps_no_pic_partition_flag)` block: the five in_ph_flag
    // members are either signalled or inferred. §7.4.3.5 infers every
    // absent `pps_*_info_in_ph_flag` to **0** — with
    // `pps_no_pic_partition_flag == 1` the RPL / SAO / ALF / WP /
    // QP-delta information all lives in the slice header. (r387 fix:
    // these used to infer to 1, moving the whole block into the PH
    // against the spec.)
    let mut pps_rpl_info_in_ph_flag = false;
    let mut pps_sao_info_in_ph_flag = false;
    let mut pps_alf_info_in_ph_flag = false;
    let mut pps_wp_info_in_ph_flag = false;
    let mut pps_qp_delta_info_in_ph_flag = false;
    if !pps_no_pic_partition_flag {
        pps_rpl_info_in_ph_flag = br.u1()? == 1;
        pps_sao_info_in_ph_flag = br.u1()? == 1;
        pps_alf_info_in_ph_flag = br.u1()? == 1;
        if (pps_weighted_pred_flag || pps_weighted_bipred_flag) && pps_rpl_info_in_ph_flag {
            pps_wp_info_in_ph_flag = br.u1()? == 1;
        }
        pps_qp_delta_info_in_ph_flag = br.u1()? == 1;
    }

    let pps_picture_header_extension_present_flag = br.u1()? == 1;
    let pps_slice_header_extension_present_flag = br.u1()? == 1;
    let pps_extension_flag = br.u1()? == 1;
    if pps_extension_flag {
        // Consume the extension-data bits until the stop bit (§7.3.2.5).
        while br.has_more_rbsp_data() {
            br.u1()?;
        }
    }

    Ok(PicParameterSet {
        pps_pic_parameter_set_id,
        pps_seq_parameter_set_id,
        pps_mixed_nalu_types_in_pic_flag,
        pps_pic_width_in_luma_samples,
        pps_pic_height_in_luma_samples,
        conformance_window,
        scaling_window,
        pps_output_flag_present_flag,
        pps_no_pic_partition_flag,
        pps_subpic_id_mapping_present_flag,
        subpic_id_mapping,
        pps_rect_slice_flag,
        pps_single_slice_per_subpic_flag,
        pps_loop_filter_across_slices_enabled_flag,
        pps_cabac_init_present_flag,
        pps_num_ref_idx_default_active_minus1,
        pps_rpl1_idx_present_flag,
        pps_weighted_pred_flag,
        pps_weighted_bipred_flag,
        pps_ref_wraparound_enabled_flag,
        pps_pic_width_minus_wraparound_offset,
        pps_init_qp_minus26,
        pps_cu_qp_delta_enabled_flag,
        pps_chroma_tool_offsets_present_flag,
        pps_cb_qp_offset,
        pps_cr_qp_offset,
        pps_joint_cbcr_qp_offset_present_flag,
        pps_joint_cbcr_qp_offset_value,
        pps_slice_chroma_qp_offsets_present_flag,
        pps_cu_chroma_qp_offset_list_enabled_flag,
        pps_cb_qp_offset_list,
        pps_cr_qp_offset_list,
        pps_joint_cbcr_qp_offset_list,
        pps_deblocking_filter_control_present_flag,
        pps_deblocking_filter_override_enabled_flag,
        pps_deblocking_filter_disabled_flag,
        pps_luma_beta_offset_div2,
        pps_luma_tc_offset_div2,
        pps_cb_beta_offset_div2,
        pps_cb_tc_offset_div2,
        pps_cr_beta_offset_div2,
        pps_cr_tc_offset_div2,
        pps_dbf_info_in_ph_flag,
        pps_rpl_info_in_ph_flag,
        pps_sao_info_in_ph_flag,
        pps_alf_info_in_ph_flag,
        pps_wp_info_in_ph_flag,
        pps_qp_delta_info_in_ph_flag,
        pps_picture_header_extension_present_flag,
        pps_slice_header_extension_present_flag,
        pps_extension_flag,
        partition,
    })
}

/// §7.3.2.5 `pps_subpic_id_mapping()` body parser, called only when
/// the outer `pps_subpic_id_mapping_present_flag == 1`.
///
/// Inference rules (§7.4.3.5):
///
/// * `pps_num_subpics_minus1` is signalled iff
///   `pps_no_pic_partition_flag == 0`; otherwise it is inferred to 0.
/// * `pps_subpic_id_len_minus1` is read directly; §7.4.3.5 constrains
///   it to equal the active SPS's `sps_subpic_id_len_minus1`. The
///   bound here only enforces the `u(v)` field-width sanity limit
///   (`<= 15`); cross-PS validation is left to the coordinator that
///   actually owns both parameter sets.
/// * `pps_subpic_id[i]` is a `u(pps_subpic_id_len_minus1 + 1)` field
///   read for each `i` in `0..=pps_num_subpics_minus1`.
fn parse_pps_subpic_id_mapping(
    br: &mut BitReader<'_>,
    pps_no_pic_partition_flag: bool,
) -> Result<PpsSubpicIdMapping> {
    // §7.4.3.5: `pps_num_subpics_minus1` is only present in the
    // bitstream when there is more than the implicit single subpicture
    // partition; otherwise it is inferred to 0.
    let pps_num_subpics_minus1 = if !pps_no_pic_partition_flag {
        let v = br.ue()?;
        // §7.4.3.5: equal to sps_num_subpics_minus1 (checked against
        // the picture's CTU count in the SPS). Here only the count of
        // distinct `pps_subpic_id` values of the widest ID (16 bits)
        // bounds it; every ID takes bits, so the data length bounds
        // the loop below.
        if v > 65535 {
            return Err(Error::invalid(format!(
                "h266 PPS: pps_num_subpics_minus1 out of range ({v})"
            )));
        }
        v
    } else {
        0
    };
    let pps_subpic_id_len_minus1 = br.ue()?;
    if pps_subpic_id_len_minus1 > 15 {
        return Err(Error::invalid(format!(
            "h266 PPS: pps_subpic_id_len_minus1 out of range ({pps_subpic_id_len_minus1})"
        )));
    }
    let id_bit_width = pps_subpic_id_len_minus1 + 1;
    let mut pps_subpic_id: Vec<u32> =
        Vec::with_capacity((pps_num_subpics_minus1 as usize + 1).min(1024));
    for _ in 0..=pps_num_subpics_minus1 {
        pps_subpic_id.push(br.u(id_bit_width)?);
    }
    Ok(PpsSubpicIdMapping {
        pps_num_subpics_minus1,
        pps_subpic_id_len_minus1,
        pps_subpic_id,
    })
}

/// Derive `ColWidthVal[]` / `RowHeightVal[]` per §6.5.1 equations 14 /
/// 15 by repeating the last explicit size until the remaining CTBs
/// are covered, then trimming the tail.
fn derive_tile_sizes(explicit: &[u32], pic_dim_in_ctbs: u32) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::with_capacity(explicit.len() + 1);
    let mut remaining = pic_dim_in_ctbs;
    for &size in explicit {
        if size == 0 || size > remaining {
            out.push(remaining);
            return out;
        }
        out.push(size);
        remaining -= size;
    }
    let last = *explicit.last().unwrap_or(&1);
    if last > 0 {
        while remaining >= last {
            out.push(last);
            remaining -= last;
        }
    }
    if remaining > 0 {
        out.push(remaining);
    }
    out
}

/// Test-only minimal single-slice PPS constructor shared by
/// cross-module unit tests.
#[cfg(test)]
pub(crate) fn test_minimal_pps(pic_w: u32, pic_h: u32) -> PicParameterSet {
    PicParameterSet {
        pps_pic_parameter_set_id: 0,
        pps_seq_parameter_set_id: 0,
        pps_mixed_nalu_types_in_pic_flag: false,
        pps_pic_width_in_luma_samples: pic_w,
        pps_pic_height_in_luma_samples: pic_h,
        conformance_window: None,
        scaling_window: None,
        pps_output_flag_present_flag: false,
        pps_no_pic_partition_flag: true,
        pps_subpic_id_mapping_present_flag: false,
        subpic_id_mapping: None,
        pps_rect_slice_flag: true,
        pps_single_slice_per_subpic_flag: true,
        pps_loop_filter_across_slices_enabled_flag: false,
        pps_cabac_init_present_flag: false,
        pps_num_ref_idx_default_active_minus1: [0, 0],
        pps_rpl1_idx_present_flag: false,
        pps_weighted_pred_flag: false,
        pps_weighted_bipred_flag: false,
        pps_ref_wraparound_enabled_flag: false,
        pps_pic_width_minus_wraparound_offset: 0,
        pps_init_qp_minus26: 0,
        pps_cu_qp_delta_enabled_flag: false,
        pps_chroma_tool_offsets_present_flag: false,
        pps_cb_qp_offset: 0,
        pps_cr_qp_offset: 0,
        pps_joint_cbcr_qp_offset_present_flag: false,
        pps_joint_cbcr_qp_offset_value: 0,
        pps_slice_chroma_qp_offsets_present_flag: false,
        pps_cu_chroma_qp_offset_list_enabled_flag: false,
        pps_cb_qp_offset_list: Vec::new(),
        pps_cr_qp_offset_list: Vec::new(),
        pps_joint_cbcr_qp_offset_list: Vec::new(),
        pps_deblocking_filter_control_present_flag: false,
        pps_deblocking_filter_override_enabled_flag: false,
        pps_deblocking_filter_disabled_flag: false,
        pps_luma_beta_offset_div2: 0,
        pps_luma_tc_offset_div2: 0,
        pps_cb_beta_offset_div2: 0,
        pps_cb_tc_offset_div2: 0,
        pps_cr_beta_offset_div2: 0,
        pps_cr_tc_offset_div2: 0,
        pps_dbf_info_in_ph_flag: false,
        pps_rpl_info_in_ph_flag: true,
        pps_sao_info_in_ph_flag: true,
        pps_alf_info_in_ph_flag: true,
        pps_wp_info_in_ph_flag: true,
        pps_qp_delta_info_in_ph_flag: false,
        pps_picture_header_extension_present_flag: false,
        pps_slice_header_extension_present_flag: false,
        pps_extension_flag: false,
        partition: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u(bits: &mut Vec<u8>, v: u64, n: u32) {
        for i in (0..n).rev() {
            bits.push(((v >> i) & 1) as u8);
        }
    }

    fn pack_bits(bits: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((bits.len() + 7) / 8);
        let mut cur = 0u8;
        for (i, &bit) in bits.iter().enumerate() {
            cur |= bit << (7 - (i % 8));
            if i % 8 == 7 {
                out.push(cur);
                cur = 0;
            }
        }
        if !bits.len().is_multiple_of(8) {
            out.push(cur);
        }
        out
    }

    fn push_ue(bits: &mut Vec<u8>, value: u32) {
        let code_num = value as u64 + 1;
        let mut zeros: u32 = 0;
        while (1u64 << (zeros + 1)) <= code_num {
            zeros += 1;
        }
        for _ in 0..zeros {
            bits.push(0);
        }
        push_u(bits, code_num, zeros + 1);
    }

    fn push_se(bits: &mut Vec<u8>, value: i32) {
        let code = if value <= 0 {
            (-(value as i64) * 2) as u32
        } else {
            (value as i64 * 2 - 1) as u32
        };
        push_ue(bits, code);
    }

    /// r418 — §7.3.2.5 / §6.5.1 eq. 21: a rectangular-slice PPS where
    /// one tile splits into multiple CTU-row slices. The syntax loop
    /// must advance `i += NumSlicesInTile − 1` after the explicit
    /// heights (the pre-r418 parser did not, misaligning every later
    /// field), the uniform-replication must fill the tile, and the
    /// per-slice geometry arrays must come out per PICTURE-level
    /// slice. Layout: 256x1024 luma, CTB 128 → 2x8 CTBs; one tile
    /// column (width 2), two tile rows (4 + 4 CTBs). Slice 0 = tile
    /// row 0 (whole tile, 1x1 tiles with exp count 0); slices 1..4 =
    /// tile row 1 split as 1 + 1 + 2 CTU rows (one explicit height,
    /// uniform-replicated once, remainder 2).
    #[test]
    fn pps_rect_slices_in_tile_advance_and_geometry() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 256); // width
        push_ue(&mut bits, 1024); // height
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 0, 1); // no_pic_partition = 0 → partition block
        push_u(&mut bits, 0, 1); // subpic_id_mapping_present
        // ---- partition block ----
        push_u(&mut bits, 2, 2); // pps_log2_ctu_size_minus5 = 2 → 128
        push_ue(&mut bits, 0); // num_exp_tile_columns_minus1 = 0
        push_ue(&mut bits, 0); // num_exp_tile_rows_minus1 = 0
        push_ue(&mut bits, 1); // tile_column_width_minus1[0] = 1 → 2 CTBs
        push_ue(&mut bits, 3); // tile_row_height_minus1[0] = 3 → 4 CTBs
        // 1x2 tiles → NumTilesInPic = 2 > 1:
        push_u(&mut bits, 0, 1); // loop_filter_across_tiles
        push_u(&mut bits, 1, 1); // rect_slice_flag = 1
        push_u(&mut bits, 0, 1); // single_slice_per_subpic = 0
        push_ue(&mut bits, 3); // num_slices_in_pic_minus1 = 3 → 4 slices
        push_u(&mut bits, 0, 1); // tile_idx_delta_present = 0
        // Syntax slice 0 (tile 0, 1x1 covering a 4-CTB-tall tile):
        // width absent (last col), height read (tile_x == 0):
        push_ue(&mut bits, 0); // slice_height_in_tiles_minus1 = 0
        push_ue(&mut bits, 0); // num_exp_slices_in_tile = 0 → whole tile
        // Syntax slice 1 (tile 1, the LAST tile row → height absent,
        // inferred 0):
        push_ue(&mut bits, 2); // num_exp_slices_in_tile = 2
        push_ue(&mut bits, 0); // exp_slice_height_minus1[0] = 0 → 1 CTU row
        push_ue(&mut bits, 1); // exp_slice_height_minus1[1] = 1 → 2 CTU rows
        // eq. 21: explicit [1, 2], remainder 1 → heights [1, 2, 1] →
        // NumSlicesInTile = 3; i advances past picture-level indices
        // 1..3 → loop ends.
        // ---- partition block done ----
        push_u(&mut bits, 0, 1); // loop_filter_across_slices
        push_u(&mut bits, 0, 1); // cabac_init_present
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[0]
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[1]
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0); // init_qp_minus26
        push_u(&mut bits, 0, 1); // cu_qp_delta_enabled
        push_u(&mut bits, 0, 1); // chroma_tool_offsets_present
        push_u(&mut bits, 0, 1); // deblocking_filter_control_present
        push_u(&mut bits, 0, 1); // rpl_info_in_ph
        push_u(&mut bits, 0, 1); // sao_info_in_ph
        push_u(&mut bits, 0, 1); // alf_info_in_ph
        push_u(&mut bits, 0, 1); // qp_delta_info_in_ph
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        let part = pps.partition.as_ref().unwrap();
        assert_eq!(part.num_tile_columns, 1);
        assert_eq!(part.num_tile_rows, 2);
        assert_eq!(part.num_slices_in_pic, 4);
        assert_eq!(part.slice_top_left_tile_idx, vec![0, 1, 1, 1]);
        assert_eq!(part.slice_width_in_tiles, vec![1, 1, 1, 1]);
        assert_eq!(part.slice_height_in_tiles, vec![1, 1, 1, 1]);
        // Slice 0 covers its whole 4-row tile; the split tile yields
        // 1 + 2 + 1 CTU rows at offsets 0 / 1 / 3.
        assert_eq!(part.slice_height_in_ctus, vec![4, 1, 2, 1]);
        assert_eq!(part.slice_ctb_row_offset_in_tile, vec![0, 0, 1, 3]);
        // The tail fields after the partition block parsed in
        // alignment (the r418 i-advance fix): init_qp survives.
        assert_eq!(pps.pps_init_qp_minus26, 0);
        assert!(!pps.pps_cu_qp_delta_enabled_flag);
    }

    /// Minimal single-slice 320x240 PPS (no partitioning, no subpic map).
    #[test]
    fn minimal_pps_roundtrip() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 320);
        push_ue(&mut bits, 240);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 1, 1); // no_pic_partition = 1 (foundation path)
        push_u(&mut bits, 0, 1); // subpic_id_mapping_present = 0
        // Cabac + ref-idx defaults + rpl1 flag.
        push_u(&mut bits, 0, 1); // cabac_init_present
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[0]
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[1]
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0); // init_qp_minus26
        push_u(&mut bits, 0, 1); // cu_qp_delta_enabled
        push_u(&mut bits, 0, 1); // chroma_tool_offsets_present
        push_u(&mut bits, 0, 1); // deblocking_filter_control_present
        // partition block skipped. Extension-flag tail.
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        assert_eq!(pps.pps_pic_parameter_set_id, 0);
        assert_eq!(pps.pps_seq_parameter_set_id, 0);
        assert_eq!(pps.pps_pic_width_in_luma_samples, 320);
        assert_eq!(pps.pps_pic_height_in_luma_samples, 240);
        assert!(pps.pps_no_pic_partition_flag);
        assert!(!pps.pps_subpic_id_mapping_present_flag);
        // §7.4.3.5 — the info_in_ph flags infer to FALSE when the
        // partition block was skipped (the information lives in the
        // slice header, not the PH).
        assert!(!pps.pps_rpl_info_in_ph_flag);
        assert!(!pps.pps_sao_info_in_ph_flag);
        assert!(!pps.pps_alf_info_in_ph_flag);
        assert!(!pps.pps_qp_delta_info_in_ph_flag);
        assert!(!pps.pps_dbf_info_in_ph_flag);
        assert_eq!(pps.pps_init_qp_minus26, 0);
    }

    /// §7.3.2.5 chroma-tool-offsets block with the CU chroma-QP-offset
    /// list enabled: the parser must retain `pps_cb_qp_offset_list[]` /
    /// `pps_cr_qp_offset_list[]` / `pps_joint_cbcr_qp_offset_list[]` for
    /// the §8.7.1 `CuQpOffsetC?` derivation, not just walk past them.
    #[test]
    fn pps_retains_cu_chroma_qp_offset_list() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 320);
        push_ue(&mut bits, 240);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 1, 1); // no_pic_partition = 1
        push_u(&mut bits, 0, 1); // subpic_id_mapping_present = 0
        push_u(&mut bits, 0, 1); // cabac_init_present
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[0]
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[1]
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0); // init_qp_minus26
        push_u(&mut bits, 0, 1); // cu_qp_delta_enabled
        push_u(&mut bits, 1, 1); // chroma_tool_offsets_present = 1
        push_se(&mut bits, 2); // pps_cb_qp_offset = 2
        push_se(&mut bits, -1); // pps_cr_qp_offset = -1
        push_u(&mut bits, 1, 1); // pps_joint_cbcr_qp_offset_present = 1
        push_se(&mut bits, 3); // pps_joint_cbcr_qp_offset_value = 3
        push_u(&mut bits, 0, 1); // pps_slice_chroma_qp_offsets_present = 0
        push_u(&mut bits, 1, 1); // pps_cu_chroma_qp_offset_list_enabled = 1
        push_ue(&mut bits, 1); // list_len_minus1 = 1 → 2 entries
        push_se(&mut bits, 4); // pps_cb_qp_offset_list[0]
        push_se(&mut bits, -2); // pps_cr_qp_offset_list[0]
        push_se(&mut bits, 6); // pps_joint_cbcr_qp_offset_list[0]
        push_se(&mut bits, -5); // pps_cb_qp_offset_list[1]
        push_se(&mut bits, 1); // pps_cr_qp_offset_list[1]
        push_se(&mut bits, 0); // pps_joint_cbcr_qp_offset_list[1]
        push_u(&mut bits, 0, 1); // deblocking_filter_control_present
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        assert_eq!(pps.pps_cb_qp_offset, 2);
        assert_eq!(pps.pps_cr_qp_offset, -1);
        assert!(pps.pps_joint_cbcr_qp_offset_present_flag);
        assert_eq!(pps.pps_joint_cbcr_qp_offset_value, 3);
        assert!(pps.pps_cu_chroma_qp_offset_list_enabled_flag);
        assert_eq!(pps.pps_cb_qp_offset_list, vec![4, -5]);
        assert_eq!(pps.pps_cr_qp_offset_list, vec![-2, 1]);
        assert_eq!(pps.pps_joint_cbcr_qp_offset_list, vec![6, 0]);
    }

    /// 256x128 picture (2 tile cols x 1 tile row of 128x128 CTBs),
    /// single-slice-per-subpic inferred. Exercises the partition block
    /// under `pps_no_pic_partition_flag = 0` without requiring a subpic
    /// layout.
    #[test]
    fn partitioned_pps_two_tile_cols_single_slice() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 256);
        push_ue(&mut bits, 128);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 0, 1); // no_pic_partition = 0
        push_u(&mut bits, 0, 1); // subpic_id_mapping_present = 0
        // --- Partition block ---
        // CtbSize = 128 (log2_ctu_size_minus5 = 2).
        // PicWidthInCtbsY = ceil(256/128) = 2.
        // PicHeightInCtbsY = ceil(128/128) = 1.
        push_u(&mut bits, 2, 2); // pps_log2_ctu_size_minus5
        push_ue(&mut bits, 1); // pps_num_exp_tile_columns_minus1 = 1 → 2 exp widths
        push_ue(&mut bits, 0); // pps_num_exp_tile_rows_minus1 = 0 → 1 exp height
        push_ue(&mut bits, 0); // pps_tile_column_width_minus1[0] = 0 → width 1
        push_ue(&mut bits, 0); // pps_tile_column_width_minus1[1] = 0 → width 1
        push_ue(&mut bits, 0); // pps_tile_row_height_minus1[0] = 0 → height 1
        // NumTileColumns = 2, NumTileRows = 1 → NumTilesInPic = 2.
        // (NumTilesInPic > 1) branch:
        push_u(&mut bits, 1, 1); // pps_loop_filter_across_tiles_enabled_flag
        push_u(&mut bits, 1, 1); // pps_rect_slice_flag
        // (pps_rect_slice_flag) branch:
        push_u(&mut bits, 1, 1); // pps_single_slice_per_subpic_flag = 1
        // !pps_rect_slice_flag || pps_single_slice_per_subpic || num_slices>0 → loop_filter_across_slices:
        push_u(&mut bits, 0, 1); // pps_loop_filter_across_slices_enabled_flag
        // --- End partition block ---
        push_u(&mut bits, 0, 1); // cabac_init_present
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[0]
        push_ue(&mut bits, 0); // num_ref_idx_default_active_minus1[1]
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0); // init_qp_minus26
        push_u(&mut bits, 0, 1); // cu_qp_delta_enabled
        push_u(&mut bits, 0, 1); // chroma_tool_offsets_present
        push_u(&mut bits, 0, 1); // deblocking_filter_control_present
        // Now the (!pps_no_pic_partition_flag) block: five in_ph_flag.
        push_u(&mut bits, 1, 1); // pps_rpl_info_in_ph_flag
        push_u(&mut bits, 1, 1); // pps_sao_info_in_ph_flag
        push_u(&mut bits, 1, 1); // pps_alf_info_in_ph_flag
        // wp_info_in_ph not emitted because weighted_pred/bipred = 0.
        push_u(&mut bits, 1, 1); // pps_qp_delta_info_in_ph_flag
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        assert!(!pps.pps_no_pic_partition_flag);
        let p = pps.partition.as_ref().unwrap();
        assert_eq!(p.num_tile_columns, 2);
        assert_eq!(p.num_tile_rows, 1);
        assert_eq!(p.num_tiles_in_pic, 2);
        assert_eq!(p.col_width_ctbs, vec![1, 1]);
        assert_eq!(p.row_height_ctbs, vec![1]);
        assert!(pps.pps_rect_slice_flag);
        assert!(pps.pps_single_slice_per_subpic_flag);
        assert!(pps.pps_rpl_info_in_ph_flag);
        assert!(pps.pps_sao_info_in_ph_flag);
        assert!(pps.pps_alf_info_in_ph_flag);
        assert!(pps.pps_qp_delta_info_in_ph_flag);
    }

    #[test]
    fn derive_tile_sizes_repeats_last_and_rounds_tail() {
        // Picture 5 CTBs wide, explicit widths [1, 2]. Expected:
        //   [1, 2, 2 (repeated uniform)], remaining 0 → [1, 2, 2].
        let v = derive_tile_sizes(&[1, 2], 5);
        assert_eq!(v, vec![1, 2, 2]);
        // Picture 7 CTBs, explicit [1, 2] → uniform = 2, repeats → [1, 2, 2, 2].
        let v = derive_tile_sizes(&[1, 2], 7);
        assert_eq!(v, vec![1, 2, 2, 2]);
        // Tail that doesn't fit a full uniform: [2, 3], pic = 8 → [2, 3, 3].
        let v = derive_tile_sizes(&[2, 3], 8);
        assert_eq!(v, vec![2, 3, 3]);
    }

    /// §7.3.2.5 `pps_subpic_id_mapping()` with
    /// `pps_no_pic_partition_flag == 1`:
    /// `pps_num_subpics_minus1` is **not** read (§7.4.3.5 infers 0), so
    /// exactly one `pps_subpic_id[0]` follows the length field.
    #[test]
    fn pps_subpic_id_mapping_no_partition_infers_num_subpics_zero() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 320);
        push_ue(&mut bits, 240);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 1, 1); // no_pic_partition = 1
        push_u(&mut bits, 1, 1); // subpic_id_mapping_present = 1
        // pps_num_subpics_minus1 NOT read — inferred to 0.
        push_ue(&mut bits, 7); // pps_subpic_id_len_minus1 = 7 → u(8)
        push_u(&mut bits, 0xA5, 8); // pps_subpic_id[0]
        // Trailing tail (CABAC init etc).
        push_u(&mut bits, 0, 1); // cabac_init_present
        push_ue(&mut bits, 0);
        push_ue(&mut bits, 0);
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0); // init_qp_minus26
        push_u(&mut bits, 0, 1); // cu_qp_delta_enabled
        push_u(&mut bits, 0, 1); // chroma_tool_offsets_present
        push_u(&mut bits, 0, 1); // deblocking_filter_control_present
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        assert!(pps.pps_subpic_id_mapping_present_flag);
        let map = pps.subpic_id_mapping.as_ref().unwrap();
        assert_eq!(map.pps_num_subpics_minus1, 0);
        assert_eq!(map.pps_subpic_id_len_minus1, 7);
        assert_eq!(map.id_bit_width(), 8);
        assert_eq!(map.pps_subpic_id, vec![0xA5]);
    }

    /// §7.3.2.5 `pps_subpic_id_mapping()` with `pps_no_pic_partition_flag
    /// == 0`: `pps_num_subpics_minus1` is signalled and N+1 IDs follow.
    #[test]
    fn pps_subpic_id_mapping_with_partition_reads_explicit_num_subpics() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 256);
        push_ue(&mut bits, 128);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 0, 1); // no_pic_partition = 0
        push_u(&mut bits, 1, 1); // subpic_id_mapping_present = 1
        push_ue(&mut bits, 2); // pps_num_subpics_minus1 = 2 → three IDs
        push_ue(&mut bits, 3); // pps_subpic_id_len_minus1 = 3 → u(4)
        push_u(&mut bits, 0x1, 4); // pps_subpic_id[0]
        push_u(&mut bits, 0x9, 4); // pps_subpic_id[1]
        push_u(&mut bits, 0x5, 4); // pps_subpic_id[2]
        // --- Partition block ---
        push_u(&mut bits, 2, 2); // pps_log2_ctu_size_minus5
        push_ue(&mut bits, 1); // pps_num_exp_tile_columns_minus1
        push_ue(&mut bits, 0); // pps_num_exp_tile_rows_minus1
        push_ue(&mut bits, 0);
        push_ue(&mut bits, 0);
        push_ue(&mut bits, 0);
        push_u(&mut bits, 1, 1); // pps_loop_filter_across_tiles
        push_u(&mut bits, 1, 1); // pps_rect_slice_flag
        push_u(&mut bits, 1, 1); // pps_single_slice_per_subpic_flag
        push_u(&mut bits, 0, 1); // pps_loop_filter_across_slices
        // --- End partition ---
        push_u(&mut bits, 0, 1); // cabac_init
        push_ue(&mut bits, 0);
        push_ue(&mut bits, 0);
        push_u(&mut bits, 0, 1); // rpl1_idx_present
        push_u(&mut bits, 0, 1); // weighted_pred
        push_u(&mut bits, 0, 1); // weighted_bipred
        push_u(&mut bits, 0, 1); // ref_wraparound
        push_se(&mut bits, 0);
        push_u(&mut bits, 0, 1); // cu_qp_delta
        push_u(&mut bits, 0, 1); // chroma_tool_offsets
        push_u(&mut bits, 0, 1); // deblocking_filter_control
        push_u(&mut bits, 1, 1); // pps_rpl_info_in_ph
        push_u(&mut bits, 1, 1); // pps_sao_info_in_ph
        push_u(&mut bits, 1, 1); // pps_alf_info_in_ph
        push_u(&mut bits, 1, 1); // pps_qp_delta_info_in_ph
        push_u(&mut bits, 0, 1); // picture_header_ext_present
        push_u(&mut bits, 0, 1); // slice_header_ext_present
        push_u(&mut bits, 0, 1); // pps_extension_flag
        let bytes = pack_bits(&bits);
        let pps = parse_pps(&bytes).unwrap();
        assert!(pps.pps_subpic_id_mapping_present_flag);
        let map = pps.subpic_id_mapping.as_ref().unwrap();
        assert_eq!(map.pps_num_subpics_minus1, 2);
        assert_eq!(map.pps_subpic_id_len_minus1, 3);
        assert_eq!(map.id_bit_width(), 4);
        assert_eq!(map.pps_subpic_id, vec![0x1, 0x9, 0x5]);
    }

    /// §7.4.3.5 caps `pps_subpic_id_len_minus1` at 15 (so the
    /// `u(pps_subpic_id_len_minus1 + 1)` width never exceeds 16 bits).
    /// The parser rejects values above that as malformed.
    #[test]
    fn pps_subpic_id_len_minus1_above_15_rejected() {
        let mut bits: Vec<u8> = Vec::new();
        push_u(&mut bits, 0, 6); // pps_id
        push_u(&mut bits, 0, 4); // sps_id
        push_u(&mut bits, 0, 1); // mixed_nalu_types
        push_ue(&mut bits, 320);
        push_ue(&mut bits, 240);
        push_u(&mut bits, 0, 1); // conformance_window_flag
        push_u(&mut bits, 0, 1); // scaling_window
        push_u(&mut bits, 0, 1); // output_flag_present
        push_u(&mut bits, 1, 1); // no_pic_partition = 1
        push_u(&mut bits, 1, 1); // subpic_id_mapping_present = 1
        push_ue(&mut bits, 16); // pps_subpic_id_len_minus1 = 16 — out of range
        let bytes = pack_bits(&bits);
        let err = parse_pps(&bytes).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("pps_subpic_id_len_minus1"),
            "unexpected error: {msg}"
        );
    }
}
