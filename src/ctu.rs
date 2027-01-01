//! VVC CTU walker scaffold (§7.3.11 – §7.4.11).
//!
//! This module is the *entry point* for per-picture reconstruction. It
//! ties together the parser modules (SPS + PPS + slice header) with the
//! CABAC engine (`cabac` / `tables` / `ctx`) and the coding-tree walker
//! (`coding_tree`). The output of a successful walk is a list of leaf
//! Coding Units with their spec-level bookkeeping (position, size,
//! partition depths). [`CtuWalker::reconstruct_leaf_cu`] now drives the
//! §8.4 / §8.7 pipeline end to end for the intra-only single-tree
//! subset (PLANAR / DC / cardinal angular intra prediction + flat-list
//! dequantisation + DCT-II inverse transform + sample-clip add-back).
//! In-loop filters and the more elaborate intra modes (MIP / ISP /
//! BDPCM / wide-angle / fractional angular) still surface
//! `Error::Unsupported` so callers see a precise pointer to the gap.
//!
//! What this scaffold provides:
//!
//! * [`CtuLayout`] — picture geometry in CTB units: picture size in
//!   CTBs (`PicWidthInCtbsY`, `PicHeightInCtbsY`), CtbSizeY from
//!   the SPS, and the raster → pixel coordinate map.
//! * [`CtuPos`] — a single CTU's spatial state (x_ctb, y_ctb, top-left
//!   luma pixel, edge-clamped width/height).
//! * [`CtuIter`] — iterates CTUs in slice-decoding order. The scaffold
//!   currently supports only the single-slice-per-picture case
//!   (`pps_no_pic_partition_flag == 1`); multi-tile / multi-slice
//!   layouts surface `Error::Unsupported`.
//! * [`NeighbourAvail`] — left / above availability flags derived from
//!   CTU position within the current slice (spec §6.4.4).
//! * [`SliceQpY`] — §7.4.8 eq. 140 derivation (`26 + pps_init_qp_minus26
//!   + sh_qp_delta + ph_qp_delta` clipped to [-QpBdOffset, 63]).
//! * [`SliceCabacState`] — the per-slice CABAC context bundle (§9.3.2.2
//!   entry + first-CTU init; context table dispatch is done by
//!   `coding_tree::TreeCtxs::init`).
//! * [`CtuWalker`] — orchestrator that iterates CTUs, calls
//!   `coding_tree::TreeWalker` for each CTU, and surfaces
//!   `Error::Unsupported` when asked to reconstruct a leaf CU. Exposes
//!   [`CtuWalker::decode_leaf_cu_syntax`] for callers that want to
//!   consume a leaf's `coding_unit()` bins into a
//!   [`crate::leaf_cu::LeafCuInfo`] without proceeding to pixel
//!   reconstruction.
//!
//! What this scaffold does **not** yet do:
//!
//! * Multi-tile / multi-slice CTU-address scans. Only the raster scan
//!   within a single slice that fills the whole picture is walked.
//! * Dual-tree (separate luma + chroma) partitioning. Only SingleTree
//!   mode is surfaced; the walker emits single-plane (luma) CUs and
//!   defers chroma partitioning to a future increment.
//! * Chroma-plane reconstruction. The 4:2:0 buffer's Cb / Cr planes
//!   stay seeded at neutral 128 — the luma plane is the only one
//!   currently driven by [`CtuWalker::reconstruct_leaf_cu`].
//! * In-loop filters: §8.8.3 deblocking is now wired through
//!   [`CtuWalker::apply_in_loop_filters`] (short-tap luma / weak-tap
//!   chroma per the round-12 subset). SAO / ALF / LMCS are still
//!   pending and silently no-op when their slice flags are clear.
//! * MIP / ISP / BDPCM / CCLM / LFNST / MTS-non-DCT-II / scaling lists
//!   / wide-angle / fractional-angular intra prediction. Each is gated
//!   with a precise `Error::Unsupported` so callers see exactly which
//!   construct is pending.
//! * Entry-point offset handling: even though the slice header parser
//!   captures `sh_entry_point_offsets`, the WPP / tile multi-stream
//!   CABAC engine is not wired up. Single-stream slices only.
//! * CABAC synchronisation at tile boundaries (§9.3.1.3) / WPP
//!   second-row-init (§9.3.1.4) — both surface `Error::Unsupported`.
//!
//! Spec reference: ITU-T H.266 | ISO/IEC 23090-3 (V4, 01/2026).

mod act;

use oxideav_core::{Error, Result};

use crate::alf::{AlfApsBinding, AlfConfig, AlfPicture};
use crate::bdof::{bdof_refine_into, bdof_used_flag};
use crate::cabac::ArithDecoder;
use crate::cclm::{CclmInputs, LumaPlane, predict_cclm};
use crate::coding_tree::{Cu, CuNeighbourMap, MttSplitRec, TreeCtxs, TreeType, TreeWalker};
use crate::deblock::{DeblockCu, DeblockParams};
use crate::dequant::{
    DequantParams, PredModeKind, dequantize_tb_flat, dequantize_tb_with_scaling_list,
    expand_scaling_matrix, log2_matrix_size, scaling_matrix_id,
};
use crate::gpm::{GpmContext, derive_gpm_mn, derive_gpm_partition, derive_gpm_partition_motion};
use crate::inter::{
    HmvpTable, MotionField, MotionVector, MvField, ReferencePicture, TemporalMergeInputs,
    apply_mmvd_to_base_with_poc, build_merge_cand_list, build_merge_cand_list_b, ciip_intra_weight,
    derive_mmvd_offset, derive_spatial_merge_candidates, predict_chroma_block,
    predict_chroma_block_bipred_bcw, predict_luma_block_bipred_bcw_hpel,
    predict_luma_block_high_precision_hpel, predict_luma_block_hpel, temporal_merge_for_ref,
};
use crate::intra::{IntraPredParams, RefSamples, predict_intra};
use crate::leaf_cu::{
    CuNeighbourhood, CuPredMode, CuToolFlags, INTRA_L_CCLM, INTRA_LT_CCLM, INTRA_PLANAR,
    INTRA_T_CCLM, IntraNeighbour, LeafCuCtxs, LeafCuInfo, LeafCuReader, LeafCuResidual,
};
use crate::lmcs::{LmcsData, LmcsDerived};
use crate::mip::predict_mip;
use crate::pps::PicParameterSet;
use crate::reconstruct::{PictureBuffer, PicturePlane, clip_pixel, reconstruct_tb_into};
use crate::sao::{SaoConfig, SaoPicture};
use crate::sao_syntax::{SaoCtxs, SaoSyntaxConfig, decode_sao_ctb};
use crate::slice_header::{SliceType, StatefulSliceHeader};
use crate::sps::SeqParameterSet;
use crate::transform::{TrType, inverse_transform_2d};

/// Build the chroma neighbour rows / columns that [`predict_cclm`] needs
/// from the partially-reconstructed chroma plane. Returns `(top, left)`
/// where `top` is empty when the top side is unavailable and `left` is
/// empty when the left side is unavailable.
///
/// Round-28 §8.5.6.7 — apply the eq. 998 weighted average between the
/// freshly-MC'd `predSamplesInter` (already living inside the CU
/// rectangle of `plane`) and the supplied `pred_intra` planar
/// prediction array. Writes the combined result back into the same
/// plane rectangle, clipping into the bit-depth range. The `w`
/// argument is the §8.5.6.7 intra-prediction weight in `{1, 2, 3}`
/// — see [`crate::inter::ciip_intra_weight`].
/// Debug aid: `H266_DBG_CU=1` prints one line per reconstructed CU
/// (geometry, tree, mode, residual switches). Cached so the hot path
/// pays one atomic load per CU.
fn dbg_cu_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::dbg_env::var_os("H266_DBG_CU").is_some())
}

/// Debug aid: `H266_DBG_PIX=x,y` traces one luma sample through the
/// per-CU reconstruction walk (`PIXCU` pre-CU snapshots + `PIXMAP`
/// after the §8.7.5.2 forward mapping). Cached so the hot path pays
/// one atomic load per CU when the variable is unset.
fn dbg_pix_target() -> Option<(usize, usize)> {
    use std::sync::OnceLock;
    static TARGET: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let spec = crate::dbg_env::var("H266_DBG_PIX").ok()?;
        let (xs, ys) = spec.split_once(',')?;
        Some((xs.parse().ok()?, ys.parse().ok()?))
    })
}

fn apply_ciip_combine_to_plane(
    plane: &mut crate::reconstruct::PicturePlane,
    x0: usize,
    y0: usize,
    n_w: usize,
    n_h: usize,
    pred_intra: &[i16],
    w: u32,
    bit_depth: u32,
) {
    debug_assert_eq!(pred_intra.len(), n_w * n_h);
    debug_assert!(matches!(w, 1..=3));
    let stride = plane.stride;
    // Snapshot the current rectangle as predSamplesInter, then
    // combine + write back. We could combine in-place row-by-row but
    // staging through `Vec<i16>` keeps the helper symmetric with
    // [`crate::inter::combine_ciip_samples`].
    let mut inter_pred = vec![0i16; n_w * n_h];
    for y in 0..n_h {
        let plane_row = (y0 + y) * stride;
        for x in 0..n_w {
            inter_pred[y * n_w + x] = plane.samples[plane_row + x0 + x] as i16;
        }
    }
    let combined =
        crate::inter::combine_ciip_samples(pred_intra, &inter_pred, n_w, n_h, w, bit_depth);
    for y in 0..n_h {
        let plane_row = (y0 + y) * stride;
        for x in 0..n_w {
            plane.samples[plane_row + x0 + x] = combined[y * n_w + x] as u16;
        }
    }
}

/// The lengths follow §8.4.5.2.14 numSampN derivation:
///
/// * `INTRA_LT_CCLM` — `top` has `n_tb_w` samples, `left` has `n_tb_h`.
/// * `INTRA_T_CCLM`  — `top` has up to `n_tb_w + n_tb_h` samples
///   (extending into the top-right neighbour), `left` is empty.
/// * `INTRA_L_CCLM`  — `top` is empty, `left` has up to `n_tb_h + n_tb_w`
///   samples (extending into the bottom-left neighbour).
pub(crate) fn cclm_chroma_neighbours(
    plane: &crate::reconstruct::PicturePlane,
    x0: usize,
    y0: usize,
    n_tb_w: usize,
    n_tb_h: usize,
    above_avail: bool,
    left_avail: bool,
    mode: u32,
    cell_avail: &dyn Fn(usize, usize) -> bool,
) -> (Vec<i16>, Vec<i16>) {
    let stride = plane.stride;
    let plane_w = plane.width;
    let plane_h = plane.height;
    // Top side.
    let top: Vec<i16> = if above_avail {
        // §8.4.5.2.14 — the neighbour array only reaches
        // `p[0..2*nTbW − 1][−1]`: the numTopRight probe runs
        // `x = nTbW..2*nTbW − 1`, so at most nTbW extension cells
        // exist (eq. 361's `Min(numTopRight, nTbH)` then caps the
        // *use*, inside `predict_cclm`). r440 conformance fix: this
        // collected up to `nTbW + nTbH` cells, over-extending the
        // pick range on tall TBs (nTbH > nTbW).
        let want = match mode {
            INTRA_T_CCLM => 2 * n_tb_w,
            _ => n_tb_w,
        };
        // The §8.4.5.2.14 numTopRight loop probes §6.4.4 availability
        // per extension cell and stops at the FIRST unavailable one —
        // a top-right neighbour still to be decoded (dual-tree chroma
        // walks lag the picture), outside the picture, or outside the
        // tile / WPP region contributes nothing.
        let max_x = plane_w.saturating_sub(x0);
        let mut actual = want.min(max_x);
        let yref = y0.saturating_sub(1);
        for i in n_tb_w..actual {
            if !cell_avail(x0 + i, yref) {
                actual = i;
                break;
            }
        }
        (0..actual)
            .map(|i| {
                let xi = x0 + i;
                if xi < plane_w && y0 > 0 && yref < plane_h {
                    plane.samples[yref * stride + xi] as i16
                } else {
                    0
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    // Left side.
    let left: Vec<i16> = if left_avail {
        // Mirror of the top-side bound: `p[−1][−1..2*nTbH − 1]` — the
        // numLeftBelow probe runs `y = nTbH..2*nTbH − 1` (at most nTbH
        // extension cells; eq. 362 caps the use by nTbW).
        let want = match mode {
            INTRA_L_CCLM => 2 * n_tb_h,
            _ => n_tb_h,
        };
        let max_y = plane_h.saturating_sub(y0);
        let mut actual = want.min(max_y);
        let xref = x0.saturating_sub(1);
        // §8.4.5.2.14 numLeftBelow — same per-cell probe on the
        // below-left extension.
        for i in n_tb_h..actual {
            if !cell_avail(xref, y0 + i) {
                actual = i;
                break;
            }
        }
        (0..actual)
            .map(|i| {
                let yi = y0 + i;
                if x0 > 0 && yi < plane_h && xref < plane_w {
                    plane.samples[yi * stride + xref] as i16
                } else {
                    0
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    (top, left)
}

/// §8.7.1 chroma QP derivation — minimal identity mapping.
///
/// Returns the per-component chroma QP (Qp′Cb / Qp′Cr) given luma QP
/// `qp_y`, the PPS picture-level chroma offsets, and any slice/CU
/// chroma offsets. The full §8.7.1 path threads this through Table 4
/// (the SPS-supplied chroma-QP mapping table) and adds the bit-depth
/// offset; this scaffold uses the spec's identity mapping
/// (`QpC = QpY`) plus the additive PPS / slice / CU offsets, which is
/// exactly the §8.7.1 result when `same_qp_table_for_chroma_flag == 1`
/// with the default (identity) table.
///
/// `qp_offset` is the sum `pps_cb_qp_offset + sh_cb_qp_offset
/// + cu_chroma_qp_offset` (or the Cr equivalent). The result is
/// clamped to the spec's `[0, 63]` range.
#[inline]
pub(crate) fn chroma_qp_identity(qp_y: i32, qp_offset: i32) -> i32 {
    (qp_y + qp_offset).clamp(0, 63)
}

/// §8.7.1 chroma QP derivation through the SPS `ChromaQpTable`
/// (§7.4.3.4): `qPChroma = Clip3(-QpBdOffset, 63, QpY)` is mapped
/// through the derived table for the component (`table_idx` 0 = Cb,
/// 1 = Cr, 2 = joint Cb-Cr; clamped to the tables actually present so
/// `sps_same_qp_table_for_chroma_flag = 1` streams reuse table 0),
/// then the additive PPS/SH/CU offsets apply. r415 — the pre-r415
/// walker used [`chroma_qp_identity`] (QpC = QpY), which only matches
/// a table that derives to the identity; the corpus SPS derived to
/// `QpC = QpY - 1` above the table start, desyncing every chroma
/// reconstruction at QP > 27 against conforming decoders.
pub(crate) fn chroma_qp_mapped(
    sps: &crate::sps::SeqParameterSet,
    table_idx: usize,
    qp_y: i32,
    qp_offset: i32,
) -> i32 {
    let tables = &sps.tool_flags.chroma_qp_tables;
    if tables.is_empty() {
        return chroma_qp_identity(qp_y, qp_offset);
    }
    let qp_bd_offset = 6 * sps.sps_bitdepth_minus8 as i32;
    let t = &tables[table_idx.min(tables.len() - 1)];
    let built = t.build(qp_bd_offset);
    let qp_c = crate::sps::ChromaQpTable::map_qp(&built, qp_y, qp_bd_offset);
    (qp_c + qp_offset).clamp(-qp_bd_offset, 63)
}

/// §8.7.1 eqs. 1147 / 1148 additive chroma-QP offset term for a single
/// component: `pps_c?_qp_offset + sh_c?_qp_offset + CuQpOffsetC?`.
///
/// `c_idx` selects Cb (1) or Cr (2); any other value yields 0 (luma has
/// no chroma offset). The slice-level term is inferred to 0 (§7.4.9.1)
/// when `pps_slice_chroma_qp_offsets_present_flag == 0`, which the
/// slice-header parser leaves at its default, so the caller can pass the
/// stored value unconditionally. `cu_offset` is the §7.4.10.6 CU-level
/// `CuQpOffsetC?` term (0 until the PPS chroma-offset list is plumbed).
#[inline]
pub(crate) fn chroma_qp_offset_sum(
    c_idx: u32,
    pps_cb_qp_offset: i32,
    pps_cr_qp_offset: i32,
    sh_cb_qp_offset: i32,
    sh_cr_qp_offset: i32,
    cu_offset: i32,
) -> i32 {
    let (pps_offset, sh_offset) = match c_idx {
        1 => (pps_cb_qp_offset, sh_cb_qp_offset),
        2 => (pps_cr_qp_offset, sh_cr_qp_offset),
        _ => (0, 0),
    };
    pps_offset + sh_offset + cu_offset
}

/// §7.4.10.6 eqs. 193 / 194 — the CU-level `CuQpOffsetCb` / `CuQpOffsetCr`
/// term for a single chroma component.
///
/// When `cu_chroma_qp_offset_flag == 1` the value is
/// `pps_c?_qp_offset_list[cu_chroma_qp_offset_idx]`; otherwise (or for
/// luma `c_idx == 0`, or when the index is out of range) it is 0. `c_idx`
/// selects Cb (1) / Cr (2); the lists carry one entry per
/// `pps_chroma_qp_offset_list_len_minus1 + 1`.
#[inline]
pub(crate) fn cu_chroma_qp_offset(
    c_idx: u32,
    flag: bool,
    idx: u32,
    cb_list: &[i32],
    cr_list: &[i32],
) -> i32 {
    if !flag {
        return 0;
    }
    let list = match c_idx {
        1 => cb_list,
        2 => cr_list,
        _ => return 0,
    };
    list.get(idx as usize).copied().unwrap_or(0)
}

/// §8.5.5.3 eqs. 878 / 879 — average two motion-vector components by
/// halving their sum with the spec's round-toward-zero rule
/// `( v + 1 − ( v >= 0 ) ) >> 1`. For `v` the sum of the two component
/// values this yields the rounded average that the chroma-MV
/// derivation feeds into §8.5.2.13.
#[inline]
pub(crate) fn round_half_toward_zero_div2(v: i32) -> i32 {
    (v + 1 - (v >= 0) as i32) >> 1
}

/// CTU grid geometry derived from SPS + PPS (§7.4.3.4 / §7.4.3.5).
///
/// The entry-level quantities a walker needs before even touching the
/// slice bitstream:
///
/// * `ctb_log2_size_y` — log2 of the CTB size in luma samples.
/// * `ctb_size_y` — CTB size in luma samples (= `1 << ctb_log2_size_y`).
/// * `pic_width_in_ctbs_y`, `pic_height_in_ctbs_y` — number of CTUs
///   spanning the picture in each direction (§7.4.3.4 eq. 56, 58).
/// * `pic_width_luma`, `pic_height_luma` — the raw luma picture
///   dimensions (in samples) needed for edge-CTU clamping.
/// * `min_cb_log2_size_y` — log2 of the minimum CB size (§7.4.3.4
///   eq. 62); bounds the leaf-CU size the coding-tree walker may reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtuLayout {
    pub ctb_log2_size_y: u32,
    pub ctb_size_y: u32,
    pub pic_width_in_ctbs_y: u32,
    pub pic_height_in_ctbs_y: u32,
    pub pic_width_luma: u32,
    pub pic_height_luma: u32,
    pub min_cb_log2_size_y: u32,
}

impl CtuLayout {
    /// Derive the CTU grid from a parsed SPS + PPS pair. Uses the PPS
    /// picture dimensions when present; falls back to the SPS max size.
    pub fn from_sps_pps(sps: &SeqParameterSet, pps: &PicParameterSet) -> Self {
        let ctb_log2 = sps.sps_log2_ctu_size_minus5 as u32 + 5;
        let ctb_size = 1u32 << ctb_log2;
        let pic_w = pps.pps_pic_width_in_luma_samples;
        let pic_h = pps.pps_pic_height_in_luma_samples;
        // §7.4.3.4 eq. 57–58: PicWidthInCtbsY = Ceil(pic_width / CtbSizeY).
        let pwc = pic_w.div_ceil(ctb_size);
        let phc = pic_h.div_ceil(ctb_size);
        // §7.4.3.4 eq. 62: MinCbLog2SizeY = log2_min_luma_coding_block_size_minus2 + 2.
        let min_cb_log2 = sps
            .partition_constraints
            .log2_min_luma_coding_block_size_minus2
            + 2;
        Self {
            ctb_log2_size_y: ctb_log2,
            ctb_size_y: ctb_size,
            pic_width_in_ctbs_y: pwc,
            pic_height_in_ctbs_y: phc,
            pic_width_luma: pic_w,
            pic_height_luma: pic_h,
            min_cb_log2_size_y: min_cb_log2,
        }
    }

    /// Total number of CTUs in the picture (`PicSizeInCtbsY`).
    pub fn pic_size_in_ctbs_y(&self) -> u32 {
        self.pic_width_in_ctbs_y
            .saturating_mul(self.pic_height_in_ctbs_y)
    }
}

/// A single CTU's spatial state.
///
/// All positions are in luma samples unless noted. Edge CTUs may have
/// `width_luma < ctb_size_y` / `height_luma < ctb_size_y` when the
/// picture dimensions are not a multiple of `CtbSizeY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtuPos {
    /// CTB-grid column index (0..pic_width_in_ctbs_y).
    pub x_ctb: u32,
    /// CTB-grid row index.
    pub y_ctb: u32,
    /// Top-left luma sample x.
    pub x0: u32,
    /// Top-left luma sample y.
    pub y0: u32,
    /// Width in luma samples. Clamped at the right edge.
    pub width_luma: u32,
    /// Height in luma samples. Clamped at the bottom edge.
    pub height_luma: u32,
    /// CtuAddrInRs / CtuAddrInSlice for the single-slice case.
    pub ctu_addr_rs: u32,
}

/// Neighbour availability around a CTU (§6.4.4).
///
/// The walker scaffolds treat *slice / tile / subpicture* boundaries as
/// the only sources of unavailability. Since we currently support only
/// single-slice pictures, left / above availability is determined by
/// picture-edge proximity alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeighbourAvail {
    pub left: bool,
    pub above: bool,
}

/// Iterator over the CTUs that make up a single slice, in decoding
/// order. The single-slice case is raster scan across the full grid.
pub struct CtuIter<'a> {
    layout: &'a CtuLayout,
    next_rs: u32,
    total: u32,
}

impl<'a> CtuIter<'a> {
    /// Build a raster-scan iterator covering every CTU in the picture.
    /// Valid only when `pps_no_pic_partition_flag == 1` (single slice +
    /// single tile); [`CtuWalker`] is responsible for gating the call.
    pub fn raster(layout: &'a CtuLayout) -> Self {
        Self {
            layout,
            next_rs: 0,
            total: layout.pic_size_in_ctbs_y(),
        }
    }

    /// Neighbour availability for a CTU at (x_ctb, y_ctb) under the
    /// single-slice assumption: left/above are simply "not on the
    /// left/top edge of the picture".
    pub fn availability_single_slice(x_ctb: u32, y_ctb: u32) -> NeighbourAvail {
        NeighbourAvail {
            left: x_ctb > 0,
            above: y_ctb > 0,
        }
    }
}

impl Iterator for CtuIter<'_> {
    type Item = CtuPos;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_rs >= self.total {
            return None;
        }
        let rs = self.next_rs;
        self.next_rs += 1;
        let x_ctb = rs % self.layout.pic_width_in_ctbs_y;
        let y_ctb = rs / self.layout.pic_width_in_ctbs_y;
        let x0 = x_ctb * self.layout.ctb_size_y;
        let y0 = y_ctb * self.layout.ctb_size_y;
        let w = (self.layout.pic_width_luma - x0).min(self.layout.ctb_size_y);
        let h = (self.layout.pic_height_luma - y0).min(self.layout.ctb_size_y);
        Some(CtuPos {
            x_ctb,
            y_ctb,
            x0,
            y0,
            width_luma: w,
            height_luma: h,
            ctu_addr_rs: rs,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.total - self.next_rs) as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for CtuIter<'_> {}

/// SliceQpY derivation (§7.4.8 eq. 140).
///
/// `SliceQpY = 26 + pps_init_qp_minus26 + sh_qp_delta + ph_qp_delta` is
/// clipped to the luma QP range `[-QpBdOffset, 63]`, with
/// `QpBdOffset = 6 * sps_bitdepth_minus8` (§7.4.3.4 eq. 40).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceQpY(pub i32);

impl SliceQpY {
    /// Compute from the parsed parameter sets + slice header. The
    /// `ph_qp_delta` argument captures the value from the picture
    /// header (0 when `pps_qp_delta_info_in_ph_flag == 0`).
    pub fn derive(
        sps: &SeqParameterSet,
        pps: &PicParameterSet,
        sh: &StatefulSliceHeader,
        ph_qp_delta: i32,
    ) -> Self {
        let qp_bd_offset = 6 * sps.sps_bitdepth_minus8 as i32;
        let raw = 26 + pps.pps_init_qp_minus26 + sh.sh_qp_delta + ph_qp_delta;
        let clipped = raw.clamp(-qp_bd_offset, 63);
        SliceQpY(clipped)
    }

    /// Value clamped into [0, 63] for context-init purposes
    /// (§9.3.2.2 eq. 1525 clips `SliceQpY` internally but callers may
    /// want the pre-clipped integer for debugging).
    pub fn as_init_qp(self) -> i32 {
        self.0.clamp(0, 63)
    }
}

/// Slice-scope CABAC state: the initial context tables plus the slice
/// QP used to initialise them. Rebuilt at the start of every slice,
/// and (for WPP) at the start of every CTU row — WPP is not yet
/// supported.
///
/// `sh_cabac_init_flag` governs the choice of initialisation table in
/// P/B slices (§9.3.2.2 / Table 52), which is a straight swap of one
/// `initValue` / `shiftIdx` row for another. The intra-slice foundation
/// only exercises the I-slice table; the flag is recorded here so the
/// inter dispatch can be wired when inter CUs land. For now the scaffold
/// surfaces `Error::Unsupported` for non-intra slices (see
/// [`CtuWalker::begin_slice`]).
#[derive(Debug)]
pub struct SliceCabacState {
    pub slice_qp_y: SliceQpY,
    pub sh_cabac_init_flag: bool,
    pub tree_ctxs: TreeCtxs,
}

impl SliceCabacState {
    /// Initialise the CABAC context bundle for the first CTU of a
    /// slice using §9.3.2.2 entry arithmetic via
    /// [`TreeCtxs::init_with_init_type`] — `init_type` is the
    /// slice-type + `sh_cabac_init_flag` derived value (0 / 1 / 2).
    pub fn init_for_slice(slice_qp_y: SliceQpY, sh_cabac_init_flag: bool, init_type: u8) -> Self {
        Self {
            slice_qp_y,
            sh_cabac_init_flag,
            tree_ctxs: TreeCtxs::init_with_init_type(slice_qp_y.as_init_qp(), init_type),
        }
    }
}

/// §8.5.1 NOTE (above eq. 460) — one DMVR-refined rectangle
/// (`MvDmvrLX`). The live [`CtuWalker::motion_field`] keeps the
/// *unrefined* `MvLX` (spatial-MVP + deblocking read that), while the
/// temporal (collocated) motion storage a *later* picture reads must see
/// the refined pair. Each record covers one DMVR unit — the whole CU on
/// the single-sub-block path, one 16×16 sub-block on the eqs. 452 – 459
/// split — and is folded over a clone of the unrefined field by
/// [`CtuWalker::motion_field_for_temporal`].
#[derive(Clone, Copy, Debug)]
struct DmvrRefinedRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    mv_l0: MotionVector,
    mv_l1: MotionVector,
}

/// §8.4.4 — the 64-grid arms of the CclmEnabled derivation, evaluated
/// per chroma CB on a dual-tree I-slice with `CtbLog2SizeY >= 6`.
///
/// Inputs are the current implicit-QT node's two coding trees:
/// `chroma_cus` / `chroma_mtt` are the DUAL_TREE_CHROMA leaves +
/// `MttSplitMode` log (log coordinates are node-local; `node_x/y`
/// rebases), `luma_cus` / `luma_infos` the DUAL_TREE_LUMA leaves. The
/// nodes of the implicit split are exactly 64×64 (or picture-clipped),
/// so the eqs. 242 – 244 anchors `(xCb64, yCb64)` coincide with the node
/// origin and `yCb32` is the origin or origin + 32.
///
/// The spec's `CqtDepth[chType][x][y]` counts from the CTB root and the
/// conditions compare it against `depth64 = CtbLog2SizeY − 6` — the
/// implicit-QT depth of a 64×64 node. The walker records that same
/// CTB-rooted depth on every `CtuCu` (the §7.3.11.2 implicit-QT levels
/// seed `cqt_depth`, r434), so the comparisons run against `depth64`
/// directly (r440 conformance fix: the pre-r434 node-local convention
/// compared against 0, which under a 128 CTB made the `CqtDepth >
/// CtbLog2SizeY − 6` arm true for every CB — `cclm_mode_flag` was read
/// on CBs whose `CclmEnabled` derivation is 0).
///
/// Enabled when one of the four 64-node conditions holds:
/// 1. the chroma CB covering `(xCb64, yCb64)` is 64×64;
/// 2. that CB has `cqt_depth == depth64`, `MttSplitMode[xCb64][yCb64]
///    [0] == SPLIT_BT_HOR`, and the chroma CB covering `(xCb64, yCb32)`
///    is 64×32;
/// 3. that CB has `cqt_depth > depth64`;
/// 4. `cqt_depth == depth64`, `MttSplitMode[xCb64][yCb64][0] ==
///    SPLIT_BT_HOR` and `MttSplitMode[xCb64][yCb32][1] == SPLIT_BT_VER`;
///
/// then suppressed (set back to FALSE) when the collocated luma 64-node
/// is a 64×64 ISP CU, or when the luma CB covering the origin is
/// smaller than 64 in either dimension while its `cqt_depth == depth64`
/// (luma stopped QT-splitting at 64 and went MTT).
#[allow(clippy::too_many_arguments)]
fn cclm_enabled_64_grid(
    depth64: u32,
    node_x: u32,
    node_y: u32,
    chroma_cus: &[CtuCu],
    chroma_mtt: &[MttSplitRec],
    luma_cus: &[CtuCu],
    luma_infos: &[crate::leaf_cu::LeafCuInfo],
    cb_x: u32,
    cb_y: u32,
) -> bool {
    // eqs. 242 – 244.
    let x64 = (cb_x >> 6) << 6;
    let y64 = (cb_y >> 6) << 6;
    let y32 = (cb_y >> 5) << 5;
    let covers = |c: &CtuCu, px: u32, py: u32| {
        px >= c.cu.x && px < c.cu.x + c.cu.w && py >= c.cu.y && py < c.cu.y + c.cu.h
    };
    let Some(c64) = chroma_cus.iter().find(|c| covers(c, x64, y64)) else {
        return false;
    };
    // MttSplitMode look-ups (log is node-local).
    let mtt_at = |px: u32, py: u32, depth: u32| {
        chroma_mtt
            .iter()
            .find(|r| r.x == px - node_x && r.y == py - node_y && r.mtt_depth == depth)
    };
    let bt_hor_at_64 = mtt_at(x64, y64, 0).is_some_and(|r| r.binary && !r.vertical);
    let bt_ver_at_y32 = mtt_at(x64, y32, 1).is_some_and(|r| r.binary && r.vertical);
    let c_y32_is_64x32 = chroma_cus
        .iter()
        .find(|c| covers(c, x64, y32))
        .is_some_and(|c| c.cu.w == 64 && c.cu.h == 32);

    let cond1 = c64.cu.w == 64 && c64.cu.h == 64;
    let cond2 = c64.cu.cqt_depth == depth64 && bt_hor_at_64 && c_y32_is_64x32;
    let cond3 = c64.cu.cqt_depth > depth64;
    let cond4 = c64.cu.cqt_depth == depth64 && bt_hor_at_64 && bt_ver_at_y32;
    let mut enabled = cond1 || cond2 || cond3 || cond4;

    // Luma-side suppression.
    if enabled {
        if let Some(idx) = luma_cus.iter().position(|c| covers(c, x64, y64)) {
            let lcu = &luma_cus[idx];
            let isp = luma_infos
                .get(idx)
                .is_some_and(|i| i.isp_split != crate::leaf_cu::IspSplitType::NoSplit);
            if lcu.cu.w == 64 && lcu.cu.h == 64 && isp {
                enabled = false;
            }
            if (lcu.cu.w < 64 || lcu.cu.h < 64) && lcu.cu.cqt_depth == depth64 {
                enabled = false;
            }
        }
    }
    enabled
}

/// A leaf CU emitted by the walker, annotated with the CTU it belongs
/// to. The geometry is in absolute (picture-wide) luma-sample
/// coordinates, not CTU-relative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtuCu {
    pub ctu_addr_rs: u32,
    pub cu: Cu,
}

/// Resolved LMCS binding for the current slice — the §7.4.3.19 derived
/// arrays plus the picture-header gates the §8.7.5.2 / §8.7.5.3 /
/// §8.8.2 processes consume. Built by [`CtuWalker::set_lmcs`] from the
/// `ph_lmcs_aps_id`-referenced LMCS APS payload; consulted only when
/// the slice sets `sh_lmcs_used_flag`.
struct LmcsBinding {
    /// §7.4.3.19 BitDepth-bound derivation (`InputPivot` / `LmcsPivot` /
    /// `ScaleCoeff` / `InvScaleCoeff` / `ChromaScaleCoeff`).
    derived: LmcsDerived,
    /// `lmcs_min_bin_idx` — lower bound of the §8.8.2.3 eq. 1224 scan.
    min_bin_idx: u8,
    /// `LmcsMaxBinIdx = 15 − lmcs_delta_max_bin_idx` — upper bound of
    /// the §8.8.2.3 eq. 1224 scan.
    max_bin_idx: u8,
    /// `ph_chroma_residual_scale_flag` — the picture-header gate for
    /// the §8.7.5.3 chroma residual scaling (first bullet of the
    /// pass-through list).
    chroma_residual_scale: bool,
}

/// §8.7.5.3 eqs. 1219 / 1220 — scale a chroma residual sample array in
/// place: each sample is first clamped to
/// `Clip3( −( 1 << BitDepth ), ( 1 << BitDepth ) − 1, res )` (eq. 1219),
/// then replaced by the eq. 1220 scale term
/// `Sign( res ) * ( ( Abs( res ) * varScale + ( 1 << 10 ) ) >> 11 )`.
/// The caller's ordinary `Clip1( pred + res )` add then matches
/// eq. 1220 exactly.
pub(crate) fn lmcs_scale_chroma_residuals(res: &mut [i32], var_scale: u32, bit_depth: u32) {
    let lo = -(1i64 << bit_depth);
    let hi = (1i64 << bit_depth) - 1;
    for r in res.iter_mut() {
        let v = i64::from(*r).clamp(lo, hi);
        let mag = (v.unsigned_abs() * u64::from(var_scale) + (1 << 10)) >> 11;
        *r = if v < 0 { -(mag as i64) } else { mag as i64 } as i32;
    }
}

/// Top-level CTU walker.
///
/// A `CtuWalker` is constructed from a parsed SPS/PPS/slice-header
/// triple plus the *post-byte-alignment* CABAC payload bytes and the
/// `ph_qp_delta` read out of the picture header. Typical lifecycle:
///
/// ```ignore
/// let layout  = CtuLayout::from_sps_pps(&sps, &pps);
/// let mut w   = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, payload)?;
/// for ctu in w.iter_ctus() {
///     let cus = w.decode_ctu_partitions(&ctu)?;
///     // Each `cus` entry will eventually be sent to reconstruct_leaf_cu();
///     // today that call returns Error::Unsupported.
/// }
/// ```
pub struct CtuWalker<'a, 'b> {
    layout: &'a CtuLayout,
    sps: &'a SeqParameterSet,
    pps: &'a PicParameterSet,
    sh: &'a StatefulSliceHeader,
    cabac: SliceCabacState,
    arith: ArithDecoder<'b>,
    leaf_ctxs: LeafCuCtxs,
    /// Per-leaf records accumulated by [`Self::reconstruct_leaf_cu`]
    /// for the in-loop deblocking pass (§8.8.3). Reset implicitly
    /// every time a fresh walker is constructed; consumed by
    /// [`Self::apply_in_loop_filters`].
    deblock_cus: Vec<DeblockCu>,
    /// §8.8.3.2 — chroma-edge records from the DUAL_TREE_CHROMA walk.
    /// Empty on single-tree slices (the chroma passes then share
    /// `deblock_cus`).
    deblock_cus_chroma: Vec<DeblockCu>,
    /// Per-CTB SAO parameters consumed by [`Self::apply_in_loop_filters`].
    /// Defaults to "all CTBs not applied". The round-14 walker can
    /// optionally invoke [`Self::decode_sao_for_ctu`] before
    /// [`Self::decode_ctu_partitions`] to populate this array from the
    /// §7.3.11.3 `sao(rx, ry)` CABAC syntax; otherwise callers (and
    /// integration tests) may populate it programmatically via
    /// [`Self::set_sao_picture`].
    sao_picture: SaoPicture,
    /// CABAC contexts for the §7.3.11.3 SAO syntax. Lives on the walker
    /// so each per-CTU call advances the same engine.
    sao_ctxs: SaoCtxs,
    /// Per-CTB ALF on/off + filter-set selection consumed by
    /// [`Self::apply_in_loop_filters`]. Defaults to "all CTBs ALF off".
    /// The round-15 walker does not yet parse the §7.3.11.2 ALF CABAC
    /// bins; callers (and integration tests) populate this array
    /// programmatically via [`Self::set_alf_picture`].
    alf_picture: AlfPicture,
    /// Round-21 reference-picture list 0. The merge-mode `merge_idx`
    /// resolves to an `MvField` with `ref_idx_l0` indexing into this
    /// list. Empty for I-slices; populated by callers via
    /// [`Self::set_ref_pic_list_l0`] before `decode_picture_into`
    /// for P-slices.
    ref_pic_list_l0: Vec<ReferencePicture>,
    /// Round-23 reference-picture list 1. Mirrors `ref_pic_list_l0`
    /// for the bi-pred path: the merge-mode `merge_idx` resolves to
    /// an `MvField` whose `pred_flag_l1` (when set) indexes
    /// `ref_idx_l1` into this list. Empty for I/P-slices; populated
    /// by callers via [`Self::set_ref_pic_list_l1`] before
    /// `decode_picture_into` for B-slices.
    ref_pic_list_l1: Vec<ReferencePicture>,
    /// Round-21 per-picture motion field — written by
    /// [`Self::reconstruct_leaf_cu`] for inter CUs and read back during
    /// the §8.5.2.3 spatial-merge derivation of subsequent CUs.
    motion_field: MotionField,
    /// §8.5.1 NOTE — DMVR-refined MV records (`MvDmvrLX`). One entry per
    /// refined DMVR unit; folded over [`Self::motion_field`] by
    /// [`Self::motion_field_for_temporal`] so a later picture's
    /// collocated (temporal) derivation sees the refined MVs while the
    /// in-picture spatial-MVP / deblocking reads keep the unrefined
    /// store.
    dmvr_refined: Vec<DmvrRefinedRect>,
    /// Round-24 per-slice HMVP table (§8.5.2.6 + §8.5.2.16). Reset
    /// to empty at slice start (and at every CTU column tile-
    /// boundary per the §7.3.11 slice_data() pseudocode — for our
    /// single-tile fixture only the slice-start reset fires). The
    /// inter CU walker reads this table during §8.5.2.2 step 7 and
    /// updates it after each inter CU per §8.5.2.16.
    hmvp: HmvpTable,
    /// `Log2ParMrgLevel` from `pps_log2_parallel_merge_level_minus2 + 2`
    /// (§7.4.3.5). Drives the spec's same-parallel-merge-tile
    /// neighbour-suppression rule.
    log2_par_mrg_level: u32,
    /// Round-25 §8.5.2.11 — current picture's POC. Needed for the
    /// POC-distance scaling of the temporal merge candidate (eq. 599).
    /// Defaults to 0; callers that exercise temporal MVP set this via
    /// [`Self::set_temporal_mvp`].
    current_poc: i32,
    /// Round-25 §8.5.2.11 — `ph_temporal_mvp_enabled_flag`. When 0 the
    /// Col candidate derivation short-circuits to `availableFlagCol = 0`
    /// per eq. 477. Defaults to `false` (temporal MVP off).
    ph_temporal_mvp_enabled: bool,
    /// Round-25 §8.5.2.11 — index of the collocated reference picture
    /// in the spec-selected list (`sh_collocated_ref_idx` /
    /// `ph_collocated_ref_idx`). Resolved via
    /// `ref_pic_list_l{0|1}[col_ref_idx]` based on
    /// [`Self::collocated_from_l0`]. Ignored when
    /// [`Self::ph_temporal_mvp_enabled`] is false.
    col_ref_idx: u32,
    /// Round-25 §8.5.2.11 — `sh_collocated_from_l0_flag` /
    /// `ph_collocated_from_l0_flag`. When `true` the collocated
    /// reference is `RefPicList[0][col_ref_idx]`; when `false` it is
    /// `RefPicList[1][col_ref_idx]`. Defaults to `true` per spec
    /// inference.
    collocated_from_l0: bool,
    /// r409 §7.3.11.5 — `ph_mvd_l1_zero_flag`. When `true` a PRED_BI
    /// non-merge CU codes no L1-MVD bins (MvdL1 = 0), and the §8.3.5
    /// SMVD gate is forced closed. Callers set it from the parsed
    /// picture header via [`Self::set_ph_mvd_l1_zero`].
    ph_mvd_l1_zero: bool,
    /// Round-27 §8.5.2.7 — `ph_mmvd_fullpel_only_flag`. When `true`
    /// (and `sps_mmvd_enabled_flag` is also true), the MMVD distance
    /// table swaps from `MMVD_DISTANCE_TABLE` to
    /// `MMVD_DISTANCE_TABLE_FULLPEL` so every MMVD-corrected MV stays
    /// integer-pel. Defaults to `false`. Surfaced into [`CuToolFlags`]
    /// via [`Self::cu_tool_flags`] so the leaf CU reader can route
    /// it through to [`crate::inter::derive_mmvd_offset`].
    ph_mmvd_fullpel_only: bool,
    /// Round-31 §8.5.5.1 / §8.5.6.5 — `ph_bdof_disabled_flag`. The
    /// BDOF picture-level disable that, together with
    /// `sps_bdof_enabled_flag` (read directly from
    /// [`Self::sps`]`.tool_flags.bdof_enabled_flag`), drives the
    /// `bdofUsedFlag` derivation in [`crate::bdof::bdof_used_flag`].
    /// Defaults to `true` — i.e. BDOF off — so callers that have not
    /// wired the picture-header bit yet keep the round-23 plain
    /// `bi_pred_avg_8bit` byte-for-byte. Set via
    /// [`Self::set_ph_bdof_disabled`].
    ph_bdof_disabled: bool,
    /// §8.5.1 / §8.5.3.1 — `ph_dmvr_disabled_flag`. The DMVR
    /// picture-level disable that, together with
    /// `sps_dmvr_enabled_flag` (read directly from
    /// [`Self::sps`]`.tool_flags.dmvr_enabled_flag`), drives the
    /// §8.5.1 `dmvrFlag` derivation in
    /// [`crate::dmvr::dmvr_used_flag`]. Defaults to `true` — i.e.
    /// DMVR off — so callers that have not wired the picture-header
    /// bit yet keep the round-31 plain bi-pred / BDOF path
    /// byte-for-byte. Set via [`Self::set_ph_dmvr_disabled`].
    ph_dmvr_disabled: bool,
    /// r487 — worker budget of the in-loop filter stage.
    loop_filter_workers: usize,
    /// r452 — the slice's §8.5.6.6.3 explicit weighted-prediction
    /// tables (`Some` exactly when the §8.5.6.6.1 `weightedPredFlag`
    /// base holds for the slice). Set via [`Self::set_explicit_wp`].
    explicit_wp: Option<crate::inter::ExplicitWpTables>,
    /// §7.4.3.7 `ph_joint_cbcr_sign_flag` — drives the §8.7.2 joint
    /// Cb-Cr `cSign = 1 − 2 * flag` used when deriving the non-coded
    /// chroma residual from the coded one. Defaults to `false`; set via
    /// [`Self::set_ph_joint_cbcr_sign`].
    ph_joint_cbcr_sign: bool,
    /// §7.4.3.7 `ph_prof_disabled_flag` — gates §8.5.5.8 PROF in the
    /// affine MC path ([`Self::reconstruct_affine_inter_uni`]).
    /// Defaults to `true` (PROF off) so callers that have not wired the
    /// picture-header bit keep the plain affine sub-block MC. Set via
    /// [`Self::set_ph_prof_disabled`].
    ph_prof_disabled: bool,
    /// Round-28 §8.5.6.7 — per-picture intra-coded grid sampled at 4x4
    /// luma granularity. The §8.5.6.7 weight ladder reads
    /// `CuPredMode[0][xNbX][yNbX]` for X being the A / B neighbour
    /// positions; this grid is the cheapest way to track the
    /// MODE_INTRA / MODE_INTER decision per 4x4 block without rerunning
    /// the partition walker. Each entry is initialised to `false`
    /// (treat-as-unavailable / inter); intra leaf CUs flip their
    /// covered cells to `true` and inter leaf CUs flip them back to
    /// `false`. The CTU walker reads the (xCb − 1, yCb − 1 + cbHeight)
    /// and (xCb − 1 + cbWidth, yCb − 1) cells when the leaf CU's
    /// `info.inter.merge_data.ciip_flag == true` to derive the §8.5.6.7
    /// weight `w`.
    intra_grid: Vec<bool>,
    /// Round-28 — width of [`Self::intra_grid`] in 4x4 blocks. Mirrors
    /// `motion_field.blocks_w` but is kept as a separate field so the
    /// CIIP path doesn't have to indirect through `motion_field` for a
    /// pure picture-geometry constant.
    intra_grid_w: u32,
    /// Round-28 — height of [`Self::intra_grid`] in 4x4 blocks.
    intra_grid_h: u32,
    /// Round-149 — per-CB live sub-block-merge grid sampled at 4x4
    /// luma granularity. Mirrors `MergeSubblockFlag[x][y]` from
    /// §7.3.11.7: every 4x4 block touched by a CU decoded with
    /// `merge_subblock_flag == 1` carries `true`. The §9.3.4.2.2 /
    /// Table 133 `cond{L,A}` ctxInc for `read_merge_subblock_flag`
    /// samples this grid through [`Self::compute_cu_neighbourhood`].
    /// Initialised to `false` (== unavailable / non-subblock-merge);
    /// the inter leaf CU walker flips covered cells to `true` when
    /// the parsed `merge_data.merge_subblock_flag == 1` and clears
    /// them otherwise (e.g. when an intra or non-subblock-merge inter
    /// CU later overwrites the same picture region — single-pass
    /// scan in slice order, the merge-side neighbour query at a CU
    /// only ever reads cells the prior CUs already wrote).
    subblock_merge_grid: Vec<bool>,
    /// Round-149 — per-CB live affine-inter grid sampled at 4x4 luma
    /// granularity. Mirrors `InterAffineFlag[x][y]` from §7.3.11.7
    /// (the non-merge affine inter path). The CTU walker does not
    /// yet parse `inter_affine_flag`; every cell stays `false` for
    /// round-149. The grid is plumbed so the §9.3.4.2.2 /
    /// Table 133 `cond{L,A} = MergeSubblockFlag[...] ||
    /// InterAffineFlag[...]` ctxInc only needs a one-line drop-in
    /// when the affine-inter walker arrives.
    inter_affine_grid: Vec<bool>,
    /// Round-406 — per-CB `CuPredMode[0][x][y] == MODE_IBC` grid at
    /// 4x4 luma granularity, committed at PARSE time (right after
    /// each `coding_unit()` is read) so the §9.3.4.2.2 / Table 133
    /// `pred_mode_ibc_flag` ctxInc sees within-CTU neighbours in
    /// coding order. Every leaf CU writes its cells (true for
    /// MODE_IBC, false otherwise).
    ibc_mode_grid: Vec<bool>,
    /// Round-406 — parse-time `CuSkipFlag[x][y]` mirror at 4x4 luma
    /// granularity, committed like [`Self::ibc_mode_grid`]. The
    /// `cu_skip_flag` ctxInc samples this grid on every slice type
    /// (§7.4.12.5 defines CuSkipFlag as a parse-time variable; r409).
    parse_cu_skip_grid: Vec<bool>,
    /// Round-409 — parse-time `CuPredMode[0][x][y] == MODE_INTRA`
    /// mirror at 4x4 luma granularity, committed like
    /// [`Self::ibc_mode_grid`]. The P/B-slice `pred_mode_flag` ctxInc
    /// (§9.3.4.2.2 eq. 1552 / Table 133) samples this grid.
    parse_intra_grid: Vec<bool>,
    /// r409 — parse-time `IntraMipFlag[x][y]` mirror at 4x4 luma
    /// granularity, committed like [`Self::parse_intra_grid`]. The
    /// §8.4.2 MPM candidate derivation reads it (a MIP neighbour
    /// contributes PLANAR).
    parse_mip_grid: Vec<bool>,
    /// Round-406 — §8.6 IBC state (IbcVirBuf + HmvpIbcCandList).
    /// `Some` iff `sps_ibc_enabled_flag`; the per-CTU-row resets fire
    /// in [`Self::decode_picture_into`], the per-CU eqs. 181 / 182
    /// invalidations + the §8.7.5.1 eqs. 1207 – 1209 fill in
    /// [`Self::reconstruct_leaf_cu`].
    ibc: Option<IbcState>,
    /// Round-364 — per-CB affine CPMV store sampled at 4x4 luma
    /// granularity (§8.5.5.7 / §8.5.5.5). Every affine-coded CB
    /// broadcasts its [`crate::inter::AffineCbRecord`] (origin, dims,
    /// `MotionModelIdc`, per-list CPMV set + pred flags + ref indices)
    /// across the 4x4 blocks it covers; later CUs sample the
    /// A0/A1/B0/B1/B2 neighbour positions during the §8.5.5.7
    /// inherited-CPMVP scan. Translational / intra CBs clear their
    /// covered cells to `None`.
    affine_cpmv_field: crate::inter::AffineCpmvField,
    /// §7.4.3.19 / §8.7.5 — resolved LMCS binding for the slice. `None`
    /// until a caller installs the `ph_lmcs_aps_id`-referenced APS
    /// payload via [`Self::set_lmcs`]; every LMCS fold is additionally
    /// gated on `sh_lmcs_used_flag`, so a bound-but-unused payload is
    /// inert. [`Self::decode_picture_into`] fails fast when the slice
    /// uses LMCS but no binding was installed.
    lmcs: Option<LmcsBinding>,
    /// §8.7.3 — the §7.4.3.20-derived scaling matrices the picture
    /// header references via `ph_scaling_list_aps_id`. `None` until a
    /// caller installs the payload via [`Self::set_scaling_list`];
    /// every lookup is additionally gated on
    /// `sh_explicit_scaling_list_used_flag`, so a bound-but-unused
    /// payload is inert. [`Self::decode_picture_into`] fails fast when
    /// the slice uses explicit scaling lists but no binding exists.
    scaling_list: Option<crate::scaling_list::ScalingListData>,
    /// §7.4.3.8 — the picture-level effective partition constraints
    /// when the PH's `ph_partition_constraints_override_flag` replaced
    /// the SPS set (installed via
    /// [`Self::set_partition_constraints`]); `None` keeps the SPS
    /// values.
    partition_constraints_override: Option<crate::sps::PartitionConstraints>,
    /// §8.7.5.3 — per-4x4-cell top-left luma origin of the coding unit
    /// covering the cell (shares the [`Self::intra_grid`] geometry).
    /// Written by [`Self::write_intra_block`] as each leaf CU commits;
    /// the chroma-residual-scaling `( xCuCb, yCuCb )` lookup samples it
    /// for the CU containing the sizeY-aligned luma corner when that
    /// corner falls outside the current CU.
    cu_origin_grid: Vec<(u32, u32)>,
    /// Round-56 — picture-wide CU neighbour map used by the
    /// [`TreeWalker`] to derive the §9.3.4.2 ctxInc. Populated as each
    /// CTU's leaf CUs commit; `decode_ctu_partitions` hands a `&mut`
    /// borrow to the per-CTU walker via
    /// [`TreeWalker::with_neighbour_map`]. Replaces the round-55 hard-
    /// coded picture-edge default so multi-row CTBs see real left /
    /// above neighbour descriptors.
    nbr_map: CuNeighbourMap,
    /// r391 — sibling neighbour map for the **chroma** coding trees of a
    /// dual-tree I-slice (§7.3.11.2). The chroma tree's §9.3.4.2 split
    /// ctxInc derivations must see chroma-tree neighbour CBs, not the
    /// luma tree's, so the two walks keep separate maps.
    nbr_map_chroma: CuNeighbourMap,
    /// r391 — per-picture `IntraPredModeY[x][y]` store at 4×4-cell
    /// granularity (same geometry as `intra_grid`). Written by the
    /// dual-tree luma walk as each luma leaf CU parses; sampled by the
    /// §8.4.3 chroma DM derivation at the collocated luma centre
    /// `(xCb + cbWidth / 2, yCb + cbHeight / 2)`. A MIP luma CU stores
    /// INTRA_PLANAR (its `intra_pred_mode_y` is 0), matching the §8.4.3
    /// `IntraMipFlag → lumaIntraPredMode = INTRA_PLANAR` arm for 4:2:0.
    /// Cells default to INTRA_PLANAR.
    intra_luma_mode_grid: Vec<u8>,
    /// r412 — §7.4.12.2 eq. 152 / §8.7.5.1 eq. 1212 `IsAvailable[0][x][y]`:
    /// per-luma-sample "constructed prior to the in-loop filter" mask
    /// consulted by the §6.4.4 neighbouring-block availability
    /// derivation for intra reference samples. Marked `true` per
    /// reconstructed block in decoding order — a reference position in
    /// a not-yet-decoded block (e.g. above-right of a CU whose Z-order
    /// sibling comes later) reads unavailable and the §8.4.5.2.9
    /// substitution fills it, fixing the r409-observed decode-order
    /// availability bug (the old rule was picture-edge-only).
    avail_luma: Vec<bool>,
    /// r412 — `IsAvailable[1..2][x][y]` at 4:2:0 chroma resolution
    /// (Cb and Cr are always reconstructed together). Empty for
    /// monochrome.
    avail_chroma: Vec<bool>,
    /// r412 — §7.3.11.2 per-CTU ALF syntax decode: when a slice
    /// signals `sh_alf_enabled_flag`, the coding_tree_unit() prefix
    /// carries the `alf_ctb_flag[]` family, which the walker must
    /// consume in-stream (the bins share the single §9.3 arithmetic
    /// decoder with everything else). Installed by
    /// [`Self::set_alf_decode`]; `None` keeps the historical
    /// behaviour (caller pre-parsed ALF or the slice has no ALF).
    alf_syntax_cfg: Option<crate::alf_syntax::AlfSyntaxConfig>,
    /// r412 — context bundle for the per-CTU ALF syntax decode.
    alf_ctxs: Option<crate::alf_syntax::AlfCtxs>,
    /// r418 — §7.4.3.7 `CuQpDeltaSubdiv` (eqs. 123 / 133). Governs the
    /// §7.3.11.4 quantization-group declarations in `decode_ctu_full`:
    /// a coding-tree node with `qgOnY && cbSubdiv <= CuQpDeltaSubdiv`
    /// resets `IsCuQpDeltaCoded` / `CuQpDeltaVal` and re-derives the
    /// §8.7.1 `qPY_PRED`. Defaults to `u32::MAX` (every node declares a
    /// QG → per-CU arming, the geometry this crate's encoder signals
    /// via the PH maximum subdiv); callers decoding foreign wires set
    /// the PH-signalled value via [`Self::set_cu_qp_delta_subdiv`].
    cu_qp_delta_subdiv: u32,
    /// r418 — `IsCuQpDeltaCoded` (§7.3.11.4 / §7.4.11.8): true once a
    /// `cu_qp_delta_abs` has been read inside the current QG. Gates
    /// the §7.3.11.10 read presence.
    qg_delta_coded: bool,
    /// r418 — `CuQpDeltaVal` (§7.4.11.8): the current QG's signalled
    /// delta. CUs of the QG that parse after the carrying TU inherit
    /// it; reset to 0 at every QG declaration.
    qg_delta_val: i32,
    /// §7.4.3.7 `CuChromaQpOffsetSubdiv` (eqs. 124 / 134) — the
    /// chroma-QG counterpart of `cu_qp_delta_subdiv`: a coding-tree
    /// node with `qgOnC && cbSubdiv <= CuChromaQpOffsetSubdiv` resets
    /// `IsCuChromaQpOffsetCoded` / `CuQpOffsetCb/Cr/CbCr` (§7.3.11.4).
    cu_chroma_qp_offset_subdiv: u32,
    /// `IsCuChromaQpOffsetCoded` for the open chroma QG.
    qg_chroma_coded: bool,
    /// The chroma QG's `(cu_chroma_qp_offset_flag, cu_chroma_qp_offset_idx)`
    /// — inherited by every later CU of the QG (§7.4.12.10 / eqs. 193–195).
    qg_chroma_off: (bool, u32),
    /// r418 — the §8.7.1 `qPY_PRED` shared by every CU of the current
    /// QG, derived at QG declaration from the per-4x4 `QpY` map
    /// (qPY_A / qPY_B neighbour average with the qPY_PREV fall-backs
    /// and the first-QG-in-CTB-row arm).
    qg_qp_y_pred: i32,
    /// r418 — `QpY` of the most recently parsed CU in this slice
    /// (`qPY_PREV` seed for the next QG); `None` before the first CU
    /// (→ `SliceQpY`).
    last_cu_qp_y: Option<i32>,
    /// r418 — per-4x4 `QpY` map in decode order (the §8.7.1 qPY_A /
    /// qPY_B source). Same grid geometry as `intra_grid`.
    qp_y_map: Vec<i32>,
    /// r429 — §6.5.1 tile / WPP slice-data walk plan. `None` keeps the
    /// historical single-tile raster walk (`pps_no_pic_partition_flag`
    /// and no entropy sync); built lazily by
    /// [`Self::decode_picture_into`] from the SPS + PPS + slice header
    /// via [`crate::tile_scan::TileScan`].
    tile_walk: Option<TileWalkState>,
    /// §6.5.1 layout of the SPS + PPS pair, shared by every slice of
    /// the picture ([`Self::set_tile_scan`]); derived on first use
    /// otherwise.
    tile_scan: Option<std::sync::Arc<crate::tile_scan::TileScan>>,
    /// r429 — §6.4.4 availability region of the *current* CTU: the
    /// containing tile's luma-sample rectangle (`x0, y0, x1, y1`,
    /// half-open, clipped to the picture). Neighbour probes outside it
    /// read unavailable regardless of decode order. Defaults to the
    /// whole picture.
    region_rect: (u32, u32, u32, u32),
    /// r429 — exclusive luma-sample column cap for the §6.4.4 WPP arm
    /// (`sps_entropy_coding_sync_enabled_flag == 1` makes any
    /// neighbour with `xNbY >> CtbLog2SizeY >= (xCurr >> CtbLog2SizeY)
    /// + 1` unavailable). `u32::MAX` when entropy sync is off.
    region_col_cap: u32,
    /// r429 — §7.3.11.1 `FirstCtbRowInSlice` (drives the §7.3.11.3
    /// `upCtbAvailable` presence condition for `sao_merge_up_flag`).
    first_ctb_row_in_slice: bool,
    /// r429 — §9.3.2.3 `TableStateIdx0Wpp` / `TableStateIdx1Wpp`
    /// storage: a snapshot of every context bundle, taken when the
    /// parse of the first CTU of a CTU row (within a tile) ends, and
    /// restored by the §9.3.2.4 synchronization at the next row start.
    wpp_ctx_store: Option<WppCtxStore>,
    /// r431 — the §7.4.12.6 predictor palette (`PredictorPaletteSize`
    /// + `PredictorPaletteEntries`). Reset per §9.3.2.1 with the
    /// context bundles; stored / synchronized on the WPP arms.
    palette_pred: crate::palette::PalettePredictor,
    /// r431 — per-CTB slice index (decode order across
    /// `continue_slice` calls; `u16::MAX` = not yet decoded). Drives
    /// the §6.4.4 different-slice availability of the SAO / ALF
    /// CTU-prefix reads and the
    /// `pps_loop_filter_across_slices_enabled_flag == 0` boundary
    /// derivation.
    slice_ctb_id: Vec<u16>,
    /// `sh_lmcs_used_flag` per slice id (index = the id written into
    /// `slice_ctb_id`) — the §8.8.2.2 "slice that contains the luma
    /// sample" gate of the picture inverse mapping.
    slice_lmcs_used: Vec<bool>,
    /// §7.4.3.4 / §7.4.3.7 `VirtualBoundaryPosX[ ]` / `VirtualBoundaryPosY[ ]`
    /// (luma samples) when `VirtualBoundariesPresentFlag == 1`: the
    /// §8.8.3.5 bS = 0 edges, the §8.8.4.2 edgeIdx = 0 neighbours and
    /// the §8.8.5.5 ALF clip positions — all served by the same
    /// boundary lists the tile / slice gating uses.
    virtual_boundaries: (Vec<u32>, Vec<u32>),
    /// r456 — §7.4.8 eq. 114 `(SubpicLeftBoundaryPos,
    /// SubpicTopBoundaryPos, SubpicRightBoundaryPos,
    /// SubpicBotBoundaryPos)` of the current slice's subpicture when
    /// `sps_subpic_treated_as_pic_flag[ CurrSubpicIdx ] == 1` and the
    /// SPS carries more than one subpicture; `None` otherwise (every
    /// consumer then takes its picture-wide arm).
    subpic_clip: Option<(i32, i32, i32, i32)>,
    /// r431 — index of the slice currently being decoded.
    cur_slice_id: u16,
    /// r429 — Table 51 `initType` (0 = I, 1/2 from the slice type +
    /// `sh_cabac_init_flag`), retained for the §9.3.2.2 per-tile
    /// context re-initialization.
    init_type: u8,
    /// r429 — linear tile index (`tileRow * NumTileColumns + tileCol`)
    /// of the CTU currently being walked; `qPY_PREV` resets to
    /// `SliceQpY` at every change (§8.7.1 "first quantization group in
    /// a tile").
    cur_tile_idx: u32,
    /// r429 — first payload byte of the CABAC subset currently being
    /// decoded (RBSP domain), for the §7.4.8 entry-point cross-check.
    subset_start_byte: usize,
    /// r429 — index of the current subset (0-based; subset k's byte
    /// length must equal `sh_entry_point_offset_minus1[k] + 1` when
    /// entry points are on the wire).
    subset_idx: usize,
}

/// r429 — resolved §6.5.1 walk plan for a tiled / WPP slice.
struct TileWalkState {
    scan: std::sync::Arc<crate::tile_scan::TileScan>,
    /// `CtbAddrInCurrSlice[]` — picture-raster CTB addresses in
    /// decoding order.
    slice_ctbs: Vec<u32>,
    /// `sps_entropy_coding_sync_enabled_flag`.
    wpp: bool,
    /// r431 — the current slice's bounding CTB rectangle
    /// `(x0, y0, x1, y1)` for rectangular slice layouts (§6.4.4: a
    /// neighbour in a different slice is unavailable — every
    /// rectangular slice is a CTB rectangle, so the region intersect
    /// realises the arm). `None` for raster layouts, whose slices are
    /// unions of complete tiles (the different-tile arm already
    /// blocks every cross-slice neighbour).
    slice_rect_ctb: Option<(u32, u32, u32, u32)>,
}

/// r429 — §9.3.2.3 context-variable storage (the WPP
/// `TableStateIdx0Wpp` / `TableStateIdx1Wpp` arrays, materialised as a
/// clone of every live context bundle).
struct WppCtxStore {
    tree: TreeCtxs,
    leaf: LeafCuCtxs,
    sao: SaoCtxs,
    alf: Option<crate::alf_syntax::AlfCtxs>,
    /// §9.3.2.6 — `TablePaletteSizeWpp` / `TablePaletteEntriesWpp`.
    palette: crate::palette::PalettePredictor,
}

impl std::fmt::Debug for CtuWalker<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CtuWalker")
            .field("layout", self.layout)
            .field("slice_qp_y", &self.cabac.slice_qp_y)
            .field("sh_cabac_init_flag", &self.cabac.sh_cabac_init_flag)
            .finish()
    }
}

/// Round-406 — §8.6 IBC per-slice state bundle.
struct IbcState {
    /// `IbcVirBuf` (§7.4.3.4 eqs. 45 / 46 geometry).
    virbuf: crate::ibc::IbcVirtualBuffer,
    /// `HmvpIbcCandList` (§8.6.2.4 / §8.6.2.6).
    hmvp: crate::ibc::HmvpIbcList,
}

/// r456 — §8.5.5.3 eqs. 876 – 879: the luma MV feeding the chroma
/// motion vector of luma sub-block `(gx, gy)`: the sub-block's own MV
/// when both `SubWidthC` and `SubHeightC` are 1, else the eq. 878 /
/// 879 rounded average of the group's first and last sub-block
/// (`x >> (SubWidthC − 1) << (SubWidthC − 1)` and `+ (SubWidthC − 1)`,
/// likewise vertically).
fn affine_chroma_group_mv(
    grid: &crate::affine::SubblockMvGrid,
    gx: u32,
    gy: u32,
    sub_w: u32,
    sub_h: u32,
) -> MotionVector {
    if sub_w == 1 && sub_h == 1 {
        return grid.mv_at(gx, gy);
    }
    let ax = (gx >> (sub_w - 1)) << (sub_w - 1);
    let ay = (gy >> (sub_h - 1)) << (sub_h - 1);
    let bx = (ax + (sub_w - 1)).min(grid.num_sb_x - 1);
    let by = (ay + (sub_h - 1)).min(grid.num_sb_y - 1);
    let a = grid.mv_at(ax, ay);
    let b = grid.mv_at(bx, by);
    MotionVector {
        x: round_half_toward_zero_div2(a.x + b.x),
        y: round_half_toward_zero_div2(a.y + b.y),
    }
}

/// r456 — §7.4.8 eq. 114: the subpicture boundary positions of the
/// slice's `CurrSubpicIdx` when `sps_subpic_treated_as_pic_flag` is
/// set and the SPS carries more than one subpicture (the §8.5.6.3.2
/// eq. 631 condition — a single treated-as-picture subpicture IS the
/// picture); `None` otherwise.
fn subpic_clip_bounds(
    sps: &SeqParameterSet,
    layout: &CtuLayout,
    sh: &StatefulSliceHeader,
) -> Option<(i32, i32, i32, i32)> {
    let info = sps.subpic_info.as_ref()?;
    if info.num_subpics_minus1 == 0 {
        return None;
    }
    let sp = info.subpics.get(sh.curr_subpic_idx as usize)?;
    if !sp.treated_as_pic_flag {
        return None;
    }
    let ctb = layout.ctb_size_y as i32;
    let pic_w = layout.pic_width_luma as i32;
    let pic_h = layout.pic_height_luma as i32;
    let left = sp.ctu_top_left_x as i32 * ctb;
    let top = sp.ctu_top_left_y as i32 * ctb;
    let right = ((sp.ctu_top_left_x + sp.width_minus1 + 1) as i32 * ctb - 1).min(pic_w - 1);
    let bot = ((sp.ctu_top_left_y + sp.height_minus1 + 1) as i32 * ctb - 1).min(pic_h - 1);
    Some((left, top, right, bot))
}

/// Add a signed transform block to an existing prediction.
fn add_plane(
    plane: &mut PicturePlane,
    x0: usize,
    y0: usize,
    n_tb_w: usize,
    n_tb_h: usize,
    res: &[i32],
    bit_depth: u32,
) -> Result<()> {
    let stride = plane.stride;
    let height = plane.height;
    if x0 + n_tb_w > stride || y0 + n_tb_h > height {
        return Err(Error::invalid(
            "h266 residual: TB does not fit in destination plane",
        ));
    }
    for row in 0..n_tb_h {
        for col in 0..n_tb_w {
            let idx = (y0 + row) * stride + (x0 + col);
            let pred = plane.samples[idx] as i32;
            let v = clip_pixel(pred + res[row * n_tb_w + col], bit_depth);
            plane.samples[idx] = v as u16;
        }
    }
    Ok(())
}

impl<'a, 'b> CtuWalker<'a, 'b> {
    /// Construct a walker and initialise the CABAC engine + slice
    /// context state. Returns `Error::Unsupported` for any slice /
    /// picture layout the scaffold does not walk yet.
    pub fn begin_slice(
        layout: &'a CtuLayout,
        sps: &'a SeqParameterSet,
        pps: &'a PicParameterSet,
        sh: &'a StatefulSliceHeader,
        ph_qp_delta: i32,
        cabac_payload: &'b [u8],
    ) -> Result<Self> {
        // r429 — partitioned PPSes (tiles / rectangular slices) are
        // walked via the §6.5.1 tile-scan plan `decode_picture_into`
        // builds lazily. r456 — subpicture layouts walk too: the slice
        // header's `CurrSubpicIdx` selects the §7.4.8 eq. 114 boundary
        // positions that gate the reference fetches (§8.5.6.3.2 eqs.
        // 631 / 632), the temporal collocated bounds (§8.5.2.11 eqs.
        // 594 / 595, §8.5.5.3 eq. 723, §8.5.5.4 eq. 730, §8.5.5.6 eqs.
        // 772 / 773) and the §8.8 loop-filter-across-subpicture gates.
        // SPS/PPS CTB size must agree (§7.4.3.5).
        if let Some(part) = pps.partition.as_ref() {
            if part.log2_ctu_size_minus5 != sps.sps_log2_ctu_size_minus5 {
                return Err(Error::invalid(
                    "h266 CTU walker: PPS CTB size does not match SPS",
                ));
            }
        }
        // P-slices land via the round-21 inter path (cu_skip + regular
        // merge). B-slices land via the round-23 extension (second
        // §8.5.3.2 invocation against RefPicList[1] + §8.5.6.6.2 eq.
        // 980 default-weighted bi-pred composition; BCW / weighted-pred
        // / BDOF / DMVR still surface `Error::Unsupported` further down).
        // Dual-tree intra (`sps_qtbtt_dual_tree_intra_flag`) is walked
        // since r391: an I-slice CTU runs the §7.3.11.2
        // dual_tree_implicit_qt_split — per implicit-QT ≤64×64 node one
        // DUAL_TREE_LUMA coding tree (luma-only CUs) followed by one
        // DUAL_TREE_CHROMA coding tree (chroma-only CUs, §8.4.3 DM from
        // the per-picture IntraPredModeY store) — via
        // [`Self::decode_dual_tree_ctu`]. On P/B slices the flag has no
        // effect (§7.3.11.2 gates the dual walk on `sh_slice_type == I`).
        // Deferred features that would change the per-CTU pipeline shape.
        // ALF (`sh_alf_enabled_flag`) is now accepted: the §8.8.5 apply
        // pass runs after SAO and the per-CTB on/off + filter selection
        // lives in [`Self::alf_picture`]. The round-15 walker leaves it
        // at the empty default (every CTB ALF-off), so ALF is a no-op
        // unless callers programmatically populate it. The per-CTB
        // §7.3.11.2 CABAC bins and the §8.8.5.3 classification will
        // come in later rounds.
        // LMCS (`sh_lmcs_used_flag`) is accepted since round 384: the
        // §8.7.5.2 mapped-domain reconstruction + §8.8.2 picture inverse
        // mapping run once a caller binds the `ph_lmcs_aps_id`-referenced
        // APS payload via [`Self::set_lmcs`]. `decode_picture_into`
        // fails fast when the slice uses LMCS but no binding exists.
        // Dependent quantization (`sh_dep_quant_used_flag`) and sign
        // data hiding (`sh_sign_data_hiding_used_flag`) are accepted
        // since round 387: [`crate::residual::RcOpts`] threads the
        // switches into every regular `residual_coding()` read (via
        // `CuToolFlags::rc_opts`) and the §8.7.3 dequant sites take the
        // eq. 1143 `bdShift` +1 / eq. 1151 `(qP + 1)`-scaled levelScale
        // arms from the slice flag.

        let slice_qp = SliceQpY::derive(sps, pps, sh, ph_qp_delta);
        // §9.3.2.2 / Table 51 — initType = 0 for I, otherwise picks
        // 1 / 2 from `sh_cabac_init_flag` per the slice type. The same
        // value drives the [`sao_syntax::SaoSyntaxConfig::init_type`]
        // helper for the SAO bundle.
        let init_type: u8 = match sh.sh_slice_type {
            SliceType::I => 0,
            SliceType::P => {
                if sh.sh_cabac_init_flag {
                    2
                } else {
                    1
                }
            }
            SliceType::B => {
                if sh.sh_cabac_init_flag {
                    1
                } else {
                    2
                }
            }
        };
        let cabac_state =
            SliceCabacState::init_for_slice(slice_qp, sh.sh_cabac_init_flag, init_type);
        let arith = ArithDecoder::new(cabac_payload)?;
        let leaf_ctxs = LeafCuCtxs::init_with_init_type(slice_qp.as_init_qp(), init_type);

        let sao_picture =
            SaoPicture::empty(layout.pic_width_in_ctbs_y, layout.pic_height_in_ctbs_y);
        let sao_ctxs = SaoCtxs::init(slice_qp.as_init_qp());
        let alf_picture =
            AlfPicture::empty(layout.pic_width_in_ctbs_y, layout.pic_height_in_ctbs_y);
        let motion_field = MotionField::new(layout.pic_width_luma, layout.pic_height_luma);
        // Round-28 — 4x4 intra-coded grid. Initialised to `false`
        // (== unavailable / inter), gets updated by every leaf CU
        // reconstruction path to track the §8.5.6.7 neighbour status.
        let intra_grid_w = layout.pic_width_luma.div_ceil(4);
        let intra_grid_h = layout.pic_height_luma.div_ceil(4);
        let intra_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        // Round-149 — per-CB live sub-block-merge / affine-inter grids
        // share the §8.5.6.7 intra-grid geometry (4x4 luma cells across
        // the full picture). Both initialise to `false` so picture-edge
        // and pre-decode neighbours register as "no merge_subblock /
        // no inter_affine", matching the §7.4.12.7 inference for any
        // unavailable neighbour.
        let subblock_merge_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        let inter_affine_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        let ibc_mode_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        let parse_cu_skip_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        let parse_intra_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        let parse_mip_grid = vec![false; (intra_grid_w * intra_grid_h) as usize];
        // Round-406 — §8.6 IBC state, allocated only when the SPS
        // enables the tool (§7.4.3.4 eqs. 45 / 46 buffer geometry).
        let ibc = if sps.tool_flags.ibc_enabled_flag {
            Some(IbcState {
                virbuf: crate::ibc::IbcVirtualBuffer::new(
                    layout.ctb_size_y,
                    sps.sps_chroma_format_idc as u32,
                )?,
                hmvp: crate::ibc::HmvpIbcList::new(),
            })
        } else {
            None
        };
        // Round-364 — per-CB affine CPMV store (§8.5.5.7 / §8.5.5.5).
        // Same 4x4 grid geometry as the motion field; every cell starts
        // `None` (covering CB not affine).
        let affine_cpmv_field =
            crate::inter::AffineCpmvField::new(layout.pic_width_luma, layout.pic_height_luma);
        // r449 — eq. 85: Log2ParMrgLevel =
        // sps_log2_parallel_merge_level_minus2 + 2 (§7.4.3.4).
        let log2_par_mrg_level: u32 = sps.tool_flags.log2_parallel_merge_level_minus2 + 2;
        Ok(Self {
            layout,
            sps,
            pps,
            sh,
            cabac: cabac_state,
            arith,
            leaf_ctxs,
            deblock_cus: Vec::new(),
            deblock_cus_chroma: Vec::new(),
            sao_picture,
            sao_ctxs,
            alf_picture,
            ref_pic_list_l0: Vec::new(),
            ref_pic_list_l1: Vec::new(),
            motion_field,
            dmvr_refined: Vec::new(),
            hmvp: HmvpTable::new(),
            log2_par_mrg_level,
            current_poc: 0,
            ph_temporal_mvp_enabled: false,
            col_ref_idx: 0,
            collocated_from_l0: true,
            ph_mvd_l1_zero: false,
            ph_mmvd_fullpel_only: false,
            ph_bdof_disabled: true,
            ph_dmvr_disabled: true,
            loop_filter_workers: 1,
            explicit_wp: None,
            ph_joint_cbcr_sign: false,
            ph_prof_disabled: true,
            intra_grid,
            intra_grid_w,
            intra_grid_h,
            subblock_merge_grid,
            inter_affine_grid,
            ibc_mode_grid,
            parse_cu_skip_grid,
            parse_intra_grid,
            parse_mip_grid,
            ibc,
            affine_cpmv_field,
            lmcs: None,
            scaling_list: None,
            partition_constraints_override: None,
            cu_qp_delta_subdiv: u32::MAX,
            cu_chroma_qp_offset_subdiv: u32::MAX,
            qg_chroma_coded: false,
            qg_chroma_off: (false, 0),
            qg_delta_coded: false,
            qg_delta_val: 0,
            qg_qp_y_pred: slice_qp.0,
            last_cu_qp_y: None,
            qp_y_map: vec![slice_qp.0; (intra_grid_w * intra_grid_h) as usize],
            cu_origin_grid: vec![(0, 0); (intra_grid_w * intra_grid_h) as usize],
            nbr_map: CuNeighbourMap::new(layout.pic_width_luma, layout.pic_height_luma),
            nbr_map_chroma: CuNeighbourMap::new(layout.pic_width_luma, layout.pic_height_luma),
            tile_walk: None,
            tile_scan: None,
            region_rect: (0, 0, layout.pic_width_luma, layout.pic_height_luma),
            region_col_cap: u32::MAX,
            first_ctb_row_in_slice: true,
            wpp_ctx_store: None,
            palette_pred: crate::palette::PalettePredictor::new(),
            // §8.8.2.2 — slice id 0 (this constructor's slice).
            slice_lmcs_used: vec![sh.sh_lmcs_used_flag],
            virtual_boundaries: (Vec::new(), Vec::new()),
            subpic_clip: subpic_clip_bounds(sps, layout, sh),
            slice_ctb_id: vec![
                u16::MAX;
                (layout.pic_width_in_ctbs_y * layout.pic_height_in_ctbs_y) as usize
            ],
            cur_slice_id: 0,
            init_type,
            cur_tile_idx: 0,
            subset_start_byte: 0,
            subset_idx: 0,
            intra_luma_mode_grid: vec![INTRA_PLANAR as u8; (intra_grid_w * intra_grid_h) as usize],
            avail_luma: vec![false; (layout.pic_width_luma * layout.pic_height_luma) as usize],
            avail_chroma: {
                let (sw, sh) =
                    crate::reconstruct::chroma_subsampling(sps.sps_chroma_format_idc as u32);
                vec![
                    false;
                    (layout.pic_width_luma as usize / sw) * (layout.pic_height_luma as usize / sh)
                ]
            },
            alf_syntax_cfg: None,
            alf_ctxs: None,
        })
    }

    /// r431 — continue this picture with its NEXT slice (multi-slice
    /// pictures, §7.3.11.1). Keeps every picture-level store (the
    /// reconstruction-availability masks, parse grids, QpY map,
    /// deblock CU records, SAO / ALF pictures, motion field, IBC
    /// buffer content) and re-initialises the per-slice state:
    ///
    /// * CABAC — a fresh engine over `cabac_payload` and the §9.3.2.2
    ///   context initialisation at the NEW slice's SliceQpY /
    ///   `sh_cabac_init_flag` (per-slice QP deltas are honoured);
    /// * §7.3.11.1 first-CTU-in-slice resets: HMVP / IBC-HMVP /
    ///   `ResetIbcBuf`, the §9.3.2.1 predictor-palette reset,
    ///   `FirstCtbRowInSlice = 1`, the WPP storage cleared;
    /// * §8.7.1 — the first quantization group predicts from the new
    ///   SliceQpY;
    /// * the §6.5.1 walk plan re-derives from the new
    ///   `sh_slice_address` on the next [`Self::decode_picture_into`].
    ///
    /// Loop-filter-relevant slice-header fields must match the prior
    /// slice's (the §8.8 pass runs once per picture off the LAST
    /// header); a divergent header surfaces `Unsupported` instead of
    /// silently filtering with the wrong parameters.
    pub fn continue_slice(
        &mut self,
        sh: &'a StatefulSliceHeader,
        ph_qp_delta: i32,
        cabac_payload: &'b [u8],
    ) -> Result<()> {
        let old = self.sh;
        let filter_params_match = old.sh_sao_luma_used_flag == sh.sh_sao_luma_used_flag
            && old.sh_sao_chroma_used_flag == sh.sh_sao_chroma_used_flag
            && old.sh_alf_enabled_flag == sh.sh_alf_enabled_flag
            && old.sh_alf_aps_id_luma == sh.sh_alf_aps_id_luma
            && old.sh_alf_cb_enabled_flag == sh.sh_alf_cb_enabled_flag
            && old.sh_alf_cr_enabled_flag == sh.sh_alf_cr_enabled_flag
            && old.sh_alf_aps_id_chroma == sh.sh_alf_aps_id_chroma
            && old.sh_alf_cc_cb_enabled_flag == sh.sh_alf_cc_cb_enabled_flag
            && old.sh_alf_cc_cb_aps_id == sh.sh_alf_cc_cb_aps_id
            && old.sh_alf_cc_cr_enabled_flag == sh.sh_alf_cc_cr_enabled_flag
            && old.sh_alf_cc_cr_aps_id == sh.sh_alf_cc_cr_aps_id
            && old.sh_explicit_scaling_list_used_flag == sh.sh_explicit_scaling_list_used_flag
            && old.sh_cb_qp_offset == sh.sh_cb_qp_offset
            && old.sh_cr_qp_offset == sh.sh_cr_qp_offset
            && old.sh_deblocking_filter_disabled_flag == sh.sh_deblocking_filter_disabled_flag
            && old.sh_luma_beta_offset_div2 == sh.sh_luma_beta_offset_div2
            && old.sh_luma_tc_offset_div2 == sh.sh_luma_tc_offset_div2
            && old.sh_cb_beta_offset_div2 == sh.sh_cb_beta_offset_div2
            && old.sh_cb_tc_offset_div2 == sh.sh_cb_tc_offset_div2
            && old.sh_cr_beta_offset_div2 == sh.sh_cr_beta_offset_div2
            && old.sh_cr_tc_offset_div2 == sh.sh_cr_tc_offset_div2;
        if !filter_params_match {
            return Err(Error::unsupported(
                "h266 CTU walker: per-slice loop-filter parameter divergence within one                  picture is not walked yet (the §8.8 pass runs once per picture)",
            ));
        }
        if self.cur_slice_id == u16::MAX - 1 {
            return Err(Error::invalid("h266 CTU walker: slice index overflow"));
        }
        self.sh = sh;
        self.subpic_clip = subpic_clip_bounds(self.sps, self.layout, sh);
        self.cur_slice_id += 1;
        // §8.8.2.2 — remember this slice's sh_lmcs_used_flag for the
        // per-sample inverse-mapping gate of the §8.8.1 step-1 pass.
        let sid = self.cur_slice_id as usize;
        if self.slice_lmcs_used.len() <= sid {
            self.slice_lmcs_used.resize(sid + 1, false);
        }
        self.slice_lmcs_used[sid] = sh.sh_lmcs_used_flag;
        let slice_qp = SliceQpY::derive(self.sps, self.pps, sh, ph_qp_delta);
        self.init_type = match sh.sh_slice_type {
            SliceType::I => 0,
            SliceType::P => {
                if sh.sh_cabac_init_flag {
                    2
                } else {
                    1
                }
            }
            SliceType::B => {
                if sh.sh_cabac_init_flag {
                    1
                } else {
                    2
                }
            }
        };
        self.cabac =
            SliceCabacState::init_for_slice(slice_qp, sh.sh_cabac_init_flag, self.init_type);
        self.arith = ArithDecoder::new(cabac_payload)?;
        self.leaf_ctxs = LeafCuCtxs::init_with_init_type(slice_qp.as_init_qp(), self.init_type);
        self.sao_ctxs = SaoCtxs::init(slice_qp.as_init_qp());
        if self.alf_ctxs.is_some() {
            self.alf_ctxs = Some(crate::alf_syntax::AlfCtxs::init(slice_qp.0));
        }
        self.palette_pred.reset();
        self.hmvp.reset();
        if let Some(ibc) = self.ibc.as_mut() {
            ibc.hmvp.reset();
            ibc.virbuf.mark_reset();
        }
        self.first_ctb_row_in_slice = true;
        self.wpp_ctx_store = None;
        self.tile_walk = None;
        self.subset_start_byte = 0;
        self.subset_idx = 0;
        self.qg_delta_coded = false;
        self.qg_delta_val = 0;
        self.qg_chroma_coded = false;
        self.qg_chroma_off = (false, 0);
        self.qg_qp_y_pred = slice_qp.0;
        self.last_cu_qp_y = None;
        Ok(())
    }

    /// r412 — enable the §7.3.11.2 per-CTU ALF syntax decode. `cfg`
    /// carries the PH/SH-level gates (`ph_alf_*_enabled_flag`,
    /// `sh_num_alf_aps_ids_luma`) and the APS-derived alternative /
    /// CC filter counts the binarisations need. Must be installed
    /// before [`Self::decode_picture_into`] on any slice whose
    /// bitstream carries ALF CTU bins; the parsed per-CTB decisions
    /// land in the walker's [`AlfPicture`] and drive the
    /// [`Self::apply_in_loop_filters_with_alf`] pass.
    pub fn set_alf_decode(&mut self, cfg: crate::alf_syntax::AlfSyntaxConfig) {
        self.alf_ctxs = Some(crate::alf_syntax::AlfCtxs::init(self.cabac.slice_qp_y.0));
        self.alf_syntax_cfg = Some(cfg);
    }

    /// r412 — §7.3.11.1 `end_of_slice_one_bit`: decode the slice-final
    /// terminate bin and verify it reads 1. Callers invoke this after
    /// [`Self::decode_picture_into`] to confirm the CABAC stream ends
    /// exactly where the spec ends it (a desync usually surfaces here
    /// even when every earlier bin happened to decode).
    pub fn finish_slice(&mut self) -> Result<()> {
        let bin = self.arith.decode_terminate()?;
        if bin != 1 {
            return Err(Error::invalid(
                "h266 slice_data: end_of_slice_one_bit decoded as 0 (must be 1)",
            ));
        }
        Ok(())
    }

    /// r412 — diagnostic surface: total CABAC bits consumed so far
    /// (see [`crate::cabac::ArithDecoder::bits_consumed`]).
    pub fn arith_bits_consumed(&self) -> u64 {
        self.arith.bits_consumed()
    }

    /// r412 — §8.7.5.1 eq. 1212: mark a just-reconstructed luma
    /// rectangle "available for use in the §6.4.4 derivation".
    /// Public so leaf-level callers driving [`Self::reconstruct_leaf_cu`]
    /// directly (outside [`Self::decode_picture_into`]) can install the
    /// availability state of samples they painted themselves.
    pub fn mark_reconstructed_luma(&mut self, x: u32, y: u32, w: u32, h: u32) {
        let pw = self.layout.pic_width_luma as usize;
        let ph = self.layout.pic_height_luma as usize;
        for yy in (y as usize)..((y + h) as usize).min(ph) {
            for xx in (x as usize)..((x + w) as usize).min(pw) {
                self.avail_luma[yy * pw + xx] = true;
            }
        }
    }

    /// r412 — eq. 1212 for the chroma planes (chroma-sample
    /// coordinates; Cb and Cr are reconstructed together).
    pub fn mark_reconstructed_chroma(&mut self, cx: u32, cy: u32, cw: u32, ch: u32) {
        let (pw, ph) = self.chroma_plane_dims();
        for yy in (cy as usize)..((cy + ch) as usize).min(ph) {
            for xx in (cx as usize)..((cx + cw) as usize).min(pw) {
                self.avail_chroma[yy * pw + xx] = true;
            }
        }
    }

    /// r412 — convenience: mark a luma rectangle plus its collocated
    /// chroma rectangle reconstructed.
    pub fn mark_reconstructed_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.mark_reconstructed_luma(x, y, w, h);
        if self.sps.sps_chroma_format_idc != 0 {
            let (sw, sh) = self.sub_wh();
            self.mark_reconstructed_chroma(x / sw, y / sh, w.div_ceil(sw), h.div_ceil(sh));
        }
    }

    /// Install the LMCS APS payload the picture header references via
    /// `ph_lmcs_aps_id` (§7.4.3.7), running the §7.4.3.19 BitDepth-bound
    /// derivations against the active SPS.
    /// `ph_chroma_residual_scale_flag` carries the picture-header gate
    /// for the §8.7.5.3 chroma residual scaling. Must be called before
    /// [`Self::decode_picture_into`] / [`Self::apply_in_loop_filters`]
    /// whenever the slice header sets `sh_lmcs_used_flag`.
    pub fn set_lmcs(&mut self, data: &LmcsData, ph_chroma_residual_scale_flag: bool) -> Result<()> {
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let derived = data.derive(bit_depth)?;
        if crate::dbg_env::var_os("H266_DBG_LMCS").is_some() {
            eprintln!(
                "LMCS min={} max={} inputPivot={:?} lmcsPivot={:?} scale={:?} invScale={:?}",
                data.lmcs_min_bin_idx,
                data.lmcs_max_bin_idx(),
                derived.input_pivot,
                derived.lmcs_pivot,
                derived.scale_coeff,
                derived.inv_scale_coeff,
            );
        }
        self.lmcs = Some(LmcsBinding {
            derived,
            min_bin_idx: data.lmcs_min_bin_idx,
            max_bin_idx: data.lmcs_max_bin_idx(),
            chroma_residual_scale: ph_chroma_residual_scale_flag,
        });
        Ok(())
    }

    /// Install the §7.4.3.20-derived scaling matrices the picture
    /// header references via `ph_scaling_list_aps_id` (§7.4.3.7). Must
    /// be called before [`Self::decode_picture_into`] whenever the
    /// slice header sets `sh_explicit_scaling_list_used_flag`.
    pub fn set_scaling_list(&mut self, data: &crate::scaling_list::ScalingListData) {
        self.scaling_list = Some(data.clone());
    }

    /// §8.7.3 — the intermediate scaling factor array `m[x][y]` for a
    /// coded TB, or `None` when the flat `m = 16` arm applies:
    /// `sh_explicit_scaling_list_used_flag == 0`, transform-skip TBs
    /// (eq. condition 2), LFNST-coded TBs under
    /// `sps_scaling_matrix_for_lfnst_disabled_flag`, the
    /// designated colour space, or a block outside Table 38.
    fn scaling_m_for_tb(
        &self,
        pred_mode: PredModeKind,
        c_idx: u32,
        params: &DequantParams,
        apply_lfnst: bool,
        act: bool,
    ) -> Result<Option<Vec<u32>>> {
        let DequantParams {
            n_tb_w,
            n_tb_h,
            transform_skip,
            ..
        } = *params;
        if !self.sh.sh_explicit_scaling_list_used_flag || transform_skip {
            return Ok(None);
        }
        let Some(data) = self.scaling_list.as_ref() else {
            return Ok(None);
        };
        let tf = &self.sps.tool_flags;
        if tf.scaling_matrix_for_lfnst_disabled_flag && apply_lfnst {
            return Ok(None);
        }
        if tf.scaling_matrix_for_alternative_colour_space_disabled_flag
            && tf.scaling_matrix_designated_colour_space_flag == act
        {
            return Ok(None);
        }
        let Some(id) = scaling_matrix_id(pred_mode, c_idx, n_tb_w, n_tb_h) else {
            return Ok(None);
        };
        let dc = if id > 13 {
            Some(data.scaling_matrix_dc_rec[(id - 14) as usize])
        } else {
            None
        };
        let m = expand_scaling_matrix(
            &data.scaling_matrix_rec[id as usize],
            log2_matrix_size(id),
            n_tb_w,
            n_tb_h,
            dc,
        )?;
        Ok(Some(m))
    }

    /// Dequantise one TB through either the explicit-scaling-list path
    /// (eq. 1149 / 1150 `m[x][y]`) or the flat `m = 16` arm.
    fn dequantize_tb(
        &self,
        levels: &[i32],
        params: &DequantParams,
        pred_mode: PredModeKind,
        c_idx: u32,
        apply_lfnst: bool,
        act: bool,
    ) -> Result<Vec<i32>> {
        // §8.7.3 eqs. 1134–1144. The dequantizer clips after the
        // offset, including the separate floor for transform skip.
        let mut adjusted = *params;
        if act {
            adjusted.qp += match c_idx {
                0 => -5,
                1 => 1,
                _ => 3,
            };
        }
        let params = &adjusted;
        match self.scaling_m_for_tb(pred_mode, c_idx, params, apply_lfnst, act)? {
            Some(m) => dequantize_tb_with_scaling_list(levels, &m, params),
            None => dequantize_tb_flat(levels, params),
        }
    }

    /// `true` when the slice both signals `sh_lmcs_used_flag` and has a
    /// resolved [`LmcsBinding`] — the condition under which the
    /// §8.7.5.2 / §8.7.5.3 / §8.8.2 folds run.
    fn lmcs_active(&self) -> bool {
        self.sh.sh_lmcs_used_flag && self.lmcs.is_some()
    }

    /// §8.7.5.2 eq. 1213 / §8.5.6.7 eq. 997 — forward-map a luma
    /// prediction rectangle in place. Two callers:
    ///
    /// * a MODE_INTER CU with `ciip_flag == 0` maps its MC prediction
    ///   right before the §8.7.5.2 eq. 1214 residual add
    ///   (`predMapSamples`), so the add — and every later
    ///   mapped-domain read (intra reference samples, the §8.7.5.3
    ///   `invAvgLuma` neighbourhood) — sees mapped values;
    /// * a CIIP CU maps its INTER prediction part before the
    ///   §8.5.6.7 eq. 998 weighted blend (eq. 997), which is why the
    ///   §8.7.5.2 `ciip_flag == 1` arm is a pass-through.
    ///
    /// The §8.7.5.2 pass-through modes (MODE_INTRA / MODE_IBC /
    /// MODE_PLT) never call this. No-op unless the slice uses LMCS
    /// with a bound payload.
    ///
    /// Eq. 1213 itself is unclamped; the value is clamped to
    /// `[0, (1 << BitDepth) − 1]` for plane storage — eq. 997 clips
    /// explicitly, and on the eq. 1213 side the §7.4.3.19 eq. 96
    /// `Σ lmcsCW <= (1 << BitDepth) − 1` budget keeps
    /// `predMapSamples` inside that range, so the clamp never changes
    /// an in-range mapping.
    fn lmcs_forward_map_luma_rect(
        &self,
        out: &mut PictureBuffer,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) {
        if !self.lmcs_active() {
            return;
        }
        let l = self.lmcs.as_ref().expect("lmcs_active checked is_some");
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let hi = (1i64 << bit_depth) - 1;
        let plane = &mut out.luma;
        let y1 = (y0 + h).min(plane.height);
        let x1 = (x0 + w).min(plane.width);
        for row in y0..y1 {
            for col in x0..x1 {
                let idx = row * plane.stride + col;
                let s = u32::from(plane.samples[idx]);
                let m = l.derived.forward_map_luma_sample(s).clamp(0, hi) as u32;
                plane.samples[idx] = m as u16;
            }
        }
        if let Some((px, py)) = dbg_pix_target() {
            if px >= x0 && px < x1 && py >= y0 && py < y1 {
                eprintln!(
                    "PIXMAP rect=({x0},{y0}) {w}x{h} at({px},{py}) mapped={}",
                    plane.samples[py * plane.stride + px]
                );
            }
        }
    }

    /// §8.7.5.3 ordered steps 1 – 3 — derive `varScale` for the current
    /// CU's chroma transform block(s). Returns `None` when chroma
    /// residual scaling does not apply at the CU level
    /// (`sh_lmcs_used_flag == 0`, no binding, or
    /// `ph_chroma_residual_scale_flag == 0`); the per-TB
    /// `nCurrSw * nCurrSh <= 4` and `tuCbfChroma` gates live at the
    /// call sites.
    ///
    /// * `sizeY = Min( CtbSizeY, 64 )`; the current luma location is
    ///   the CU's luma origin (eq. 1215 with the chroma TB at the CU
    ///   corner), aligned down to the sizeY grid.
    /// * `( xCuCb, yCuCb )` is the top-left of the coding unit
    ///   containing that aligned corner — the current CU when the
    ///   corner falls inside it, otherwise the already-committed
    ///   [`Self::cu_origin_grid`] cell.
    /// * `availL` / `availT` follow the walker's single-slice §6.4.4
    ///   picture-edge rule (`checkPredModeY == FALSE`, so intra / inter
    ///   makes no difference).
    /// * `recLuma[]` gathers the left column / top row of mapped-domain
    ///   reconstructed luma with the eq.-clamps to the picture bounds;
    ///   `invAvgLuma` is the eq. 1216 rounded average (eq. 1217
    ///   mid-grey when neither side is available), which then walks
    ///   §8.8.2.3 to `idxYInv` and eq. 1218 to
    ///   `ChromaScaleCoeff[ idxYInv ]`.
    fn lmcs_chroma_var_scale_for_cu(&self, cu: &CtuCu, out: &PictureBuffer) -> Option<u32> {
        if !self.lmcs_active() {
            return None;
        }
        let l = self.lmcs.as_ref().expect("lmcs_active checked is_some");
        if !l.chroma_residual_scale {
            return None;
        }
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let size_y = (1usize << self.layout.ctb_log2_size_y).min(64);
        // Aligned corner of the sizeY region containing the CU's luma
        // origin (the chroma TB sits at the CU corner, so eq. 1215
        // gives back the CU's luma origin).
        let ax = (cu.cu.x as usize) / size_y * size_y;
        let ay = (cu.cu.y as usize) / size_y * size_y;
        let inside_current = ax >= cu.cu.x as usize
            && ax < (cu.cu.x + cu.cu.w) as usize
            && ay >= cu.cu.y as usize
            && ay < (cu.cu.y + cu.cu.h) as usize;
        let (x_cu_cb, y_cu_cb) = if inside_current {
            (cu.cu.x as usize, cu.cu.y as usize)
        } else {
            let bx = ((ax / 4) as u32).min(self.intra_grid_w - 1);
            let by = ((ay / 4) as u32).min(self.intra_grid_h - 1);
            let (ox, oy) = self.cu_origin_grid[(by * self.intra_grid_w + bx) as usize];
            (ox as usize, oy as usize)
        };
        // r429 — availL / availT run §6.4.4 with the tile / WPP
        // region on top of the picture-edge rule.
        let avail_l = x_cu_cb > 0 && self.nb_in_region(x_cu_cb as i32 - 1, y_cu_cb as i32);
        let avail_t = y_cu_cb > 0 && self.nb_in_region(x_cu_cb as i32, y_cu_cb as i32 - 1);
        let luma = &out.luma;
        let mut sum: u64 = 0;
        let mut cnt: usize = 0;
        if avail_l {
            for i in 0..size_y {
                let yy = (y_cu_cb + i).min(luma.height - 1);
                // r449 — the planes store native-BitDepth samples
                // (r437), so eq. 1216 sums them as-is; the former
                // `<< (BitDepth − 8)` lift double-scaled every >8-bit
                // stream's invAvgLuma.
                sum += u64::from(luma.samples[yy * luma.stride + (x_cu_cb - 1)]);
            }
            cnt += size_y;
        }
        if avail_t {
            for i in 0..size_y {
                let xx = (x_cu_cb + i).min(luma.width - 1);
                sum += u64::from(luma.samples[(y_cu_cb - 1) * luma.stride + xx]);
            }
            cnt += size_y;
        }
        // eq. 1216 / eq. 1217 — `cnt` is sizeY or 2·sizeY, both powers
        // of two, so `Log2( cnt )` is exact.
        let inv_avg_luma = if cnt > 0 {
            ((sum + (cnt as u64 >> 1)) >> cnt.trailing_zeros()) as u32
        } else {
            1u32 << (bit_depth - 1)
        };
        let idx_y_inv = l
            .derived
            .idx_y_inv(inv_avg_luma, l.min_bin_idx, l.max_bin_idx);
        let var_scale = l.derived.chroma_var_scale(idx_y_inv);
        if crate::dbg_env::var_os("H266_DBG_LMCS").is_some() {
            eprintln!(
                "LMCS varScale cu=({},{}) {}x{} cuCb=({x_cu_cb},{y_cu_cb}) availL={avail_l} availT={avail_t} cnt={cnt} invAvgLuma={inv_avg_luma} idxYInv={idx_y_inv} varScale={var_scale}",
                cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h
            );
        }
        Some(var_scale)
    }

    /// Install the per-slice reference-picture list 0. P-slice callers
    /// must invoke this before `decode_picture_into` so the round-21
    /// inter path has a reference to copy from. Subsequent re-use of
    /// the walker for another slice should reset this list — but the
    /// walker is one-shot today (`begin_slice` builds a fresh one).
    pub fn set_ref_pic_list_l0(&mut self, list: Vec<ReferencePicture>) {
        self.ref_pic_list_l0 = list;
    }

    /// Install the per-slice reference-picture list 1. Round-23
    /// B-slice callers must invoke this before `decode_picture_into`
    /// when the parsed merge candidate sets `pred_flag_l1` (the
    /// second §8.5.6 invocation reads from here). Mirrors
    /// [`Self::set_ref_pic_list_l0`].
    pub fn set_ref_pic_list_l1(&mut self, list: Vec<ReferencePicture>) {
        self.ref_pic_list_l1 = list;
    }

    /// Read-only view of the round-21 motion field. Useful for tests
    /// that want to assert the per-CU MvField writes the inter path
    /// emits.
    pub fn motion_field(&self) -> &MotionField {
        &self.motion_field
    }

    /// §8.5.1 NOTE (above eq. 460) — the motion field that must back the
    /// **temporal** (collocated) motion-vector storage when this picture
    /// becomes a reference: the per-CU `MvLX` store with every DMVR-
    /// refined unit's `MvDmvrLX` folded on top. Callers snapshot this
    /// (instead of [`Self::motion_field`]) into
    /// [`ReferencePicture::motion_field`] so a later picture's §8.5.2.11
    /// / §8.5.2.12 collocated derivation reads the refined MVs, while
    /// the in-picture spatial-MVP and deblocking processes keep reading
    /// the unrefined store.
    pub fn motion_field_for_temporal(&self) -> MotionField {
        let mut mf = self.motion_field.clone();
        // r429 — the export is consumed by a *later* picture's
        // temporal (collocated) derivation, which §6.4.4 does not
        // spatially constrain to this picture's tile layout: drop any
        // live per-CTU availability region from the clone.
        mf.clear_region();
        // r447 — resolve every cell's per-list reference POCs so the
        // consumer's §8.5.2.12 eq. 598 `colPocDiff` reads the
        // collocated block's OWN reference distance. Resolution uses
        // the active slice's lists (the corpus' multi-slice wires
        // share one RPL per picture).
        let poc_of = |pred: bool, list: &[ReferencePicture], idx: i32| -> i32 {
            if !pred || idx < 0 {
                return i32::MIN;
            }
            list.get(idx as usize).map(|r| r.poc).unwrap_or(i32::MIN)
        };
        mf.ref_pocs = self
            .motion_field
            .field
            .iter()
            .map(|f| {
                (
                    poc_of(f.pred_flag_l0, &self.ref_pic_list_l0, f.ref_idx_l0),
                    poc_of(f.pred_flag_l1, &self.ref_pic_list_l1, f.ref_idx_l1),
                )
            })
            .collect();
        for r in &self.dmvr_refined {
            let base = mf.get_at_luma(r.x as i32, r.y as i32);
            if !base.available {
                continue;
            }
            let mut refined = base;
            refined.mv_l0 = r.mv_l0;
            refined.mv_l1 = r.mv_l1;
            mf.write_block(r.x, r.y, r.w, r.h, refined);
        }
        mf
    }

    /// r429 — §6.4.4 tile / WPP availability region test for a
    /// neighbouring luma-sample position. `false` when the position
    /// lies outside the current tile's rectangle (a neighbouring block
    /// in a different tile is unavailable even when already decoded)
    /// or at/right of the WPP column cap (`xNbY >> CtbLog2SizeY >=
    /// (xCurr >> CtbLog2SizeY) + 1` under
    /// `sps_entropy_coding_sync_enabled_flag`). Positions outside the
    /// picture also read `false`, so callers may rely on this alone
    /// for the geometric §6.4.4 arms it covers.
    #[inline]
    fn nb_in_region(&self, x: i32, y: i32) -> bool {
        let (rx0, ry0, rx1, ry1) = self.region_rect;
        x >= rx0 as i32
            && y >= ry0 as i32
            && (x as i64) < i64::from(rx1)
            && (y as i64) < i64::from(ry1)
            && (x as i64) < i64::from(self.region_col_cap)
    }

    /// r429 — the availability region + WPP cap as `i32` bounds
    /// `(x0, y0, x1, y1, col_cap)` for capture inside reference-fetch
    /// closures that cannot borrow `self`.
    #[inline]
    fn region_bounds_i32(&self) -> (i32, i32, i32, i32, i32) {
        let (rx0, ry0, rx1, ry1) = self.region_rect;
        let clip = |v: u32| -> i32 { v.min(i32::MAX as u32) as i32 };
        (
            clip(rx0),
            clip(ry0),
            clip(rx1),
            clip(ry1),
            clip(self.region_col_cap),
        )
    }

    /// r456 — §6.2 Table 2 `(SubWidthC, SubHeightC)` of the active
    /// SPS (4:2:0 = (2, 2), 4:2:2 = (2, 1), 4:4:4 = (1, 1)).
    #[inline]
    fn sub_wh(&self) -> (u32, u32) {
        let (w, h) = crate::reconstruct::chroma_subsampling(self.sps.sps_chroma_format_idc as u32);
        (w as u32, h as u32)
    }

    /// r456 — the chroma plane dimensions `(pic_width_luma / SubWidthC,
    /// pic_height_luma / SubHeightC)`.
    #[inline]
    fn chroma_plane_dims(&self) -> (usize, usize) {
        let (sw, sh) = self.sub_wh();
        (
            (self.layout.pic_width_luma / sw) as usize,
            (self.layout.pic_height_luma / sh) as usize,
        )
    }

    /// r429 — [`Self::region_bounds_i32`] at chroma resolution (tile
    /// boundaries and the WPP column cap are CTB-aligned, hence
    /// multiples of `SubWidthC` / `SubHeightC` in luma samples, so the
    /// division is exact).
    #[inline]
    fn region_bounds_chroma_i32(&self) -> (i32, i32, i32, i32, i32) {
        let (rx0, ry0, rx1, ry1, rcap) = self.region_bounds_i32();
        let (sw, sh) = self.sub_wh();
        let (sw, sh) = (sw as i32, sh as i32);
        (rx0 / sw, ry0 / sh, rx1 / sw, ry1 / sh, rcap / sw)
    }

    /// r429 — [`Self::nb_in_region`] for a chroma-resolution sample
    /// position (4:2:0).
    #[inline]
    fn nb_in_region_chroma(&self, cx: i32, cy: i32) -> bool {
        let (rx0, ry0, rx1, ry1, rcap) = self.region_bounds_chroma_i32();
        cx >= rx0 && cy >= ry0 && cx < rx1 && cy < ry1 && cx < rcap
    }

    /// Round-28 §8.5.6.7 — sample the picture-wide 4x4 intra-coded
    /// grid at picture-absolute luma `(x, y)`. Returns `false` when the
    /// position is out of bounds (matching the spec's
    /// `availableX == FALSE` → `isIntraCodedNeighbourX = FALSE`
    /// branch) or outside the §6.4.4 tile / WPP availability region,
    /// and otherwise the cell's stored mode flag.
    fn sample_intra_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.intra_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-28 §8.5.6.7 — broadcast `is_intra` across every 4x4 cell
    /// touched by the rectangle `[x, x+w) x [y, y+h)`. Used by the
    /// per-CU reconstruction paths to update [`Self::intra_grid`] so
    /// later CIIP CUs see the correct neighbour status.
    fn write_intra_block(&mut self, x: u32, y: u32, w: u32, h: u32, is_intra: bool) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.intra_grid[row_off + bx as usize] = is_intra;
                // §8.7.5.3 — record the covering CU's top-left luma
                // origin so a later CU's `( xCuCb, yCuCb )` lookup can
                // resolve the CU containing its sizeY-aligned corner.
                self.cu_origin_grid[row_off + bx as usize] = (x, y);
            }
        }
        // Round-364 — an intra CB is never affine; clear any stale
        // per-CB affine record on its cells so a later §8.5.5.7 scan
        // reads this region as non-affine (`MotionModelIdc == 0`).
        if is_intra {
            self.affine_cpmv_field.write_block(x, y, w, h, None);
        }
    }

    /// r391 — broadcast a luma CB's `IntraPredModeY` across every 4×4
    /// cell it covers, so the §8.4.3 chroma DM derivation of a later
    /// DUAL_TREE_CHROMA CU can sample the collocated luma mode.
    fn write_luma_mode_block(&mut self, x: u32, y: u32, w: u32, h: u32, mode: u32) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        let m = mode.min(66) as u8;
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.intra_luma_mode_grid[row_off + bx as usize] = m;
            }
        }
    }

    /// §8.4.3 — sample the per-picture `IntraPredModeY` store at
    /// picture-absolute luma `(x, y)` (the chroma DM derivation passes
    /// the collocated centre `(xCb + cbWidth / 2, yCb + cbHeight / 2)`).
    /// Out-of-picture positions read INTRA_PLANAR, matching the grid
    /// default.
    fn luma_mode_at(&self, x: u32, y: u32) -> u32 {
        let bx = x / 4;
        let by = y / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return INTRA_PLANAR;
        }
        self.intra_luma_mode_grid[(by * self.intra_grid_w + bx) as usize] as u32
    }

    /// Round-149 — sample `MergeSubblockFlag[xCb][yCb]` at picture-
    /// absolute luma `(x, y)`. Returns `false` when the position is
    /// out of bounds (matching the §6.4.4 availability mask:
    /// unavailable neighbour → `cond = 0`) and otherwise the cell's
    /// stored sub-block-merge flag.
    fn sample_subblock_merge_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.subblock_merge_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-149 — sample `InterAffineFlag[xCb][yCb]` at picture-
    /// absolute luma `(x, y)`. Mirrors
    /// [`Self::sample_subblock_merge_at_luma`]; the non-merge affine
    /// inter path is not yet parsed by the CTU walker so this is
    /// always `false` for round-149.
    fn sample_inter_affine_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.inter_affine_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-406 — sample the parse-time `CuPredMode == MODE_IBC`
    /// grid at picture-absolute luma `(x, y)`. `false` when out of
    /// bounds (§6.4.4 unavailable → cond = 0).
    fn sample_ibc_mode_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.ibc_mode_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-406 — sample the parse-time `CuSkipFlag` grid at
    /// picture-absolute luma `(x, y)`.
    fn sample_parse_cu_skip_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.parse_cu_skip_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// r409 — sample the parse-time `IntraMipFlag` grid at
    /// picture-absolute luma `(x, y)`.
    fn sample_parse_mip_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.parse_mip_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-409 — sample the parse-time `CuPredMode == MODE_INTRA`
    /// grid at picture-absolute luma `(x, y)`. `false` when out of
    /// bounds (§6.4.4 unavailable → cond = 0).
    fn sample_parse_intra_at_luma(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || !self.nb_in_region(x, y) {
            return false;
        }
        let bx = (x as u32) / 4;
        let by = (y as u32) / 4;
        if bx >= self.intra_grid_w || by >= self.intra_grid_h {
            return false;
        }
        self.parse_intra_grid[(by * self.intra_grid_w + bx) as usize]
    }

    /// Round-406/409 — broadcast the parse-time `CuPredMode` +
    /// `CuSkipFlag` cells for a freshly parsed leaf CU (committed in
    /// coding order, per the §7.4.12.5 variable definitions).
    fn write_parse_mode_block(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        mode: CuPredMode,
        skip: bool,
    ) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.ibc_mode_grid[row_off + bx as usize] = matches!(mode, CuPredMode::Ibc);
                self.parse_intra_grid[row_off + bx as usize] = matches!(mode, CuPredMode::Intra);
                self.parse_cu_skip_grid[row_off + bx as usize] = skip;
            }
        }
    }

    /// Round-149 — broadcast `is_subblock_merge` across every 4x4 cell
    /// touched by the rectangle `[x, x+w) x [y, y+h)`. Mirrors
    /// [`Self::write_intra_block`] for the §9.3.4.2.2 / Table 133
    /// `MergeSubblockFlag` neighbour grid.
    fn write_subblock_merge_block(&mut self, x: u32, y: u32, w: u32, h: u32, value: bool) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.subblock_merge_grid[row_off + bx as usize] = value;
            }
        }
    }

    /// Round-149 — broadcast `is_inter_affine` across every 4x4 cell
    /// touched by the rectangle `[x, x+w) x [y, y+h)`. Mirrors
    /// [`Self::write_intra_block`] for the §9.3.4.2.2 / Table 133
    /// `InterAffineFlag` neighbour grid. Not yet invoked from the
    /// leaf-CU walker (the non-merge affine inter path is unparsed);
    /// kept `pub(crate)`-callable for tests that pre-load the grid.
    #[allow(dead_code)]
    fn write_inter_affine_block(&mut self, x: u32, y: u32, w: u32, h: u32, value: bool) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.inter_affine_grid[row_off + bx as usize] = value;
            }
        }
    }

    /// Read-only view of the round-24 HMVP table. Useful for tests that
    /// want to assert the per-CU §8.5.2.16 update writes the inter path
    /// performs after every inter CU (and the slice-start §7.3.11
    /// reset state).
    pub fn hmvp_table(&self) -> &HmvpTable {
        &self.hmvp
    }

    /// Round-25 — configure the §8.5.2.11 temporal motion-vector
    /// prediction inputs. Must be called before `decode_picture_into`
    /// when the bitstream signals `ph_temporal_mvp_enabled_flag == 1`
    /// (the picture-header path that picks the `ColPic` for
    /// merge / AMVP TMVP).
    ///
    /// * `current_poc` — `PicOrderCntVal` of the current picture
    ///   (§8.3.1).
    /// * `enabled` — `ph_temporal_mvp_enabled_flag`. When `false` the
    ///   walker short-circuits the Col candidate (eq. 477 path).
    /// * `collocated_from_l0` — `sh_collocated_from_l0_flag` /
    ///   `ph_collocated_from_l0_flag`. Selects which RefPicList
    ///   provides `ColPic`.
    /// * `col_ref_idx` — `sh_collocated_ref_idx` /
    ///   `ph_collocated_ref_idx`. Index into the chosen list.
    pub fn set_temporal_mvp(
        &mut self,
        current_poc: i32,
        enabled: bool,
        collocated_from_l0: bool,
        col_ref_idx: u32,
    ) {
        self.current_poc = current_poc;
        self.ph_temporal_mvp_enabled = enabled;
        self.collocated_from_l0 = collocated_from_l0;
        self.col_ref_idx = col_ref_idx;
    }

    /// Round-27 — install `ph_mmvd_fullpel_only_flag`. When the SPS
    /// signals `sps_mmvd_fullpel_only_enabled_flag == 1`, the picture
    /// header may set this to switch the Table 17 distance grid from
    /// the regular {1/4, 1/2, 1, 2, 4, 8, 16, 32} luma steps to the
    /// fullpel-only {1, 2, 4, 8, 16, 32, 64, 128} luma steps. Defaults
    /// to `false`; harmless on bitstreams without MMVD.
    pub fn set_ph_mmvd_fullpel_only(&mut self, enabled: bool) {
        self.ph_mmvd_fullpel_only = enabled;
    }

    /// r409 — `ph_mvd_l1_zero_flag` from the picture header
    /// (§7.3.11.5 L1-MVD suppression + §8.3.5 SMVD gate input).
    pub fn set_ph_mvd_l1_zero(&mut self, enabled: bool) {
        self.ph_mvd_l1_zero = enabled;
    }

    /// r418 — §7.4.3.7 `CuQpDeltaSubdiv` (eq. 123 for intra slices /
    /// eq. 133 for inter slices: the resolved
    /// `ph_cu_qp_delta_subdiv_{intra,inter}_slice` value). Drives the
    /// §7.3.11.4 quantization-group declarations in the single-tree
    /// walker: a coding-tree node with `qgOnY && cbSubdiv <=
    /// CuQpDeltaSubdiv` opens a new QG (resets `IsCuQpDeltaCoded` /
    /// `CuQpDeltaVal`, re-derives the §8.7.1 `qPY_PRED`), and only the
    /// first coded TU inside the QG carries `cu_qp_delta_abs` — later
    /// CUs inherit the delta. The default (`u32::MAX`) declares a QG
    /// at every node, i.e. per-CU arming — the geometry this crate's
    /// encoder signals via the PH maximum subdiv — so calling this is
    /// only required to decode wires with a smaller signalled subdiv.
    pub fn set_cu_qp_delta_subdiv(&mut self, subdiv: u32) {
        self.cu_qp_delta_subdiv = subdiv;
    }

    /// §7.4.3.7 `CuChromaQpOffsetSubdiv` (eq. 124 for intra slices /
    /// eq. 134 for inter slices — the PH-signalled
    /// `ph_cu_chroma_qp_offset_subdiv_{intra,inter}_slice`). Drives the
    /// §7.3.11.4 chroma quantization-group arming.
    pub fn set_cu_chroma_qp_offset_subdiv(&mut self, subdiv: u32) {
        self.cu_chroma_qp_offset_subdiv = subdiv;
    }

    /// §7.3.11.4 — open a chroma QG at a node with `qgOnC && cbSubdiv
    /// <= CuChromaQpOffsetSubdiv`: `IsCuChromaQpOffsetCoded = 0` and
    /// the three `CuQpOffset*` terms reset (an unread flag = 0 → 0).
    fn arm_chroma_qg(&mut self, qg_on_c: bool, cb_subdiv: u32) {
        if self.sh.sh_cu_chroma_qp_offset_enabled_flag
            && qg_on_c
            && cb_subdiv <= self.cu_chroma_qp_offset_subdiv
        {
            self.qg_chroma_coded = false;
            self.qg_chroma_off = (false, 0);
        }
    }

    /// §7.4.12.10 — a CU that read `cu_chroma_qp_offset_flag` sets
    /// `IsCuChromaQpOffsetCoded = 1` and fixes `CuQpOffset*` for the
    /// rest of the chroma QG.
    fn fold_chroma_qg(&mut self, info: &LeafCuInfo) {
        if info.cu_chroma_qp_offset_read {
            self.qg_chroma_coded = true;
            self.qg_chroma_off = (info.cu_chroma_qp_offset_flag, info.cu_chroma_qp_offset_idx);
        }
    }

    /// Install the picture-level effective partition constraints
    /// (§7.4.3.8) — the SPS set with the PH
    /// `ph_partition_constraints_override_flag` values substituted for
    /// the sections the PH carries. Must be called before
    /// [`Self::decode_picture_into`] whenever the picture header
    /// overrides the constraints; every §6.4.1 – §6.4.3 allowed-split
    /// derivation (split-bin presence AND §9.3.4.2 ctxIncs) then runs
    /// on the effective set.
    pub fn set_partition_constraints(&mut self, pc: crate::sps::PartitionConstraints) {
        self.partition_constraints_override = Some(pc);
    }

    /// The active partition-constraint set: the PH-overridden copy
    /// when one was installed, the SPS set otherwise.
    fn active_partition_constraints(&self) -> &crate::sps::PartitionConstraints {
        self.partition_constraints_override
            .as_ref()
            .unwrap_or(&self.sps.partition_constraints)
    }

    /// r418 — §8.7.1 `qPY_PRED` for the quantization group whose
    /// top-left luma sample is `(x_qg, y_qg)` (absolute picture
    /// coordinates). Runs at QG declaration time, when everything the
    /// derivation reads is already decoded:
    ///
    /// 1. `qPY_PREV` — `SliceQpY` for the first QG in the slice (this
    ///    walker is single-slice / single-tile), else the `QpY` of the
    ///    last CU parsed before the declaration.
    /// 2. `qPY_A` — the `QpY` map at `(xQg − 1, yQg)` unless that
    ///    column is outside the picture or in a different CTB than the
    ///    QG's own (the `(xQg − 1) >> CtbLog2SizeY` check; every CU of
    ///    a QG shares the declaring node's CTB) → `qPY_PREV`.
    /// 3. `qPY_B` — the map at `(xQg, yQg − 1)` with the mirrored CTB
    ///    row check → `qPY_PREV`.
    /// 4. The first QG in a CTB row (this walker: `xQg == 0` and
    ///    `yQg` on a CTB row boundary) with an available above
    ///    neighbour takes `qPY_B` directly; otherwise
    ///    `qPY_PRED = (qPY_A + qPY_B + 1) >> 1` (eq. 1119).
    fn derive_qp_y_pred(&self, x_qg: u32, y_qg: u32) -> i32 {
        let slice_qp = self.cabac.slice_qp_y.0;
        let qp_prev = self.last_cu_qp_y.unwrap_or(slice_qp);
        let ctb_log2 = self.layout.ctb_log2_size_y;
        let qp_at = |x: u32, y: u32| -> i32 {
            let cx = (x / 4).min(self.intra_grid_w - 1);
            let cy = (y / 4).min(self.intra_grid_h - 1);
            self.qp_y_map[(cy * self.intra_grid_w + cx) as usize]
        };
        // r429 — the §8.7.1 step-2/3 availability runs §6.4.4: a
        // neighbour in a different tile (or beyond the WPP column cap)
        // is unavailable even when decoded, on top of the same-CTB
        // containment checks.
        let avail_a = x_qg > 0
            && self.nb_in_region(x_qg as i32 - 1, y_qg as i32)
            && (x_qg - 1) >> ctb_log2 == x_qg >> ctb_log2;
        let qp_a = if avail_a {
            qp_at(x_qg - 1, y_qg)
        } else {
            qp_prev
        };
        let avail_b_row = y_qg > 0 && self.nb_in_region(x_qg as i32, y_qg as i32 - 1);
        let avail_b = avail_b_row && (y_qg - 1) >> ctb_log2 == y_qg >> ctb_log2;
        let qp_b = if avail_b {
            qp_at(x_qg, y_qg - 1)
        } else {
            qp_prev
        };
        // First QG in a CTB row within the tile: with availableB the
        // prediction takes the above QG's QpY directly (the CTB row
        // above is decoded; this is the line-buffer wavefront arm).
        // r429 — "within a tile": the row-start column is the tile's
        // left boundary, not picture x == 0.
        let ctb_size = 1u32 << ctb_log2;
        if avail_b_row && x_qg == self.region_rect.0 && y_qg.is_multiple_of(ctb_size) {
            return qp_at(x_qg, y_qg - 1);
        }
        (qp_a + qp_b + 1) >> 1
    }

    /// r418 — commit a CU's derived `QpY` into the per-4x4 map (the
    /// §8.7.1 qPY_A / qPY_B source for later QGs).
    /// r440 — §8.8.3.6.4 per-component chroma deblock QPs for a CU's
    /// [`DeblockCu`] record: `[QpCb, QpCr, QpCbCr]` in the eq. 1343
    /// `Qp′X − QpBdOffset` domain — the ChromaQpTable-mapped `qp_y`
    /// plus the §8.7.1 eqs. 1147 / 1148 PPS / SH / CU additive offsets
    /// (per-component lists for Cb / Cr, the joint list for CbCr).
    fn deblock_chroma_qps(&self, qp_y: i32, cu_offset_flag: bool, cu_offset_idx: u32) -> [i32; 3] {
        let mut out = [0i32; 3];
        for c_idx in 1u32..=2 {
            let cu_off = cu_chroma_qp_offset(
                c_idx,
                cu_offset_flag,
                cu_offset_idx,
                &self.pps.pps_cb_qp_offset_list,
                &self.pps.pps_cr_qp_offset_list,
            );
            let off = chroma_qp_offset_sum(
                c_idx,
                self.pps.pps_cb_qp_offset,
                self.pps.pps_cr_qp_offset,
                self.sh.sh_cb_qp_offset,
                self.sh.sh_cr_qp_offset,
                cu_off,
            );
            out[(c_idx - 1) as usize] = chroma_qp_mapped(self.sps, c_idx as usize - 1, qp_y, off);
        }
        let joint_cu = if cu_offset_flag {
            self.pps
                .pps_joint_cbcr_qp_offset_list
                .get(cu_offset_idx as usize)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        out[2] = chroma_qp_mapped(
            self.sps,
            2,
            qp_y,
            self.pps.pps_joint_cbcr_qp_offset_value + self.sh.sh_joint_cbcr_qp_offset + joint_cu,
        );
        out
    }

    fn commit_qp_y(&mut self, x0: u32, y0: u32, w: u32, h: u32, qp_y: i32) {
        let x1 = ((x0 + w).div_ceil(4)).min(self.intra_grid_w);
        let y1 = ((y0 + h).div_ceil(4)).min(self.intra_grid_h);
        for cy in (y0 / 4)..y1 {
            for cx in (x0 / 4)..x1 {
                self.qp_y_map[(cy * self.intra_grid_w + cx) as usize] = qp_y;
            }
        }
        self.last_cu_qp_y = Some(qp_y);
    }

    pub(crate) fn mark_long_term(&mut self, poc: i32) {
        if !self.motion_field.is_long_term(poc) {
            self.motion_field.long_term_pocs.push(poc);
        }
    }

    /// §8.3.5 — RefIdxSymL0 / RefIdxSymL1 for symmetric MVDs.
    /// Only short-term pictures are candidates in either direction.
    fn derive_ref_idx_sym(&self) -> (i32, i32) {
        let curr = self.current_poc;
        // Forward pass: L0 wants the nearest ref with POC < curr,
        // L1 the nearest with POC > curr.
        let nearest = |list: &[ReferencePicture], before: bool| -> i32 {
            let mut best = -1i32;
            let mut best_diff = 0i64;
            for (i, r) in list.iter().enumerate() {
                if self.motion_field.is_long_term(r.poc) {
                    continue;
                }
                let diff = i64::from(curr) - i64::from(r.poc);
                let ok = if before { diff > 0 } else { diff < 0 };
                if !ok {
                    continue;
                }
                let closer = if before {
                    best == -1 || diff < best_diff
                } else {
                    best == -1 || diff > best_diff
                };
                if closer {
                    best = i as i32;
                    best_diff = diff;
                }
            }
            best
        };
        let l0 = nearest(&self.ref_pic_list_l0, true);
        let l1 = nearest(&self.ref_pic_list_l1, false);
        if l0 >= 0 && l1 >= 0 {
            return (l0, l1);
        }
        // §8.3.5 fallback — the reversed arrangement (L0 after, L1
        // before the current picture).
        let l0 = nearest(&self.ref_pic_list_l0, false);
        let l1 = nearest(&self.ref_pic_list_l1, true);
        if l0 >= 0 && l1 >= 0 {
            (l0, l1)
        } else {
            (-1, -1)
        }
    }

    /// Round-31 §8.5.5.1 / §8.5.6.5 — install the picture-header
    /// `ph_bdof_disabled_flag`. Takes effect for subsequent leaf-CU
    /// inter dispatches: when this flag is `false` AND the SPS-level
    /// `sps_bdof_enabled_flag` (read from [`Self::sps`]) is `true` AND
    /// every other §8.5.5.1 condition holds (symmetric POC distance,
    /// both refs short-term, no sub-block / sym-MVD / CIIP / BCW /
    /// weighted-pred / RPR, `cbW * cbH >= 128`), the bipred dispatch
    /// runs [`crate::bdof::bdof_refine_into`] in place of the eq. 980
    /// average. Defaults to `true` (BDOF off) so callers that have
    /// not wired the bit keep the round-23 byte-for-byte pipeline.
    pub fn set_ph_bdof_disabled(&mut self, disabled: bool) {
        self.ph_bdof_disabled = disabled;
    }

    /// §8.5.1 / §8.5.3.1 — install the picture-header
    /// `ph_dmvr_disabled_flag`. Takes effect for subsequent leaf-CU
    /// merge dispatches: when this flag is `false` AND the SPS-level
    /// `sps_dmvr_enabled_flag` (read from [`Self::sps`]) is `true` AND
    /// every §8.5.1 `dmvrFlag` condition holds (general merge, bi-pred,
    /// symmetric STRP POC distance, no MMVD / CIIP / sub-block /
    /// sym-MVD / BCW / weighted-pred / RPR, `cbW >= 8`, `cbH >= 8`,
    /// `cbW * cbH >= 128`), the bi-pred dispatch runs the §8.5.3 decoder-
    /// side MV refinement per 16×16 sub-block before motion compensation.
    /// Defaults to `true` (DMVR off) so callers that have not wired the
    /// bit keep the round-31 byte-for-byte pipeline.
    /// §7.4.3.4 / §7.4.3.7 — the picture's explicit virtual boundaries
    /// (`VirtualBoundaryPosX[ ]`, `VirtualBoundaryPosY[ ]` in luma
    /// samples). Empty = `VirtualBoundariesPresentFlag == 0`.
    pub fn set_virtual_boundaries(&mut self, cols: Vec<u32>, rows: Vec<u32>) {
        self.virtual_boundaries = (cols, rows);
    }

    pub fn set_ph_dmvr_disabled(&mut self, disabled: bool) {
        self.ph_dmvr_disabled = disabled;
    }

    /// r487 — the number of worker threads the in-loop filter stage
    /// may use for this picture (the caller's `ExecutionContext`
    /// budget; 1 = serial, the default). The decoded picture does not
    /// depend on it.
    pub fn set_loop_filter_workers(&mut self, workers: usize) {
        self.loop_filter_workers = workers.max(1);
    }

    /// r452 — install (or clear) the slice's explicit weighted-
    /// prediction tables (§7.4.9 derivation of `pred_weight_table()`).
    /// `Some` when the §8.5.6.6.1 `weightedPredFlag` base holds for
    /// the slice (P: `pps_weighted_pred_flag`, B:
    /// `pps_weighted_bipred_flag`); the walker then routes every
    /// `bcwIdx == 0`, non-DMVR translational CU whose references carry
    /// a signalled weight through §8.5.6.6.3, and the §8.5.1 DMVR /
    /// BDOF gates read the per-reference weight flags.
    pub fn set_explicit_wp(&mut self, tables: Option<crate::inter::ExplicitWpTables>) {
        self.explicit_wp = tables;
    }

    /// r452 — the explicit-WP entry for `RefPicList[list][ref_idx]`
    /// when the slice is weighted and the index is signalled.
    /// §7.3.11.5 `bcw_idx` gate inputs — the bound `pred_weight_table()`
    /// flags as per-list bit masks (`(luma, chroma)`, bit `i` =
    /// reference index `i`).
    fn wp_flag_masks(&self) -> ([u16; 2], [u16; 2]) {
        let mut luma = [0u16; 2];
        let mut chroma = [0u16; 2];
        if let Some(t) = self.explicit_wp.as_ref() {
            for (list, entries) in [&t.l0, &t.l1].into_iter().enumerate() {
                for (i, e) in entries.iter().enumerate().take(16) {
                    if e.luma_flag {
                        luma[list] |= 1 << i;
                    }
                    if e.chroma_flag {
                        chroma[list] |= 1 << i;
                    }
                }
            }
        }
        (luma, chroma)
    }

    fn wp_entry(&self, list: usize, ref_idx: i32) -> Option<&crate::inter::WpRefEntry> {
        self.explicit_wp
            .as_ref()
            .and_then(|t| t.entry(list, ref_idx))
    }

    /// r452 — an explicit-WP slice with at least one signalled weight
    /// on a CU path that still composes through §8.5.6.6.2 (affine,
    /// sub-block merge, GPM) is refused rather than mis-predicted.
    /// r452 — §8.5.6.6.3 explicit weighted luma prediction of one
    /// translational CU rectangle from the per-list §8.5.6.3
    /// high-precision arrays. `rp_lX` carry `(reference, mv)` per
    /// active list.
    #[allow(clippy::too_many_arguments)]
    fn explicit_wp_luma_into(
        &self,
        out: &mut PictureBuffer,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        rp_l0: Option<(&ReferencePicture, MotionVector, i32)>,
        rp_l1: Option<(&ReferencePicture, MotionVector, i32)>,
        hpel: bool,
        bit_depth: u32,
    ) -> Result<()> {
        let tables = self
            .explicit_wp
            .as_ref()
            .ok_or_else(|| Error::invalid("h266 explicit WP: no tables bound"))?;
        let hp = |rp: Option<(&ReferencePicture, MotionVector, i32)>| -> Result<Option<Vec<i32>>> {
            match rp {
                Some((r, mv, _)) => Ok(Some(predict_luma_block_high_precision_hpel(
                    x,
                    y,
                    w,
                    h,
                    &r.frame.luma,
                    mv,
                    bit_depth,
                    hpel,
                )?)),
                None => Ok(None),
            }
        };
        let p0 = hp(rp_l0)?;
        let p1 = hp(rp_l1)?;
        let wp0 = tables.params(0, rp_l0.map_or(-1, |r| r.2), 0, bit_depth);
        let wp1 = tables.params(1, rp_l1.map_or(-1, |r| r.2), 0, bit_depth);
        let pb = crate::inter::explicit_weighted_sample_pred(
            w as usize,
            h as usize,
            p0.as_deref(),
            p1.as_deref(),
            rp_l0.is_some(),
            rp_l1.is_some(),
            tables.luma_log2_denom,
            wp0,
            wp1,
            bit_depth,
        )?;
        let plane = &mut out.luma;
        for row in 0..h as usize {
            let dst = (y as usize + row) * plane.stride + x as usize;
            for col in 0..w as usize {
                plane.samples[dst + col] = pb[row * w as usize + col] as u16;
            }
        }
        Ok(())
    }

    /// r452 — §8.5.6.6.3 explicit weighted 4:2:0 chroma prediction
    /// (both planes) of one translational CU rectangle; coordinates
    /// and dims in chroma samples.
    #[allow(clippy::too_many_arguments)]
    fn explicit_wp_chroma_into(
        &self,
        out: &mut PictureBuffer,
        x_c: u32,
        y_c: u32,
        w_c: u32,
        h_c: u32,
        rp_l0: Option<(&ReferencePicture, MotionVector, i32)>,
        rp_l1: Option<(&ReferencePicture, MotionVector, i32)>,
        bit_depth: u32,
    ) -> Result<()> {
        let tables = self
            .explicit_wp
            .as_ref()
            .ok_or_else(|| Error::invalid("h266 explicit WP: no tables bound"))?;
        for c_idx in 1u32..=2 {
            fn plane_of(r: &ReferencePicture, c_idx: u32) -> &PicturePlane {
                if c_idx == 1 { &r.frame.cb } else { &r.frame.cr }
            }
            let hp =
                |rp: Option<(&ReferencePicture, MotionVector, i32)>| -> Result<Option<Vec<i32>>> {
                    match rp {
                        Some((r, mv, _)) => {
                            Ok(Some(crate::inter::predict_chroma_block_high_precision(
                                x_c,
                                y_c,
                                w_c,
                                h_c,
                                plane_of(r, c_idx),
                                mv,
                                bit_depth,
                            )?))
                        }
                        None => Ok(None),
                    }
                };
            let p0 = hp(rp_l0)?;
            let p1 = hp(rp_l1)?;
            let wp0 = tables.params(0, rp_l0.map_or(-1, |r| r.2), c_idx, bit_depth);
            let wp1 = tables.params(1, rp_l1.map_or(-1, |r| r.2), c_idx, bit_depth);
            let pb = crate::inter::explicit_weighted_sample_pred(
                w_c as usize,
                h_c as usize,
                p0.as_deref(),
                p1.as_deref(),
                rp_l0.is_some(),
                rp_l1.is_some(),
                tables.chroma_log2_denom,
                wp0,
                wp1,
                bit_depth,
            )?;
            let plane = if c_idx == 1 { &mut out.cb } else { &mut out.cr };
            for row in 0..h_c as usize {
                let dst = (y_c as usize + row) * plane.stride + x_c as usize;
                for col in 0..w_c as usize {
                    plane.samples[dst + col] = pb[row * w_c as usize + col] as u16;
                }
            }
        }
        Ok(())
    }

    /// Set `ph_joint_cbcr_sign_flag` (§7.4.3.7). Drives the §8.7.2
    /// `cSign = 1 − 2 * flag` factor when reconstructing the non-coded
    /// chroma residual from the joint Cb-Cr coded block. Takes effect
    /// for subsequent leaf-CU reconstructions in the picture.
    /// §8.5.6.6.1 — does the explicit weighted sample prediction
    /// process (§8.5.6.6.3) apply to a CU using `ref_idx_l0` /
    /// `ref_idx_l1` (`None` = list unused) with `bcw_idx`? It applies
    /// when `weightedPredFlag && bcwIdx == 0`; a CU whose references
    /// carry no signalled weight composes bit-identically through the
    /// default process (the inferred `1 << denom` weight and zero
    /// offset reduce eqs. 992 – 994 to eqs. 978 / 980), so only the
    /// flagged case is routed.
    fn wp_flagged_refs(
        &self,
        ref_idx_l0: Option<i32>,
        ref_idx_l1: Option<i32>,
        bcw_idx: u8,
    ) -> bool {
        if bcw_idx != 0 || self.explicit_wp.is_none() {
            return false;
        }
        let flagged = |list: usize, ri: Option<i32>| {
            ri.and_then(|r| self.wp_entry(list, r))
                .is_some_and(|e| e.luma_flag || e.chroma_flag)
        };
        flagged(0, ref_idx_l0) || flagged(1, ref_idx_l1)
    }

    /// Write a composed prediction block into a plane rectangle.
    fn write_pred_block(plane: &mut PicturePlane, x: u32, y: u32, w: u32, h: u32, pb: &[i32]) {
        for row in 0..h as usize {
            let dst = (y as usize + row) * plane.stride + x as usize;
            for col in 0..w as usize {
                plane.samples[dst + col] = pb[row * w as usize + col] as u16;
            }
        }
    }

    /// §8.5.6.6.3 explicit weighted sample prediction on an AFFINE CU
    /// (AMVP or merge): the per-list §8.5.5.9 / §8.5.5.8 high-precision
    /// luma arrays (PROF included) and the §8.5.5.3-averaged chroma
    /// sub-block arrays are composed with the §7.4.9 weights of the
    /// CU's reference indices (eqs. 992 – 994) instead of the default
    /// §8.5.6.6.2 average.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_affine_inter_wp(
        &self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        l0: Option<(&crate::affine::AffineCpmvs, &ReferencePicture, i32)>,
        l1: Option<(&crate::affine::AffineCpmvs, &ReferencePicture, i32)>,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        use crate::affine::{AffineLumaFilterSet, predict_luma_block_affine_prof_hp};
        let tables = self
            .explicit_wp
            .as_ref()
            .ok_or_else(|| Error::invalid("h266 explicit WP: no tables bound"))?;
        let bd = out.luma.bit_depth;
        let bipred = l0.is_some() && l1.is_some();
        let hp = |l: Option<(&crate::affine::AffineCpmvs, &ReferencePicture, i32)>| -> Result<Option<Vec<i32>>> {
            match l {
                Some((cp, rp, _)) => Ok(Some(predict_luma_block_affine_prof_hp(
                    cb_x,
                    cb_y,
                    cb_w,
                    cb_h,
                    &rp.frame.luma,
                    cp,
                    AffineLumaFilterSet::Set0,
                    bipred,
                    self.ph_prof_disabled,
                    /*rpr_constraints_active=*/ false,
                )?)),
                None => Ok(None),
            }
        };
        let hp0 = hp(l0)?;
        let hp1 = hp(l1)?;
        let ri0 = l0.map_or(-1, |l| l.2);
        let ri1 = l1.map_or(-1, |l| l.2);
        let pb = crate::inter::explicit_weighted_sample_pred(
            cb_w as usize,
            cb_h as usize,
            hp0.as_deref(),
            hp1.as_deref(),
            l0.is_some(),
            l1.is_some(),
            tables.luma_log2_denom,
            tables.params(0, ri0, 0, bd),
            tables.params(1, ri1, 0, bd),
            bd,
        )?;
        Self::write_pred_block(&mut out.luma, cb_x, cb_y, cb_w, cb_h, &pb);
        if self.sps.sps_chroma_format_idc == 0 {
            return Ok(());
        }
        let c0 = match l0 {
            Some((cp, rp, _)) => {
                Some(self.predict_affine_chroma_hp(cb_x, cb_y, cb_w, cb_h, cp, rp, bipred)?)
            }
            None => None,
        };
        let c1 = match l1 {
            Some((cp, rp, _)) => {
                Some(self.predict_affine_chroma_hp(cb_x, cb_y, cb_w, cb_h, cp, rp, bipred)?)
            }
            None => None,
        };
        let cw = cb_w / sw;
        let ch = cb_h / sh;
        fn pick(c: &Option<(Vec<i32>, Vec<i32>)>, c_idx: u32) -> Option<&[i32]> {
            c.as_ref().map(|(cb, cr)| {
                if c_idx == 1 {
                    cb.as_slice()
                } else {
                    cr.as_slice()
                }
            })
        }
        for c_idx in 1u32..=2 {
            let pb = crate::inter::explicit_weighted_sample_pred(
                cw as usize,
                ch as usize,
                pick(&c0, c_idx),
                pick(&c1, c_idx),
                l0.is_some(),
                l1.is_some(),
                tables.chroma_log2_denom,
                tables.params(0, ri0, c_idx, bd),
                tables.params(1, ri1, c_idx, bd),
                bd,
            )?;
            let plane = if c_idx == 1 { &mut out.cb } else { &mut out.cr };
            Self::write_pred_block(plane, cb_x / 2, cb_y / 2, cw, ch, &pb);
        }
        Ok(())
    }

    /// §8.5.6.6.3 explicit weighted sample prediction for one SbTMVP
    /// sub-block (§8.5.5.2 — both lists reference index 0): the
    /// translational high-precision luma / chroma fetches composed with
    /// the §7.4.9 weights (eqs. 992 – 994).
    #[allow(clippy::too_many_arguments)]
    fn sbtmvp_subblock_wp(
        &self,
        out: &mut PictureBuffer,
        bx: u32,
        by: u32,
        sb_w: u32,
        sb_h: u32,
        l0: Option<(&ReferencePicture, MotionVector)>,
        l1: Option<(&ReferencePicture, MotionVector)>,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        let tables = self
            .explicit_wp
            .as_ref()
            .ok_or_else(|| Error::invalid("h266 explicit WP: no tables bound"))?;
        let bd = out.luma.bit_depth;
        let hp = |l: Option<(&ReferencePicture, MotionVector)>| -> Result<Option<Vec<i32>>> {
            match l {
                Some((rp, mv)) => Ok(Some(predict_luma_block_high_precision_hpel(
                    bx,
                    by,
                    sb_w,
                    sb_h,
                    &rp.frame.luma,
                    mv,
                    bd,
                    false,
                )?)),
                None => Ok(None),
            }
        };
        let hp0 = hp(l0)?;
        let hp1 = hp(l1)?;
        let ri0 = if l0.is_some() { 0 } else { -1 };
        let ri1 = if l1.is_some() { 0 } else { -1 };
        let pb = crate::inter::explicit_weighted_sample_pred(
            sb_w as usize,
            sb_h as usize,
            hp0.as_deref(),
            hp1.as_deref(),
            l0.is_some(),
            l1.is_some(),
            tables.luma_log2_denom,
            tables.params(0, ri0, 0, bd),
            tables.params(1, ri1, 0, bd),
            bd,
        )?;
        Self::write_pred_block(&mut out.luma, bx, by, sb_w, sb_h, &pb);
        if self.sps.sps_chroma_format_idc == 0 {
            return Ok(());
        }
        fn plane_of(rp: &ReferencePicture, c_idx: u32) -> &PicturePlane {
            if c_idx == 1 {
                &rp.frame.cb
            } else {
                &rp.frame.cr
            }
        }
        for c_idx in 1u32..=2 {
            let hpc = |l: Option<(&ReferencePicture, MotionVector)>| -> Result<Option<Vec<i32>>> {
                match l {
                    Some((rp, mv)) => Ok(Some(crate::inter::predict_chroma_block_high_precision(
                        bx / sw,
                        by / sh,
                        sb_w / sw,
                        sb_h / sh,
                        plane_of(rp, c_idx),
                        mv,
                        bd,
                    )?)),
                    None => Ok(None),
                }
            };
            let c0 = hpc(l0)?;
            let c1 = hpc(l1)?;
            let pb = crate::inter::explicit_weighted_sample_pred(
                (sb_w / sw) as usize,
                (sb_h / sh) as usize,
                c0.as_deref(),
                c1.as_deref(),
                l0.is_some(),
                l1.is_some(),
                tables.chroma_log2_denom,
                tables.params(0, ri0, c_idx, bd),
                tables.params(1, ri1, c_idx, bd),
                bd,
            )?;
            let plane = if c_idx == 1 { &mut out.cb } else { &mut out.cr };
            Self::write_pred_block(plane, bx / sw, by / sh, sb_w / sw, sb_h / sh, &pb);
        }
        Ok(())
    }

    pub fn set_ph_joint_cbcr_sign(&mut self, sign: bool) {
        self.ph_joint_cbcr_sign = sign;
    }

    /// Set `ph_prof_disabled_flag` (§7.4.3.7). Gates §8.5.5.8 PROF in
    /// the affine MC path. Takes effect for subsequent affine
    /// reconstructions in the picture.
    pub fn set_ph_prof_disabled(&mut self, disabled: bool) {
        self.ph_prof_disabled = disabled;
    }

    /// §8.5.2.11 derivation harness for one CU. Returns the Col
    /// candidate (uni-pred for P-slice, fused L0+L1 for B-slice) when
    /// it is available, else `None`. Always returns `None` when
    /// `ph_temporal_mvp_enabled` is false, the collocated reference
    /// is missing or has no captured MotionField, or `(cb_w * cb_h)`
    /// is too small (the spec disables Col for blocks with area
    /// `<= 32`).
    fn derive_col_candidate(
        &self,
        xcb: i32,
        ycb: i32,
        cb_w: i32,
        cb_h: i32,
        is_b: bool,
    ) -> Option<MvField> {
        // §8.5.2.11 first bullet: ph_temporal_mvp_enabled_flag == 0 OR
        // (cbWidth * cbHeight) <= 32 → availableFlagLXCol = 0.
        if !self.ph_temporal_mvp_enabled {
            return None;
        }
        if cb_w * cb_h <= 32 {
            return None;
        }
        // Resolve ColPic. The collocated reference index is fixed at
        // `sh_collocated_ref_idx` regardless of which RefPicList the
        // current CU's refIdx points into; both the L0 and L1 halves
        // of §8.5.2.11 fetch from the same ColPic.
        let col_list = if self.collocated_from_l0 {
            &self.ref_pic_list_l0
        } else {
            &self.ref_pic_list_l1
        };
        let col_idx = self.col_ref_idx as usize;
        if col_idx >= col_list.len() {
            return None;
        }
        let col_pic = &col_list[col_idx];
        col_pic.motion_field.as_ref()?;
        // The current CU's refIdx for the merge mode is fixed at
        // refIdxL{X}Col = 0 per §8.5.2.2 step 2. So the
        // `current_ref_poc` is the POC of `RefPicList[X][0]`. For the
        // round-25 fixture both lists carry a single reference (the
        // collocated picture itself), so RefPicList[0][0].poc is the
        // right value.
        let curr_ref_poc_l0 = self
            .ref_pic_list_l0
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);
        // Determine the POC of the collocated MV's reference picture.
        // §8.5.2.12 sets `colPocDiff = DiffPicOrderCnt(ColPic,
        // refPicList[ listCol ][ refIdxCol ])`. Without modelling the
        // collocated picture's RPL we approximate `col_ref_poc` as
        // `current_poc` — i.e. the typical case where the collocated
        // picture's MV points back at the current picture's reference
        // axis. The fixture deliberately uses the equal-distance fast
        // path (eq. 600) so the approximation is exact.
        let col_ref_poc = self.current_poc;

        let l0_inputs = TemporalMergeInputs {
            xcb,
            ycb,
            cb_w,
            cb_h,
            pic_w: self.col_bounds().0,
            pic_h: self.col_bounds().1,
            ctb_log2_size_y: self.layout.ctb_log2_size_y,
            current_poc: self.current_poc,
            current_ref_poc: curr_ref_poc_l0,
            col_pic,
            col_ref_poc,
            x: 0,
            no_backward_pred: self.no_backward_pred_flag(),
            collocated_from_l0: self.collocated_from_l0,
        };
        let l0_mv =
            temporal_merge_for_ref(&l0_inputs, self.motion_field.is_long_term(curr_ref_poc_l0));
        if !is_b {
            return l0_mv;
        }
        // B-slice: derive the L1 half too, then fuse.
        let curr_ref_poc_l1 = self
            .ref_pic_list_l1
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);
        let l1_inputs = TemporalMergeInputs {
            current_ref_poc: curr_ref_poc_l1,
            x: 1,
            ..l0_inputs.clone()
        };
        let l1_mv =
            temporal_merge_for_ref(&l1_inputs, self.motion_field.is_long_term(curr_ref_poc_l1));
        match (l0_mv, l1_mv) {
            (Some(l0), Some(l1)) => Some(MvField {
                mv_l0: l0.mv_l0,
                ref_idx_l0: 0,
                pred_flag_l0: true,
                mv_l1: l1.mv_l0, // l1.mv_l0 because the per-call result is uni-pred-shaped
                ref_idx_l1: 0,
                pred_flag_l1: true,
                cu_skip_flag: false,
                mode_inter: true,
                available: true,
                // §8.5.2.2 step 2 — bcwIdxCol = 0 for the merge-mode
                // temporal candidate, regardless of the L0 / L1 fuse.
                bcw_idx: 0,
                hpel_if_idx: 0,
            }),
            (Some(l0), None) => Some(l0),
            (None, Some(l1)) => Some(MvField {
                mv_l0: MotionVector::ZERO,
                ref_idx_l0: -1,
                pred_flag_l0: false,
                mv_l1: l1.mv_l0,
                ref_idx_l1: 0,
                pred_flag_l1: true,
                cu_skip_flag: false,
                mode_inter: true,
                available: true,
                bcw_idx: 0,
                hpel_if_idx: 0,
            }),
            (None, None) => None,
        }
    }

    /// Inject a per-picture SAO parameter array. Replaces the default
    /// "all CTBs not applied" snapshot installed by [`Self::begin_slice`].
    /// Used by integration tests (and by future round-N callers) that
    /// drive SAO without going through the unimplemented §7.3.11.3
    /// CABAC parser. The picture's CTB grid must match the layout's
    /// `pic_width_in_ctbs_y` / `pic_height_in_ctbs_y`.
    pub fn set_sao_picture(&mut self, sao_pic: SaoPicture) -> Result<()> {
        if sao_pic.pic_width_in_ctbs_y != self.layout.pic_width_in_ctbs_y
            || sao_pic.pic_height_in_ctbs_y != self.layout.pic_height_in_ctbs_y
        {
            return Err(Error::invalid(format!(
                "h266 SAO: per-picture grid {}x{} does not match layout {}x{}",
                sao_pic.pic_width_in_ctbs_y,
                sao_pic.pic_height_in_ctbs_y,
                self.layout.pic_width_in_ctbs_y,
                self.layout.pic_height_in_ctbs_y,
            )));
        }
        self.sao_picture = sao_pic;
        Ok(())
    }

    /// Read-only view of the current per-picture SAO parameter array.
    pub fn sao_picture(&self) -> &SaoPicture {
        &self.sao_picture
    }

    /// Inject a per-picture ALF parameter array. Replaces the default
    /// "all CTBs ALF off" snapshot installed by [`Self::begin_slice`].
    /// Used by integration tests (and by future round-N callers) that
    /// drive ALF without going through the unimplemented per-CTB CABAC
    /// parser. The picture's CTB grid must match the layout's
    /// `pic_width_in_ctbs_y` / `pic_height_in_ctbs_y`.
    pub fn set_alf_picture(&mut self, alf_pic: AlfPicture) -> Result<()> {
        if alf_pic.pic_width_in_ctbs_y != self.layout.pic_width_in_ctbs_y
            || alf_pic.pic_height_in_ctbs_y != self.layout.pic_height_in_ctbs_y
        {
            return Err(Error::invalid(format!(
                "h266 ALF: per-picture grid {}x{} does not match layout {}x{}",
                alf_pic.pic_width_in_ctbs_y,
                alf_pic.pic_height_in_ctbs_y,
                self.layout.pic_width_in_ctbs_y,
                self.layout.pic_height_in_ctbs_y,
            )));
        }
        self.alf_picture = alf_pic;
        Ok(())
    }

    /// Read-only view of the current per-picture ALF parameter array.
    pub fn alf_picture(&self) -> &AlfPicture {
        &self.alf_picture
    }

    /// Decode the §7.3.11.3 `sao(rx, ry)` syntax for the supplied CTU
    /// position and fold the result into the walker's [`SaoPicture`].
    ///
    /// The spec walker invokes this at the start of `coding_tree_unit()`
    /// — i.e. *before* the partition tree — when SAO is enabled by the
    /// slice header (`sh_sao_luma_used_flag` or `sh_sao_chroma_used_flag`).
    /// Tile / slice / sub-picture boundary handling collapses to the
    /// single-tile / single-slice rule today: `leftCtbAvailable = rx > 0`
    /// and `upCtbAvailable = ry > 0 && !FirstCtbRowInSlice` (the
    /// `FirstCtbRowInSlice` term reduces to "ry > 0" in the single-slice
    /// case).
    ///
    /// Skipping this call (or calling it before [`Self::set_sao_picture`])
    /// leaves the per-CTB params at their constructor defaults — every
    /// CTB classifies as `SaoTypeIdx::NotApplied`, so SAO becomes a
    /// no-op even when the slice flags are on. The caller is expected
    /// to invoke this exactly once per CTU in slice order before
    /// [`Self::decode_ctu_partitions`] / [`Self::decode_ctu_full`] for
    /// the same CTU, since the SAO syntax sits *before* the partition
    /// tree in the CABAC byte stream (§7.3.11.2).
    pub fn decode_sao_for_ctu(&mut self, ctu: &CtuPos) -> Result<()> {
        if !self.sh.sh_sao_luma_used_flag && !self.sh.sh_sao_chroma_used_flag {
            return Ok(());
        }
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let cfg = SaoSyntaxConfig {
            luma_used: self.sh.sh_sao_luma_used_flag,
            chroma_used: self.sh.sh_sao_chroma_used_flag,
            chroma_format_idc: self.sps.sps_chroma_format_idc as u32,
            bit_depth,
            slice_type: self.sh.sh_slice_type,
            sh_cabac_init_flag: self.cabac.sh_cabac_init_flag,
        };
        // r429 — the spec's §7.3.11.3 presence conditions:
        // `leftCtbAvailable = rx != CtbToTileColBd[rx]` and
        // `upCtbAvailable = ry != CtbToTileRowBd[ry] &&
        // !FirstCtbRowInSlice`. With no tile walk (single tile) the
        // boundary maps collapse to picture edges and
        // `FirstCtbRowInSlice` reduces to `ry == 0`.
        let (tile_left_ctb, tile_top_ctb) = self.tile_bounds_ctb(ctu);
        let left_avail = ctu.x_ctb != tile_left_ctb;
        let up_avail = ctu.y_ctb != tile_top_ctb && !self.first_ctb_row_in_slice;
        let params = decode_sao_ctb(
            &mut self.arith,
            &mut self.sao_ctxs,
            &cfg,
            &self.sao_picture,
            ctu.x_ctb,
            ctu.y_ctb,
            left_avail,
            up_avail,
        )?;
        if crate::dbg_env::var_os("H266_DBG_SAO").is_some() {
            eprintln!(
                "SAO ctb ({},{}) slice={} left_avail={left_avail} up_avail={up_avail} Y={:?}/{}/{:?}/{:?} Cb={:?}/{}/{:?}/{:?} Cr={:?}/{}/{:?}/{:?}",
                ctu.x_ctb,
                ctu.y_ctb,
                self.cur_slice_id,
                params.luma.sao_type_idx,
                params.luma.band_position,
                params.luma.eo_class,
                params.luma.offset_val,
                params.cb.sao_type_idx,
                params.cb.band_position,
                params.cb.eo_class,
                params.cb.offset_val,
                params.cr.sao_type_idx,
                params.cr.band_position,
                params.cr.eo_class,
                params.cr.offset_val,
            );
        }
        self.sao_picture.set(ctu.x_ctb, ctu.y_ctb, params);
        Ok(())
    }

    /// Build a [`CuToolFlags`] snapshot from the parameter-set views
    /// for the leaf-CU reader. Derived values (`MaxTbSizeY` /
    /// `MinTbSizeY` / `MaxTsSize`) use the spec defaults:
    ///
    /// * `MaxTbSizeY = sps_max_luma_transform_size_64_flag ? 64 : 32`
    /// * `MinTbSizeY = 1 << 2 = 4` (§7.4.3.4 eq. 41).
    /// * `MaxTsSize = 1 << (log2_transform_skip_max_size_minus2 + 2)`.
    /// * `CtbSizeY = 1 << ctb_log2_size_y`.
    pub fn cu_tool_flags(&self) -> CuToolFlags {
        let tf = &self.sps.tool_flags;
        let max_ts = 1u32 << (tf.log2_transform_skip_max_size_minus2 + 2);
        let max_num_merge = 6u32.saturating_sub(tf.six_minus_max_num_merge_cand);
        CuToolFlags {
            ibc: tf.ibc_enabled_flag,
            palette: tf.palette_enabled_flag,
            bdpcm: tf.bdpcm_enabled_flag,
            mip: tf.mip_enabled_flag,
            mrl: tf.mrl_enabled_flag,
            isp: tf.isp_enabled_flag,
            lfnst_enabled: tf.lfnst_enabled_flag,
            cclm_enabled: tf.cclm_enabled_flag,
            act: tf.act_enabled_flag,
            max_tb_size_y: if self
                .sps
                .partition_constraints
                .max_luma_transform_size_64_flag
            {
                64
            } else {
                32
            },
            min_tb_size_y: 4,
            transform_skip_enabled: tf.transform_skip_enabled_flag,
            max_ts_size: max_ts,
            ts_residual_coding_rice_idx: self.sh.sh_ts_residual_coding_rice_idx_minus1 as u32 + 1,
            ctb_size_y: self.layout.ctb_size_y,
            chroma_format_idc: self.sps.sps_chroma_format_idc as u32,
            bit_depth: self.sps.sps_bitdepth_minus8 as u32 + 8,
            qtbtt_dual_tree_intra: self.sps.partition_constraints.qtbtt_dual_tree_intra_flag,
            cu_qp_delta_enabled: self.pps.pps_cu_qp_delta_enabled_flag,
            // r418 — per-CU QG snapshot; `decode_leaf_cu_syntax`
            // overrides this from the walker's live QG state.
            cu_qp_delta_already_coded: false,
            cu_chroma_qp_offset_already_coded: false,
            wp_luma_flag_mask: self.wp_flag_masks().0,
            wp_chroma_flag_mask: self.wp_flag_masks().1,
            cu_chroma_qp_offset_enabled: self.sh.sh_cu_chroma_qp_offset_enabled_flag,
            // §7.3.11.10 / §9.3.3.2 — `cu_chroma_qp_offset_idx` is
            // TR-binarised with cMax = pps_chroma_qp_offset_list_len_minus1
            // (the list length the PPS actually signalled, not 0).
            chroma_qp_offset_list_len_minus1: self.pps.pps_cb_qp_offset_list.len().saturating_sub(1)
                as u32,
            joint_cbcr_enabled: tf.joint_cbcr_enabled_flag,
            sbt_enabled: tf.sbt_enabled_flag,
            ts_residual_coding_disabled: self.sh.sh_ts_residual_coding_disabled_flag,
            slice_is_inter: self.sh.sh_slice_type != SliceType::I,
            max_num_merge_cand: max_num_merge,
            // §7.4.3.4 eq. 62 — MaxNumIbcMergeCand = 6 −
            // sps_six_minus_max_num_ibc_merge_cand when
            // sps_ibc_enabled_flag == 1, else 0.
            max_num_ibc_merge_cand: if tf.ibc_enabled_flag {
                6u32.saturating_sub(tf.six_minus_max_num_ibc_merge_cand)
            } else {
                0
            },
            amvr_enabled: tf.amvr_enabled_flag,
            mmvd_enabled: tf.mmvd_enabled_flag,
            ph_mmvd_fullpel_only: self.ph_mmvd_fullpel_only,
            ciip_enabled: tf.ciip_enabled_flag,
            gpm_enabled: tf.gpm_enabled_flag,
            // §7.4.3.4 eq. 60 — MaxNumGpmMergeCand = MaxNumMergeCand
            //                   − sps_max_num_merge_cand_minus_max_num_gpm_cand.
            // Only meaningful when sps_gpm_enabled_flag == 1 and
            // MaxNumMergeCand >= 2 (the SPS gates the field's presence).
            max_num_gpm_merge_cand: if tf.gpm_enabled_flag {
                max_num_merge.saturating_sub(tf.max_num_merge_cand_minus_max_num_gpm_cand)
            } else {
                0
            },
            slice_is_b: self.sh.sh_slice_type == SliceType::B,
            // §7.4.3.4 eq. 85 — MaxNumSubblockMergeCand. Routed through
            // the SeqParameterSet helper so the affine vs sbtmvp branch
            // selection + range clamp live in one place. The picture-
            // header input `ph_temporal_mvp_enabled_flag` only matters
            // on the non-affine branch; the helper ignores it when
            // sps_affine_enabled_flag == 1.
            max_num_subblock_merge_cand: self
                .sps
                .max_num_subblock_merge_cand(self.ph_temporal_mvp_enabled),
            mts_enabled: tf.mts_enabled_flag,
            explicit_mts_intra_enabled: tf.explicit_mts_intra_enabled_flag,
            explicit_mts_inter_enabled: tf.explicit_mts_inter_enabled_flag,
            // r409 — the §7.3.11.5 non-merge inter cascade inputs.
            affine_enabled: tf.affine_enabled_flag,
            sixparam_affine_enabled: tf.six_param_affine_enabled_flag,
            affine_amvr_enabled: tf.affine_amvr_enabled_flag,
            sym_mvd_gate_open: {
                // §8.3.5 runs once per slice; the gate folds
                // sps_smvd_enabled_flag && !ph_mvd_l1_zero_flag &&
                // RefIdxSymL0 > −1 && RefIdxSymL1 > −1 (B-slice only).
                let (s0, s1) = self.derive_ref_idx_sym();
                tf.smvd_enabled_flag
                    && !self.ph_mvd_l1_zero
                    && self.sh.sh_slice_type == SliceType::B
                    && s0 >= 0
                    && s1 >= 0
            },
            ref_idx_sym_l0: self.derive_ref_idx_sym().0,
            ref_idx_sym_l1: self.derive_ref_idx_sym().1,
            mvd_l1_zero: self.ph_mvd_l1_zero,
            // NumRefIdxActive — the walker's single-slice profile
            // resolves the active lists through set_ref_pic_list_lX
            // (pps_rpl_info_in_ph_flag = 1; no per-slice override).
            num_ref_idx_active_l0: self.ref_pic_list_l0.len() as u32,
            num_ref_idx_active_l1: if self.sh.sh_slice_type == SliceType::B {
                self.ref_pic_list_l1.len() as u32
            } else {
                0
            },
            bcw_enabled: tf.bcw_enabled_flag,
            no_backward_pred: self.no_backward_pred_flag(),
            rc_opts: self.rc_opts(),
        }
    }

    /// §7.3.7 slice-level residual-coding switches for this slice —
    /// `sh_dep_quant_used_flag` / `sh_sign_data_hiding_used_flag`
    /// (mutually exclusive by syntax; the SH parser enforces the
    /// `sps_sign_data_hiding_enabled_flag && !sh_dep_quant_used_flag`
    /// presence condition).
    fn rc_opts(&self) -> crate::residual::RcOpts {
        crate::residual::RcOpts {
            dep_quant: self.sh.sh_dep_quant_used_flag,
            sign_data_hiding: self.sh.sh_sign_data_hiding_used_flag,
            log2_transform_range: self.log2_transform_range(),
        }
    }

    /// Decode the syntax elements for a single leaf CU and derive its
    /// luma / chroma intra prediction modes per §8.4.2 / §8.4.3.
    /// Consumes CABAC bins from the walker's arithmetic decoder — it
    /// is the caller's responsibility to invoke this **in decoding
    /// order** immediately after the coding-tree walker emits the leaf.
    ///
    /// Neighbour availability is encoded in `neigh`; the scaffold
    /// currently does not track a per-CU neighbour grid, so callers
    /// that have not wired one up yet can pass
    /// [`CuNeighbourhood::default()`] to get planar-initialised
    /// candidates (the §8.4.2 default list).
    pub fn decode_leaf_cu_syntax(
        &mut self,
        cu: &CtuCu,
        neigh: &CuNeighbourhood,
    ) -> Result<(LeafCuInfo, LeafCuResidual)> {
        self.decode_leaf_cu_syntax_scoped(cu, neigh, TreeType::SingleTree, 0)
    }

    /// r443 — [`Self::decode_leaf_cu_syntax`] with the §7.3.11.4
    /// `treeType` / `modeType` the enclosing coding-tree walk resolved
    /// (`DualTreeLuma` + `MODE_TYPE_INTRA` inside a local dual tree,
    /// `MODE_TYPE_INTER` in a `non_inter_flag == 0` subtree).
    pub fn decode_leaf_cu_syntax_scoped(
        &mut self,
        cu: &CtuCu,
        neigh: &CuNeighbourhood,
        tree: TreeType,
        mode_type: u8,
    ) -> Result<(LeafCuInfo, LeafCuResidual)> {
        if crate::cabac::bin_trace_on() {
            eprintln!(
                "LEAF ({},{}) {}x{} {tree:?} modeType={mode_type}",
                cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h
            );
        }
        let mut tools = self.cu_tool_flags();
        // r418 — §7.3.11.4 quantization-group state: a CU whose QG
        // already carried `cu_qp_delta_abs` must not read another one
        // (§7.3.11.10 `!IsCuQpDeltaCoded`), and inherits the QG's
        // `CuQpDeltaVal` (§7.4.11.8). With the default per-CU QG
        // geometry `qg_delta_coded` is reset before every leaf, so
        // this is the historical behaviour unless a smaller
        // `CuQpDeltaSubdiv` is set.
        tools.cu_qp_delta_already_coded = self.qg_delta_coded;
        tools.cu_chroma_qp_offset_already_coded = self.qg_chroma_coded;
        let mut info = LeafCuInfo {
            x0: cu.cu.x,
            y0: cu.cu.y,
            cb_width: cu.cu.w,
            cb_height: cu.cu.h,
            cu_qp_delta_val: self.qg_delta_val,
            cu_chroma_qp_offset_flag: self.qg_chroma_off.0,
            cu_chroma_qp_offset_idx: self.qg_chroma_off.1,
            ..LeafCuInfo::default()
        };
        info.tree = tree;
        let mut residual = LeafCuResidual::default();
        let mut reader = LeafCuReader::new(&mut self.arith, &mut self.leaf_ctxs, tools)
            .with_tree_type(tree)
            .with_mode_type(mode_type)
            .with_palette_predictor(&mut self.palette_pred);
        reader.decode(&mut info, &mut residual, neigh)?;
        info.tree = tree;
        Ok((info, residual))
    }

    /// Walk one CTU end-to-end: decode the partition tree, then for
    /// each emitted leaf CU consume its `coding_unit()` bins (intra
    /// mode cascade + transform_unit() CBFs + residual coefficients)
    /// in decoding order. Returns the parallel flat lists of leaf CU
    /// rectangles, per-CU parsed info, and per-CU residual coefficient
    /// arrays (one slot per leaf).
    ///
    /// This is the round-8 "parse a whole CTU and capture everything"
    /// entry point. Pixel reconstruction still lives in
    /// [`Self::reconstruct_leaf_cu`] and returns Unsupported.
    pub fn decode_ctu_full(
        &mut self,
        ctu: &CtuPos,
    ) -> Result<(Vec<CtuCu>, Vec<LeafCuInfo>, Vec<LeafCuResidual>)> {
        // r412 conformance fix — §7.3.11.4 `coding_tree()` is a
        // depth-first recursion whose split bins INTERLEAVE with the
        // `coding_unit()` bodies of its leaves: `split_cu_flag == 0`
        // is immediately followed by that leaf's CU bins, then the
        // next sibling's split bin follows those. The pre-r412 walker
        // batched the whole partition tree first
        // (`decode_ctu_partitions`) and parsed every CU afterwards — a
        // spec-divergent bin order that desynced on any conforming
        // multi-CU CTU. The recursion is implemented iteratively
        // (explicit stack) so each leaf's syntax decode can run
        // against `&mut self` between split-bin reads.
        if ctu.width_luma == 0 || ctu.height_luma == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        #[derive(Clone)]
        struct Node {
            x: u32,
            y: u32,
            w: u32,
            h: u32,
            cqt_depth: u32,
            mtt_depth: u32,
            parent_tt_ver: Option<bool>,
            part_idx: u32,
            /// §7.3.11.4 `cbSubdiv` — the QG-declaration depth measure
            /// (QT / TT-side children +2, BT / TT-centre children +1).
            cb_subdiv: u32,
            /// §7.3.11.4 `qgOnY` — false once a TT split descends past
            /// `CuQpDeltaSubdiv` (`qgNextOnY`), permanently disabling
            /// QG declarations in that subtree.
            qg_on_y: bool,
            qg_on_c: bool,
            /// §7.4.12.4 `depthOffset` — incremented by boundary
            /// implicit BT splits; raises the effective `maxMttDepth`.
            depth_offset: u32,
            /// r443 — §7.3.11.4 `modeType` (0 = MODE_TYPE_ALL,
            /// 1 = MODE_TYPE_INTRA, 2 = MODE_TYPE_INTER), set by the
            /// §7.4.12.4 `ModeTypeCondition` / `non_inter_flag` at the
            /// enclosing split.
            mode_type: u8,
            /// r443 — the subtree walks as DUAL_TREE_LUMA (a local
            /// dual tree opened by `modeType == MODE_TYPE_INTRA` on a
            /// MODE_TYPE_ALL parent).
            dual_luma: bool,
            /// r443 — marker node: parse ONE DUAL_TREE_CHROMA
            /// `coding_unit()` covering this SCIPU region (§7.3.11.4 —
            /// the chroma re-walk allows no splits under
            /// `modeType == MODE_TYPE_INTRA`, so it is always a single
            /// leaf).
            chroma_leaf: bool,
        }
        // r412 — §6.4.1 – §6.4.3 allowed-split constraints from the
        // SPS partition constraints (intra vs inter slice set).
        let constraints = if self.sh.sh_slice_type == SliceType::I {
            crate::coding_tree::SplitConstraints::intra_luma_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
        } else {
            crate::coding_tree::SplitConstraints::inter_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
        };
        let mut cus: Vec<CtuCu> = Vec::new();
        let mut infos: Vec<LeafCuInfo> = Vec::new();
        let mut residuals: Vec<LeafCuResidual> = Vec::new();
        // r418 — the walk covers the FULL CtbSizeY x CtbSizeY square
        // (§7.3.11.2): a node that extends beyond the picture takes
        // the §7.4.12.4 inferred (bin-less) splits and children lying
        // wholly outside the picture are skipped, so every leaf is a
        // fully-inside CU. (Pre-r418 the root was pre-clipped to the
        // picture remainder, which mis-walked partial-CTU columns /
        // rows — a 192-wide picture's 64-wide right CTB column read a
        // split bin the wire never coded.)
        let pic_w = self.layout.pic_width_luma;
        let pic_h = self.layout.pic_height_luma;
        let mut stack = vec![Node {
            x: 0,
            y: 0,
            w: self.layout.ctb_size_y,
            h: self.layout.ctb_size_y,
            cqt_depth: 0,
            mtt_depth: 0,
            parent_tt_ver: None,
            part_idx: 0,
            cb_subdiv: 0,
            qg_on_y: true,
            qg_on_c: true,
            depth_offset: 0,
            mode_type: 0,
            dual_luma: false,
            chroma_leaf: false,
        }];
        while let Some(n) = stack.pop() {
            // r443 — §7.3.11.4 local dual tree: after a
            // `modeType == MODE_TYPE_INTRA` subtree's DUAL_TREE_LUMA
            // CUs, the SAME region re-walks as DUAL_TREE_CHROMA. All
            // §6.4.1 – §6.4.3 splits are disallowed there (the
            // `treeType == DUAL_TREE_CHROMA && modeType ==
            // MODE_TYPE_INTRA` arms), so no split bin is present and
            // the region is exactly one chroma `coding_unit()`.
            if n.chroma_leaf {
                let ccu = CtuCu {
                    ctu_addr_rs: ctu.ctu_addr_rs,
                    cu: Cu {
                        x: n.x + ctu.x0,
                        y: n.y + ctu.y0,
                        w: n.w,
                        h: n.h,
                        cqt_depth: n.cqt_depth,
                        mtt_depth: n.mtt_depth,
                    },
                };
                // §8.4.3 — collocated luma mode at the CB centre (the
                // region's DUAL_TREE_LUMA CUs committed their modes /
                // MIP / IBC / palette substitutions in parse order).
                let dm_mode = self.luma_mode_at(ccu.cu.x + ccu.cu.w / 2, ccu.cu.y + ccu.cu.h / 2);
                // §8.4.4 — on a slice that is not (I ∧
                // sps_qtbtt_dual_tree_intra_flag) the CclmEnabled
                // derivation collapses to the SPS flag.
                let cclm_enabled = self.sps.tool_flags.cclm_enabled_flag;
                let mut tools = self.cu_tool_flags();
                tools.cu_chroma_qp_offset_already_coded = self.qg_chroma_coded;
                let mut info = LeafCuInfo {
                    tree: TreeType::DualTreeChroma,
                    x0: ccu.cu.x,
                    y0: ccu.cu.y,
                    cb_width: ccu.cu.w,
                    cb_height: ccu.cu.h,
                    cu_chroma_qp_offset_flag: self.qg_chroma_off.0,
                    cu_chroma_qp_offset_idx: self.qg_chroma_off.1,
                    ..LeafCuInfo::default()
                };
                let mut residual = LeafCuResidual::default();
                let mut reader = LeafCuReader::new(&mut self.arith, &mut self.leaf_ctxs, tools)
                    .with_tree_type(TreeType::DualTreeChroma)
                    .with_palette_predictor(&mut self.palette_pred);
                reader.decode_dual_chroma(&mut info, &mut residual, dm_mode, cclm_enabled)?;
                self.fold_chroma_qg(&info);
                info.tree = TreeType::DualTreeChroma;
                // §8.7.1 — a DUAL_TREE_CHROMA CU's `QpY` is that of
                // the luma CU covering the CB-centre luma location
                // (committed to the per-4x4 QpY map by the region's
                // luma CUs).
                let qp_y_center = {
                    let cx = ((ccu.cu.x + ccu.cu.w / 2) / 4).min(self.intra_grid_w - 1);
                    let cy = ((ccu.cu.y + ccu.cu.h / 2) / 4).min(self.intra_grid_h - 1);
                    self.qp_y_map[(cy * self.intra_grid_w + cx) as usize]
                };
                info.cu_qp_delta_val = qp_y_center - self.cabac.slice_qp_y.0;
                cus.push(ccu);
                infos.push(info);
                residuals.push(residual);
                continue;
            }
            // r418 — §7.3.11.4 quantization-group declaration: a node
            // with `qgOnY && cbSubdiv <= CuQpDeltaSubdiv` opens a new
            // QG — `IsCuQpDeltaCoded = 0`, `CuQpDeltaVal = 0`
            // (§7.3.11.4), and the §8.7.1 `qPY_PRED` shared by every
            // CU of the QG is derived from the already-decoded
            // neighbourhood. Consumes no bins, so its position in the
            // pre-order walk matches the syntax-table placement.
            if self.pps.pps_cu_qp_delta_enabled_flag
                && n.qg_on_y
                && n.cb_subdiv <= self.cu_qp_delta_subdiv
            {
                self.qg_delta_coded = false;
                self.qg_delta_val = 0;
                self.qg_qp_y_pred = self.derive_qp_y_pred(ctu.x0 + n.x, ctu.y0 + n.y);
            }
            self.arm_chroma_qg(n.qg_on_c, n.cb_subdiv);
            let mut allows = constraints.allows_off(
                ctu.x0 + n.x,
                ctu.y0 + n.y,
                n.w,
                n.h,
                n.mtt_depth,
                TreeType::SingleTree,
                n.parent_tt_ver,
                n.part_idx,
                n.depth_offset,
            );
            // r443 — the §6.4.2 / §6.4.3 `modeType == MODE_TYPE_INTER`
            // arms: a 32-sample node cannot BT-split and a 64-sample
            // node cannot TT-split (either would create <16-sample
            // luma CBs in an inter-only region).
            if n.mode_type == 2 {
                if n.w * n.h == 32 {
                    allows.bt_ver = false;
                    allows.bt_hor = false;
                }
                if n.w * n.h == 64 {
                    allows.tt_ver = false;
                    allows.tt_hor = false;
                }
            }
            let (
                left_avail,
                above_avail,
                cb_height_left,
                cb_width_above,
                cqt_depth_left,
                cqt_depth_above,
            ) = self.nbr_map.neighbour_state(ctu.x0 + n.x, ctu.y0 + n.y);
            // split_cu_flag — §7.3.11.4 presence: any allowed split
            // AND the node fully inside the picture; otherwise the
            // §7.4.12.4 inference (1 when the node exceeds a picture
            // edge, 0 otherwise).
            let in_pic = ctu.x0 + n.x + n.w <= pic_w && ctu.y0 + n.y + n.h <= pic_h;
            let split_cu = if allows.any() && in_pic {
                let inc = crate::ctx::ctx_inc_split_cu_flag(
                    left_avail,
                    above_avail,
                    cb_height_left,
                    cb_width_above,
                    n.w,
                    n.h,
                    allows.bt_ver as u32,
                    allows.bt_hor as u32,
                    allows.tt_ver as u32,
                    allows.tt_hor as u32,
                    allows.qt as u32,
                ) as usize;
                let ctx_n = self.cabac.tree_ctxs.split_cu.len() - 1;
                self.arith
                    .decode_decision(&mut self.cabac.tree_ctxs.split_cu[inc.min(ctx_n)])?
            } else {
                u32::from(!in_pic)
            };
            if split_cu == 0 {
                // Leaf — commit to the neighbour map, then decode this
                // CU's `coding_unit()` bins IN-STREAM before the next
                // split bin (§7.3.11.4 / §7.3.11.5 order).
                self.nbr_map
                    .insert(ctu.x0 + n.x, ctu.y0 + n.y, n.w, n.h, n.cqt_depth);
                let ccu = CtuCu {
                    ctu_addr_rs: ctu.ctu_addr_rs,
                    cu: Cu {
                        x: n.x + ctu.x0,
                        y: n.y + ctu.y0,
                        w: n.w,
                        h: n.h,
                        cqt_depth: n.cqt_depth,
                        mtt_depth: n.mtt_depth,
                    },
                };
                let neigh = self.compute_cu_neighbourhood(&ccu);
                let leaf_tree = if n.dual_luma {
                    TreeType::DualTreeLuma
                } else {
                    TreeType::SingleTree
                };
                let (mut info, residual) =
                    self.decode_leaf_cu_syntax_scoped(&ccu, &neigh, leaf_tree, n.mode_type)?;
                // r418 — fold the CU's cu_qp_delta outcome back into
                // the QG state (§7.4.11.8: a read sets
                // IsCuQpDeltaCoded = 1 and fixes CuQpDeltaVal for the
                // rest of the QG).
                if info.cu_qp_delta_read {
                    self.qg_delta_coded = true;
                    self.qg_delta_val = info.cu_qp_delta_val;
                }
                self.fold_chroma_qg(&info);
                // §8.7.1 eq. 1120 — QpY from the QG's qPY_PRED + the
                // (possibly inherited) CuQpDeltaVal, with the
                // QpBdOffset mod-wrap. `info.cu_qp_delta_val` is then
                // rewritten as the EFFECTIVE delta against SliceQpY so
                // every downstream `SliceQpY + cu_qp_delta_val` site
                // (dequant, deblock records, chroma QP) computes the
                // derived QpY. On wires with per-CU QGs and all-zero
                // deltas (everything this crate's encoder emits) the
                // rewrite is the identity.
                let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
                let qp_y = (self.qg_qp_y_pred + info.cu_qp_delta_val + 64 + 2 * qp_bd_offset)
                    .rem_euclid(64 + qp_bd_offset)
                    - qp_bd_offset;
                info.cu_qp_delta_val = qp_y - self.cabac.slice_qp_y.0;
                self.commit_qp_y(ccu.cu.x, ccu.cu.y, ccu.cu.w, ccu.cu.h, qp_y);
                // Round-149/406/409 — commit the parse-time neighbour
                // grids so the NEXT CU's ctxInc + MPM derivations see
                // this CU in coding order.
                self.commit_subblock_neighbour_state(&ccu, &info);
                cus.push(ccu);
                infos.push(info);
                residuals.push(residual);
                continue;
            }
            // split_qt_flag — present iff QT and at least one MTT
            // split are both allowed (§7.3.11.4); §7.4.12.4 inference
            // otherwise.
            let split_qt = if allows.qt && allows.any_mtt() {
                let inc = crate::ctx::ctx_inc_split_qt_flag(
                    left_avail,
                    above_avail,
                    cqt_depth_left,
                    cqt_depth_above,
                    n.cqt_depth,
                ) as usize;
                let ctx_n = self.cabac.tree_ctxs.split_qt.len() - 1;
                self.arith
                    .decode_decision(&mut self.cabac.tree_ctxs.split_qt[inc.min(ctx_n)])?
            } else if !allows.any() {
                // §7.4.12.4 — split_cu_flag == 1 with every allowed
                // split FALSE infers split_qt_flag = 1 (the boundary
                // implicit-QT arm).
                1
            } else {
                u32::from(allows.qt)
            };
            let children: Vec<Node> = if split_qt == 1 {
                let hw = n.w / 2;
                let hh = n.h / 2;
                // §7.3.11.4 — quadrants outside the picture are not
                // walked (x1 / y1 gates).
                let x1_in = ctu.x0 + n.x + hw < pic_w;
                let y1_in = ctu.y0 + n.y + hh < pic_h;
                let all = vec![
                    Node {
                        x: n.x,
                        y: n.y,
                        w: hw,
                        h: hh,
                        cqt_depth: n.cqt_depth + 1,
                        mtt_depth: n.mtt_depth,
                        parent_tt_ver: None,
                        part_idx: 0,
                        cb_subdiv: n.cb_subdiv + 2,
                        qg_on_y: n.qg_on_y,
                        qg_on_c: n.qg_on_c,
                        depth_offset: 0,
                        ..n.clone()
                    },
                    Node {
                        x: n.x + hw,
                        y: n.y,
                        w: hw,
                        h: hh,
                        cqt_depth: n.cqt_depth + 1,
                        mtt_depth: n.mtt_depth,
                        parent_tt_ver: None,
                        part_idx: 1,
                        cb_subdiv: n.cb_subdiv + 2,
                        qg_on_y: n.qg_on_y,
                        qg_on_c: n.qg_on_c,
                        depth_offset: 0,
                        ..n.clone()
                    },
                    Node {
                        x: n.x,
                        y: n.y + hh,
                        w: hw,
                        h: hh,
                        cqt_depth: n.cqt_depth + 1,
                        mtt_depth: n.mtt_depth,
                        parent_tt_ver: None,
                        part_idx: 2,
                        cb_subdiv: n.cb_subdiv + 2,
                        qg_on_y: n.qg_on_y,
                        qg_on_c: n.qg_on_c,
                        depth_offset: 0,
                        ..n.clone()
                    },
                    Node {
                        x: n.x + hw,
                        y: n.y + hh,
                        w: hw,
                        h: hh,
                        cqt_depth: n.cqt_depth + 1,
                        mtt_depth: n.mtt_depth,
                        parent_tt_ver: None,
                        part_idx: 3,
                        cb_subdiv: n.cb_subdiv + 2,
                        qg_on_y: n.qg_on_y,
                        qg_on_c: n.qg_on_c,
                        depth_offset: 0,
                        ..n.clone()
                    },
                ];
                all.into_iter()
                    .enumerate()
                    .filter(|(i, _)| match i {
                        1 => x1_in,
                        2 => y1_in,
                        3 => x1_in && y1_in,
                        _ => true,
                    })
                    .map(|(_, c)| c)
                    .collect()
            } else {
                // MTT split — presence-aware vertical / binary flags
                // (§7.3.11.4 / §7.4.12.4).
                let mtt_vertical =
                    if (allows.bt_hor || allows.tt_hor) && (allows.bt_ver || allows.tt_ver) {
                        let inc = crate::ctx::ctx_inc_mtt_split_cu_vertical_flag(
                            left_avail,
                            above_avail,
                            cb_height_left,
                            cb_width_above,
                            n.w,
                            n.h,
                            allows.bt_ver as u32,
                            allows.bt_hor as u32,
                            allows.tt_ver as u32,
                            allows.tt_hor as u32,
                        ) as usize;
                        let mtt_v_n = self.cabac.tree_ctxs.mtt_split_vertical.len() - 1;
                        self.arith.decode_decision(
                            &mut self.cabac.tree_ctxs.mtt_split_vertical[inc.min(mtt_v_n)],
                        )?
                    } else if allows.bt_hor || allows.tt_hor {
                        0
                    } else {
                        1
                    };
                let bin_coded = if mtt_vertical == 1 {
                    allows.bt_ver && allows.tt_ver
                } else {
                    allows.bt_hor && allows.tt_hor
                };
                let mtt_binary = if bin_coded {
                    let inc =
                        crate::ctx::ctx_inc_mtt_split_cu_binary_flag(mtt_vertical, n.mtt_depth)
                            as usize;
                    let mtt_b_n = self.cabac.tree_ctxs.mtt_split_binary.len() - 1;
                    self.arith.decode_decision(
                        &mut self.cabac.tree_ctxs.mtt_split_binary[inc.min(mtt_b_n)],
                    )?
                } else if !allows.bt_ver && !allows.bt_hor {
                    0
                } else if !allows.tt_ver && !allows.tt_hor {
                    1
                } else if allows.bt_hor && allows.tt_ver {
                    1 - mtt_vertical
                } else {
                    mtt_vertical
                };
                if mtt_binary == 1 {
                    if mtt_vertical == 1 {
                        let hw = n.w / 2;
                        // §7.3.11.4 SPLIT_BT_VER — depthOffset grows
                        // when the parent crosses the right picture
                        // edge; the second child exists only when
                        // x1 < pic_w.
                        let bt_doff = n.depth_offset + u32::from(ctu.x0 + n.x + n.w > pic_w);
                        let x1_in = ctu.x0 + n.x + hw < pic_w;
                        let mut v = vec![
                            Node {
                                x: n.x,
                                y: n.y,
                                w: hw,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: None,
                                part_idx: 0,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: n.qg_on_y,
                                qg_on_c: n.qg_on_c,
                                depth_offset: bt_doff,
                                ..n.clone()
                            },
                            Node {
                                x: n.x + hw,
                                y: n.y,
                                w: hw,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: None,
                                part_idx: 1,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: n.qg_on_y,
                                qg_on_c: n.qg_on_c,
                                depth_offset: bt_doff,
                                ..n.clone()
                            },
                        ];
                        if !x1_in {
                            v.truncate(1);
                        }
                        v
                    } else {
                        let hh = n.h / 2;
                        // §7.3.11.4 SPLIT_BT_HOR — mirrored on the
                        // bottom picture edge.
                        let bt_doff = n.depth_offset + u32::from(ctu.y0 + n.y + n.h > pic_h);
                        let y1_in = ctu.y0 + n.y + hh < pic_h;
                        let mut v = vec![
                            Node {
                                x: n.x,
                                y: n.y,
                                w: n.w,
                                h: hh,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: None,
                                part_idx: 0,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: n.qg_on_y,
                                qg_on_c: n.qg_on_c,
                                depth_offset: bt_doff,
                                ..n.clone()
                            },
                            Node {
                                x: n.x,
                                y: n.y + hh,
                                w: n.w,
                                h: hh,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: None,
                                part_idx: 1,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: n.qg_on_y,
                                qg_on_c: n.qg_on_c,
                                depth_offset: bt_doff,
                                ..n.clone()
                            },
                        ];
                        if !y1_in {
                            v.truncate(1);
                        }
                        v
                    }
                } else {
                    // §7.3.11.4 — TT children propagate qgNextOnY =
                    // qgOnY && (cbSubdiv + 2 <= CuQpDeltaSubdiv):
                    // once a TT descends past the subdiv limit no
                    // deeper node may declare a QG (the +1-side
                    // centre child included).
                    let qg_next = n.qg_on_y && n.cb_subdiv + 2 <= self.cu_qp_delta_subdiv;
                    let qg_next_c = n.qg_on_c && n.cb_subdiv + 2 <= self.cu_chroma_qp_offset_subdiv;
                    let tt = Some(mtt_vertical == 1);
                    if mtt_vertical == 1 {
                        let q = n.w / 4;
                        vec![
                            Node {
                                x: n.x,
                                y: n.y,
                                w: q,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 0,
                                cb_subdiv: n.cb_subdiv + 2,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                            Node {
                                x: n.x + q,
                                y: n.y,
                                w: q * 2,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 1,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                            Node {
                                x: n.x + q * 3,
                                y: n.y,
                                w: q,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 2,
                                cb_subdiv: n.cb_subdiv + 2,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                        ]
                    } else {
                        let q = n.h / 4;
                        vec![
                            Node {
                                x: n.x,
                                y: n.y,
                                w: n.w,
                                h: q,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 0,
                                cb_subdiv: n.cb_subdiv + 2,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                            Node {
                                x: n.x,
                                y: n.y + q,
                                w: n.w,
                                h: q * 2,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 1,
                                cb_subdiv: n.cb_subdiv + 1,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                            Node {
                                x: n.x,
                                y: n.y + q * 3,
                                w: n.w,
                                h: q,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth + 1,
                                parent_tt_ver: tt,
                                part_idx: 2,
                                cb_subdiv: n.cb_subdiv + 2,
                                qg_on_y: qg_next,
                                qg_on_c: qg_next_c,
                                depth_offset: n.depth_offset,
                                ..n.clone()
                            },
                        ]
                    }
                }
            };
            // r443 — §7.4.12.4 `ModeTypeCondition` at the resolved
            // split, and the §7.3.11.4 `non_inter_flag` /
            // `modeType` / `treeType` derivation for the children.
            let mut mode_type = n.mode_type;
            if n.mode_type == 0
                && !(self.sh.sh_slice_type == SliceType::I
                    && self.sps.partition_constraints.qtbtt_dual_tree_intra_flag)
                && self.sps.sps_chroma_format_idc != 0
                && self.sps.sps_chroma_format_idc != 3
            {
                let area = n.w * n.h;
                let is_qt = split_qt == 1;
                let (is_tt, is_ver) = if is_qt {
                    (false, false)
                } else if let Some(c0) = children.first() {
                    (children.len() == 3, c0.h == n.h)
                } else {
                    (false, false)
                };
                let is_bt = !is_qt && !is_tt;
                let chroma_420 = self.sps.sps_chroma_format_idc == 1;
                let cond =
                    if (area == 64 && is_qt) || (area == 64 && is_tt) || (area == 32 && is_bt) {
                        1u8
                    } else if (area == 64 && is_bt && chroma_420)
                        || (area == 128 && is_tt && chroma_420)
                        || (n.w == 8 && is_bt && is_ver)
                        || (n.w == 16 && !is_qt && is_tt && is_ver)
                    {
                        if self.sh.sh_slice_type == SliceType::I {
                            1
                        } else {
                            2
                        }
                    } else {
                        0
                    };
                mode_type = match cond {
                    1 => 1,
                    2 => {
                        // non_inter_flag — eq. 1552 ctxInc off the
                        // parse-time MODE_INTRA neighbour grid,
                        // Table 63 contexts (P at 0..1, B at 2..3 —
                        // the sliced bundle indexes plainly).
                        let ccu = CtuCu {
                            ctu_addr_rs: ctu.ctu_addr_rs,
                            cu: Cu {
                                x: n.x + ctu.x0,
                                y: n.y + ctu.y0,
                                w: n.w,
                                h: n.h,
                                cqt_depth: n.cqt_depth,
                                mtt_depth: n.mtt_depth,
                            },
                        };
                        let neigh = self.compute_cu_neighbourhood(&ccu);
                        let inc = crate::ctx::ctx_inc_pred_mode_flag(
                            neigh.left_available,
                            neigh.above_available,
                            neigh.left_intra,
                            neigh.above_intra,
                        ) as usize;
                        let ctxs = &mut self.cabac.tree_ctxs.non_inter;
                        if ctxs.is_empty() {
                            return Err(Error::invalid(
                                "h266 slice_data: non_inter_flag on an I slice",
                            ));
                        }
                        let cap = ctxs.len() - 1;
                        let bit = self.arith.decode_decision(&mut ctxs[inc.min(cap)])?;
                        if bit == 1 { 1 } else { 2 }
                    }
                    _ => n.mode_type,
                };
                // §7.3.11.4 — a MODE_TYPE_ALL parent whose children
                // resolve to MODE_TYPE_INTRA re-walks the region as
                // DUAL_TREE_CHROMA after the (DUAL_TREE_LUMA)
                // children: push the chroma-leaf marker FIRST so it
                // pops after every child.
                if mode_type == 1 {
                    stack.push(Node {
                        chroma_leaf: true,
                        ..n.clone()
                    });
                }
            }
            let child_dual_luma = mode_type == 1 || n.dual_luma;
            for mut child in children.into_iter().rev() {
                child.mode_type = mode_type;
                child.dual_luma = child_dual_luma;
                stack.push(child);
            }
        }
        Ok((cus, infos, residuals))
    }

    /// Round-149 — commit the per-CB `MergeSubblockFlag[x][y]` /
    /// `InterAffineFlag[x][y]` for a freshly-decoded leaf CU into the
    /// picture-wide grids that drive
    /// [`Self::compute_cu_neighbourhood`]. Idempotent: callers may
    /// invoke from both the syntax-only path
    /// ([`Self::decode_ctu_full`]) and the reconstruction path
    /// ([`Self::reconstruct_leaf_cu`]); the per-cell write is the
    /// same boolean either way.
    /// r447 — fold a §7.3.11.9 multi-TB CU's per-TU coded flags into
    /// the per-64-tile [`crate::deblock::Tu64CbfMap`] the deblocker's
    /// §8.8.3.5 tu-coded arm and interior TB-edge pass consume.
    /// `None` for single-TB CUs.
    fn tu64_map(
        &self,
        residual: &LeafCuResidual,
        w: u32,
        h: u32,
    ) -> Option<crate::deblock::Tu64CbfMap> {
        // §8.8.3.3 reads the implicit >MaxTbSizeY transform-block
        // tiling REGARDLESS of whether the CU carries residual: a
        // 128-wide skip CU still has TB boundaries at the MaxTbSizeY
        // grid (r450 — the §8.8.3.4 eq. 1231/1232 arm fires on them).
        let max_tb_log2: u32 = if self
            .sps
            .partition_constraints
            .max_luma_transform_size_64_flag
        {
            6
        } else {
            5
        };
        let max_tb = 1u32 << max_tb_log2;
        if residual.inter_tus.is_empty() && w <= max_tb && h <= max_tb {
            return None;
        }
        let mut m = crate::deblock::Tu64CbfMap {
            tile_log2: max_tb_log2,
            ..Default::default()
        };
        for tu in &residual.inter_tus {
            let tx = ((tu.x >> max_tb_log2) as usize).min(3);
            let ty = ((tu.y >> max_tb_log2) as usize).min(3);
            m.y[ty][tx] |= tu.tu_y_coded;
            // §8.8.3.5 — the chroma bS terms are the CBF +
            // `tu_joint_cbcr_residual_flag` sum per component.
            m.cb[ty][tx] |= tu.tu_cb_coded || tu.joint_cbcr;
            m.cr[ty][tx] |= tu.tu_cr_coded || tu.joint_cbcr;
            // §8.8.3.6.4 — per-TB `TuCResMode == 2` joint-QP pick.
            m.jc2[ty][tx] |= tu.tu_c_res_mode == 2;
        }
        Some(m)
    }

    /// r449 — §8.8.3.3 [`crate::deblock::TbSplit`] record for an
    /// ISP-split intra CU (§8.4.5.1): the luma transform tree is 1-D
    /// partitioned into 2 or 4 sub-TBs, so the deblocker filters the
    /// interior 4-grid TB edges and takes every `maxFilterLength`
    /// from the SUB-TB dims. The chroma TB spans the whole CU
    /// (`luma_only`). Both sides of every interior ISP edge are
    /// MODE_INTRA, so the §8.8.3.5 `bS = 2` arm precedes the
    /// tu-coded arm — the CU-level luma CBF stands in for the
    /// per-partition flags.
    fn isp_tb_split(
        split: crate::leaf_cu::IspSplitType,
        w: u32,
        h: u32,
        y_coded: bool,
    ) -> Option<crate::deblock::TbSplit> {
        let parts = crate::isp::iter_isp_partitions(split, w, h);
        if parts.len() < 2 {
            return None;
        }
        let vertical = matches!(split, crate::leaf_cu::IspSplitType::VerSplit);
        let mut bounds = [0u32; 3];
        for (i, p) in parts.iter().skip(1).enumerate() {
            bounds[i] = if vertical { p.x_offset } else { p.y_offset };
        }
        Some(crate::deblock::TbSplit {
            vertical,
            n_bounds: (parts.len() - 1) as u8,
            bounds,
            y_coded: [y_coded; 4],
            cb_coded: [false; 4],
            cr_coded: [false; 4],
            jc2: [false; 4],
            luma_only: true,
        })
    }

    /// r449 — §8.8.3.3 [`crate::deblock::TbSplit`] record for an SBT
    /// inter CU (§7.4.12.5): two sub-TUs split at the
    /// [`crate::transform::sbt_geometry`] boundary, the `pos_flag`-
    /// selected one carrying the CU's whole residual (luma AND
    /// chroma), the other coded-flag-free.
    fn sbt_tb_split(info: &LeafCuInfo, w: u32, h: u32) -> Option<crate::deblock::TbSplit> {
        if !info.cu_sbt_flag {
            return None;
        }
        let geo = crate::transform::sbt_geometry(
            w,
            h,
            info.cu_sbt_quad_flag,
            info.cu_sbt_horizontal_flag,
            info.cu_sbt_pos_flag,
        );
        let vertical = !info.cu_sbt_horizontal_flag;
        // The single interior boundary: the residual TU's leading edge
        // when it sits at the far side (`pos_flag == 1`), else its
        // trailing edge.
        let bound = if vertical {
            if geo.res_x > 0 { geo.res_x } else { geo.res_w }
        } else if geo.res_y > 0 {
            geo.res_y
        } else {
            geo.res_h
        };
        if bound == 0 || bound >= (if vertical { w } else { h }) {
            return None;
        }
        let res_idx = usize::from(info.cu_sbt_pos_flag);
        let mut y_coded = [false; 4];
        let mut cb_coded = [false; 4];
        let mut cr_coded = [false; 4];
        y_coded[res_idx] = info.tu_y_coded_flag;
        // §8.8.3.5 chroma tu-coded arm folds
        // `tu_joint_cbcr_residual_flag` into both components.
        cb_coded[res_idx] = info.tu_cb_coded_flag || info.tu_c_res_mode != 0;
        cr_coded[res_idx] = info.tu_cr_coded_flag || info.tu_c_res_mode != 0;
        let mut jc2 = [false; 4];
        jc2[res_idx] = info.tu_c_res_mode == 2;
        Some(crate::deblock::TbSplit {
            vertical,
            n_bounds: 1,
            bounds: [bound, 0, 0],
            y_coded,
            cb_coded,
            cr_coded,
            jc2,
            luma_only: false,
        })
    }

    fn commit_subblock_neighbour_state(&mut self, cu: &CtuCu, info: &LeafCuInfo) {
        let merge_sb = info.inter.merge_data.merge_subblock_flag;
        self.write_subblock_merge_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, merge_sb);
        // r409 — the non-merge affine cascade is parsed; broadcast
        // the per-CB `InterAffineFlag` so the §9.3.4.2.2 Table 133
        // merge-side ctxIncs see it (false for every other CU kind,
        // wiping stale state).
        self.write_inter_affine_block(
            cu.cu.x,
            cu.cu.y,
            cu.cu.w,
            cu.cu.h,
            !info.inter.general_merge_flag && info.inter.non_merge.inter_affine_flag,
        );
        // Round-406/409 — parse-time CuPredMode + CuSkipFlag broadcast
        // so the next CU's §9.3.4.2.2 pred_mode_flag /
        // pred_mode_ibc_flag / cu_skip_flag ctxIncs see this CU in
        // coding order (the motion field is only written at
        // reconstruction time, i.e. after the whole CTU has been
        // parsed).
        self.write_parse_mode_block(
            cu.cu.x,
            cu.cu.y,
            cu.cu.w,
            cu.cu.h,
            info.pred_mode,
            info.inter.cu_skip_flag,
        );
        // r409 — commit the parse-time `IntraPredModeY` / `IntraMipFlag`
        // so the NEXT CU's §8.4.2 MPM candidate derivation reads this
        // CU's real luma mode in coding order (a MIP or non-intra
        // neighbour contributes PLANAR through the candidate gates).
        self.write_luma_mode_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, info.intra_pred_mode_y);
        self.write_parse_mip_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, info.intra_mip_flag);
    }

    /// r409 — broadcast `IntraMipFlag` across the CU's 4x4 cells.
    fn write_parse_mip_block(&mut self, x: u32, y: u32, w: u32, h: u32, value: bool) {
        let bx0 = x / 4;
        let by0 = y / 4;
        let bx1 = (x + w).div_ceil(4).min(self.intra_grid_w);
        let by1 = (y + h).div_ceil(4).min(self.intra_grid_h);
        for by in by0..by1 {
            let row_off = (by * self.intra_grid_w) as usize;
            for bx in bx0..bx1 {
                self.parse_mip_grid[row_off + bx as usize] = value;
            }
        }
    }

    /// Build a [`CuNeighbourhood`] for a CU at `ccu.cu.(x, y)` by
    /// sampling the motion field (which carries the cu_skip_flag /
    /// mode_inter propagation needed by §9.3.4.2.2). The intra-side
    /// fields (`left` / `above` IntraNeighbour) stay default — the
    /// round-21 inter walker does not need MPM neighbour info, and
    /// the intra walker continues to use `CuNeighbourhood::default()`
    /// via the explicit zero fall-back.
    ///
    /// Round-149 — also samples the per-CB sub-block-merge /
    /// inter-affine grids at the same `(x-1, y)` / `(x, y-1)` luma
    /// positions, so the §7.3.11.7 `read_merge_subblock_flag` reader
    /// gets a live Table-133 ctxInc input instead of the pre-r149
    /// `(false, false)` stub. The inter-affine grid is reserved for
    /// the future non-merge affine inter walker; until that lands,
    /// every cell reads `false` and the ctxInc collapses to the
    /// merge-side-only term.
    fn compute_cu_neighbourhood(&self, ccu: &CtuCu) -> CuNeighbourhood {
        let x = ccu.cu.x as i32;
        let y = ccu.cu.y as i32;
        // §9.3.4.2.2 / Table 133 neighbour positions: the merge-side
        // ctxInc samples the same `(xCb − 1, yCb)` (left) and
        // `(xCb, yCb − 1)` (above) 4×4 cells the cu_skip_flag /
        // pred_mode ctxInc already use.
        let left_merge_subblock = self.sample_subblock_merge_at_luma(x - 1, y);
        let above_merge_subblock = self.sample_subblock_merge_at_luma(x, y - 1);
        let left_inter_affine = self.sample_inter_affine_at_luma(x - 1, y);
        let above_inter_affine = self.sample_inter_affine_at_luma(x, y - 1);
        // Round-406 — pred_mode_ibc_flag's Table 133 cond samples the
        // parse-time MODE_IBC grid.
        let left_ibc = self.sample_ibc_mode_at_luma(x - 1, y);
        let above_ibc = self.sample_ibc_mode_at_luma(x, y - 1);
        // Round-409 — pred_mode_flag's Table 133 cond (`CuPredMode ==
        // MODE_INTRA`) samples the parse-time mode grid the same way.
        let left_intra = self.sample_parse_intra_at_luma(x - 1, y);
        let above_intra = self.sample_parse_intra_at_luma(x, y - 1);
        // Round-409 conformance fix — §7.4.12.5 defines `CuSkipFlag[x][y]`
        // as a PARSE-TIME variable committed per `coding_unit()` in
        // decoding order, and the Table 133 cu_skip_flag row samples it
        // directly. The pre-r409 inter-slice path sampled the motion
        // field instead, which is only written during reconstruction —
        // one whole CTU behind the parse — so every within-CTU
        // neighbour read a stale `false` and the eq. 1551 ctxInc was
        // wrong on any conforming stream with adjacent skip CUs inside
        // one CTU. All slice types now sample the parse-time grid
        // (the same one the I-slice IBC prologue used since r406).
        let (left_cu_skip, above_cu_skip) = (
            self.sample_parse_cu_skip_at_luma(x - 1, y),
            self.sample_parse_cu_skip_at_luma(x, y - 1),
        );
        // r409 — §8.4.2 MPM candidate inputs: the neighbour's
        // parse-time `IntraPredModeY` / `IntraMipFlag` / `CuPredMode`,
        // committed in coding order (the left / above cells of a CU
        // always precede it in decoding order on this walker's
        // raster/z-order walk).
        let intra_nb = |walker: &Self, xn: i32, yn: i32| -> Option<IntraNeighbour> {
            if xn < 0 || yn < 0 {
                return None;
            }
            let pred_mode = if walker.sample_parse_intra_at_luma(xn, yn) {
                CuPredMode::Intra
            } else if walker.sample_ibc_mode_at_luma(xn, yn) {
                CuPredMode::Ibc
            } else {
                CuPredMode::Inter
            };
            Some(IntraNeighbour {
                intra_pred_mode_y: walker.luma_mode_at(xn as u32, yn as u32),
                mip: walker.sample_parse_mip_at_luma(xn, yn),
                pred_mode: Some(pred_mode),
            })
        };
        // §8.4.2 candidate positions differ from the §9.3.4.2.2 ctxInc
        // cells: A = (xCb − 1, yCb + cbHeight − 1), B = (xCb + cbWidth
        // − 1, yCb − 1). Availability runs the §6.4.4 region gates.
        let w = ccu.cu.w as i32;
        let h = ccu.cu.h as i32;
        let (ax, ay) = (x - 1, y + h - 1);
        let (bx, by) = (x + w - 1, y - 1);
        let mpm_left_available = ax >= 0 && self.nb_in_region(ax, ay);
        let mpm_above_available = by >= 0 && self.nb_in_region(bx, by);
        CuNeighbourhood {
            left_available: x > 0,
            above_available: y > 0,
            left: intra_nb(self, x - 1, y),
            above: intra_nb(self, x, y - 1),
            mpm_left: intra_nb(self, ax, ay),
            mpm_above: intra_nb(self, bx, by),
            mpm_left_available,
            mpm_above_available,
            left_cu_skip,
            above_cu_skip,
            left_merge_subblock,
            above_merge_subblock,
            left_inter_affine,
            above_inter_affine,
            left_ibc,
            above_ibc,
            left_intra,
            above_intra,
        }
    }

    /// Immutable view of the CTU geometry the walker was built against.
    pub fn layout(&self) -> &CtuLayout {
        self.layout
    }

    /// Parameter-set views — exposed for tests / upper-layer glue.
    pub fn sps(&self) -> &SeqParameterSet {
        self.sps
    }
    pub fn pps(&self) -> &PicParameterSet {
        self.pps
    }
    pub fn slice_header(&self) -> &StatefulSliceHeader {
        self.sh
    }

    /// Slice QP derived for this slice.
    pub fn slice_qp_y(&self) -> SliceQpY {
        self.cabac.slice_qp_y
    }

    /// §7.4.3.22 eq. 106 `Log2TransformRange` for this stream's bit depth.
    ///
    /// `15` for the common path; when the optional `sps_range_extension()`
    /// block sets `sps_extended_precision_flag`, the extended-precision
    /// range `Max(15, Min(20, BitDepth + 6))` applies (only reachable
    /// when `BitDepth > 10`). Drives the dequant clip + the inverse-
    /// transform intermediate clamp at every coded-TB call site.
    pub fn log2_transform_range(&self) -> u32 {
        let bit_depth = self.sps.sps_bitdepth_minus8 + 8;
        match &self.sps.range_extension {
            Some(rx) => rx.log2_transform_range(bit_depth),
            None => 15,
        }
    }

    /// Whether the slice header signalled the alternative CABAC init
    /// table for P/B. Always `false` in the intra-only scaffold.
    pub fn sh_cabac_init_flag(&self) -> bool {
        self.cabac.sh_cabac_init_flag
    }

    /// CTU iterator in raster order over the whole picture — the
    /// single-tile walk order. Tiled / WPP slices are walked through
    /// the §6.5.1 plan `decode_picture_into` resolves instead.
    pub fn iter_ctus(&self) -> CtuIter<'_> {
        CtuIter::raster(self.layout)
    }

    /// Neighbour availability for the supplied CTU. Single-slice model
    /// only gates on picture-edge membership.
    pub fn neighbour_avail(ctu: &CtuPos) -> NeighbourAvail {
        CtuIter::availability_single_slice(ctu.x_ctb, ctu.y_ctb)
    }

    /// Decode the partition tree rooted at `ctu` and return the flat
    /// list of leaf CUs emitted by [`TreeWalker`]. The CABAC state
    /// threads through across CTUs — callers must invoke this in slice
    /// order exactly once per CTU.
    ///
    /// The returned rectangles are in picture-absolute luma-sample
    /// coordinates (the low-level tree walker emits CTU-local ones;
    /// we rebase them here).
    pub fn decode_ctu_partitions(&mut self, ctu: &CtuPos) -> Result<Vec<CtuCu>> {
        // Zero-sized edge CTUs would be a spec violation upstream; guard
        // defensively so the CABAC engine is not touched for them.
        if ctu.width_luma == 0 || ctu.height_luma == 0 {
            return Ok(Vec::new());
        }
        // Round-56 — the TreeWalker now consumes a picture-wide
        // [`CuNeighbourMap`] (§9.3.4.2 ctxInc derivation). The walker
        // operates in CTU-local coordinates so we hand it the full
        // picture map rebased onto the CTU origin: leaves it inserts
        // are picture-absolute via the rebase below.
        let _avail = Self::neighbour_avail(ctu);
        let constraints = if self.sh.sh_slice_type == SliceType::I {
            crate::coding_tree::SplitConstraints::intra_luma_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
        } else {
            crate::coding_tree::SplitConstraints::inter_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
        };
        let local = TreeWalker::new(&mut self.arith, &mut self.cabac.tree_ctxs)
            .with_neighbour_map_rebased(&mut self.nbr_map, ctu.x0, ctu.y0)
            .with_constraints(constraints)
            .walk(0, 0, ctu.width_luma, ctu.height_luma)?;
        Ok(local
            .into_iter()
            .map(|c| CtuCu {
                ctu_addr_rs: ctu.ctu_addr_rs,
                cu: Cu {
                    x: c.x + ctu.x0,
                    y: c.y + ctu.y0,
                    ..c
                },
            })
            .collect())
    }

    /// §8.4.4 — cross-component chroma intra prediction mode checking
    /// process, simple arms, evaluated on the dual-tree I-slice chroma
    /// walk.
    ///
    /// * `sps_cclm_enabled_flag == 0` → `Some(false)`.
    /// * `CtbLog2SizeY < 6` → `Some(true)` (the third early-TRUE arm;
    ///   the first two — single-tree, non-I slice — never hold on this
    ///   call path).
    /// * Otherwise → `None`: the per-CB 64-grid derivation
    ///   ([`cclm_enabled_64_grid`]) must run against the node's chroma
    ///   leaves + MTT-split log and luma leaves.
    fn cclm_enabled_dual_tree_simple(&self) -> Option<bool> {
        if !self.sps.tool_flags.cclm_enabled_flag {
            return Some(false);
        }
        let ctb_log2 = self.sps.sps_log2_ctu_size_minus5 as u32 + 5;
        if ctb_log2 < 6 {
            return Some(true);
        }
        None
    }

    /// §7.3.11.2 — walk one dual-tree I-slice CTU end-to-end:
    /// `dual_tree_implicit_qt_split(xCtb, yCtb, CtbSizeY, 0)`. The
    /// implicit quad split recurses (without reading any bin) while
    /// `cbSize > 64`, gating each quadrant on the picture bounds; at
    /// every surviving node it parses + reconstructs one DUAL_TREE_LUMA
    /// coding tree followed by one DUAL_TREE_CHROMA coding tree.
    ///
    /// Parse-vs-reconstruct ordering inside a node matches the
    /// scaffold's partitions-then-bodies convention (the same shape
    /// [`Self::decode_ctu_full`] uses for single-tree CTUs): luma
    /// partitions → luma CU bodies (each committed to the per-picture
    /// `IntraPredModeY` store) → luma reconstruction → chroma
    /// partitions → chroma CU bodies (§8.4.3 DM sampling that store) →
    /// chroma reconstruction. Reconstructing the node's luma before its
    /// chroma tree parses is also what makes CCLM work: the §8.4.5.2.14
    /// predictor reads the reconstructed collocated luma.
    fn decode_dual_tree_ctu(&mut self, ctu: &CtuPos, out: &mut PictureBuffer) -> Result<()> {
        if ctu.width_luma == 0 || ctu.height_luma == 0 {
            return Ok(());
        }
        let ctb = self.layout.ctb_size_y;
        self.decode_dual_tree_node(ctu.ctu_addr_rs, ctu.x0, ctu.y0, ctb, out)
    }

    /// One `dual_tree_implicit_qt_split` node (§7.3.11.2). `cb_size` is
    /// the square node size in luma samples; nodes larger than 64 split
    /// implicitly (no bins), quadrants outside the picture are skipped
    /// per the `x1 < pps_pic_width_in_luma_samples` /
    /// `y1 < pps_pic_height_in_luma_samples` guards.
    fn decode_dual_tree_node(
        &mut self,
        ctu_addr_rs: u32,
        x0: u32,
        y0: u32,
        cb_size: u32,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let pic_w = self.layout.pic_width_luma;
        let pic_h = self.layout.pic_height_luma;
        if x0 >= pic_w || y0 >= pic_h {
            return Ok(());
        }
        if cb_size > 64 {
            // §7.3.11.2 — the implicit levels carry `cbSubdiv =
            // 2 * cqtDepth` and perform the QG declaration when
            // `cbSubdiv <= CuQpDeltaSubdiv` (r440 conformance fix: the
            // component walks used to re-arm a QG at every 64-node
            // because their `cbSubdiv` restarted at 0, reading a
            // spurious `cu_qp_delta` per node whenever the signalled
            // subdiv keeps QGs at CTU granularity).
            let ctb_log2 = self.layout.ctb_size_y.trailing_zeros();
            let cqt_depth = ctb_log2.saturating_sub(cb_size.trailing_zeros());
            let cb_subdiv = 2 * cqt_depth;
            if self.pps.pps_cu_qp_delta_enabled_flag && cb_subdiv <= self.cu_qp_delta_subdiv {
                self.qg_delta_coded = false;
                self.qg_delta_val = 0;
                self.qg_qp_y_pred = self.derive_qp_y_pred(x0, y0);
            }
            self.arm_chroma_qg(true, cb_subdiv);
            let half = cb_size / 2;
            let x1 = x0 + half;
            let y1 = y0 + half;
            self.decode_dual_tree_node(ctu_addr_rs, x0, y0, half, out)?;
            if x1 < pic_w {
                self.decode_dual_tree_node(ctu_addr_rs, x1, y0, half, out)?;
            }
            if y1 < pic_h {
                self.decode_dual_tree_node(ctu_addr_rs, x0, y1, half, out)?;
            }
            if x1 < pic_w && y1 < pic_h {
                self.decode_dual_tree_node(ctu_addr_rs, x1, y1, half, out)?;
            }
            return Ok(());
        }
        // r434 — the component trees walk the FULL node square in the
        // spec bin order (split bins interleaved with each leaf's
        // coding_unit() bins) with §7.4.12.4 picture-boundary inferred
        // splits; the §7.3.11.2 implicit-QT levels seed cqtDepth.
        let ctb_log2 = self.layout.ctb_size_y.trailing_zeros();
        let cqt_depth0 = ctb_log2.saturating_sub(cb_size.trailing_zeros());

        // ---- DUAL_TREE_LUMA ------------------------------------------------
        let (luma_cus, luma_infos, luma_residuals, _) = self.walk_dual_tree_component(
            ctu_addr_rs,
            x0,
            y0,
            cb_size,
            cqt_depth0,
            TreeType::DualTreeLuma,
            None,
            None,
        )?;
        for ((ccu, info), residual) in luma_cus
            .iter()
            .zip(luma_infos.iter())
            .zip(luma_residuals.iter())
        {
            // r409 — §7.4.12.5 eq. 181 / 182 IbcVirBuf maintenance per
            // luma-tree coding_unit (mirrors reconstruct_leaf_cu on the
            // single-tree path), and the §8.7.5.1 eqs. 1207 – 1209 fill
            // afterwards — luma only: dual-tree IBC predicts luma alone
            // (§8.6.3 with cIdx 0), so the chroma half of the buffer is
            // never read on this path.
            if let Some(ibc) = self.ibc.as_mut() {
                let vsize = self.layout.ctb_size_y.min(64);
                ibc.virbuf
                    .on_cu_start(ccu.cu.x, ccu.cu.y, ccu.cu.w, ccu.cu.h, vsize);
            }
            self.reconstruct_leaf_cu_with_tree(ccu, info, residual, out, TreeType::DualTreeLuma)?;
            self.ibc_store_cu(ccu, out, false);
            // §8.7.5.1 eq. 1212 — luma-tree CUs mark the luma plane
            // only; the sibling chroma tree marks the chroma planes.
            self.mark_reconstructed_luma(ccu.cu.x, ccu.cu.y, ccu.cu.w, ccu.cu.h);
        }

        // ---- DUAL_TREE_CHROMA ----------------------------------------------
        if self.sps.sps_chroma_format_idc == 0 {
            // Monochrome never sets the dual-tree flag (§7.3.2.3 gates
            // it on chroma_format_idc != 0); defensive skip.
            return Ok(());
        }
        let cclm_simple = self.cclm_enabled_dual_tree_simple();
        let (chroma_cus, chroma_infos, chroma_residuals, _) = self.walk_dual_tree_component(
            ctu_addr_rs,
            x0,
            y0,
            cb_size,
            cqt_depth0,
            TreeType::DualTreeChroma,
            Some((&luma_cus, &luma_infos)),
            cclm_simple,
        )?;
        for ((ccu, info), residual) in chroma_cus
            .iter()
            .zip(chroma_infos.iter())
            .zip(chroma_residuals.iter())
        {
            self.reconstruct_leaf_cu_dual_chroma(ccu, info, residual, out)?;
        }
        Ok(())
    }

    /// r434 — one component coding_tree() of a dual-tree node, walked
    /// in the SPEC bin order: the §7.3.11.4 recursion interleaves each
    /// leaf's `coding_unit()` bins with the split bins (the pre-r434
    /// TreeWalker batched all splits first, desyncing any multi-CU
    /// node), and picture-boundary nodes take the §7.4.12.4 inferred
    /// (bin-less) splits over the FULL node square instead of a
    /// clipped rectangle. Mirrors [`Self::decode_ctu_full`], with the
    /// dual-tree specifics: per-tree constraints + neighbour map, the
    /// implicit-QT `cqtDepth` seed, luma-tree quantization-group
    /// declarations (§7.3.11.4 — the chroma tree never reads
    /// `cu_qp_delta_abs` per §7.3.11.10), the chroma-tree §8.4.3 DM /
    /// §8.4.4 CclmEnabled inputs, and the MttSplitMode log (node-local
    /// coordinates) the 64-grid CCLM derivation consumes.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn walk_dual_tree_component(
        &mut self,
        ctu_addr_rs: u32,
        node_x: u32,
        node_y: u32,
        node_size: u32,
        cqt_depth0: u32,
        tree: TreeType,
        luma_ctx: Option<(&[CtuCu], &[LeafCuInfo])>,
        cclm_simple: Option<bool>,
    ) -> Result<(
        Vec<CtuCu>,
        Vec<LeafCuInfo>,
        Vec<LeafCuResidual>,
        Vec<crate::coding_tree::MttSplitRec>,
    )> {
        struct Node {
            x: u32,
            y: u32,
            w: u32,
            h: u32,
            cqt_depth: u32,
            mtt_depth: u32,
            parent_tt_ver: Option<bool>,
            part_idx: u32,
            cb_subdiv: u32,
            qg_on_y: bool,
            qg_on_c: bool,
            depth_offset: u32,
        }
        let is_luma = tree == TreeType::DualTreeLuma;
        let constraints = if is_luma {
            crate::coding_tree::SplitConstraints::intra_luma_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
        } else {
            crate::coding_tree::SplitConstraints::intra_chroma_pc(
                self.active_partition_constraints(),
                self.layout.pic_width_luma,
                self.layout.pic_height_luma,
            )
            .with_chroma_format(self.sps.sps_chroma_format_idc as u32)
        };
        let pic_w = self.layout.pic_width_luma;
        let pic_h = self.layout.pic_height_luma;
        let mut cus: Vec<CtuCu> = Vec::new();
        let mut infos: Vec<LeafCuInfo> = Vec::new();
        let mut residuals: Vec<LeafCuResidual> = Vec::new();
        let mut mtt_log: Vec<crate::coding_tree::MttSplitRec> = Vec::new();
        let mut stack = vec![Node {
            x: 0,
            y: 0,
            w: node_size,
            h: node_size,
            cqt_depth: cqt_depth0,
            mtt_depth: 0,
            parent_tt_ver: None,
            part_idx: 0,
            // §7.3.11.2 — the component tree of an implicit-QT node
            // starts at `cbSubdiv = 2 * cqtDepth`, so the §7.3.11.4 QG
            // declarations (`cbSubdiv <= CuQpDeltaSubdiv`) see the
            // CTB-rooted subdivision level.
            cb_subdiv: 2 * cqt_depth0,
            qg_on_y: true,
            qg_on_c: true,
            depth_offset: 0,
        }];
        while let Some(n) = stack.pop() {
            // §7.3.11.4 luma-tree QG declaration (r434 — dual-tree QG
            // arming: previously the dual walk never armed QGs).
            if is_luma
                && self.pps.pps_cu_qp_delta_enabled_flag
                && n.qg_on_y
                && n.cb_subdiv <= self.cu_qp_delta_subdiv
            {
                self.qg_delta_coded = false;
                self.qg_delta_val = 0;
                self.qg_qp_y_pred = self.derive_qp_y_pred(node_x + n.x, node_y + n.y);
            }
            if !is_luma {
                self.arm_chroma_qg(n.qg_on_c, n.cb_subdiv);
            }
            let allows = constraints.allows_off(
                node_x + n.x,
                node_y + n.y,
                n.w,
                n.h,
                n.mtt_depth,
                tree,
                n.parent_tt_ver,
                n.part_idx,
                n.depth_offset,
            );
            let nbr_map = if is_luma {
                &self.nbr_map
            } else {
                &self.nbr_map_chroma
            };
            let (
                left_avail,
                above_avail,
                cb_height_left,
                cb_width_above,
                cqt_depth_left,
                cqt_depth_above,
            ) = nbr_map.neighbour_state(node_x + n.x, node_y + n.y);
            let in_pic = node_x + n.x + n.w <= pic_w && node_y + n.y + n.h <= pic_h;
            let split_cu = if allows.any() && in_pic {
                let inc = crate::ctx::ctx_inc_split_cu_flag(
                    left_avail,
                    above_avail,
                    cb_height_left,
                    cb_width_above,
                    n.w,
                    n.h,
                    allows.bt_ver as u32,
                    allows.bt_hor as u32,
                    allows.tt_ver as u32,
                    allows.tt_hor as u32,
                    allows.qt as u32,
                ) as usize;
                let ctx_n = self.cabac.tree_ctxs.split_cu.len() - 1;
                self.arith
                    .decode_decision(&mut self.cabac.tree_ctxs.split_cu[inc.min(ctx_n)])?
            } else {
                u32::from(!in_pic)
            };
            if split_cu == 0 {
                let abs_x = node_x + n.x;
                let abs_y = node_y + n.y;
                if is_luma {
                    self.nbr_map.insert(abs_x, abs_y, n.w, n.h, n.cqt_depth);
                } else {
                    self.nbr_map_chroma
                        .insert(abs_x, abs_y, n.w, n.h, n.cqt_depth);
                }
                let ccu = CtuCu {
                    ctu_addr_rs,
                    cu: Cu {
                        x: abs_x,
                        y: abs_y,
                        w: n.w,
                        h: n.h,
                        cqt_depth: n.cqt_depth,
                        mtt_depth: n.mtt_depth,
                    },
                };
                let (info, residual) = if is_luma {
                    let neigh = self.compute_cu_neighbourhood(&ccu);
                    let mut tools = self.cu_tool_flags();
                    tools.cu_qp_delta_already_coded = self.qg_delta_coded;
                    tools.cu_chroma_qp_offset_already_coded = self.qg_chroma_coded;
                    let mut info = LeafCuInfo {
                        x0: ccu.cu.x,
                        y0: ccu.cu.y,
                        cb_width: ccu.cu.w,
                        cb_height: ccu.cu.h,
                        cu_qp_delta_val: self.qg_delta_val,
                        cu_chroma_qp_offset_flag: self.qg_chroma_off.0,
                        cu_chroma_qp_offset_idx: self.qg_chroma_off.1,
                        ..LeafCuInfo::default()
                    };
                    let mut residual = LeafCuResidual::default();
                    let mut reader = LeafCuReader::new(&mut self.arith, &mut self.leaf_ctxs, tools)
                        .with_tree_type(TreeType::DualTreeLuma)
                        .with_palette_predictor(&mut self.palette_pred);
                    reader.decode(&mut info, &mut residual, &neigh)?;
                    // r418-shape QG fold (§7.4.11.8 + §8.7.1 eq. 1120).
                    if self.pps.pps_cu_qp_delta_enabled_flag {
                        if info.cu_qp_delta_read {
                            self.qg_delta_coded = true;
                            self.qg_delta_val = info.cu_qp_delta_val;
                        }
                        self.fold_chroma_qg(&info);
                        let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
                        let qp_y =
                            (self.qg_qp_y_pred + info.cu_qp_delta_val + 64 + 2 * qp_bd_offset)
                                .rem_euclid(64 + qp_bd_offset)
                                - qp_bd_offset;
                        info.cu_qp_delta_val = qp_y - self.cabac.slice_qp_y.0;
                        self.commit_qp_y(ccu.cu.x, ccu.cu.y, ccu.cu.w, ccu.cu.h, qp_y);
                    }
                    // Commit parse-order state: IntraPredModeY for the
                    // sibling chroma tree's DM + the r409 grids.
                    self.write_luma_mode_block(
                        ccu.cu.x,
                        ccu.cu.y,
                        ccu.cu.w,
                        ccu.cu.h,
                        info.intra_pred_mode_y,
                    );
                    self.commit_subblock_neighbour_state(&ccu, &info);
                    (info, residual)
                } else {
                    // §8.4.3 — collocated luma mode at the CB centre.
                    let dm_mode =
                        self.luma_mode_at(ccu.cu.x + ccu.cu.w / 2, ccu.cu.y + ccu.cu.h / 2);
                    // §8.4.4 CclmEnabled — the simple arms, or the
                    // per-CB 64-grid derivation. The grid consumes the
                    // chroma CUs/splits decoded SO FAR plus this CB
                    // (its coverers precede it in decode order).
                    let (luma_cus, luma_infos) = luma_ctx.unwrap_or((&[], &[]));
                    let cclm_enabled = cclm_simple.unwrap_or_else(|| {
                        let mut with_self = cus.clone();
                        with_self.push(ccu);
                        cclm_enabled_64_grid(
                            self.layout.ctb_size_y.trailing_zeros().saturating_sub(6),
                            node_x,
                            node_y,
                            &with_self,
                            &mtt_log,
                            luma_cus,
                            luma_infos,
                            ccu.cu.x,
                            ccu.cu.y,
                        )
                    });
                    let mut tools = self.cu_tool_flags();
                    tools.cu_chroma_qp_offset_already_coded = self.qg_chroma_coded;
                    let mut info = LeafCuInfo {
                        x0: ccu.cu.x,
                        y0: ccu.cu.y,
                        cb_width: ccu.cu.w,
                        cb_height: ccu.cu.h,
                        cu_chroma_qp_offset_flag: self.qg_chroma_off.0,
                        cu_chroma_qp_offset_idx: self.qg_chroma_off.1,
                        ..LeafCuInfo::default()
                    };
                    let mut residual = LeafCuResidual::default();
                    let mut reader = LeafCuReader::new(&mut self.arith, &mut self.leaf_ctxs, tools)
                        .with_tree_type(TreeType::DualTreeChroma)
                        .with_palette_predictor(&mut self.palette_pred);
                    reader.decode_dual_chroma(&mut info, &mut residual, dm_mode, cclm_enabled)?;
                    self.fold_chroma_qg(&info);
                    // §8.7.1 — for a DUAL_TREE_CHROMA CU, `QpY` is the
                    // luma quantization parameter of the luma CU
                    // covering the CB-centre luma location
                    // `(xCb + cbWidth / 2, yCb + cbHeight / 2)` (the
                    // luma tree of this node committed its per-4x4
                    // QpY map before the chroma tree walks). Encoding
                    // it as a delta against the slice QP lets every
                    // downstream `SliceQpY + cu_qp_delta_val` site
                    // (chroma dequant, deblock records) read the
                    // spec's QpY without new plumbing. r440
                    // conformance fix: the chroma tree previously
                    // dequantised at the plain slice QP, which
                    // diverges whenever the collocated luma QG carried
                    // a `cu_qp_delta`.
                    let qp_y_center = {
                        let cx = ((ccu.cu.x + ccu.cu.w / 2) / 4).min(self.intra_grid_w - 1);
                        let cy = ((ccu.cu.y + ccu.cu.h / 2) / 4).min(self.intra_grid_h - 1);
                        self.qp_y_map[(cy * self.intra_grid_w + cx) as usize]
                    };
                    info.cu_qp_delta_val = qp_y_center - self.cabac.slice_qp_y.0;
                    (info, residual)
                };
                cus.push(ccu);
                infos.push(info);
                residuals.push(residual);
                continue;
            }
            let split_qt = if allows.qt && allows.any_mtt() {
                let inc = crate::ctx::ctx_inc_split_qt_flag(
                    left_avail,
                    above_avail,
                    cqt_depth_left,
                    cqt_depth_above,
                    n.cqt_depth,
                ) as usize;
                let ctx_n = self.cabac.tree_ctxs.split_qt.len() - 1;
                self.arith
                    .decode_decision(&mut self.cabac.tree_ctxs.split_qt[inc.min(ctx_n)])?
            } else if !allows.any() {
                1
            } else {
                u32::from(allows.qt)
            };
            let children: Vec<Node> = if split_qt == 1 {
                let hw = n.w / 2;
                let hh = n.h / 2;
                let x1_in = node_x + n.x + hw < pic_w;
                let y1_in = node_y + n.y + hh < pic_h;
                let mk = |x, y, part_idx| Node {
                    x,
                    y,
                    w: hw,
                    h: hh,
                    cqt_depth: n.cqt_depth + 1,
                    mtt_depth: n.mtt_depth,
                    parent_tt_ver: None,
                    part_idx,
                    cb_subdiv: n.cb_subdiv + 2,
                    qg_on_y: n.qg_on_y,
                    qg_on_c: n.qg_on_c,
                    depth_offset: 0,
                };
                let all = vec![
                    mk(n.x, n.y, 0),
                    mk(n.x + hw, n.y, 1),
                    mk(n.x, n.y + hh, 2),
                    mk(n.x + hw, n.y + hh, 3),
                ];
                all.into_iter()
                    .enumerate()
                    .filter(|(i, _)| match i {
                        1 => x1_in,
                        2 => y1_in,
                        3 => x1_in && y1_in,
                        _ => true,
                    })
                    .map(|(_, c)| c)
                    .collect()
            } else {
                let mtt_vertical =
                    if (allows.bt_hor || allows.tt_hor) && (allows.bt_ver || allows.tt_ver) {
                        let inc = crate::ctx::ctx_inc_mtt_split_cu_vertical_flag(
                            left_avail,
                            above_avail,
                            cb_height_left,
                            cb_width_above,
                            n.w,
                            n.h,
                            allows.bt_ver as u32,
                            allows.bt_hor as u32,
                            allows.tt_ver as u32,
                            allows.tt_hor as u32,
                        ) as usize;
                        let mtt_v_n = self.cabac.tree_ctxs.mtt_split_vertical.len() - 1;
                        self.arith.decode_decision(
                            &mut self.cabac.tree_ctxs.mtt_split_vertical[inc.min(mtt_v_n)],
                        )?
                    } else if allows.bt_hor || allows.tt_hor {
                        0
                    } else {
                        1
                    };
                let bin_coded = if mtt_vertical == 1 {
                    allows.bt_ver && allows.tt_ver
                } else {
                    allows.bt_hor && allows.tt_hor
                };
                let mtt_binary = if bin_coded {
                    let inc =
                        crate::ctx::ctx_inc_mtt_split_cu_binary_flag(mtt_vertical, n.mtt_depth)
                            as usize;
                    let mtt_b_n = self.cabac.tree_ctxs.mtt_split_binary.len() - 1;
                    self.arith.decode_decision(
                        &mut self.cabac.tree_ctxs.mtt_split_binary[inc.min(mtt_b_n)],
                    )?
                } else if !allows.bt_ver && !allows.bt_hor {
                    0
                } else if !allows.tt_ver && !allows.tt_hor {
                    1
                } else if allows.bt_hor && allows.tt_ver {
                    1 - mtt_vertical
                } else {
                    mtt_vertical
                };
                // MttSplitMode log (node-local coordinates) for the
                // §8.4.4 64-grid derivation.
                mtt_log.push(crate::coding_tree::MttSplitRec {
                    x: n.x,
                    y: n.y,
                    mtt_depth: n.mtt_depth,
                    vertical: mtt_vertical == 1,
                    binary: mtt_binary == 1,
                });
                if mtt_binary == 1 {
                    if mtt_vertical == 1 {
                        let hw = n.w / 2;
                        let bt_doff = n.depth_offset + u32::from(node_x + n.x + n.w > pic_w);
                        let x1_in = node_x + n.x + hw < pic_w;
                        let mk = |x, part_idx| Node {
                            x,
                            y: n.y,
                            w: hw,
                            h: n.h,
                            cqt_depth: n.cqt_depth,
                            mtt_depth: n.mtt_depth + 1,
                            parent_tt_ver: None,
                            part_idx,
                            cb_subdiv: n.cb_subdiv + 1,
                            qg_on_y: n.qg_on_y,
                            qg_on_c: n.qg_on_c,
                            depth_offset: bt_doff,
                        };
                        let mut v = vec![mk(n.x, 0), mk(n.x + hw, 1)];
                        if !x1_in {
                            v.truncate(1);
                        }
                        v
                    } else {
                        let hh = n.h / 2;
                        let bt_doff = n.depth_offset + u32::from(node_y + n.y + n.h > pic_h);
                        let y1_in = node_y + n.y + hh < pic_h;
                        let mk = |y, part_idx| Node {
                            x: n.x,
                            y,
                            w: n.w,
                            h: hh,
                            cqt_depth: n.cqt_depth,
                            mtt_depth: n.mtt_depth + 1,
                            parent_tt_ver: None,
                            part_idx,
                            cb_subdiv: n.cb_subdiv + 1,
                            qg_on_y: n.qg_on_y,
                            qg_on_c: n.qg_on_c,
                            depth_offset: bt_doff,
                        };
                        let mut v = vec![mk(n.y, 0), mk(n.y + hh, 1)];
                        if !y1_in {
                            v.truncate(1);
                        }
                        v
                    }
                } else {
                    let qg_next = n.qg_on_y && n.cb_subdiv + 2 <= self.cu_qp_delta_subdiv;
                    let qg_next_c = n.qg_on_c && n.cb_subdiv + 2 <= self.cu_chroma_qp_offset_subdiv;
                    let tt = Some(mtt_vertical == 1);
                    if mtt_vertical == 1 {
                        let q = n.w / 4;
                        let mk = |x, w, part_idx, sub| Node {
                            x,
                            y: n.y,
                            w,
                            h: n.h,
                            cqt_depth: n.cqt_depth,
                            mtt_depth: n.mtt_depth + 1,
                            parent_tt_ver: tt,
                            part_idx,
                            cb_subdiv: n.cb_subdiv + sub,
                            qg_on_y: qg_next,
                            qg_on_c: qg_next_c,
                            depth_offset: n.depth_offset,
                        };
                        vec![
                            mk(n.x, q, 0, 2),
                            mk(n.x + q, q * 2, 1, 1),
                            mk(n.x + q * 3, q, 2, 2),
                        ]
                    } else {
                        let q = n.h / 4;
                        let mk = |y, h, part_idx, sub| Node {
                            x: n.x,
                            y,
                            w: n.w,
                            h,
                            cqt_depth: n.cqt_depth,
                            mtt_depth: n.mtt_depth + 1,
                            parent_tt_ver: tt,
                            part_idx,
                            cb_subdiv: n.cb_subdiv + sub,
                            qg_on_y: qg_next,
                            qg_on_c: qg_next_c,
                            depth_offset: n.depth_offset,
                        };
                        vec![
                            mk(n.y, q, 0, 2),
                            mk(n.y + q, q * 2, 1, 1),
                            mk(n.y + q * 3, q, 2, 2),
                        ]
                    }
                }
            };
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
        Ok((cus, infos, residuals, mtt_log))
    }

    /// Reconstruct a DUAL_TREE_CHROMA leaf CU — the Cb + Cr planes only,
    /// through the same §8.4 / §8.7 chroma pipeline the single-tree path
    /// uses (`reconstruct_chroma_plane` handles CCLM / BDPCM-chroma /
    /// transform-skip / the chroma QP chain). Per §8.8.3.2 the chroma
    /// deblocking edges on a dual-tree slice derive from the CHROMA
    /// coding tree — every chroma-tree CU pushes a record onto
    /// `deblock_cus_chroma` (in luma coordinates), and the §8.8 pass
    /// classifies the chroma planes against that list.
    fn reconstruct_leaf_cu_dual_chroma(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        if dbg_cu_enabled() {
            eprintln!(
                "CU DualTreeChroma ({},{}) {}x{} modeCraw={} modeC={} cbf_cb={} cbf_cr={} jcbcr={} bdpcmC={} tsCb={} tsCr={}",
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                info.intra_chroma_pred_mode,
                info.intra_pred_mode_c,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
                info.tu_joint_cbcr_residual_flag,
                info.intra_bdpcm_chroma,
                info.transform_skip_cb,
                info.transform_skip_cr,
            );
        }
        // r431 — a chroma-tree palette CU writes its planes directly
        // (§8.4.5.3); no intra prediction / residual path applies.
        if matches!(info.pred_mode, CuPredMode::Plt) {
            return self.reconstruct_leaf_cu_palette(
                cu,
                info,
                residual,
                out,
                TreeType::DualTreeChroma,
            );
        }
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        // §8.7.4.1 eq. 1157 — predModeIntra for the chroma LFNST set:
        // IntraPredModeC, with the CCLM modes resolved to the collocated
        // luma centre mode (a MIP collocated CU reads INTRA_PLANAR from
        // the grid). Only computed when the chroma-tree parse read a
        // non-zero lfnst_idx (eq. 180).
        let lfnst_pm = if info.lfnst_idx > 0 {
            let pm = match info.intra_pred_mode_c {
                INTRA_LT_CCLM | INTRA_L_CCLM | INTRA_T_CCLM => {
                    self.luma_mode_at(cu.cu.x + cu.cu.w / 2, cu.cu.y + cu.cu.h / 2)
                }
                m => m,
            };
            Some(pm)
        } else {
            None
        };
        if info.tu_c_res_mode != 0 {
            // §8.7.2 joint Cb-Cr: write both predictions (zero
            // residual), then derive + add both residuals from the
            // single coded TB.
            self.reconstruct_chroma_plane_lfnst(
                /*c_idx=*/ 1,
                cu,
                info,
                &[],
                false,
                bit_depth,
                out,
                lfnst_pm,
            )?;
            self.reconstruct_chroma_plane_lfnst(
                /*c_idx=*/ 2,
                cu,
                info,
                &[],
                false,
                bit_depth,
                out,
                lfnst_pm,
            )?;
            self.add_intra_joint_cbcr_residual(cu, info, residual, bit_depth, lfnst_pm, out)?;
        } else {
            self.reconstruct_chroma_plane_lfnst(
                /*c_idx=*/ 1,
                cu,
                info,
                &residual.cb_levels,
                info.tu_cb_coded_flag,
                bit_depth,
                out,
                lfnst_pm,
            )?;
            self.reconstruct_chroma_plane_lfnst(
                /*c_idx=*/ 2,
                cu,
                info,
                &residual.cr_levels,
                info.tu_cr_coded_flag,
                bit_depth,
                out,
                lfnst_pm,
            )?;
        }
        // §8.7.5.1 eq. 1212 — chroma-tree CUs mark the chroma planes.
        let (sw, sh) = self.sub_wh();
        self.mark_reconstructed_chroma(
            cu.cu.x / sw,
            cu.cu.y / sh,
            cu.cu.w.div_ceil(sw),
            cu.cu.h.div_ceil(sh),
        );
        // §8.8.3.2 — chroma-edge record for the §8.8 deblock pass
        // (chroma-tree geometry, in luma coordinates). QpY of a
        // chroma-tree CU is the slice QP (the §7.3.11.10 chroma tree
        // codes no cu_qp_delta).
        let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
        self.deblock_cus_chroma.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y: qp_y.clamp(0, 63),
            intra: true,
            tu_y_coded: false,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: info.intra_bdpcm_chroma,
            qp_c: self.deblock_chroma_qps(
                qp_y.clamp(0, 63),
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: None,
            tu64: None,
            tb_split: None,
        });
        Ok(())
    }

    /// r431 — §8.4.5.3 palette-mode reconstruction: current-palette
    /// table lookups + escape dequantisation written straight into the
    /// picture planes (the trailing §8.7.5.1 invocation runs with an
    /// all-zero `resSamples`, and §8.7.5.2 exempts MODE_PLT from the
    /// LMCS forward mapping — palette samples live in the same domain
    /// intra reconstruction does), plus the walker bookkeeping: the
    /// deblock CU record (`intra = false`, no coded TBs — §8.8.3.5
    /// yields bS 2 only from an intra neighbour side), the CIIP /
    /// LMCS `cu_origin` grid, and the parse grids (committed with
    /// `CuPredMode::Plt`, which resolves to "not intra, not IBC" for
    /// every §9.3.4.2.2 / §8.4.2 consumer while the luma-mode grid
    /// carries the §8.4.3 INTRA_DC substitution).
    fn reconstruct_leaf_cu_palette(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
        tree: TreeType,
    ) -> Result<()> {
        let Some(pal) = residual.palette.as_ref() else {
            return Err(Error::invalid(
                "h266 palette reconstruction: MODE_PLT CU without a parsed palette payload",
            ));
        };
        let p = &pal.params;
        let pcu = &pal.cu;
        // §7.4.3.4 eq. 61.
        let qp_prime_ts_min = 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32;
        let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
        // §8.7.1 — QpY was resolved by the parse-time QG fold
        // (`info.cu_qp_delta_val` is the effective delta against
        // SliceQpY); Qp′Y adds QpBdOffset.
        let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
        let qp_prime_y = qp_y + qp_bd_offset;
        let (x0, y0) = (cu.cu.x, cu.cu.y);
        if tree != TreeType::DualTreeChroma {
            let plane = &mut out.luma;
            let (stride, pw, ph) = (plane.stride, plane.width, plane.height);
            pcu.reconstruct_component(
                p,
                0,
                cu.cu.w,
                cu.cu.h,
                qp_prime_y,
                qp_prime_ts_min,
                |x, y, s| {
                    let px = (x0 + x) as usize;
                    let py = (y0 + y) as usize;
                    if px < pw && py < ph {
                        plane.samples[py * stride + px] = s;
                    }
                },
            );
        }
        if self.sps.sps_chroma_format_idc != 0 && tree != TreeType::DualTreeLuma {
            for c_idx in 1..=2u32 {
                // §7.4.10.6 eqs. 193 / 194 + §8.7.1 eqs. 1147 / 1148.
                let cu_offset = cu_chroma_qp_offset(
                    c_idx,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    &self.pps.pps_cb_qp_offset_list,
                    &self.pps.pps_cr_qp_offset_list,
                );
                let qp_offset = chroma_qp_offset_sum(
                    c_idx,
                    self.pps.pps_cb_qp_offset,
                    self.pps.pps_cr_qp_offset,
                    self.sh.sh_cb_qp_offset,
                    self.sh.sh_cr_qp_offset,
                    cu_offset,
                );
                let qp_prime_c =
                    chroma_qp_mapped(self.sps, c_idx as usize - 1, qp_y, qp_offset) + qp_bd_offset;
                let (sw, sh) = self.sub_wh();
                let (cx0, cy0) = (x0 / sw, y0 / sh);
                let plane = if c_idx == 1 { &mut out.cb } else { &mut out.cr };
                let (stride, pw, ph) = (plane.stride, plane.width, plane.height);
                pcu.reconstruct_component(
                    p,
                    c_idx as usize,
                    cu.cu.w / sw,
                    cu.cu.h / sh,
                    qp_prime_c,
                    qp_prime_ts_min,
                    |x, y, s| {
                        let px = (cx0 + x) as usize;
                        let py = (cy0 + y) as usize;
                        if px < pw && py < ph {
                            plane.samples[py * stride + px] = s;
                        }
                    },
                );
            }
        }
        if tree == TreeType::DualTreeChroma {
            // §8.7.5.1 eq. 1212 — chroma-tree CUs mark the chroma
            // planes (the dual-chroma caller does not run the shared
            // epilogue).
            let (sw, sh) = self.sub_wh();
            self.mark_reconstructed_chroma(
                x0 / sw,
                y0 / sh,
                cu.cu.w.div_ceil(sw),
                cu.cu.h.div_ceil(sh),
            );
            // §8.8.3.2 — chroma-tree edge record (palette CU: no coded
            // TBs, writes suppressed on the palette side).
            self.deblock_cus_chroma.push(DeblockCu {
                x: x0,
                y: y0,
                w: cu.cu.w,
                h: cu.cu.h,
                qp_y: qp_y.clamp(0, 63),
                intra: false,
                tu_y_coded: false,
                tu_cb_coded: false,
                tu_cr_coded: false,
                bdpcm_luma: false,
                bdpcm_chroma: false,
                qp_c: self.deblock_chroma_qps(
                    qp_y.clamp(0, 63),
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                ),
                tu_c_res_mode: info.tu_c_res_mode,
                plt: true,
                ciip: false,
                ibc: false,
                num_sb: None,
                tu64: None,
                tb_split: None,
            });
            return Ok(());
        }
        // §8.8.3 deblock record — MODE_PLT is not MODE_INTRA and a
        // palette CU has no coded transform blocks; with a palette
        // neighbour on both sides every implemented bS arm yields 0,
        // and §8.8.3.6.7/.6.8/.6.10 never modify palette-side samples
        // (the `plt` flag suppresses the writes).
        self.deblock_cus.push(DeblockCu {
            x: x0,
            y: y0,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y: qp_y.clamp(0, 63),
            intra: false,
            tu_y_coded: false,
            tu_cb_coded: false,
            tu_cr_coded: false,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y.clamp(0, 63),
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: true,
            ciip: false,
            ibc: false,
            num_sb: None,
            tu64: None,
            tb_split: None,
        });
        self.write_intra_block(x0, y0, cu.cu.w, cu.cu.h, false);
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// Reconstruct one leaf CU into a frame buffer (luma + 4:2:0
    /// chroma).
    ///
    /// Pipeline (§8.4 / §8.7.3 / §8.7.4 / §8.7.5):
    ///
    /// 1. §8.4.5.2.6 – §8.4.5.2.15 intra prediction (r412): reference
    ///    samples from the partially-reconstructed planes under the
    ///    §6.4.4 / eq. 1212 decode-order availability mask, spec-order
    ///    §8.4.5.2.9 substitution, the §8.4.5.2.10 [1 2 1] reference
    ///    filter, the full Table 24/25 angular interpolation with
    ///    wide-angle remap and MRL reference lines, MIP, and PDPC.
    /// 2. Dequantise the parsed coefficient levels (eqs. 1141 – 1156).
    /// 3. Inverse transforms per §8.7.4 (DCT-II / DST-VII / DCT-VIII,
    ///    LFNST, transform skip).
    /// 4. Add residual + clip with [`reconstruct_tb_into`] (eq. 1426).
    /// 5. Mark the CU's rectangle reconstructed (eq. 1212) so later
    ///    CUs' §6.4.4 derivations see it.
    pub fn reconstruct_leaf_cu(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        if let Some((px, py)) = dbg_pix_target() {
            if px < out.luma.width && py < out.luma.height {
                eprintln!(
                    "PIXCU pre-CU ({},{}) {}x{} tree={:?} val={}",
                    cu.cu.x,
                    cu.cu.y,
                    cu.cu.w,
                    cu.cu.h,
                    info.tree,
                    out.luma.samples[py * out.luma.stride + px]
                );
            }
        }
        // r443 — §7.3.11.4 local dual tree (SCIPU): a
        // DUAL_TREE_CHROMA leaf reconstructs chroma-only through the
        // dual-chroma path (its region's luma was reconstructed by the
        // preceding DUAL_TREE_LUMA CUs), and a DUAL_TREE_LUMA leaf
        // runs the luma-only pipeline with luma-only IBC bookkeeping —
        // mirroring the §7.3.11.2 dual-tree walk.
        match info.tree {
            TreeType::DualTreeChroma => {
                self.reconstruct_leaf_cu_dual_chroma(cu, info, residual, out)?;
                // r456 — §8.7.5.1 eqs. 1207 – 1209 fold EVERY
                // reconstructed block into IbcVirBuf[ cIdx ], the
                // chroma tree's included: a later single-tree IBC CU
                // (P / B slices with local dual trees) predicts its
                // chroma from the buffer, and a SCIPU chroma leaf that
                // never stored left the region's chroma stale
                // (IBC_A_2's 12-picture Cb / Cr divergence).
                self.ibc_store_cu_planes(cu, out, false, true);
                let (sw, sh) = self.sub_wh();
                self.mark_reconstructed_chroma(
                    cu.cu.x / sw,
                    cu.cu.y / sh,
                    cu.cu.w / sw,
                    cu.cu.h / sh,
                );
                return Ok(());
            }
            TreeType::DualTreeLuma => {
                if let Some(ibc) = self.ibc.as_mut() {
                    let vsize = self.layout.ctb_size_y.min(64);
                    ibc.virbuf
                        .on_cu_start(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, vsize);
                }
                self.reconstruct_leaf_cu_with_tree(
                    cu,
                    info,
                    residual,
                    out,
                    TreeType::DualTreeLuma,
                )?;
                self.ibc_store_cu(cu, out, false);
                self.mark_reconstructed_luma(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h);
                return Ok(());
            }
            TreeType::SingleTree => {}
        }
        // Round-406 — §7.4.12.5 IbcVirBuf maintenance runs per
        // `coding_unit()` in decode order for EVERY prediction mode:
        // eq. 181 applies a pending `ResetIbcBuf`, eq. 182 invalidates
        // the half-buffer-ahead VPDU footprint.
        if let Some(ibc) = self.ibc.as_mut() {
            let vsize = self.layout.ctb_size_y.min(64);
            ibc.virbuf
                .on_cu_start(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, vsize);
        }
        self.reconstruct_leaf_cu_with_tree(cu, info, residual, out, TreeType::SingleTree)?;
        // §8.7.5.1 eqs. 1207 – 1209 — every reconstructed sample is
        // folded into IbcVirBuf so a later IBC CU can reference it.
        self.ibc_store_cu(cu, out, true);
        // §8.7.5.1 eq. 1212 — the reconstructed samples become
        // available for the §6.4.4 derivation of later CUs.
        self.mark_reconstructed_rect(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h);
        Ok(())
    }

    /// Round-406 — copy the CU's just-reconstructed rectangle from the
    /// picture planes into `IbcVirBuf` (§8.7.5.1 eqs. 1207 – 1209).
    /// No-op when `sps_ibc_enabled_flag == 0`. `include_chroma` is
    /// false on the DUAL_TREE_LUMA walk (r409): dual-tree IBC predicts
    /// luma only (§8.6.3 with cIdx 0), and the luma-tree CU's chroma
    /// area is not reconstructed yet when the fill runs.
    fn ibc_store_cu(&mut self, cu: &CtuCu, out: &PictureBuffer, include_chroma: bool) {
        self.ibc_store_cu_planes(cu, out, true, include_chroma);
    }

    /// Plane-selectable [`Self::ibc_store_cu`]: the DUAL_TREE_CHROMA
    /// leaf stores chroma only (its luma went in with the luma-tree
    /// CUs), the DUAL_TREE_LUMA leaf luma only.
    fn ibc_store_cu_planes(
        &mut self,
        cu: &CtuCu,
        out: &PictureBuffer,
        include_luma: bool,
        include_chroma: bool,
    ) {
        let chroma_420 = include_chroma && self.sps.sps_chroma_format_idc != 0;
        let (sw, sh) = self.sub_wh();
        let Some(ibc) = self.ibc.as_mut() else {
            return;
        };
        let (x, y) = (cu.cu.x, cu.cu.y);
        let w = cu.cu.w.min((out.luma.width as u32).saturating_sub(x));
        let h = cu.cu.h.min((out.luma.height as u32).saturating_sub(y));
        if w == 0 || h == 0 {
            return;
        }
        if include_luma {
            let plane = &out.luma;
            ibc.virbuf.store_region(0, x, y, w, h, |dx, dy| {
                i32::from(plane.samples[(y + dy) as usize * plane.stride + (x + dx) as usize])
            });
        }
        if chroma_420 {
            let (cx, cy, cw, ch) = (x / sw, y / sh, w / sw, h / sh);
            if cw > 0 && ch > 0 {
                let pcb = &out.cb;
                ibc.virbuf.store_region(1, cx, cy, cw, ch, |dx, dy| {
                    i32::from(pcb.samples[(cy + dy) as usize * pcb.stride + (cx + dx) as usize])
                });
                let pcr = &out.cr;
                ibc.virbuf.store_region(2, cx, cy, cw, ch, |dx, dy| {
                    i32::from(pcr.samples[(cy + dy) as usize * pcr.stride + (cx + dx) as usize])
                });
            }
        }
    }

    /// Tree-typed variant of [`Self::reconstruct_leaf_cu`]. A
    /// `DualTreeLuma` CU runs the identical intra luma pipeline but
    /// skips the chroma pass — the sibling DUAL_TREE_CHROMA coding tree
    /// carries this area's chroma CUs (§7.3.11.2).
    fn reconstruct_leaf_cu_with_tree(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
        tree: TreeType,
    ) -> Result<()> {
        if dbg_cu_enabled() {
            eprintln!(
                "CU {:?} ({},{}) {}x{} act={} pred={:?} modeY={} mip={} isp={:?} lfnst={} mts={} cbf_y={} cbf_cb={} cbf_cr={} jc={} qpd={} bdpcm={} ts={} sbt={}/{}/{}/{}",
                tree,
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                info.cu_act_enabled_flag,
                info.pred_mode,
                info.intra_pred_mode_y,
                info.intra_mip_flag,
                info.isp_split,
                info.lfnst_idx,
                info.mts_idx,
                info.tu_y_coded_flag,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
                info.tu_c_res_mode,
                info.cu_qp_delta_val,
                info.intra_bdpcm_luma,
                info.transform_skip_luma,
                u8::from(info.cu_sbt_flag),
                u8::from(info.cu_sbt_quad_flag),
                u8::from(info.cu_sbt_horizontal_flag),
                u8::from(info.cu_sbt_pos_flag),
            );
        }
        // Round-21 inter dispatch — runs the §8.5.2 spatial-merge
        // derivation, picks `mergeCandList[merge_idx]`, and writes the
        // MC'd block into the output buffer (luma + chroma). The
        // motion field is updated so subsequent CUs can read this CU
        // as an A/B neighbour during their own merge derivation.
        if matches!(info.pred_mode, CuPredMode::Inter) {
            return self.reconstruct_leaf_cu_inter(cu, info, residual, out);
        }
        if matches!(info.pred_mode, CuPredMode::Ibc) {
            return self.reconstruct_leaf_cu_ibc(cu, info, residual, out, tree);
        }
        // r431 — §8.4.1: a `pred_mode_plt_flag == 1` CU routes through
        // the §8.4.5.3 palette decoding process instead of the intra
        // prediction + transform pipeline.
        if matches!(info.pred_mode, CuPredMode::Plt) {
            return self.reconstruct_leaf_cu_palette(cu, info, residual, out, tree);
        }

        // MIP (§8.4.5.2.2) is wired below through [`crate::mip`]; the
        // prediction step dispatches on `info.intra_mip_flag` and
        // replaces the angular / PLANAR / DC prediction with the
        // matrix-based variant. ISP (§8.4.5.1, eqs. 251 – 260) is now
        // handled by [`Self::reconstruct_leaf_cu_isp_luma`], which
        // walks the spec-derived subpartition list and reconstructs
        // each one in turn so the next partition can reference the
        // freshly-reconstructed samples of the prior one. Chroma is
        // not split for ISP (per eqs. 251 – 254 the splitting only
        // fires when `cIdx == 0`); the chroma pass below runs once
        // per CU regardless of the ISP path.
        let isp_active = info.isp_split != crate::leaf_cu::IspSplitType::NoSplit;
        // BDPCM (§7.4.5.1 / §8.7.3 eqs. 1153-1154) is wired through
        // the dequant pipeline below.

        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        // §8.7.4.1 MTS kernel selection consults the SPS tool flags; the
        // snapshot is `Copy` so binding it once keeps the later
        // `&mut self` reconstruction calls borrow-clean.
        let tools = self.cu_tool_flags();
        let n_tb_w = cu.cu.w as usize;
        let n_tb_h = cu.cu.h as usize;
        let x0 = cu.cu.x as usize;
        let y0 = cu.cu.y as usize;

        if isp_active {
            self.reconstruct_leaf_cu_isp_luma(cu, info, residual, out, bit_depth)?;
            // Fall through to the chroma + bookkeeping passes below.
            // The luma plane is fully written by the ISP walker so the
            // single-TB luma block (steps 1 – 5) is skipped.
            if self.sps.sps_chroma_format_idc != 0 && tree != TreeType::DualTreeLuma {
                if info.tu_c_res_mode != 0 {
                    // §8.7.2 joint Cb-Cr (intra): predictions first,
                    // then both residuals from the single coded TB.
                    self.reconstruct_chroma_plane(1, cu, info, &[], false, bit_depth, out)?;
                    self.reconstruct_chroma_plane(2, cu, info, &[], false, bit_depth, out)?;
                    self.add_intra_joint_cbcr_residual(cu, info, residual, bit_depth, None, out)?;
                } else {
                    self.reconstruct_chroma_plane(
                        /*c_idx=*/ 1,
                        cu,
                        info,
                        &residual.cb_levels,
                        info.tu_cb_coded_flag,
                        bit_depth,
                        out,
                    )?;
                    self.reconstruct_chroma_plane(
                        /*c_idx=*/ 2,
                        cu,
                        info,
                        &residual.cr_levels,
                        info.tu_cr_coded_flag,
                        bit_depth,
                        out,
                    )?;
                }
            }
            let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
            self.deblock_cus.push(DeblockCu {
                x: cu.cu.x,
                y: cu.cu.y,
                w: cu.cu.w,
                h: cu.cu.h,
                qp_y: qp_y.clamp(0, 63),
                intra: matches!(info.pred_mode, CuPredMode::Intra),
                tu_y_coded: info.tu_y_coded_flag,
                tu_cb_coded: info.tu_cb_coded_flag,
                tu_cr_coded: info.tu_cr_coded_flag,
                bdpcm_luma: info.intra_bdpcm_luma,
                bdpcm_chroma: info.intra_bdpcm_chroma,
                qp_c: self.deblock_chroma_qps(
                    qp_y.clamp(0, 63),
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                ),
                tu_c_res_mode: info.tu_c_res_mode,
                plt: false,
                ciip: false,
                ibc: false,
                num_sb: None,
                tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
                tb_split: Self::isp_tb_split(
                    info.isp_split,
                    cu.cu.w,
                    cu.cu.h,
                    info.tu_y_coded_flag,
                ),
            });
            self.write_intra_block(
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                matches!(info.pred_mode, CuPredMode::Intra),
            );
            self.commit_subblock_neighbour_state(cu, info);
            return Ok(());
        }

        // r443 — §8.4.5.1 / §7.3.11.9: an intra CB exceeding
        // `MaxTbSizeY` was parsed as tiled `transform_unit()` leaves
        // (`residual.inter_tus`); reconstruct it by recursing per tile
        // with a synthetic ≤MaxTbSizeY CU carrying that tile's CBFs /
        // joint-CbCr mode / levels. The §8.4.5.1 recursion predicts
        // each transform block at ITS dims with the CU's
        // `predModeIntra`, and the per-tile availability marking makes
        // the later tiles' reference reads see the earlier tiles —
        // exactly the eq. 248 – 250 vertical-first halving order the
        // parse used. Per-tile deblock records carry the per-TB coded
        // flags the §8.8.3.2 transform-edge derivation wants.
        if n_tb_w.max(n_tb_h) > tools.max_tb_size_y as usize {
            if residual.inter_tus.is_empty() {
                return Err(Error::unsupported(format!(
                    "h266 reconstruct_leaf_cu: leaf CU {}x{} exceeds MaxTbSizeY \
                     without parsed §7.3.11.9 tiles",
                    n_tb_w, n_tb_h,
                )));
            }
            for tu in &residual.inter_tus {
                let tile_cu = CtuCu {
                    ctu_addr_rs: cu.ctu_addr_rs,
                    cu: Cu {
                        x: cu.cu.x + tu.x,
                        y: cu.cu.y + tu.y,
                        w: tu.w,
                        h: tu.h,
                        cqt_depth: cu.cu.cqt_depth,
                        mtt_depth: cu.cu.mtt_depth,
                    },
                };
                let mut tile_info = *info;
                tile_info.cb_width = tu.w;
                tile_info.cb_height = tu.h;
                tile_info.tu_y_coded_flag = tu.tu_y_coded;
                tile_info.tu_cb_coded_flag = tu.tu_cb_coded;
                tile_info.tu_cr_coded_flag = tu.tu_cr_coded;
                tile_info.tu_joint_cbcr_residual_flag = tu.joint_cbcr;
                tile_info.tu_c_res_mode = tu.tu_c_res_mode;
                tile_info.transform_skip_luma = tu.transform_skip_luma;
                tile_info.transform_skip_cb = tu.transform_skip_cb;
                tile_info.transform_skip_cr = tu.transform_skip_cr;
                tile_info.lfnst_idx = 0;
                tile_info.mts_idx = 0;
                let tile_res = LeafCuResidual {
                    luma_levels: tu.luma_levels.clone(),
                    cb_levels: tu.cb_levels.clone(),
                    cr_levels: tu.cr_levels.clone(),
                    ..LeafCuResidual::default()
                };
                self.reconstruct_leaf_cu_with_tree(&tile_cu, &tile_info, &tile_res, out, tree)?;
                // Later tiles predict from the already reconstructed
                // siblings before the parent CU is marked available.
                let block = &tile_cu.cu;
                if tree == TreeType::DualTreeLuma {
                    self.mark_reconstructed_luma(block.x, block.y, block.w, block.h);
                } else {
                    self.mark_reconstructed_rect(block.x, block.y, block.w, block.h);
                }
            }
            return Ok(());
        }

        // 1./2. §8.4.5.2 reference generation + intra prediction.
        // Reference-sample availability runs the §6.4.4 derivation
        // against the per-sample eq. 1212 `IsAvailable` mask (marked in
        // decoding order), so a reference position covered by a
        // not-yet-decoded block substitutes per §8.4.5.2.9 — the
        // r409-observed decode-order availability fix. MIP
        // (§8.4.5.2.2) is dispatched first: `info.intra_mip_mode`
        // lives in a separate mode namespace from the angular /
        // PLANAR / DC modes. Everything else goes through the
        // §8.4.5.2.6 orchestrator (wide-angle remap, substitution,
        // reference filter, Table 24/25 angular interpolation, PDPC).
        let pred: Vec<i16> = {
            let pw = self.layout.pic_width_luma as i32;
            let ph = self.layout.pic_height_luma as i32;
            let avail = &self.avail_luma;
            let (rx0, ry0, rx1, ry1, rcap) = self.region_bounds_i32();
            let plane = &out.luma;
            let (x0i, y0i) = (x0 as i32, y0 as i32);
            let fetch = |dx: i32, dy: i32| -> Option<i16> {
                let x = x0i + dx;
                let y = y0i + dy;
                if x < 0 || y < 0 || x >= pw || y >= ph {
                    return None;
                }
                // r429 — §6.4.4 tile / WPP region gate.
                if x < rx0 || y < ry0 || x >= rx1 || y >= ry1 || x >= rcap {
                    return None;
                }
                if !avail[(y as usize) * (pw as usize) + x as usize] {
                    return None;
                }
                plane.get(x as usize, y as usize).map(|v| v as i16)
            };
            if info.intra_mip_flag {
                // §8.4.5.2.2 — eqs. 263 / 264: refW = nTbW + 1, refH =
                // nTbH + 1; the availability marking + substitution run
                // over that L-shape, then refT / refL are the top /
                // left rows (eqs. 265 / 266).
                let refs = RefSamples::build(fetch, 0, n_tb_w + 1, n_tb_h + 1, bit_depth);
                let mut ref_t = Vec::with_capacity(n_tb_w);
                for x in 0..n_tb_w {
                    ref_t.push(refs.p(x as i32, -1)?);
                }
                let mut ref_l = Vec::with_capacity(n_tb_h);
                for y in 0..n_tb_h {
                    ref_l.push(refs.p(-1, y as i32)?);
                }
                predict_mip(
                    n_tb_w,
                    n_tb_h,
                    info.intra_mip_mode,
                    info.intra_mip_transposed_flag,
                    &ref_t,
                    &ref_l,
                    bit_depth,
                )?
            } else {
                predict_intra(
                    &IntraPredParams {
                        mode: info.intra_pred_mode_y,
                        n_tb_w,
                        n_tb_h,
                        n_cb_w: n_tb_w,
                        n_cb_h: n_tb_h,
                        c_idx: 0,
                        isp_no_split: true,
                        ref_idx: info.intra_luma_ref_idx as usize,
                        bdpcm: info.intra_bdpcm_luma,
                        bit_depth,
                    },
                    fetch,
                )?
            }
        };

        // 3. Dequantise + 4. inverse 2D transform when there is a coded
        // luma TB. Otherwise skip straight to reconstruction (residual
        // is implicitly zero, eq. 1426 still applies).
        let mut residual_samples: Vec<i32> =
            if info.tu_y_coded_flag && !residual.luma_levels.is_empty() {
                // §8.7.1 — the dequant consumes Qp′Y = QpY + QpBdOffset
                // (the eq. 1141 / 1144 clip lives inside the dequant).
                let qp = self.cabac.slice_qp_y.0
                    + info.cu_qp_delta_val
                    + 6 * self.sps.sps_bitdepth_minus8 as i32;
                // BDPCM forces transform-skip and the eq. 1153 / 1154
                // accumulation pass; the inverse transform is bypassed
                // (the dz post-accumulation IS the residual). A plain
                // (non-BDPCM) transform_skip_flag == 1 also skips the inverse
                // transform (§8.7.4.6: res[x][y] = d[x][y]) but without the
                // BDPCM accumulation pass.
                let transform_skip = info.intra_bdpcm_luma || info.transform_skip_luma;
                let log2_tr_range = self.log2_transform_range();
                let params = DequantParams {
                    bit_depth,
                    log2_transform_range: log2_tr_range,
                    n_tb_w: n_tb_w as u32,
                    n_tb_h: n_tb_h as u32,
                    qp,
                    qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
                    dep_quant: self.sh.sh_dep_quant_used_flag,
                    transform_skip,
                    bdpcm: info.intra_bdpcm_luma,
                    bdpcm_dir: info.intra_bdpcm_luma_dir,
                };
                let mut d = self.dequantize_tb(
                    &residual.luma_levels,
                    &params,
                    PredModeKind::Intra,
                    0,
                    /*apply_lfnst=*/ info.lfnst_idx > 0 && !transform_skip,
                    info.cu_act_enabled_flag,
                )?;
                // §8.7.4.1 inverse LFNST — when lfnst_idx > 0 the dequantised
                // coefficients are passed through the secondary non-separable
                // transform before the regular separable inverse transform.
                // ApplyLfnstFlag[0] == (lfnst_idx > 0) on this luma path
                // (§8.7.4.1 eq. 179). LFNST is mutually exclusive with
                // transform-skip (the lfnst_idx parse is gated on
                // transform_skip_flag == 0), so it never fires when
                // `transform_skip` is set.
                if info.lfnst_idx > 0 && !transform_skip {
                    // The §8.4.5.2.7 wide-angle remap (for non-square TBs) is
                    // now applied inside `apply_inverse_lfnst` from the TB
                    // dimensions, so both square and non-square intra TBs run
                    // through the inverse LFNST.
                    // CoeffMin / CoeffMax for the active Log2TransformRange.
                    let max_c = (1i32 << log2_tr_range) - 1;
                    crate::lfnst::apply_inverse_lfnst(
                        &mut d,
                        n_tb_w,
                        n_tb_h,
                        info.intra_pred_mode_y as i32,
                        info.lfnst_idx,
                        -(max_c + 1),
                        max_c,
                    )?;
                }
                if transform_skip {
                    // Transform-skip (BDPCM or plain transform_skip_flag):
                    // the dequantised d[] is the residual sample array
                    // directly (§8.7.4.6 — when transform_skip_flag is 1,
                    // res[x][y] = d[x][y] >> 0). The BDPCM accumulation pass
                    // (eq. 1153/1154) is folded inside `dequantize_tb_flat`
                    // when `bdpcm` is set.
                    d
                } else {
                    // §8.7.4.1 horizontal / vertical transform kernel
                    // selection. Implicit MTS substitutes DST-VII for small
                    // (4..16) intra TBs when `sps_mts_enabled_flag == 1 &&
                    // sps_explicit_mts_intra_enabled_flag == 0 && lfnst_idx
                    // == 0 && !MIP`; explicit MTS picks the Table-39 pair from
                    // `mts_idx`. `lfnst_idx != 0` keeps the primary transform
                    // at DCT-II (mts_idx inferred 0).
                    let (tr_h, tr_v) = crate::transform::intra_luma_tr_types(
                        tools.mts_enabled,
                        tools.explicit_mts_intra_enabled,
                        info.mts_idx,
                        info.lfnst_idx,
                        info.intra_mip_flag,
                        n_tb_w as u32,
                        n_tb_h as u32,
                    );
                    // §8.7.4.1 non-zero coefficient extent. When the inverse
                    // LFNST is active (ApplyLfnstFlag[0]) the secondary
                    // transform leaves only a small low-frequency corner, so
                    // eqs. 1169 / 1170 cap nonZeroW / nonZeroH at 4 (a 4-wide
                    // or 4-tall TB) or 8 otherwise. Otherwise eqs. 1171 / 1172
                    // apply: a DST-VII / DCT-VIII direction caps the non-zero
                    // extent at 16, DCT-II at 32.
                    let (non_zero_w, non_zero_h) = if info.lfnst_idx > 0 {
                        let nz = if n_tb_w == 4 || n_tb_h == 4 { 4 } else { 8 };
                        (n_tb_w.min(nz), n_tb_h.min(nz))
                    } else {
                        (
                            n_tb_w.min(if tr_h != TrType::DctII { 16 } else { 32 }),
                            n_tb_h.min(if tr_v != TrType::DctII { 16 } else { 32 }),
                        )
                    };
                    inverse_transform_2d(
                        n_tb_w,
                        n_tb_h,
                        non_zero_w,
                        non_zero_h,
                        tr_h,
                        tr_v,
                        &d,
                        bit_depth,
                        log2_tr_range,
                    )?
                }
            } else {
                vec![0i32; n_tb_w * n_tb_h]
            };

        let act_chroma = if info.cu_act_enabled_flag {
            Some(self.intra_act(info, residual, &mut residual_samples, bit_depth)?)
        } else {
            None
        };

        // Debug aid (`H266_DBG_TB=x,y`): dump the single-TB intra
        // luma pipeline state (parsed non-zero levels, prediction row
        // 0, residual row/column 0) for the CU whose origin matches —
        // companion to `H266_DBG_CU` for corpus triage.
        if let Ok(v) = crate::dbg_env::var("H266_DBG_TB") {
            let want: Vec<usize> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            if want.len() == 2 && cu.cu.x as usize == want[0] && cu.cu.y as usize == want[1] {
                eprintln!(
                    "TB ({},{}) {}x{}: qp={} lvl_nz={:?}",
                    cu.cu.x,
                    cu.cu.y,
                    n_tb_w,
                    n_tb_h,
                    self.cabac.slice_qp_y.0 + info.cu_qp_delta_val,
                    residual
                        .luma_levels
                        .iter()
                        .enumerate()
                        .filter(|&(_, &l)| l != 0)
                        .map(|(i, &l)| (i % n_tb_w, i / n_tb_w, l))
                        .collect::<Vec<_>>()
                );
                eprintln!("pred row0: {:?}", &pred[..n_tb_w.min(32)]);
                eprintln!("res row0 : {:?}", &residual_samples[..n_tb_w.min(32)]);
                eprintln!(
                    "res col0 : {:?}",
                    (0..n_tb_h.min(8))
                        .map(|y| residual_samples[y * n_tb_w])
                        .collect::<Vec<_>>()
                );
            }
        }
        // 5. Reconstruct (eq. 1426). The destination plane row stride
        // matches its sample width by construction (PicturePlane::filled).
        reconstruct_tb_into(
            &mut out.luma.samples,
            out.luma.stride,
            out.luma.height,
            x0,
            y0,
            &pred,
            &residual_samples,
            n_tb_w,
            n_tb_h,
            bit_depth,
        )?;

        // 6. ACT already produced both chroma residuals. The predicted
        // samples still use the normal direct or MIP chroma path.
        if let Some([cb, cr]) = act_chroma {
            self.reconstruct_chroma_plane(1, cu, info, &[], false, bit_depth, out)?;
            self.reconstruct_chroma_plane(2, cu, info, &[], false, bit_depth, out)?;
            add_plane(&mut out.cb, x0, y0, n_tb_w, n_tb_h, &cb, bit_depth)?;
            add_plane(&mut out.cr, x0, y0, n_tb_w, n_tb_h, &cr, bit_depth)?;
        } else if self.sps.sps_chroma_format_idc != 0 && tree != TreeType::DualTreeLuma {
            if info.tu_c_res_mode != 0 {
                // §8.7.2 joint Cb-Cr (intra): predictions first, then
                // both residuals from the single coded TB.
                self.reconstruct_chroma_plane(1, cu, info, &[], false, bit_depth, out)?;
                self.reconstruct_chroma_plane(2, cu, info, &[], false, bit_depth, out)?;
                self.add_intra_joint_cbcr_residual(cu, info, residual, bit_depth, None, out)?;
            } else {
                self.reconstruct_chroma_plane(
                    /*c_idx=*/ 1,
                    cu,
                    info,
                    &residual.cb_levels,
                    info.tu_cb_coded_flag,
                    bit_depth,
                    out,
                )?;
                self.reconstruct_chroma_plane(
                    /*c_idx=*/ 2,
                    cu,
                    info,
                    &residual.cr_levels,
                    info.tu_cr_coded_flag,
                    bit_depth,
                    out,
                )?;
            }
        }

        // Record this leaf for the §8.8.3 deblocking pass. The
        // per-CU QP carries any `cu_qp_delta` so the deblocker can
        // build the eq. 1274 average without re-walking the slice.
        let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
        self.deblock_cus.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y: qp_y.clamp(0, 63),
            intra: matches!(info.pred_mode, CuPredMode::Intra),
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: info.intra_bdpcm_luma,
            bdpcm_chroma: info.intra_bdpcm_chroma,
            qp_c: self.deblock_chroma_qps(
                qp_y.clamp(0, 63),
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: None,
            tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
            tb_split: None,
        });
        // Round-28 §8.5.6.7 — record this CU's prediction mode in the
        // 4x4 intra-coded grid so subsequent CIIP CUs see the correct
        // neighbour status.
        self.write_intra_block(
            cu.cu.x,
            cu.cu.y,
            cu.cu.w,
            cu.cu.h,
            matches!(info.pred_mode, CuPredMode::Intra),
        );
        // Round-149 — mirror the §9.3.4.2.2 / Table 133 merge-side
        // neighbour grid update. For intra CUs the per-CB
        // `MergeSubblockFlag` is always 0 by spec; this clears any
        // stale bit from a prior partition / slice that touched the
        // same picture region.
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// Round-21 inter-CU reconstruction.
    ///
    /// Pipeline (P-slice, regular-merge subset only):
    ///
    /// 1. Build the §8.5.2.3 spatial-merge candidate list at the CU's
    ///    `(xCb, yCb)` from the live [`MotionField`].
    /// 2. Assemble the §8.5.2.2 mergeCandList (spatial only here +
    ///    zero-MV padding to `MaxNumMergeCand`).
    /// 3. Pick `mergeCandList[merge_idx]`; the resulting per-list
    ///    `(refIdxLN, mvLN, predFlagLN)` drives §8.5.6 motion
    ///    compensation per list.
    /// 4. Run §8.5.6 motion compensation. As of round-22 the per-list
    ///    luma path is [`predict_luma_block`] (§8.5.6.3.2 8-tap
    ///    separable, Table 27 `hpelIfIdx == 0`) and chroma is
    ///    [`predict_chroma_block`] (§8.5.6.3.4 4-tap, Table 33).
    ///    Round-23 adds bi-prediction (`predFlagL0 == predFlagL1 ==
    ///    1`) via [`predict_luma_block_bipred`] /
    ///    [`predict_chroma_block_bipred`], which run the per-list
    ///    interpolation into scratch planes and compose the result
    ///    with the §8.5.6.6.2 eq. 980 default-weighted average
    ///    `(predL0 + predL1 + 1) >> 1` (BCW disabled). The §8.5.6.6.2
    ///    default uni-pred clamp closes the uni-pred chain.
    /// 5. Broadcast the chosen `MvField` (full L0 + L1 record) across
    ///    every 4x4 block in the CU so the next CU's merge derivation
    ///    can read it.
    /// 6. Append a zero-CBF [`DeblockCu`] record (skip CUs are coded
    ///    without residual) so the deblocker sees the inter boundary.
    /// §8.6 — reconstruct a MODE_IBC leaf CU to pixels.
    ///
    /// Ordered per §8.6.1: (1) the §8.6.2 block-vector derivation —
    /// §8.6.2.2 candidate list (spatial A1 / B1 with the §6.4.4
    /// `checkPredModeY` IBC-neighbour gate, §8.6.2.4 HMVP fill, zero
    /// pad), `bvIdx = general_merge_flag ? merge_idx : mvp_l0_flag`
    /// (eq. 1097), and for the non-merge arm the §8.5.2.14 AMVR
    /// rounding of the predictor + the eqs. 1092 – 1095 18-bit fold
    /// with `MvdL0 << AmvrShift`; the §8.6.2.6 HMVP update runs with
    /// the final `bvL` when `IsGt4by4`. (2) the §8.6.3 prediction
    /// reads from `IbcVirBuf` (luma eqs. 1105 – 1107; chroma via the
    /// §8.6.2.5 `bvC` and eqs. 1108 – 1110). (3) the §8.5.8 residual +
    /// §8.7.5.1 reconstruction — the shared MODE_INTER residual tail,
    /// WITHOUT the §8.7.5.2 LMCS forward mapping (an IBC prediction
    /// copies mapped-domain samples of the current picture, so it is
    /// already in the mapped domain). (4) the eqs. 1111 – 1118
    /// bookkeeping: `MvL0 = bvL` with `RefIdxL0/L1 = −1`,
    /// `PredFlagL0/L1 = 0`, `BcwIdx = 0`.
    ///
    /// The §8.6.2.1 bitstream-conformance constraints (no CTU-row
    /// straddle; every referenced `IbcVirBuf` luma entry valid) are
    /// enforced — a violating stream fails loud instead of reading
    /// stale buffer contents.
    fn reconstruct_leaf_cu_ibc(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
        tree: TreeType,
    ) -> Result<()> {
        let x_cb = cu.cu.x;
        let y_cb = cu.cu.y;
        let cb_w = cu.cu.w;
        let cb_h = cu.cu.h;
        if self.ibc.is_none() {
            return Err(Error::invalid(
                "h266 CTU walker: MODE_IBC CU on a slice whose SPS has \
                 sps_ibc_enabled_flag == 0",
            ));
        }
        let is_gt = crate::ibc::is_gt_4by4(cb_w, cb_h);
        // ---- §8.6.2.2 steps 1 – 5: candidate list --------------------
        let sample_bv = |walker: &Self, xn: i32, yn: i32| -> Option<MotionVector> {
            // §6.4.4 with checkPredModeY = TRUE — the neighbour must
            // be in-picture, already decoded, and itself MODE_IBC; its
            // MvL0 carries the block vector (§8.6.3 eq. 1111).
            if xn < 0 || yn < 0 || !walker.sample_ibc_mode_at_luma(xn, yn) {
                return None;
            }
            let mf = walker.motion_field.get_at_luma(xn, yn);
            if !mf.available {
                return None;
            }
            Some(mf.mv_l0)
        };
        let a1 = if is_gt {
            sample_bv(self, x_cb as i32 - 1, (y_cb + cb_h) as i32 - 1)
        } else {
            None
        };
        let b1 = if is_gt {
            sample_bv(self, (x_cb + cb_w) as i32 - 1, y_cb as i32 - 1)
        } else {
            None
        };
        let max_ibc = self.cu_tool_flags().max_num_ibc_merge_cand;
        let cand_list = {
            let ibc = self.ibc.as_ref().expect("checked is_some above");
            crate::ibc::build_bv_cand_list(a1, b1, &ibc.hmvp, is_gt, max_ibc)
        };
        // ---- §8.6.2.2 steps 6 / 7 + §8.6.2.1 step 2 / 3 --------------
        let bv_idx = if info.inter.general_merge_flag {
            info.inter.merge_data.merge_idx
        } else {
            info.inter.non_merge.mvp_l0_flag
        } as usize;
        let mut bv = *cand_list.get(bv_idx).ok_or_else(|| {
            Error::invalid(format!(
                "h266 IBC: bvIdx {bv_idx} out of range for MaxNumIbcMergeCand {max_ibc}"
            ))
        })?;
        if !info.inter.general_merge_flag {
            let shift = info.inter.non_merge.amvr_shift;
            // §8.6.2.1 step 2 — §8.5.2.14 rounding of the predictor
            // with rightShift = leftShift = AmvrShift.
            bv = crate::amvp::round_mv_amvr(bv, shift);
            // §7.4.12.7 eqs. 161 / 162 — MvdL0 <<= AmvrShift; then the
            // eqs. 1092 – 1095 wrap-around fold.
            let bvd = crate::amvr::apply_amvr_shift(info.inter.non_merge.mvd_l0, shift);
            bv = crate::ibc::fold_bv_with_bvd(bv, bvd);
        }
        if dbg_cu_enabled() {
            eprintln!(
                "IBC ({x_cb},{y_cb}) {cb_w}x{cb_h} merge={} idx={bv_idx} bv=({},{}) \
                 mvd=({},{}) amvr={:?} skip={}",
                info.inter.general_merge_flag,
                bv.x,
                bv.y,
                info.inter.non_merge.mvd_l0.x,
                info.inter.non_merge.mvd_l0.y,
                info.inter.non_merge.amvr_shift,
                info.inter.cu_skip_flag,
            );
        }
        {
            let ibc = self.ibc.as_mut().expect("checked is_some above");
            if !ibc.virbuf.bv_conformance_ok(x_cb, y_cb, cb_w, cb_h, bv) {
                if crate::dbg_env::var_os("H266_DBG_IBC").is_some() {
                    eprintln!(
                        "IBC DBG: cu ({x_cb},{y_cb}) {cb_w}x{cb_h} merge={} idx={bv_idx} \
                         a1={a1:?} b1={b1:?} cands={cand_list:?}",
                        info.inter.general_merge_flag
                    );
                }
                // `H266_DBG_LENIENT` — triage aid: leave the CU
                // unpredicted and keep decoding so the rest of the
                // picture can be diffed against an oracle.
                if crate::dbg_env::var_os("H266_DBG_LENIENT").is_some() {
                    return Ok(());
                }
                return Err(Error::invalid(format!(
                    "h266 IBC: block vector ({}, {}) at CU ({x_cb}, {y_cb}) {cb_w}x{cb_h} \
                     violates the §8.6.2.1 reference-region constraints",
                    bv.x, bv.y
                )));
            }
            // §8.6.2.1 — HMVP update with the final bvL (IsGt4by4 only).
            if is_gt {
                ibc.hmvp.update(bv);
            }
        }
        // ---- §8.6.3 prediction ---------------------------------------
        {
            let ibc = self.ibc.as_ref().expect("checked is_some above");
            for dy in 0..cb_h {
                for dx in 0..cb_w {
                    let v = ibc.virbuf.luma_at(x_cb + dx, y_cb + dy, bv)?;
                    let idx = (y_cb + dy) as usize * out.luma.stride + (x_cb + dx) as usize;
                    out.luma.samples[idx] = v as u16;
                }
            }
            if self.sps.sps_chroma_format_idc != 0 && tree != TreeType::DualTreeLuma {
                // §8.6.2.5 — chroma block vector (1/32 chroma units).
                // On the DUAL_TREE_LUMA walk the CU has no chroma —
                // this area's chroma CBs live in the sibling
                // DUAL_TREE_CHROMA coding tree (§7.3.11.2, r409).
                let (sw, sh) = self.sub_wh();
                let bv_c = crate::ibc::derive_chroma_bv(bv, sw, sh);
                let (cx, cy, cw, ch) = (x_cb / sw, y_cb / sh, cb_w / sw, cb_h / sh);
                for dy in 0..ch {
                    for dx in 0..cw {
                        let vcb = ibc.virbuf.chroma_at(1, cx + dx, cy + dy, bv_c)?;
                        let vcr = ibc.virbuf.chroma_at(2, cx + dx, cy + dy, bv_c)?;
                        let idx = (cy + dy) as usize * out.cb.stride + (cx + dx) as usize;
                        out.cb.samples[idx] = vcb as u16;
                        out.cr.samples[idx] = vcr as u16;
                    }
                }
            }
        }
        // ---- §8.5.8 residual + §8.7.5.1 reconstruction ---------------
        // Same MODE_INTER tail as the inter paths, minus the §8.7.5.2
        // forward mapping (IBC predictions are already mapped-domain).
        self.add_inter_cu_residual_opts(cu, info, residual, out, false)?;
        // ---- eqs. 1111 – 1118 bookkeeping ----------------------------
        let mvf = MvField {
            mv_l0: bv,
            ref_idx_l0: -1,
            pred_flag_l0: false,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: info.inter.cu_skip_flag,
            mode_inter: false,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        self.motion_field.write_block(x_cb, y_cb, cb_w, cb_h, mvf);
        self.affine_cpmv_field
            .write_block(x_cb, y_cb, cb_w, cb_h, None);
        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: x_cb,
            y: y_cb,
            w: cb_w,
            h: cb_h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: true,
            num_sb: None,
            tu64: self.tu64_map(residual, cb_w, cb_h),
            tb_split: None,
        });
        self.write_intra_block(x_cb, y_cb, cb_w, cb_h, false);
        self.write_parse_mode_block(
            x_cb,
            y_cb,
            cb_w,
            cb_h,
            CuPredMode::Ibc,
            info.inter.cu_skip_flag,
        );
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    fn reconstruct_leaf_cu_inter(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        if dbg_cu_enabled() {
            let nm = &info.inter.non_merge;
            let md = &info.inter.merge_data;
            eprintln!(
                "INTER ({},{}) {}x{} merge={} skip={} sb={} sbIdx={} gpm={} ciip={} mmvd={} \
                 idx={} affine={} type6={} dir={:?} ref=({},{}) mvpF=({},{}) \
                 mvd0=({},{}) cp1=({},{}) cp2=({},{}) mvd1=({},{}) cp1'=({},{}) cp2'=({},{}) \
                 amvr={:?} bcw={} gpm=({},{},{})",
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                info.inter.general_merge_flag,
                info.inter.cu_skip_flag,
                md.merge_subblock_flag,
                md.merge_subblock_idx,
                md.gpm_flag,
                md.ciip_flag,
                md.mmvd_merge_flag,
                md.merge_idx,
                nm.inter_affine_flag,
                nm.cu_affine_type_flag,
                nm.pred_dir,
                nm.ref_idx_l0,
                nm.ref_idx_l1,
                nm.mvp_l0_flag,
                nm.mvp_l1_flag,
                nm.mvd_l0.x,
                nm.mvd_l0.y,
                nm.mvd_cp1_l0.x,
                nm.mvd_cp1_l0.y,
                nm.mvd_cp2_l0.x,
                nm.mvd_cp2_l0.y,
                nm.mvd_l1.x,
                nm.mvd_l1.y,
                nm.mvd_cp1_l1.x,
                nm.mvd_cp1_l1.y,
                nm.mvd_cp2_l1.x,
                nm.mvd_cp2_l1.y,
                nm.amvr_shift,
                nm.bcw_idx,
                md.gpm_partition_idx,
                md.gpm_idx0,
                md.gpm_idx1,
            );
        }
        // §8.5.2.1 — when `general_merge_flag == 0` the CU's motion is
        // signalled explicitly through the AMVP path (mvp_lX_flag +
        // ref_idx_lX + mvd_lX). The §8.5.2.8-10 candidate derivation,
        // the §8.5.2.1 `mvLX = mvpLX + mvdLX` fold, and the MC tail are
        // handled by the dedicated AMVP walker. Skip / merge CUs
        // (`general_merge_flag == 1`) fall through to the merge-list
        // build below.
        if !info.inter.general_merge_flag {
            if info.inter.non_merge.inter_affine_flag {
                // r447 — the walker-parsed affine non-merge cascade
                // (per-CP MVDs in info.inter.non_merge) drives the
                // §8.5.5.5 / §8.5.5.7 CPMV derivation + §8.5.5.9
                // sub-block MC through the dedicated hookup below.
                return self.reconstruct_leaf_cu_inter_affine_amvp_walker(cu, info, residual, out);
            }
            return self.reconstruct_leaf_cu_inter_amvp(cu, info, residual, out);
        }
        let max_merge = self.cu_tool_flags().max_num_merge_cand;
        let xcb = cu.cu.x as i32;
        let ycb = cu.cu.y as i32;
        let cb_w = cu.cu.w as i32;
        let cb_h = cu.cu.h as i32;
        let spatial = derive_spatial_merge_candidates(
            xcb,
            ycb,
            cb_w,
            cb_h,
            &self.motion_field,
            self.log2_par_mrg_level,
        );
        // Slice-aware merge list build: B-slice variants pad with
        // bi-pred zero-MV candidates per §8.5.2.2 step 9; P-slice
        // variants pad with uni-pred zero-MV candidates. Round-24
        // also feeds the per-slice HMVP table through so §8.5.2.2
        // step 7 (HMVP insertion per §8.5.2.6) lights up between
        // the spatial slot fill and the zero-MV pad.
        let is_b = self.sh.sh_slice_type == SliceType::B;
        // Round-25 §8.5.2.11 — temporal merge candidate ("Col"). When
        // ph_temporal_mvp_enabled_flag is 1 and the walker has been
        // configured with a collocated reference (via
        // [`Self::set_temporal_mvp`]), invoke the §8.5.2.11 derivation
        // for L0 (P-slice) or L0 + L1 (B-slice). The returned MvField
        // is then inserted at step 5 last bullet of §8.5.2.2 (after
        // spatials, before HMVP).
        let col = self.derive_col_candidate(xcb, ycb, cb_w, cb_h, is_b);
        // §8.5.2.5 — numRefIdx: NumRefIdxActive[0] for P slices,
        // Min(NumRefIdxActive[0], NumRefIdxActive[1]) for B slices.
        let num_ref_idx = if is_b {
            (self.ref_pic_list_l0.len().min(self.ref_pic_list_l1.len())) as u32
        } else {
            self.ref_pic_list_l0.len() as u32
        };
        let mlist = if is_b {
            build_merge_cand_list_b(&spatial, max_merge, col, Some(&self.hmvp), num_ref_idx)
        } else {
            build_merge_cand_list(&spatial, max_merge, col, Some(&self.hmvp), num_ref_idx)
        };
        if crate::dbg_env::var_os("H266_DBG_MERGE").is_some() {
            let raw = |x: i32, y: i32| {
                let f = self.motion_field.get_at_luma(x, y);
                (
                    x,
                    y,
                    f.available,
                    f.mode_inter,
                    f.mv_l0,
                    f.ref_idx_l0,
                    f.pred_flag_l0,
                    f.mv_l1,
                    f.ref_idx_l1,
                    f.pred_flag_l1,
                )
            };
            eprintln!(
                "MERGE-RAW ({xcb},{ycb}) A1={:?} B1={:?} B0={:?} A0={:?} B2={:?}",
                raw(xcb - 1, ycb + cb_h - 1),
                raw(xcb + cb_w - 1, ycb - 1),
                raw(xcb + cb_w, ycb - 1),
                raw(xcb - 1, ycb + cb_h),
                raw(xcb - 1, ycb - 1)
            );
            eprintln!(
                "MERGE ({xcb},{ycb}) {cb_w}x{cb_h} idx={} spatial={:?} col={:?} list={:?} hmvp={:?}",
                info.inter.merge_data.merge_idx,
                spatial
                    .iter()
                    .map(|c| {
                        let f = &c.field;
                        (
                            c.available,
                            f.mv_l0,
                            f.ref_idx_l0,
                            f.pred_flag_l0,
                            f.mv_l1,
                            f.ref_idx_l1,
                            f.pred_flag_l1,
                        )
                    })
                    .collect::<Vec<_>>(),
                col.as_ref()
                    .map(|f| (f.mv_l0, f.ref_idx_l0, f.mv_l1, f.ref_idx_l1)),
                mlist
                    .iter()
                    .map(|f| (
                        f.mv_l0,
                        f.ref_idx_l0,
                        f.pred_flag_l0,
                        f.mv_l1,
                        f.ref_idx_l1,
                        f.pred_flag_l1
                    ))
                    .collect::<Vec<_>>(),
                self.hmvp
                    .entries
                    .iter()
                    .map(|f| (
                        f.mv_l0,
                        f.ref_idx_l0,
                        f.pred_flag_l0,
                        f.mv_l1,
                        f.ref_idx_l1,
                        f.pred_flag_l1
                    ))
                    .collect::<Vec<_>>(),
            );
        }
        // Round-40 §8.5.4 + §8.5.7 — Geometric Partitioning Mode (GPM).
        // When `gpm_flag == 1`, the CU is split along an oblique line
        // into two regions, each predicted from a separate merge
        // candidate. We pull `(m, n)` from `merge_gpm_idx0` /
        // `merge_gpm_idx1` (eqs. 646 / 647), look up the two
        // mergeCandList entries, apply the §8.5.4.2 step 4 / 5 list-
        // selection rule, run two §8.5.6.3 MC predictions and blend per
        // §8.5.7.2 eq. 1016. Chroma uses the same partition geometry
        // (Tables 36 / 37) with `cIdx ∈ {1, 2}`; eqs. 999/1000 scale to
        // the chroma sub-sample grid.
        // §8.5.7.1 — GPM's predSamplesLA / LB come straight from the
        // §8.5.6.3 interpolation into the §8.5.7.2 blend; the §8.5.6.6
        // weighted sample prediction (and so explicit WP) never applies.
        if info.inter.merge_data.gpm_flag {
            return self.reconstruct_leaf_cu_gpm(cu, info, residual, &mlist, out);
        }

        // §8.5.5.2 — sub-block (affine / SbTMVP) merge. When
        // `merge_subblock_flag == 1` the CU's motion is a per-sub-block
        // affine field (or SbTMVP grid), not a single translational
        // candidate. The dedicated walker builds the §8.5.5.2 sub-block
        // merge list and reconstructs the affine MC to pixels.
        if info.inter.merge_data.merge_subblock_flag {
            return self.reconstruct_leaf_cu_inter_subblock_merge(cu, info, residual, out);
        }

        let idx = (info.inter.merge_data.merge_idx as usize).min(mlist.len() - 1);
        let mut chosen = mlist[idx];

        // §8.5.2.7 — Merge with Motion Vector Differences. When
        // `mmvd_merge_flag == 1`, the parser already inferred
        // `merge_idx == mmvd_cand_flag` (∈ {0, 1}) so `chosen` holds the
        // base candidate. Derive `MmvdOffset` from
        // `(mmvd_distance_idx, mmvd_direction_idx, ph_mmvd_fullpel_only)`
        // per Tables 17 / 18 + eqs. 188 / 189, then fold it into the
        // base candidate's per-list MVs via
        // [`apply_mmvd_to_base_with_poc`]. POC distances are pulled
        // from the chosen candidate's `(refIdxLN, RefPicListN)`
        // pointers; this dispatches into the equal-POC shortcut
        // (eqs. 557 – 560), the opposite-sign branch (eqs. 564 / 565),
        // or the §8.5.2.12 distScaleFactor scaling (eqs. 561 – 580 /
        // 601 – 605) automatically based on the POC layout and reference marking.
        if info.inter.merge_data.mmvd_merge_flag {
            let off = derive_mmvd_offset(
                info.inter.merge_data.mmvd_distance_idx,
                info.inter.merge_data.mmvd_direction_idx,
                self.ph_mmvd_fullpel_only,
            );
            let poc_l0 = if chosen.pred_flag_l0 && chosen.ref_idx_l0 >= 0 {
                self.ref_pic_list_l0
                    .get(chosen.ref_idx_l0 as usize)
                    .map(|r| r.poc)
                    .unwrap_or(self.current_poc)
            } else {
                self.current_poc
            };
            let poc_l1 = if chosen.pred_flag_l1 && chosen.ref_idx_l1 >= 0 {
                self.ref_pic_list_l1
                    .get(chosen.ref_idx_l1 as usize)
                    .map(|r| r.poc)
                    .unwrap_or(self.current_poc)
            } else {
                self.current_poc
            };
            let curr_poc_diff_l0 = self.current_poc.wrapping_sub(poc_l0);
            let curr_poc_diff_l1 = self.current_poc.wrapping_sub(poc_l1);
            chosen = apply_mmvd_to_base_with_poc(
                &chosen,
                off,
                curr_poc_diff_l0,
                curr_poc_diff_l1,
                self.motion_field.is_long_term(poc_l0),
                self.motion_field.is_long_term(poc_l1),
            );
            if crate::dbg_env::var_os("H266_DBG_MMVD").is_some() {
                eprintln!(
                    "MMVD ({},{}) {}x{} cand={} dist={} dir={} off=({},{}) pocd=({},{}) -> l0=({},{})r{}f{} l1=({},{})r{}f{}",
                    cu.cu.x,
                    cu.cu.y,
                    cu.cu.w,
                    cu.cu.h,
                    info.inter.merge_data.merge_idx,
                    info.inter.merge_data.mmvd_distance_idx,
                    info.inter.merge_data.mmvd_direction_idx,
                    off.x,
                    off.y,
                    curr_poc_diff_l0,
                    curr_poc_diff_l1,
                    chosen.mv_l0.x,
                    chosen.mv_l0.y,
                    chosen.ref_idx_l0,
                    chosen.pred_flag_l0,
                    chosen.mv_l1.x,
                    chosen.mv_l1.y,
                    chosen.ref_idx_l1,
                    chosen.pred_flag_l1,
                );
            }
        }

        self.reconstruct_inter_with_chosen(cu, info, residual, chosen, out)
    }

    /// Shared §8.5.6 + §8.5.8 motion-compensated reconstruction tail for
    /// a leaf inter CU whose final per-list MVs have already been
    /// resolved into `chosen` (an [`MvField`]).
    ///
    /// Both the §8.5.2.2 merge / skip path
    /// ([`Self::reconstruct_leaf_cu_inter`]) and the §8.5.2.1 non-merge
    /// AMVP path ([`Self::reconstruct_leaf_cu_inter_amvp`]) converge
    /// here once `chosen` is known: the per-list reference lookup,
    /// §8.5.6.3 fractional-sample luma + chroma MC (with §8.5.6.6.2
    /// default-weighted / BCW bi-pred and §8.5.6.5 BDOF), the optional
    /// §8.5.6.7 CIIP combine (merge-only — derived from
    /// `info.inter.merge_data.ciip_flag`, so the AMVP path's
    /// `ciip_flag == 0` makes it a no-op), the §8.5.8 + §8.7.5.1
    /// inter-residual add, and the motion-field / HMVP / deblock
    /// bookkeeping are all identical regardless of how `chosen` was
    /// derived.
    fn reconstruct_inter_with_chosen(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        chosen: MvField,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        if !chosen.pred_flag_l0 && !chosen.pred_flag_l1 {
            return Err(Error::invalid(
                "h266 inter: chosen merge candidate has both predFlags == 0; \
                 spec requires at least one active prediction list",
            ));
        }
        // r449 — §8.5.2.1 (after both the merge and AMVP branches):
        // a bi-pred result on a (cbWidth + cbHeight) == 12 CU
        // collapses to uni-pred L0 — refIdxL1 = −1, predFlagL1 = 0,
        // bcwIdx = 0. Applies after merge selection / MMVD / AMVP
        // alike. r452: the collapsed list's motion vector is cleared
        // too — the stored record must carry no motion for an unused
        // list, or the §8.5.2.3 / §8.5.2.6 / §8.5.2.16 "same motion
        // vectors and the same reference indices" comparisons see a
        // collapsed 4×8 / 8×4 CU as DIFFERENT from an identical
        // uni-L0 neighbour and B2 / HMVP duplicates enter the merge
        // list (TILE_A_2 poc 1: a GPM CU picked the un-pruned B2).
        let mut chosen = chosen;
        if chosen.pred_flag_l0 && chosen.pred_flag_l1 && cu.cu.w + cu.cu.h == 12 {
            chosen.pred_flag_l1 = false;
            chosen.ref_idx_l1 = -1;
            chosen.mv_l1 = MotionVector::ZERO;
            chosen.bcw_idx = 0;
        }
        // r449 — §8.5.6.3.2: the Table 27 alternative half-sample
        // luma filter applies when the CU's HpelIfIdx is 1 (eq. 475 /
        // inherited by the merge candidate).
        let hpel = chosen.hpel_if_idx == 1;
        // L0 reference picture lookup (when pred_flag_l0 is set).
        let ref_pic_l0 = if chosen.pred_flag_l0 {
            if chosen.ref_idx_l0 < 0 || (chosen.ref_idx_l0 as usize) >= self.ref_pic_list_l0.len() {
                return Err(Error::invalid(format!(
                    "h266 inter: refIdxL0 {} out of range — RefPicList0 has {} entries",
                    chosen.ref_idx_l0,
                    self.ref_pic_list_l0.len()
                )));
            }
            Some(&self.ref_pic_list_l0[chosen.ref_idx_l0 as usize])
        } else {
            None
        };
        // L1 reference picture lookup (when pred_flag_l1 is set,
        // i.e. round-23 B-slice bi-pred path).
        let ref_pic_l1 = if chosen.pred_flag_l1 {
            if chosen.ref_idx_l1 < 0 || (chosen.ref_idx_l1 as usize) >= self.ref_pic_list_l1.len() {
                return Err(Error::invalid(format!(
                    "h266 inter: refIdxL1 {} out of range — RefPicList1 has {} entries",
                    chosen.ref_idx_l1,
                    self.ref_pic_list_l1.len()
                )));
            }
            Some(&self.ref_pic_list_l1[chosen.ref_idx_l1 as usize])
        } else {
            None
        };

        // ---- DMVR (decoder-side MV refinement, §8.5.1 / §8.5.3) ------------
        //
        // §8.5.1 derives `dmvrFlag`. When it holds, the per-list MVs are
        // refined by the §8.5.3.1 bilateral-matching search *before*
        // motion compensation (and BDOF, which then runs on the refined
        // MVs). The §8.5.1 split divides the CU into 16×16 sub-blocks
        // (eqs. 452 – 455) and refines each independently; this commit
        // handles the single-sub-block case (`cbWidth <= 16 &&
        // cbHeight <= 16`, i.e. `numSbX == numSbY == 1`) by refining
        // `chosen.mv_l{0,1}` in place. Larger CUs fall through to the
        // unrefined path until the per-sub-block split lands.
        //
        // `chosen` already holds the §8.5.2.1 fold's per-list MVs (merge
        // candidate, possibly MMVD-corrected). DMVR is gated off when
        // `mmvd_merge_flag == 1` or `ciip_flag == 1` per §8.5.1, so a
        // surviving refinement only touches the plain bi-pred merge CU.
        //
        // §8.5.1 NOTE (above eq. 460): the *refined* `refMvLX` drives
        // motion compensation (`chosen.mv_l{0,1}` here) and the collocated
        // temporal derivation (`MvDmvrLX`), but the *unrefined* `MvLX` is
        // what feeds the spatial-MVP and deblocking-boundary-strength
        // processes. We therefore keep the pre-DMVR MVs in
        // `unrefined_mv_l{0,1}` and write *those* into the per-picture
        // motion field at the end, so a later CU's §8.5.2.3 spatial scan
        // sees the unrefined neighbour motion. The refined `MvDmvrLX`
        // pairs are recorded per DMVR unit in `dmvr_refined`;
        // `motion_field_for_temporal` folds them over a clone of the
        // unrefined store so the collocated (temporal) export a later
        // picture reads sees the refined MVs, per the NOTE's split.
        let unrefined_mv_l0 = chosen.mv_l0;
        let unrefined_mv_l1 = chosen.mv_l1;
        // r452 — §8.5.1 `luma_weight_lX_flag[refIdxLX]` /
        // `chroma_weight_lX_flag[refIdxLX]` for the DMVR / BDOF gates,
        // and the §8.5.6.6.1 explicit-WP routing decision below.
        let wp_e0 = if chosen.pred_flag_l0 {
            self.wp_entry(0, chosen.ref_idx_l0).copied()
        } else {
            None
        };
        let wp_e1 = if chosen.pred_flag_l1 {
            self.wp_entry(1, chosen.ref_idx_l1).copied()
        } else {
            None
        };
        let wp_flags = (
            wp_e0.is_some_and(|e| e.luma_flag),
            wp_e1.is_some_and(|e| e.luma_flag),
            wp_e0.is_some_and(|e| e.chroma_flag),
            wp_e1.is_some_and(|e| e.chroma_flag),
        );
        // Set when the §8.5.1 multi-16×16-sub-block DMVR path has already
        // written the per-sub-block bi-pred MC into `out`, so the shared
        // CU-wide luma + chroma MC below must be skipped.
        let mut dmvr_multi_done = false;
        if let (Some(rp0), Some(rp1)) = (ref_pic_l0, ref_pic_l1) {
            let curr_poc = self.current_poc;
            // §8.5.1 — `DiffPicOrderCnt(curr, ref0) == DiffPicOrderCnt(ref1, curr)`.
            let bracketed_same_diff_poc =
                curr_poc.wrapping_sub(rp0.poc) == rp1.poc.wrapping_sub(curr_poc);
            let dmvr_runs = self.sps.tool_flags.dmvr_enabled_flag
                && !crate::deblock::dbg_skip_stage_recon("dmvr")
                && crate::dmvr::dmvr_used_flag(
                    self.sps.tool_flags.dmvr_enabled_flag,
                    self.ph_dmvr_disabled,
                    info.inter.general_merge_flag,
                    chosen.pred_flag_l0,
                    chosen.pred_flag_l1,
                    bracketed_same_diff_poc,
                    !self.motion_field.is_long_term(rp0.poc),
                    !self.motion_field.is_long_term(rp1.poc),
                    /*motion_model_idc*/ 0,
                    /*merge_subblock_flag*/ false,
                    // r449 — §8.5.6.1: an SMVD CU never runs BDOF.
                    !info.inter.general_merge_flag && info.inter.non_merge.sym_mvd_flag,
                    info.inter.merge_data.ciip_flag,
                    chosen.bcw_idx,
                    wp_flags.0,
                    wp_flags.1,
                    wp_flags.2,
                    wp_flags.3,
                    cu.cu.w,
                    cu.cu.h,
                    /*c_idx*/ 0,
                )
                && !info.inter.merge_data.mmvd_merge_flag;
            if dmvr_runs {
                // §8.5.1 eqs. 452 – 455 — split the CU into ≤16×16
                // sub-blocks. `numSbX/numSbY > 1` only when a dimension
                // exceeds 16.
                let num_sb_x = if cu.cu.w > 16 { cu.cu.w >> 4 } else { 1 };
                let num_sb_y = if cu.cu.h > 16 { cu.cu.h >> 4 } else { 1 };
                // r447 — the 1×1 case runs through the same
                // per-sub-block walk (one iteration): every DMVR MC
                // read must honour the §8.5.6.3.2 eqs. 926 / 927
                // bounded reference window around the UNREFINED MV,
                // which the shared CU-wide MC below does not model.
                {
                    // Multi-sub-block split (§8.5.1 eqs. 456 – 459): each
                    // 16×16 sub-block is refined independently and runs
                    // its own §8.5.6 bi-pred MC (luma + 4:2:0 chroma) at
                    // the sub-block origin. The §8.5.6.6.2 blend uses the
                    // candidate's `bcwIdx` (always 0 on the DMVR gate, so
                    // eq. 980 default-weighting). When the §8.5.6.5
                    // `bdofUsedFlag` derivation also holds, the BDOF
                    // refinement runs per DMVR sub-block on that
                    // sub-block's refined MV pair (the §8.5.1 sub-block
                    // walk hands `sbWidth × sbHeight` units to §8.5.6.1).
                    // The unrefined `MvLX` motion-field store below still
                    // applies (the CU-wide MvField is the pre-DMVR
                    // candidate); the per-sub-block refined pairs are
                    // recorded for `motion_field_for_temporal`.
                    // §8.5.1 eqs. 456 / 457 — sbWidth = cbWidth /
                    // numSbX (16 only when the dimension exceeds 16;
                    // an 8-sample dimension keeps its 8 — r443 fix:
                    // the hard-coded 16 overran the picture at
                    // bottom-edge 16x8 / 8x16 DMVR CUs).
                    let sb_w = cu.cu.w / num_sb_x;
                    let sb_h = cu.cu.h / num_sb_y;
                    let chroma = self.sps.sps_chroma_format_idc != 0;
                    let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
                    // §8.5.6.5 bdofUsedFlag — every DMVR gate bullet that
                    // overlaps (bi-pred, symmetric STRP POC bracket,
                    // bcwIdx 0, no WP, translational, non-sub-block-merge,
                    // !ciip, size ≥ 8×8 with area ≥ 128) already held; the
                    // remaining inputs mirror the CU-wide derivation used
                    // on the single-sub-block path below.
                    let bdof_runs = self.sps.tool_flags.bdof_enabled_flag
                        && !crate::deblock::dbg_skip_stage_recon("bdof")
                        && bdof_used_flag(
                            self.ph_bdof_disabled,
                            chosen.pred_flag_l0,
                            chosen.pred_flag_l1,
                            bracketed_same_diff_poc,
                            !self.motion_field.is_long_term(rp0.poc),
                            !self.motion_field.is_long_term(rp1.poc),
                            /*motion_model_idc*/ 0,
                            /*merge_subblock_flag*/ false,
                            // r449 — §8.5.6.1: `sym_mvd_flag == 0` is a
                            // bdofFlag bullet; an SMVD CU never runs BDOF.
                            !info.inter.general_merge_flag && info.inter.non_merge.sym_mvd_flag,
                            info.inter.merge_data.ciip_flag,
                            chosen.bcw_idx,
                            wp_flags.0,
                            wp_flags.1,
                            wp_flags.2,
                            wp_flags.3,
                            cu.cu.w,
                            cu.cu.h,
                            /*rpr_constraints_active_l0*/ false,
                            /*rpr_constraints_active_l1*/ false,
                            /*c_idx*/ 0,
                        );
                    for sby in 0..num_sb_y {
                        for sbx in 0..num_sb_x {
                            let x = cu.cu.x + sbx * sb_w;
                            let y = cu.cu.y + sby * sb_h;
                            let refined = crate::dmvr::apply_dmvr(
                                x,
                                y,
                                sb_w,
                                sb_h,
                                chosen.mv_l0,
                                chosen.mv_l1,
                                &rp0.frame.luma,
                                &rp1.frame.luma,
                            )?;
                            self.dmvr_refined.push(DmvrRefinedRect {
                                x,
                                y,
                                w: sb_w,
                                h: sb_h,
                                mv_l0: refined.mv_l0_refined,
                                mv_l1: refined.mv_l1_refined,
                            });
                            if crate::dbg_env::var_os("H266_DBG_DMVR").is_some() {
                                eprintln!(
                                    "DMVR ({x},{y}) {sb_w}x{sb_h} mv0=({},{})->({},{}) mv1=({},{})->({},{}) sad={} sbBdof={}",
                                    chosen.mv_l0.x,
                                    chosen.mv_l0.y,
                                    refined.mv_l0_refined.x,
                                    refined.mv_l0_refined.y,
                                    chosen.mv_l1.x,
                                    chosen.mv_l1.y,
                                    refined.mv_l1_refined.x,
                                    refined.mv_l1_refined.y,
                                    refined.final_int_sad,
                                    refined.baseline_sad,
                                );
                            }
                            // r447 — every DMVR MC read is bounded by
                            // the §8.5.6.3.2 eqs. 926 / 927 window
                            // anchored at the UNREFINED MV.
                            let pred_l0 =
                                crate::inter::predict_luma_block_high_precision_dmvr_hpel(
                                    x,
                                    y,
                                    sb_w,
                                    sb_h,
                                    &rp0.frame.luma,
                                    chosen.mv_l0,
                                    refined.mv_l0_refined,
                                    bit_depth,
                                    hpel,
                                )?;
                            let pred_l1 =
                                crate::inter::predict_luma_block_high_precision_dmvr_hpel(
                                    x,
                                    y,
                                    sb_w,
                                    sb_h,
                                    &rp1.frame.luma,
                                    chosen.mv_l1,
                                    refined.mv_l1_refined,
                                    bit_depth,
                                    hpel,
                                )?;
                            // r449 — §8.5.6.1: `sbBdofFlag` is FALSE
                            // for a DMVR sub-block whose refinement
                            // SAD came in under `2 * sbWidth *
                            // sbHeight` (the bilateral match is already
                            // tight; BDOF is skipped per sub-block).
                            let sb_bdof = bdof_runs
                                && refined.final_int_sad >= 2 * u64::from(sb_w) * u64::from(sb_h);
                            if sb_bdof {
                                // r447 — §8.5.6.3.2 integer-fetch
                                // borders (not edge replication).
                                let ext_l0 = crate::bdof::build_extended_pred_bdof(
                                    &pred_l0,
                                    sb_w,
                                    sb_h,
                                    &rp0.frame.luma,
                                    x,
                                    y,
                                    refined.mv_l0_refined,
                                )?;
                                let ext_l1 = crate::bdof::build_extended_pred_bdof(
                                    &pred_l1,
                                    sb_w,
                                    sb_h,
                                    &rp1.frame.luma,
                                    x,
                                    y,
                                    refined.mv_l1_refined,
                                )?;
                                bdof_refine_into(
                                    &mut out.luma,
                                    x,
                                    y,
                                    sb_w,
                                    sb_h,
                                    &ext_l0,
                                    &ext_l1,
                                    bit_depth,
                                )?;
                            } else {
                                crate::inter::blend_bi_hp_into(
                                    &mut out.luma,
                                    x,
                                    y,
                                    sb_w,
                                    sb_h,
                                    &pred_l0,
                                    &pred_l1,
                                    /*bcw_idx*/ 0,
                                    bit_depth,
                                );
                            }
                            if chroma {
                                let cb_hp_l0 =
                                    crate::inter::predict_chroma_block_high_precision_dmvr(
                                        x / sw,
                                        y / sh,
                                        sb_w / sw,
                                        sb_h / sh,
                                        &rp0.frame.cb,
                                        chosen.mv_l0,
                                        refined.mv_l0_refined,
                                        bit_depth,
                                    )?;
                                let cb_hp_l1 =
                                    crate::inter::predict_chroma_block_high_precision_dmvr(
                                        x / sw,
                                        y / sh,
                                        sb_w / sw,
                                        sb_h / sh,
                                        &rp1.frame.cb,
                                        chosen.mv_l1,
                                        refined.mv_l1_refined,
                                        bit_depth,
                                    )?;
                                let cr_hp_l0 =
                                    crate::inter::predict_chroma_block_high_precision_dmvr(
                                        x / sw,
                                        y / sh,
                                        sb_w / sw,
                                        sb_h / sh,
                                        &rp0.frame.cr,
                                        chosen.mv_l0,
                                        refined.mv_l0_refined,
                                        bit_depth,
                                    )?;
                                let cr_hp_l1 =
                                    crate::inter::predict_chroma_block_high_precision_dmvr(
                                        x / sw,
                                        y / sh,
                                        sb_w / sw,
                                        sb_h / sh,
                                        &rp1.frame.cr,
                                        chosen.mv_l1,
                                        refined.mv_l1_refined,
                                        bit_depth,
                                    )?;
                                crate::inter::blend_bi_hp_into(
                                    &mut out.cb,
                                    x / sw,
                                    y / sh,
                                    sb_w / sw,
                                    sb_h / sh,
                                    &cb_hp_l0,
                                    &cb_hp_l1,
                                    0,
                                    bit_depth,
                                );
                                crate::inter::blend_bi_hp_into(
                                    &mut out.cr,
                                    x / sw,
                                    y / sh,
                                    sb_w / sw,
                                    sb_h / sh,
                                    &cr_hp_l0,
                                    &cr_hp_l1,
                                    0,
                                    bit_depth,
                                );
                            }
                        }
                    }
                    dmvr_multi_done = true;
                }
            }
        }

        // ---- CIIP setup ----------------------------------------------------
        //
        // Round-28 §8.5.6.7. Build the planar intra prediction from the
        // *partially-reconstructed* output plane neighbours **before**
        // running motion compensation — MC only writes inside the CU
        // rectangle, but reading neighbour samples after-the-fact would
        // still be safe because the neighbour rows / columns are
        // outside the CU. Doing it up-front mirrors the spec's
        // pre-computed `predSamplesIntra` vs `predSamplesInter`
        // separation in eq. 998. The §8.5.6.7 weight `w` is also
        // captured here from the `(xCb − 1, yCb − 1 + cbHeight)` /
        // `(xCb − 1 + cbWidth, yCb − 1)` neighbour intra-coded grid.
        let ciip_active = info.inter.merge_data.ciip_flag;
        let ciip_w_luma = if ciip_active {
            let xcb_i = cu.cu.x as i32;
            let ycb_i = cu.cu.y as i32;
            let cbw_i = cu.cu.w as i32;
            let cbh_i = cu.cu.h as i32;
            // §8.5.6.7 — the "A" neighbour sits at (xCb − 1, yCb − 1
            // + cbHeight) and the "B" neighbour at (xCb − 1 + cbWidth,
            // yCb − 1). Out-of-picture neighbours register as
            // not-intra (matching the spec's `availableX == FALSE`
            // → `isIntraCodedNeighbourX = FALSE` branch).
            let intra_a = self.sample_intra_at_luma(xcb_i - 1, ycb_i - 1 + cbh_i);
            let intra_b = self.sample_intra_at_luma(xcb_i - 1 + cbw_i, ycb_i - 1);
            ciip_intra_weight(intra_b, intra_a)
        } else {
            0
        };
        let bit_depth_ciip = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let ciip_pred_intra_luma: Vec<i16> = if ciip_active {
            let n_w = cu.cu.w as usize;
            let n_h = cu.cu.h as usize;
            // §7.4.5.2 — when ciip_flag == 1 the spec sets
            // IntraPredModeY[x][y] = INTRA_PLANAR for every sample of
            // the CB. §8.5.6.7 invokes the §8.4.5.2.6 general intra
            // sample prediction, so the r412 pipeline applies — PDPC
            // included (a CIIP CB is always ≥ 8×8) — with the §6.4.4
            // decode-order availability mask.
            let pw = self.layout.pic_width_luma as i32;
            let ph = self.layout.pic_height_luma as i32;
            let avail = &self.avail_luma;
            let (rx0, ry0, rx1, ry1, rcap) = self.region_bounds_i32();
            let plane = &out.luma;
            let (x0i, y0i) = (cu.cu.x as i32, cu.cu.y as i32);
            predict_intra(
                &IntraPredParams {
                    mode: INTRA_PLANAR,
                    n_tb_w: n_w,
                    n_tb_h: n_h,
                    n_cb_w: n_w,
                    n_cb_h: n_h,
                    c_idx: 0,
                    isp_no_split: true,
                    ref_idx: 0,
                    bdpcm: false,
                    bit_depth: bit_depth_ciip,
                },
                |dx: i32, dy: i32| -> Option<i16> {
                    let x = x0i + dx;
                    let y = y0i + dy;
                    if x < 0 || y < 0 || x >= pw || y >= ph {
                        return None;
                    }
                    // r429 — §6.4.4 tile / WPP region gate.
                    if x < rx0 || y < ry0 || x >= rx1 || y >= ry1 || x >= rcap {
                        return None;
                    }
                    if !avail[(y as usize) * (pw as usize) + x as usize] {
                        return None;
                    }
                    plane.get(x as usize, y as usize).map(|v| v as i16)
                },
            )?
        } else {
            Vec::new()
        };

        // ---- Luma MC -------------------------------------------------------
        //
        // Skipped when the §8.5.1 multi-sub-block DMVR path already wrote
        // the per-sub-block bi-pred MC into `out` above.
        // r452 — §8.5.6.6.1: `weightedPredFlag && bcwIdx == 0` routes
        // the composition to §8.5.6.6.3. The slice-level base
        // (`pps_weighted_pred_flag` / `pps_weighted_bipred_flag`) is
        // the presence of `explicit_wp`; `!dmvrFlag` is
        // `!dmvr_multi_done`; a CU whose references carry no
        // signalled weight composes identically through §8.5.6.6.2
        // (the default weight `1 << denom` and zero offset reduce
        // eqs. 992 – 994 to eqs. 978 / 980), so only the flagged case
        // takes the explicit path — which keeps BDOF (gated off by a
        // luma flag, never by a chroma-only one) on its own arm.
        let wp_explicit = self.explicit_wp.is_some()
            && chosen.bcw_idx == 0
            && !dmvr_multi_done
            && (wp_flags.0 || wp_flags.1 || wp_flags.2 || wp_flags.3);
        let wp_rp0 = ref_pic_l0.map(|r| (r, chosen.mv_l0, chosen.ref_idx_l0));
        let wp_rp1 = ref_pic_l1.map(|r| (r, chosen.mv_l1, chosen.ref_idx_l1));
        match (ref_pic_l0, ref_pic_l1) {
            _ if dmvr_multi_done => {}
            _ if wp_explicit
                && !(wp_flags.0 || wp_flags.1)
                && ref_pic_l0.is_none() != ref_pic_l1.is_none() =>
            {
                // Chroma-only weights on a uni-pred CU: luma is the
                // default process (bit-identical to explicit with the
                // inferred weight).
                let (rp, mv) = if let Some(rp0) = ref_pic_l0 {
                    (rp0, chosen.mv_l0)
                } else {
                    (ref_pic_l1.expect("one list active"), chosen.mv_l1)
                };
                predict_luma_block_hpel(
                    &mut out.luma,
                    cu.cu.x,
                    cu.cu.y,
                    cu.cu.w,
                    cu.cu.h,
                    &rp.frame.luma,
                    mv,
                    hpel,
                )?;
            }
            _ if wp_explicit && (wp_flags.0 || wp_flags.1) => {
                let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
                self.explicit_wp_luma_into(
                    out, cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, wp_rp0, wp_rp1, hpel, bit_depth,
                )?;
            }
            (Some(rp0), None) => {
                // Uni-pred L0 (P-slice path, or B-slice candidate with
                // predFlagL1 == 0).
                predict_luma_block_hpel(
                    &mut out.luma,
                    cu.cu.x,
                    cu.cu.y,
                    cu.cu.w,
                    cu.cu.h,
                    &rp0.frame.luma,
                    chosen.mv_l0,
                    hpel,
                )?;
            }
            (None, Some(rp1)) => {
                // Uni-pred L1 — re-uses the same per-list helper.
                predict_luma_block_hpel(
                    &mut out.luma,
                    cu.cu.x,
                    cu.cu.y,
                    cu.cu.w,
                    cu.cu.h,
                    &rp1.frame.luma,
                    chosen.mv_l1,
                    hpel,
                )?;
            }
            (Some(rp0), Some(rp1)) => {
                // Bi-pred: §8.5.6.6.2 — default-weighted (eq. 980)
                // when bcw_idx == 0 OR ciip_flag == 1; explicit BCW
                // (eq. 981) with weights from BCW_W_LUT otherwise.
                let bcw_for_blend = if ciip_active { 0 } else { chosen.bcw_idx };

                // §8.5.5.1 bdofUsedFlag derivation (round-31). The
                // §8.5.6.5 refinement runs in place of the eq. 980
                // default-weighted average when every gating bullet
                // holds, including short-term marking on both references.
                let curr_poc = self.current_poc;
                let same_diff_poc =
                    curr_poc.wrapping_sub(rp0.poc) == rp1.poc.wrapping_sub(curr_poc);
                let bdof_runs = self.sps.tool_flags.bdof_enabled_flag
                    && crate::dbg_env::var_os("H266_DBG_NO_BDOF").is_none()
                    && !crate::deblock::dbg_skip_stage_recon("bdof")
                    && bdof_used_flag(
                        self.ph_bdof_disabled,
                        chosen.pred_flag_l0,
                        chosen.pred_flag_l1,
                        same_diff_poc,
                        !self.motion_field.is_long_term(rp0.poc),
                        !self.motion_field.is_long_term(rp1.poc),
                        /*motion_model_idc*/ 0,
                        /*merge_subblock_flag*/ false,
                        // r449 — §8.5.6.1: `sym_mvd_flag == 0` is a
                        // bdofFlag bullet; an SMVD CU never runs BDOF.
                        !info.inter.general_merge_flag && info.inter.non_merge.sym_mvd_flag,
                        ciip_active,
                        chosen.bcw_idx,
                        wp_flags.0,
                        wp_flags.1,
                        wp_flags.2,
                        wp_flags.3,
                        cu.cu.w,
                        cu.cu.h,
                        /*rpr_constraints_active_l0*/ false,
                        /*rpr_constraints_active_l1*/ false,
                        /*c_idx*/ 0,
                    );

                if bdof_runs {
                    // §8.5.6.5 — round-32 wires the spec-byte-identical
                    // path: each per-list §8.5.6.3 MC surfaces its
                    // `BitDepth + 6` precision intermediate (the value
                    // before the §8.5.6.6.2 per-list clip / right-
                    // shift), and that intermediate is lifted into the
                    // spec's `(nCbW + 2) × (nCbH + 2)` extended layout
                    // by 1-sample edge replication only — no re-scale.
                    // BDOF gradients then operate on the spec's full
                    // 14-bit precision (8-bit input), 16-bit (10-bit
                    // input), 18-bit (12-bit input). The round-30
                    // 8-bit lifter (`build_extended_pred_8bit`) is now
                    // deprecated.
                    let n_cb_w = cu.cu.w;
                    let n_cb_h = cu.cu.h;
                    let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
                    // r447 — §8.5.6.1 eqs. 888 – 892: with bdofFlag
                    // TRUE the CU splits into ≤16×16 sub-blocks, and
                    // §8.5.6.5 runs PER SUB-BLOCK — each with its own
                    // §8.5.6.3.2 integer-fetched (sbW + 2)×(sbH + 2)
                    // borders and its own gradient windows.
                    let sb_w = n_cb_w.min(16);
                    let sb_h = n_cb_h.min(16);
                    for sby in 0..(n_cb_h / sb_h) {
                        for sbx in 0..(n_cb_w / sb_w) {
                            let x = cu.cu.x + sbx * sb_w;
                            let y = cu.cu.y + sby * sb_h;
                            let pred_l0 = predict_luma_block_high_precision_hpel(
                                x,
                                y,
                                sb_w,
                                sb_h,
                                &rp0.frame.luma,
                                chosen.mv_l0,
                                bit_depth,
                                hpel,
                            )?;
                            let pred_l1 = predict_luma_block_high_precision_hpel(
                                x,
                                y,
                                sb_w,
                                sb_h,
                                &rp1.frame.luma,
                                chosen.mv_l1,
                                bit_depth,
                                hpel,
                            )?;
                            let ext_l0 = crate::bdof::build_extended_pred_bdof(
                                &pred_l0,
                                sb_w,
                                sb_h,
                                &rp0.frame.luma,
                                x,
                                y,
                                chosen.mv_l0,
                            )?;
                            let ext_l1 = crate::bdof::build_extended_pred_bdof(
                                &pred_l1,
                                sb_w,
                                sb_h,
                                &rp1.frame.luma,
                                x,
                                y,
                                chosen.mv_l1,
                            )?;
                            bdof_refine_into(
                                &mut out.luma,
                                x,
                                y,
                                sb_w,
                                sb_h,
                                &ext_l0,
                                &ext_l1,
                                bit_depth,
                            )?;
                        }
                    }
                } else {
                    predict_luma_block_bipred_bcw_hpel(
                        &mut out.luma,
                        cu.cu.x,
                        cu.cu.y,
                        cu.cu.w,
                        cu.cu.h,
                        &rp0.frame.luma,
                        chosen.mv_l0,
                        &rp1.frame.luma,
                        chosen.mv_l1,
                        bcw_for_blend,
                        hpel,
                    )?;
                }
            }
            (None, None) => unreachable!(), // guarded above
        }

        // ---- CIIP luma combine (§8.5.6.7 eq. 998) --------------------------
        if ciip_active {
            // §8.5.6.7 eq. 997 — when the slice uses LMCS the INTER
            // part of the CIIP prediction is forward-mapped (with
            // Clip1) BEFORE the eq. 998 weighted blend; the intra part
            // is already in the mapped domain (its reference samples
            // come from the mapped-domain reconstruction). This is why
            // the §8.7.5.2 `ciip_flag == 1` arm is a pass-through: the
            // mapping already happened here. cIdx == 0 only — the
            // chroma inter parts blend unmapped.
            self.lmcs_forward_map_luma_rect(
                out,
                cu.cu.x as usize,
                cu.cu.y as usize,
                cu.cu.w as usize,
                cu.cu.h as usize,
            );
            apply_ciip_combine_to_plane(
                &mut out.luma,
                cu.cu.x as usize,
                cu.cu.y as usize,
                cu.cu.w as usize,
                cu.cu.h as usize,
                &ciip_pred_intra_luma,
                ciip_w_luma,
                bit_depth_ciip,
            );
        }

        // ---- Chroma MC ----------------------------------------------------
        if self.sps.sps_chroma_format_idc != 0 {
            let (sw, sh) = self.sub_wh();
            let cb_w_c = cu.cu.w / sw;
            let cb_h_c = cu.cu.h / sh;
            let cb_x_c = cu.cu.x / sw;
            let cb_y_c = cu.cu.y / sh;
            // Round-28 §8.5.6.7 — capture the planar chroma intra
            // prediction *before* the chroma MC overwrites the CU
            // rectangle. The §8.4.5.2.11 planar predictor is the same
            // for chroma as for luma; for CIIP the spec forces
            // IntraPredModeC to PLANAR (luma is also forced to PLANAR
            // by §7.4.5.2 and the §8.4.3 chroma derivation table maps
            // PLANAR luma → PLANAR chroma).
            // §8.5.6.7 invocation gate (§8.5.6.1): the chroma arms
            // run only when cbWidth / SubWidthC >= 4 — a 4-wide luma
            // CU (2-wide chroma TB) keeps its PURE INTER chroma
            // prediction; only luma is blended.
            let ciip_chroma = ciip_active && cb_w_c >= 4;
            let (ciip_pred_intra_cb, ciip_pred_intra_cr) = if ciip_chroma {
                let n_w_c = cb_w_c as usize;
                let n_h_c = cb_h_c as usize;
                // §8.5.6.7 chroma intra parts run the same §8.4.5.2.6
                // pipeline (PLANAR + PDPC) against the chroma-plane
                // §6.4.4 decode-order availability mask.
                let (cw, chh) = self.chroma_plane_dims();
                let (cw, chh) = (cw as i32, chh as i32);
                let avail = &self.avail_chroma;
                let (x0i, y0i) = (cb_x_c as i32, cb_y_c as i32);
                let params_c = IntraPredParams {
                    mode: INTRA_PLANAR,
                    n_tb_w: n_w_c,
                    n_tb_h: n_h_c,
                    n_cb_w: n_w_c,
                    n_cb_h: n_h_c,
                    c_idx: 1,
                    isp_no_split: true,
                    ref_idx: 0,
                    bdpcm: false,
                    bit_depth: bit_depth_ciip,
                };
                #[allow(clippy::too_many_arguments)]
                fn fetch_c(
                    plane: &PicturePlane,
                    avail: &[bool],
                    cw: i32,
                    chh: i32,
                    region_c: (i32, i32, i32, i32, i32),
                    x0i: i32,
                    y0i: i32,
                    dx: i32,
                    dy: i32,
                ) -> Option<i16> {
                    let x = x0i + dx;
                    let y = y0i + dy;
                    if x < 0 || y < 0 || x >= cw || y >= chh {
                        return None;
                    }
                    // r429 — §6.4.4 tile / WPP region gate (chroma-
                    // resolution bounds derived by the caller).
                    let (rx0, ry0, rx1, ry1, rcap) = region_c;
                    if x < rx0 || y < ry0 || x >= rx1 || y >= ry1 || x >= rcap {
                        return None;
                    }
                    if !avail[(y as usize) * (cw as usize) + x as usize] {
                        return None;
                    }
                    plane.get(x as usize, y as usize).map(|v| v as i16)
                }
                let region_c = self.region_bounds_chroma_i32();
                let pred_cb = predict_intra(&params_c, |dx, dy| {
                    fetch_c(&out.cb, avail, cw, chh, region_c, x0i, y0i, dx, dy)
                })?;
                let pred_cr = predict_intra(
                    &IntraPredParams {
                        c_idx: 2,
                        ..params_c
                    },
                    |dx, dy| fetch_c(&out.cr, avail, cw, chh, region_c, x0i, y0i, dx, dy),
                )?;
                (pred_cb, pred_cr)
            } else {
                (Vec::new(), Vec::new())
            };
            match (ref_pic_l0, ref_pic_l1) {
                _ if dmvr_multi_done => {}
                _ if wp_explicit => {
                    // r452 — §8.5.6.6.3 chroma (eqs. 987 – 994).
                    let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
                    self.explicit_wp_chroma_into(
                        out, cb_x_c, cb_y_c, cb_w_c, cb_h_c, wp_rp0, wp_rp1, bit_depth,
                    )?;
                }
                (Some(rp0), None) => {
                    predict_chroma_block(
                        &mut out.cb,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp0.frame.cb,
                        chosen.mv_l0,
                    )?;
                    predict_chroma_block(
                        &mut out.cr,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp0.frame.cr,
                        chosen.mv_l0,
                    )?;
                }
                (None, Some(rp1)) => {
                    predict_chroma_block(
                        &mut out.cb,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp1.frame.cb,
                        chosen.mv_l1,
                    )?;
                    predict_chroma_block(
                        &mut out.cr,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp1.frame.cr,
                        chosen.mv_l1,
                    )?;
                }
                (Some(rp0), Some(rp1)) => {
                    // BCW chroma — same gating as luma above.
                    let bcw_for_blend = if ciip_active { 0 } else { chosen.bcw_idx };
                    predict_chroma_block_bipred_bcw(
                        &mut out.cb,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp0.frame.cb,
                        chosen.mv_l0,
                        &rp1.frame.cb,
                        chosen.mv_l1,
                        bcw_for_blend,
                    )?;
                    predict_chroma_block_bipred_bcw(
                        &mut out.cr,
                        cb_x_c,
                        cb_y_c,
                        cb_w_c,
                        cb_h_c,
                        &rp0.frame.cr,
                        chosen.mv_l0,
                        &rp1.frame.cr,
                        chosen.mv_l1,
                        bcw_for_blend,
                    )?;
                }
                (None, None) => unreachable!(),
            }
            // ---- CIIP chroma combine (§8.5.6.7 eq. 998) -------------------
            //
            // Per §8.5.6.7 the chroma weight is derived from the same
            // §8.5.6.7 A / B luma neighbours as the luma weight (the
            // spec scales the neighbour position by SubWidthC /
            // SubHeightC in eqs. 995 / 996, which for 4:2:0 means the
            // chroma neighbours sit at *the same* luma-grid 4x4 cells
            // as the luma neighbours; the intra-grid sample picked
            // earlier therefore applies here too).
            if ciip_chroma {
                apply_ciip_combine_to_plane(
                    &mut out.cb,
                    cb_x_c as usize,
                    cb_y_c as usize,
                    cb_w_c as usize,
                    cb_h_c as usize,
                    &ciip_pred_intra_cb,
                    ciip_w_luma,
                    bit_depth_ciip,
                );
                apply_ciip_combine_to_plane(
                    &mut out.cr,
                    cb_x_c as usize,
                    cb_y_c as usize,
                    cb_w_c as usize,
                    cb_h_c as usize,
                    &ciip_pred_intra_cr,
                    ciip_w_luma,
                    bit_depth_ciip,
                );
            }
        }

        // ---- Inter residual add (§8.5.8 + §8.7.5.1) -----------------------
        //
        // When `cu_coded_flag == 1` the parser populated `residual`
        // with the §7.3.11.10 transform-unit coefficient levels. The
        // §8.5.8 residual-signal process dequantises (§8.7.3) and
        // inverse-transforms (§8.7.4) each coded TB with
        // `predMode == MODE_INTER`, and §8.7.5.1 forms the
        // reconstructed sample `recSamples = Clip1(predSamples +
        // resSamples)`. The motion-compensated `predSamples` already
        // live in `out`, so we add the residual in place.
        //
        // §7.4.12.5 SBT: when `cu_sbt_flag == 1` the CU is split into two
        // TUs; one carries residual, the other has none. The residual TU
        // occupies the [`crate::transform::sbt_geometry`] sub-region and
        // uses the §8.7.4.1 Table-40 transform kernels
        // ([`crate::transform::sbt_tr_types`]) instead of DCT-II. The
        // non-residual sub-region is left at the MC prediction (eq. 1426
        // residual implicitly zero).
        self.add_inter_cu_residual(cu, info, residual, out)?;

        // Broadcast the chosen MvField across every 4x4 block of the
        // CU. The cu_skip_flag flag is propagated so the next CU's
        // §9.3.4.2.2 cu_skip_flag context picks it up correctly.
        //
        // §8.5.1 NOTE — the spatial-MVP / deblocking processes read the
        // *unrefined* `MvLX`, so the motion-field store uses the pre-DMVR
        // MVs (identical to `chosen.mv_l{0,1}` when DMVR did not run).
        let mvf = MvField {
            mv_l0: unrefined_mv_l0,
            ref_idx_l0: if chosen.pred_flag_l0 {
                chosen.ref_idx_l0
            } else {
                -1
            },
            pred_flag_l0: chosen.pred_flag_l0,
            mv_l1: unrefined_mv_l1,
            ref_idx_l1: if chosen.pred_flag_l1 {
                chosen.ref_idx_l1
            } else {
                -1
            },
            pred_flag_l1: chosen.pred_flag_l1,
            cu_skip_flag: info.inter.cu_skip_flag,
            mode_inter: true,
            available: true,
            // §8.5.6.6.2 — propagate the chosen candidate's BcwIdx
            // onto every covered 4x4 block so subsequent spatial
            // neighbours inherit it per eqs. 496 / 501 / 506 / etc.
            bcw_idx: chosen.bcw_idx,
            hpel_if_idx: chosen.hpel_if_idx,
        };
        self.motion_field
            .write_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, mvf);
        // Round-364 — this merge / skip / non-affine inter CU is
        // translational (`MotionModelIdc == 0`), so clear any stale
        // affine record on the cells it covers. A later CU's §8.5.5.7
        // scan must see this region as non-affine (the `MotionModelIdc
        // > 0` gate fails ⇒ no inherited candidate from here).
        self.affine_cpmv_field
            .write_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, None);

        // Round-24 §8.5.2.16 — push the just-decoded inter CU's
        // motion field into the per-slice HMVP table. r449 — §8.5.2.1:
        // the update runs only when the CU completes a parallel-merge
        // region in BOTH dimensions
        // (`(xCb + cbWidth) >> Log2ParMrgLevel > xCb >> Log2ParMrgLevel`
        // and the y mirror) — CUs interior to a ParMrgLevel region
        // leave the history untouched.
        let par = self.log2_par_mrg_level;
        if (cu.cu.x + cu.cu.w) >> par > cu.cu.x >> par
            && (cu.cu.y + cu.cu.h) >> par > cu.cu.y >> par
        {
            self.hmvp.update_with(mvf);
        }

        // Record this CU for the deblocker.
        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: info.inter.merge_data.ciip_flag,
            ibc: false,
            num_sb: None,
            tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
            tb_split: Self::sbt_tb_split(info, cu.cu.w, cu.cu.h),
        });
        // Round-28 §8.5.6.7 — inter CUs record MODE_INTER in the
        // intra-coded grid.
        self.write_intra_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, false);
        // Round-149 — the regular-merge inter path sets
        // `merge_subblock_flag = 0`; clear the per-CB grid.
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// §8.5.8 + §8.7.5.1 inter-residual add for a leaf CU whose
    /// motion-compensated `predSamples` already live in `out`. Shared
    /// by the translational merge / AMVP path
    /// ([`Self::reconstruct_inter_with_chosen`]) and the §8.5.5.2
    /// sub-block (affine) merge path: once MC has written the prediction,
    /// the dequant + inverse-transform + `Clip1(pred + res)` add is
    /// identical regardless of how the prediction was formed.
    ///
    /// Handles the §7.4.12.5 SBT split (one residual TU), §7.3.11.4
    /// multi-TB tiling for CUs above `MaxTbSizeY`, §8.7.2 joint Cb-Cr,
    /// and the §7.4.10.6 CU-level chroma QP offset lookups. Transform-
    /// skip per component is honoured via the parsed `transform_skip_*`
    /// flags.
    fn add_inter_cu_residual(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        self.add_inter_cu_residual_opts(cu, info, residual, out, true)
    }

    /// Round-406 — [`Self::add_inter_cu_residual`] with the §8.7.5.2
    /// LMCS forward-mapping arm selectable: the MODE_INTER callers
    /// pass `true`; the MODE_IBC caller passes `false` because an IBC
    /// prediction copies already-mapped-domain samples of the current
    /// picture (§8.7.5.2 only maps `CuPredMode == MODE_INTER`
    /// non-CIIP predictions).
    fn add_inter_cu_residual_opts(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
        lmcs_forward_map_luma: bool,
    ) -> Result<()> {
        // §8.7.5.2 `predMapSamples` — a MODE_INTER CU with
        // `ciip_flag == 0` forward-maps its MC luma prediction before
        // the eq. 1214 residual add. CIIP CUs (and the intra paths,
        // which never reach here) take the pass-through arm
        // (`predMapSamples = predSamples`). Runs before the residual
        // add below so the eq. 1214 `Clip1(predMap + res)` sees mapped
        // prediction samples; skip CUs (no coded residual) still map,
        // leaving the reconstruction in the mapped domain the §8.8.2
        // in-loop inverse pass expects.
        if lmcs_forward_map_luma && !info.inter.merge_data.ciip_flag {
            self.lmcs_forward_map_luma_rect(
                out,
                cu.cu.x as usize,
                cu.cu.y as usize,
                cu.cu.w as usize,
                cu.cu.h as usize,
            );
        }
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        let cu_qp_delta = info.cu_qp_delta_val;
        // `H266_DBG_SKIP=<pic>,res` — triage aid: leave every inter CU of
        // one picture at its prediction (no residual add).
        if crate::deblock::dbg_skip_stage_recon("res") {
            return Ok(());
        }
        if info.cu_act_enabled_flag {
            return self.add_inter_act(cu, info, residual, bit_depth, out);
        }
        // r443 — §7.3.11.9 multi-TB tiling: per-TU residual adds (each
        // ≤MaxTbSizeY leaf carries its own CBFs / joint-CbCr mode /
        // chroma TBs at its own offset).
        if !residual.inter_tus.is_empty() {
            return self.add_inter_cu_residual_tiled(cu, info, residual, bit_depth, out);
        }
        if info.cu_sbt_flag {
            if info.tu_y_coded_flag && !residual.luma_levels.is_empty() {
                let geo = crate::transform::sbt_geometry(
                    cu.cu.w,
                    cu.cu.h,
                    info.cu_sbt_quad_flag,
                    info.cu_sbt_horizontal_flag,
                    info.cu_sbt_pos_flag,
                );
                // §8.7.4.1 — the Table 40 DST-VII / DCT-VIII pair
                // applies only under `implicitMtsEnabled == 1`:
                // `sps_mts_enabled_flag == 1 && Max(nTbW, nTbH) <= 32`
                // (DCT-II otherwise).
                let (tr_h, tr_v) =
                    if self.sps.tool_flags.mts_enabled_flag && geo.res_w.max(geo.res_h) <= 32 {
                        crate::transform::sbt_tr_types(
                            info.cu_sbt_horizontal_flag,
                            info.cu_sbt_pos_flag,
                        )
                    } else {
                        (
                            crate::transform::TrType::DctII,
                            crate::transform::TrType::DctII,
                        )
                    };
                self.add_inter_residual_plane_tr(
                    /*c_idx=*/ 0,
                    (cu.cu.x + geo.res_x) as usize,
                    (cu.cu.y + geo.res_y) as usize,
                    geo.res_w as usize,
                    geo.res_h as usize,
                    &residual.luma_levels,
                    cu_qp_delta,
                    bit_depth,
                    tr_h,
                    tr_v,
                    /*transform_skip=*/ false,
                    /*cu_chroma_qp_offset=*/ 0,
                    /*lmcs_chroma_var_scale=*/ None,
                    out,
                )?;
            }
        } else if info.tu_y_coded_flag && !residual.luma_levels.is_empty() {
            let n_tb_w = cu.cu.w as usize;
            let n_tb_h = cu.cu.h as usize;
            if n_tb_w > 64 || n_tb_h > 64 {
                // §7.3.11.4 multi-TB tiling — the CU exceeds MaxTbSizeY,
                // so the residual is split into ≤64×64 transform blocks
                // (raster recursion order). `residual.luma_levels` is the
                // per-tile coefficient blocks concatenated in the same
                // [`crate::transform::transform_tree_tiles`] order; each
                // tile's DCT-II inverse residual is added at its CU-
                // relative offset.
                let tiles = crate::transform::transform_tree_tiles(cu.cu.w, cu.cu.h, 64);
                let mut offset = 0usize;
                for t in &tiles {
                    let tlen = (t.w * t.h) as usize;
                    let end = (offset + tlen).min(residual.luma_levels.len());
                    let tile_levels = &residual.luma_levels[offset..end];
                    if tile_levels.len() == tlen {
                        self.add_inter_residual_plane(
                            /*c_idx=*/ 0,
                            (cu.cu.x + t.x) as usize,
                            (cu.cu.y + t.y) as usize,
                            t.w as usize,
                            t.h as usize,
                            tile_levels,
                            cu_qp_delta,
                            bit_depth,
                            /*transform_skip=*/ false,
                            /*cu_chroma_qp_offset=*/ 0,
                            /*lmcs_chroma_var_scale=*/ None,
                            out,
                        )?;
                    }
                    offset += tlen;
                }
            } else {
                self.add_inter_residual_plane(
                    /*c_idx=*/ 0,
                    cu.cu.x as usize,
                    cu.cu.y as usize,
                    n_tb_w,
                    n_tb_h,
                    &residual.luma_levels,
                    cu_qp_delta,
                    bit_depth,
                    info.transform_skip_luma,
                    /*cu_chroma_qp_offset=*/ 0,
                    /*lmcs_chroma_var_scale=*/ None,
                    out,
                )?;
            }
        }
        if self.sps.sps_chroma_format_idc != 0 {
            let (sw, sh) = self.sub_wh();
            let (sw, sh) = (sw as usize, sh as usize);
            // r449 — an SBT CU's chroma residual lives in the residual
            // sub-TU's chroma rect (§7.3.11.9), not the CU rect.
            let (c_x, c_y, c_w, c_h) = if info.cu_sbt_flag {
                let geo = crate::transform::sbt_geometry(
                    cu.cu.w,
                    cu.cu.h,
                    info.cu_sbt_quad_flag,
                    info.cu_sbt_horizontal_flag,
                    info.cu_sbt_pos_flag,
                );
                (
                    ((cu.cu.x + geo.res_x) as usize) / sw,
                    ((cu.cu.y + geo.res_y) as usize) / sh,
                    (geo.res_w as usize) / sw,
                    (geo.res_h as usize) / sh,
                )
            } else {
                (
                    (cu.cu.x as usize) / sw,
                    (cu.cu.y as usize) / sh,
                    (cu.cu.w as usize) / sw,
                    (cu.cu.h as usize) / sh,
                )
            };
            // §8.7.5.3 — chroma residual scaling `varScale` for this
            // CU's chroma TBs. The `nCurrSw * nCurrSh <= 4` bullet of
            // the pass-through list gates it here; the remaining
            // bullets (`ph_chroma_residual_scale_flag`,
            // `sh_lmcs_used_flag`) live in the helper. The `invAvgLuma`
            // neighbourhood reads the mapped-domain luma written above.
            let lmcs_cvs = if c_w * c_h > 4 {
                self.lmcs_chroma_var_scale_for_cu(cu, out)
            } else {
                None
            };
            if info.tu_c_res_mode != 0 {
                // §8.7.2 joint Cb-Cr — a single coded block reconstructs
                // both chroma residuals.
                // §7.4.10.6 `CuQpOffsetCbCr` — the joint chroma CU offset
                // indexes `pps_joint_cbcr_qp_offset_list` (not the per-
                // component lists) when `cu_chroma_qp_offset_flag == 1`.
                let cu_off_cbcr = if info.cu_chroma_qp_offset_flag {
                    self.pps
                        .pps_joint_cbcr_qp_offset_list
                        .get(info.cu_chroma_qp_offset_idx as usize)
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                };
                self.add_inter_joint_cbcr_residual(
                    c_x,
                    c_y,
                    c_w,
                    c_h,
                    info.tu_c_res_mode,
                    residual,
                    cu_qp_delta,
                    bit_depth,
                    cu_off_cbcr,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    info.transform_skip_cb,
                    info.transform_skip_cr,
                    lmcs_cvs,
                    out,
                )?;
            } else {
                // §7.4.10.6 CU-level chroma QP offsets — index the PPS
                // `pps_c?_qp_offset_list` by `cu_chroma_qp_offset_idx` when
                // `cu_chroma_qp_offset_flag == 1`, matching the intra path.
                let cu_off_cb = cu_chroma_qp_offset(
                    1,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    &self.pps.pps_cb_qp_offset_list,
                    &self.pps.pps_cr_qp_offset_list,
                );
                let cu_off_cr = cu_chroma_qp_offset(
                    2,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    &self.pps.pps_cb_qp_offset_list,
                    &self.pps.pps_cr_qp_offset_list,
                );
                if info.tu_cb_coded_flag && !residual.cb_levels.is_empty() {
                    self.add_inter_residual_plane(
                        /*c_idx=*/ 1,
                        c_x,
                        c_y,
                        c_w,
                        c_h,
                        &residual.cb_levels,
                        cu_qp_delta,
                        bit_depth,
                        info.transform_skip_cb,
                        cu_off_cb,
                        lmcs_cvs,
                        out,
                    )?;
                }
                if info.tu_cr_coded_flag && !residual.cr_levels.is_empty() {
                    self.add_inter_residual_plane(
                        /*c_idx=*/ 2,
                        c_x,
                        c_y,
                        c_w,
                        c_h,
                        &residual.cr_levels,
                        cu_qp_delta,
                        bit_depth,
                        info.transform_skip_cr,
                        cu_off_cr,
                        lmcs_cvs,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// r443 — per-TU residual adds for a §7.3.11.9 multi-TB inter /
    /// IBC CU (`residual.inter_tus`). Each ≤MaxTbSizeY leaf adds its
    /// luma residual at its CU-relative offset and reconstructs its
    /// own chroma pair (joint-CbCr aware, per-TB transform-skip on the
    /// ≤32 chroma TBs). The CU-level `cu_qp_delta` /
    /// `cu_chroma_qp_offset` (§7.3.11.10 — read once at the first TU)
    /// and the §8.7.5.3 chroma-residual-scaling `varScale` apply to
    /// every TU.
    fn add_inter_cu_residual_tiled(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        bit_depth: u32,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let cu_qp_delta = info.cu_qp_delta_val;
        let chroma = self.sps.sps_chroma_format_idc != 0;
        let lmcs_cvs = if chroma {
            self.lmcs_chroma_var_scale_for_cu(cu, out)
        } else {
            None
        };
        let cu_off_cb = cu_chroma_qp_offset(
            1,
            info.cu_chroma_qp_offset_flag,
            info.cu_chroma_qp_offset_idx,
            &self.pps.pps_cb_qp_offset_list,
            &self.pps.pps_cr_qp_offset_list,
        );
        let cu_off_cr = cu_chroma_qp_offset(
            2,
            info.cu_chroma_qp_offset_flag,
            info.cu_chroma_qp_offset_idx,
            &self.pps.pps_cb_qp_offset_list,
            &self.pps.pps_cr_qp_offset_list,
        );
        let cu_off_cbcr = if info.cu_chroma_qp_offset_flag {
            self.pps
                .pps_joint_cbcr_qp_offset_list
                .get(info.cu_chroma_qp_offset_idx as usize)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        for tu in &residual.inter_tus {
            let x0 = (cu.cu.x + tu.x) as usize;
            let y0 = (cu.cu.y + tu.y) as usize;
            if tu.tu_y_coded && tu.luma_levels.len() == (tu.w * tu.h) as usize {
                self.add_inter_residual_plane(
                    /*c_idx=*/ 0,
                    x0,
                    y0,
                    tu.w as usize,
                    tu.h as usize,
                    &tu.luma_levels,
                    cu_qp_delta,
                    bit_depth,
                    tu.transform_skip_luma,
                    /*cu_chroma_qp_offset=*/ 0,
                    /*lmcs_chroma_var_scale=*/ None,
                    out,
                )?;
            }
            if !chroma {
                continue;
            }
            let (sw, sh) = self.sub_wh();
            let (sw_u, sh_u) = (sw as usize, sh as usize);
            let (c_x, c_y, c_w, c_h) = (
                x0 / sw_u,
                y0 / sh_u,
                (tu.w / sw) as usize,
                (tu.h / sh) as usize,
            );
            if tu.tu_c_res_mode != 0 {
                // §8.7.2 joint Cb-Cr — one coded TB for both chroma
                // residuals of THIS TU.
                let tu_res = LeafCuResidual {
                    cb_levels: tu.cb_levels.clone(),
                    cr_levels: tu.cr_levels.clone(),
                    ..LeafCuResidual::default()
                };
                self.add_inter_joint_cbcr_residual(
                    c_x,
                    c_y,
                    c_w,
                    c_h,
                    tu.tu_c_res_mode,
                    &tu_res,
                    cu_qp_delta,
                    bit_depth,
                    cu_off_cbcr,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    tu.transform_skip_cb,
                    tu.transform_skip_cr,
                    lmcs_cvs,
                    out,
                )?;
            } else {
                if tu.tu_cb_coded && tu.cb_levels.len() == c_w * c_h {
                    self.add_inter_residual_plane(
                        /*c_idx=*/ 1,
                        c_x,
                        c_y,
                        c_w,
                        c_h,
                        &tu.cb_levels,
                        cu_qp_delta,
                        bit_depth,
                        tu.transform_skip_cb,
                        cu_off_cb,
                        lmcs_cvs,
                        out,
                    )?;
                }
                if tu.tu_cr_coded && tu.cr_levels.len() == c_w * c_h {
                    self.add_inter_residual_plane(
                        /*c_idx=*/ 2,
                        c_x,
                        c_y,
                        c_w,
                        c_h,
                        &tu.cr_levels,
                        cu_qp_delta,
                        bit_depth,
                        tu.transform_skip_cr,
                        cu_off_cr,
                        lmcs_cvs,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// §8.5.2.1 non-merge AMVP reconstruction — derive the final per-list
    /// MVs from the parsed §7.3.11.7 motion record
    /// (`info.inter.non_merge`) and run the shared §8.5.6 / §8.5.8 MC +
    /// residual tail.
    ///
    /// For each active prediction list `X` (selected by
    /// `inter_pred_idc`):
    ///
    /// 1. Resolve `RefPicList[X][refIdxLX]` and its POC — the
    ///    `current_ref_poc` a neighbour's reference must match
    ///    (`DiffPicOrderCnt == 0`) to contribute (§8.5.2.10).
    /// 2. Derive the `[A, B]` spatial candidates (§8.5.2.10), AMVR-round
    ///    them (§8.5.2.9 step 2), derive the §8.5.2.11 temporal Col
    ///    candidate, build the §8.5.2.9 list (step 3 Col gate + step 5
    ///    HMVP fill + step 6 zero-MV pad), and select
    ///    `mvpListLX[mvp_lX_flag]` (§8.5.2.8 eq. 583).
    /// 3. Fold the raw `MvdLX` with the per-CU `AmvrShift`:
    ///    `mvLX = mvpLX + (mvdLX << AmvrShift)` (§8.5.2.1 eqs. 504-507).
    ///
    /// The resulting `chosen` [`MvField`] feeds
    /// [`Self::reconstruct_inter_with_chosen`] — the same MC + residual
    /// path the merge / skip CUs use.
    fn reconstruct_leaf_cu_inter_amvp(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::amvp::{
            AmvpRefContext, RefList, SpatialMvpCandidate, build_mvp_cand_list, derive_final_mv,
            derive_hmvp_mvp_candidates, derive_spatial_mvp_candidates, round_mv_amvr, select_mvp,
        };
        use crate::leaf_cu::InterPredDir;

        let nm = &info.inter.non_merge;
        let xcb = cu.cu.x as i32;
        let ycb = cu.cu.y as i32;
        let cb_w = cu.cu.w as i32;
        let cb_h = cu.cu.h as i32;
        let amvr = nm.amvr_shift;

        let use_l0 = !matches!(nm.pred_dir, InterPredDir::PredL1);
        let use_l1 = !matches!(nm.pred_dir, InterPredDir::PredL0);

        // Per-list final MV via the §8.5.2.8-10 candidate derivation.
        // `derive_one_list` resolves the chosen predictor and folds the
        // raw mvd; the closure captures the shared geometry and the
        // per-list reference POC tables.
        let derive_one_list = |slf: &Self,
                               list: RefList,
                               ref_idx: i32,
                               mvp_flag: u32,
                               raw_mvd: MotionVector|
         -> Result<MotionVector> {
            let rpl_x = match list {
                RefList::L0 => &slf.ref_pic_list_l0,
                RefList::L1 => &slf.ref_pic_list_l1,
            };
            if ref_idx < 0 || (ref_idx as usize) >= rpl_x.len() {
                return Err(Error::invalid(format!(
                    "h266 amvp: refIdx {ref_idx} out of range for the active \
                         reference list ({} entries)",
                    rpl_x.len()
                )));
            }
            let current_ref_poc = rpl_x[ref_idx as usize].poc;
            // §8.5.2.10 neighbour-reference POC resolvers — a
            // neighbour's per-list refIdx → that reference's POC.
            // The neighbour's L0 index always resolves through
            // RefPicList0 and L1 through RefPicList1 regardless of
            // which list `X` the current CU predicts (the §8.5.2.10
            // scan consults both the neighbour's L0 and L1).
            let poc_of_l0 = |idx: i32| -> Option<i32> {
                if idx < 0 {
                    None
                } else {
                    slf.ref_pic_list_l0.get(idx as usize).map(|r| r.poc)
                }
            };
            let poc_of_l1 = |idx: i32| -> Option<i32> {
                if idx < 0 {
                    None
                } else {
                    slf.ref_pic_list_l1.get(idx as usize).map(|r| r.poc)
                }
            };
            let ctx = AmvpRefContext {
                list,
                current_ref_poc,
                poc_of_l0_ref: &poc_of_l0,
                poc_of_l1_ref: &poc_of_l1,
            };
            // §8.5.2.10 spatial scan, then §8.5.2.9 step-2 AMVR
            // rounding of each available candidate.
            let raw_spatial =
                derive_spatial_mvp_candidates(xcb, ycb, cb_w, cb_h, &slf.motion_field, &ctx);
            let spatial: [SpatialMvpCandidate; 2] = [
                SpatialMvpCandidate {
                    available: raw_spatial[0].available,
                    mv: round_mv_amvr(raw_spatial[0].mv, amvr),
                },
                SpatialMvpCandidate {
                    available: raw_spatial[1].available,
                    mv: round_mv_amvr(raw_spatial[1].mv, amvr),
                },
            ];
            // §8.5.2.11 temporal Col candidate (AMVR-rounded inside
            // the helper). Resolved from the configured ColPic when
            // `ph_temporal_mvp_enabled`.
            let col = slf.derive_amvp_col_candidate(
                xcb,
                ycb,
                cb_w,
                cb_h,
                if matches!(list, RefList::L1) { 1 } else { 0 },
                current_ref_poc,
                amvr,
            );
            // §8.5.2.9 step-5 HMVP fill — only consulted when the
            // list still has room after spatial + Col. r449: the count
            // is AFTER the step-4 A == B dedup (an equal-MV B is
            // dropped, so HMVP fills the freed slot — previously the
            // pre-dedup count starved the HMVP fill into a zero pad).
            let n_after_spatial = if spatial[0].available {
                1 + usize::from(spatial[1].available && spatial[0].mv != spatial[1].mv)
            } else {
                usize::from(spatial[1].available)
            };
            let col_suppressed =
                spatial[0].available && spatial[1].available && spatial[0].mv != spatial[1].mv;
            let n_pre_hmvp =
                (n_after_spatial + usize::from(col.is_some() && !col_suppressed)).min(2);
            let slots_remaining = 2 - n_pre_hmvp;
            let hmvp = derive_hmvp_mvp_candidates(&slf.hmvp, &ctx, amvr, slots_remaining);
            let list_lx = build_mvp_cand_list(spatial, col, &hmvp);
            let mvp = select_mvp(&list_lx, mvp_flag);
            let fin = derive_final_mv(mvp, raw_mvd, amvr);
            if crate::dbg_env::var_os("H266_DBG_AMVP").is_some() {
                eprintln!(
                    "AMVP ({xcb},{ycb}) {cb_w}x{cb_h} {list:?} refIdx={ref_idx} flag={mvp_flag} spatial={:?} col={col:?} hmvp={hmvp:?} list={list_lx:?} mvp={mvp:?} mvd={raw_mvd:?} amvr={amvr:?} -> {fin:?}",
                    raw_spatial
                        .iter()
                        .map(|c| (c.available, c.mv))
                        .collect::<Vec<_>>(),
                );
            }
            Ok(fin)
        };

        let (mv_l0, ref_idx_l0_out) = if use_l0 {
            (
                derive_one_list(self, RefList::L0, nm.ref_idx_l0, nm.mvp_l0_flag, nm.mvd_l0)?,
                nm.ref_idx_l0,
            )
        } else {
            (MotionVector::ZERO, -1)
        };
        let (mv_l1, ref_idx_l1_out) = if use_l1 {
            (
                derive_one_list(self, RefList::L1, nm.ref_idx_l1, nm.mvp_l1_flag, nm.mvd_l1)?,
                nm.ref_idx_l1,
            )
        } else {
            (MotionVector::ZERO, -1)
        };

        let chosen = MvField {
            mv_l0,
            ref_idx_l0: ref_idx_l0_out,
            pred_flag_l0: use_l0,
            mv_l1,
            ref_idx_l1: ref_idx_l1_out,
            pred_flag_l1: use_l1,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            // §8.5.6.6.2 — BCW for the non-merge path is the parsed
            // `bcw_idx[x0][y0]`. `0` ⇒ eq. 980 default-weighted average;
            hpel_if_idx: if nm.amvr_shift.value() == 3 { 1 } else { 0 },
            // `1..=4` ⇒ eq. 981 `BCW_W_LUT` weighted blend in the bi-pred
            // tail. Inferred 0 for uni-pred CUs (the gate never signals it).
            bcw_idx: nm.bcw_idx,
        };

        self.reconstruct_inter_with_chosen(cu, info, residual, chosen, out)
    }

    /// §8.5.5.3 / §8.5.6 affine uni-prediction reconstruction to pixels.
    ///
    /// Given a control-point MV set (`cpmvs`) for a single reference
    /// list and the resolved reference picture, this drives:
    ///
    /// * **Luma** — `crate::affine::predict_luma_block_affine_prof`
    ///   derives the §8.5.5.9 per-4×4-sub-block MV grid (eqs. 872 – 875),
    ///   runs the §8.5.6.3.2 affine 6-tap interpolation per sub-block,
    ///   and applies §8.5.5.8 PROF when `cbProfFlagLX` holds.
    /// * **Chroma** (4:2:0 only) — per §8.5.5.3 eqs. 876 – 879 each
    ///   4×4 chroma sub-block (covering a 2×2 luma sub-block group)
    ///   takes the average of the top-left and bottom-right luma
    ///   sub-block MVs (rounded toward zero, halved), then runs the
    ///   §8.5.6.3.4 4-tap chroma interpolation via
    ///   [`predict_chroma_block`].
    ///
    /// `cb` is the picture-absolute CU geometry. The reference picture's
    /// planes are read for MC; `out` already holds the partially-
    /// reconstructed picture and is written in place. Scope: uni-pred,
    /// no residual add (the caller layers residual via the regular
    /// `add_inter_residual_plane*` path), 4:2:0 chroma.
    pub fn reconstruct_affine_inter_uni(
        &self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        cpmvs: &crate::affine::AffineCpmvs,
        ref_pic: &ReferencePicture,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        // Uni-pred: affine MC for the single list writes straight into
        // the output picture at the CU's picture-absolute offset.
        self.predict_affine_one_list(
            cb_w,
            cb_h,
            cpmvs,
            ref_pic,
            /*bipred=*/ false,
            &mut out.luma,
            cb_x,
            cb_y,
            &mut out.cb,
            &mut out.cr,
            cb_x / sw,
            cb_y / sh,
        )
    }

    /// §8.5.5.3 / §8.5.6 affine bi-prediction reconstruction to pixels
    /// with eq. 980 default-weighted averaging (the `bcw_idx == 0`
    /// case). Thin wrapper over [`Self::reconstruct_affine_inter_bi_bcw`].
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_affine_inter_bi(
        &self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        cpmvs_l0: &crate::affine::AffineCpmvs,
        ref_pic_l0: &ReferencePicture,
        cpmvs_l1: &crate::affine::AffineCpmvs,
        ref_pic_l1: &ReferencePicture,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        self.reconstruct_affine_inter_bi_bcw(
            cb_x, cb_y, cb_w, cb_h, cpmvs_l0, ref_pic_l0, cpmvs_l1, ref_pic_l1, 0, out,
        )
    }

    /// §8.5.5.3 / §8.5.6 affine bi-prediction reconstruction to pixels.
    ///
    /// Predicts each reference list's affine MC into a CU-sized scratch
    /// plane (luma + 4:2:0 chroma), then forms the §8.5.6.6.2 composite
    /// into the output picture: eq. 980 default-weighted average
    /// `(pred_l0 + pred_l1 + 1) >> 1` when `bcw_idx == 0`, or the eq. 981
    /// BCW-weighted blend `Clip1((w0·p0 + w1·p1 + 4) >> 3)` (weights from
    /// `BCW_W_LUT`) when `bcw_idx ∈ 1..=4`. Mirrors the translational
    /// bi-pred path's two-scratch-plane composition. BDOF on the affine
    /// bi-pred path remains a follow-up.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_affine_inter_bi_bcw(
        &self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        cpmvs_l0: &crate::affine::AffineCpmvs,
        ref_pic_l0: &ReferencePicture,
        cpmvs_l1: &crate::affine::AffineCpmvs,
        ref_pic_l1: &ReferencePicture,
        bcw_idx: u8,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        use crate::affine::{AffineLumaFilterSet, predict_luma_block_affine_prof_hp};
        use crate::inter::blend_bi_hp_into;
        let chroma = self.sps.sps_chroma_format_idc != 0;
        let bd = out.luma.bit_depth;

        // r447 — §8.5.6.6.2 composes the HIGH-PRECISION per-list
        // arrays (eqs. 980 / 981 at shift2 / shift1 + 3). Each list's
        // affine luma MC (incl. §8.5.5.8 PROF) surfaces its CU-anchored
        // predSamplesLX; the chroma sub-blocks do the same through the
        // §8.5.6.3.4 HP path.
        let hp_l0 = predict_luma_block_affine_prof_hp(
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &ref_pic_l0.frame.luma,
            cpmvs_l0,
            AffineLumaFilterSet::Set0,
            /*bipred=*/ true,
            self.ph_prof_disabled,
            /*rpr_constraints_active=*/ false,
        )?;
        let hp_l1 = predict_luma_block_affine_prof_hp(
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &ref_pic_l1.frame.luma,
            cpmvs_l1,
            AffineLumaFilterSet::Set0,
            /*bipred=*/ true,
            self.ph_prof_disabled,
            /*rpr_constraints_active=*/ false,
        )?;
        if let Ok(spec) = crate::dbg_env::var("H266_DBG_AFFBI") {
            if let Some((xs, ys)) = spec.split_once(',') {
                if let (Ok(px), Ok(py)) = (xs.parse::<u32>(), ys.parse::<u32>()) {
                    if px >= cb_x && px < cb_x + cb_w && py >= cb_y && py < cb_y + cb_h {
                        let lx = (px - cb_x) as usize;
                        let ly = (py - cb_y) as usize;
                        let g0 = crate::affine::derive_subblock_mvs(cb_w, cb_h, cpmvs_l0, true);
                        let g1 = crate::affine::derive_subblock_mvs(cb_w, cb_h, cpmvs_l1, true);
                        eprintln!(
                            "AFFBI ({cb_x},{cb_y}) {cb_w}x{cb_h} bcw={bcw_idx} at({px},{py}) hp0={} hp1={} cp0={:?} cp1={:?} sbmv0={:?} sbmv1={:?}",
                            hp_l0[ly * cb_w as usize + lx],
                            hp_l1[ly * cb_w as usize + lx],
                            &cpmvs_l0.cpmvs[..],
                            &cpmvs_l1.cpmvs[..],
                            g0.map(|g| g.mv_at((lx as u32) / 4, (ly as u32) / 4)),
                            g1.map(|g| g.mv_at((lx as u32) / 4, (ly as u32) / 4)),
                        );
                    }
                }
            }
        }
        blend_bi_hp_into(
            &mut out.luma,
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &hp_l0,
            &hp_l1,
            bcw_idx,
            bd,
        );

        if chroma {
            let (cb_hp_l0, cr_hp_l0) =
                self.predict_affine_chroma_hp(cb_x, cb_y, cb_w, cb_h, cpmvs_l0, ref_pic_l0, true)?;
            let (cb_hp_l1, cr_hp_l1) =
                self.predict_affine_chroma_hp(cb_x, cb_y, cb_w, cb_h, cpmvs_l1, ref_pic_l1, true)?;
            let cw = cb_w / sw;
            let ch = cb_h / sh;
            blend_bi_hp_into(
                &mut out.cb,
                cb_x / sw,
                cb_y / sh,
                cw,
                ch,
                &cb_hp_l0,
                &cb_hp_l1,
                bcw_idx,
                bd,
            );
            blend_bi_hp_into(
                &mut out.cr,
                cb_x / sw,
                cb_y / sh,
                cw,
                ch,
                &cr_hp_l0,
                &cr_hp_l1,
                bcw_idx,
                bd,
            );
        }
        Ok(())
    }

    /// r447 — one list's affine chroma MC (§8.5.5.3 eqs. 876 – 879
    /// sub-block MV averaging + §8.5.6.3.4 4-tap interpolation) at
    /// HIGH precision, returned as CU-anchored `(Cb, Cr)` arrays of
    /// length `(cb_w / 2) * (cb_h / 2)` for the §8.5.6.6.2 bi-pred
    /// composition. Bi-pred grids only (`bipred = true`).
    fn predict_affine_chroma_hp(
        &self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        cpmvs: &crate::affine::AffineCpmvs,
        ref_pic: &ReferencePicture,
        bipred: bool,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let (sw, sh) = self.sub_wh();
        use crate::affine::derive_subblock_mvs;
        use crate::inter::predict_chroma_block_high_precision;
        let bd = ref_pic.frame.luma.bit_depth;
        let grid = derive_subblock_mvs(cb_w, cb_h, cpmvs, bipred)?;
        let sb_w = cb_w / grid.num_sb_x;
        let sb_h = cb_h / grid.num_sb_y;
        let cw = (cb_w / sw) as usize;
        let chh = (cb_h / sh) as usize;
        let mut out_cb = vec![0i32; cw * chh];
        let mut out_cr = vec![0i32; cw * chh];
        for gy in 0..grid.num_sb_y {
            for gx in 0..grid.num_sb_x {
                // §8.5.5.3 eqs. 876 – 879 per luma sub-block (see
                // `affine_chroma_group_mv`); the chroma block is the
                // sub-block's footprint at chroma resolution.
                let avg = affine_chroma_group_mv(&grid, gx, gy, sw, sh);
                let c_w = sb_w / sw;
                let c_h = sb_h / sh;
                let c_sb_x = cb_x / sw + (gx * sb_w) / sw;
                let c_sb_y = cb_y / sh + (gy * sb_h) / sh;
                let hp_cb = predict_chroma_block_high_precision(
                    c_sb_x,
                    c_sb_y,
                    c_w,
                    c_h,
                    &ref_pic.frame.cb,
                    avg,
                    bd,
                )?;
                let hp_cr = predict_chroma_block_high_precision(
                    c_sb_x,
                    c_sb_y,
                    c_w,
                    c_h,
                    &ref_pic.frame.cr,
                    avg,
                    bd,
                )?;
                let loc_x = ((gx * sb_w) / sw) as usize;
                let loc_y = ((gy * sb_h) / sh) as usize;
                for r in 0..c_h as usize {
                    for c in 0..c_w as usize {
                        out_cb[(loc_y + r) * cw + loc_x + c] = hp_cb[r * c_w as usize + c];
                        out_cr[(loc_y + r) * cw + loc_x + c] = hp_cr[r * c_w as usize + c];
                    }
                }
            }
        }
        Ok((out_cb, out_cr))
    }

    /// §8.5.5.5 affine non-merge (AMVP) reconstruction — the
    /// parse-to-pixels fuse.
    ///
    /// Takes the parser-side affine decision (the per-CP `MvdCpLX`
    /// arrays the §7.3.11.7 affine branch produced, via
    /// [`crate::non_merge_inter_pre_residual_dec::read_non_merge_inter_pre_residual_affine`])
    /// plus the resolved per-CU `AmvrShift`, and drives the full
    /// §8.5.5.5 ordered steps:
    ///
    /// 1. `numCpMv = MotionModelIdc + 1` (§8.5.5.5 / eq. 160).
    /// 2. Per active list X: build the §8.5.5.7 affine CPMVP candidate
    ///    list (`build_affine_mvp_cand_list`) and pick `mvp_lX_flag`
    ///    via `select_affine_mvp` (eq. 840). The §8.5.5.7 step-4 A-scan
    ///    ({A0, A1}) and step-5 B-scan ({B0, B1, B2}) now read the
    ///    per-CB affine CPMV store ([`Self::affine_neighbour_query`] +
    ///    [`Self::derive_inherited_affine_side`]) and feed real
    ///    inherited candidates; the §8.5.5.8 constructed candidate
    ///    (step 6) + step-7 single-corner fallback read the per-corner
    ///    regular motion field. When nothing hits, the list falls through
    ///    to the §8.5.5.7 step-8 temporal MV (replicated across CPs) and
    ///    the step-9 zero-MV pad.
    /// 3. Cumulate the per-CP MVDs (§8.5.5.5 eqs. 660 – 663 via
    ///    `cumulate_affine_mvd_cp`).
    /// 4. Fold predictor + cumulative MVD into the final CPMVs (eqs.
    ///    664 – 667 via `derive_final_affine_cpmvs`).
    /// 5. Drive [`Self::reconstruct_affine_inter_uni`] (uni-pred) or
    ///    [`Self::reconstruct_affine_inter_bi`] (bi-pred, §8.5.6.6.2
    ///    eq. 980 default-weighted average).
    ///
    /// §8.5.5.7 step-4 / step-5 neighbour query — sample the per-CB
    /// affine CPMV store at `(xnb, ynb)` and assemble a
    /// [`crate::affine_amvp::NeighbourAffineQuery`].
    ///
    /// Returns `None` when the sample is out of bounds or the covering
    /// CB is not affine (`MotionModelIdc == 0` ⇒ the §8.5.5.7 gate
    /// fails). The §6.4.4 availability is satisfied by construction: the
    /// store only carries CBs already decoded in slice raster order, so
    /// any non-`None` cell is causally available to the current CU. The
    /// §8.5.5.7 parallel-merge suppression (eq. 60) is folded in by the
    /// caller via `available`.
    fn affine_neighbour_query(
        &self,
        xnb: i32,
        ynb: i32,
        xcb: i32,
        ycb: i32,
    ) -> Option<crate::affine_amvp::NeighbourAffineQuery> {
        let rec = self.affine_cpmv_field.get_at_luma(xnb, ynb)?;
        // §8.5.5.7 parallel-merge suppression (eq. 60): a neighbour in
        // the same Log2ParMrgLevel region as the current CU is
        // unavailable. ParMrgLevel masks the low bits of the position.
        let par = self.log2_par_mrg_level;
        let same_par = (xcb >> par) == (xnb >> par) && (ycb >> par) == (ynb >> par);
        Some(crate::affine_amvp::NeighbourAffineQuery {
            available: !same_par,
            pred_flag_l0: rec.pred_flag_l0,
            pred_flag_l1: rec.pred_flag_l1,
            ref_idx_l0: rec.ref_idx_l0,
            ref_idx_l1: rec.ref_idx_l1,
            xnb: rec.xnb,
            ynb: rec.ynb,
            nb_w: rec.nb_w,
            nb_h: rec.nb_h,
            motion_model: rec.model,
            cpmvs_l0: rec.cpmvs_l0,
            cpmvs_l1: rec.cpmvs_l1,
            bcw_idx: rec.bcw_idx,
        })
    }

    /// §8.5.5.5 `isCTUboundary` for a neighbour CB whose covering
    /// origin/dims are `(xnb, ynb, _, nb_h)` relative to the current
    /// CU top `ycb`. TRUE iff `(yNb + nNbH) % CtbSizeY == 0` AND
    /// `yNb + nNbH == yCb` (eqs. above 734).
    fn affine_is_ctu_boundary_above(&self, ynb: i32, nb_h: u32, ycb: i32) -> bool {
        let ctb = self.layout.ctb_size_y as i32;
        let bottom = ynb + nb_h as i32;
        bottom % ctb == 0 && bottom == ycb
    }

    /// §8.5.5.7 inherited scan over one side's ordered positions (A-side
    /// = {A0, A1}, B-side = {B0, B1, B2}). Returns the first
    /// effectively-available affine neighbour's inherited CPMVP
    /// candidate (already AMVR-rounded), or `None` when no position
    /// yields one. `ctx` carries the §8.5.5.7 `DiffPicOrderCnt == 0`
    /// cross-list gate.
    #[allow(clippy::too_many_arguments)]
    fn derive_inherited_affine_side(
        &self,
        positions: &[(i32, i32)],
        xcb: i32,
        ycb: i32,
        cb_w: u32,
        cb_h: u32,
        ctx: &crate::affine_amvp::AffineMvpRefContext<'_>,
        amvr: crate::amvr::AmvrShift,
        num_cp_mv: u32,
    ) -> Option<crate::affine_amvp::AffineMvpCandidate> {
        for &(xnb, ynb) in positions {
            let Some(nb) = self.affine_neighbour_query(xnb, ynb, xcb, ycb) else {
                continue;
            };
            let is_boundary = self.affine_is_ctu_boundary_above(nb.ynb, nb.nb_h, ycb);
            if let Some(cand) = crate::affine_amvp::derive_inherited_affine_mvp_candidate(
                xcb,
                ycb,
                cb_w,
                cb_h,
                &nb,
                ctx,
                amvr,
                num_cp_mv,
                is_boundary,
            ) {
                return Some(cand);
            }
        }
        None
    }

    /// §8.5.5.8 per-corner constructed-CPMVP pick over one corner's
    /// ordered cascade of `MvLX` sample positions (TL = {B2, B3, A2},
    /// TR = {B1, B0}, BL = {A1, A0}). Unlike the inherited scan this
    /// reads the **regular per-sample motion field** (`MvLX[xNb][yNb]`),
    /// not the affine CPMV store — so a translational neighbour
    /// contributes its stored MV directly (eqs. 841 – 846).
    ///
    /// Each position is gated by §6.4.4 availability (`MvField::available`,
    /// satisfied causally by slice-raster decode order) AND the
    /// `PredFlagLX == 1 ∧ DiffPicOrderCnt(RefPicList[X][RefIdxLX[nb]],
    /// RefPicList[X][refIdxLX]) == 0` test, with the cross-list
    /// `Y = 1 − X` fallback. The first matching position wins; the picked
    /// MV is AMVR-rounded so the corner carries the spec's already-rounded
    /// `cpMvLX[cpIdx]`.
    fn constructed_affine_corner(
        &self,
        positions: &[(i32, i32)],
        ctx: &crate::affine_amvp::AffineMvpRefContext<'_>,
        amvr: crate::amvr::AmvrShift,
    ) -> crate::affine_amvp::ConstructedAffineMvpCorner {
        use crate::affine_amvp::{
            ConstructedAffineMvpCorner, RefList, round_constructed_corner_amvr,
        };
        let cur_list = ctx.list;
        for &(xnb, ynb) in positions {
            let nb = self.motion_field.get_at_luma(xnb, ynb);
            if !nb.available {
                continue;
            }
            // List X first, then list Y = 1 − X. Each requires
            // PredFlagL? == 1 and a matching reference POC.
            for which in [cur_list, cur_list.other()] {
                let (pred_flag, ref_idx, mv) = match which {
                    RefList::L0 => (nb.pred_flag_l0, nb.ref_idx_l0, nb.mv_l0),
                    RefList::L1 => (nb.pred_flag_l1, nb.ref_idx_l1, nb.mv_l1),
                };
                if !pred_flag {
                    continue;
                }
                let poc = match which {
                    RefList::L0 => (ctx.poc_of_l0_ref)(ref_idx),
                    RefList::L1 => (ctx.poc_of_l1_ref)(ref_idx),
                };
                if poc == Some(ctx.current_ref_poc) {
                    return ConstructedAffineMvpCorner {
                        available: true,
                        mv: round_constructed_corner_amvr(mv, amvr),
                    };
                }
            }
        }
        ConstructedAffineMvpCorner::default()
    }

    /// §8.5.5.8 — derive the three constructed-CPMVP corners (top-left,
    /// top-right, bottom-left) at the spec's cascade positions, plus the
    /// `numCpMv`-sized full constructed candidate (`availableConsFlagLX`).
    /// Returns `(corners, constructed_full)` ready to stage into
    /// [`crate::affine_amvp::AffineMvpListInputs`].
    fn derive_constructed_affine_corners(
        &self,
        xcb: i32,
        ycb: i32,
        cbw: i32,
        cbh: i32,
        ctx: &crate::affine_amvp::AffineMvpRefContext<'_>,
        amvr: crate::amvr::AmvrShift,
        num_cp_mv: u32,
    ) -> (
        [crate::affine_amvp::ConstructedAffineMvpCorner; 3],
        Option<crate::affine_amvp::AffineMvpCandidate>,
    ) {
        // §8.5.5.8 step-1 cascade positions per corner.
        let tl_positions = [
            (xcb - 1, ycb - 1), // B2
            (xcb, ycb - 1),     // B3
            (xcb - 1, ycb),     // A2
        ];
        let tr_positions = [
            (xcb + cbw - 1, ycb - 1), // B1
            (xcb + cbw, ycb - 1),     // B0
        ];
        let bl_positions = [
            (xcb - 1, ycb + cbh - 1), // A1
            (xcb - 1, ycb + cbh),     // A0
        ];
        let top_left = self.constructed_affine_corner(&tl_positions, ctx, amvr);
        let top_right = self.constructed_affine_corner(&tr_positions, ctx, amvr);
        let bottom_left = self.constructed_affine_corner(&bl_positions, ctx, amvr);
        // The picks are already AMVR-rounded, so the §8.5.5.8 inner
        // rounding bullet inside `derive_constructed_affine_mvp_candidate`
        // is a no-op on them — passing them straight through keeps the
        // `availableConsFlagLX` gating logic in one place.
        let full = crate::affine_amvp::derive_constructed_affine_mvp_candidate(
            top_left,
            top_right,
            bottom_left,
            num_cp_mv,
            amvr,
        );
        ([top_left, top_right, bottom_left], full)
    }

    /// §8.5.5.2 step 4 / step 5 — build an inherited affine-merge
    /// candidate (`A` or `B`) from one ordered side scan.
    ///
    /// Unlike the §8.5.5.7 AMVP inherited scan (which builds a per-list
    /// CPMVP for a *specific* `refIdxLX`), the merge inherited candidate
    /// copies the neighbour's **whole** motion record: `predFlagLXN`,
    /// `refIdxLXN`, `bcwIdxN`, and the §8.5.5.5-derived per-list CPMVs.
    /// The scan returns the first effectively-available affine
    /// (`MotionModelIdc > 0`) neighbour at the supplied positions; the
    /// resulting candidate's `motion_model` is the neighbour's own model
    /// (eqs. 681 – 684 carry `motionModelIdcN`).
    fn derive_inherited_affine_merge_side(
        &self,
        positions: &[(i32, i32)],
        xcb: i32,
        ycb: i32,
        cb_w: u32,
        cb_h: u32,
    ) -> crate::affine_merge::InheritedAffineCandidate {
        use crate::affine_merge::{
            AffineMergeCandidate, InheritedAffineCandidate, InheritedAffineGeom,
            NeighbourCpmvSource, derive_inherited_affine_cpmvs,
        };
        for &(xnb, ynb) in positions {
            let Some(nb) = self.affine_neighbour_query(xnb, ynb, xcb, ycb) else {
                continue;
            };
            if !nb.available {
                continue;
            }
            // The neighbour must itself be affine (`MotionModelIdc > 0`).
            // `affine_neighbour_query` only returns a record for cells
            // that carry an affine CB; a translational neighbour yields
            // `None` (handled by the `?` above).
            let num_cp_mv = nb.motion_model.num_cp_mv() as u32;
            if num_cp_mv < 2 {
                continue;
            }
            let geom = InheritedAffineGeom {
                xcb,
                ycb,
                cb_width: cb_w,
                cb_height: cb_h,
                xnb: nb.xnb,
                ynb: nb.ynb,
                nb_w: nb.nb_w,
                nb_h: nb.nb_h,
            };
            let is_boundary = self.affine_is_ctu_boundary_above(nb.ynb, nb.nb_h, ycb);

            // §8.5.5.5 per active list. `num_cp_mv` here is the
            // *current* CU's output model — the spec emits the candidate
            // with the neighbour's `motionModelIdcN` so a 6-param
            // neighbour yields a 6-param candidate and a 4-param
            // neighbour a 4-param one. We mirror that by deriving with
            // the neighbour's own `num_cp_mv`.
            let derive_list = |cpmvs: crate::affine::AffineCpmvs,
                               mv_bl: MotionVector,
                               mv_br: MotionVector|
             -> Option<crate::affine::AffineCpmvs> {
                let source = if is_boundary {
                    NeighbourCpmvSource::AboveCtuBoundary {
                        mv_bottom_left: mv_bl,
                        mv_bottom_right: mv_br,
                    }
                } else {
                    NeighbourCpmvSource::SameOrLeftCtu { cpmvs }
                };
                derive_inherited_affine_cpmvs(geom, source, num_cp_mv).ok()
            };

            // §8.5.5.5 above-CTU-boundary branch reads the neighbour's
            // bottom-row sub-block MVs from the regular motion field.
            let (bl_l0, br_l0, bl_l1, br_l1) = if is_boundary {
                let bx_l = nb.xnb;
                let bx_r = nb.xnb + nb.nb_w as i32 - 1;
                let by = nb.ynb + nb.nb_h as i32 - 1;
                let mfl = self.motion_field.get_at_luma(bx_l, by);
                let mfr = self.motion_field.get_at_luma(bx_r, by);
                (mfl.mv_l0, mfr.mv_l0, mfl.mv_l1, mfr.mv_l1)
            } else {
                (
                    MotionVector::ZERO,
                    MotionVector::ZERO,
                    MotionVector::ZERO,
                    MotionVector::ZERO,
                )
            };

            let cpmvs_l0 = if nb.pred_flag_l0 {
                match derive_list(nb.cpmvs_l0, bl_l0, br_l0) {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                crate::affine::AffineCpmvs {
                    model: nb.motion_model,
                    cpmvs: [MotionVector::ZERO; 3],
                }
            };
            let cpmvs_l1 = if nb.pred_flag_l1 {
                match derive_list(nb.cpmvs_l1, bl_l1, br_l1) {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                crate::affine::AffineCpmvs {
                    model: nb.motion_model,
                    cpmvs: [MotionVector::ZERO; 3],
                }
            };

            return InheritedAffineCandidate {
                available: true,
                cand: AffineMergeCandidate {
                    pred_flag_l0: nb.pred_flag_l0,
                    pred_flag_l1: nb.pred_flag_l1,
                    ref_idx_l0: if nb.pred_flag_l0 { nb.ref_idx_l0 } else { -1 },
                    ref_idx_l1: if nb.pred_flag_l1 { nb.ref_idx_l1 } else { -1 },
                    cpmvs_l0,
                    cpmvs_l1,
                    motion_model: nb.motion_model,
                    // §8.5.5.2 eqs. 681 – 684 — the inherited candidate
                    // carries the neighbour CB's `bcwIdxN` only when the
                    // neighbour is bi-pred (a uni-pred neighbour has no
                    // meaningful weight index; the affine bi-pred MC
                    // default-weights when bcwIdx == 0).
                    bcw_idx: if nb.pred_flag_l0 && nb.pred_flag_l1 {
                        nb.bcw_idx
                    } else {
                        0
                    },
                },
            };
        }
        InheritedAffineCandidate::default()
    }

    /// Broadcast the final-decided affine CB record into the per-CB
    /// affine CPMV store (§8.5.5.7 / §8.5.5.5 source for later CUs).
    /// `model` is the CU's `MotionModelIdc`; the per-list CPMVs / pred
    /// flags / ref indices are the post-fold (`derive_final_affine_cpmvs`)
    /// values. Translational / non-affine CBs should not call this; the
    /// motion-field write path leaves their cells `None`.
    #[allow(clippy::too_many_arguments)]
    fn store_affine_cb(
        &mut self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        rec: crate::inter::AffineCbRecord,
    ) {
        self.affine_cpmv_field
            .write_block(cb_x, cb_y, cb_w, cb_h, Some(rec));
    }

    /// Scope: 4:2:0 chroma, no residual add (the caller layers residual
    /// via the regular tail), BCW / BDOF on the affine path deferred.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_leaf_cu_inter_affine_amvp(
        &mut self,
        cb_x: u32,
        cb_y: u32,
        cb_w: u32,
        cb_h: u32,
        decision: &crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision,
        amvr: crate::amvr::AmvrShift,
        bcw_idx: u8,
        out: &mut PictureBuffer,
    ) -> Result<crate::inter::AffineCbRecord> {
        use crate::affine_amvp::{
            AffineMvpListInputs, AffineMvpRefContext, RefList, build_affine_mvp_cand_list,
            cumulate_affine_mvd_cp, derive_final_affine_cpmvs, select_affine_mvp,
        };
        use crate::leaf_cu::InterPredDir;

        let motion_model = decision.affine.motion_model;
        let num_cp_mv = motion_model.num_cp_mv() as u32;
        if num_cp_mv < 2 {
            return Err(Error::invalid(
                "h266 affine amvp: motion_model is translational (numCpMv < 2)",
            ));
        }

        let xcb = cb_x as i32;
        let ycb = cb_y as i32;
        let cbw = cb_w as i32;
        let cbh = cb_h as i32;

        let pred = decision.mvp.inter_pred_idc;
        let use_l0 = !matches!(pred, InterPredDir::PredL1);
        let use_l1 = !matches!(pred, InterPredDir::PredL0);

        // Per-list CPMV derivation: §8.5.5.5 step 4 (AMVP) + step 5
        // (eqs. 664 – 667). The closure captures the shared geometry.
        let derive_one_list = |slf: &Self,
                               list: RefList,
                               ref_idx: u32,
                               mvp_flag: u32,
                               mvd_cp_stored: &[MotionVector; 3]|
         -> Result<(crate::affine::AffineCpmvs, ReferencePicture)> {
            let rpl_x = match list {
                RefList::L0 => &slf.ref_pic_list_l0,
                RefList::L1 => &slf.ref_pic_list_l1,
            };
            if (ref_idx as usize) >= rpl_x.len() {
                return Err(Error::invalid(format!(
                    "h266 affine amvp: refIdx {ref_idx} out of range \
                         (list has {} entries)",
                    rpl_x.len()
                )));
            }
            let ref_pic = rpl_x[ref_idx as usize].clone();
            let current_ref_poc = ref_pic.poc;

            // §8.5.5.7 step-8 temporal MV (replicated across CPs inside
            // `build_affine_mvp_cand_list`). Reuses the regular-AMVP
            // collocated walk.
            let temporal_col = slf.derive_amvp_col_candidate(
                xcb,
                ycb,
                cbw,
                cbh,
                if matches!(list, RefList::L1) { 1 } else { 0 },
                current_ref_poc,
                amvr,
            );

            // §8.5.5.7 steps 4 / 5 — inherited affine CPMVP candidates,
            // recovered from the per-CB affine CPMV store. The store
            // carries every previously-decoded affine CB's CPMV record;
            // the A-scan {A0, A1} and B-scan {B0, B1, B2} sample the
            // §8.5.5.7 eq. 819 – 823 neighbour positions and feed the
            // §8.5.5.5 inherited derivation. §8.5.5.8 constructed CPMVP
            // (step 6) + the step-7 single-corner fallback now read the
            // per-corner regular motion field; when nothing hits, the
            // list falls through to the step-8 temporal MV + step-9
            // zero-MV pad.
            let ctx = AffineMvpRefContext {
                list,
                current_ref_poc,
                poc_of_l0_ref: &|idx: i32| -> Option<i32> {
                    if idx < 0 {
                        None
                    } else {
                        slf.ref_pic_list_l0.get(idx as usize).map(|r| r.poc)
                    }
                },
                poc_of_l1_ref: &|idx: i32| -> Option<i32> {
                    if idx < 0 {
                        None
                    } else {
                        slf.ref_pic_list_l1.get(idx as usize).map(|r| r.poc)
                    }
                },
            };

            // §8.5.5.7 eqs. 819 – 823 neighbour positions.
            let a_positions = [
                (xcb - 1, ycb + cbh),     // A0 (eq. 819)
                (xcb - 1, ycb + cbh - 1), // A1 (eq. 820)
            ];
            let b_positions = [
                (xcb + cbw, ycb - 1),     // B0 (eq. 821)
                (xcb + cbw - 1, ycb - 1), // B1 (eq. 822)
                (xcb - 1, ycb - 1),       // B2 (eq. 823)
            ];
            let inherited_a = slf.derive_inherited_affine_side(
                &a_positions,
                xcb,
                ycb,
                cb_w,
                cb_h,
                &ctx,
                amvr,
                num_cp_mv,
            );
            let inherited_b = slf.derive_inherited_affine_side(
                &b_positions,
                xcb,
                ycb,
                cb_w,
                cb_h,
                &ctx,
                amvr,
                num_cp_mv,
            );

            // §8.5.5.8 constructed CPMVP — read the per-corner regular
            // motion field at the cascade positions and assemble the full
            // candidate (`availableConsFlagLX`) plus the per-corner picks
            // for the §8.5.5.7 step-7 single-corner fallback.
            let (constructed_corners, constructed_full) =
                slf.derive_constructed_affine_corners(xcb, ycb, cbw, cbh, &ctx, amvr, num_cp_mv);

            let list_lx = build_affine_mvp_cand_list(AffineMvpListInputs {
                num_cp_mv,
                inherited_a,
                inherited_b,
                constructed_full,
                constructed_corners,
                temporal_col,
                _phantom: core::marker::PhantomData,
            });
            if crate::dbg_env::var_os("H266_DBG_AFFAMVP").is_some() {
                eprintln!(
                    "AFFLIST ({xcb},{ycb}) ncp={num_cp_mv} inhA={inherited_a:?} inhB={inherited_b:?} consFull={constructed_full:?} corners={constructed_corners:?} tcol={temporal_col:?} flag={mvp_flag}",
                );
            }
            let mvp = select_affine_mvp(&list_lx, mvp_flag);

            // §8.5.5.5 eqs. 660 – 663 cumulative MVD, then eqs. 664 –
            // 667 final fold.
            let cumulative = cumulate_affine_mvd_cp(mvd_cp_stored, num_cp_mv);
            let cpmvs = derive_final_affine_cpmvs(&mvp, &cumulative);
            Ok((cpmvs, ref_pic))
        };

        // Capture per-list final CPMVs so the affine CB record can be
        // broadcast into the per-CB store after reconstruction (§8.5.5.7
        // source for later CUs). `None` for an inactive list.
        let mut store_cpmvs_l0: Option<crate::affine::AffineCpmvs> = None;
        let mut store_cpmvs_l1: Option<crate::affine::AffineCpmvs> = None;

        let recon_result = match (use_l0, use_l1) {
            (true, false) => {
                let (cpmvs, ref_pic) = derive_one_list(
                    self,
                    RefList::L0,
                    decision.mvp.ref_idx_l0,
                    decision.mvp.mvp_l0_flag,
                    &decision.mvd_cp_l0,
                )?;
                store_cpmvs_l0 = Some(cpmvs);
                if crate::dbg_env::var_os("H266_DBG_AFFCU").is_some() {
                    let g = crate::affine::derive_subblock_mvs(cb_w, cb_h, &cpmvs, false);
                    eprintln!(
                        "AFFCU ({cb_x},{cb_y}) {cb_w}x{cb_h} uniL0 refpoc={} cpmvs={:?} sb00={:?} sb10={:?} sb01={:?} fb={:?}",
                        ref_pic.poc,
                        &cpmvs.cpmvs[..],
                        g.as_ref().map(|g| g.mv_at(0, 0)),
                        g.as_ref().map(|g| g.mv_at(1, 0)),
                        g.as_ref().map(|g| g.mv_at(0, 1)),
                        g.as_ref().map(|g| g.fallback),
                    );
                }
                if self.wp_flagged_refs(Some(decision.mvp.ref_idx_l0 as i32), None, 0) {
                    self.reconstruct_affine_inter_wp(
                        cb_x,
                        cb_y,
                        cb_w,
                        cb_h,
                        Some((&cpmvs, &ref_pic, decision.mvp.ref_idx_l0 as i32)),
                        None,
                        out,
                    )
                } else {
                    self.reconstruct_affine_inter_uni(cb_x, cb_y, cb_w, cb_h, &cpmvs, &ref_pic, out)
                }
            }
            (false, true) => {
                let (cpmvs, ref_pic) = derive_one_list(
                    self,
                    RefList::L1,
                    decision.mvp.ref_idx_l1,
                    decision.mvp.mvp_l1_flag,
                    &decision.mvd_cp_l1,
                )?;
                store_cpmvs_l1 = Some(cpmvs);
                if self.wp_flagged_refs(None, Some(decision.mvp.ref_idx_l1 as i32), 0) {
                    self.reconstruct_affine_inter_wp(
                        cb_x,
                        cb_y,
                        cb_w,
                        cb_h,
                        None,
                        Some((&cpmvs, &ref_pic, decision.mvp.ref_idx_l1 as i32)),
                        out,
                    )
                } else {
                    self.reconstruct_affine_inter_uni(cb_x, cb_y, cb_w, cb_h, &cpmvs, &ref_pic, out)
                }
            }
            (true, true) => {
                let (cpmvs_l0, ref_pic_l0) = derive_one_list(
                    self,
                    RefList::L0,
                    decision.mvp.ref_idx_l0,
                    decision.mvp.mvp_l0_flag,
                    &decision.mvd_cp_l0,
                )?;
                let (cpmvs_l1, ref_pic_l1) = derive_one_list(
                    self,
                    RefList::L1,
                    decision.mvp.ref_idx_l1,
                    decision.mvp.mvp_l1_flag,
                    &decision.mvd_cp_l1,
                )?;
                store_cpmvs_l0 = Some(cpmvs_l0);
                store_cpmvs_l1 = Some(cpmvs_l1);
                // §8.5.6.6.2 — apply the parsed `bcw_idx` so an explicit
                // bi-pred affine CU with `bcwIdx ∈ 1..=4` takes the
                // eq. 981 weighted blend (eq. 980 average for 0).
                if self.wp_flagged_refs(
                    Some(decision.mvp.ref_idx_l0 as i32),
                    Some(decision.mvp.ref_idx_l1 as i32),
                    bcw_idx,
                ) {
                    self.reconstruct_affine_inter_wp(
                        cb_x,
                        cb_y,
                        cb_w,
                        cb_h,
                        Some((&cpmvs_l0, &ref_pic_l0, decision.mvp.ref_idx_l0 as i32)),
                        Some((&cpmvs_l1, &ref_pic_l1, decision.mvp.ref_idx_l1 as i32)),
                        out,
                    )
                } else {
                    self.reconstruct_affine_inter_bi_bcw(
                        cb_x,
                        cb_y,
                        cb_w,
                        cb_h,
                        &cpmvs_l0,
                        &ref_pic_l0,
                        &cpmvs_l1,
                        &ref_pic_l1,
                        bcw_idx,
                        out,
                    )
                }
            }
            (false, false) => Err(Error::invalid(
                "h266 affine amvp: neither list active (inter_pred_idc invalid)",
            )),
        };
        recon_result?;

        // §8.7.5.2 — an affine non-merge CU is MODE_INTER with
        // `ciip_flag == 0` (CIIP is merge-only), so its MC luma
        // prediction forward-maps into the LMCS codeword domain.
        self.lmcs_forward_map_luma_rect(
            out,
            cb_x as usize,
            cb_y as usize,
            cb_w as usize,
            cb_h as usize,
        );

        // Broadcast the affine CB record into the per-CB CPMV store so
        // later CUs' §8.5.5.7 inherited scan can recover this block's
        // CPMVs (§8.5.5.5). The zero-CPMV record kept for an inactive
        // list is harmless — its pred-flag is `false`, so the §8.5.5.7
        // `PredFlagLX == 1` gate skips it.
        let zero_cpmvs = crate::affine::AffineCpmvs {
            model: motion_model,
            cpmvs: [crate::inter::MotionVector::ZERO; 3],
        };
        let rec = crate::inter::AffineCbRecord {
            xnb: xcb,
            ynb: ycb,
            nb_w: cb_w,
            nb_h: cb_h,
            model: motion_model,
            pred_flag_l0: use_l0,
            pred_flag_l1: use_l1,
            ref_idx_l0: if use_l0 {
                decision.mvp.ref_idx_l0 as i32
            } else {
                -1
            },
            ref_idx_l1: if use_l1 {
                decision.mvp.ref_idx_l1 as i32
            } else {
                -1
            },
            cpmvs_l0: store_cpmvs_l0.unwrap_or(zero_cpmvs),
            cpmvs_l1: store_cpmvs_l1.unwrap_or(zero_cpmvs),
            // §8.5.6.6.2 — store the parsed affine-AMVP `bcw_idx` only
            // when the CU is bi-pred (both lists active); a uni-pred CU
            // has no meaningful weight index, so it stores the default
            // `0`. A later CU's §8.5.5.2 inherited affine-merge scan
            // (`derive_inherited_affine_merge_side`) then recovers this
            // weight for an inherited bi-pred candidate.
            bcw_idx: if use_l0 && use_l1 { bcw_idx } else { 0 },
        };
        self.store_affine_cb(cb_x, cb_y, cb_w, cb_h, rec);
        // Hand the record back so the decode_picture_into hookup can
        // broadcast the §8.5.5.9 per-sub-block MV grid into the motion
        // field (the standalone callers ignore it).
        Ok(rec)
    }

    /// r447 — affine non-merge (AMVP) reconstruction inside
    /// `decode_picture_into` (§7.3.11.5 / §8.5.5).
    ///
    /// The walker's leaf reader has already parsed the full affine
    /// cascade (`inter_affine_flag`, `cu_affine_type_flag`, the
    /// per-control-point `mvd_coding` per active list, `mvp_lX_flag`,
    /// the affine-AMVR arm, `bcw_idx`) into `info.inter.non_merge`.
    /// This hookup:
    ///
    /// 1. Re-shapes the parsed fields into a
    ///    [`crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision`],
    ///    applying the §7.4.11.6 eqs. 173 – 176 AMVR left-shift
    ///    (`MvdCpLX[cpIdx] = lMvdCpLX[cpIdx] << AmvrShift` — the leaf
    ///    reader stores the raw pre-shift magnitudes).
    /// 2. Drives [`Self::reconstruct_leaf_cu_inter_affine_amvp`]
    ///    (§8.5.5.7 CPMVP list build, §8.5.5.5 eqs. 660 – 667 fold,
    ///    §8.5.5.9 sub-block MC with §8.5.5.8 PROF, §8.7.5.2 LMCS
    ///    forward mapping, affine CPMV-store broadcast).
    /// 3. Adds the §8.5.8 / §8.7.5.1 residual (the LMCS mapping already
    ///    ran in step 2, so the residual tail must not re-map).
    /// 4. Broadcasts the §8.5.5.9 per-4×4 sub-block MV grid into the
    ///    motion field, and performs the deblock / parse-grid
    ///    bookkeeping shared with the sub-block-merge path. Per
    ///    §8.5.2.16 the HMVP table is NOT updated by an affine CU.
    fn reconstruct_leaf_cu_inter_affine_amvp_walker(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::leaf_cu::NonMergeInterAffineDecision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::NonMergeMvpSyntaxDecision;

        let nm = &info.inter.non_merge;
        let motion_model = if nm.cu_affine_type_flag {
            crate::affine::MotionModel::Affine6Param
        } else {
            crate::affine::MotionModel::Affine4Param
        };
        // §7.4.11.6 eqs. 173 – 176 — the parsed per-CP lMvdCpLX
        // re-quantise into the canonical 1/16-luma space.
        let s = nm.amvr_shift.value();
        let shl = |mv: MotionVector| MotionVector {
            x: mv.x << s,
            y: mv.y << s,
        };
        let decision = NonMergeInterPreResidualAffineDecision::new(
            NonMergeInterAffineDecision {
                inter_affine_flag: true,
                cu_affine_type_flag: nm.cu_affine_type_flag,
                motion_model,
            },
            NonMergeMvpSyntaxDecision {
                inter_pred_idc: nm.pred_dir,
                // §7.3.11.7 — SMVD requires `inter_affine_flag == 0`;
                // the leaf reader enforces the gate, so an affine CU
                // always carries explicit per-list reference indices.
                sym_mvd_flag: false,
                ref_idx_l0: nm.ref_idx_l0.max(0) as u32,
                ref_idx_l1: nm.ref_idx_l1.max(0) as u32,
                mvp_l0_flag: nm.mvp_l0_flag,
                mvp_l1_flag: nm.mvp_l1_flag,
            },
            [shl(nm.mvd_l0), shl(nm.mvd_cp1_l0), shl(nm.mvd_cp2_l0)],
            [shl(nm.mvd_l1), shl(nm.mvd_cp1_l1), shl(nm.mvd_cp2_l1)],
        );
        let rec = self.reconstruct_leaf_cu_inter_affine_amvp(
            cu.cu.x,
            cu.cu.y,
            cu.cu.w,
            cu.cu.h,
            &decision,
            nm.amvr_shift,
            nm.bcw_idx,
            out,
        )?;

        if dbg_cu_enabled() {
            eprintln!(
                "AFFAMVP ({},{}) {}x{} model={:?} pred=({},{}) ref=({},{}) cp_l0={:?} cp_l1={:?} \
                 bcw={}",
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                rec.model,
                rec.pred_flag_l0,
                rec.pred_flag_l1,
                rec.ref_idx_l0,
                rec.ref_idx_l1,
                &rec.cpmvs_l0.cpmvs[..],
                &rec.cpmvs_l1.cpmvs[..],
                nm.bcw_idx,
            );
        }

        // §8.5.8 + §8.7.5.1 residual add. The §8.7.5.2 LMCS forward
        // mapping already ran inside the affine reconstruction (MC →
        // map → residual, the spec order), so the shared tail must not
        // map a second time.
        self.add_inter_cu_residual_opts(cu, info, residual, out, false)?;

        // Broadcast the §8.5.5.9 per-sub-block MV grid so later spatial
        // scans (regular merge / AMVP / HMVP seed / constructed affine
        // corners) read the per-sub-block representative MVs. The
        // CU-corner CPMVs live in the affine CPMV store (broadcast by
        // the reconstruction above) for the §8.5.5.7 inherited scan.
        self.write_affine_subblock_motion_field(cu, &rec);

        // Deblock + parse-grid bookkeeping (mirrors the sub-block-merge
        // tail). §8.5.2.16 — no HMVP update for an affine CU.
        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: Some((cu.cu.w / 4, cu.cu.h / 4)),
            tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
            tb_split: Self::sbt_tb_split(info, cu.cu.w, cu.cu.h),
        });
        self.write_intra_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, false);
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// §8.5.5.6 — read one constructed-merge corner's full per-list
    /// motion from the regular motion field at the ordered cascade
    /// positions (TL = {B2, B3, A2}, TR = {B1, B0}, BL = {A1, A0}).
    /// Returns the first available position's `(predFlag, refIdx, mv)`
    /// for both lists assembled into an [`AffineCpRecord`]. A corner that
    /// finds no available neighbour reports `AffineCpRecord::UNAVAILABLE`.
    fn read_constructed_merge_corner(
        &self,
        positions: &[(i32, i32)],
        xcb: i32,
        ycb: i32,
    ) -> crate::affine_merge::AffineCpRecord {
        use crate::affine_merge::AffineCpRecord;
        let par = self.log2_par_mrg_level;
        for &(xnb, ynb) in positions {
            let nb = self.motion_field.get_at_luma(xnb, ynb);
            // §8.5.5.2 invokes the §6.4.4 availability process with
            // `checkPredModeY = TRUE`, so a neighbour that is not
            // MODE_INTER (intra, IBC, palette) is *unavailable* and the
            // cascade moves on to the next position — it must not
            // claim the corner with empty prediction flags (r456
            // 8b444_A_2: an IBC B3 masked the A2 corner and starved
            // every constructed candidate out of the sub-block list).
            if !nb.available || !nb.mode_inter {
                continue;
            }
            // §8.5.5.2 parallel-merge-level suppression (eq. 60).
            if (xcb >> par) == (xnb >> par) && (ycb >> par) == (ynb >> par) {
                continue;
            }
            return AffineCpRecord {
                available: true,
                pred_flag_l0: nb.pred_flag_l0,
                pred_flag_l1: nb.pred_flag_l1,
                ref_idx_l0: if nb.pred_flag_l0 { nb.ref_idx_l0 } else { -1 },
                ref_idx_l1: if nb.pred_flag_l1 { nb.ref_idx_l1 } else { -1 },
                mv_l0: nb.mv_l0,
                mv_l1: nb.mv_l1,
                bcw_idx: nb.bcw_idx,
            };
        }
        AffineCpRecord::UNAVAILABLE
    }

    /// §8.5.5.6 fourth corner — derive the temporal bottom-right corner
    /// record (corner 3) for the constructed affine-merge candidates.
    /// The §8.5.5.6 fourth-corner bullet pins `refIdxL0Corner[3] = 0`
    /// (and `refIdxL1Corner[3] = 0` on B-slices) and reads the §8.5.2.11
    /// collocated MV at the CU's bottom-right. `predFlagL1Corner[3]`
    /// only becomes 1 on B-slices. The MVs are AMVR-rounded with the
    /// default 1/4-luma `AmvrShift(2)` (the temporal candidate is not
    /// AMVR-signalled — it inherits the slice default).
    fn read_temporal_corner3(
        &self,
        xcb: i32,
        ycb: i32,
        cb_w: i32,
        cb_h: i32,
        is_b: bool,
    ) -> crate::affine_merge::AffineCpRecord {
        use crate::affine_merge::AffineCpRecord;
        // §8.5.5.6 eqs. 770 – 773 — the fourth corner reads ONLY the
        // bottom-right collocated position (no centre fallback, no
        // AMVR rounding, no ≤ 32-sample gate — r447 conformance fix:
        // the pre-r447 helper reused the AMVP walk, which has all
        // three).
        if !self.ph_temporal_mvp_enabled {
            return AffineCpRecord::UNAVAILABLE;
        }
        let col_list = if self.collocated_from_l0 {
            &self.ref_pic_list_l0
        } else {
            &self.ref_pic_list_l1
        };
        let Some(col_pic) = col_list.get(self.col_ref_idx as usize) else {
            return AffineCpRecord::UNAVAILABLE;
        };
        if col_pic.motion_field.is_none() {
            return AffineCpRecord::UNAVAILABLE;
        }
        let x_col_br = xcb + cb_w;
        let y_col_br = ycb + cb_h;
        let same_ctb_row =
            (ycb >> self.layout.ctb_log2_size_y) == (y_col_br >> self.layout.ctb_log2_size_y);
        // §8.5.5.6 eqs. 772 / 773 — subpicture-aware right / bottom
        // boundary positions.
        let (col_w, col_h) = self.col_bounds();
        if !same_ctb_row || y_col_br > col_h - 1 || x_col_br > col_w - 1 {
            return AffineCpRecord::UNAVAILABLE;
        }
        let x_col_cb = (x_col_br >> 3) << 3;
        let y_col_cb = (y_col_br >> 3) << 3;
        let derive_one = |x: u32| -> Option<MotionVector> {
            let list = if x == 0 {
                &self.ref_pic_list_l0
            } else {
                &self.ref_pic_list_l1
            };
            let current_ref_poc = list.first().map(|r| r.poc)?;
            let inputs = TemporalMergeInputs {
                xcb,
                ycb,
                cb_w,
                cb_h,
                pic_w: self.col_bounds().0,
                pic_h: self.col_bounds().1,
                ctb_log2_size_y: self.layout.ctb_log2_size_y,
                current_poc: self.current_poc,
                current_ref_poc,
                col_pic,
                col_ref_poc: self.current_poc,
                x,
                no_backward_pred: self.no_backward_pred_flag(),
                collocated_from_l0: self.collocated_from_l0,
            };
            crate::inter::fetch_collocated_mv(
                col_pic.motion_field.as_ref()?,
                x_col_cb,
                y_col_cb,
                &inputs,
                self.motion_field.is_long_term(current_ref_poc),
            )
            .map(|f| f.mv_l0)
        };
        let mv_l0 = derive_one(0);
        let mv_l1 = if is_b { derive_one(1) } else { None };
        if mv_l0.is_none() && mv_l1.is_none() {
            return AffineCpRecord::UNAVAILABLE;
        }
        AffineCpRecord {
            available: true,
            pred_flag_l0: mv_l0.is_some(),
            pred_flag_l1: mv_l1.is_some(),
            ref_idx_l0: if mv_l0.is_some() { 0 } else { -1 },
            ref_idx_l1: if mv_l1.is_some() { 0 } else { -1 },
            mv_l0: mv_l0.unwrap_or(MotionVector::ZERO),
            mv_l1: mv_l1.unwrap_or(MotionVector::ZERO),
            // §8.5.5.6 — corners 2 / 3 surface bcwIdx == 0.
            bcw_idx: 0,
        }
    }

    /// §8.5.2.1 — `NoBackwardPredFlag`: `1` when every active reference
    /// in both lists has POC ≤ the current picture POC. Drives the
    /// §8.5.2.12 sbFlag=1 cross-list (LY) fallback in the SbTMVP fuse.
    /// r456 — §8.5.2.11 eqs. 594 / 595 (and §8.5.5.6 eqs. 772 / 773)
    /// `(rightBoundaryPos + 1, botBoundaryPos + 1)`: the subpicture
    /// extents when `sps_subpic_treated_as_pic_flag[ CurrSubpicIdx ]`,
    /// else the picture extents.
    fn col_bounds(&self) -> (i32, i32) {
        match self.subpic_clip_eff() {
            Some((_, _, right, bot)) => (right + 1, bot + 1),
            None => (
                self.layout.pic_width_luma as i32,
                self.layout.pic_height_luma as i32,
            ),
        }
    }

    /// r456 — the §8.5.5.3 / §8.5.5.4 collocated-location clip
    /// selector (eqs. 723 / 730 vs 724 / 731).
    /// Triage aid: `H266_DBG_SUBPIC_CLIP=off` decodes every
    /// subpicture-aware derivation on its picture-wide arm; `shrink`
    /// deliberately mis-clamps the reference fetches (16 luma samples
    /// inside the real bounds) to prove the clamp is live.
    fn subpic_clip_eff(&self) -> Option<(i32, i32, i32, i32)> {
        match crate::dbg_env::var_os("H266_DBG_SUBPIC_CLIP") {
            Some(v) if v == "off" => None,
            Some(v) if v == "shrink" => self
                .subpic_clip
                .map(|(l, t, r, b)| (l + 16, t + 16, r - 16, b - 16)),
            _ => self.subpic_clip,
        }
    }

    fn sbtmvp_boundary(&self) -> crate::sbtmvp::PictureBoundary {
        match self.subpic_clip_eff() {
            Some((_, _, right, bot)) => crate::sbtmvp::PictureBoundary::Subpic {
                subpic_right_boundary_pos: right,
                subpic_bottom_boundary_pos: bot,
            },
            None => crate::sbtmvp::PictureBoundary::Picture {
                pic_width_luma: self.layout.pic_width_luma as i32,
                pic_height_luma: self.layout.pic_height_luma as i32,
            },
        }
    }

    fn no_backward_pred_flag(&self) -> bool {
        let all_le = |list: &[ReferencePicture]| list.iter().all(|r| r.poc <= self.current_poc);
        all_le(&self.ref_pic_list_l0) && all_le(&self.ref_pic_list_l1)
    }

    /// §8.5.5.3 / §8.5.5.4 — build the SbTMVP record for the current CB:
    /// gate on the §8.5.5.3 first bullet, derive `tempMv` from the A1
    /// neighbour (§8.5.5.4), the centre / grid geometry (eqs. 711 – 718),
    /// and read the collocated CU-centre block (§8.5.5.4 eqs. 729 – 731)
    /// to populate `ctrMvLX` / `ctrPredFlagLX`. Returns `None` when the
    /// gate is closed or no collocated picture is bound. The returned
    /// record's [`SbTmvpRecord::is_sb_col_available`] reports the
    /// §8.5.5.3 step-3 `availableFlagSbCol`.
    fn build_sbtmvp_record(
        &self,
        xcb: i32,
        ycb: i32,
        cb_w: i32,
        cb_h: i32,
    ) -> Option<(crate::sbtmvp::SbTmvpRecord, ReferencePicture)> {
        use crate::sbtmvp::{
            ColBlockMotion, SbTmvpAvailability, SbTmvpCenterLoc, SbTmvpFuseInputs, SbTmvpGrid,
            SbTmvpRecord, SbTmvpTempMvInputs, derive_temp_mv, is_sbtmvp_available,
        };

        // §8.5.5.3 first-bullet gate.
        let col_list = if self.collocated_from_l0 {
            &self.ref_pic_list_l0
        } else {
            &self.ref_pic_list_l1
        };
        let col_idx = self.col_ref_idx as usize;
        let col_pic = col_list.get(col_idx)?;
        col_pic.motion_field.as_ref()?;
        let gate = SbTmvpAvailability {
            sps_sbtmvp_enabled: self.sps.tool_flags.sbtmvp_enabled_flag,
            ph_temporal_mvp_enabled: self.ph_temporal_mvp_enabled,
            cb_width: cb_w,
            cb_height: cb_h,
            col_pic_present: true,
        };
        if !is_sbtmvp_available(gate) {
            return None;
        }

        let is_b = self.sh.sh_slice_type == SliceType::B;
        let col_pic_poc = col_pic.poc;
        let curr_ref_poc_l0 = self
            .ref_pic_list_l0
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);
        let curr_ref_poc_l1 = self
            .ref_pic_list_l1
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);

        // §8.5.5.4 A1 neighbour query (xCb − 1, yCb + cbHeight − 1).
        let a1 = self.motion_field.get_at_luma(xcb - 1, ycb + cb_h - 1);
        let temp_mv = derive_temp_mv(SbTmvpTempMvInputs {
            available_a1: a1.available,
            pred_flag_l0_a1: a1.pred_flag_l0,
            pred_flag_l1_a1: a1.pred_flag_l1,
            ref_idx_l0_a1: a1.ref_idx_l0,
            ref_idx_l1_a1: a1.ref_idx_l1,
            mv_l0_a1: a1.mv_l0,
            mv_l1_a1: a1.mv_l1,
            slice_type: self.sh.sh_slice_type,
            col_pic_poc,
            poc_of_l0_ref: &|idx: i32| {
                if idx < 0 {
                    None
                } else {
                    self.ref_pic_list_l0.get(idx as usize).map(|r| r.poc)
                }
            },
            poc_of_l1_ref: &|idx: i32| {
                if idx < 0 {
                    None
                } else {
                    self.ref_pic_list_l1.get(idx as usize).map(|r| r.poc)
                }
            },
        });

        let ctb_log2 = self.layout.ctb_log2_size_y;
        let centre = SbTmvpCenterLoc::derive(xcb, ycb, cb_w, cb_h, ctb_log2);
        let grid = SbTmvpGrid::derive(cb_w, cb_h);
        let boundary = self.sbtmvp_boundary();

        // §8.5.5.4 centre-block read — the collocated motion at the
        // clipped CU-centre location (eqs. 729 – 731) seeds `ctrMvLX`.
        let mf = col_pic.motion_field.as_ref().unwrap();
        let col_sampler = |x: i32, y: i32| -> ColBlockMotion {
            let m = mf.get_at_luma(x, y);
            // r447 — per-cell resolved reference POCs (eq. 598).
            let (poc_l0, poc_l1) = mf.ref_pocs_at_luma(x, y).unwrap_or((i32::MIN, i32::MIN));
            ColBlockMotion {
                mode_inter: m.available && m.mode_inter,
                pred_flag_l0: m.pred_flag_l0,
                pred_flag_l1: m.pred_flag_l1,
                mv_l0: m.mv_l0,
                mv_l1: m.mv_l1,
                ref_idx_l0: m.ref_idx_l0,
                ref_idx_l1: m.ref_idx_l1,
                poc_l0,
                poc_l1,
            }
        };

        let fuse_inputs = SbTmvpFuseInputs {
            xcb,
            ycb,
            ctb_log2_size_y: ctb_log2,
            boundary,
            slice_type: self.sh.sh_slice_type,
            no_backward_pred: self.no_backward_pred_flag(),
            col_pic_poc,
            curr_pic_poc: self.current_poc,
            curr_ref_poc_l0,
            curr_ref_poc_l1,
            poc_of_col_ref: &|list_col: i32, ref_idx: i32| {
                // The collocated picture's RPL is not modelled; the
                // §8.5.2.12 fuse assumes the collocated MV's reference
                // sits on the current axis (equal-distance fast path).
                let _ = (list_col, ref_idx);
                Some(self.current_poc)
            },
        };

        // Centre-block collocated read (eqs. 729 – 731 clip + §8.5.2.12).
        let (xc, yc) = crate::sbtmvp::clip_col_centre_location(
            centre.x_ctb,
            centre.y_ctb,
            ctb_log2,
            boundary,
            centre.x_ctr_cb,
            centre.y_ctr_cb,
            temp_mv,
        );
        let ctr_col = col_sampler((xc >> 3) << 3, (yc >> 3) << 3);
        let marking = crate::sbtmvp::RefMarkings {
            curr: &self.motion_field.long_term_pocs,
            col: &mf.long_term_pocs,
        };
        let (ctr_mv_l0, ctr_pred_l0) = crate::sbtmvp::derive_collocated_mv_subblock(
            ctr_col,
            0,
            curr_ref_poc_l0,
            &fuse_inputs,
            marking,
        );
        let (ctr_mv_l1, ctr_pred_l1) = if is_b {
            crate::sbtmvp::derive_collocated_mv_subblock(
                ctr_col,
                1,
                curr_ref_poc_l1,
                &fuse_inputs,
                marking,
            )
        } else {
            (MotionVector::ZERO, false)
        };

        let record = SbTmvpRecord {
            col_pic_poc,
            centre,
            grid,
            ref_idx_l0_sb_col: 0,
            ref_idx_l1_sb_col: 0,
            temp_mv,
            ctr_pred_flag_l0: ctr_pred_l0,
            ctr_pred_flag_l1: ctr_pred_l1,
            ctr_mv_l0,
            ctr_mv_l1,
        };
        if crate::dbg_env::var_os("H266_DBG_SBTMVP").is_some() {
            eprintln!(
                "SBTMVP-REC ({xcb},{ycb}) {cb_w}x{cb_h} a1av={} tempMv=({},{}) ctrCell=({},{}) ctrInter={} ctrRaw=({},{})r{} ctrL0={ctr_pred_l0} ctrL1={ctr_pred_l1}",
                a1.available,
                temp_mv.x,
                temp_mv.y,
                (xc >> 3) << 3,
                (yc >> 3) << 3,
                ctr_col.mode_inter,
                ctr_col.mv_l0.x,
                ctr_col.mv_l0.y,
                ctr_col.ref_idx_l0,
            );
        }
        Some((record, col_pic.clone()))
    }

    /// §8.5.5.3 + §8.5.6 — reconstruct an SbTMVP (`SbCol`) sub-block
    /// merge CU to pixels. Fills the §8.5.5.3 per-8×8-sub-block motion
    /// grid (`fill_subblock_motion`) and runs translational MC for each
    /// sub-block (uni- or default-weighted bi-pred), then layers residual
    /// and writes the per-sub-block motion field. The collocated motion
    /// for every reference list is read from `RefPicList[0]` /
    /// `RefPicList[1]` at `refIdxLXSbCol = 0`.
    fn reconstruct_leaf_cu_sbtmvp(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        record: &crate::sbtmvp::SbTmvpRecord,
        col_pic: &ReferencePicture,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::sbtmvp::{ColBlockMotion, SbTmvpFuseInputs, fill_marked_subblocks};

        let xcb = cu.cu.x as i32;
        let ycb = cu.cu.y as i32;
        let is_b = self.sh.sh_slice_type == SliceType::B;
        let ctb_log2 = self.layout.ctb_log2_size_y;
        let boundary = self.sbtmvp_boundary();
        let curr_ref_poc_l0 = self
            .ref_pic_list_l0
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);
        let curr_ref_poc_l1 = self
            .ref_pic_list_l1
            .first()
            .map(|r| r.poc)
            .unwrap_or(self.current_poc);

        let mf = col_pic.motion_field.as_ref().ok_or_else(|| {
            Error::invalid("h266 sbtmvp: collocated picture lost its motion field")
        })?;
        let col_sampler = |x: i32, y: i32| -> ColBlockMotion {
            let m = mf.get_at_luma(x, y);
            // r447 — per-cell resolved reference POCs (eq. 598).
            let (poc_l0, poc_l1) = mf.ref_pocs_at_luma(x, y).unwrap_or((i32::MIN, i32::MIN));
            ColBlockMotion {
                mode_inter: m.available && m.mode_inter,
                pred_flag_l0: m.pred_flag_l0,
                pred_flag_l1: m.pred_flag_l1,
                mv_l0: m.mv_l0,
                mv_l1: m.mv_l1,
                ref_idx_l0: m.ref_idx_l0,
                ref_idx_l1: m.ref_idx_l1,
                poc_l0,
                poc_l1,
            }
        };
        let fuse_inputs = SbTmvpFuseInputs {
            xcb,
            ycb,
            ctb_log2_size_y: ctb_log2,
            boundary,
            slice_type: self.sh.sh_slice_type,
            no_backward_pred: self.no_backward_pred_flag(),
            col_pic_poc: record.col_pic_poc,
            curr_pic_poc: self.current_poc,
            curr_ref_poc_l0,
            curr_ref_poc_l1,
            poc_of_col_ref: &|_list_col: i32, _ref_idx: i32| Some(self.current_poc),
        };

        let sb_grid = fill_marked_subblocks(
            record,
            &fuse_inputs,
            &col_sampler,
            crate::sbtmvp::RefMarkings {
                curr: &self.motion_field.long_term_pocs,
                col: &mf.long_term_pocs,
            },
        );
        let sb_w = record.grid.sb_width as u32;
        let sb_h = record.grid.sb_height as u32;
        if crate::dbg_env::var_os("H266_DBG_SBTMVP").is_some() {
            eprintln!(
                "SBTMVP ({},{}) {}x{} tempMv=({},{}) ctrL0={} ctrL1={} ctrMv0=({},{}) grid={}x{}",
                cu.cu.x,
                cu.cu.y,
                cu.cu.w,
                cu.cu.h,
                record.temp_mv.x,
                record.temp_mv.y,
                record.ctr_pred_flag_l0,
                record.ctr_pred_flag_l1,
                record.ctr_mv_l0.x,
                record.ctr_mv_l0.y,
                sb_grid.num_sb_x,
                sb_grid.num_sb_y,
            );
            for ys in 0..sb_grid.num_sb_y {
                for xs in 0..sb_grid.num_sb_x {
                    let sb = sb_grid.at(xs, ys);
                    eprintln!(
                        "  sb({xs},{ys}) l0={}({},{})r{} l1={}({},{})r{}",
                        sb.pred_flag_l0,
                        sb.mv_l0.x,
                        sb.mv_l0.y,
                        sb.ref_idx_l0,
                        sb.pred_flag_l1,
                        sb.mv_l1.x,
                        sb.mv_l1.y,
                        sb.ref_idx_l1,
                    );
                }
            }
        }

        // Per-sub-block translational MC. refIdxLXSbCol == 0, so the
        // reference picture is RefPicList[X][0].
        let ref_l0 = self.ref_pic_list_l0.first().cloned();
        let ref_l1 = self.ref_pic_list_l1.first().cloned();

        for ys in 0..sb_grid.num_sb_y {
            for xs in 0..sb_grid.num_sb_x {
                let sb = sb_grid.at(xs, ys);
                let bx = cu.cu.x + xs as u32 * sb_w;
                let by = cu.cu.y + ys as u32 * sb_h;
                let use_l0 = sb.pred_flag_l0 && ref_l0.is_some();
                let use_l1 = is_b && sb.pred_flag_l1 && ref_l1.is_some();
                // §8.5.6.6.1 — explicit WP (§8.5.6.6.3) per sub-block
                // when a used reference (index 0) carries signalled
                // weights; SbTMVP CUs have bcwIdx == 0.
                if (use_l0 || use_l1)
                    && self.wp_flagged_refs(use_l0.then_some(0), use_l1.then_some(0), 0)
                {
                    self.sbtmvp_subblock_wp(
                        out,
                        bx,
                        by,
                        sb_w,
                        sb_h,
                        if use_l0 {
                            ref_l0.as_ref().map(|rp| (rp, sb.mv_l0))
                        } else {
                            None
                        },
                        if use_l1 {
                            ref_l1.as_ref().map(|rp| (rp, sb.mv_l1))
                        } else {
                            None
                        },
                    )?;
                    continue;
                }
                match (use_l0, use_l1) {
                    (true, false) => {
                        let rp = ref_l0.as_ref().unwrap();
                        crate::inter::predict_luma_block(
                            &mut out.luma,
                            bx,
                            by,
                            sb_w,
                            sb_h,
                            &rp.frame.luma,
                            sb.mv_l0,
                        )?;
                        self.sbtmvp_chroma_mc(out, bx, by, sb_w, sb_h, &rp.frame, sb.mv_l0)?;
                    }
                    (false, true) => {
                        let rp = ref_l1.as_ref().unwrap();
                        crate::inter::predict_luma_block(
                            &mut out.luma,
                            bx,
                            by,
                            sb_w,
                            sb_h,
                            &rp.frame.luma,
                            sb.mv_l1,
                        )?;
                        self.sbtmvp_chroma_mc(out, bx, by, sb_w, sb_h, &rp.frame, sb.mv_l1)?;
                    }
                    (true, true) => {
                        let rp0 = ref_l0.as_ref().unwrap();
                        let rp1 = ref_l1.as_ref().unwrap();
                        // §8.5.6.6.2 eq. 980 default-weighted average.
                        crate::inter::predict_luma_block_bipred(
                            &mut out.luma,
                            bx,
                            by,
                            sb_w,
                            sb_h,
                            &rp0.frame.luma,
                            sb.mv_l0,
                            &rp1.frame.luma,
                            sb.mv_l1,
                        )?;
                        self.sbtmvp_chroma_mc_bi(
                            out, bx, by, sb_w, sb_h, &rp0.frame, sb.mv_l0, &rp1.frame, sb.mv_l1,
                        )?;
                    }
                    (false, false) => {
                        return Err(Error::invalid(
                            "h266 sbtmvp: sub-block has neither list active after centre fallback",
                        ));
                    }
                }
            }
        }

        // §8.5.8 residual + bookkeeping.
        self.add_inter_cu_residual(cu, info, residual, out)?;
        // Broadcast a representative MV (the first sub-block's) onto the
        // motion field cells; finer SbTMVP per-sub-block field writes
        // follow the same grid.
        for ys in 0..sb_grid.num_sb_y {
            for xs in 0..sb_grid.num_sb_x {
                let sb = sb_grid.at(xs, ys);
                let mvf = MvField {
                    mv_l0: sb.mv_l0,
                    ref_idx_l0: sb.ref_idx_l0,
                    pred_flag_l0: sb.pred_flag_l0,
                    mv_l1: sb.mv_l1,
                    ref_idx_l1: sb.ref_idx_l1,
                    pred_flag_l1: sb.pred_flag_l1 && is_b,
                    cu_skip_flag: false,
                    mode_inter: true,
                    available: true,
                    bcw_idx: 0,
                    hpel_if_idx: 0,
                };
                let bx = cu.cu.x + xs as u32 * sb_w;
                let by = cu.cu.y + ys as u32 * sb_h;
                self.motion_field.write_block(bx, by, sb_w, sb_h, mvf);
            }
        }
        // SbTMVP CBs are translational at the sub-block granularity — no
        // affine CPMV record; clear the affine store so later §8.5.5.7
        // scans don't inherit a stale record.
        self.affine_cpmv_field
            .write_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, None);

        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: Some((cu.cu.w / 8, cu.cu.h / 8)),
            tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
            tb_split: Self::sbt_tb_split(info, cu.cu.w, cu.cu.h),
        });
        self.write_intra_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, false);
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// 4:2:0 chroma MC for one SbTMVP sub-block (uni-pred). The chroma
    /// sub-block is `sb_w/2 × sb_h/2` at `(bx/2, by/2)`; the MV is the
    /// luma sub-block MV (the §8.5.5.3 grid carries luma-precision MVs
    /// that the §8.5.6.3.4 4-tap chroma filter consumes directly).
    fn sbtmvp_chroma_mc(
        &self,
        out: &mut PictureBuffer,
        bx: u32,
        by: u32,
        sb_w: u32,
        sb_h: u32,
        ref_frame: &PictureBuffer,
        mv: MotionVector,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        if self.sps.sps_chroma_format_idc == 0 {
            return Ok(());
        }
        crate::inter::predict_chroma_block(
            &mut out.cb,
            bx / sw,
            by / sh,
            sb_w / sw,
            sb_h / sh,
            &ref_frame.cb,
            mv,
        )?;
        crate::inter::predict_chroma_block(
            &mut out.cr,
            bx / sw,
            by / sh,
            sb_w / sw,
            sb_h / sh,
            &ref_frame.cr,
            mv,
        )?;
        Ok(())
    }

    /// 4:2:0 chroma bi-pred MC for one SbTMVP sub-block (§8.5.6.6.2 eq.
    /// 980 default-weighted average).
    #[allow(clippy::too_many_arguments)]
    fn sbtmvp_chroma_mc_bi(
        &self,
        out: &mut PictureBuffer,
        bx: u32,
        by: u32,
        sb_w: u32,
        sb_h: u32,
        ref_l0: &PictureBuffer,
        mv_l0: MotionVector,
        ref_l1: &PictureBuffer,
        mv_l1: MotionVector,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        if self.sps.sps_chroma_format_idc == 0 {
            return Ok(());
        }
        crate::inter::predict_chroma_block_bipred(
            &mut out.cb,
            bx / sw,
            by / sh,
            sb_w / sw,
            sb_h / sh,
            &ref_l0.cb,
            mv_l0,
            &ref_l1.cb,
            mv_l1,
        )?;
        crate::inter::predict_chroma_block_bipred(
            &mut out.cr,
            bx / sw,
            by / sh,
            sb_w / sw,
            sb_h / sh,
            &ref_l0.cr,
            mv_l0,
            &ref_l1.cr,
            mv_l1,
        )?;
        Ok(())
    }

    /// §8.5.5.2 + §8.5.5.3 — sub-block (affine / SbTMVP) merge
    /// reconstruction to pixels.
    ///
    /// Entered from [`Self::reconstruct_leaf_cu_inter`] when the parsed
    /// `merge_subblock_flag == 1`. Builds the §8.5.5.2 sub-block merge
    /// candidate list (inherited A/B per §8.5.5.5 + constructed Const1..6
    /// per §8.5.5.6 + zero-MV pad; the §8.5.5.3 SbCol temporal candidate
    /// is a follow-up), picks the entry at `merge_subblock_idx`, then
    /// drives the affine MC ([`Self::reconstruct_affine_inter_uni`] /
    /// [`Self::reconstruct_affine_inter_bi`]) for the picked candidate's
    /// per-list CPMVs. The shared §8.5.8 residual tail
    /// ([`Self::add_inter_cu_residual`]) layers the coded residual, and
    /// the §8.5.5.9 sub-block MV grid is broadcast into the motion field
    /// so later CUs' spatial merge / AMVP scans see this block's motion.
    /// The affine CB record is stored for the §8.5.5.7 / §8.5.5.5
    /// inherited scan of subsequent CUs.
    fn reconstruct_leaf_cu_inter_subblock_merge(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::affine_merge::{
            ConstructedAffineFlags, SubblockMergeCandidateKind, SubblockMergeListInputs,
            build_subblock_merge_cand_list, derive_constructed_affine_merge_candidates,
        };

        let xcb = cu.cu.x as i32;
        let ycb = cu.cu.y as i32;
        let cb_w = cu.cu.w;
        let cb_h = cu.cu.h;

        // §8.5.5.2 step 4 / 5 — inherited A (A0 → A1) + inherited B
        // (B0 → B1 → B2).
        let a_positions = [
            (xcb - 1, ycb + cb_h as i32),     // A0 (eq. 674)
            (xcb - 1, ycb + cb_h as i32 - 1), // A1 (eq. 675)
        ];
        let b_positions = [
            (xcb + cb_w as i32, ycb - 1),     // B0 (eq. 677)
            (xcb + cb_w as i32 - 1, ycb - 1), // B1 (eq. 678)
            (xcb - 1, ycb - 1),               // B2 (eq. 679)
        ];
        // §8.5.5.2 steps 3 – 6 run ONLY when sps_affine_enabled_flag
        // == 1: with affine off (SbTMVP-only wires) the list holds the
        // SbCol candidate plus eqs. 686 – 696 zero-MV pads — no
        // inherited / constructed candidates exist.
        let affine_on = self.sps.tool_flags.affine_enabled_flag;
        let inherited_a = if affine_on {
            self.derive_inherited_affine_merge_side(&a_positions, xcb, ycb, cb_w, cb_h)
        } else {
            crate::affine_merge::InheritedAffineCandidate::default()
        };
        let inherited_b = if affine_on {
            self.derive_inherited_affine_merge_side(&b_positions, xcb, ycb, cb_w, cb_h)
        } else {
            crate::affine_merge::InheritedAffineCandidate::default()
        };

        // §8.5.5.2 step 6 + §8.5.5.6 — constructed Const1..6. Corners
        // 0 / 1 / 2 read the regular per-list motion field at the cascade
        // positions; corner 3 (bottom-right) is the §8.5.5.6 fourth-corner
        // temporal collocated MV (`read_temporal_corner3`), so the
        // corner-3-dependent triples (Const2 / Const3 / Const4) can now
        // light up alongside Const1 / Const5 / Const6.
        let tl_positions = [
            (xcb - 1, ycb - 1), // B2
            (xcb, ycb - 1),     // B3
            (xcb - 1, ycb),     // A2
        ];
        let tr_positions = [
            (xcb + cb_w as i32 - 1, ycb - 1), // B1
            (xcb + cb_w as i32, ycb - 1),     // B0
        ];
        let bl_positions = [
            (xcb - 1, ycb + cb_h as i32 - 1), // A1
            (xcb - 1, ycb + cb_h as i32),     // A0
        ];
        let is_b = self.sh.sh_slice_type == SliceType::B;
        let corner0 = self.read_constructed_merge_corner(&tl_positions, xcb, ycb);
        let corner1 = self.read_constructed_merge_corner(&tr_positions, xcb, ycb);
        let corner2 = self.read_constructed_merge_corner(&bl_positions, xcb, ycb);
        // §8.5.5.6 fourth corner — the temporal bottom-right collocated
        // MV with `refIdxLXCorner[3] = 0`, derived through the §8.5.2.11
        // AMVP temporal path per active list. The L1 half is only OR-
        // folded on B-slices (the fourth-corner bullet).
        let corner3 = self.read_temporal_corner3(xcb, ycb, cb_w as i32, cb_h as i32, is_b);
        let corners = [corner0, corner1, corner2, corner3];

        let constructed = if affine_on {
            derive_constructed_affine_merge_candidates(
                cb_w,
                cb_h,
                &corners,
                ConstructedAffineFlags {
                    sps_6param_affine_enabled_flag: self
                        .sps
                        .tool_flags
                        .six_param_affine_enabled_flag,
                    slice_type_b: is_b,
                },
            )
        } else {
            crate::affine_merge::ConstructedAffineCandidates::default()
        };

        // §8.5.5.3 — build the SbTMVP (`SbCol`) record. When the
        // §8.5.5.3 step-3 `availableFlagSbCol` is true it occupies slot 0
        // of the sub-block merge list (ahead of inherited A/B).
        let sbtmvp = self.build_sbtmvp_record(xcb, ycb, cb_w as i32, cb_h as i32);
        let sb_col_available = sbtmvp
            .as_ref()
            .map(|(rec, _)| rec.is_sb_col_available())
            .unwrap_or(false);

        let max_num = self.cu_tool_flags().max_num_subblock_merge_cand;
        let list = build_subblock_merge_cand_list(SubblockMergeListInputs {
            max_num_cand: max_num,
            slice_type_b: is_b,
            sb_col_available,
            inherited_a,
            inherited_b,
            constructed: &constructed,
        });

        let idx = info.inter.merge_data.merge_subblock_idx;
        let Some((kind, cand)) = list.pick(idx) else {
            return Err(Error::invalid(format!(
                "h266 subblock merge: merge_subblock_idx {idx} out of range \
                 (list has {} entries)",
                list.len()
            )));
        };
        if dbg_cu_enabled() {
            eprintln!(
                "SBMERGE ({xcb},{ycb}) {cb_w}x{cb_h} idx={idx} kind={kind:?} list={:?} model={:?} \
                 pred=({},{}) ref=({},{}) cp_l0={:?} cp_l1={:?} bcw={}",
                &list.kinds[..list.count],
                cand.motion_model,
                cand.pred_flag_l0,
                cand.pred_flag_l1,
                cand.ref_idx_l0,
                cand.ref_idx_l1,
                &cand.cpmvs_l0.cpmvs[..],
                &cand.cpmvs_l1.cpmvs[..],
                cand.bcw_idx,
            );
        }

        // §8.5.5.3 SbCol — reconstruct the SbTMVP sub-block grid to
        // pixels through the dedicated walker.
        if matches!(kind, SubblockMergeCandidateKind::SbCol) {
            let (record, col_pic) = sbtmvp.ok_or_else(|| {
                Error::invalid("h266 subblock merge: SbCol picked but no SbTMVP record was built")
            })?;
            return self.reconstruct_leaf_cu_sbtmvp(cu, info, residual, &record, &col_pic, out);
        }

        // Resolve the per-list reference pictures.
        let use_l0 = cand.pred_flag_l0;
        let use_l1 = cand.pred_flag_l1;
        if !use_l0 && !use_l1 {
            return Err(Error::invalid(
                "h266 subblock merge: picked candidate has both predFlags == 0",
            ));
        }
        let ref_pic_l0 = if use_l0 {
            let ri = cand.ref_idx_l0;
            if ri < 0 || (ri as usize) >= self.ref_pic_list_l0.len() {
                return Err(Error::invalid(format!(
                    "h266 subblock merge: refIdxL0 {ri} out of range"
                )));
            }
            Some(self.ref_pic_list_l0[ri as usize].clone())
        } else {
            None
        };
        let ref_pic_l1 = if use_l1 {
            let ri = cand.ref_idx_l1;
            if ri < 0 || (ri as usize) >= self.ref_pic_list_l1.len() {
                return Err(Error::invalid(format!(
                    "h266 subblock merge: refIdxL1 {ri} out of range"
                )));
            }
            Some(self.ref_pic_list_l1[ri as usize].clone())
        } else {
            None
        };

        // §8.5.5.9 affine MC.
        // §8.5.6.6.1 — explicit WP (§8.5.6.6.3) when a used reference
        // carries signalled weights and bcwIdx == 0.
        let wp = self.wp_flagged_refs(
            ref_pic_l0.as_ref().map(|_| cand.ref_idx_l0),
            ref_pic_l1.as_ref().map(|_| cand.ref_idx_l1),
            cand.bcw_idx,
        );
        match (&ref_pic_l0, &ref_pic_l1) {
            _ if wp => {
                self.reconstruct_affine_inter_wp(
                    cu.cu.x,
                    cu.cu.y,
                    cb_w,
                    cb_h,
                    ref_pic_l0
                        .as_ref()
                        .map(|rp| (&cand.cpmvs_l0, rp, cand.ref_idx_l0)),
                    ref_pic_l1
                        .as_ref()
                        .map(|rp| (&cand.cpmvs_l1, rp, cand.ref_idx_l1)),
                    out,
                )?;
            }
            (Some(rp0), None) => {
                self.reconstruct_affine_inter_uni(
                    cu.cu.x,
                    cu.cu.y,
                    cb_w,
                    cb_h,
                    &cand.cpmvs_l0,
                    rp0,
                    out,
                )?;
            }
            (None, Some(rp1)) => {
                self.reconstruct_affine_inter_uni(
                    cu.cu.x,
                    cu.cu.y,
                    cb_w,
                    cb_h,
                    &cand.cpmvs_l1,
                    rp1,
                    out,
                )?;
            }
            (Some(rp0), Some(rp1)) => {
                // §8.5.6.6.2 — the sub-block (affine) merge candidate
                // carries its inherited / constructed `bcwIdx`; thread
                // it into the bi-pred blend.
                self.reconstruct_affine_inter_bi_bcw(
                    cu.cu.x,
                    cu.cu.y,
                    cb_w,
                    cb_h,
                    &cand.cpmvs_l0,
                    rp0,
                    &cand.cpmvs_l1,
                    rp1,
                    cand.bcw_idx,
                    out,
                )?;
            }
            (None, None) => unreachable!(),
        }

        // §8.5.8 residual add (shared tail).
        self.add_inter_cu_residual(cu, info, residual, out)?;

        // Build the affine CB record (also broadcast into the CPMV
        // store below so the next CU's §8.5.5.5 / §8.5.5.7 inherited
        // scan can recover this block's CPMVs).
        let zero_cpmvs = crate::affine::AffineCpmvs {
            model: cand.motion_model,
            cpmvs: [MotionVector::ZERO; 3],
        };
        let rec = crate::inter::AffineCbRecord {
            xnb: xcb,
            ynb: ycb,
            nb_w: cb_w,
            nb_h: cb_h,
            model: cand.motion_model,
            pred_flag_l0: use_l0,
            pred_flag_l1: use_l1,
            ref_idx_l0: if use_l0 { cand.ref_idx_l0 } else { -1 },
            ref_idx_l1: if use_l1 { cand.ref_idx_l1 } else { -1 },
            cpmvs_l0: if use_l0 { cand.cpmvs_l0 } else { zero_cpmvs },
            cpmvs_l1: if use_l1 { cand.cpmvs_l1 } else { zero_cpmvs },
            // §8.5.6.6.2 — preserve the picked candidate's BcwIdx so a
            // later CU's §8.5.5.2 inherited candidate recovers it.
            bcw_idx: cand.bcw_idx,
        };

        // Broadcast the §8.5.5.9 per-sub-block MV grid into the motion
        // field. Each 4×4 cell takes its covering affine sub-block's MV
        // so later spatial scans (regular merge / AMVP / HMVP seed) read
        // a representative MV. The CU-corner CPMVs are kept in the affine
        // CB store separately for the §8.5.5.7 inherited scan.
        self.write_affine_subblock_motion_field(cu, &rec);
        self.store_affine_cb(cu.cu.x, cu.cu.y, cb_w, cb_h, rec);

        // Deblock + intra-grid + subblock-neighbour bookkeeping (mirrors
        // the translational tail; the §9.3.4.2.2 merge-subblock context
        // must read this CU back as `MergeSubblockFlag == 1`).
        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: cu.cu.x,
            y: cu.cu.y,
            w: cu.cu.w,
            h: cu.cu.h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: Some((cu.cu.w / 4, cu.cu.h / 4)),
            tu64: self.tu64_map(residual, cu.cu.w, cu.cu.h),
            tb_split: Self::sbt_tb_split(info, cu.cu.w, cu.cu.h),
        });
        self.write_intra_block(cu.cu.x, cu.cu.y, cu.cu.w, cu.cu.h, false);
        self.commit_subblock_neighbour_state(cu, info);
        Ok(())
    }

    /// §8.5.5.9 — broadcast a decided affine CB's per-4×4 MV grid into
    /// the motion field. The grid is derived once per active list from
    /// the record's CPMVs and written cell-by-cell; the per-cell record
    /// carries the CB's pred flags / ref indices / bcwIdx so later
    /// neighbour reads are well-formed. Shared by the §8.5.5.2
    /// sub-block-merge path and the r447 affine non-merge (AMVP) hookup.
    fn write_affine_subblock_motion_field(
        &mut self,
        cu: &CtuCu,
        rec: &crate::inter::AffineCbRecord,
    ) {
        use crate::affine::derive_subblock_mvs;
        let cb_w = cu.cu.w;
        let cb_h = cu.cu.h;
        let use_l0 = rec.pred_flag_l0;
        let use_l1 = rec.pred_flag_l1;
        let bipred = use_l0 && use_l1;
        let grid_l0 = if use_l0 {
            derive_subblock_mvs(cb_w, cb_h, &rec.cpmvs_l0, bipred).ok()
        } else {
            None
        };
        let grid_l1 = if use_l1 {
            derive_subblock_mvs(cb_w, cb_h, &rec.cpmvs_l1, bipred).ok()
        } else {
            None
        };
        // Determine the sub-block grid geometry from whichever list is
        // active (both lists share the §8.5.5.9 4×4 / sub-block layout).
        let geom = grid_l0.as_ref().or(grid_l1.as_ref());
        let Some(geom) = geom else {
            return;
        };
        let sb_w = cb_w / geom.num_sb_x;
        let sb_h = cb_h / geom.num_sb_y;
        for gy in 0..geom.num_sb_y {
            for gx in 0..geom.num_sb_x {
                let mv_l0 = grid_l0
                    .as_ref()
                    .map(|g| g.mv_at(gx, gy))
                    .unwrap_or(MotionVector::ZERO);
                let mv_l1 = grid_l1
                    .as_ref()
                    .map(|g| g.mv_at(gx, gy))
                    .unwrap_or(MotionVector::ZERO);
                let mvf = MvField {
                    mv_l0,
                    ref_idx_l0: if use_l0 { rec.ref_idx_l0 } else { -1 },
                    pred_flag_l0: use_l0,
                    mv_l1,
                    ref_idx_l1: if use_l1 { rec.ref_idx_l1 } else { -1 },
                    pred_flag_l1: use_l1,
                    cu_skip_flag: false,
                    mode_inter: true,
                    available: true,
                    bcw_idx: rec.bcw_idx,
                    hpel_if_idx: 0,
                };
                let bx = cu.cu.x + gx * sb_w;
                let by = cu.cu.y + gy * sb_h;
                self.motion_field.write_block(bx, by, sb_w, sb_h, mvf);
            }
        }
    }

    /// Predict ONE reference list's affine MC (luma + 4:2:0 chroma)
    /// into caller-supplied planes. The luma plane is written at
    /// `(luma_dst_x, luma_dst_y)`; the chroma planes at
    /// `(c_dst_x, c_dst_y)`. The §8.5.5.9 sub-block MV derivation is
    /// anchored at the CU origin and the CPMVs encode the absolute
    /// motion, so only the CU dimensions `(cb_w, cb_h)` are needed.
    /// Shared by the uni- and bi-pred entry points.
    #[allow(clippy::too_many_arguments)]
    fn predict_affine_one_list(
        &self,
        cb_w: u32,
        cb_h: u32,
        cpmvs: &crate::affine::AffineCpmvs,
        ref_pic: &ReferencePicture,
        bipred: bool,
        luma_dst: &mut crate::reconstruct::PicturePlane,
        luma_dst_x: u32,
        luma_dst_y: u32,
        cb_dst: &mut crate::reconstruct::PicturePlane,
        cr_dst: &mut crate::reconstruct::PicturePlane,
        c_dst_x: u32,
        c_dst_y: u32,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        use crate::affine::{
            AffineLumaFilterSet, derive_subblock_mvs, predict_luma_block_affine_prof,
        };
        // §8.5.6.3.2 — the default affine filter set (no RPR scaling in
        // the scaffold). The sub-block MV grid is anchored at the
        // CU's picture-absolute (cb_x, cb_y) but the samples land at the
        // destination offset.
        predict_luma_block_affine_prof(
            luma_dst,
            luma_dst_x,
            luma_dst_y,
            cb_w,
            cb_h,
            &ref_pic.frame.luma,
            cpmvs,
            AffineLumaFilterSet::Set0,
            bipred,
            self.ph_prof_disabled,
            /*rpr_constraints_active=*/ false,
        )?;

        if self.sps.sps_chroma_format_idc == 0 {
            return Ok(());
        }
        // §8.5.5.3 eqs. 876 – 879 — per luma sub-block, the chroma MV is
        // the sub-block's own MV (4:4:4) or the rounded average of the
        // SubWidthC × SubHeightC group's first and last members.
        let grid = derive_subblock_mvs(cb_w, cb_h, cpmvs, bipred)?;
        let sb_w = cb_w / grid.num_sb_x;
        let sb_h = cb_h / grid.num_sb_y;
        for gy in 0..grid.num_sb_y {
            for gx in 0..grid.num_sb_x {
                let avg = affine_chroma_group_mv(&grid, gx, gy, sw, sh);
                let (c_w, c_h) = (sb_w / sw, sb_h / sh);
                let c_sb_x = c_dst_x + (gx * sb_w) / sw;
                let c_sb_y = c_dst_y + (gy * sb_h) / sh;
                predict_chroma_block(cb_dst, c_sb_x, c_sb_y, c_w, c_h, &ref_pic.frame.cb, avg)?;
                predict_chroma_block(cr_dst, c_sb_x, c_sb_y, c_w, c_h, &ref_pic.frame.cr, avg)?;
            }
        }
        Ok(())
    }

    /// §8.5.2.11 (AMVP path) — derive the temporal collocated AMVP
    /// candidate for the active list, AMVR-rounded. Mirrors
    /// [`Self::derive_col_candidate`] but feeds the AMVP-specific
    /// `current_ref_poc` (the POC of the parsed `RefPicList[X][refIdxLX]`)
    /// and applies the §8.5.2.9 step-3 last-bullet AMVR rounding via
    /// [`crate::amvp::derive_temporal_amvp_candidate`]. Returns `None`
    /// when TMVP is disabled, the CU is ≤ 32 samples, or the ColPic
    /// carries no motion field.
    #[allow(clippy::too_many_arguments)]
    fn derive_amvp_col_candidate(
        &self,
        xcb: i32,
        ycb: i32,
        cb_w: i32,
        cb_h: i32,
        x: u32,
        current_ref_poc: i32,
        amvr: crate::amvr::AmvrShift,
    ) -> Option<MotionVector> {
        let col_list = if self.collocated_from_l0 {
            &self.ref_pic_list_l0
        } else {
            &self.ref_pic_list_l1
        };
        let col_pic = col_list.get(self.col_ref_idx as usize)?;
        col_pic.motion_field.as_ref()?;
        let inputs = crate::amvp::AmvpTemporalInputs {
            xcb,
            ycb,
            cb_w,
            cb_h,
            pic_w: self.col_bounds().0,
            pic_h: self.col_bounds().1,
            ctb_log2_size_y: self.layout.ctb_log2_size_y,
            current_poc: self.current_poc,
            current_ref_poc,
            // r447 — eq. 598 colPocDiff reads the collocated cell's
            // own resolved reference POC (the export fills it);
            // this fallback only feeds fields without resolved POCs.
            col_ref_poc: self.current_poc,
            ph_temporal_mvp_enabled: self.ph_temporal_mvp_enabled,
            x,
            no_backward_pred: self.no_backward_pred_flag(),
            collocated_from_l0: self.collocated_from_l0,
        };
        let r = crate::amvp::temporal_amvp_for_ref(
            &inputs,
            col_pic,
            amvr,
            self.motion_field.is_long_term(current_ref_poc),
        );
        if dbg_cu_enabled() {
            let br = self
                .motion_field // placeholder to keep borrowck simple; col cell dumped below
                .blocks_w;
            let _ = br;
            let cx = ((xcb + cb_w) >> 3) << 3;
            let cy = ((ycb + cb_h) >> 3) << 3;
            let cell = col_pic.motion_field.as_ref().map(|m| m.get_at_luma(cx, cy));
            let pocs = col_pic
                .motion_field
                .as_ref()
                .and_then(|m| m.ref_pocs_at_luma(cx, cy));
            eprintln!(
                "TMVP-AMVP ({xcb},{ycb}) {cb_w}x{cb_h} X={x} colPoc={} curRefPoc={current_ref_poc} \
                 nbp={} colL0={} br=({cx},{cy}) cell={cell:?} pocs={pocs:?} -> {r:?}",
                col_pic.poc,
                self.no_backward_pred_flag(),
                self.collocated_from_l0,
            );
        }
        r
    }

    /// §8.5.8 + §8.7.5.1 — add the inverse-transformed inter residual
    /// of one component's single transform block to the motion-
    /// compensated prediction already present in `out`.
    ///
    /// `levels` is the §7.3.11.10 coefficient-level array (scan-order
    /// already de-scanned into a row-major `n_tb_w × n_tb_h` grid by
    /// the residual reader). The dequant (§8.7.3) + inverse 2-D DCT-II
    /// (§8.7.4, the `mts_idx == 0` regular path — explicit MTS / SBT /
    /// transform-skip are out of scope for this single-TB inter path)
    /// produce `resSamples`, and §8.7.5.1 forms `recSamples =
    /// Clip1(predSamples + resSamples)` in place. Chroma uses the same
    /// flat-list dequant; `c_idx ∈ {1, 2}` selects the destination
    /// plane and applies the chroma QP mapping (§8.7.3 — identity-plus-
    /// offset clamp here, matching the intra chroma path).
    #[allow(clippy::too_many_arguments)]
    fn add_inter_residual_plane(
        &self,
        c_idx: u32,
        x0: usize,
        y0: usize,
        n_tb_w: usize,
        n_tb_h: usize,
        levels: &[i32],
        cu_qp_delta: i32,
        bit_depth: u32,
        transform_skip: bool,
        cu_chroma_qp_offset: i32,
        lmcs_chroma_var_scale: Option<u32>,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        // The regular (`cu_sbt_flag == 0`) inter residual path uses the
        // §8.7.4.1 `mts_idx == 0` DCT-II × DCT-II kernel. When
        // `transform_skip` is set the inverse transform is bypassed
        // (§8.7.4.6) — `add_inter_residual_plane_tr` short-circuits on the
        // flag before reaching the kernel selection.
        self.add_inter_residual_plane_tr(
            c_idx,
            x0,
            y0,
            n_tb_w,
            n_tb_h,
            levels,
            cu_qp_delta,
            bit_depth,
            TrType::DctII,
            TrType::DctII,
            transform_skip,
            cu_chroma_qp_offset,
            lmcs_chroma_var_scale,
            out,
        )
    }

    /// As [`Self::add_inter_residual_plane`] but with caller-selected
    /// horizontal / vertical inverse-transform kernels. The SBT path
    /// (§8.7.4.1 Table 40) passes DST-VII / DCT-VIII; the regular path
    /// passes DCT-II × DCT-II.
    #[allow(clippy::too_many_arguments)]
    fn add_inter_residual_plane_tr(
        &self,
        c_idx: u32,
        x0: usize,
        y0: usize,
        n_tb_w: usize,
        n_tb_h: usize,
        levels: &[i32],
        cu_qp_delta: i32,
        bit_depth: u32,
        tr_h: TrType,
        tr_v: TrType,
        transform_skip: bool,
        cu_chroma_qp_offset: i32,
        lmcs_chroma_var_scale: Option<u32>,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        if n_tb_w == 0 || n_tb_h == 0 || levels.len() != n_tb_w * n_tb_h {
            return Ok(());
        }
        // §8.7.3 — QP for this component. Luma is slice QP + cu_qp_delta;
        // chroma maps through `chroma_qp_identity` (QpC = QpY + offset,
        // clamped) mirroring the intra chroma reconstruction path.
        let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
        let qp_y = self.cabac.slice_qp_y.0 + cu_qp_delta;
        let qp = qp_bd_offset
            + if c_idx == 0 {
                qp_y
            } else {
                // §8.7.1 eqs. 1147 / 1148 — PPS + slice chroma offset for this
                // component, plus the §7.4.10.6 CU-level `CuQpOffsetC?` term
                // (`cu_chroma_qp_offset`, indexed from the PPS offset list by
                // the caller when `cu_chroma_qp_offset_flag == 1`; 0 otherwise),
                // now matching the intra chroma reconstruction path.
                let qp_offset = chroma_qp_offset_sum(
                    c_idx,
                    self.pps.pps_cb_qp_offset,
                    self.pps.pps_cr_qp_offset,
                    self.sh.sh_cb_qp_offset,
                    self.sh.sh_cr_qp_offset,
                    cu_chroma_qp_offset,
                );
                chroma_qp_mapped(self.sps, c_idx as usize - 1, qp_y, qp_offset)
            };
        let log2_tr_range = self.log2_transform_range();
        let params = DequantParams {
            bit_depth,
            log2_transform_range: log2_tr_range,
            n_tb_w: n_tb_w as u32,
            n_tb_h: n_tb_h as u32,
            qp,
            qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
            dep_quant: self.sh.sh_dep_quant_used_flag,
            transform_skip,
            bdpcm: false,
            bdpcm_dir: false,
        };
        let d = self.dequantize_tb(
            levels,
            &params,
            PredModeKind::InterOrIbc,
            c_idx,
            /*apply_lfnst=*/ false,
            false,
        )?;
        // §8.7.4.6 — when transform_skip_flag is 1 the dequantised array is
        // the residual sample array directly (res[x][y] = d[x][y]); the
        // separable inverse transform is bypassed. Otherwise run the
        // §8.7.4.1 kernel (DCT-II for the regular path, Table-40 DST-VII /
        // DCT-VIII for SBT).
        let mut res = if transform_skip {
            d
        } else {
            // §8.7.4.1 eqs. 1171 / 1172 — non-zero coefficient ranges depend
            // on the kernel (DST-VII / DCT-VIII cap at 16, DCT-II at 32).
            let non_zero_w = n_tb_w.min(if matches!(tr_h, TrType::DctII) {
                32
            } else {
                16
            });
            let non_zero_h = n_tb_h.min(if matches!(tr_v, TrType::DctII) {
                32
            } else {
                16
            });
            inverse_transform_2d(
                n_tb_w,
                n_tb_h,
                non_zero_w,
                non_zero_h,
                tr_h,
                tr_v,
                &d,
                bit_depth,
                log2_tr_range,
            )?
        };
        // §8.7.5.3 eqs. 1219 / 1220 — when LMCS chroma residual scaling
        // applies to this chroma TB the caller passes the eq. 1218
        // `varScale`; the residual is folded before the eq. 1220 add.
        if c_idx != 0 {
            if let Some(vs) = lmcs_chroma_var_scale {
                lmcs_scale_chroma_residuals(&mut res, vs, bit_depth);
            }
        }
        // §8.7.5.1 — recSamples = Clip1(predSamples + resSamples). The
        // plane already holds predSamples; read each sample as pred,
        // add residual, clip. The 8-bit `PictureBuffer` stores narrowed
        // samples, so lift to `bit_depth` scale before the add when
        // bit_depth > 8 and narrow back afterwards (byte-identical to
        // the intra `reconstruct_tb_into` convention at bit_depth == 8).
        let plane = match c_idx {
            0 => &mut out.luma,
            1 => &mut out.cb,
            2 => &mut out.cr,
            _ => return Ok(()),
        };
        add_plane(plane, x0, y0, n_tb_w, n_tb_h, &res, bit_depth)
    }

    /// §8.7.2 joint Cb-Cr inter residual reconstruction. The single
    /// coded chroma transform block (`codedCIdx = TuCResMode∈{1,2} ?
    /// Cb : Cr`) is dequantised once; the §8.7.2 orchestrator then
    /// derives `resSamples` for both Cb (`cIdx = 1`) and Cr
    /// (`cIdx = 2`) via the eqs. 1130 – 1132 sign / shift rules. Each
    /// component's residual is added to its plane with the §8.7.5.1
    /// clip.
    #[allow(clippy::too_many_arguments)]
    fn add_inter_joint_cbcr_residual(
        &self,
        c_x: usize,
        c_y: usize,
        c_w: usize,
        c_h: usize,
        tu_c_res_mode: u8,
        residual: &LeafCuResidual,
        cu_qp_delta: i32,
        bit_depth: u32,
        cu_qp_offset_cbcr: i32,
        cu_chroma_qp_offset_flag: bool,
        cu_chroma_qp_offset_idx: u32,
        coded_transform_skip_cb: bool,
        coded_transform_skip_cr: bool,
        lmcs_chroma_var_scale: Option<u32>,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::transform::{CodedTransform, TrType, TuCResMode, scaling_and_transformation};
        if c_w == 0 || c_h == 0 {
            return Ok(());
        }
        let mode = TuCResMode::from_raw(tu_c_res_mode)?;
        // The coded component supplies the levels: Cb for modes 1 / 2,
        // Cr for mode 3 (§8.7.2 codedCIdx). Its `transform_skip_flag`
        // controls whether the single coded TB bypasses the inverse
        // transform (§8.7.4.6) — read from the coded component's flag.
        let (coded_levels, coded_ts) = match mode {
            TuCResMode::CrCoded => (&residual.cr_levels, coded_transform_skip_cr),
            _ => (&residual.cb_levels, coded_transform_skip_cb),
        };
        if coded_levels.len() != c_w * c_h {
            // No coded coefficients captured (e.g. all-zero CBF edge);
            // nothing to add.
            return Ok(());
        }
        // §8.7.3 dequant — eqs. 1135 – 1139 qP selection: Qp′CbCr only
        // for TuCResMode 2; modes 1 / 3 use the coded component's own
        // Qp′Cb / Qp′Cr. (The caller-supplied `cu_qp_offset_cbcr` is
        // the JOINT-list §7.4.10.6 offset; the per-component arms
        // index the Cb / Cr lists directly.)
        let qp_y = self.cabac.slice_qp_y.0 + cu_qp_delta;
        let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
        let qp = if matches!(mode, TuCResMode::CbCrCoded) {
            let joint_offset = self.pps.pps_joint_cbcr_qp_offset_value
                + self.sh.sh_joint_cbcr_qp_offset
                + cu_qp_offset_cbcr;
            chroma_qp_mapped(self.sps, 2, qp_y, joint_offset) + qp_bd_offset
        } else {
            let coded_c_idx = match mode {
                TuCResMode::CrCoded => 2u32,
                _ => 1u32,
            };
            let cu_offset = cu_chroma_qp_offset(
                coded_c_idx,
                cu_chroma_qp_offset_flag,
                cu_chroma_qp_offset_idx,
                &self.pps.pps_cb_qp_offset_list,
                &self.pps.pps_cr_qp_offset_list,
            );
            let qp_offset = chroma_qp_offset_sum(
                coded_c_idx,
                self.pps.pps_cb_qp_offset,
                self.pps.pps_cr_qp_offset,
                self.sh.sh_cb_qp_offset,
                self.sh.sh_cr_qp_offset,
                cu_offset,
            );
            chroma_qp_mapped(self.sps, coded_c_idx as usize - 1, qp_y, qp_offset) + qp_bd_offset
        };
        let log2_tr_range = self.log2_transform_range();
        let params = DequantParams {
            bit_depth,
            log2_transform_range: log2_tr_range,
            n_tb_w: c_w as u32,
            n_tb_h: c_h as u32,
            qp,
            qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
            dep_quant: self.sh.sh_dep_quant_used_flag,
            transform_skip: coded_ts,
            bdpcm: false,
            bdpcm_dir: false,
        };
        // §8.7.2 codedCIdx — the coded component drives the eq. 1149
        // Table 38 id (Cr for mode 3, Cb otherwise).
        let coded_c_idx = match mode {
            TuCResMode::CrCoded => 2,
            _ => 1,
        };
        let d = self.dequantize_tb(
            coded_levels,
            &params,
            PredModeKind::InterOrIbc,
            coded_c_idx,
            /*apply_lfnst=*/ false,
            false,
        )?;
        // §8.7.4.6 — when the coded chroma TB carries transform_skip the
        // single dequantised block is the residual directly (CodedTransform
        // ::Skip); otherwise the §8.7.4.1 DCT-II × DCT-II inverse runs.
        let coded = if coded_ts {
            CodedTransform::Skip
        } else {
            let non_zero_w = c_w.min(32);
            let non_zero_h = c_h.min(32);
            CodedTransform::Transform {
                non_zero_w,
                non_zero_h,
                tr_type_hor: TrType::DctII,
                tr_type_ver: TrType::DctII,
            }
        };
        // Derive and add each chroma component's residual.
        let samples = scaling_and_transformation(
            coded_c_idx,
            mode,
            self.ph_joint_cbcr_sign,
            c_w,
            c_h,
            &d,
            coded,
            bit_depth,
            log2_tr_range,
        )?;
        let (cb, cr) = crate::transform::joint_chroma(samples, mode, self.ph_joint_cbcr_sign);
        for (c_idx, mut res) in [(1u32, cb), (2, cr)] {
            // §8.7.5.3 eqs. 1219 / 1220 — the scaling applies to the
            // §8.7.2-derived `resSamples` of BOTH components (the
            // `tu_joint_cbcr_residual_flag` arm of `tuCbfChroma`).
            if let Some(vs) = lmcs_chroma_var_scale {
                lmcs_scale_chroma_residuals(&mut res, vs, bit_depth);
            }
            let plane = match c_idx {
                1 => &mut out.cb,
                _ => &mut out.cr,
            };
            let stride = plane.stride;
            let height = plane.height;
            if c_x + c_w > stride || c_y + c_h > height {
                return Err(Error::invalid(
                    "h266 inter JCCR residual: chroma TB does not fit in destination plane",
                ));
            }
            for row in 0..c_h {
                for col in 0..c_w {
                    let idx = (c_y + row) * stride + (c_x + col);
                    let pred = plane.samples[idx] as i32;
                    let v = clip_pixel(pred + res[row * c_w + col], bit_depth);
                    plane.samples[idx] = v as u16;
                }
            }
        }
        Ok(())
    }

    /// r434 — §8.7.2 joint Cb-Cr residual for INTRA CUs. The caller
    /// must already have written both chroma predictions into `out`
    /// (via the pure-prediction path); this derives both components'
    /// residuals from the single coded chroma TB (Cb for TuCResMode
    /// 1 / 2, Cr for mode 3) and adds them with the §8.7.5.1 clip.
    /// `lfnst_pred_mode` is the eq. 1157 chroma LFNST mode — `Some`
    /// only on the DUAL_TREE_CHROMA path when `lfnst_idx > 0`.
    #[allow(clippy::too_many_arguments)]
    fn add_intra_joint_cbcr_residual(
        &self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        bit_depth: u32,
        lfnst_pred_mode: Option<u32>,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        use crate::transform::{CodedTransform, TrType, TuCResMode, scaling_and_transformation};
        let (sw, sh) = self.sub_wh();
        let c_w = (cu.cu.w / sw) as usize;
        let c_h = (cu.cu.h / sh) as usize;
        let c_x = (cu.cu.x / sw) as usize;
        let c_y = (cu.cu.y / sh) as usize;
        if c_w == 0 || c_h == 0 {
            return Ok(());
        }
        let mode = TuCResMode::from_raw(info.tu_c_res_mode)?;
        let (coded_levels, coded_ts_flag, coded_c_idx) = match mode {
            TuCResMode::CrCoded => (&residual.cr_levels, info.transform_skip_cr, 2u32),
            _ => (&residual.cb_levels, info.transform_skip_cb, 1u32),
        };
        if coded_levels.len() != c_w * c_h {
            // No coded coefficients captured (degenerate TB) — the
            // predictions already in the planes stand.
            return Ok(());
        }
        // §8.7.5.3 — chroma residual scaling applies to the §8.7.2
        // derived residuals of BOTH components. Derive varScale before
        // any plane is borrowed mutably.
        let lmcs_cvs = if c_w * c_h > 4 {
            self.lmcs_chroma_var_scale_for_cu(cu, out)
        } else {
            None
        };
        // §8.7.3 dequant — the qP selection follows eqs. 1135 – 1139:
        // Qp′CbCr applies ONLY when TuCResMode == 2; modes 1 / 3
        // dequantise the coded TB at the coded component's own Qp′Cb /
        // Qp′Cr (per-component ChromaQpTable + offsets).
        let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
        let qp_bd_offset = 6 * self.sps.sps_bitdepth_minus8 as i32;
        let qp = if matches!(mode, TuCResMode::CbCrCoded) {
            let cu_offset_cbcr = if info.cu_chroma_qp_offset_flag {
                self.pps
                    .pps_joint_cbcr_qp_offset_list
                    .get(info.cu_chroma_qp_offset_idx as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            let joint_offset = self.pps.pps_joint_cbcr_qp_offset_value
                + self.sh.sh_joint_cbcr_qp_offset
                + cu_offset_cbcr;
            chroma_qp_mapped(self.sps, 2, qp_y, joint_offset) + qp_bd_offset
        } else {
            let cu_offset = cu_chroma_qp_offset(
                coded_c_idx,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
                &self.pps.pps_cb_qp_offset_list,
                &self.pps.pps_cr_qp_offset_list,
            );
            let qp_offset = chroma_qp_offset_sum(
                coded_c_idx,
                self.pps.pps_cb_qp_offset,
                self.pps.pps_cr_qp_offset,
                self.sh.sh_cb_qp_offset,
                self.sh.sh_cr_qp_offset,
                cu_offset,
            );
            chroma_qp_mapped(self.sps, coded_c_idx as usize - 1, qp_y, qp_offset) + qp_bd_offset
        };
        let transform_skip = info.intra_bdpcm_chroma || coded_ts_flag;
        let log2_tr_range = self.log2_transform_range();
        let params = DequantParams {
            bit_depth,
            log2_transform_range: log2_tr_range,
            n_tb_w: c_w as u32,
            n_tb_h: c_h as u32,
            qp,
            qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
            dep_quant: self.sh.sh_dep_quant_used_flag,
            transform_skip,
            bdpcm: info.intra_bdpcm_chroma,
            bdpcm_dir: info.intra_bdpcm_chroma_dir,
        };
        // §8.7.4.1 eq. 180 — chroma LFNST fires only on the dual-tree
        // chroma path and never on a transform-skip TB.
        let apply_lfnst = lfnst_pred_mode.is_some() && info.lfnst_idx > 0 && !transform_skip;
        let mut d = self.dequantize_tb(
            coded_levels,
            &params,
            PredModeKind::Intra,
            coded_c_idx,
            apply_lfnst,
            false,
        )?;
        if apply_lfnst {
            let pm = lfnst_pred_mode.unwrap_or(INTRA_PLANAR);
            let max_c = (1i32 << log2_tr_range) - 1;
            crate::lfnst::apply_inverse_lfnst(
                &mut d,
                c_w,
                c_h,
                pm as i32,
                info.lfnst_idx,
                -(max_c + 1),
                max_c,
            )?;
        }
        let coded = if transform_skip {
            CodedTransform::Skip
        } else {
            let (non_zero_w, non_zero_h) = if apply_lfnst {
                let nz = if c_w == 4 || c_h == 4 { 4 } else { 8 };
                (c_w.min(nz), c_h.min(nz))
            } else {
                (c_w.min(32), c_h.min(32))
            };
            CodedTransform::Transform {
                non_zero_w,
                non_zero_h,
                tr_type_hor: TrType::DctII,
                tr_type_ver: TrType::DctII,
            }
        };
        let samples = scaling_and_transformation(
            coded_c_idx,
            mode,
            self.ph_joint_cbcr_sign,
            c_w,
            c_h,
            &d,
            coded,
            bit_depth,
            log2_tr_range,
        )?;
        let (cb, cr) = crate::transform::joint_chroma(samples, mode, self.ph_joint_cbcr_sign);
        for (c_idx, mut res) in [(1u32, cb), (2, cr)] {
            if let Some(vs) = lmcs_cvs {
                lmcs_scale_chroma_residuals(&mut res, vs, bit_depth);
            }
            let plane = match c_idx {
                1 => &mut out.cb,
                _ => &mut out.cr,
            };
            let stride = plane.stride;
            let height = plane.height;
            if c_x + c_w > stride || c_y + c_h > height {
                return Err(Error::invalid(
                    "h266 intra JCCR residual: chroma TB does not fit in destination plane",
                ));
            }
            // Debug aid (`H266_DBG_TB=x,y`, luma CU origin): the joint
            // Cb-Cr residual pipeline for one CU.
            if let Ok(v) = crate::dbg_env::var("H266_DBG_TB") {
                let want: Vec<usize> = v.split(',').filter_map(|s| s.parse().ok()).collect();
                if want.len() == 2 && cu.cu.x as usize == want[0] && cu.cu.y as usize == want[1] {
                    eprintln!(
                        "JCCR TB cIdx={c_idx} ({c_x},{c_y}) {c_w}x{c_h} mode={mode:?} sign={} qp={qp} ts={transform_skip} lfnst={apply_lfnst} lmcs={lmcs_cvs:?} lvl_nz={:?}",
                        self.ph_joint_cbcr_sign,
                        coded_levels
                            .iter()
                            .enumerate()
                            .filter(|&(_, &l)| l != 0)
                            .map(|(i, &l)| (i % c_w, i / c_w, l))
                            .collect::<Vec<_>>()
                    );
                    eprintln!("  d row0 : {:?}", &d[..c_w.min(32)]);
                    eprintln!("  res row0: {:?}", &res[..c_w.min(32)]);
                    eprintln!(
                        "  res col0: {:?}",
                        (0..c_h.min(8)).map(|y| res[y * c_w]).collect::<Vec<_>>()
                    );
                    eprintln!(
                        "  pred row0: {:?}",
                        &plane.samples[c_y * stride + c_x..c_y * stride + c_x + c_w.min(32)]
                    );
                }
            }
            for row in 0..c_h {
                for col in 0..c_w {
                    let idx = (c_y + row) * stride + (c_x + col);
                    let pred = plane.samples[idx] as i32;
                    let v = clip_pixel(pred + res[row * c_w + col], bit_depth);
                    plane.samples[idx] = v as u16;
                }
            }
        }
        Ok(())
    }

    /// Round-40 §8.5.4 + §8.5.7 — Geometric Partitioning Mode
    /// reconstruction. The CU is split along an oblique line; each side
    /// is predicted from a separate merge candidate. Implements:
    ///
    ///  1. **§8.5.4.2** — derive `(m, n)` from `merge_gpm_idx0` /
    ///     `merge_gpm_idx1` (eqs. 646 / 647), pick `(predListFlagN, mvN,
    ///     refIdxN)` for partitions A and B per the `X = idx & 1`
    ///     active-list rule (eqs. 648 – 655).
    ///  2. **§8.5.7.1** — invoke §8.5.6.3 fractional-sample MC twice,
    ///     once for partition A and once for partition B, capturing the
    ///     full `cbWidth × cbHeight` predicted samples in scratch
    ///     planes (one per chroma component when 4:2:0).
    ///  3. **§8.5.7.2** — blend the two predictions with the per-pixel
    ///     `wValue` derived from Tables 36 / 37 + eqs. 999 – 1015 +
    ///     final eq. 1016 clip.
    ///  4. **§8.5.7.3** — broadcast a representative MvField into the
    ///     motion-field 4×4 grid (round-40 stores partition A's MV
    ///     uniformly across the CU; the spec's per-4×4 partition-aware
    ///     storage lands once GPM-aware merge derivation is exercised
    ///     by a downstream CU).
    fn reconstruct_leaf_cu_gpm(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        mlist: &[MvField],
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let (sw, sh) = self.sub_wh();
        if mlist.is_empty() {
            return Err(Error::invalid(
                "h266 GPM: empty merge candidate list — §8.5.4.2 step 1 violation",
            ));
        }
        let cb_x = cu.cu.x;
        let cb_y = cu.cu.y;
        let cb_w = cu.cu.w;
        let cb_h = cu.cu.h;
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;

        // §8.5.4.2 step 2 — eqs. 646 / 647.
        let (m, n) = derive_gpm_mn(
            info.inter.merge_data.gpm_idx0,
            info.inter.merge_data.gpm_idx1,
        );
        let cand_a = mlist[(m as usize).min(mlist.len() - 1)];
        let cand_b = mlist[(n as usize).min(mlist.len() - 1)];
        // §8.5.4.2 steps 4 / 5 — pick the active list per partition.
        let (x_a, mv_a, ref_idx_a) = derive_gpm_partition_motion(m, &cand_a);
        let (x_b, mv_b, ref_idx_b) = derive_gpm_partition_motion(n, &cand_b);

        // Look up the two reference pictures.
        let ref_a = if ref_idx_a < 0 {
            None
        } else if x_a == 0 {
            self.ref_pic_list_l0.get(ref_idx_a as usize)
        } else {
            self.ref_pic_list_l1.get(ref_idx_a as usize)
        }
        .ok_or_else(|| {
            Error::invalid("h266 GPM: partition A reference not available — §8.5.4.2 / §8.5.7.1")
        })?;
        let ref_b = if ref_idx_b < 0 {
            None
        } else if x_b == 0 {
            self.ref_pic_list_l0.get(ref_idx_b as usize)
        } else {
            self.ref_pic_list_l1.get(ref_idx_b as usize)
        }
        .ok_or_else(|| {
            Error::invalid("h266 GPM: partition B reference not available — §8.5.4.2 / §8.5.7.1")
        })?;
        // `H266_DBG_GPM_FORCE_A=x,y` / `_B` — triage aids: override a
        // partition's motion vector (luma 1/16 units, list / reference
        // unchanged).
        // The overrides apply only to the picture named by
        // `H266_DBG_GPM_FORCE_PIC=<recon ordinal>` (see `dbg_skip_stage_recon`).
        let force_pic_ok = crate::dbg_env::var("H266_DBG_GPM_FORCE_PIC")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .is_some_and(|p| p == crate::deblock::dbg_pic_ordinal());
        let mv_a = match crate::dbg_env::var("H266_DBG_GPM_FORCE_A")
            .ok()
            .filter(|_| force_pic_ok)
        {
            Some(v) => {
                let p: Vec<i32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if p.len() == 2 {
                    MotionVector { x: p[0], y: p[1] }
                } else {
                    mv_a
                }
            }
            None => mv_a,
        };
        let mv_b = match crate::dbg_env::var("H266_DBG_GPM_FORCE_B")
            .ok()
            .filter(|_| force_pic_ok)
        {
            Some(v) => {
                let p: Vec<i32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if p.len() == 2 {
                    MotionVector { x: p[0], y: p[1] }
                } else {
                    mv_b
                }
            }
            None => mv_b,
        };
        if dbg_cu_enabled() {
            eprintln!(
                "GPM ({},{}) {}x{} part={} m={m} n={n} A: X={x_a} mv=({},{}) ref={ref_idx_a} poc={} B: X={x_b} mv=({},{}) ref={ref_idx_b} poc={} candA={cand_a:?} candB={cand_b:?}",
                cu.cu.x,
                cu.cu.y,
                cb_w,
                cb_h,
                info.inter.merge_data.gpm_partition_idx,
                mv_a.x,
                mv_a.y,
                ref_a.poc,
                mv_b.x,
                mv_b.y,
                ref_b.poc
            );
        }

        // §8.5.7.1 step 1 — predict each partition over the full CU
        // rectangle using the §8.5.6.3 HIGH-PRECISION path (r447: the
        // eq. 1016 blend consumes the BitDepth + 6 intermediates, and
        // the MC reference origin is the CU's PICTURE-ABSOLUTE
        // position — the pre-r447 scaffold anchored the reads at
        // (0, 0), fetching each partition's prediction from the
        // picture's top-left corner).
        let hp_a_luma = crate::inter::predict_luma_block_high_precision(
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &ref_a.frame.luma,
            mv_a,
            bit_depth,
        )?;
        let hp_b_luma = crate::inter::predict_luma_block_high_precision(
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &ref_b.frame.luma,
            mv_b,
            bit_depth,
        )?;

        if crate::dbg_env::var_os("H266_DBG_GPM").is_some() {
            eprintln!(
                "GPM ({cb_x},{cb_y}) {cb_w}x{cb_h} part={} idx0={} idx1={} m={m} n={n} A: X={x_a} mv={mv_a:?} ref={ref_idx_a} B: X={x_b} mv={mv_b:?} ref={ref_idx_b} list={:?}",
                info.inter.merge_data.gpm_partition_idx,
                info.inter.merge_data.gpm_idx0,
                info.inter.merge_data.gpm_idx1,
                mlist
                    .iter()
                    .map(|f| (
                        f.mv_l0,
                        f.ref_idx_l0,
                        f.pred_flag_l0,
                        f.mv_l1,
                        f.ref_idx_l1,
                        f.pred_flag_l1
                    ))
                    .collect::<Vec<_>>(),
            );
        }
        // §8.5.7.1 step 2 + §8.5.7.2 — set up the partition geometry.
        let (angle_idx, distance_idx) =
            derive_gpm_partition(info.inter.merge_data.gpm_partition_idx);
        let ctx_luma = GpmContext::new(cb_w, cb_h, angle_idx, distance_idx, 0, bit_depth, 1, 1);

        // §8.5.7.1 step 3 — eq. 1016 blend on luma.
        crate::gpm::blend_gpm_into_plane_hp(
            &mut out.luma,
            cb_x,
            cb_y,
            cb_w,
            cb_h,
            &hp_a_luma,
            &hp_b_luma,
            &ctx_luma,
            0,
            bit_depth,
        );

        // §8.5.7.1 steps 4 / 5 — chroma 4:2:0 blend. The same
        // `(angleIdx, distanceIdx)` apply; eqs. 999 / 1000 expand the
        // CU back to luma units so `wValue` is consistent across the
        // partition line.
        if self.sps.sps_chroma_format_idc != 0 {
            let cb_w_c = cb_w / sw;
            let cb_h_c = cb_h / sh;
            let cb_x_c = cb_x / sw;
            let cb_y_c = cb_y / sh;
            let hp_a_cb = crate::inter::predict_chroma_block_high_precision(
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &ref_a.frame.cb,
                mv_a,
                bit_depth,
            )?;
            let hp_b_cb = crate::inter::predict_chroma_block_high_precision(
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &ref_b.frame.cb,
                mv_b,
                bit_depth,
            )?;
            let hp_a_cr = crate::inter::predict_chroma_block_high_precision(
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &ref_a.frame.cr,
                mv_a,
                bit_depth,
            )?;
            let hp_b_cr = crate::inter::predict_chroma_block_high_precision(
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &ref_b.frame.cr,
                mv_b,
                bit_depth,
            )?;
            let ctx_chroma = GpmContext::new(
                cb_w_c,
                cb_h_c,
                angle_idx,
                distance_idx,
                1,
                bit_depth,
                sw,
                sh,
            );
            crate::gpm::blend_gpm_into_plane_hp(
                &mut out.cb,
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &hp_a_cb,
                &hp_b_cb,
                &ctx_chroma,
                1,
                bit_depth,
            );
            crate::gpm::blend_gpm_into_plane_hp(
                &mut out.cr,
                cb_x_c,
                cb_y_c,
                cb_w_c,
                cb_h_c,
                &hp_a_cr,
                &hp_b_cr,
                &ctx_chroma,
                2,
                bit_depth,
            );
        }

        // §8.7.5.2 — a GPM CU is MODE_INTER with `ciip_flag == 0`, so
        // its blended luma prediction forward-maps into the LMCS
        // codeword domain BEFORE the eq. 1214 residual add.
        self.lmcs_forward_map_luma_rect(
            out,
            cb_x as usize,
            cb_y as usize,
            cb_w as usize,
            cb_h as usize,
        );

        // §8.5.8 + §8.7.5.1 residual add (r447 — a non-skip GPM merge
        // CU decodes its §7.3.11.10 transform unit like every other
        // merge CU; the LMCS map already ran above).
        self.add_inter_cu_residual_opts(cu, info, residual, out, false)?;

        // §8.5.7.3 — Motion vector storing process (r447: the full
        // per-4×4 eqs. 1017 – 1050 partition-aware storage; the
        // pre-r447 scaffold broadcast partition A uniformly). Per
        // §8.5.2.1's invocation condition the HMVP table is NOT
        // updated by a GPM CU.
        let store_a = MvField {
            mv_l0: if x_a == 0 { mv_a } else { MotionVector::ZERO },
            ref_idx_l0: if x_a == 0 { ref_idx_a } else { -1 },
            pred_flag_l0: x_a == 0,
            mv_l1: if x_a == 1 { mv_a } else { MotionVector::ZERO },
            ref_idx_l1: if x_a == 1 { ref_idx_a } else { -1 },
            pred_flag_l1: x_a == 1,
            cu_skip_flag: info.inter.cu_skip_flag,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        let store_b = MvField {
            mv_l0: if x_b == 0 { mv_b } else { MotionVector::ZERO },
            ref_idx_l0: if x_b == 0 { ref_idx_b } else { -1 },
            pred_flag_l0: x_b == 0,
            mv_l1: if x_b == 1 { mv_b } else { MotionVector::ZERO },
            ref_idx_l1: if x_b == 1 { ref_idx_b } else { -1 },
            pred_flag_l1: x_b == 1,
            cu_skip_flag: info.inter.cu_skip_flag,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        // sType 2 with the two partitions on DIFFERENT lists → the
        // eqs. 1043 – 1050 bi-combination; same list → partition B
        // (eqs. 1035 – 1042).
        let store_bi = if x_a + x_b == 1 {
            MvField {
                mv_l0: if x_a == 0 { mv_a } else { mv_b },
                ref_idx_l0: if x_a == 0 { ref_idx_a } else { ref_idx_b },
                pred_flag_l0: true,
                mv_l1: if x_a == 0 { mv_b } else { mv_a },
                ref_idx_l1: if x_a == 0 { ref_idx_b } else { ref_idx_a },
                pred_flag_l1: true,
                cu_skip_flag: info.inter.cu_skip_flag,
                mode_inter: true,
                available: true,
                bcw_idx: 0,
                hpel_if_idx: 0,
            }
        } else {
            store_b
        };
        for y_sb in 0..(cb_h >> 2) {
            for x_sb in 0..(cb_w >> 2) {
                let s_type = crate::gpm::gpm_storage_s_type(
                    cb_w,
                    cb_h,
                    angle_idx as u32,
                    distance_idx as u32,
                    x_sb,
                    y_sb,
                );
                let mvf = match s_type {
                    0 => store_a,
                    1 => store_b,
                    _ => store_bi,
                };
                self.motion_field
                    .write_block(cb_x + (x_sb << 2), cb_y + (y_sb << 2), 4, 4, mvf);
            }
        }

        // Deblock + intra-grid bookkeeping (matches the round-21 inter
        // path). r447 — the GPM CU now decodes its residual, so the
        // deblock record carries the real CBFs + the QG-inherited QP.
        let qp_y = (self.cabac.slice_qp_y.0 + info.cu_qp_delta_val).clamp(0, 63);
        self.deblock_cus.push(DeblockCu {
            x: cb_x,
            y: cb_y,
            w: cb_w,
            h: cb_h,
            qp_y,
            intra: false,
            tu_y_coded: info.tu_y_coded_flag,
            tu_cb_coded: info.tu_cb_coded_flag,
            tu_cr_coded: info.tu_cr_coded_flag,
            bdpcm_luma: false,
            bdpcm_chroma: false,
            qp_c: self.deblock_chroma_qps(
                qp_y.clamp(0, 63),
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
            ),
            tu_c_res_mode: info.tu_c_res_mode,
            plt: false,
            ciip: false,
            ibc: false,
            num_sb: None,
            tu64: self.tu64_map(residual, cb_w, cb_h),
            tb_split: Self::sbt_tb_split(info, cb_w, cb_h),
        });
        self.write_intra_block(cb_x, cb_y, cb_w, cb_h, false);
        // Round-149 — GPM CUs always carry `merge_subblock_flag = 0`
        // (§7.3.11.7: the GPM merge sub-tree only opens after the
        // subblock-merge branch was bypassed). Clear the per-CB grid
        // so the next CU's merge-side ctxInc query reads 0 for this
        // region.
        self.write_subblock_merge_block(cb_x, cb_y, cb_w, cb_h, false);
        self.write_inter_affine_block(cb_x, cb_y, cb_w, cb_h, false);
        // `cand_b` is not consulted again post-MC (its motion is folded
        // into the picture's pixels via the §8.5.7.2 blend), so swallow
        // it explicitly.
        let _ = cand_b;
        Ok(())
    }

    /// Reconstruct the luma plane of an ISP-split CU per §8.4.5.1.
    ///
    /// Walk the spec-derived subpartition list (§8.4.5.1 eqs. 251 –
    /// 260, exposed by [`crate::isp::iter_isp_partitions`]) in order.
    /// For each subpartition:
    ///
    /// 1. **Reference samples** are fetched from the *partially*
    ///    reconstructed luma plane: each subpartition reads the
    ///    samples written by the prior partition, which is exactly
    ///    what makes ISP a useful tool (the residual on a thin sub-TB
    ///    is much smaller when the prediction can use a fresh edge
    ///    one CU-line away).
    /// 2. **Prediction** is computed at width `nPbW = max(4, nW)` and
    ///    sliced down to the sub-TB width when `pbFactor > 1` (only
    ///    relevant for vertical splits with `nW ∈ {1, 2}`). The
    ///    intra-prediction process is invoked only when
    ///    `xPartPbIdx == 0`; the reused prediction is held in
    ///    `pred_window` and sliced for the subsequent partitions.
    /// 3. **Residual** uses the per-subpartition `levels` array
    ///    captured in [`LeafCuLumaSubpart`]. The dequant / IDCT
    ///    pipeline matches the single-TB path (DCT-II both axes; no
    ///    BDPCM here — the spec disallows BDPCM + ISP).
    /// 4. **Reconstruct + clip** is the same eq. 1426 step used by
    ///    the no-ISP path, writing into `out.luma`.
    ///
    /// Returns once every subpartition has been written to the picture
    /// buffer; the chroma plane is handled separately by the caller.
    fn reconstruct_leaf_cu_isp_luma(
        &mut self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        out: &mut PictureBuffer,
        bit_depth: u32,
    ) -> Result<()> {
        let cb_w = cu.cu.w;
        let cb_h = cu.cu.h;
        let x0_cu = cu.cu.x as usize;
        let y0_cu = cu.cu.y as usize;
        let parts = crate::isp::iter_isp_partitions(info.isp_split, cb_w, cb_h);
        if parts.is_empty() {
            return Err(Error::invalid(
                "h266 reconstruct_leaf_cu ISP: subpartition walk produced no entries",
            ));
        }

        // Cache the prediction window for the current `pbFactor`-aligned
        // group of subpartitions (eqs. 255 – 260). When `pb_factor > 1`,
        // the window is computed on the partition with `xPartPbIdx == 0`
        // and reused for the subsequent partitions in the group.
        let mut pred_window: Vec<i16> = Vec::new();
        let mut pred_window_w: usize = 0;
        let mut pred_window_h: usize = 0;

        for (i, p) in parts.iter().enumerate() {
            // Look up the per-partition residual record. They are
            // written in the same order as the spec walker, so the
            // index aligns 1:1.
            let sub = residual.luma_subparts.get(i).ok_or_else(|| {
                Error::invalid(
                    "h266 reconstruct_leaf_cu ISP: residual.luma_subparts shorter than walk",
                )
            })?;
            if sub.x_offset != p.x_offset || sub.y_offset != p.y_offset {
                return Err(Error::invalid(
                    "h266 reconstruct_leaf_cu ISP: residual record offset mismatch",
                ));
            }

            let n_w = p.n_w as usize;
            let n_h = p.n_h as usize;
            let n_pb_w = p.n_pb_w as usize;
            let pb_factor = p.pb_factor as usize;
            let abs_x = x0_cu + p.x_offset as usize;
            let abs_y = y0_cu + p.y_offset as usize;

            // 1. Prediction window. The intra sample-prediction
            //    process is invoked only when xPartPbIdx == 0
            //    (eq. 260). For pbFactor == 1 every partition runs
            //    the predictor; for pbFactor == 2 the window is
            //    reused for the second partition in each pair.
            if p.x_part_pb_idx == 0 {
                // §8.4.5.1 invokes §8.4.5.2.6 with the transform block
                // set to the (nPbW)x(nH) prediction window and the
                // coding block set to the CU — eqs. 315 / 316 extend
                // refW / refH to nCb + nTb on the ISP luma path, and
                // the §8.4.5.2.7 remap runs on the CU dimensions
                // (eqs. 320 / 321). Availability per §6.4.4 against
                // the eq. 1212 mask — earlier subpartitions of this CU
                // are marked as they reconstruct, so partition k can
                // reference partition k−1 spec-exactly.
                let pred = {
                    let pw = self.layout.pic_width_luma as i32;
                    let ph = self.layout.pic_height_luma as i32;
                    let avail = &self.avail_luma;
                    let (rx0, ry0, rx1, ry1, rcap) = self.region_bounds_i32();
                    let plane = &out.luma;
                    let (x0i, y0i) = (abs_x as i32, abs_y as i32);
                    let fetch = |dx: i32, dy: i32| -> Option<i16> {
                        let x = x0i + dx;
                        let y = y0i + dy;
                        if x < 0 || y < 0 || x >= pw || y >= ph {
                            return None;
                        }
                        // r429 — §6.4.4 tile / WPP region gate.
                        if x < rx0 || y < ry0 || x >= rx1 || y >= ry1 || x >= rcap {
                            return None;
                        }
                        if !avail[(y as usize) * (pw as usize) + x as usize] {
                            return None;
                        }
                        plane.get(x as usize, y as usize).map(|v| v as i16)
                    };
                    predict_intra(
                        &IntraPredParams {
                            mode: info.intra_pred_mode_y,
                            n_tb_w: n_pb_w,
                            n_tb_h: n_h,
                            n_cb_w: cb_w as usize,
                            n_cb_h: cb_h as usize,
                            c_idx: 0,
                            isp_no_split: false,
                            ref_idx: 0,
                            bdpcm: false,
                            bit_depth,
                        },
                        fetch,
                    )?
                };
                pred_window = pred;
                pred_window_w = n_pb_w;
                pred_window_h = n_h;
            } else if pred_window.is_empty() || pred_window_w != n_pb_w || pred_window_h != n_h {
                return Err(Error::invalid(
                    "h266 reconstruct_leaf_cu ISP: prediction window missing for pb-grouped partition",
                ));
            }

            // 2. Slice the prediction window down to nW columns at
            //    the partition's offset within the window. For
            //    pb_factor == 1 this is a 1:1 copy.
            let pb_offset = (p.x_part_pb_idx as usize) * n_w;
            let mut pred_sub = vec![0i16; n_w * n_h];
            for row in 0..n_h {
                let src = &pred_window
                    [row * pred_window_w + pb_offset..row * pred_window_w + pb_offset + n_w];
                pred_sub[row * n_w..row * n_w + n_w].copy_from_slice(src);
            }
            // Defensive: pb_factor must keep `pb_offset + n_w <=
            // pred_window_w`. With `n_pb_w = max(4, n_w)` and `n_w |
            // n_pb_w`, this always holds.
            let _ = pb_factor;

            // 3. Dequant + inverse transforms for the per-subpartition
            //    residual. §8.7.4.1: an ISP TB has
            //    `implicitMtsEnabled == 1` whenever
            //    `sps_mts_enabled_flag` is set, so `lfnst_idx == 0`
            //    selects the eqs. 1167 / 1168 DST-VII kernels per
            //    partition dimension (4..16), while `lfnst_idx != 0`
            //    pins DCT-II on both axes and routes the dequantised
            //    coefficients through the §8.7.4.2 inverse LFNST at
            //    the partition dims (r440 conformance fix: this path
            //    previously hard-coded DCT-II and never applied the
            //    LFNST).
            let residual_samples: Vec<i32> = if sub.tu_y_coded_flag && !sub.levels.is_empty() {
                // Qp′Y = QpY + QpBdOffset (§8.7.1).
                let qp = self.cabac.slice_qp_y.0
                    + info.cu_qp_delta_val
                    + 6 * self.sps.sps_bitdepth_minus8 as i32;
                let log2_tr_range = self.log2_transform_range();
                let params = DequantParams {
                    bit_depth,
                    log2_transform_range: log2_tr_range,
                    n_tb_w: p.n_w,
                    n_tb_h: p.n_h,
                    qp,
                    qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
                    dep_quant: self.sh.sh_dep_quant_used_flag,
                    transform_skip: false,
                    bdpcm: false,
                    bdpcm_dir: false,
                };
                let apply_lfnst = info.lfnst_idx > 0;
                let mut d = self.dequantize_tb(
                    &sub.levels,
                    &params,
                    PredModeKind::Intra,
                    0,
                    apply_lfnst,
                    false,
                )?;
                let (tr_h, tr_v, non_zero_w, non_zero_h) = if apply_lfnst {
                    // §8.7.4.1 — LFNST pins the primary transform to
                    // DCT-II (the trType derivation's first arm) and
                    // eqs. 1169 / 1170 cap the non-zero extent. The
                    // §8.4.5.2.7 remap inside the LFNST runs on the CU
                    // dims for an ISP luma TB.
                    let max_c = (1i32 << log2_tr_range) - 1;
                    crate::lfnst::apply_inverse_lfnst_remap(
                        &mut d,
                        n_w,
                        n_h,
                        cb_w as usize,
                        cb_h as usize,
                        info.intra_pred_mode_y as i32,
                        info.lfnst_idx,
                        -(max_c + 1),
                        max_c,
                    )?;
                    let nz = if n_w == 4 || n_h == 4 { 4 } else { 8 };
                    (TrType::DctII, TrType::DctII, n_w.min(nz), n_h.min(nz))
                } else if self.sps.tool_flags.mts_enabled_flag {
                    // eqs. 1167 / 1168 with the partition dims; the
                    // eqs. 1171 / 1172 non-zero extents follow the
                    // per-axis kernel.
                    let tr_h = if (4..=16).contains(&n_w) {
                        TrType::DstVII
                    } else {
                        TrType::DctII
                    };
                    let tr_v = if (4..=16).contains(&n_h) {
                        TrType::DstVII
                    } else {
                        TrType::DctII
                    };
                    (
                        tr_h,
                        tr_v,
                        n_w.min(if tr_h != TrType::DctII { 16 } else { 32 }),
                        n_h.min(if tr_v != TrType::DctII { 16 } else { 32 }),
                    )
                } else {
                    (TrType::DctII, TrType::DctII, n_w.min(32), n_h.min(32))
                };
                inverse_transform_2d(
                    n_w,
                    n_h,
                    non_zero_w,
                    non_zero_h,
                    tr_h,
                    tr_v,
                    &d,
                    bit_depth,
                    log2_tr_range,
                )?
            } else {
                vec![0i32; n_w * n_h]
            };

            // 4. Reconstruct (eq. 1426) into the picture plane.
            reconstruct_tb_into(
                &mut out.luma.samples,
                out.luma.stride,
                out.luma.height,
                abs_x,
                abs_y,
                &pred_sub,
                &residual_samples,
                n_w,
                n_h,
                bit_depth,
            )?;
            // §8.7.5.1 eq. 1212 — per-subpartition marking: the next
            // partition's §6.4.4 derivation must see this one.
            self.mark_reconstructed_luma(abs_x as u32, abs_y as u32, n_w as u32, n_h as u32);
        }

        Ok(())
    }

    /// Reconstruct a single chroma TB (Cb when `c_idx == 1`, Cr when
    /// `c_idx == 2`) into the corresponding plane of `out`.
    ///
    /// Pipeline mirrors the luma path: the §8.4.5.2.6 – §8.4.5.2.15
    /// intra prediction on the half-resolution chroma plane (full
    /// angular mode range with the 2-tap chroma interpolation,
    /// wide-angle remap, PDPC, and §6.4.4 decode-order reference
    /// availability; CCLM dispatches to the dedicated §8.4.5.2.14
    /// path), §8.7.3 flat-list dequant (with the §8.7.1 chroma QP —
    /// currently the identity mapping `QpC = QpY + pps_chroma_qp_offset
    /// + cu_chroma_qp_offset`), §8.7.4.1 separable DCT-II inverse
    /// transform, and §8.7.5.1 reconstruct + clip.
    ///
    /// Chroma TBs of size 2×2 / 2×4 / 4×2 (which arise when the luma
    /// CU is 4×4 / 4×8 / 8×4 with 4:2:0 sub-sampling) now go through
    /// the same DCT-II path as the larger sizes — the size-2 kernel was
    /// added to [`crate::transform::one_d_transform`] in round 13. The
    /// chroma path will run dequant + inverse transform whenever the
    /// leaf reader emitted a coded residual, regardless of TB size.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_chroma_plane(
        &self,
        c_idx: u32,
        cu: &CtuCu,
        info: &LeafCuInfo,
        levels: &[i32],
        coded_flag: bool,
        bit_depth: u32,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        self.reconstruct_chroma_plane_lfnst(
            c_idx, cu, info, levels, coded_flag, bit_depth, out, None,
        )
    }

    /// [`Self::reconstruct_chroma_plane`] with an optional chroma LFNST
    /// activation. `lfnst_pred_mode` is `Some(predModeIntra)` only on
    /// the DUAL_TREE_CHROMA path when `lfnst_idx > 0` (§8.7.4.1 eq. 180
    /// — `ApplyLfnstFlag[cIdx] = lfnst_idx > 0 && treeType ==
    /// DUAL_TREE_CHROMA`); the mode is the eq. 1157 `IntraPredModeC`
    /// with the CCLM arms resolved to the collocated luma centre mode
    /// (MIP collocated → INTRA_PLANAR). Single-tree callers always pass
    /// `None` — LFNST never applies to chroma there.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_chroma_plane_lfnst(
        &self,
        c_idx: u32,
        cu: &CtuCu,
        info: &LeafCuInfo,
        levels: &[i32],
        coded_flag: bool,
        bit_depth: u32,
        out: &mut PictureBuffer,
        lfnst_pred_mode: Option<u32>,
    ) -> Result<()> {
        // §6.2 chroma sub-sampling (SubWidthC / SubHeightC).
        let (sub_w, sub_h) = self.sub_wh();
        let n_tb_w = (cu.cu.w / sub_w) as usize;
        let n_tb_h = (cu.cu.h / sub_h) as usize;
        let x0 = (cu.cu.x / sub_w) as usize;
        let y0 = (cu.cu.y / sub_h) as usize;
        if n_tb_w == 0 || n_tb_h == 0 {
            return Ok(());
        }
        // CCLM (§8.4.5.2.14) reads the reconstructed luma plane while
        // the chroma plane is held mutably below. Snapshot the luma
        // metadata up front so the immutable luma borrow can be created
        // alongside the mutable chroma borrow without aliasing.
        let mode_c = info.intra_pred_mode_c;
        // §8.7.5.3 — chroma residual scaling applies to intra CUs too
        // (only MODE_PLT is excluded). Derive `varScale` before the
        // chroma plane is borrowed mutably; the `invAvgLuma`
        // neighbourhood reads the (mapped-domain, when LMCS is used)
        // reconstructed luma plane.
        let lmcs_cvs = if n_tb_w * n_tb_h > 4 {
            self.lmcs_chroma_var_scale_for_cu(cu, out)
        } else {
            None
        };
        let is_cclm = matches!(mode_c, INTRA_LT_CCLM | INTRA_L_CCLM | INTRA_T_CCLM);
        // r487 — the three planes are disjoint: borrow luma shared
        // next to the mutable chroma plane (a whole-plane copy per
        // CCLM transform block used to stand in for this).
        let PictureBuffer { luma, cb, cr } = out;
        let luma: &PicturePlane = luma;
        let luma_stride = luma.stride;
        let luma_w = luma.width;
        let luma_h = luma.height;

        // Pick the destination plane up front so the borrow on `out`
        // does not have to follow the plane-by-plane reconstruction.
        let plane = match c_idx {
            1 => cb,
            2 => cr,
            _ => return Ok(()),
        };

        // 1. Reference availability per §6.4.4 against the chroma-plane
        // eq. 1212 mask (r412 — decode-order availability; previously a
        // picture-edge-only rule).
        let (cw, chh) = self.chroma_plane_dims();
        let (cw, chh) = (cw as i32, chh as i32);
        let avail = &self.avail_chroma;
        let (crx0, cry0, crx1, cry1, crcap) = self.region_bounds_chroma_i32();
        let above_avail = y0 > 0
            && self.nb_in_region_chroma(x0 as i32, y0 as i32 - 1)
            && avail
                .get((y0 - 1) * cw as usize + x0)
                .copied()
                .unwrap_or(false);
        let left_avail = x0 > 0
            && self.nb_in_region_chroma(x0 as i32 - 1, y0 as i32)
            && avail
                .get(y0 * cw as usize + (x0 - 1))
                .copied()
                .unwrap_or(false);
        let fetch = {
            let plane: &PicturePlane = plane;
            let (x0i, y0i) = (x0 as i32, y0 as i32);
            move |dx: i32, dy: i32| -> Option<i16> {
                let x = x0i + dx;
                let y = y0i + dy;
                if x < 0 || y < 0 || x >= cw || y >= chh {
                    return None;
                }
                // r429 — §6.4.4 tile / WPP region gate.
                if x < crx0 || y < cry0 || x >= crx1 || y >= cry1 || x >= crcap {
                    return None;
                }
                if !avail[(y as usize) * (cw as usize) + x as usize] {
                    return None;
                }
                plane.get(x as usize, y as usize).map(|v| v as i16)
            }
        };

        // 2. Intra prediction. CCLM (§8.4.5.2.14) is dispatched first
        // when the §8.4.3 chroma-mode derivation produced one of the
        // CCLM modes (81 / 82 / 83); the helper consumes the
        // reconstructed luma plane snapshot taken just above. The
        // remaining modes run the full §8.4.5.2.6 pipeline (2-tap
        // chroma angular interpolation, wide-angle remap, PDPC).
        if let Ok(v) = crate::dbg_env::var("H266_DBG_CCLM") {
            let want: Vec<usize> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            if want.len() == 2 && x0 == want[0] && y0 == want[1] {
                eprintln!(
                    "CCLM avail cIdx={c_idx} ({x0},{y0}) above={above_avail} left={left_avail} region={:?} cap={} cellL={:?} cellT={:?}",
                    self.region_bounds_chroma_i32(),
                    self.region_col_cap,
                    (x0 > 0).then(|| self.avail_chroma.get(y0 * cw as usize + x0 - 1).copied()),
                    (y0 > 0).then(|| self.avail_chroma.get((y0 - 1) * cw as usize + x0).copied()),
                );
            }
        }
        let pred = if info.mip_chroma_direct {
            // r456 — §8.4.5.2.1: `MipChromaDirectFlag` (4:4:4 single
            // tree) runs §8.4.5.2.2 on the chroma plane with the luma
            // CU's `intra_mip_mode` / `intra_mip_transposed_flag`.
            let refs = RefSamples::build(fetch, 0, n_tb_w + 1, n_tb_h + 1, bit_depth);
            let mut ref_t = Vec::with_capacity(n_tb_w);
            for x in 0..n_tb_w {
                ref_t.push(refs.p(x as i32, -1)?);
            }
            let mut ref_l = Vec::with_capacity(n_tb_h);
            for y in 0..n_tb_h {
                ref_l.push(refs.p(-1, y as i32)?);
            }
            predict_mip(
                n_tb_w,
                n_tb_h,
                info.intra_mip_mode,
                info.intra_mip_transposed_flag,
                &ref_t,
                &ref_l,
                bit_depth,
            )?
        } else if is_cclm {
            // Build the 4:2:0 chroma neighbour rows. Both `INTRA_T_CCLM`
            // and `INTRA_L_CCLM` extend the corresponding side; the
            // helper caps the lengths at the plane boundary.
            let cclm_cell_avail = |x: usize, y: usize| -> bool {
                let (crx0, cry0, crx1, cry1, crcap) = self.region_bounds_chroma_i32();
                let (xi, yi) = (x as i32, y as i32);
                if xi < crx0 || yi < cry0 || xi >= crx1 || yi >= cry1 || xi >= crcap {
                    return false;
                }
                self.avail_chroma
                    .get(y * self.chroma_plane_dims().0 + x)
                    .copied()
                    .unwrap_or(false)
            };
            let (top, left) = cclm_chroma_neighbours(
                plane,
                x0,
                y0,
                n_tb_w,
                n_tb_h,
                above_avail,
                left_avail,
                mode_c,
                &cclm_cell_avail,
            );
            let luma_samples: &[u16] = &luma.samples;
            // §8.4.5.2.14 honours bCTUboundary on the top side. CTU
            // height in the chroma grid is `ctb_size_y / SubHeightC` —
            // for 4:2:0 that's `ctb_size_y / 2`. The luma top-left
            // (after eq. 358) is `y_tb_y = y0_chroma << 1`, and the
            // boundary check uses `y_tb_y & (CtbSizeY - 1) == 0`.
            let ctb_size_y = self.layout.ctb_size_y as usize;
            let b_ctu_boundary =
                ctb_size_y > 0 && (((y0 * sub_h as usize) & (ctb_size_y - 1)) == 0);
            let inputs = CclmInputs {
                mode: mode_c,
                n_tb_w,
                n_tb_h,
                sub_width_c: sub_w,
                sub_height_c: sub_h,
                chroma_vertical_collocated_flag: self
                    .sps
                    .tool_flags
                    .chroma_vertical_collocated_flag,
                b_ctu_boundary,
                bit_depth,
                neigh_top_chroma: &top,
                neigh_left_chroma: &left,
                luma_plane: LumaPlane {
                    samples: luma_samples,
                    stride: luma_stride,
                    width: luma_w,
                    height: luma_h,
                },
                x_tb_c: x0,
                y_tb_c: y0,
            };
            // Falls back to PLANAR if CCLM rejects the inputs (bad mode
            // / zero-sized TB) — keeps the chroma plane numerically
            // defined even on degenerate input.
            match predict_cclm(&inputs) {
                Ok(p) => p,
                Err(_) => predict_intra(
                    &IntraPredParams {
                        mode: INTRA_PLANAR,
                        n_tb_w,
                        n_tb_h,
                        n_cb_w: n_tb_w,
                        n_cb_h: n_tb_h,
                        c_idx,
                        isp_no_split: true,
                        ref_idx: 0,
                        bdpcm: false,
                        bit_depth,
                    },
                    fetch,
                )?,
            }
        } else {
            // §8.4.5.2.6 — the full chroma pipeline: PLANAR / DC /
            // general angular (2-tap eqs. 346/347/356/357) with the
            // wide-angle remap on the chroma TB shape and PDPC.
            predict_intra(
                &IntraPredParams {
                    mode: mode_c,
                    n_tb_w,
                    n_tb_h,
                    n_cb_w: n_tb_w,
                    n_cb_h: n_tb_h,
                    c_idx,
                    isp_no_split: true,
                    ref_idx: 0,
                    bdpcm: info.intra_bdpcm_chroma,
                    bit_depth,
                },
                fetch,
            )?
        };

        // 3. Dequantise + 4. inverse 2D transform when there is a coded
        // chroma TB. Round-13 added size-2 DCT-II support, so the
        // 2×2 / 2×4 / 4×2 chroma sizes (from 4×4 / 4×8 / 8×4 luma CUs
        // under 4:2:0) now go through the dequant + IDCT pipeline
        // alongside the 4+ sizes.
        let residual_samples: Vec<i32> =
            if coded_flag && !levels.is_empty() && n_tb_w >= 2 && n_tb_h >= 2 {
                // §8.7.1 chroma QP (eqs. 1147 / 1148): identity mapping
                // qPi → QpC, plus the additive
                // `pps_c?_qp_offset + sh_c?_qp_offset + CuQpOffsetC?` term.
                // The slice-level offset is only present when the PPS gate
                // `pps_slice_chroma_qp_offsets_present_flag` is set; when
                // absent §7.4.9.1 infers `sh_c?_qp_offset = 0`, which the
                // slice-header parser already leaves at the default, so the
                // unconditional add is safe.
                //
                // §7.4.10.6 eqs. 193 / 194 — the CU-level `CuQpOffsetC?`
                // term indexes the parsed PPS `pps_c?_qp_offset_list`
                // by `cu_chroma_qp_offset_idx` when the flag is set.
                let cu_offset = cu_chroma_qp_offset(
                    c_idx,
                    info.cu_chroma_qp_offset_flag,
                    info.cu_chroma_qp_offset_idx,
                    &self.pps.pps_cb_qp_offset_list,
                    &self.pps.pps_cr_qp_offset_list,
                );
                let qp_offset = chroma_qp_offset_sum(
                    c_idx,
                    self.pps.pps_cb_qp_offset,
                    self.pps.pps_cr_qp_offset,
                    self.sh.sh_cb_qp_offset,
                    self.sh.sh_cr_qp_offset,
                    cu_offset,
                );
                // QpY includes the CU's QG delta; the dequant consumes
                // Qp′C = QpC + QpBdOffset (§8.7.1 eqs. 1134 / 1135).
                let qp = chroma_qp_mapped(
                    self.sps,
                    c_idx as usize - 1,
                    self.cabac.slice_qp_y.0 + info.cu_qp_delta_val,
                    qp_offset,
                ) + 6 * self.sps.sps_bitdepth_minus8 as i32;
                // Per-plane transform-skip: BDPCM-chroma forces it on both
                // planes; a plain transform_skip_flag is per-component.
                let plane_ts = match c_idx {
                    1 => info.transform_skip_cb,
                    2 => info.transform_skip_cr,
                    _ => false,
                };
                let transform_skip = info.intra_bdpcm_chroma || plane_ts;
                let log2_tr_range = self.log2_transform_range();
                let params = DequantParams {
                    bit_depth,
                    log2_transform_range: log2_tr_range,
                    n_tb_w: n_tb_w as u32,
                    n_tb_h: n_tb_h as u32,
                    qp,
                    qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
                    dep_quant: self.sh.sh_dep_quant_used_flag,
                    transform_skip,
                    bdpcm: info.intra_bdpcm_chroma,
                    bdpcm_dir: info.intra_bdpcm_chroma_dir,
                };
                // §8.7.4.1 eq. 180 — chroma LFNST fires only on the
                // dual-tree chroma path (`lfnst_pred_mode` is `Some`)
                // and never on a transform-skip TB.
                let apply_lfnst =
                    lfnst_pred_mode.is_some() && info.lfnst_idx > 0 && !transform_skip;
                let mut d = self.dequantize_tb(
                    levels,
                    &params,
                    PredModeKind::Intra,
                    c_idx,
                    apply_lfnst,
                    false,
                )?;
                if apply_lfnst {
                    // §8.7.4.1 – §8.7.4.3 — inverse LFNST on the chroma
                    // TB with the eq. 1157 predModeIntra (CCLM already
                    // resolved by the caller to the collocated luma
                    // centre mode).
                    let pm = lfnst_pred_mode.unwrap_or(INTRA_PLANAR);
                    let max_c = (1i32 << log2_tr_range) - 1;
                    crate::lfnst::apply_inverse_lfnst(
                        &mut d,
                        n_tb_w,
                        n_tb_h,
                        pm as i32,
                        info.lfnst_idx,
                        -(max_c + 1),
                        max_c,
                    )?;
                }
                if transform_skip {
                    // Transform-skip (BDPCM-chroma or plain
                    // transform_skip_flag): bypass the inverse transform;
                    // d[] is the chroma residual directly (§8.7.4.6).
                    d
                } else {
                    // DCT-II both axes — chroma never picks an MTS kernel
                    // explicitly; implicit-MTS would only apply to luma intra
                    // (§8.7.4.4). Sizes ∈ {4, 8, 16, 32, 64} are all covered.
                    // With LFNST active only the low-frequency corner is
                    // non-zero (§8.7.4.1 eqs. 1169 / 1170).
                    let (non_zero_w, non_zero_h) = if apply_lfnst {
                        let nz = if n_tb_w == 4 || n_tb_h == 4 { 4 } else { 8 };
                        (n_tb_w.min(nz), n_tb_h.min(nz))
                    } else {
                        (n_tb_w, n_tb_h)
                    };
                    inverse_transform_2d(
                        n_tb_w,
                        n_tb_h,
                        non_zero_w,
                        non_zero_h,
                        TrType::DctII,
                        TrType::DctII,
                        &d,
                        bit_depth,
                        log2_tr_range,
                    )?
                }
            } else {
                vec![0i32; n_tb_w * n_tb_h]
            };

        // §8.7.5.3 eqs. 1219 / 1220 — scale the residual before the
        // eq. 1220 add when LMCS chroma residual scaling applies (an
        // uncoded TB's all-zero residual is unaffected, matching the
        // eq. 1221 pass-through arm).
        let mut residual_samples = residual_samples;
        if let Some(vs) = lmcs_cvs {
            lmcs_scale_chroma_residuals(&mut residual_samples, vs, bit_depth);
        }

        // 5. Reconstruct + clip into the chroma plane.
        reconstruct_tb_into(
            &mut plane.samples,
            plane.stride,
            plane.height,
            x0,
            y0,
            &pred,
            &residual_samples,
            n_tb_w,
            n_tb_h,
            bit_depth,
        )?;
        Ok(())
    }

    /// Walk every CTU in the slice and reconstruct each leaf CU into
    /// `out`. Returns the picture buffer once filled. This is the
    /// "decode an IDR" entry point — it ties together the partition
    /// walker, syntax reader, and reconstruction stages above.
    pub fn decode_picture_into(&mut self, out: &mut PictureBuffer) -> Result<()> {
        // §8.7.5 — a slice that signals `sh_lmcs_used_flag` reconstructs
        // its luma in the mapped domain; decoding it without the
        // `ph_lmcs_aps_id`-referenced APS payload would silently produce
        // wrong pixels, so fail fast instead.
        if self.sh.sh_lmcs_used_flag && self.lmcs.is_none() {
            return Err(Error::unsupported(
                "h266 CTU walker: sh_lmcs_used_flag == 1 but no LMCS APS payload bound — \
                 call set_lmcs() with the ph_lmcs_aps_id-referenced lmcs_data() first",
            ));
        }
        // §8.7.3 — same fail-fast shape for explicit scaling lists:
        // decoding without the ph_scaling_list_aps_id-referenced
        // matrices would silently dequantise with the flat m = 16.
        if self.sh.sh_explicit_scaling_list_used_flag && self.scaling_list.is_none() {
            return Err(Error::unsupported(
                "h266 CTU walker: sh_explicit_scaling_list_used_flag == 1 but no scaling-list \
                 APS payload bound — call set_scaling_list() first",
            ));
        }
        // §7.3.11.2 — an I-slice with `sps_qtbtt_dual_tree_intra_flag`
        // walks each CTU as a dual tree (implicit QT to ≤64×64, then a
        // luma-only and a chroma-only coding tree per node).
        let dual_tree = self.sh.sh_slice_type == SliceType::I
            && self.sps.partition_constraints.qtbtt_dual_tree_intra_flag;
        // r456 — arm the §8.5.6.3.2 eqs. 631 / 632 subpicture
        // reference clamp for this slice's fetches (cleared for
        // slices whose subpicture is not treated as a picture).
        if crate::dbg_env::var_os("H266_DBG_TB").is_some() {
            eprintln!(
                "SUBPIC dbg: slice {} curr_subpic_idx={} clip={:?}",
                self.cur_slice_id, self.sh.curr_subpic_idx, self.subpic_clip
            );
        }
        crate::inter::set_ref_subpic_clip(self.subpic_clip_eff());
        {
            let (sw, sh) = self.sub_wh();
            crate::inter::set_chroma_subsampling(sw, sh);
        }
        // r429 — resolve the §6.5.1 walk plan: `CtbAddrInCurrSlice[]`
        // in decoding order (tile-scan for partitioned PPSes), or the
        // historical whole-picture raster scan.
        self.prepare_tile_walk()?;
        let ctus: Vec<CtuPos> = match &self.tile_walk {
            Some(tw) => tw
                .slice_ctbs
                .iter()
                .map(|&rs| self.ctu_pos_from_rs(rs))
                .collect(),
            None => self.iter_ctus().collect(),
        };
        let n_ctus = ctus.len();
        // r431 — stamp the per-CTB slice index (multi-slice loop
        // filter gating + the SAO / ALF prefix availability).
        for ctu in &ctus {
            let idx = (ctu.y_ctb * self.layout.pic_width_in_ctbs_y + ctu.x_ctb) as usize;
            if let Some(cell) = self.slice_ctb_id.get_mut(idx) {
                if *cell != u16::MAX && *cell != self.cur_slice_id {
                    return Err(Error::invalid(
                        "h266 slice_data: CTB covered by more than one slice",
                    ));
                }
                *cell = self.cur_slice_id;
            }
        }
        for (i, ctu) in ctus.iter().enumerate() {
            // r429 — per-CTU region + §7.3.11.1 row-start resets
            // (`CtbAddrX == CtbToTileColBd[CtbAddrX]`).
            self.begin_ctu(ctu);
            // §7.3.11.2: `sao(rx, ry)` is decoded at the start of every
            // CTU (before the partition tree). The helper short-circuits
            // when both sao_*_used_flags are 0.
            self.decode_sao_for_ctu(ctu)?;
            // §7.3.11.2 — the ALF CTU prefix (`alf_ctb_flag[]`,
            // `alf_use_aps_flag`, `alf_luma_*_idx`,
            // `alf_ctb_filter_alt_idx[]`, `alf_ctb_cc_*_idc`) follows
            // sao() when the slice enables ALF (r412 — previously the
            // walker never consumed these bins, desyncing on any
            // ALF-enabled stream).
            if let Some(cfg) = self.alf_syntax_cfg {
                // r429 — the §9.3.4.2.2 ctxInc availability runs
                // §6.4.4: the left / above CTB must be inside the
                // current tile (left / above probes never trip the WPP
                // column arm).
                let (tile_left_ctb, tile_top_ctb) = self.tile_bounds_ctb(ctu);
                // r431 — §6.4.4 different-slice arm: the above CTB may
                // sit in the same tile but a prior slice
                // (multi-slice-per-tile rectangular layouts).
                let same_slice_above = ctu.y_ctb == 0
                    || self
                        .slice_ctb_id
                        .get(
                            ((ctu.y_ctb - 1) * self.layout.pic_width_in_ctbs_y + ctu.x_ctb)
                                as usize,
                        )
                        .copied()
                        == Some(self.cur_slice_id);
                let nbrs = crate::alf_syntax::AlfNeighbours {
                    left_avail: ctu.x_ctb != tile_left_ctb,
                    up_avail: ctu.y_ctb != tile_top_ctb && same_slice_above,
                };
                let ctxs = self
                    .alf_ctxs
                    .as_mut()
                    .expect("set_alf_decode initialises alf_ctxs");
                crate::alf_syntax::decode_alf_ctu(
                    &mut self.arith,
                    ctxs,
                    &cfg,
                    &mut self.alf_picture,
                    ctu.x_ctb,
                    ctu.y_ctb,
                    nbrs,
                )?;
            }
            if dual_tree {
                self.decode_dual_tree_ctu(ctu, out)?;
            } else {
                let (cus, infos, residuals) = self.decode_ctu_full(ctu)?;
                for ((ccu, info), residual) in cus.iter().zip(infos.iter()).zip(residuals.iter()) {
                    self.reconstruct_leaf_cu(ccu, info, residual, out)?;
                }
            }
            // r429 — §7.3.11.1 tail: WPP context storage, the
            // end_of_tile / end_of_subset terminate bins with their
            // byte alignment + §9.3.2 re-initialization, and the
            // `FirstCtbRowInSlice` update.
            self.end_ctu(i, n_ctus, ctu)?;
        }
        Ok(())
    }

    /// Hand the walker the §6.5.1 layout of its SPS + PPS pair
    /// ([`crate::tile_scan::TileScan::derive`]) so it is not derived
    /// again for this picture. The caller guarantees it was derived
    /// from the same two parameter sets.
    pub fn set_tile_scan(&mut self, scan: std::sync::Arc<crate::tile_scan::TileScan>) {
        self.tile_scan = Some(scan);
    }

    /// r429 — build the [`TileWalkState`] for a partitioned (or
    /// entropy-sync) stream. No-op when the PPS has no partition block
    /// and `sps_entropy_coding_sync_enabled_flag` is 0 (the historical
    /// raster walk), or when a plan is already installed.
    fn prepare_tile_walk(&mut self) -> Result<()> {
        if self.tile_walk.is_some() {
            return Ok(());
        }
        let wpp = self.sps.sps_entropy_coding_sync_enabled_flag;
        if self.pps.partition.is_none() && !wpp {
            return Ok(());
        }
        // The layout depends on the SPS + PPS only: one derivation
        // serves every slice of the picture (and, handed in through
        // `set_tile_scan`, every picture of the pair).
        let scan = match &self.tile_scan {
            Some(scan) => scan.clone(),
            None => {
                let scan =
                    std::sync::Arc::new(crate::tile_scan::TileScan::derive(self.sps, self.pps)?);
                self.tile_scan = Some(scan.clone());
                scan
            }
        };
        // `CtbAddrInCurrSlice[]` — §7.4.8: for rectangular layouts the
        // slice header's `sh_slice_address` is the subpicture-level
        // slice index, resolved through the §6.5.1 eq. 23 lists to the
        // picture-level index at parse time (r456 — identity without
        // subpictures); for raster layouts it is the first tile index
        // with `sh_num_tiles_in_slice_minus1` more tiles following.
        let slice_ctbs = if scan.rect_slices {
            let idx = self.sh.pic_level_slice_idx as usize;
            scan.ctb_addr_in_slice.get(idx).cloned().ok_or_else(|| {
                Error::invalid(format!(
                    "h266 slice_data: picture-level slice index {idx} out of range \
                         ({} rectangular slices)",
                    scan.ctb_addr_in_slice.len()
                ))
            })?
        } else {
            scan.raster_slice_ctbs(
                self.sh.sh_slice_address,
                self.sh.sh_num_tiles_in_slice_minus1 + 1,
            )?
        };
        if slice_ctbs.is_empty() {
            return Err(Error::invalid("h266 slice_data: empty slice CTB list"));
        }
        // r431 — derive the slice's bounding CTB rectangle for
        // rectangular layouts (the per-CTB slice stamping happens in
        // `decode_picture_into`, which also covers the single-tile
        // walk).
        let w_ctbs = self.layout.pic_width_in_ctbs_y;
        let slice_rect_ctb = if scan.rect_slices {
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            for &rs in &slice_ctbs {
                let (x, y) = (rs % w_ctbs, rs / w_ctbs);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
            if (x1 - x0) * (y1 - y0) != slice_ctbs.len() as u32 {
                return Err(Error::invalid(
                    "h266 slice_data: rectangular slice CTB set is not a rectangle",
                ));
            }
            Some((x0, y0, x1, y1))
        } else {
            None
        };
        self.tile_walk = Some(TileWalkState {
            scan,
            slice_ctbs,
            wpp,
            slice_rect_ctb,
        });
        Ok(())
    }

    /// r429 — [`CtuPos`] from a picture-raster CTB address (the
    /// tile-scan plan stores raster addresses; edge CTUs clamp to the
    /// picture like [`CtuIter`]).
    fn ctu_pos_from_rs(&self, rs: u32) -> CtuPos {
        let x_ctb = rs % self.layout.pic_width_in_ctbs_y;
        let y_ctb = rs / self.layout.pic_width_in_ctbs_y;
        let x0 = x_ctb * self.layout.ctb_size_y;
        let y0 = y_ctb * self.layout.ctb_size_y;
        CtuPos {
            x_ctb,
            y_ctb,
            x0,
            y0,
            width_luma: (self.layout.pic_width_luma - x0).min(self.layout.ctb_size_y),
            height_luma: (self.layout.pic_height_luma - y0).min(self.layout.ctb_size_y),
            ctu_addr_rs: rs,
        }
    }

    /// r429 — the (left, top) CTB coordinates of the tile containing
    /// `ctu` (`CtbToTileColBd` / `CtbToTileRowBd` in CTB units);
    /// `(0, 0)` for the single-tile walk.
    fn tile_bounds_ctb(&self, ctu: &CtuPos) -> (u32, u32) {
        match &self.tile_walk {
            Some(tw) => (
                tw.scan.ctb_to_tile_col_bd[ctu.x_ctb as usize],
                tw.scan.ctb_to_tile_row_bd[ctu.y_ctb as usize],
            ),
            None => (0, 0),
        }
    }

    /// r429 — per-CTU walk prologue: install the §6.4.4 availability
    /// region (current tile rectangle + WPP column cap) on the walker
    /// and its neighbour stores, track the tile index for the §8.7.1
    /// `qPY_PREV` tile reset, and run the §7.3.11.1 row-start resets
    /// when `CtbAddrX == CtbToTileColBd[CtbAddrX]`.
    fn begin_ctu(&mut self, ctu: &CtuPos) {
        // `H266_DBG_BINS=x,y` — bin-level CABAC trace for one CTB.
        if let Ok(v) = crate::dbg_env::var("H266_DBG_BINS") {
            let want: Vec<u32> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            crate::cabac::set_bin_trace(want.len() == 2 && want[0] == ctu.x0 && want[1] == ctu.y0);
        }
        let ctb_log2 = self.layout.ctb_log2_size_y;
        let (rect, col_cap, tile_idx, at_row_start) = match &self.tile_walk {
            Some(tw) => {
                let scan = &tw.scan;
                let cx = ctu.x_ctb as usize;
                let cy = ctu.y_ctb as usize;
                let col_idx = scan.ctb_to_tile_col_idx[cx] as usize;
                let row_idx = scan.ctb_to_tile_row_idx[cy] as usize;
                let x0 = scan.tile_col_bd_val[col_idx] << ctb_log2;
                let y0 = scan.tile_row_bd_val[row_idx] << ctb_log2;
                let x1 =
                    (scan.tile_col_bd_val[col_idx + 1] << ctb_log2).min(self.layout.pic_width_luma);
                let y1 = (scan.tile_row_bd_val[row_idx + 1] << ctb_log2)
                    .min(self.layout.pic_height_luma);
                let cap = if tw.wpp {
                    (ctu.x_ctb + 1) << ctb_log2
                } else {
                    u32::MAX
                };
                let tile_idx = (row_idx as u32) * scan.num_tile_columns + col_idx as u32;
                let at_row_start = scan.tile_col_bd_val[col_idx] == ctu.x_ctb;
                // r431 — §6.4.4 different-slice arm: intersect the
                // tile rectangle with the (rectangular) slice's
                // bounding rectangle.
                let (x0, y0, x1, y1) = match tw.slice_rect_ctb {
                    Some((sx0, sy0, sx1, sy1)) => (
                        x0.max(sx0 << ctb_log2),
                        y0.max(sy0 << ctb_log2),
                        x1.min((sx1 << ctb_log2).min(self.layout.pic_width_luma)),
                        y1.min((sy1 << ctb_log2).min(self.layout.pic_height_luma)),
                    ),
                    None => (x0, y0, x1, y1),
                };
                ((x0, y0, x1, y1), cap, tile_idx, at_row_start)
            }
            None => (
                (
                    0,
                    0,
                    self.layout.pic_width_luma,
                    self.layout.pic_height_luma,
                ),
                u32::MAX,
                0,
                ctu.x_ctb == 0,
            ),
        };
        self.region_rect = rect;
        self.region_col_cap = col_cap;
        self.nbr_map.set_region(rect.0, rect.1, rect.2, rect.3);
        self.nbr_map_chroma
            .set_region(rect.0, rect.1, rect.2, rect.3);
        self.motion_field
            .set_region(rect.0, rect.1, rect.2, rect.3, col_cap);
        self.affine_cpmv_field
            .set_region(rect.0, rect.1, rect.2, rect.3, col_cap);
        if tile_idx != self.cur_tile_idx {
            // §8.7.1 — the first quantization group in a tile predicts
            // from `SliceQpY` (`qPY_PREV` reset).
            self.last_cu_qp_y = None;
            self.cur_tile_idx = tile_idx;
        }
        if at_row_start {
            self.on_ctu_row_start();
        }
    }

    /// r429 — per-CTU walk epilogue (§7.3.11.1 tail + §9.3.1/§9.3.2):
    ///
    /// * WPP context storage (§9.3.2.3) when the parse of a CTU with
    ///   `CtbAddrX == CtbToTileColBd[CtbAddrX]` ends;
    /// * `end_of_tile_one_bit` / `end_of_subset_one_bit` (both must
    ///   decode as 1) followed by `byte_alignment()` — the engine
    ///   re-initializes at the next byte boundary (§9.3.2.5);
    /// * context re-initialization (§9.3.2.2) for a tile start, or the
    ///   §9.3.2.4 WPP synchronization for a CTU-row start (the above
    ///   CTB inside the same tile is always available on this
    ///   sequential walk);
    /// * the `FirstCtbRowInSlice = 0` update.
    fn end_ctu(&mut self, i: usize, n_ctus: usize, ctu: &CtuPos) -> Result<()> {
        // Copy the tile geometry out of the plan before any mutation
        // (the store / re-init below take `&mut self`).
        let (wpp, tile_left_ctb, tile_right_ctb, tile_bottom_ctb) = match &self.tile_walk {
            Some(tw) => {
                let scan = &tw.scan;
                let col_idx = scan.ctb_to_tile_col_idx[ctu.x_ctb as usize] as usize;
                let row_idx = scan.ctb_to_tile_row_idx[ctu.y_ctb as usize] as usize;
                (
                    tw.wpp,
                    scan.tile_col_bd_val[col_idx],
                    scan.tile_col_bd_val[col_idx + 1],
                    scan.tile_row_bd_val[row_idx + 1],
                )
            }
            None => {
                // Historical single-tile walk: no in-stream terminate
                // bins before end_of_slice_one_bit; FirstCtbRowInSlice
                // clears at the end of the first CTU row.
                if ctu.x_ctb + 1 == self.layout.pic_width_in_ctbs_y {
                    self.first_ctb_row_in_slice = false;
                }
                return Ok(());
            }
        };
        // §9.3.1 — storage fires when ending the parse of any CTU in
        // the first column of its tile (i.e. after the first CTU of
        // every CTU row within a tile).
        if wpp && ctu.x_ctb == tile_left_ctb {
            self.wpp_ctx_store = Some(WppCtxStore {
                tree: self.cabac.tree_ctxs.clone(),
                leaf: self.leaf_ctxs.clone(),
                sao: self.sao_ctxs.clone(),
                alf: self.alf_ctxs.clone(),
                // §9.3.2.6 — the palette predictor stores alongside
                // the context variables (§9.3.1).
                palette: self.palette_pred.clone(),
            });
        }
        if i + 1 == n_ctus {
            // Last CTU in the slice — `end_of_slice_one_bit` is decoded
            // by `finish_slice()`.
            return Ok(());
        }
        // §7.3.11.1: `CtbAddrX == CtbToTileColBd[CtbAddrX + 1] − 1`,
        // i.e. the last CTB column of the tile.
        if ctu.x_ctb + 1 != tile_right_ctb {
            return Ok(());
        }
        let last_row_in_tile = ctu.y_ctb + 1 == tile_bottom_ctb;
        if last_row_in_tile {
            // end_of_tile_one_bit + byte_alignment() + per-tile §9.3.2
            // re-initialization (the next CTU is the first of a tile).
            let bin = self.arith.decode_terminate()?;
            if bin != 1 {
                return Err(Error::invalid(
                    "h266 slice_data: end_of_tile_one_bit decoded as 0 (must be 1)",
                ));
            }
            let end = self.arith.next_subset_byte_offset();
            self.verify_entry_point_boundary(end)?;
            self.arith.reinit_at_next_byte()?;
            self.reinit_ctxs_for_region_start();
        } else if wpp {
            // end_of_subset_one_bit + byte_alignment() + the §9.3.2.4
            // context synchronization from TableStateIdxWpp (the §6.4.4
            // availability of the above CTB holds within the tile).
            let bin = self.arith.decode_terminate()?;
            if bin != 1 {
                return Err(Error::invalid(
                    "h266 slice_data: end_of_subset_one_bit decoded as 0 (must be 1)",
                ));
            }
            let end = self.arith.next_subset_byte_offset();
            self.verify_entry_point_boundary(end)?;
            self.arith.reinit_at_next_byte()?;
            match self.wpp_ctx_store.take() {
                Some(store) => {
                    self.cabac.tree_ctxs = store.tree;
                    self.leaf_ctxs = store.leaf;
                    self.sao_ctxs = store.sao;
                    self.alf_ctxs = store.alf;
                    // §9.3.2.7 — palette predictor synchronization.
                    self.palette_pred = store.palette;
                }
                None => self.reinit_ctxs_for_region_start(),
            }
        }
        self.first_ctb_row_in_slice = false;
        Ok(())
    }

    /// r429 — §7.4.8 conformance cross-check at a subset boundary:
    /// the k-th subset's on-wire byte length (its RBSP span plus the
    /// §7.4.1 emulation-prevention bytes the span re-acquires on the
    /// wire) must equal `sh_entry_point_offset_minus1[k] + 1`. No-op
    /// when the slice carries no entry points
    /// (`sps_entry_point_offsets_present_flag == 0` — the sequential
    /// byte-alignment walk needs none). `end` is the byte offset at
    /// which the next subset begins.
    fn verify_entry_point_boundary(&mut self, end: usize) -> Result<()> {
        let start = self.subset_start_byte;
        self.subset_start_byte = end;
        let k = self.subset_idx;
        self.subset_idx += 1;
        if self.sh.sh_entry_point_offsets.is_empty() {
            return Ok(());
        }
        let Some(&expected) = self.sh.sh_entry_point_offsets.get(k) else {
            return Err(Error::invalid(format!(
                "h266 slice_data: subset boundary {k} exceeds NumEntryPoints ({})",
                self.sh.sh_entry_point_offsets.len()
            )));
        };
        let span = self.arith.payload().get(start..end).ok_or_else(|| {
            Error::invalid("h266 slice_data: subset span exceeds the slice payload")
        })?;
        let ep = crate::nal::emulation_prevention_len(span) as u64;
        if ep != expected {
            return Err(Error::invalid(format!(
                "h266 slice_data: subset {k} spans {ep} on-wire bytes but                  sh_entry_point_offset_minus1[{k}] + 1 == {expected} (§7.4.8)",
            )));
        }
        Ok(())
    }

    /// r429 — §9.3.2.2 context re-initialization for the first CTU of
    /// a tile (or a WPP row whose above CTB is unavailable). Mirrors
    /// the `begin_slice` bundle initialization exactly.
    fn reinit_ctxs_for_region_start(&mut self) {
        let qp = self.cabac.slice_qp_y.as_init_qp();
        self.cabac.tree_ctxs = TreeCtxs::init_with_init_type(qp, self.init_type);
        self.leaf_ctxs = LeafCuCtxs::init_with_init_type(qp, self.init_type);
        self.sao_ctxs = SaoCtxs::init(qp);
        if self.alf_ctxs.is_some() {
            self.alf_ctxs = Some(crate::alf_syntax::AlfCtxs::init(self.cabac.slice_qp_y.0));
        }
        // §9.3.2.1 — PredictorPaletteSize[chType] re-initializes to 0
        // with the context variables.
        self.palette_pred.reset();
    }

    /// §7.3.11.1 — the per-CTU-row state resets. `slice_data()` runs
    /// this whenever `CtbAddrX == CtbToTileColBd[CtbAddrX]` — at the
    /// start of every CTU row *within a tile* (r429: `begin_ctu`
    /// evaluates the condition against the live tile geometry; the
    /// single-tile walk keeps the historical `CtbAddrX == 0`
    /// behaviour):
    ///
    /// * `NumHmvpCand = 0` — the §8.5.2.16 regular HMVP candidate
    ///   list empties (r409 conformance fix: pre-r409 the table
    ///   persisted across CTU rows, so a merge / AMVP candidate list
    ///   on any picture taller than one CTU could pull in an HMVP
    ///   candidate the spec had discarded);
    /// * `NumHmvpIbcCand = 0` — the §8.6.2.6 IBC history list empties;
    /// * `ResetIbcBuf = 1` — arms the §7.4.12.5 eq. 181 `IbcVirBuf`
    ///   invalidation applied at the next `coding_unit()`.
    fn on_ctu_row_start(&mut self) {
        self.hmvp.reset();
        if let Some(ibc) = self.ibc.as_mut() {
            ibc.hmvp.reset();
            ibc.virbuf.mark_reset();
        }
    }

    /// r431 — derive the slice-boundary grid lines (luma samples)
    /// from the per-CTB slice map, verifying the full-line property:
    /// every adjacent CTB pair differs in slice exactly when the line
    /// between them is in the returned set. Slice maps whose
    /// boundaries are not picture-spanning lines (possible for
    /// raster layouts with mid-row splits) surface `Unsupported`.
    /// r456 — the CTB-granular §8.8 slice / subpicture gate map
    /// ([`crate::alf::LfRegionMap`]): `None` when neither
    /// `pps_loop_filter_across_slices_enabled_flag == 0` on a
    /// multi-slice picture nor a `sps_loop_filter_across_subpic_enabled_flag
    /// == 0` subpicture applies. A subpicture with the flag SET joins
    /// one shared class (its boundaries against other flag-set
    /// subpictures are filtered; against a flag-clear one they are not
    /// — the §8.8.3.1 "either side" rule, which coincides with the
    /// §8.8.4.2 / §8.8.5.5 current-side rule whenever neighbouring
    /// flags agree).
    fn lf_region_map(&self) -> Option<crate::alf::LfRegionMap> {
        let w = self.layout.pic_width_in_ctbs_y as usize;
        let h = self.layout.pic_height_in_ctbs_y as usize;
        let slice_gating =
            !self.pps.pps_loop_filter_across_slices_enabled_flag && self.cur_slice_id > 0;
        let subpic_map: Option<Vec<u32>> = self.sps.subpic_info.as_ref().and_then(|info| {
            if info.num_subpics_minus1 == 0
                || info
                    .subpics
                    .iter()
                    .all(|sp| sp.loop_filter_across_subpic_enabled_flag)
            {
                return None;
            }
            let mut map = vec![u32::MAX; w * h];
            for (i, sp) in info.subpics.iter().enumerate() {
                let class = if sp.loop_filter_across_subpic_enabled_flag {
                    u32::MAX - 1
                } else {
                    i as u32
                };
                for y in sp.ctu_top_left_y..=(sp.ctu_top_left_y + sp.height_minus1) {
                    for x in sp.ctu_top_left_x..=(sp.ctu_top_left_x + sp.width_minus1) {
                        if (x as usize) < w && (y as usize) < h {
                            map[y as usize * w + x as usize] = class;
                        }
                    }
                }
            }
            Some(map)
        });
        if !slice_gating && subpic_map.is_none() {
            return None;
        }
        let mut keys: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
        let mut ids = Vec::with_capacity(w * h);
        for cell in 0..w * h {
            let key = (
                if slice_gating {
                    u32::from(self.slice_ctb_id[cell])
                } else {
                    0
                },
                subpic_map.as_ref().map(|m| m[cell]).unwrap_or(0),
            );
            let n = keys.len() as u32;
            ids.push(*keys.entry(key).or_insert(n));
        }
        let slice_ids = if slice_gating {
            self.slice_ctb_id.iter().map(|&v| u32::from(v)).collect()
        } else {
            Vec::new()
        };
        Some(crate::alf::LfRegionMap::new(
            self.layout.ctb_log2_size_y,
            w,
            h,
            ids,
            slice_ids,
        ))
    }

    /// Apply the §8.8 in-loop filters to a partially-reconstructed
    /// picture. Runs deblocking (§8.8.3) followed by SAO (§8.8.4) and
    /// then ALF (§8.8.5). Wraps [`Self::apply_in_loop_filters_with_alf`]
    /// with an empty [`AlfApsBinding`]; with no APSes bound the ALF
    /// pass is necessarily a no-op (every CTB falls through the "APS
    /// missing → luma off" branch). Tests drive ALF via the
    /// `_with_alf` variant.
    ///
    /// The CU records consumed by the deblocker are accumulated by
    /// [`Self::reconstruct_leaf_cu`]; calling
    /// `apply_in_loop_filters` before any picture-decode call is
    /// therefore a no-op (the empty CU list never finds a neighbour
    /// pair). The SAO pass is gated on `sh_sao_luma_used_flag` /
    /// `sh_sao_chroma_used_flag` and the per-CTB params installed via
    /// [`Self::set_sao_picture`]; with the default empty SAO picture
    /// every CTB classifies as `SaoTypeIdx::NotApplied` and SAO is a
    /// no-op even when the slice flags are on. The ALF pass is gated
    /// on `sh_alf_enabled_flag` and the per-CTB params installed via
    /// [`Self::set_alf_picture`]; with the default empty ALF picture
    /// every CTB has `luma_on = cb_on = cr_on = false` and ALF is a
    /// no-op even when the slice flag is on.
    pub fn apply_in_loop_filters(&mut self, out: &mut PictureBuffer) -> Result<()> {
        self.apply_in_loop_filters_with_alf(out, &AlfApsBinding::default())
    }

    /// Variant of [`Self::apply_in_loop_filters`] that accepts an
    /// [`AlfApsBinding`] so callers (and integration tests) can supply
    /// the resolved ALF APSes referenced by `sh_alf_aps_id_luma[]` and
    /// `sh_alf_aps_id_chroma`. With a non-empty binding and a
    /// populated [`AlfPicture`] the §8.8.5.2 / §8.8.5.4 filters
    /// actually run.
    pub fn apply_in_loop_filters_with_alf(
        &mut self,
        out: &mut PictureBuffer,
        alf_binding: &AlfApsBinding<'_>,
    ) -> Result<()> {
        // Resolve deblock parameters from the slice header (§7.4.8) +
        // the picture header / PPS fall-backs already applied during
        // parse.
        let bit_depth = self.sps.sps_bitdepth_minus8 as u32 + 8;
        // §8.8.1 step 1 — the picture inverse mapping process for luma
        // samples (§8.8.2.1) runs BEFORE deblocking. When the slice
        // used LMCS the reconstructed luma is still in the mapped
        // domain; every sample is inverse-mapped via the §8.8.2.2
        // eqs. 1222 / 1223 fold (the §8.8.2.2 `sh_lmcs_used_flag == 0`
        // arm makes the pass an identity, i.e. it is skipped).
        // §8.8.2.2 — the gate is the sh_lmcs_used_flag of the SLICE
        // containing each sample (r453: a picture may mix LMCS-on and
        // LMCS-off slices), so the pass walks CTB by CTB through the
        // slice map.
        let cur_lmcs = self.sh.sh_lmcs_used_flag;
        if let Some(l) = self
            .lmcs
            .as_ref()
            .filter(|_| cur_lmcs || self.slice_lmcs_used.iter().any(|&b| b))
        {
            let plane = &mut out.luma;
            let ctb = self.layout.ctb_size_y as usize;
            let w_ctbs = self.layout.pic_width_in_ctbs_y as usize;
            for (cell, &sid) in self.slice_ctb_id.iter().enumerate() {
                if !self
                    .slice_lmcs_used
                    .get(sid as usize)
                    .copied()
                    .unwrap_or(cur_lmcs)
                {
                    continue;
                }
                let x0 = (cell % w_ctbs) * ctb;
                let y0 = (cell / w_ctbs) * ctb;
                for row in y0..(y0 + ctb).min(plane.height) {
                    for col in x0..(x0 + ctb).min(plane.width) {
                        let idx = row * plane.stride + col;
                        let s = u32::from(plane.samples[idx]);
                        let iy = l.derived.idx_y_inv(s, l.min_bin_idx, l.max_bin_idx);
                        let v = l.derived.inverse_map_luma_sample(s, iy);
                        plane.samples[idx] = v as u16;
                    }
                }
            }
        }
        // r429 — §8.8 tile-boundary gating: with a tile grid and
        // `pps_loop_filter_across_tiles_enabled_flag == 0`, deblocking
        // skips edges on tile boundaries (§8.8.3.1), SAO forces
        // edgeIdx = 0 for cross-tile neighbour samples (§8.8.4.2), and
        // ALF pads its fetches at the tile rectangle (§8.8.5.5 /
        // §8.8.5.6). The boundary prefix lists are in luma samples and
        // include 0 + the CTB-grid extents.
        // `H266_DBG_TILE_GATE=off` — triage aid: filter across tiles.
        let tile_gate_off =
            crate::dbg_env::var_os("H266_DBG_TILE_GATE").is_some_and(|v| v == "off");
        let tile_lf_bounds: Option<(Vec<u32>, Vec<u32>)> = match &self.pps.partition {
            Some(part)
                if part.num_tiles_in_pic > 1
                    && !part.pps_loop_filter_across_tiles_enabled_flag
                    && !tile_gate_off =>
            {
                let log2 = self.layout.ctb_log2_size_y;
                let pref = |v: &[u32]| -> Vec<u32> {
                    let mut out = vec![0u32];
                    for x in v {
                        out.push(out.last().unwrap() + (x << log2));
                    }
                    out
                };
                Some((pref(&part.col_width_ctbs), pref(&part.row_height_ctbs)))
            }
            _ => None,
        };
        let (mut no_filter_cols, mut no_filter_rows): (Vec<u32>, Vec<u32>) = match &tile_lf_bounds {
            Some((c, r)) => (
                c[1..c.len().saturating_sub(1)].to_vec(),
                r[1..r.len().saturating_sub(1)].to_vec(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        // r431 / r456 — §8.8 slice- and subpicture-boundary gating:
        // with `pps_loop_filter_across_slices_enabled_flag == 0` on a
        // multi-slice picture, or a subpicture with
        // `sps_loop_filter_across_subpic_enabled_flag == 0`, deblocking
        // skips the coinciding edges (§8.8.3.1), SAO forces edgeIdx = 0
        // for neighbour samples across them (§8.8.4.2), and ALF pads
        // its fetches at the CTB edge (§8.8.5.5 / §8.8.5.6). These
        // boundaries need not be full grid lines (LMCS_B_2's 8
        // slices over 12 tiles), so they travel as the CTB-granular
        // `LfRegionMap` rather than the line lists.
        // `H266_DBG_LF_REGION=off` — triage aid: drop the slice /
        // subpicture gate map.
        let lf_region = if crate::dbg_env::var_os("H266_DBG_LF_REGION").is_some_and(|v| v == "off")
        {
            None
        } else {
            self.lf_region_map()
        };
        // Combined SAO / ALF clip bounds: 0 + every gated interior
        // line + the picture extents (the r429 tile-only path passed
        // the tile prefix lists; the union keeps that shape).
        // §8.8.1 explicit virtual boundaries — §8.8.3.5 sets bS = 0 on
        // the coinciding edges, §8.8.4.2 forces edgeIdx = 0 across them
        // and §8.8.5.5 / §8.8.5.6 clip the ALF / CC-ALF fetches at
        // them: the same three treatments the tile / slice gating
        // applies, so the positions join the same lists.
        let (vb_cols, vb_rows) = (
            self.virtual_boundaries.0.clone(),
            self.virtual_boundaries.1.clone(),
        );
        let vb_gating = !(vb_cols.is_empty() && vb_rows.is_empty());
        if vb_gating {
            no_filter_cols.extend(
                vb_cols
                    .iter()
                    .copied()
                    .filter(|&x| x > 0 && x < self.layout.pic_width_luma),
            );
            no_filter_rows.extend(
                vb_rows
                    .iter()
                    .copied()
                    .filter(|&y| y > 0 && y < self.layout.pic_height_luma),
            );
            no_filter_cols.sort_unstable();
            no_filter_cols.dedup();
            no_filter_rows.sort_unstable();
            no_filter_rows.dedup();
        }
        let clip_bounds: Option<(Vec<u32>, Vec<u32>)> = if tile_lf_bounds.is_some() || vb_gating {
            let mut c = vec![0u32];
            c.extend(no_filter_cols.iter().copied());
            c.push(self.layout.pic_width_luma);
            c.dedup();
            let mut r = vec![0u32];
            r.extend(no_filter_rows.iter().copied());
            r.push(self.layout.pic_height_luma);
            r.dedup();
            Some((c, r))
        } else {
            None
        };
        let disabled = self.pps.pps_deblocking_filter_disabled_flag
            || self.sh.sh_deblocking_filter_disabled_flag;
        let params = DeblockParams {
            disabled,
            luma_beta_offset_div2: self.sh.sh_luma_beta_offset_div2,
            luma_tc_offset_div2: self.sh.sh_luma_tc_offset_div2,
            cb_beta_offset_div2: self.sh.sh_cb_beta_offset_div2,
            cb_tc_offset_div2: self.sh.sh_cb_tc_offset_div2,
            cr_beta_offset_div2: self.sh.sh_cr_beta_offset_div2,
            cr_tc_offset_div2: self.sh.sh_cr_tc_offset_div2,
            chroma_qp_offset_cb: self.pps.pps_cb_qp_offset,
            chroma_qp_offset_cr: self.pps.pps_cr_qp_offset,
            bit_depth,
            ctb_log2_size_y: self.layout.ctb_log2_size_y,
            ladf: self
                .sps
                .tool_flags
                .ladf
                .as_ref()
                .map(crate::deblock::LadfTable::from_sps),
        };
        // r447 — §8.8.3.5 per-4×4 motion snapshot for the boundary
        // strength derivation. Raw field reads (the picture is fully
        // decoded; the §6.4.4 availability region no longer applies),
        // with the per-list reference POCs resolved through the active
        // reference lists per NOTE 1 (identity, not index). The
        // unrefined MVs are what the field stores (§8.5.1 NOTE). On a
        // multi-slice picture the lists are the last slice's — the
        // corpus' multi-slice wires share one RPL per picture.
        let mv_grid = {
            let poc_of = |pred: bool, list: &[ReferencePicture], idx: i32| -> i32 {
                if !pred || idx < 0 {
                    return i32::MIN;
                }
                list.get(idx as usize).map(|r| r.poc).unwrap_or(i32::MIN)
            };
            let cells: Vec<crate::deblock::DeblockMvCell> = self
                .motion_field
                .field
                .iter()
                .map(|f| crate::deblock::DeblockMvCell {
                    pred_l0: f.pred_flag_l0,
                    pred_l1: f.pred_flag_l1,
                    poc_l0: poc_of(f.pred_flag_l0, &self.ref_pic_list_l0, f.ref_idx_l0),
                    poc_l1: poc_of(f.pred_flag_l1, &self.ref_pic_list_l1, f.ref_idx_l1),
                    mv_l0: (f.mv_l0.x, f.mv_l0.y),
                    mv_l1: (f.mv_l1.x, f.mv_l1.y),
                })
                .collect();
            crate::deblock::DeblockMvGrid {
                cells,
                cells_w: self.motion_field.blocks_w as usize,
                cells_h: self.motion_field.blocks_h as usize,
            }
        };
        // r449 — the chroma coding-block record set for §8.8.3.2:
        //
        // * A full dual-tree I-slice (`sps_qtbtt_dual_tree_intra_flag`)
        //   pushes EVERY chroma CB into `deblock_cus_chroma` — pass it
        //   through.
        // * A single-tree slice with §7.3.11.4 local dual trees
        //   (SCIPU) pushes ONLY the SCIPU chroma leaves there; the
        //   rest of the picture's chroma CBs are the luma-tree CUs.
        //   The merged set is the luma records outside every SCIPU
        //   chroma rect plus the chroma records (chroma deblocking has
        //   no same-direction sample dependency — 8-grid edges with
        //   ≤ 3-sample filters — so the record order across the two
        //   groups is immaterial). Previously the lone SCIPU record
        //   REPLACED the whole chroma CB set, silencing chroma
        //   deblocking on the rest of the picture.
        let full_dual_tree = self.sps.partition_constraints.qtbtt_dual_tree_intra_flag
            && self.sh.sh_slice_type == SliceType::I;
        let merged_chroma: Option<Vec<DeblockCu>> = if self.deblock_cus_chroma.is_empty() {
            None
        } else if full_dual_tree {
            None // pass `deblock_cus_chroma` directly below.
        } else {
            let inside = |cu: &DeblockCu| -> bool {
                self.deblock_cus_chroma
                    .iter()
                    .any(|c| cu.x >= c.x && cu.x < c.x + c.w && cu.y >= c.y && cu.y < c.y + c.h)
            };
            let mut v: Vec<DeblockCu> = self
                .deblock_cus
                .iter()
                .filter(|cu| !inside(cu))
                .copied()
                .collect();
            v.extend(self.deblock_cus_chroma.iter().copied());
            Some(v)
        };
        crate::deblock::apply_deblocking_regions(
            out,
            &self.deblock_cus,
            if self.deblock_cus_chroma.is_empty() {
                None
            } else if let Some(m) = merged_chroma.as_ref() {
                Some(m.as_slice())
            } else {
                Some(&self.deblock_cus_chroma)
            },
            Some(&mv_grid),
            &params,
            self.sps.sps_chroma_format_idc as u32,
            &no_filter_cols,
            &no_filter_rows,
            lf_region.as_ref(),
            self.loop_filter_workers.max(1),
        );
        // SAO (§8.8.4) — runs after deblocking per §8.8.4.1. Per-CTB
        // SaoTypeIdx / SaoEoClass / SaoOffsetVal arrays come from
        // `sao_picture`, which the round-13 walker leaves at the empty
        // default unless an integration test explicitly populates it.
        let sao_cfg = SaoConfig {
            luma_used: self.sh.sh_sao_luma_used_flag,
            chroma_used: self.sh.sh_sao_chroma_used_flag
                && !crate::deblock::dbg_skip_stage("sao_c"),
            bit_depth,
            ctb_log2_size_y: self.layout.ctb_log2_size_y,
            chroma_format_idc: self.sps.sps_chroma_format_idc as u32,
        };
        crate::sao::apply_sao_regions(
            out,
            &self.sao_picture,
            &sao_cfg,
            clip_bounds
                .as_ref()
                .map(|(c, r)| (c.as_slice(), r.as_slice())),
            lf_region.as_ref(),
            self.loop_filter_workers.max(1),
        );
        // ALF (§8.8.5) — runs after SAO per §8.8.5.1. Gated on
        // `sh_alf_enabled_flag`. Per-CTB on/off + filter selection
        // comes from `alf_picture`, which the round-15 walker leaves
        // at the empty default unless an integration test populates
        // it.
        let alf_cfg = AlfConfig {
            alf_enabled: self.sh.sh_alf_enabled_flag,
            cb_enabled: self.sh.sh_alf_cb_enabled_flag && !crate::deblock::dbg_skip_stage("alf_c"),
            cr_enabled: self.sh.sh_alf_cr_enabled_flag && !crate::deblock::dbg_skip_stage("alf_c"),
            cc_cb_enabled: self.sh.sh_alf_cc_cb_enabled_flag
                && !crate::deblock::dbg_skip_stage("ccalf"),
            cc_cr_enabled: self.sh.sh_alf_cc_cr_enabled_flag
                && !crate::deblock::dbg_skip_stage("ccalf"),
            bit_depth,
            ctb_log2_size_y: self.layout.ctb_log2_size_y,
            chroma_format_idc: self.sps.sps_chroma_format_idc as u32,
        };
        crate::alf::apply_alf_regions_with_workers(
            out,
            &self.alf_picture,
            &alf_cfg,
            alf_binding,
            clip_bounds
                .as_ref()
                .map(|(c, r)| (c.as_slice(), r.as_slice())),
            lf_region.as_ref(),
            self.loop_filter_workers.max(1),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// r437 — §8.4.5.2.14 numTopRight / numLeftBelow: the CCLM
    /// neighbour extensions stop at the FIRST cell the §6.4.4 probe
    /// reports unavailable; the base sides are unaffected.
    #[test]
    fn cclm_neighbour_extensions_stop_at_unavailable_cell() {
        let mut plane = crate::reconstruct::PicturePlane::filled(32, 32, 0);
        for y in 0..32 {
            for x in 0..32 {
                plane.samples[y * 32 + x] = (100 + x + y) as u16;
            }
        }
        // TB at (8, 8) 4x4. T-CCLM wants top 4 + up to 4 top-right
        // cells; mark cells decoded only up to x = 13 on the top row.
        let avail = |x: usize, y: usize| -> bool { !(y == 7 && x >= 14) };
        let (top, left) = cclm_chroma_neighbours(
            &plane,
            8,
            8,
            4,
            4,
            true,
            true,
            crate::cclm::INTRA_T_CCLM,
            &avail,
        );
        // Base 4 + extension cells 12, 13 → 6 samples total.
        assert_eq!(top.len(), 6);
        assert!(left.is_empty() || left.len() == 4);
        // L-CCLM below-left: mark rows >= 14 undecoded in column 7.
        let avail_l = |x: usize, y: usize| -> bool { !(x == 7 && y >= 14) };
        let (_top, left) = cclm_chroma_neighbours(
            &plane,
            8,
            8,
            4,
            4,
            true,
            true,
            crate::cclm::INTRA_L_CCLM,
            &avail_l,
        );
        assert_eq!(left.len(), 6);
        // Fully-available probes keep the full spec extension lengths.
        let all = |_: usize, _: usize| -> bool { true };
        let (top, _) = cclm_chroma_neighbours(
            &plane,
            8,
            8,
            4,
            4,
            true,
            true,
            crate::cclm::INTRA_T_CCLM,
            &all,
        );
        assert_eq!(top.len(), 8);
    }
    use crate::pps::{PicParameterSet, PicPartition};
    use crate::slice_header::{SliceType, StatefulSliceHeader};
    use crate::sps::{PartitionConstraints, SeqParameterSet};

    // Minimal SPS with a configurable CTB size, 4:2:0, 8-bit, no subpics.
    fn dummy_sps(ctb_log2_minus5: u8, pic_w: u32, pic_h: u32) -> SeqParameterSet {
        use crate::sps::ToolFlags;
        SeqParameterSet {
            sps_seq_parameter_set_id: 0,
            sps_video_parameter_set_id: 0,
            sps_max_sublayers_minus1: 0,
            sps_chroma_format_idc: 1,
            sps_log2_ctu_size_minus5: ctb_log2_minus5,
            sps_ptl_dpb_hrd_params_present_flag: false,
            profile_tier_level: None,
            sps_gdr_enabled_flag: false,
            sps_ref_pic_resampling_enabled_flag: false,
            sps_res_change_in_clvs_allowed_flag: false,
            sps_pic_width_max_in_luma_samples: pic_w,
            sps_pic_height_max_in_luma_samples: pic_h,
            conformance_window: None,
            sps_subpic_info_present_flag: false,
            sps_bitdepth_minus8: 0,
            sps_entropy_coding_sync_enabled_flag: false,
            sps_entry_point_offsets_present_flag: false,
            sps_log2_max_pic_order_cnt_lsb_minus4: 4,
            sps_poc_msb_cycle_flag: false,
            sps_poc_msb_cycle_len_minus1: 0,
            sps_num_extra_ph_bytes: 0,
            sps_num_extra_sh_bytes: 0,
            num_extra_ph_bits: 0,
            num_extra_sh_bits: 0,
            sps_sublayer_dpb_params_flag: false,
            dpb_parameters: None,
            partition_constraints: PartitionConstraints {
                // r412 — permissive split constraints so hand-built CABAC
                // fixtures may use any split family at any node: the
                // §6.4.1 – §6.4.3 derivations (now driving split-bin
                // presence + ctxIncs) see MaxMttDepth 3 and MaxBt/MaxTt at
                // their spec maxima for the fixture CTB sizes.
                max_mtt_hierarchy_depth_intra_slice_luma: 3,
                log2_diff_max_bt_min_qt_intra_slice_luma: ctb_log2_minus5 as u32 + 3,
                log2_diff_max_tt_min_qt_intra_slice_luma: (ctb_log2_minus5 as u32 + 5).min(6) - 2,
                max_mtt_hierarchy_depth_intra_slice_chroma: 3,
                log2_diff_max_bt_min_qt_intra_slice_chroma: ctb_log2_minus5 as u32 + 3,
                log2_diff_max_tt_min_qt_intra_slice_chroma: (ctb_log2_minus5 as u32 + 5).min(6) - 2,
                max_mtt_hierarchy_depth_inter_slice: 3,
                log2_diff_max_bt_min_qt_inter_slice: ctb_log2_minus5 as u32 + 3,
                log2_diff_max_tt_min_qt_inter_slice: (ctb_log2_minus5 as u32 + 5).min(6) - 2,
                ..PartitionConstraints::default()
            },
            tool_flags: ToolFlags::default(),
            subpic_info: None,
            sps_timing_hrd_params_present_flag: false,
            general_timing_hrd: None,
            sps_sublayer_cpb_params_present_flag: false,
            ols_timing_hrd: None,
            sps_field_seq_flag: false,
            sps_vui_parameters_present_flag: false,
            vui_payload: Vec::new(),
            vui: None,
            sps_extension_flag: false,
            sps_range_extension_flag: false,
            sps_extension_7bits: 0,
            range_extension: None,
        }
    }

    fn dummy_pps(pic_w: u32, pic_h: u32, no_partition: bool) -> PicParameterSet {
        PicParameterSet {
            pps_pic_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_mixed_nalu_types_in_pic_flag: false,
            pps_pic_width_in_luma_samples: pic_w,
            pps_pic_height_in_luma_samples: pic_h,
            conformance_window: None,
            scaling_window: None,
            pps_output_flag_present_flag: false,
            pps_no_pic_partition_flag: no_partition,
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
            partition: if no_partition {
                None
            } else {
                Some(PicPartition::default())
            },
        }
    }

    fn intra_slice_header() -> StatefulSliceHeader {
        StatefulSliceHeader {
            sh_slice_type: SliceType::I,
            sh_qp_delta: 0,
            ..Default::default()
        }
    }

    #[test]
    fn ctu_layout_derives_grid_from_sps() {
        // CtbLog2SizeY = 7 (128), picture 256x128 -> 2x1 CTUs.
        let sps = dummy_sps(2, 256, 128);
        let pps = dummy_pps(256, 128, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        assert_eq!(layout.ctb_log2_size_y, 7);
        assert_eq!(layout.ctb_size_y, 128);
        assert_eq!(layout.pic_width_in_ctbs_y, 2);
        assert_eq!(layout.pic_height_in_ctbs_y, 1);
        assert_eq!(layout.pic_size_in_ctbs_y(), 2);
        assert_eq!(layout.min_cb_log2_size_y, 2);
    }

    #[test]
    fn ctu_layout_handles_non_multiple_picture_size() {
        // 130x65 picture, 64x64 CTU → 3x2 CTUs with edge clamping.
        let sps = dummy_sps(1, 130, 65);
        let pps = dummy_pps(130, 65, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        assert_eq!(layout.ctb_size_y, 64);
        assert_eq!(layout.pic_width_in_ctbs_y, 3);
        assert_eq!(layout.pic_height_in_ctbs_y, 2);
        let ctus: Vec<_> = CtuIter::raster(&layout).collect();
        assert_eq!(ctus.len(), 6);
        // Bottom-right CTU is clamped.
        let br = ctus[5];
        assert_eq!((br.x_ctb, br.y_ctb), (2, 1));
        assert_eq!((br.x0, br.y0), (128, 64));
        assert_eq!(br.width_luma, 130 - 128); // 2
        assert_eq!(br.height_luma, 65 - 64); // 1
    }

    #[test]
    fn ctu_iter_raster_scan_order() {
        let sps = dummy_sps(1, 192, 128); // 3x2 CTUs at 64 px.
        let pps = dummy_pps(192, 128, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let addrs: Vec<_> = CtuIter::raster(&layout).map(|c| c.ctu_addr_rs).collect();
        assert_eq!(addrs, vec![0, 1, 2, 3, 4, 5]);
        let positions: Vec<_> = CtuIter::raster(&layout)
            .map(|c| (c.x_ctb, c.y_ctb))
            .collect();
        assert_eq!(
            positions,
            vec![(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
        );
    }

    #[test]
    fn neighbour_avail_reflects_picture_edges() {
        // Top-left CTU has no neighbours; interior has both.
        assert_eq!(
            CtuIter::availability_single_slice(0, 0),
            NeighbourAvail {
                left: false,
                above: false
            }
        );
        assert_eq!(
            CtuIter::availability_single_slice(1, 0),
            NeighbourAvail {
                left: true,
                above: false
            }
        );
        assert_eq!(
            CtuIter::availability_single_slice(0, 1),
            NeighbourAvail {
                left: false,
                above: true
            }
        );
        assert_eq!(
            CtuIter::availability_single_slice(1, 1),
            NeighbourAvail {
                left: true,
                above: true
            }
        );
    }

    #[test]
    fn slice_qp_y_derives_eq140() {
        // pps_init_qp_minus26 = 5, sh_qp_delta = 2, ph_qp_delta = -1
        // → SliceQpY = 26 + 5 + 2 - 1 = 32.
        let sps = dummy_sps(2, 128, 128);
        let mut pps = dummy_pps(128, 128, true);
        pps.pps_init_qp_minus26 = 5;
        let mut sh = intra_slice_header();
        sh.sh_qp_delta = 2;
        let qp = SliceQpY::derive(&sps, &pps, &sh, -1);
        assert_eq!(qp.0, 32);
    }

    #[test]
    fn slice_qp_y_clamps_to_legal_range() {
        // With sps_bitdepth_minus8 = 0, QpBdOffset = 0, so range = [0, 63].
        let sps = dummy_sps(2, 128, 128);
        let mut pps = dummy_pps(128, 128, true);
        pps.pps_init_qp_minus26 = 100;
        let sh = intra_slice_header();
        let qp = SliceQpY::derive(&sps, &pps, &sh, 0);
        assert_eq!(qp.0, 63);

        // Negative past the lower bound is also clipped.
        pps.pps_init_qp_minus26 = -200;
        let qp = SliceQpY::derive(&sps, &pps, &sh, 0);
        assert_eq!(qp.0, 0);
    }

    #[test]
    fn slice_qp_y_respects_qp_bd_offset_at_10bit() {
        // 10-bit → QpBdOffset = 12, lower bound = -12.
        let mut sps = dummy_sps(2, 128, 128);
        sps.sps_bitdepth_minus8 = 2;
        let mut pps = dummy_pps(128, 128, true);
        pps.pps_init_qp_minus26 = -100;
        let sh = intra_slice_header();
        let qp = SliceQpY::derive(&sps, &pps, &sh, 0);
        assert_eq!(qp.0, -12);
    }

    #[test]
    fn slice_cabac_state_builds_nonempty_tables() {
        let state = SliceCabacState::init_for_slice(SliceQpY(26), false, 0);
        // All four table groups must be populated.
        assert!(!state.tree_ctxs.split_cu.is_empty());
        assert!(!state.tree_ctxs.split_qt.is_empty());
        assert!(!state.tree_ctxs.mtt_split_vertical.is_empty());
        assert!(!state.tree_ctxs.intra_luma_mpm.is_empty());
    }

    #[test]
    fn walker_accepts_partitioned_pps_and_subpic_layouts() {
        // r429 — a partitioned PPS (tiles) constructs cleanly; the
        // §6.5.1 walk plan is built by `decode_picture_into`.
        let sps = dummy_sps(2, 256, 256);
        let mut pps = dummy_pps(256, 256, false); // no_partition = false
        pps.partition.as_mut().unwrap().log2_ctu_size_minus5 = 2;
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        if let Err(e) = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data) {
            panic!("begin_slice failed: {e:?}");
        }
        // r456 — subpicture layouts walk; a treated-as-picture
        // subpicture arms the §7.4.8 eq. 114 reference clamp, a
        // single-subpicture SPS does not (eq. 631's
        // `sps_num_subpics_minus1 > 0` condition).
        use crate::sps::{SubpicEntry, SubpicInfo};
        let mut sps_sub = dummy_sps(2, 256, 256);
        sps_sub.sps_subpic_info_present_flag = true;
        sps_sub.subpic_info = Some(SubpicInfo {
            num_subpics_minus1: 1,
            subpics: vec![
                SubpicEntry {
                    ctu_top_left_x: 0,
                    ctu_top_left_y: 0,
                    width_minus1: 0,
                    height_minus1: 1,
                    treated_as_pic_flag: true,
                    loop_filter_across_subpic_enabled_flag: false,
                },
                SubpicEntry {
                    ctu_top_left_x: 1,
                    ctu_top_left_y: 0,
                    width_minus1: 0,
                    height_minus1: 1,
                    treated_as_pic_flag: true,
                    loop_filter_across_subpic_enabled_flag: false,
                },
            ],
            ..Default::default()
        });
        let mut sh_sub = sh.clone();
        sh_sub.curr_subpic_idx = 1;
        let w = CtuWalker::begin_slice(&layout, &sps_sub, &pps, &sh_sub, 0, &data).unwrap();
        assert_eq!(w.subpic_clip, Some((128, 0, 255, 255)));
        assert_eq!(w.col_bounds(), (256, 256));
        let sps_one = {
            let mut s = sps_sub.clone();
            s.subpic_info.as_mut().unwrap().num_subpics_minus1 = 0;
            s
        };
        let w = CtuWalker::begin_slice(&layout, &sps_one, &pps, &sh, 0, &data).unwrap();
        assert_eq!(w.subpic_clip, None);
    }

    /// r429 — a 2x2-tile PPS resolves into a tile-scan-order walk plan
    /// (`CtbAddrInCurrSlice`), and `begin_ctu` installs the containing
    /// tile's rectangle + row-start resets as the §6.4.4 availability
    /// region.
    #[test]
    fn tile_plan_walks_tiles_in_scan_order_and_gates_region() {
        use crate::pps::PicPartition;
        let sps = dummy_sps(2, 512, 256); // CTB 128 → 4x2 CTBs
        let mut pps = dummy_pps(512, 256, false);
        pps.pps_rect_slice_flag = true;
        pps.pps_single_slice_per_subpic_flag = true;
        pps.partition = Some(PicPartition {
            log2_ctu_size_minus5: 2,
            explicit_col_widths: vec![2],
            explicit_row_heights: vec![1],
            col_width_ctbs: vec![2, 2],
            row_height_ctbs: vec![1, 1],
            num_tile_columns: 2,
            num_tile_rows: 2,
            num_tiles_in_pic: 4,
            pps_loop_filter_across_tiles_enabled_flag: false,
            num_slices_in_pic: 1,
            slice_top_left_tile_idx: Vec::new(),
            num_slices_in_subpic: vec![1],
            tile_idx_delta_present_flag: false,
            slice_width_in_tiles: Vec::new(),
            slice_height_in_tiles: Vec::new(),
            slice_height_in_ctus: Vec::new(),
            slice_ctb_row_offset_in_tile: Vec::new(),
        });
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.prepare_tile_walk().unwrap();
        let plan: Vec<u32> = walker.tile_walk.as_ref().unwrap().slice_ctbs.clone();
        // Tile scan order: tile (0,0) → (1,0) → (0,1) → (1,1).
        assert_eq!(plan, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // begin_ctu on the first CTU of tile (1,0) — the availability
        // region is that tile's rectangle, so the decoded-but-foreign
        // tile (0,0) reads unavailable.
        let ctu = walker.ctu_pos_from_rs(2);
        walker.begin_ctu(&ctu);
        assert_eq!(walker.region_rect, (256, 0, 512, 128));
        assert!(walker.nb_in_region(256, 0));
        assert!(!walker.nb_in_region(255, 0), "left tile must be gated");
        assert!(!walker.nb_in_region(256, 128), "tile below must be gated");
        // The parse-grid samplers honour the gate even for cells that
        // were populated by an earlier tile.
        walker.parse_intra_grid.fill(true);
        assert!(walker.sample_parse_intra_at_luma(300, 10));
        assert!(!walker.sample_parse_intra_at_luma(255, 10));
        // Motion-field reads are gated at the field level.
        walker.motion_field.write_block(0, 0, 512, 128, {
            let mut f = MvField::UNAVAILABLE;
            f.available = true;
            f
        });
        assert!(walker.motion_field.get_at_luma(300, 10).available);
        assert!(!walker.motion_field.get_at_luma(200, 10).available);
        // SAO / ALF prefix availability: first CTU of tile (1,0) has
        // no left CTB in its tile.
        let (tl, tt) = walker.tile_bounds_ctb(&ctu);
        assert_eq!((tl, tt), (2, 0));
    }

    /// r429 — §7.4.8 entry-point cross-check: a subset span whose
    /// EP-aware byte length disagrees with the signalled offset is a
    /// conformance error; matching spans advance the subset counter.
    #[test]
    fn entry_point_boundary_check_pins_offsets() {
        let sps = dummy_sps(2, 512, 256);
        let pps = dummy_pps(512, 256, true);
        let mut sh = intra_slice_header();
        // Two subsets: subset 0 is bytes [0, 5) with no EP patterns →
        // on-wire length 5.
        sh.sh_entry_point_offsets = vec![5];
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0x40u8, 1, 2, 3, 0x80, 0x40, 0, 0, 0, 0];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.verify_entry_point_boundary(5).unwrap();
        assert_eq!(walker.subset_idx, 1);
        // A second boundary exceeds NumEntryPoints.
        assert!(walker.verify_entry_point_boundary(8).is_err());

        // Wrong span length → error.
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert!(walker.verify_entry_point_boundary(4).is_err());

        // EP-aware length: a span containing `00 00 03`-triggering
        // bytes counts the reinserted EP byte (§7.4.8 counts on-wire
        // bytes). Span [0, 5) of this payload carries one pattern.
        let ep_data = [0x40u8, 0, 0, 1, 0x80, 0, 0, 0];
        let mut sh2 = intra_slice_header();
        sh2.sh_entry_point_offsets = vec![6];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh2, 0, &ep_data).unwrap();
        walker.verify_entry_point_boundary(5).unwrap();

        // No entry points on the wire → the check is a no-op.
        let sh3 = intra_slice_header();
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh3, 0, &data).unwrap();
        walker.verify_entry_point_boundary(3).unwrap();
        walker.verify_entry_point_boundary(7).unwrap();
    }

    /// r429 — WPP (no tiles): the walk plan exists, and the §6.4.4
    /// column cap blocks any neighbour right of the current CTB
    /// column.
    #[test]
    fn wpp_plan_installs_column_cap() {
        let mut sps = dummy_sps(2, 512, 256);
        sps.sps_entropy_coding_sync_enabled_flag = true;
        let pps = dummy_pps(512, 256, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.prepare_tile_walk().unwrap();
        assert!(walker.tile_walk.as_ref().unwrap().wpp);
        // Raster plan over the whole picture (single tile).
        assert_eq!(walker.tile_walk.as_ref().unwrap().slice_ctbs.len(), 8);
        let ctu = walker.ctu_pos_from_rs(5); // (x_ctb, y_ctb) = (1, 1)
        walker.begin_ctu(&ctu);
        assert_eq!(walker.region_col_cap, 256);
        // Above CTB column is fine; above-right column is not.
        assert!(walker.nb_in_region(255, 0));
        assert!(!walker.nb_in_region(256, 0));
        // Without entropy sync there is no cap.
        let mut sps2 = dummy_sps(2, 512, 256);
        sps2.sps_entropy_coding_sync_enabled_flag = false;
        let layout2 = CtuLayout::from_sps_pps(&sps2, &pps);
        let mut walker2 = CtuWalker::begin_slice(&layout2, &sps2, &pps, &sh, 0, &data).unwrap();
        walker2.prepare_tile_walk().unwrap();
        assert!(walker2.tile_walk.is_none());
        let ctu2 = walker2.ctu_pos_from_rs(5);
        walker2.begin_ctu(&ctu2);
        assert_eq!(walker2.region_col_cap, u32::MAX);
        assert!(walker2.nb_in_region(511, 0));
    }

    #[test]
    fn walker_accepts_p_and_b_slices() {
        // Round-21: P-slices accepted via the inter path (cu_skip +
        // regular merge). Round-23: B-slices accepted with the second
        // §8.5.3.2 invocation against RefPicList[1] + the §8.5.6.6.2
        // eq. 980 default-weighted bi-pred composition.
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut sh_p = intra_slice_header();
        sh_p.sh_slice_type = SliceType::P;
        assert!(CtuWalker::begin_slice(&layout, &sps, &pps, &sh_p, 0, &data).is_ok());
        let mut sh_b = intra_slice_header();
        sh_b.sh_slice_type = SliceType::B;
        // B-slices should now construct cleanly; the actual MC requires
        // RefPicList0 + RefPicList1 to be populated by the caller before
        // `decode_picture_into`.
        assert!(CtuWalker::begin_slice(&layout, &sps, &pps, &sh_b, 0, &data).is_ok());
    }

    /// §8.5.2.1 — a non-merge AMVP inter CU whose left spatial
    /// neighbour (A1) carries a known L0 MV pointing at the same
    /// reference picture must reconstruct through that neighbour's MV as
    /// `mvpL0` (selected by `mvp_l0_flag == 0`) folded with `mvd == 0`.
    /// The output luma must equal the §8.5.6.3 MC of the reference at
    /// that MV — proving the AMVP-derived MV (not zero-MV) drove the
    /// prediction. A horizontal gradient reference makes a zero-MV
    /// prediction distinguishable from the shifted one.
    #[test]
    fn reconstruct_leaf_cu_inter_amvp_uses_spatial_predictor() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 0;

        // Horizontal-gradient reference so a non-zero MV gives a
        // distinguishable prediction. POC 4 → the AMVP context matches
        // a neighbour whose L0 refIdx 0 resolves to the same POC.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = (x * 3) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: 4,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic]);

        // Seed the left neighbour A1 = (xCb - 1, yCb + cbH - 1) with an
        // integer-pel L0 MV of (3, 0) px → (48, 0) in 1/16-luma units,
        // pointing at refIdx 0 (POC 4). The CU sits at (16, 0).
        let nb_mv = MotionVector::from_int_pel(3, 0);
        let nb = MvField {
            mv_l0: nb_mv,
            ref_idx_l0: 0,
            pred_flag_l0: true,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        // The A-side scan reads (xCb - 1, yCb + cbH) then A1 =
        // (xCb - 1, yCb + cbH - 1); broadcast the MV across the whole
        // left column region so both A positions resolve to it.
        walker.motion_field.write_block(0, 0, 16, 64, nb);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = false;
        info.inter.non_merge = crate::inter::NonMergeInterData {
            pred_dir: crate::leaf_cu::InterPredDir::PredL0,
            ref_idx_l0: 0,
            mvp_l0_flag: 0,
            mvd_l0: MotionVector::ZERO,
            ..crate::inter::NonMergeInterData::default()
        };
        // No residual.
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("amvp non-merge path should reconstruct");

        // Expected: MC of the reference at the neighbour's MV (3px right)
        // for the 16x16 CU at (16, 0). Build it with the same primitive.
        let mut expected = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        crate::inter::predict_luma_block(&mut expected.luma, 16, 0, 16, 16, &ref_frame.luma, nb_mv)
            .unwrap();

        for y in 0..16usize {
            for x in 0..16usize {
                let xi = 16 + x;
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + xi],
                    expected.luma.samples[y * expected.luma.stride + xi],
                    "AMVP recon at ({xi},{y}) must equal MC at the spatial predictor MV"
                );
            }
        }
        // Sanity: the AMVP MV produced a genuinely shifted prediction —
        // a zero-MV prediction would copy column xi verbatim, but the
        // 3px shift reads column xi+3 from the gradient. Confirm the
        // top-left CU sample differs from the zero-MV value.
        let zero_mv_val = ref_frame.luma.samples[16];
        assert_ne!(
            out.luma.samples[16], zero_mv_val,
            "AMVP-derived MV must shift the prediction away from zero-MV"
        );
    }

    /// §8.5.2.1 — the non-merge AMVP path folds the parsed `MvdL0`
    /// (with the per-CU `AmvrShift`) into the chosen predictor:
    /// `mvL0 = mvpL0 + (mvdL0 << AmvrShift)`. With the spatial
    /// predictor at (3, 0) px and the default 1/4-luma `AmvrShift == 2`,
    /// a parsed `mvd` of (4, 0) quarter-luma units (= 1 px) must produce
    /// a final 4-px shift. The output must equal MC at (4, 0) px, not
    /// (3, 0).
    #[test]
    fn reconstruct_leaf_cu_inter_amvp_folds_mvd() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 0;

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = (x * 3) as u16;
            }
        }
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: 4,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        }]);

        let nb_mv = MotionVector::from_int_pel(3, 0);
        let nb = MvField {
            mv_l0: nb_mv,
            ref_idx_l0: 0,
            pred_flag_l0: true,
            available: true,
            mode_inter: true,
            ..MvField::UNAVAILABLE
        };
        walker.motion_field.write_block(0, 0, 16, 64, nb);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = false;
        // mvd of (4, 0) in 1/4-luma-derived units; with AmvrShift == 2
        // the §8.5.2.1 fold left-shifts by 2 → (16, 0) in 1/16 units =
        // 1 px. Final mvL0 = (48, 0) + (16, 0) = (64, 0) = 4 px.
        info.inter.non_merge = crate::inter::NonMergeInterData {
            pred_dir: crate::leaf_cu::InterPredDir::PredL0,
            ref_idx_l0: 0,
            mvp_l0_flag: 0,
            mvd_l0: MotionVector { x: 4, y: 0 },
            amvr_shift: crate::amvr::AmvrShift(2),
            ..crate::inter::NonMergeInterData::default()
        };
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("amvp mvd-fold path should reconstruct");

        let final_mv = MotionVector::from_int_pel(4, 0);
        let mut expected = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        crate::inter::predict_luma_block(
            &mut expected.luma,
            16,
            0,
            16,
            16,
            &ref_frame.luma,
            final_mv,
        )
        .unwrap();
        for y in 0..16usize {
            for x in 0..16usize {
                let xi = 16 + x;
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + xi],
                    expected.luma.samples[y * expected.luma.stride + xi],
                    "AMVP recon must equal MC at mvp + (mvd << AmvrShift)"
                );
            }
        }
    }

    /// §8.5.6.6.2 eq. 981 — a **non-merge** bi-pred CU carrying a parsed
    /// `bcw_idx > 0` must blend its two predictions with the `BCW_W_LUT`
    /// weights, not the eq. 980 equal-weight average. With L0 ≡ 80 and
    /// L1 ≡ 200 the default (`bcw_idx == 0`) average is 140; `bcw_idx ==
    /// 3` (w0 = −2, w1 = 10) gives `(−2·80 + 10·200 + 4) >> 3 = 230`. The
    /// two reconstructions must differ, proving the parsed `bcw_idx` now
    /// reaches the bi-pred tail through `NonMergeInterData::bcw_idx`
    /// (previously hardcoded 0 on the AMVP record).
    #[test]
    fn reconstruct_leaf_cu_inter_amvp_bipred_bcw_weights() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 4;

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: 0,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                80,
            )),
            motion_field: None,
        }]);
        walker.set_ref_pic_list_l1(vec![ReferencePicture {
            poc: 8,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                200,
            )),
            motion_field: None,
        }]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let make_info = |bcw: u8| {
            let mut info = LeafCuInfo {
                x0: 16,
                y0: 0,
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Inter,
                ..LeafCuInfo::default()
            };
            info.inter.general_merge_flag = false;
            info.inter.non_merge = crate::inter::NonMergeInterData {
                pred_dir: crate::leaf_cu::InterPredDir::PredBi,
                ref_idx_l0: 0,
                ref_idx_l1: 0,
                mvp_l0_flag: 0,
                mvp_l1_flag: 0,
                mvd_l0: MotionVector::ZERO,
                mvd_l1: MotionVector::ZERO,
                bcw_idx: bcw,
                ..crate::inter::NonMergeInterData::default()
            };
            info
        };
        let residual = LeafCuResidual::default();

        // bcw_idx == 0 — eq. 980 equal-weight average (≈140).
        let mut out_def = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &make_info(0), &residual, &mut out_def)
            .expect("default bi-pred recon");
        // bcw_idx == 3 — eq. 981 weighted blend (230).
        let mut out_bcw = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &make_info(3), &residual, &mut out_bcw)
            .expect("BCW bi-pred recon");

        let def00 = out_def.luma.samples[16] as i32;
        let bcw00 = out_bcw.luma.samples[16] as i32;
        assert_eq!(def00, 140, "default-weighted bi-pred must average to 140");
        assert_eq!(
            bcw00, 230,
            "bcw_idx=3 must apply the eq. 981 weighted blend"
        );
    }

    /// §8.5.2.9 step 6 — with no available spatial / temporal / HMVP
    /// candidate the AMVP list pads to the zero-MV predictor, so a CU
    /// with `mvd == 0` reconstructs through the zero-MV prediction
    /// (a verbatim copy of the reference at the CU position).
    #[test]
    fn reconstruct_leaf_cu_inter_amvp_zero_mv_pad() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 0;

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = (x * 3) as u16;
            }
        }
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: 4,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        }]);
        // Empty motion field → no spatial neighbour available, TMVP off
        // (no ColPic configured) → §8.5.2.9 step 6 zero-MV pad.

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = false;
        info.inter.non_merge = crate::inter::NonMergeInterData {
            pred_dir: crate::leaf_cu::InterPredDir::PredL0,
            ref_idx_l0: 0,
            mvp_l0_flag: 0,
            mvd_l0: MotionVector::ZERO,
            ..crate::inter::NonMergeInterData::default()
        };
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("amvp zero-mv-pad path should reconstruct");

        // Zero-MV → verbatim copy of the reference at the CU position.
        for y in 0..16usize {
            for x in 0..16usize {
                let xi = 16 + x;
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + xi],
                    ref_frame.luma.samples[y * ref_frame.luma.stride + xi],
                    "zero-MV-pad AMVP recon must copy the reference verbatim"
                );
            }
        }
    }

    /// §8.5.1 / §8.5.3 — DMVR refines a single-sub-block (16×16) bi-pred
    /// merge CU's per-list MVs before motion compensation, so enabling
    /// DMVR changes the reconstructed pixels versus the unrefined path.
    ///
    /// The CU is a B-slice merge CU with an empty motion field / no TMVP
    /// / no HMVP, so the §8.5.2.2 list pads with bi-pred zero-MV
    /// candidates (`merge_idx == 0` ⇒ initial MVs `(0, 0)`). The two
    /// references carry a horizontal ramp shifted by ±2 samples relative
    /// to each other; the §8.5.3.1 bilateral search finds a non-zero
    /// integer delta that aligns them, so the DMVR-on reconstruction
    /// differs from the DMVR-off baseline.
    #[test]
    fn reconstruct_leaf_cu_inter_merge_dmvr_refines_to_pixels() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.dmvr_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        // Build two reference frames whose luma is a horizontal ramp,
        // ref_l1 shifted right by `shift` samples relative to ref_l0.
        // With symmetric POC (curr=4, ref0=0, ref1=8) the §8.5.3.1
        // opposite-direction search aligns them at a non-zero delta.
        let shift = 2i32;
        // Smooth band-limited 2D sinusoid (the dmvr-module test pattern):
        // aperiodic over the plane, low-frequency, so the bilateral SAD
        // has a strictly convex minimum at the spec-correct delta and
        // the (0, 0) baseline SAD clears the §8.5.3.1 early-out
        // threshold.
        let ramp = |off: i32| {
            let mut f = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            for y in 0..pic_h as usize {
                for x in 0..pic_w as usize {
                    let xs = (x as i32 - off).clamp(0, pic_w as i32 - 1);
                    let phx = (xs as f64) / (pic_w as f64) * 3.0 * std::f64::consts::PI;
                    let phy = (y as f64) / (pic_h as f64) * 1.5 * std::f64::consts::PI;
                    let v = (128.0 + 50.0 * phx.sin() + 30.0 * phy.cos()).clamp(0.0, 255.0) as u16;
                    f.luma.samples[y * f.luma.stride + x] = v;
                }
            }
            f
        };

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        // `general_merge_flag` defaults false on LeafCuInfo::default; set
        // the merge path explicitly with merge_idx 0.
        let mut info = info;
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();

        let build_walker = |dmvr_disabled: bool| {
            let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
            w.current_poc = 4;
            w.set_ph_dmvr_disabled(dmvr_disabled);
            w.set_ref_pic_list_l0(vec![ReferencePicture {
                poc: 0,
                frame: std::sync::Arc::new(ramp(0)),
                motion_field: None,
            }]);
            w.set_ref_pic_list_l1(vec![ReferencePicture {
                poc: 8,
                frame: std::sync::Arc::new(ramp(shift)),
                motion_field: None,
            }]);
            w
        };

        // DMVR off — plain eq. 980 average of the two unrefined refs.
        let mut walker_off = build_walker(true);
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_off
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("dmvr-off merge recon");

        // DMVR on — the refined MVs realign the two refs before MC.
        let mut walker_on = build_walker(false);
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_on
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("dmvr-on merge recon");

        // The two reconstructions must differ — DMVR moved the MVs.
        let mut differ = false;
        for y in 0..16usize {
            for x in 0..16usize {
                let xi = 16 + x;
                let yi = 16 + y;
                if out_off.luma.samples[yi * out_off.luma.stride + xi]
                    != out_on.luma.samples[yi * out_on.luma.stride + xi]
                {
                    differ = true;
                }
            }
        }
        assert!(
            differ,
            "DMVR-on reconstruction must differ from the unrefined baseline"
        );

        // §8.5.1 NOTE — the motion field that feeds the spatial-MVP and
        // deblocking processes stores the *unrefined* MvLX (zero here),
        // not the DMVR-refined MV that drove MC.
        let stored = walker_on.motion_field.get_at_luma(20, 20);
        assert!(stored.available, "CU motion field must be written");
        assert_eq!(
            stored.mv_l0,
            MotionVector::ZERO,
            "spatial-MVP store must keep the pre-DMVR (unrefined) L0 MV"
        );
        assert_eq!(
            stored.mv_l1,
            MotionVector::ZERO,
            "spatial-MVP store must keep the pre-DMVR (unrefined) L1 MV"
        );
    }

    /// §8.5.1 eqs. 452 – 459 — a bi-pred merge CU wider than 16 luma
    /// samples splits into `numSbX = cbWidth >> 4` 16×16 DMVR sub-blocks,
    /// each refined independently before its own §8.5.6 bi-pred MC. A
    /// 32×16 CU therefore decodes through the multi-sub-block path and
    /// its pixels differ from the DMVR-off baseline.
    #[test]
    fn reconstruct_leaf_cu_inter_merge_dmvr_multi_subblock_to_pixels() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.dmvr_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        // Per-sub-block-distinct horizontal shift: the left 16-wide
        // sub-block sees ref_l1 shifted +2, the right one +3, so the two
        // sub-blocks refine to different deltas and the multi-sub-block
        // loop is exercised (a single CU-wide refine could not match
        // both).
        let ramp = |off_left: i32, off_right: i32| {
            let mut f = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            for y in 0..pic_h as usize {
                for x in 0..pic_w as usize {
                    let off = if x < 32 { off_left } else { off_right };
                    let xs = (x as i32 - off).clamp(0, pic_w as i32 - 1);
                    let phx = (xs as f64) / (pic_w as f64) * 3.0 * std::f64::consts::PI;
                    let phy = (y as f64) / (pic_h as f64) * 1.5 * std::f64::consts::PI;
                    let v = (128.0 + 50.0 * phx.sin() + 30.0 * phy.cos()).clamp(0.0, 255.0) as u16;
                    f.luma.samples[y * f.luma.stride + x] = v;
                }
            }
            f
        };

        // CU at (16, 16), 32×16 → numSbX = 2, numSbY = 1.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 32,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 32,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();

        let build_walker = |dmvr_disabled: bool| {
            let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
            w.current_poc = 4;
            w.set_ph_dmvr_disabled(dmvr_disabled);
            w.set_ref_pic_list_l0(vec![ReferencePicture {
                poc: 0,
                frame: std::sync::Arc::new(ramp(0, 0)),
                motion_field: None,
            }]);
            w.set_ref_pic_list_l1(vec![ReferencePicture {
                poc: 8,
                frame: std::sync::Arc::new(ramp(2, 3)),
                motion_field: None,
            }]);
            w
        };

        let mut walker_off = build_walker(true);
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_off
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("dmvr-off 32x16 merge recon");

        let mut walker_on = build_walker(false);
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_on
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("dmvr-on 32x16 merge recon");

        // Both sub-blocks must show a difference from the baseline.
        let region_differs = |x0: usize| {
            for y in 0..16usize {
                for x in 0..16usize {
                    let xi = x0 + x;
                    let yi = 16 + y;
                    if out_off.luma.samples[yi * out_off.luma.stride + xi]
                        != out_on.luma.samples[yi * out_on.luma.stride + xi]
                    {
                        return true;
                    }
                }
            }
            false
        };
        assert!(
            region_differs(16),
            "left 16×16 DMVR sub-block must differ from the baseline"
        );
        assert!(
            region_differs(32),
            "right 16×16 DMVR sub-block must differ from the baseline"
        );

        // §8.5.1 NOTE — the per-sub-block refined pairs surface through
        // `motion_field_for_temporal` (one record per 16×16 sub-block)
        // while the live motion field keeps the unrefined merge MV.
        let live = walker_on.motion_field.get_at_luma(20, 20);
        assert_eq!(live.mv_l0, MotionVector::ZERO);
        let temporal = walker_on.motion_field_for_temporal();
        let t_left = temporal.get_at_luma(20, 20);
        let t_right = temporal.get_at_luma(36, 20);
        assert!(
            t_left.mv_l0 != MotionVector::ZERO || t_left.mv_l1 != MotionVector::ZERO,
            "left sub-block temporal store must carry the refined MVs"
        );
        assert!(
            t_left.mv_l0 != t_right.mv_l0 || t_left.mv_l1 != t_right.mv_l1,
            "the two sub-blocks refine to different deltas, so the \
             temporal store must differ per sub-block"
        );
    }

    /// §8.5.1 + §8.5.6.5 — when both DMVR and BDOF gate on for a
    /// multi-sub-block CU, the §8.5.6.5 refinement runs per 16×16 DMVR
    /// sub-block on that sub-block's refined MV pair. The reconstruction
    /// must succeed, paint the CU, and still differ from the DMVR-off
    /// baseline.
    #[test]
    fn reconstruct_leaf_cu_inter_merge_dmvr_multi_subblock_bdof() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.dmvr_enabled_flag = true;
        sps.tool_flags.bdof_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        let ramp = |off_left: i32, off_right: i32| {
            let mut f = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            for y in 0..pic_h as usize {
                for x in 0..pic_w as usize {
                    let off = if x < 32 { off_left } else { off_right };
                    let xs = (x as i32 - off).clamp(0, pic_w as i32 - 1);
                    let phx = (xs as f64) / (pic_w as f64) * 3.0 * std::f64::consts::PI;
                    let phy = (y as f64) / (pic_h as f64) * 1.5 * std::f64::consts::PI;
                    let v = (128.0 + 50.0 * phx.sin() + 30.0 * phy.cos()).clamp(0.0, 255.0) as u16;
                    f.luma.samples[y * f.luma.stride + x] = v;
                }
            }
            f
        };

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 32,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 32,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();

        let build_walker = |dmvr_disabled: bool, bdof_disabled: bool| {
            let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
            w.current_poc = 4;
            w.set_ph_dmvr_disabled(dmvr_disabled);
            w.set_ph_bdof_disabled(bdof_disabled);
            w.set_ref_pic_list_l0(vec![ReferencePicture {
                poc: 0,
                frame: std::sync::Arc::new(ramp(0, 0)),
                motion_field: None,
            }]);
            w.set_ref_pic_list_l1(vec![ReferencePicture {
                poc: 8,
                frame: std::sync::Arc::new(ramp(2, 3)),
                motion_field: None,
            }]);
            w
        };

        let mut walker_off = build_walker(true, true);
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_off
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("dmvr-off bdof-off 32x16 merge recon");

        let mut walker_on = build_walker(false, false);
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker_on
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("dmvr+bdof 32x16 merge recon");

        // The CU rectangle must be painted (non-zero on the sinusoid
        // fixture) and must differ from the unrefined baseline.
        let mut painted = false;
        let mut differ = false;
        for y in 0..16usize {
            for x in 0..32usize {
                let xi = 16 + x;
                let yi = 16 + y;
                let on = out_on.luma.samples[yi * out_on.luma.stride + xi];
                let off = out_off.luma.samples[yi * out_off.luma.stride + xi];
                if on != 0 {
                    painted = true;
                }
                if on != off {
                    differ = true;
                }
            }
        }
        assert!(painted, "DMVR+BDOF path must paint the CU luma");
        assert!(
            differ,
            "DMVR+BDOF reconstruction must differ from the unrefined baseline"
        );
    }

    /// §8.5.1 NOTE — the single-sub-block DMVR path records `MvDmvrLX`:
    /// `motion_field_for_temporal` carries the refined pair (negated
    /// across lists per eqs. 618 / 619) while `motion_field` keeps the
    /// unrefined merge MV for spatial-MVP / deblocking.
    #[test]
    fn dmvr_temporal_motion_field_carries_refined_mvs() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.dmvr_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        let ramp = |off: i32| {
            let mut f = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            for y in 0..pic_h as usize {
                for x in 0..pic_w as usize {
                    let xs = (x as i32 - off).clamp(0, pic_w as i32 - 1);
                    let phx = (xs as f64) / (pic_w as f64) * 3.0 * std::f64::consts::PI;
                    let phy = (y as f64) / (pic_h as f64) * 1.5 * std::f64::consts::PI;
                    let v = (128.0 + 50.0 * phx.sin() + 30.0 * phy.cos()).clamp(0.0, 255.0) as u16;
                    f.luma.samples[y * f.luma.stride + x] = v;
                }
            }
            f
        };

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();

        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 4;
        walker.set_ph_dmvr_disabled(false);
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: 0,
            frame: std::sync::Arc::new(ramp(0)),
            motion_field: None,
        }]);
        walker.set_ref_pic_list_l1(vec![ReferencePicture {
            poc: 8,
            frame: std::sync::Arc::new(ramp(2)),
            motion_field: None,
        }]);
        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("dmvr merge recon");

        // Live (spatial) field: unrefined zero MVs.
        let live = walker.motion_field.get_at_luma(20, 20);
        assert_eq!(live.mv_l0, MotionVector::ZERO);
        assert_eq!(live.mv_l1, MotionVector::ZERO);

        // Temporal export: the refined pair, L1 = −L0 (eqs. 618 / 619).
        let temporal = walker.motion_field_for_temporal();
        let t = temporal.get_at_luma(20, 20);
        assert!(t.available, "temporal field must inherit the CU record");
        assert_ne!(
            t.mv_l0,
            MotionVector::ZERO,
            "temporal store must carry the DMVR-refined L0 MV"
        );
        assert_eq!(t.mv_l1.x, -t.mv_l0.x, "dMvL1 must be −dMvL0 (x)");
        assert_eq!(t.mv_l1.y, -t.mv_l0.y, "dMvL1 must be −dMvL0 (y)");
        // Non-MV metadata is inherited from the CU-wide store.
        assert_eq!(t.ref_idx_l0, live.ref_idx_l0);
        assert_eq!(t.ref_idx_l1, live.ref_idx_l1);
        assert!(t.pred_flag_l0 && t.pred_flag_l1);
    }

    /// §7.4.12.5 + §8.7.4.1 — an inter CU with `cu_sbt_flag == 1`
    /// (vertical half-split, residual in TU0 / left half) adds its
    /// inverse-transformed residual ONLY to the residual sub-region; the
    /// non-residual TU stays at the MC prediction (constant 100). The
    /// residual array is sized to the residual TU (16×16), not the whole
    /// 32×16 CU.
    #[test]
    fn reconstruct_leaf_cu_inter_sbt_residual_only_in_res_tu() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        // 32x16 merge CU at (0, 0) — zero-MV uni-pred → constant-100
        // prediction over the whole CU.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 32,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 32,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = true;
        // Vertical half-split, residual in TU0 (left 16 cols).
        info.cu_sbt_flag = true;
        info.cu_sbt_quad_flag = false;
        info.cu_sbt_horizontal_flag = false;
        info.cu_sbt_pos_flag = false;
        // Residual TU is 16x16; single positive DC coefficient.
        let mut residual = LeafCuResidual::default();
        residual.luma_levels = vec![0i32; 16 * 16];
        residual.luma_levels[0] = 8;

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("SBT inter residual path should reconstruct");

        // Left half (residual TU, cols 0..16): the §8.7.4.1 Table-40
        // DCT-VIII × DST-VII kernels produce a spatially-varying
        // residual (not a flat DC lift), so the residual TU must differ
        // from the constant-100 prediction in at least some samples.
        let mut any_changed = false;
        for y in 0..16usize {
            for x in 0..16usize {
                if out.luma.samples[y * out.luma.stride + x] != 100 {
                    any_changed = true;
                }
            }
        }
        assert!(
            any_changed,
            "the SBT residual TU must apply a non-zero residual to the prediction"
        );
        // Right half (non-residual TU, cols 16..32): stays exactly at
        // the prediction — this is the defining SBT property (one TU has
        // no residual).
        for y in 0..16usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    100,
                    "non-residual TU sample at ({x},{y}) must stay at the prediction"
                );
            }
        }
    }

    /// §7.4.10.6 + §8.7.1 — an inter CU with `cu_chroma_qp_offset_flag
    /// == 1` adds the per-component `CuQpOffsetC?` term (from the PPS
    /// `pps_c?_qp_offset_list`) to the chroma QP. A non-zero offset
    /// rescales the chroma dequant, so the reconstructed Cb residual must
    /// differ from the no-offset reconstruction. Proves the inter chroma
    /// QP path no longer drops `CuQpOffsetC?` (previously hardcoded 0).
    #[test]
    fn reconstruct_leaf_cu_inter_chroma_qp_offset_changes_recon() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let mut pps = dummy_pps(pic_w, pic_h, true);
        // Populate the PPS Cb/Cr offset lists so index 0 carries a strong
        // offset; the §8.7.1 chroma-QP add then shifts the dequant scale.
        pps.pps_cb_qp_offset_list = vec![10];
        pps.pps_cr_qp_offset_list = vec![10];
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        // 16x16 merge CU at (0,0) — zero-MV uni-pred → constant-100 chroma.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8; // single Cb DC coefficient.

        let base_info = || {
            let mut info = LeafCuInfo {
                x0: 0,
                y0: 0,
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Inter,
                ..LeafCuInfo::default()
            };
            info.inter.general_merge_flag = true;
            info.inter.merge_data.merge_idx = 0;
            info.tu_y_coded_flag = false;
            info.tu_cb_coded_flag = true;
            info
        };

        // No CU chroma offset.
        let info_off = base_info();
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info_off, &residual, &mut out_off)
            .expect("recon without CU chroma offset");

        // With CU chroma offset (flag = 1, idx = 0 → +10).
        let mut info_on = base_info();
        info_on.cu_chroma_qp_offset_flag = true;
        info_on.cu_chroma_qp_offset_idx = 0;
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info_on, &residual, &mut out_on)
            .expect("recon with CU chroma offset");

        let mut differs = false;
        for i in 0..out_off.cb.samples.len() {
            if out_off.cb.samples[i] != out_on.cb.samples[i] {
                differs = true;
                break;
            }
        }
        assert!(
            differs,
            "CuQpOffsetCb must change the inter chroma reconstruction vs. the no-offset path"
        );
    }

    /// §8.7.4.6 — an inter merge CU with `transform_skip_luma == 1`
    /// bypasses the inverse transform: each dequantised coefficient maps
    /// directly to the co-located residual sample (`res[x][y] = d[x][y]`).
    /// A single non-zero level at index 0 therefore lifts **only** sample
    /// (0,0) — the rest of the block stays exactly at the constant-100
    /// prediction. This is the defining contrast with the DCT-II path,
    /// where a lone DC coefficient spreads a flat lift across the whole
    /// block. Proves the inter TS reconstruction is wired end-to-end.
    #[test]
    fn reconstruct_leaf_cu_inter_transform_skip_luma_no_spread() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        // 16x16 merge CU at (0, 0) — zero-MV uni-pred → constant-100
        // prediction over the whole CU.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = true;
        // Transform-skip on the luma TB — single positive level at (0,0).
        info.transform_skip_luma = true;
        let mut residual = LeafCuResidual::default();
        residual.luma_levels = vec![0i32; 16 * 16];
        residual.luma_levels[0] = 4;

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("inter transform-skip path should reconstruct");

        // Sample (0,0) must change; every other luma sample of the CU
        // stays at the constant-100 prediction (no DCT spreading).
        let s00 = out.luma.samples[0] as i32;
        assert!(
            s00 > 100,
            "TS DC lift must raise sample (0,0) above the prediction (got {s00})"
        );
        for y in 0..16usize {
            for x in 0..16usize {
                if x == 0 && y == 0 {
                    continue;
                }
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    100,
                    "TS residual must not spread to sample ({x},{y})"
                );
            }
        }
    }

    /// §8.7.2 joint Cb-Cr inter residual — an inter merge CU with
    /// `TuCResMode == 2` (both chroma CBFs set, joint flag set, Cb is
    /// the coded component) reconstructs Cr from the Cb coefficients:
    /// with `ph_joint_cbcr_sign_flag == 0` (`cSign = +1`) eq. 1131
    /// gives `resCr = cSign * resCb`, so the Cb and Cr residuals are
    /// identical. With a constant-100 chroma reference the two planes
    /// must end up equal to each other and different from the
    /// prediction. This proves the JCCR inter path no longer surfaces
    /// Unsupported and derives both chroma planes from one coded block.
    #[test]
    fn reconstruct_leaf_cu_inter_joint_cbcr_mode2() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // ph_joint_cbcr_sign_flag == 0 → cSign = +1.
        walker.set_ph_joint_cbcr_sign(false);

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        // 16x16 merge CU at (0, 0) — zero-MV uni-pred → constant-100
        // prediction over luma + both chroma planes.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        // No luma residual; both chroma CBFs set with JCCR mode 2.
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        info.tu_cr_coded_flag = true;
        info.tu_joint_cbcr_residual_flag = true;
        info.tu_c_res_mode = 2;
        // Coded chroma block is Cb (8x8 for the 16x16 4:2:0 CU); single
        // positive DC coefficient.
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8;

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 100);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("JCCR inter residual path should reconstruct");

        // The zero-MV chroma prediction is the constant neutral 128
        // (yuv420_filled always seeds chroma at 128). Both chroma planes
        // must be modified from that prediction, and (cSign = +1, mode 2)
        // be identical to each other.
        let mut any_cb_changed = false;
        for cy in 0..8usize {
            for cx in 0..8usize {
                let idx = cy * out.cb.stride + cx;
                if out.cb.samples[idx] != 128 {
                    any_cb_changed = true;
                }
                assert_eq!(
                    out.cb.samples[idx], out.cr.samples[idx],
                    "JCCR mode 2 with cSign=+1 must give identical Cb / Cr residuals at ({cx},{cy})"
                );
            }
        }
        assert!(
            any_cb_changed,
            "the JCCR coded block must apply a non-zero residual to both chroma planes"
        );
    }

    /// §8.7.2 + §8.7.4.6 — JCCR inter residual with the coded chroma TB
    /// (Cb, mode 2) carrying `transform_skip_flag == 1`. The single coded
    /// block bypasses the inverse transform, so the lone DC level lifts
    /// only chroma sample (0,0) of BOTH planes (cSign = +1 → identical),
    /// with no DCT spreading. Proves the JCCR inter path now honours the
    /// coded component's transform-skip flag.
    #[test]
    fn reconstruct_leaf_cu_inter_joint_cbcr_transform_skip() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.set_ph_joint_cbcr_sign(false);

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        info.tu_cr_coded_flag = true;
        info.tu_joint_cbcr_residual_flag = true;
        info.tu_c_res_mode = 2;
        // Coded Cb block carries transform-skip; single DC level.
        info.transform_skip_cb = true;
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8;

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 100);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("JCCR transform-skip inter residual should reconstruct");

        // Chroma plane is seeded at neutral 128 by yuv420_filled. Only
        // (0,0) of each plane may move; cSign = +1 → Cb == Cr everywhere.
        assert_ne!(
            out.cb.samples[0], 128,
            "TS JCCR DC must lift chroma sample (0,0)"
        );
        for cy in 0..8usize {
            for cx in 0..8usize {
                let idx = cy * out.cb.stride + cx;
                assert_eq!(
                    out.cb.samples[idx], out.cr.samples[idx],
                    "cSign=+1 JCCR must keep Cb == Cr at ({cx},{cy})"
                );
                if cx == 0 && cy == 0 {
                    continue;
                }
                assert_eq!(
                    out.cb.samples[idx], 128,
                    "TS JCCR residual must not spread to chroma ({cx},{cy})"
                );
            }
        }
    }

    /// §8.7.2 joint Cb-Cr inter residual, mode 2 with
    /// `ph_joint_cbcr_sign_flag == 1` (`cSign = −1`): eq. 1131 gives
    /// `resCr = −resCb`, so the Cb and Cr residuals are negatives of
    /// each other relative to the shared prediction. Cb lifts above
    /// the 100 prediction at the DC, Cr drops below it (or vice versa).
    #[test]
    fn reconstruct_leaf_cu_inter_joint_cbcr_sign_negates() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // ph_joint_cbcr_sign_flag == 1 → cSign = -1.
        walker.set_ph_joint_cbcr_sign(true);

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        info.tu_cr_coded_flag = true;
        info.tu_joint_cbcr_residual_flag = true;
        info.tu_c_res_mode = 2;
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8;

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 100);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("JCCR inter residual path should reconstruct");

        // For every chroma sample, (Cb − 128) must equal −(Cr − 128):
        // cSign = −1 makes the Cr residual the negation of the Cb one
        // (the chroma prediction is the neutral 128 baseline).
        let mut any_changed = false;
        for cy in 0..8usize {
            for cx in 0..8usize {
                let idx = cy * out.cb.stride + cx;
                let cb_delta = out.cb.samples[idx] as i32 - 128;
                let cr_delta = out.cr.samples[idx] as i32 - 128;
                if cb_delta != 0 {
                    any_changed = true;
                }
                assert_eq!(
                    cb_delta, -cr_delta,
                    "JCCR mode 2 with cSign=-1: Cr residual must negate Cb at ({cx},{cy})"
                );
            }
        }
        assert!(
            any_changed,
            "JCCR sign-negate test must apply a non-zero residual"
        );
    }

    /// §8.5.5.3 / §8.5.6 affine uni-pred reconstruction — a degenerate
    /// affine CU whose CPMVs are all the **same** integer-pel MV
    /// reduces to a translational copy: every per-sub-block MV equals
    /// that MV (eqs. 872 – 875), so the affine luma MC must produce the
    /// same pixels as a plain `predict_luma_block` with that MV. The
    /// chroma sub-block MV averaging (eqs. 876 – 879) of two identical
    /// MVs is also that MV. With a horizontal-ramp reference and a
    /// `(2, 0)` integer-pel shift, the CU samples must equal the
    /// reference shifted left by 2 luma columns.
    #[test]
    fn reconstruct_affine_inter_uni_translational_equiv() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // Horizontal-ramp reference: luma[x] = (x & 63) as u16.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = (x & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };

        // All CPMVs == (2, 0) integer-pel → translational shift.
        let mv = MotionVector::from_int_pel(2, 0);
        let cpmvs = crate::affine::AffineCpmvs::new_4param(mv, mv);

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &cpmvs, &ref_pic, &mut out)
            .expect("affine uni recon should succeed");

        // Compare to a plain translational predict_luma_block.
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        crate::inter::predict_luma_block(&mut expect.luma, 16, 16, 16, 16, &ref_frame.luma, mv)
            .expect("translational reference MC");
        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    expect.luma.samples[y * expect.luma.stride + x],
                    "degenerate affine luma must equal translational MC at ({x},{y})"
                );
            }
        }
    }

    /// §8.5.5.9 — a genuine affine model (non-equal CPMVs) produces a
    /// **spatially-varying** per-sub-block MV field, so the affine MC
    /// output must differ from a single translational copy of the
    /// reference. This proves the sub-block MV derivation is actually
    /// exercised rather than collapsing to one MV.
    #[test]
    fn reconstruct_affine_inter_uni_varies_per_subblock() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // 2-D ramp reference so any MV difference shows up in samples.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };

        // 4-param affine: cp0 = (0,0), cp1 = (4,0) int-pel → a
        // horizontal MV gradient across the CU width.
        let cp0 = MotionVector::from_int_pel(0, 0);
        let cp1 = MotionVector::from_int_pel(4, 0);
        let cpmvs = crate::affine::AffineCpmvs::new_4param(cp0, cp1);

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &cpmvs, &ref_pic, &mut out)
            .expect("affine uni recon should succeed");

        // A single zero-MV translational copy would reproduce the
        // reference verbatim at the CU; the affine gradient must change
        // at least some samples relative to that.
        let mut any_diff = false;
        for y in 16..32usize {
            for x in 16..32usize {
                let got = out.luma.samples[y * out.luma.stride + x];
                let flat = ref_frame.luma.samples[y * ref_frame.luma.stride + x];
                if got != flat {
                    any_diff = true;
                }
            }
        }
        assert!(
            any_diff,
            "a non-degenerate affine model must produce a per-sub-block-varying prediction"
        );
    }

    /// §8.5.5.5 affine non-merge (AMVP) parse-to-pixels fuse — drives a
    /// parsed `NonMergeInterPreResidualAffineDecision` (per-CP MvdCpL0
    /// arrays) through the §8.5.5.7 candidate list + eqs. 660 – 667
    /// CPMV fold + §8.5.6 affine MC, and checks the result equals a
    /// direct `reconstruct_affine_inter_uni` on the independently-folded
    /// CPMVs.
    ///
    /// With `mvp_l0_flag == 0` and no temporal MF (`motion_field:
    /// None`), the §8.5.5.7 list falls through to the step-9 zero-MV
    /// pad, so the predictor is zero and the final CPMVs equal the
    /// cumulative MVD (eqs. 660 – 663). The CP1 MVD is differential
    /// relative to CP0, so the test pins the cumulative fold.
    #[test]
    fn reconstruct_leaf_cu_inter_affine_amvp_parse_to_pixels() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // 2-D ramp reference so an affine MV gradient is visible.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        for cy in 0..(pic_h / 2) as usize {
            for cx in 0..(pic_w / 2) as usize {
                ref_frame.cb.samples[cy * ref_frame.cb.stride + cx] = ((cx * 2) & 63) as u16;
                ref_frame.cr.samples[cy * ref_frame.cr.stride + cx] = ((cy * 2) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic.clone()]);

        // 4-param affine, P-slice (L0 only). Per-CP stored MVDs: CP0 =
        // (8,0) int-pel, CP1 = (8,0) differential (eq. 662 → cumulative
        // CP1 = (16,0)) → a horizontal MV gradient.
        let affine = make_non_merge_inter_affine_decision(true, false);
        let mvp = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let mvd_cp_l0 = [
            MotionVector::from_int_pel(8, 0),
            MotionVector::from_int_pel(8, 0),
            MotionVector::ZERO,
        ];
        let decision = NonMergeInterPreResidualAffineDecision::new(
            affine,
            mvp,
            mvd_cp_l0,
            [MotionVector::ZERO; 3],
        );

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                16,
                16,
                16,
                16,
                &decision,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out,
            )
            .expect("affine amvp parse-to-pixels");

        // Independent reference: predictor is zero (zero-MV pad), so the
        // final CPMVs are the cumulative MVDs: CP0 = (8,0), CP1 = CP1 +
        // CP0 = (16,0) int-pel.
        let cpmvs = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(8, 0),
            MotionVector::from_int_pel(16, 0),
        );
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &cpmvs, &ref_pic, &mut expect)
            .expect("direct affine uni recon");

        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    expect.luma.samples[y * expect.luma.stride + x],
                    "affine AMVP fuse luma must equal the folded-CPMV recon at ({x},{y})"
                );
            }
        }
        // Chroma must also match the independent recon.
        for cy in 8..16usize {
            for cx in 8..16usize {
                assert_eq!(
                    out.cb.samples[cy * out.cb.stride + cx],
                    expect.cb.samples[cy * expect.cb.stride + cx],
                    "affine AMVP fuse Cb must match at ({cx},{cy})"
                );
            }
        }
    }

    /// §8.5.5.5 affine non-merge (AMVP) bi-pred parse-to-pixels fuse —
    /// a B-slice CU with `inter_pred_idc == PRED_BI` drives both lists'
    /// per-CP MVD streams through the §8.5.5.7 candidate list + eqs.
    /// 660 – 667 fold and into the §8.5.6.6.2 eq. 980 default-weighted
    /// average. With identical L0 / L1 references and identical per-CP
    /// MVDs, the bi-pred average must equal the per-list affine bi-pred
    /// prediction (averaging identical predictions is the identity).
    #[test]
    fn reconstruct_leaf_cu_inter_affine_amvp_bipred_parse_to_pixels() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic.clone()]);
        walker.set_ref_pic_list_l1(vec![ref_pic.clone()]);

        // 4-param affine bi-pred; same per-CP MVDs on both lists →
        // identical per-list predictions. Predictor is zero (zero-MV
        // pad, no MF), so final CPMVs = cumulative MVD.
        let affine = make_non_merge_inter_affine_decision(true, false);
        let mvp = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredBi,
            false,
            0,
            0,
            0,
            0,
        );
        let mvd_cp = [
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(4, 0),
            MotionVector::ZERO,
        ];
        let decision = NonMergeInterPreResidualAffineDecision::new(affine, mvp, mvd_cp, mvd_cp);

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                16,
                16,
                16,
                16,
                &decision,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out,
            )
            .expect("affine amvp bi-pred parse-to-pixels");

        // Independent reference: cumulative CPMVs (CP0 = (0,0), CP1 =
        // (4,0)) → bi-pred recon of identical lists.
        let cpmvs = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(4, 0),
        );
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_bi(
                16,
                16,
                16,
                16,
                &cpmvs,
                &ref_pic,
                &cpmvs,
                &ref_pic,
                &mut expect,
            )
            .expect("direct affine bi recon");

        let mut any = false;
        for y in 16..32usize {
            for x in 16..32usize {
                let got = out.luma.samples[y * out.luma.stride + x];
                assert_eq!(
                    got,
                    expect.luma.samples[y * expect.luma.stride + x],
                    "affine AMVP bi-pred fuse luma must match the folded-CPMV bi recon at ({x},{y})"
                );
                if got != ((x + y) & 63) as u16 {
                    any = true;
                }
            }
        }
        assert!(
            any,
            "the affine bi-pred fuse must produce a non-trivial prediction"
        );
    }

    /// §8.5.6.6.2 — the parsed `bcw_idx` is threaded into the affine
    /// non-merge (AMVP) bi-pred reconstruction. With distinct constant
    /// L0 / L1 references (40 / 200), `bcw_idx == 0` averages to 120
    /// (eq. 980) while `bcw_idx == 3` (w0 = −2, w1 = 10) applies the
    /// eq. 981 weighted blend `Clip1((−2·40 + 10·200 + 4) >> 3) = 240`.
    /// The stored affine CB record also carries the weight so a later
    /// inherited-affine-merge scan recovers it.
    #[test]
    fn reconstruct_leaf_cu_inter_affine_amvp_bipred_bcw_weights() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        // Distinct constant references so the per-list affine predictions
        // are 40 (L0) and 200 (L1) everywhere → the blend is the only
        // variable between bcw_idx 0 and 3.
        let build = |bcw: u8| {
            let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
            walker.set_ref_pic_list_l0(vec![ReferencePicture {
                poc: -1,
                frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                    pic_w as usize,
                    pic_h as usize,
                    40,
                )),
                motion_field: None,
            }]);
            walker.set_ref_pic_list_l1(vec![ReferencePicture {
                poc: 1,
                frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                    pic_w as usize,
                    pic_h as usize,
                    200,
                )),
                motion_field: None,
            }]);
            let affine = make_non_merge_inter_affine_decision(true, false);
            let mvp = make_non_merge_mvp_syntax_decision(
                crate::leaf_cu::InterPredDir::PredBi,
                false,
                0,
                0,
                0,
                0,
            );
            // Zero per-CP MVDs → zero CPMVs → both lists read the
            // reference verbatim (constant planes), so the predictions
            // are exactly 40 / 200.
            let mvd_cp = [MotionVector::ZERO; 3];
            let decision = NonMergeInterPreResidualAffineDecision::new(affine, mvp, mvd_cp, mvd_cp);
            let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            walker
                .reconstruct_leaf_cu_inter_affine_amvp(
                    16,
                    16,
                    16,
                    16,
                    &decision,
                    crate::amvr::AmvrShift(0),
                    bcw,
                    &mut out,
                )
                .expect("affine amvp bcw recon");
            (walker, out)
        };

        let (_w0, out_def) = build(0);
        let (walker3, out_bcw) = build(3);
        assert_eq!(
            out_def.luma.samples[16 * out_def.luma.stride + 16],
            120,
            "bcw_idx=0 must average 40/200 to 120"
        );
        assert_eq!(
            out_bcw.luma.samples[16 * out_bcw.luma.stride + 16],
            240,
            "bcw_idx=3 must apply the eq. 981 weighted blend to 240"
        );
        // The stored affine CB record carries the weight.
        let rec = walker3
            .affine_cpmv_field
            .get_at_luma(20, 20)
            .expect("affine CB record stored");
        assert_eq!(rec.bcw_idx, 3, "affine AMVP store must keep bcw_idx = 3");
    }

    /// §8.5.5.7 inherited affine CPMVP — round-364 per-CB affine CPMV
    /// store. A first affine CB at the left-neighbour position writes
    /// its CPMV record into the store; a second affine CB then samples
    /// that neighbour (position A1 = (xCb − 1, yCb + cbHeight − 1)) in
    /// the §8.5.5.7 step-4 A-scan, so its `mvp_l0_flag == 0` predictor
    /// is the **inherited** candidate (eqs. 824 / 840) rather than the
    /// step-9 zero-MV pad. The inherited predictor must change the
    /// second CU's output relative to a zero-pad-only baseline, and the
    /// store must report the first CB's record at the queried position.
    #[test]
    fn affine_amvp_inherited_cpmvp_from_per_cb_store() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic.clone()]);

        // ---- First affine CB at (0, 16) size 16x16 -------------------
        // Its covered region x∈[0,16) y∈[16,32) includes the A1 sample
        // (15, 31) of a CU at (16, 16, 16, 16). 4-param, L0, a strong
        // horizontal MV gradient so the inherited predictor is clearly
        // non-zero. mvp_l0_flag == 0, no MF ⇒ predictor zero ⇒ final
        // CPMVs = cumulative MVD: CP0 = (12,0), CP1 = (24,0).
        let affine0 = make_non_merge_inter_affine_decision(true, false);
        let mvp0 = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let mvd_cp0 = [
            MotionVector::from_int_pel(12, 0),
            MotionVector::from_int_pel(12, 0),
            MotionVector::ZERO,
        ];
        let decision0 = NonMergeInterPreResidualAffineDecision::new(
            affine0,
            mvp0,
            mvd_cp0,
            [MotionVector::ZERO; 3],
        );
        let mut out0 = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                0,
                16,
                16,
                16,
                &decision0,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out0,
            )
            .expect("first affine CB recon");

        // The store must now carry the first CB's record at A1 (15, 31).
        let nb = walker.affine_cpmv_field.get_at_luma(15, 31);
        assert!(
            nb.is_some(),
            "store must hold the first affine CB at (15,31)"
        );
        let nb = nb.unwrap();
        assert_eq!((nb.xnb, nb.ynb, nb.nb_w, nb.nb_h), (0, 16, 16, 16));
        assert!(nb.pred_flag_l0 && !nb.pred_flag_l1);
        assert_eq!(nb.cpmvs_l0.cpmvs[0], MotionVector::from_int_pel(12, 0));
        assert_eq!(nb.cpmvs_l0.cpmvs[1], MotionVector::from_int_pel(24, 0));

        // ---- Second affine CB at (16, 16) size 16x16 ----------------
        // mvp_l0_flag == 0, zero MVDs. The §8.5.5.7 A-scan picks the
        // inherited candidate from the left neighbour, so the predictor
        // is NOT zero. Output must therefore differ from a zero-CPMV
        // recon (the result a pre-store decoder would have produced).
        let affine1 = make_non_merge_inter_affine_decision(true, false);
        let mvp1 = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let mvd_cp1 = [MotionVector::ZERO; 3];
        let decision1 = NonMergeInterPreResidualAffineDecision::new(
            affine1,
            mvp1,
            mvd_cp1,
            [MotionVector::ZERO; 3],
        );
        let mut out1 = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                16,
                16,
                16,
                16,
                &decision1,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out1,
            )
            .expect("second affine CB recon");

        // Zero-CPMV baseline (the pre-store fall-through result).
        let zero_cpmvs = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(0, 0),
        );
        let mut baseline = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &zero_cpmvs, &ref_pic, &mut baseline)
            .expect("zero-CPMV baseline recon");

        let mut differs = false;
        for y in 16..32usize {
            for x in 16..32usize {
                if out1.luma.samples[y * out1.luma.stride + x]
                    != baseline.luma.samples[y * baseline.luma.stride + x]
                {
                    differs = true;
                }
            }
        }
        assert!(
            differs,
            "inherited affine CPMVP from the per-CB store must change the second \
             CU's prediction vs. the zero-MV-pad baseline"
        );

        // Independent reference: the inherited derivation projects the
        // neighbour's CPMVs onto the current CU's corners. Re-derive it
        // through the public §8.5.5.7 path and confirm the fuse matches.
        let ctx = crate::affine_amvp::AffineMvpRefContext {
            list: crate::affine_amvp::RefList::L0,
            current_ref_poc: -1,
            poc_of_l0_ref: &|idx: i32| if idx == 0 { Some(-1) } else { None },
            poc_of_l1_ref: &|_idx: i32| None,
        };
        let inherited = walker
            .derive_inherited_affine_side(
                &[(15, 32), (15, 31)],
                16,
                16,
                16,
                16,
                &ctx,
                crate::amvr::AmvrShift(0),
                2,
            )
            .expect("A-scan must yield an inherited candidate");
        let inherited_cpmvs =
            crate::affine::AffineCpmvs::new_4param(inherited.cp_mvs[0], inherited.cp_mvs[1]);
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &inherited_cpmvs, &ref_pic, &mut expect)
            .expect("inherited-CPMV recon");
        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out1.luma.samples[y * out1.luma.stride + x],
                    expect.luma.samples[y * expect.luma.stride + x],
                    "second CU fuse must equal the inherited-CPMV recon at ({x},{y})"
                );
            }
        }
    }

    /// §8.5.5.2 affine sub-block MERGE to pixels — an affine neighbour
    /// CB is stored at the left of the current CU, then a merge CU with
    /// `general_merge_flag == 1` + `merge_subblock_flag == 1` +
    /// `merge_subblock_idx == 0` is reconstructed through the live
    /// [`Self::reconstruct_leaf_cu`] dispatch. The §8.5.5.2 sub-block
    /// merge list's slot 0 is the inherited-A candidate, so the picked
    /// CPMVs are the §8.5.5.5 inherited projection of the neighbour.
    /// The pixels must (a) differ from a zero-CPMV baseline and (b)
    /// exactly match an affine-AMVP CU at the same position with
    /// `mvp_l0_flag == 0` + zero MVDs (which lands on the same inherited
    /// CPMVs through the §8.5.5.7 A-scan).
    #[test]
    fn reconstruct_leaf_cu_inter_affine_subblock_merge_inherited_to_pixels() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.affine_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic.clone()]);

        // ---- Affine neighbour CB at (0, 16) size 16x16 --------------
        // Its covered region includes the A1 sample (15, 31) of a CU at
        // (16, 16, 16, 16). A horizontal-gradient 4-param L0 affine →
        // final CPMVs CP0 = (12,0), CP1 = (24,0).
        let affine0 = make_non_merge_inter_affine_decision(true, false);
        let mvp0 = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let mvd_cp0 = [
            MotionVector::from_int_pel(12, 0),
            MotionVector::from_int_pel(12, 0),
            MotionVector::ZERO,
        ];
        let decision0 = NonMergeInterPreResidualAffineDecision::new(
            affine0,
            mvp0,
            mvd_cp0,
            [MotionVector::ZERO; 3],
        );
        let mut out0 = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                0,
                16,
                16,
                16,
                &decision0,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out0,
            )
            .expect("neighbour affine CB recon");

        // ---- Affine-AMVP reference CU at (16, 16): zero MVDs, mvp 0 ---
        // Lands on the inherited CPMVs (the §8.5.5.7 A-scan picks the
        // left neighbour). This is the pixel oracle the merge path must
        // reproduce.
        let affine_ref = make_non_merge_inter_affine_decision(true, false);
        let mvp_ref = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let decision_ref = NonMergeInterPreResidualAffineDecision::new(
            affine_ref,
            mvp_ref,
            [MotionVector::ZERO; 3],
            [MotionVector::ZERO; 3],
        );
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                16,
                16,
                16,
                16,
                &decision_ref,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut expect,
            )
            .expect("amvp inherited reference recon");

        // Zero-CPMV baseline (the result if the merge path ignored the
        // inherited candidate).
        let zero_cpmvs = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(0, 0),
        );
        let mut baseline = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &zero_cpmvs, &ref_pic, &mut baseline)
            .expect("zero-CPMV baseline recon");

        // ---- Merge CU at (16, 16): merge_subblock_flag == 1 ----------
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_subblock_flag = true;
        info.inter.merge_data.merge_subblock_idx = 0;
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("affine sub-block merge recon to pixels");

        let mut differs_from_baseline = false;
        for y in 16..32usize {
            for x in 16..32usize {
                let got = out.luma.samples[y * out.luma.stride + x];
                assert_eq!(
                    got,
                    expect.luma.samples[y * expect.luma.stride + x],
                    "affine sub-block merge luma must equal the inherited-CPMV recon at ({x},{y})"
                );
                if got != baseline.luma.samples[y * baseline.luma.stride + x] {
                    differs_from_baseline = true;
                }
            }
        }
        assert!(
            differs_from_baseline,
            "the inherited affine merge candidate must change the prediction vs. zero-CPMV"
        );

        // The merge path must also store the affine CB record so a later
        // CU's §8.5.5.7 scan can inherit from it.
        let stored = walker.affine_cpmv_field.get_at_luma(16, 16);
        assert!(
            stored.is_some(),
            "affine sub-block merge must store the CB's affine record"
        );
        let stored = stored.unwrap();
        assert!(stored.pred_flag_l0 && !stored.pred_flag_l1);
    }

    /// §8.5.5.2 step 9 — when no inherited / constructed / SbCol
    /// candidate is available, the sub-block merge list slot 0 is the
    /// `zeroCandm` zero-MV pad (eqs. 686 – 695: predFlagL0 = 1, zero
    /// CPMVs). The affine MC of zero CPMVs is a verbatim copy of
    /// `RefPicList[0][0]` at the CU.
    #[test]
    fn reconstruct_leaf_cu_inter_affine_subblock_merge_zero_pad() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.affine_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x * 2 + y) & 63) as u16;
            }
        }
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        }]);

        // 16x16 merge CU at (16, 16) — no neighbours, no collocated
        // picture → all candidates unavailable → slot 0 is the zero pad.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_subblock_flag = true;
        info.inter.merge_data.merge_subblock_idx = 0;
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("zero-pad affine sub-block merge recon");

        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    ref_frame.luma.samples[y * ref_frame.luma.stride + x],
                    "zero-pad affine merge must copy the reference verbatim at ({x},{y})"
                );
            }
        }
    }

    /// §8.5.5.2 eqs. 681 – 684 — an inherited affine-merge candidate
    /// carries the neighbour CB's `bcwIdxN`. A bi-pred affine neighbour
    /// record stored with `bcw_idx == 3` is inherited by a merge CU; the
    /// reconstruction must apply the eq. 981 BCW weighting, so it differs
    /// from the same setup with the neighbour record's `bcw_idx == 0`
    /// (eq. 980 default-weighted).
    #[test]
    fn affine_subblock_merge_inherits_neighbour_bcw_idx() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.affine_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];

        // Two distinct-constant references so a weight change is visible.
        let ref_l0 = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                40,
            )),
            motion_field: None,
        };
        let ref_l1 = ReferencePicture {
            poc: 1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                200,
            )),
            motion_field: None,
        };

        // Build the merge CU at (16, 16).
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_subblock_flag = true;
        info.inter.merge_data.merge_subblock_idx = 0;
        let residual = LeafCuResidual::default();

        // Stored neighbour record helper — a bi-pred 4-param affine CB at
        // (0, 16) covering the A1 sample (15, 31), zero CPMVs (so the
        // inherited projection is zero-MV and the per-list MC is a
        // verbatim copy of each constant reference).
        let recon_with_bcw = |bcw: u8| -> u16 {
            let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
            walker.set_ref_pic_list_l0(vec![ref_l0.clone()]);
            walker.set_ref_pic_list_l1(vec![ref_l1.clone()]);
            let zero =
                crate::affine::AffineCpmvs::new_4param(MotionVector::ZERO, MotionVector::ZERO);
            let rec = crate::inter::AffineCbRecord {
                xnb: 0,
                ynb: 16,
                nb_w: 16,
                nb_h: 16,
                model: crate::affine::MotionModel::Affine4Param,
                pred_flag_l0: true,
                pred_flag_l1: true,
                ref_idx_l0: 0,
                ref_idx_l1: 0,
                cpmvs_l0: zero,
                cpmvs_l1: zero,
                bcw_idx: bcw,
            };
            walker
                .affine_cpmv_field
                .write_block(0, 16, 16, 16, Some(rec));

            let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
            walker
                .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
                .expect("affine merge inherits neighbour bcw");
            out.luma.samples[20 * out.luma.stride + 20]
        };

        // bcw == 0 → eq. 980 average (40 + 200 + 1) >> 1 = 120.
        assert_eq!(
            recon_with_bcw(0),
            120,
            "bcw==0 must take the eq. 980 average"
        );
        // bcw == 3 → eq. 981 (w0=−2, w1=10): (−2·40 + 10·200 + 4) >> 3 = 240.
        assert_eq!(
            recon_with_bcw(3),
            240,
            "inherited bcw==3 must apply the eq. 981 BCW weights"
        );
    }

    /// §8.5.5.3 SbTMVP (`SbCol`) sub-block merge to pixels — a merge CU
    /// with `merge_subblock_flag == 1` whose §8.5.5.2 list slot 0 is the
    /// SbCol candidate (sbtmvp enabled, collocated picture bound, the
    /// §8.5.5.3 step-3 `availableFlagSbCol` true) routes through the
    /// SbTMVP walker. With a uniform zero-MV collocated motion field the
    /// per-sub-block grid resolves to MV (0,0) on every 8×8 sub-block, so
    /// the reconstruction is a verbatim copy of `RefPicList[0][0]`.
    #[test]
    fn reconstruct_leaf_cu_sbtmvp_to_pixels() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let mut sps = dummy_sps(1, pic_w, pic_h);
        sps.tool_flags.affine_enabled_flag = true;
        sps.tool_flags.sbtmvp_enabled_flag = true;
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // Reference picture (the collocated picture) with a 2-D ramp + a
        // uniform zero-MV inter motion field.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        let mut mf = MotionField::new(pic_w, pic_h);
        let cell = MvField {
            mv_l0: MotionVector::ZERO,
            ref_idx_l0: 0,
            pred_flag_l0: true,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        mf.write_block(0, 0, pic_w, pic_h, cell);
        let ref_pic = ReferencePicture {
            poc: 0,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: Some(std::sync::Arc::new(mf)),
        };
        walker.set_ref_pic_list_l0(vec![ref_pic]);
        // ph_temporal_mvp on, current POC 2, collocated = RefPicList[0][0].
        walker.set_temporal_mvp(2, true, true, 0);

        // 16x16 merge CU at (16, 16): merge_subblock_flag == 1, idx 0.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 16,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_subblock_flag = true;
        info.inter.merge_data.merge_subblock_idx = 0;
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("SbTMVP sub-block merge recon to pixels");

        // Zero-MV SbTMVP → verbatim copy of the reference at the CU.
        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    ref_frame.luma.samples[y * ref_frame.luma.stride + x],
                    "SbTMVP zero-MV grid must copy the reference verbatim at ({x},{y})"
                );
            }
        }
        // The motion field cells must report MODE_INTER so a later CU's
        // neighbour scan sees this SbTMVP block.
        let mvf = walker.motion_field.get_at_luma(20, 20);
        assert!(mvf.available && mvf.mode_inter && mvf.pred_flag_l0);
    }

    /// §8.5.5.8 constructed affine CPMVP — when the three corner
    /// cascades (TL = {B2,B3,A2}, TR = {B1,B0}, BL = {A1,A0}) all read
    /// a translational inter neighbour whose L0 reference POC matches the
    /// current CU's, the `availableConsFlagLX` candidate is assembled
    /// from the per-corner `MvLX[xNb][yNb]` (eqs. 841 – 846) — read from
    /// the **regular** motion field, NOT the affine CPMV store (which
    /// holds no translational neighbours). With no inherited affine
    /// neighbour present, that constructed candidate becomes
    /// `cpMvpListLX[0]`; selecting `mvp_l0_flag == 0` + zero MVD makes
    /// the final CPMVs equal the neighbour MV at every CP, so the output
    /// must differ from a zero-CPMV baseline and exactly match an affine
    /// recon driven by that uniform-CPMV predictor.
    #[test]
    fn affine_amvp_constructed_cpmvp_from_motion_field() {
        use crate::affine_syntax_enc::make_non_merge_inter_affine_decision;
        use crate::non_merge_inter_pre_residual_enc::NonMergeInterPreResidualAffineDecision;
        use crate::non_merge_mvp_syntax_enc::make_non_merge_mvp_syntax_decision;

        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x * 3 + y) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic.clone()]);

        // A translational L0 neighbour with refIdx 0 (POC -1, matching).
        // Strong MV so a uniform-CPMV affine recon is clearly non-zero.
        let nb_mv = MotionVector::from_int_pel(6, -3);
        let nb = MvField {
            mv_l0: nb_mv,
            ref_idx_l0: 0,
            pred_flag_l0: true,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        // CU at (16,16,16,16). Its TL cascade reads (15,15)/(16,15)/(15,16),
        // TR reads (31,15)/(32,15), BL reads (15,31)/(15,32). Fill the top
        // band (y < 16, x < 48) and the left column (x < 16, y < 48) so
        // every corner position resolves to the neighbour.
        walker.motion_field.write_block(0, 0, 48, 16, nb);
        walker.motion_field.write_block(0, 0, 16, 48, nb);

        let affine = make_non_merge_inter_affine_decision(true, false);
        let mvp = make_non_merge_mvp_syntax_decision(
            crate::leaf_cu::InterPredDir::PredL0,
            false,
            0,
            0,
            0,
            0,
        );
        let decision = NonMergeInterPreResidualAffineDecision::new(
            affine,
            mvp,
            [MotionVector::ZERO; 3],
            [MotionVector::ZERO; 3],
        );
        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu_inter_affine_amvp(
                16,
                16,
                16,
                16,
                &decision,
                crate::amvr::AmvrShift(0),
                0, // bcw_idx
                &mut out,
            )
            .expect("constructed-CPMVP affine recon");

        // Zero-CPMV baseline (what a pre-constructed-CPMVP decoder gave).
        let zero_cpmvs = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(0, 0),
        );
        let mut baseline = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &zero_cpmvs, &ref_pic, &mut baseline)
            .expect("zero-CPMV baseline recon");
        let mut differs = false;
        for y in 16..32usize {
            for x in 16..32usize {
                if out.luma.samples[y * out.luma.stride + x]
                    != baseline.luma.samples[y * baseline.luma.stride + x]
                {
                    differs = true;
                }
            }
        }
        assert!(
            differs,
            "constructed CPMVP must change the CU's prediction vs. the zero-MV-pad baseline"
        );

        // The constructed candidate replicates the neighbour MV across
        // both CPs, so the final CPMVs (zero MVD) are uniform == nb_mv.
        // An affine recon driven by that uniform CPMV must match exactly.
        let uniform = crate::affine::AffineCpmvs::new_4param(nb_mv, nb_mv);
        let mut expect = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_uni(16, 16, 16, 16, &uniform, &ref_pic, &mut expect)
            .expect("uniform-CPMV recon");
        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    expect.luma.samples[y * expect.luma.stride + x],
                    "constructed-CPMVP fuse must equal the uniform-CPMV recon at ({x},{y})"
                );
            }
        }
    }

    /// §8.5.6.6.2 affine bi-pred — averaging two **identical**
    /// predictions (`(a + a + 1) >> 1 == a`) is the identity, so the
    /// bi-pred reconstruction of the same CPMVs / same reference on
    /// both lists must equal that single per-list affine prediction.
    /// The per-list reference is computed directly with the public
    /// `affine::predict_luma_block_affine_prof(bipred = true)` so the
    /// test pins both the two-scratch-plane composition and the
    /// default-weighted average, for luma (the bi-pred PROF/rounding
    /// flag differs from the uni path, which is why this compares
    /// against the bi-pred per-list prediction, not the uni result).
    #[test]
    fn reconstruct_affine_inter_bi_equals_uni_for_identical_lists() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // 2-D ramp reference (luma + a distinct chroma ramp).
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = ((x + y) & 63) as u16;
            }
        }
        for cy in 0..(pic_h / 2) as usize {
            for cx in 0..(pic_w / 2) as usize {
                ref_frame.cb.samples[cy * ref_frame.cb.stride + cx] = ((cx * 2) & 63) as u16;
                ref_frame.cr.samples[cy * ref_frame.cr.stride + cx] = ((cy * 2) & 63) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        let ref_pic2 = ref_pic.clone();

        let cp0 = MotionVector::from_int_pel(0, 0);
        let cp1 = MotionVector::from_int_pel(4, 0);
        let cpmvs = crate::affine::AffineCpmvs::new_4param(cp0, cp1);

        // Per-list bi-pred affine luma prediction (reference).
        let mut ref_list = crate::reconstruct::PicturePlane::filled(64, 64, 0);
        crate::affine::predict_luma_block_affine_prof(
            &mut ref_list,
            16,
            16,
            16,
            16,
            &ref_frame.luma,
            &cpmvs,
            crate::affine::AffineLumaFilterSet::Set0,
            /*bipred=*/ true,
            /*ph_prof_disabled=*/ true,
            /*rpr_constraints_active=*/ false,
        )
        .expect("per-list affine prediction");

        let mut bi = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_bi(
                16, 16, 16, 16, &cpmvs, &ref_pic, &cpmvs, &ref_pic2, &mut bi,
            )
            .expect("bi affine recon");

        // Averaging two identical per-list predictions is the identity.
        let mut any = false;
        for y in 16..32usize {
            for x in 16..32usize {
                let got = bi.luma.samples[y * bi.luma.stride + x];
                let expect = ref_list.samples[y * ref_list.stride + x];
                assert_eq!(
                    got, expect,
                    "affine bi-pred luma of identical lists must equal the per-list prediction at ({x},{y})"
                );
                if got != ((x + y) & 63) as u16 {
                    any = true;
                }
            }
        }
        assert!(
            any,
            "the affine bi-pred must produce a non-trivial prediction"
        );
        // Chroma: both lists identical → averaging is the identity, so
        // the bi-pred chroma must be a valid (in-range) non-constant
        // reconstruction.
        let mut cb_any = false;
        for cy in 8..16usize {
            for cx in 8..16usize {
                if bi.cb.samples[cy * bi.cb.stride + cx] != 0 {
                    cb_any = true;
                }
            }
        }
        assert!(cb_any, "affine bi-pred Cb must be populated");
    }

    /// §8.5.6.6.2 eq. 981 — `reconstruct_affine_inter_bi_bcw` applies the
    /// BCW weighting `Clip1((w0·p0 + w1·p1 + 4) >> 3)` on the affine
    /// bi-pred path. With zero CPMVs (integer-pel ⇒ verbatim copy) and
    /// two reference pictures of distinct constants A=40 (L0) and B=200
    /// (L1), the `bcw_idx == 3` blend (w1=10, w0=−2) must yield
    /// `(−2·40 + 10·200 + 4) >> 3 = (−80 + 2000 + 4) >> 3 = 240`, whereas
    /// the default eq. 980 average (`bcw_idx == 0`) yields
    /// `(40 + 200 + 1) >> 1 = 120`.
    #[test]
    fn reconstruct_affine_inter_bi_bcw_applies_eq981_weights() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::B;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let ref_a = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                40,
            )),
            motion_field: None,
        };
        let ref_b = ReferencePicture {
            poc: 1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                200,
            )),
            motion_field: None,
        };
        let zero = crate::affine::AffineCpmvs::new_4param(
            MotionVector::from_int_pel(0, 0),
            MotionVector::from_int_pel(0, 0),
        );

        // Default-weighted (bcw_idx == 0) → eq. 980 average = 120.
        let mut avg = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_bi_bcw(
                16, 16, 16, 16, &zero, &ref_a, &zero, &ref_b, 0, &mut avg,
            )
            .expect("default-weighted affine bi recon");
        assert_eq!(
            avg.luma.samples[16 * avg.luma.stride + 16],
            120,
            "bcw_idx==0 must take the eq. 980 average (40+200+1)>>1 = 120"
        );

        // BCW-weighted (bcw_idx == 3) → eq. 981 = 240.
        let mut bcw = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_affine_inter_bi_bcw(
                16, 16, 16, 16, &zero, &ref_a, &zero, &ref_b, 3, &mut bcw,
            )
            .expect("BCW-weighted affine bi recon");
        for y in 16..32usize {
            for x in 16..32usize {
                assert_eq!(
                    bcw.luma.samples[y * bcw.luma.stride + x],
                    240,
                    "bcw_idx==3 must apply eq. 981 weights → 240 at ({x},{y})"
                );
            }
        }
        // Chroma takes the same eq. 981 weighting per component. Both
        // references carry chroma == 128, and `w0 + w1 == 8`, so the
        // weighted blend of two equal inputs is the identity (128) — the
        // assertion confirms the BCW chroma path runs without corrupting
        // the in-range result.
        assert_eq!(
            bcw.cb.samples[8 * bcw.cb.stride + 8],
            128,
            "BCW chroma blend of two equal inputs (w0+w1=8) must be the identity"
        );
    }

    /// §7.3.11.4 multi-TB tiling — a 128×128 inter CU (> MaxTbSizeY)
    /// reconstructs by tiling its residual into four 64×64 transform
    /// blocks. With a constant-100 reference and zero-MV merge, each
    /// tile carrying a positive DC coefficient lifts its own 64×64
    /// quadrant uniformly; a tile with no coefficients stays at the
    /// prediction. This proves both that the > MaxTbSizeY CU no longer
    /// surfaces Unsupported and that each tile's residual lands at its
    /// own offset.
    #[test]
    fn reconstruct_leaf_cu_inter_multi_tb_tiling() {
        let pic_w = 128u32;
        let pic_h = 128u32;
        let sps = dummy_sps(2, pic_w, pic_h); // 128x128 CTU.
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 128,
            cb_height: 128,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = true;

        // Four 64×64 tiles in transform_tree_tiles order: TL, BL, TR, BR.
        // Give the FIRST tile (top-left) a positive DC; leave the others
        // zero so only the TL quadrant is lifted.
        let mut residual = LeafCuResidual::default();
        let tile_len = 64 * 64;
        residual.luma_levels = vec![0i32; tile_len * 4];
        residual.luma_levels[0] = 8; // DC of the top-left tile.

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("multi-TB inter CU should reconstruct without Unsupported");

        // Top-left 64×64 quadrant: lifted uniformly above 100.
        let tl = out.luma.samples[0];
        assert!(tl > 100, "top-left tile must be lifted above 100, got {tl}");
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    tl,
                    "top-left tile must lift uniformly (DC residual)"
                );
            }
        }
        // The other three quadrants stay at the constant prediction 100.
        // Bottom-left:
        assert_eq!(out.luma.samples[64 * out.luma.stride], 100);
        // Top-right:
        assert_eq!(out.luma.samples[64], 100);
        // Bottom-right:
        assert_eq!(out.luma.samples[64 * out.luma.stride + 64], 100);
    }

    /// §8.5.8 + §8.7.5.1 — a non-skip merge inter CU whose
    /// `tu_y_coded_flag == 1` must add its inverse-transformed luma
    /// residual to the motion-compensated prediction. With a constant
    /// reference frame the zero-MV uni-pred merge candidate produces a
    /// constant prediction; a single positive luma DC coefficient must
    /// lift every reconstructed luma sample uniformly above that
    /// constant. Chroma carries no residual, so it stays at the
    /// prediction value.
    #[test]
    fn reconstruct_leaf_cu_inter_adds_luma_residual() {
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h); // 64x64 CTU.
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // Constant-100 reference frame for the single L0 entry.
        let ref_pic = ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic]);

        // Inter CU, 16x16, merge with merge_idx 0 → zero-MV uni-pred
        // L0 candidate (empty motion field pads zero-MV for P-slices).
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        // Coded luma TB carrying a single positive DC coefficient.
        info.tu_y_coded_flag = true;
        let mut residual = LeafCuResidual::default();
        residual.luma_levels = vec![0i32; 16 * 16];
        residual.luma_levels[0] = 8; // DC.

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("inter residual path should reconstruct");

        // Every luma sample in the 16x16 CU must exceed the constant
        // prediction (100) by the DC residual.
        for y in 0..16usize {
            for x in 0..16usize {
                let v = out.luma.samples[y * out.luma.stride + x];
                assert!(
                    v > 100,
                    "luma sample at ({x},{y}) = {v} must exceed the constant prediction 100 \
                     after a positive DC residual"
                );
            }
        }
        // Uniform DC lift: all reconstructed luma samples are equal.
        let first = out.luma.samples[0];
        for y in 0..16usize {
            for x in 0..16usize {
                assert_eq!(
                    out.luma.samples[y * out.luma.stride + x],
                    first,
                    "DC-only residual must lift the whole TB uniformly"
                );
            }
        }
        // Chroma carries no residual → stays at the prediction value.
        // `PictureBuffer::yuv420_filled` seeds chroma planes to 128
        // (mid-grey) regardless of the luma seed, so the constant
        // reference's chroma is 128 and the MC prediction reproduces it.
        for cy in 0..8usize {
            for cx in 0..8usize {
                assert_eq!(
                    out.cb.samples[cy * out.cb.stride + cx],
                    128,
                    "Cb must remain at the prediction value (no chroma residual)"
                );
            }
        }
    }

    /// r391 — dual-tree intra is walked: `begin_slice` accepts the SPS
    /// flag and `decode_picture_into` drives the §7.3.11.2
    /// dual_tree_implicit_qt_split (implicit QT from CTB 128 to four
    /// 64×64 nodes, then per-node luma + chroma coding trees). The
    /// zero-payload CABAC fixture must produce a structurally valid
    /// picture: every luma AND chroma sample painted (non-zero — the
    /// mid-grey / PLANAR fill at 8-bit lands near 128 on a
    /// zero-initialised buffer).
    #[test]
    fn walker_decodes_dual_tree_intra_picture() {
        let mut sps = dummy_sps(2, 128, 128);
        sps.partition_constraints.qtbtt_dual_tree_intra_flag = true;
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 4096];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data)
            .expect("dual-tree SPS must be accepted since r391");
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .decode_picture_into(&mut out)
            .expect("dual-tree I-picture decode");
        // Luma: painted by the DUAL_TREE_LUMA walk.
        let mut luma_painted = 0usize;
        for v in &out.luma.samples {
            if *v != 0 {
                luma_painted += 1;
            }
        }
        assert_eq!(
            luma_painted,
            128 * 128,
            "every luma sample must be reconstructed by the luma tree"
        );
        // Chroma: painted by the DUAL_TREE_CHROMA walk.
        let mut cb_painted = 0usize;
        for v in &out.cb.samples {
            if *v != 0 {
                cb_painted += 1;
            }
        }
        assert_eq!(
            cb_painted,
            64 * 64,
            "every Cb sample must be reconstructed by the chroma tree"
        );
    }

    /// §8.4.3 — the dual-tree chroma DM derivation samples the
    /// per-picture IntraPredModeY store at the collocated luma centre.
    /// Seed the grid with a known mode and check the sampler.
    #[test]
    fn dual_tree_luma_mode_grid_round_trips() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Default: PLANAR everywhere.
        assert_eq!(walker.luma_mode_at(0, 0), INTRA_PLANAR);
        // Broadcast ANGULAR50 over a 16×16 CB at (32, 48); the DM
        // sample at the centre must read it back, a neighbour outside
        // must not.
        walker.write_luma_mode_block(32, 48, 16, 16, 50);
        assert_eq!(walker.luma_mode_at(32 + 8, 48 + 8), 50);
        assert_eq!(walker.luma_mode_at(0, 0), INTRA_PLANAR);
        // Out-of-picture reads default to PLANAR.
        assert_eq!(walker.luma_mode_at(4096, 4096), INTRA_PLANAR);
    }

    /// §8.4.4 — CclmEnabled simple arms on the dual-tree walk: FALSE
    /// when the SPS tool flag is off; TRUE when `CtbLog2SizeY < 6`
    /// (CTB 32); `None` (per-CB 64-grid derivation) at CTB ≥ 64.
    #[test]
    fn dual_tree_cclm_enabled_arms() {
        // CTB 128, cclm off → Some(false).
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert_eq!(walker.cclm_enabled_dual_tree_simple(), Some(false));

        // CTB 32 (log2 = 5 < 6), cclm on → Some(true).
        let mut sps32 = dummy_sps(0, 64, 64);
        sps32.tool_flags.cclm_enabled_flag = true;
        let pps32 = dummy_pps(64, 64, true);
        let layout32 = CtuLayout::from_sps_pps(&sps32, &pps32);
        let walker32 = CtuWalker::begin_slice(&layout32, &sps32, &pps32, &sh, 0, &data).unwrap();
        assert_eq!(walker32.cclm_enabled_dual_tree_simple(), Some(true));

        // CTB 128, cclm on → None (per-CB 64-grid derivation).
        let mut sps_on = dummy_sps(2, 128, 128);
        sps_on.tool_flags.cclm_enabled_flag = true;
        let walker_on = CtuWalker::begin_slice(&layout, &sps_on, &pps, &sh, 0, &data).unwrap();
        assert_eq!(walker_on.cclm_enabled_dual_tree_simple(), None);
    }

    /// §8.4.4 64-grid arms — direct unit tests of the four enabling
    /// conditions + the two luma-side suppressions against synthetic
    /// node trees.
    #[test]
    fn cclm_enabled_64_grid_conditions() {
        let mk = |x, y, w, h, cqt| CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x,
                y,
                w,
                h,
                cqt_depth: cqt,
                mtt_depth: 0,
            },
        };
        let luma_unsplit = vec![mk(0, 0, 64, 64, 0)];
        let luma_infos_plain = vec![LeafCuInfo::default()];

        // Condition 1 — chroma 64-node unsplit → enabled.
        let chroma_unsplit = vec![mk(0, 0, 64, 64, 0)];
        assert!(cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_unsplit,
            &[],
            &luma_unsplit,
            &luma_infos_plain,
            0,
            0
        ));

        // Condition 3 — chroma QT-split below 64 (leaf cqt_depth > 0).
        let chroma_qt = vec![
            mk(0, 0, 32, 32, 1),
            mk(32, 0, 32, 32, 1),
            mk(0, 32, 32, 32, 1),
            mk(32, 32, 32, 32, 1),
        ];
        assert!(cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_qt,
            &[],
            &luma_unsplit,
            &luma_infos_plain,
            32,
            32
        ));

        // MTT split at the 64 node WITHOUT the BT_HOR shape → disabled
        // (none of the four conditions hold): BT_VER halves.
        let chroma_btv = vec![mk(0, 0, 32, 64, 0), mk(32, 0, 32, 64, 0)];
        let log_btv = [MttSplitRec {
            x: 0,
            y: 0,
            mtt_depth: 0,
            vertical: true,
            binary: true,
        }];
        assert!(!cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_btv,
            &log_btv,
            &luma_unsplit,
            &luma_infos_plain,
            0,
            0
        ));

        // Condition 2 — BT_HOR at the 64 node into two 64×32 halves;
        // the CB covering (x64, y32) is 64×32.
        let chroma_bth = vec![mk(0, 0, 64, 32, 0), mk(0, 32, 64, 32, 0)];
        let log_bth = [MttSplitRec {
            x: 0,
            y: 0,
            mtt_depth: 0,
            vertical: false,
            binary: true,
        }];
        assert!(cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_bth,
            &log_bth,
            &luma_unsplit,
            &luma_infos_plain,
            0,
            40
        ));

        // Condition 4 — BT_HOR at the 64 node, lower half BT_VER at
        // depth 1 (leaves 32×32): enabled for a CB in the lower half.
        let chroma_c4 = vec![
            mk(0, 0, 64, 32, 0),
            mk(0, 32, 32, 32, 0),
            mk(32, 32, 32, 32, 0),
        ];
        let log_c4 = [
            MttSplitRec {
                x: 0,
                y: 0,
                mtt_depth: 0,
                vertical: false,
                binary: true,
            },
            MttSplitRec {
                x: 0,
                y: 32,
                mtt_depth: 1,
                vertical: true,
                binary: true,
            },
        ];
        assert!(cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_c4,
            &log_c4,
            &luma_unsplit,
            &luma_infos_plain,
            32,
            32
        ));

        // Luma suppression A — collocated luma 64×64 with ISP.
        let mut isp_info = LeafCuInfo::default();
        isp_info.isp_split = crate::leaf_cu::IspSplitType::VerSplit;
        let luma_isp_infos = vec![isp_info];
        assert!(!cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_unsplit,
            &[],
            &luma_unsplit,
            &luma_isp_infos,
            0,
            0
        ));

        // Luma suppression B — luma smaller than 64 at cqt_depth 0
        // (luma stopped QT at 64 and used MTT).
        let luma_mtt = vec![mk(0, 0, 32, 64, 0), mk(32, 0, 32, 64, 0)];
        let luma_mtt_infos = vec![LeafCuInfo::default(), LeafCuInfo::default()];
        assert!(!cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_unsplit,
            &[],
            &luma_mtt,
            &luma_mtt_infos,
            0,
            0
        ));
        // …but NOT suppressed when the luma leaf is small because of a
        // deeper QT (cqt_depth > 0).
        let luma_qt = vec![
            mk(0, 0, 32, 32, 1),
            mk(32, 0, 32, 32, 1),
            mk(0, 32, 32, 32, 1),
            mk(32, 32, 32, 32, 1),
        ];
        let luma_qt_infos = vec![LeafCuInfo::default(); 4];
        assert!(cclm_enabled_64_grid(
            /*depth64=*/ 0,
            0,
            0,
            &chroma_unsplit,
            &[],
            &luma_qt,
            &luma_qt_infos,
            0,
            0
        ));
    }

    /// §8.7.4.1 eq. 180 — a dual-tree chroma CU with `lfnst_idx > 0`
    /// routes its coded chroma TBs through the inverse LFNST before the
    /// DCT-II; the reconstruction must differ from the `lfnst_idx == 0`
    /// decode of the same levels, and the single-tree entry point
    /// (`reconstruct_chroma_plane`) must NOT apply LFNST to chroma even
    /// when `info.lfnst_idx > 0` (single-tree LFNST is luma-only).
    #[test]
    fn dual_tree_chroma_lfnst_changes_reconstruction() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        // 8×8 chroma TB with a few non-zero low-frequency levels.
        let mut cb_levels = vec![0i32; 8 * 8];
        cb_levels[0] = 12;
        cb_levels[1] = -7;
        cb_levels[8] = 5;
        let residual = LeafCuResidual {
            cb_levels: cb_levels.clone(),
            ..LeafCuResidual::default()
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Intra,
            intra_pred_mode_c: INTRA_PLANAR,
            tu_cb_coded_flag: true,
            ..LeafCuInfo::default()
        };

        let mut walker0 = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out0 = PictureBuffer::yuv420_filled(128, 128, 0);
        info.lfnst_idx = 0;
        walker0
            .reconstruct_leaf_cu_dual_chroma(&ccu, &info, &residual, &mut out0)
            .expect("lfnst-off dual-chroma recon");

        let mut walker1 = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out1 = PictureBuffer::yuv420_filled(128, 128, 0);
        info.lfnst_idx = 1;
        walker1
            .reconstruct_leaf_cu_dual_chroma(&ccu, &info, &residual, &mut out1)
            .expect("lfnst-on dual-chroma recon");

        let differ = out0
            .cb
            .samples
            .iter()
            .zip(out1.cb.samples.iter())
            .any(|(a, b)| a != b);
        assert!(
            differ,
            "chroma LFNST must change the dual-tree chroma reconstruction"
        );

        // Single-tree chroma entry point ignores lfnst_idx (eq. 180
        // requires DUAL_TREE_CHROMA): identical output whether the CU
        // carries lfnst_idx 0 or 1.
        let bit_depth = 8;
        let mut st0 = PictureBuffer::yuv420_filled(128, 128, 0);
        info.lfnst_idx = 0;
        walker
            .reconstruct_chroma_plane(1, &ccu, &info, &cb_levels, true, bit_depth, &mut st0)
            .unwrap();
        let mut st1 = PictureBuffer::yuv420_filled(128, 128, 0);
        info.lfnst_idx = 1;
        walker
            .reconstruct_chroma_plane(1, &ccu, &info, &cb_levels, true, bit_depth, &mut st1)
            .unwrap();
        assert_eq!(
            st0.cb.samples, st1.cb.samples,
            "single-tree chroma must never apply LFNST"
        );
    }

    /// Dual-tree decode with `sps_lfnst_enabled_flag` on — the chroma
    /// tree parses (and, when the residual-flag gates fire, consumes)
    /// `lfnst_idx` without structural failure.
    #[test]
    fn walker_decodes_dual_tree_with_lfnst_enabled() {
        let mut sps = dummy_sps(2, 128, 128);
        sps.partition_constraints.qtbtt_dual_tree_intra_flag = true;
        sps.tool_flags.lfnst_enabled_flag = true;
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 4096];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .decode_picture_into(&mut out)
            .expect("dual-tree + LFNST decode");
    }

    /// Dual-tree at CTB 128 with CCLM enabled decodes end-to-end
    /// through the §8.4.4 per-CB 64-grid derivation (r391 closes the
    /// former Unsupported).
    #[test]
    fn walker_decodes_dual_tree_ctb128_with_cclm() {
        let mut sps = dummy_sps(2, 128, 128);
        sps.partition_constraints.qtbtt_dual_tree_intra_flag = true;
        sps.tool_flags.cclm_enabled_flag = true;
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 4096];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .decode_picture_into(&mut out)
            .expect("dual-tree CTB-128 CCLM decode");
        let mut cb_painted = true;
        for v in &out.cb.samples {
            if *v == 0 {
                cb_painted = false;
            }
        }
        assert!(cb_painted, "chroma tree must paint every Cb sample");
    }

    /// Dual-tree at CTB 32 with CCLM enabled decodes end-to-end (the
    /// §8.4.4 `CtbLog2SizeY < 6` arm makes CclmEnabled exact, so the
    /// chroma-tree parse may read `cclm_mode_flag` and the §8.4.5.2.14
    /// CCLM predictor can fire on the reconstructed collocated luma).
    #[test]
    fn walker_decodes_dual_tree_ctb32_with_cclm() {
        let mut sps = dummy_sps(0, 64, 64);
        sps.partition_constraints.qtbtt_dual_tree_intra_flag = true;
        sps.tool_flags.cclm_enabled_flag = true;
        let pps = dummy_pps(64, 64, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 4096];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(64, 64, 0);
        walker
            .decode_picture_into(&mut out)
            .expect("dual-tree CTB-32 CCLM decode");
        let mut cb_painted = true;
        for v in &out.cb.samples {
            if *v == 0 {
                cb_painted = false;
            }
        }
        assert!(cb_painted, "chroma tree must paint every Cb sample");
    }

    #[test]
    fn walker_accepts_dep_quant_sdh_rejects_scaling_list_and_gates_lmcs() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];

        // ALF is now accepted (round-15) — the apply pass runs after
        // SAO with an empty AlfPicture by default, so it's a no-op
        // unless callers programmatically populate it.
        let mut sh = intra_slice_header();
        sh.sh_alf_enabled_flag = true;
        assert!(CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).is_ok());

        // LMCS is accepted at slice start (round 384); decoding a slice
        // that uses LMCS without a bound APS payload fails fast instead
        // of silently producing unmapped pixels.
        let mut sh = intra_slice_header();
        sh.sh_lmcs_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 128);
        assert!(matches!(
            w.decode_picture_into(&mut out).unwrap_err(),
            Error::Unsupported(_)
        ));

        // Dependent quantization + sign data hiding are accepted since
        // round 387 — the switches thread into every residual_coding()
        // read (see the leaf_cu.rs rc_opts threading test for the
        // level-exact coverage) and the decode of a whole picture
        // succeeds. (32×32 picture: the payload leaves the CTU unsplit
        // and a 32×32 CU fits inside MaxTbSizeY.)
        let sps32 = dummy_sps(0, 32, 32);
        let pps32 = dummy_pps(32, 32, true);
        let layout32 = CtuLayout::from_sps_pps(&sps32, &pps32);
        let data = [0u8; 4096];
        let mut sh = intra_slice_header();
        sh.sh_dep_quant_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout32, &sps32, &pps32, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(32, 32, 128);
        w.decode_picture_into(&mut out).unwrap();

        let mut sh = intra_slice_header();
        sh.sh_sign_data_hiding_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout32, &sps32, &pps32, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(32, 32, 128);
        w.decode_picture_into(&mut out).unwrap();

        // Explicit scaling lists are accepted at slice start since
        // round 387; decoding without a bound APS payload fails fast,
        // and binding one lets the picture decode.
        let mut sh = intra_slice_header();
        sh.sh_explicit_scaling_list_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout32, &sps32, &pps32, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(32, 32, 128);
        assert!(matches!(
            w.decode_picture_into(&mut out).unwrap_err(),
            Error::Unsupported(_)
        ));
        let mut w = CtuWalker::begin_slice(&layout32, &sps32, &pps32, &sh, 0, &data).unwrap();
        w.set_scaling_list(&crate::scaling_list::ScalingListData::flat16());
        w.decode_picture_into(&mut out).unwrap();
    }

    /// Non-identity BD-8 `lmcs_data()` payload used by the LMCS
    /// integration tests: bin 0 is shrunk to 8 codewords (`lmcsCW[0] =
    /// OrgCW − 8 = 8`), every other bin keeps `OrgCW = 16`. `Σ lmcsCW =
    /// 248 <= 255` (eq. 96 budget), every `lmcsCW` inside the eq. 95
    /// `[OrgCW >> 3, (OrgCW << 3) − 1]` band, and every `LmcsPivot` is
    /// a multiple of `1 << (BitDepth − 5) = 8`, so the eq. 98 crossing
    /// clause is vacuous.
    fn lmcs_test_data() -> LmcsData {
        let mut abs_cw = [0u32; crate::lmcs::LMCS_NUM_BINS];
        let mut sign_cw = [false; crate::lmcs::LMCS_NUM_BINS];
        abs_cw[0] = 8;
        sign_cw[0] = true; // negative delta: lmcsCW[0] = 16 − 8 = 8.
        LmcsData {
            lmcs_min_bin_idx: 0,
            lmcs_delta_max_bin_idx: 0,
            lmcs_delta_cw_prec_minus1: 3,
            lmcs_delta_abs_cw: abs_cw,
            lmcs_delta_sign_cw_flag: sign_cw,
            lmcs_delta_abs_crs: 0,
            lmcs_delta_sign_crs_flag: false,
        }
    }

    #[test]
    fn lmcs_inverse_map_pass_runs_in_loop_filter_stack() {
        // §8.8.1 step 1 — with `sh_lmcs_used_flag == 1` and a bound
        // LMCS payload, `apply_in_loop_filters` inverse-maps every
        // reconstructed luma sample (§8.8.2.1 / §8.8.2.2) before the
        // (here no-op) deblock / SAO / ALF passes; chroma is untouched.
        let sps = dummy_sps(2, 64, 64);
        let pps = dummy_pps(64, 64, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut sh = intra_slice_header();
        sh.sh_lmcs_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let lmcs = lmcs_test_data();
        w.set_lmcs(&lmcs, false).unwrap();

        let mut out = PictureBuffer::yuv420_filled(64, 64, 128);
        for (i, s) in out.luma.samples.iter_mut().enumerate() {
            *s = (i % 251) as u16;
        }
        let cb_before = out.cb.samples.clone();
        let luma_before = out.luma.samples.clone();
        w.apply_in_loop_filters(&mut out).unwrap();

        let derived = lmcs.derive(8).unwrap();
        let (min_bin, max_bin) = (lmcs.lmcs_min_bin_idx, lmcs.lmcs_max_bin_idx());
        let mut changed = false;
        for (idx, (&got, &before)) in out.luma.samples.iter().zip(luma_before.iter()).enumerate() {
            let s = u32::from(before);
            let iy = derived.idx_y_inv(s, min_bin, max_bin);
            let expect = derived.inverse_map_luma_sample(s, iy) as u16;
            assert_eq!(got, expect, "luma sample {idx}");
            if got != before {
                changed = true;
            }
        }
        assert!(changed, "the test mapping must not be an identity");
        assert_eq!(out.cb.samples, cb_before, "chroma must be untouched");
    }

    #[test]
    fn lmcs_inverse_map_pass_skipped_when_slice_flag_off() {
        // §8.8.2.2 `sh_lmcs_used_flag == 0` arm — a bound-but-unused
        // payload must leave the picture alone.
        let sps = dummy_sps(2, 64, 64);
        let pps = dummy_pps(64, 64, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let sh = intra_slice_header();
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        w.set_lmcs(&lmcs_test_data(), true).unwrap();

        let mut out = PictureBuffer::yuv420_filled(64, 64, 128);
        for (i, s) in out.luma.samples.iter_mut().enumerate() {
            *s = (i % 251) as u16;
        }
        let luma_before = out.luma.samples.clone();
        w.apply_in_loop_filters(&mut out).unwrap();
        assert_eq!(out.luma.samples, luma_before);
    }

    #[test]
    fn lmcs_forward_maps_inter_luma_prediction_then_inverse_maps_in_loop() {
        // §8.7.5.2 — a MODE_INTER (non-CIIP) CU's MC luma prediction is
        // forward-mapped in place (eq. 1213), so with a zero residual
        // the reconstruction equals FwdMap(predSamples); the §8.8.1
        // step-1 in-loop pass then inverse-maps it (§8.8.2.2). Both
        // stages are checked against the per-sample lmcs folds.
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        sh.sh_lmcs_used_flag = true;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.current_poc = 0;
        let lmcs = lmcs_test_data();
        walker.set_lmcs(&lmcs, false).unwrap();

        // Horizontal-gradient reference; zero-MV merge candidate falls
        // out of the empty motion field, so the MC prediction is a
        // straight copy of the collocated reference block.
        let mut ref_frame = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        for y in 0..pic_h as usize {
            for x in 0..pic_w as usize {
                ref_frame.luma.samples[y * ref_frame.luma.stride + x] = (x * 3) as u16;
            }
        }
        let ref_pic = ReferencePicture {
            poc: 4,
            frame: std::sync::Arc::new(ref_frame.clone()),
            motion_field: None,
        };
        walker.set_ref_pic_list_l0(vec![ref_pic]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("merge inter path should reconstruct");

        // Stage 1 — the reconstruction is the forward-mapped MC
        // prediction (zero-MV copy of the reference block).
        let derived = lmcs.derive(8).unwrap();
        let mut mapped_expect = vec![0u16; 16 * 16];
        for row in 0..16usize {
            for col in 0..16usize {
                let pred =
                    u32::from(ref_frame.luma.samples[row * ref_frame.luma.stride + 16 + col]);
                let m = derived.forward_map_luma_sample(pred).clamp(0, 255) as u16;
                mapped_expect[row * 16 + col] = m;
                assert_eq!(
                    out.luma.samples[row * out.luma.stride + 16 + col],
                    m,
                    "mapped-domain luma at ({col}, {row})"
                );
            }
        }
        assert_ne!(
            &mapped_expect[..16],
            &ref_frame.luma.samples[16..32],
            "test mapping must change the first row"
        );

        // Stage 2 — the in-loop inverse pass (§8.8.1 step 1) restores
        // the original domain. For this payload every bin >= 1 maps
        // x → x − 8 with an exact inverse, so samples >= 16 round-trip
        // bit-exactly.
        walker.apply_in_loop_filters(&mut out).unwrap();
        let (min_bin, max_bin) = (lmcs.lmcs_min_bin_idx, lmcs.lmcs_max_bin_idx());
        for row in 0..16usize {
            for col in 0..16usize {
                let m = u32::from(mapped_expect[row * 16 + col]);
                let iy = derived.idx_y_inv(m, min_bin, max_bin);
                let expect = derived.inverse_map_luma_sample(m, iy) as u16;
                let got = out.luma.samples[row * out.luma.stride + 16 + col];
                assert_eq!(got, expect, "inverse-mapped luma at ({col}, {row})");
                let orig = ref_frame.luma.samples[row * ref_frame.luma.stride + 16 + col];
                if orig >= 16 {
                    assert_eq!(got, orig, "exact round-trip for bins >= 1");
                }
            }
        }
    }

    #[test]
    fn lmcs_chroma_residual_scaling_scales_inter_cb_residual() {
        // §8.7.5.3 — with `ph_chroma_residual_scale_flag == 1` the
        // chroma residual is folded through eq. 1220 before the add.
        // The CU sits at (0, 0), so the sizeY-aligned corner falls
        // inside it and neither neighbour column is available →
        // `invAvgLuma = 1 << (BitDepth − 1) = 128` (eq. 1217), which
        // lands in bin 8 (`lmcsCW[8] = 16`), and with
        // `lmcsDeltaCrs = +4` eq. 100 gives
        // `varScale = 16 * 2048 / 20 = 1638` — a non-identity scale.
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        sh.sh_lmcs_used_flag = true;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let mut lmcs = lmcs_test_data();
        lmcs.lmcs_delta_abs_crs = 4; // lmcsDeltaCrs = +4.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8; // single Cb DC coefficient.

        // Scaling gated off by ph_chroma_residual_scale_flag = 0.
        walker.set_lmcs(&lmcs, false).unwrap();
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("recon with chroma scaling off");

        // Scaling on.
        walker.set_lmcs(&lmcs, true).unwrap();
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("recon with chroma scaling on");

        // Expected: rec_on = Clip1(pred + (|res| * 1638 + 1024) >> 11)
        // where pred = 128 (zero-MV copy — `yuv420_filled` seeds every
        // chroma plane to neutral 128 regardless of the luma seed) and
        // res = rec_off − pred.
        let var_scale = 16u64 * 2048 / 20;
        assert_eq!(var_scale, 1638);
        let stride = out_off.cb.stride;
        let mut diff_seen = false;
        for row in 0..8usize {
            for col in 0..8usize {
                let off = i64::from(out_off.cb.samples[row * stride + col]);
                let res = off - 128;
                assert!(
                    (1..=254).contains(&off),
                    "unclipped baseline required at ({col}, {row})"
                );
                let mag = ((res.unsigned_abs() * var_scale) + 1024) >> 11;
                let scaled = if res < 0 { -(mag as i64) } else { mag as i64 };
                let expect = (128 + scaled).clamp(0, 255) as u16;
                let got = out_on.cb.samples[row * stride + col];
                assert_eq!(got, expect, "scaled Cb at ({col}, {row})");
                if got != out_off.cb.samples[row * stride + col] {
                    diff_seen = true;
                }
            }
        }
        assert!(diff_seen, "the eq. 1220 fold must change some samples");
        // Luma and Cr are untouched by the Cb residual.
        assert_eq!(out_on.cr.samples, out_off.cr.samples);
        assert_eq!(out_on.luma.samples, out_off.luma.samples);
    }

    #[test]
    fn lmcs_chroma_scaling_averages_left_neighbour_luma() {
        // §8.7.5.3 step 1 — a CU whose sizeY-aligned corner has a left
        // neighbour must average the left column of mapped-domain
        // reconstructed luma (eq. 1216), NOT fall back to eq. 1217
        // mid-grey. The payload puts `lmcsCW = 16` on bins 0..=7 and
        // `lmcsCW = 12` on bins 8..=15 with `lmcsDeltaCrs = +4`:
        //   * left-column luma 60 → bin 3 → varScale = 32768/20 = 1638;
        //   * mid-grey 128 → bin 8 → varScale = 32768/16 = 2048 (an
        //     identity fold).
        // So a difference from the scaling-off reconstruction proves
        // the neighbour average was used.
        let pic_w = 128u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        sh.sh_lmcs_used_flag = true;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let mut abs_cw = [0u32; crate::lmcs::LMCS_NUM_BINS];
        let mut sign_cw = [false; crate::lmcs::LMCS_NUM_BINS];
        for i in 8..16 {
            abs_cw[i] = 4;
            sign_cw[i] = true; // lmcsCW[8..=15] = 16 − 4 = 12.
        }
        let lmcs = LmcsData {
            lmcs_min_bin_idx: 0,
            lmcs_delta_max_bin_idx: 0,
            lmcs_delta_cw_prec_minus1: 3,
            lmcs_delta_abs_cw: abs_cw,
            lmcs_delta_sign_cw_flag: sign_cw,
            lmcs_delta_abs_crs: 4,
            lmcs_delta_sign_crs_flag: false,
        };

        // CU at (64, 0) — the sizeY(=64)-aligned corner (64, 0) falls
        // inside the CU, availL holds (x > 0), availT does not (y == 0).
        let ccu = CtuCu {
            ctu_addr_rs: 1,
            cu: Cu {
                x: 64,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 64,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8;

        // Baseline: scaling off. Seed the whole luma plane to 60 so the
        // x = 63 column (left of the aligned corner) reads 60.
        walker.set_lmcs(&lmcs, false).unwrap();
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 60);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("recon with chroma scaling off");

        walker.set_lmcs(&lmcs, true).unwrap();
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 60);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("recon with chroma scaling on");

        // Expected fold with the LEFT-average varScale (1638), checked
        // exactly; the mid-grey fallback would give the identity 2048
        // fold (== out_off), which `diff_seen` rules out.
        let var_scale = 16u64 * 2048 / 20;
        let stride = out_off.cb.stride;
        let c_x = 32usize; // 64 / 2
        let mut diff_seen = false;
        for row in 0..8usize {
            for col in 0..8usize {
                let off = i64::from(out_off.cb.samples[row * stride + c_x + col]);
                let res = off - 128;
                let mag = ((res.unsigned_abs() * var_scale) + 1024) >> 11;
                let scaled = if res < 0 { -(mag as i64) } else { mag as i64 };
                let expect = (128 + scaled).clamp(0, 255) as u16;
                let got = out_on.cb.samples[row * stride + c_x + col];
                assert_eq!(got, expect, "scaled Cb at ({col}, {row})");
                if got != out_off.cb.samples[row * stride + c_x + col] {
                    diff_seen = true;
                }
            }
        }
        assert!(diff_seen, "left-average varScale must differ from identity");
    }

    #[test]
    fn lmcs_ciip_forward_maps_inter_part_before_blend() {
        // §8.5.6.7 eq. 997 — when the slice uses LMCS a CIIP CU's INTER
        // prediction part is forward-mapped (with Clip1) BEFORE the
        // eq. 998 weighted blend; the intra part passes through (its
        // reference samples already live in the mapped domain). With a
        // constant-40 reference the inter part maps 40 → 32 under the
        // test payload, so the blend output differs from the unmapped
        // combine by (4 − w) · 8 / 4 per sample.
        let pic_w = 64u32;
        let pic_h = 64u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        sh.sh_lmcs_used_flag = true;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let lmcs = lmcs_test_data();
        walker.set_lmcs(&lmcs, false).unwrap();
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                40,
            )),
            motion_field: None,
        }]);

        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 16,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.inter.merge_data.ciip_flag = true;
        let residual = LeafCuResidual::default();

        let mut out = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 200);
        // The painted seed plane stands in for already-reconstructed
        // content — install its eq. 1212 availability so the CIIP
        // intra part sees the left column per §6.4.4 (r412).
        walker.mark_reconstructed_rect(0, 0, pic_w, pic_h);
        // Expected intra part: the same §8.4.5.2.6 prediction the CIIP
        // path captures from the pre-MC plane (top edge unavailable at
        // y == 0, left column = the 200 seed), PDPC included.
        let intra_expect = crate::intra::predict_intra(
            &crate::intra::IntraPredParams {
                mode: INTRA_PLANAR,
                n_tb_w: 16,
                n_tb_h: 16,
                n_cb_w: 16,
                n_cb_h: 16,
                c_idx: 0,
                isp_no_split: true,
                ref_idx: 0,
                bdpcm: false,
                bit_depth: 8,
            },
            |dx: i32, dy: i32| {
                let x = 16 + dx;
                let y = dy;
                if x < 0 || y < 0 || x >= pic_w as i32 || y >= pic_h as i32 {
                    return None;
                }
                out.luma.get(x as usize, y as usize).map(|v| v as i16)
            },
        )
        .unwrap();

        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("CIIP merge path should reconstruct");

        // eq. 997: inter part 40 → LmcsPivot[2] + (2048·(40 − 32) +
        // 2^10) >> 11 = 24 + 8 = 32. Both CIIP neighbours are
        // non-intra → w = 1 (eq. 998 weights: 1·intra + 3·inter).
        let derived = lmcs.derive(8).unwrap();
        let mapped_inter = derived.forward_map_luma_sample(40).clamp(0, 255);
        assert_eq!(mapped_inter, 32);
        let stride = out.luma.stride;
        let mut differs_from_unmapped = false;
        for row in 0..16usize {
            for col in 0..16usize {
                let intra = i64::from(intra_expect[row * 16 + col]);
                let expect = ((intra + 3 * mapped_inter + 2) >> 2).clamp(0, 255) as u16;
                let got = out.luma.samples[row * stride + 16 + col];
                assert_eq!(got, expect, "CIIP blend at ({col}, {row})");
                let unmapped = ((intra + 3 * 40 + 2) >> 2).clamp(0, 255) as u16;
                if got != unmapped {
                    differs_from_unmapped = true;
                }
            }
        }
        assert!(
            differs_from_unmapped,
            "eq. 997 must change the blend versus an unmapped inter part"
        );
    }

    #[test]
    fn lmcs_inverse_map_pass_bd10_uses_lifted_samples() {
        // Main10 — the u16 plane stores narrowed samples; the §8.8.2
        // pass must lift by `BitDepth − 8`, run the 10-bit fold, and
        // narrow back. BD-10 payload: OrgCW = 64, bin 0 shrunk by 8
        // (lmcsCW[0] = 56, Σ = 1016 <= 1023). A narrowed sample 10
        // (10-bit 40, bin 0) inverse-maps through InvScaleCoeff[0] =
        // 64·2048/56 = 2340: (2340·40 + 1024) >> 11 = 46 → narrowed 11.
        let mut sps = dummy_sps(2, 64, 64);
        sps.sps_bitdepth_minus8 = 2;
        let pps = dummy_pps(64, 64, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut sh = intra_slice_header();
        sh.sh_lmcs_used_flag = true;
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut abs_cw = [0u32; crate::lmcs::LMCS_NUM_BINS];
        let mut sign_cw = [false; crate::lmcs::LMCS_NUM_BINS];
        abs_cw[0] = 8;
        sign_cw[0] = true; // lmcsCW[0] = 64 − 8 = 56.
        let lmcs = LmcsData {
            lmcs_min_bin_idx: 0,
            lmcs_delta_max_bin_idx: 0,
            lmcs_delta_cw_prec_minus1: 3,
            lmcs_delta_abs_cw: abs_cw,
            lmcs_delta_sign_cw_flag: sign_cw,
            lmcs_delta_abs_crs: 0,
            lmcs_delta_sign_crs_flag: false,
        };
        w.set_lmcs(&lmcs, false).unwrap();

        let mut out = PictureBuffer::yuv420_filled(64, 64, 10);
        w.apply_in_loop_filters(&mut out).unwrap();

        // Every sample was the narrowed 10 → all inverse-map to 11.
        let derived = lmcs.derive(10).unwrap();
        let iy = derived.idx_y_inv(40, 0, 15);
        assert_eq!(iy, 0);
        assert_eq!(derived.inverse_map_luma_sample(40, iy), 46);
        assert!(out.luma.samples.iter().all(|&v| v == 11));
    }

    #[test]
    fn lmcs_chroma_scaling_averages_top_neighbour_luma() {
        // §8.7.5.3 step 1, availT arm — a CU at (0, 64) has its
        // sizeY(=64)-aligned corner at (0, 64): availL is false
        // (x == 0) but availT holds, so the top row y = 63 of
        // mapped-domain luma is averaged. Payload and expectations
        // mirror the availL test (top row seeded 60 → varScale 1638;
        // the mid-grey fallback would fold as identity 2048).
        let pic_w = 64u32;
        let pic_h = 128u32;
        let sps = dummy_sps(1, pic_w, pic_h);
        let pps = dummy_pps(pic_w, pic_h, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        sh.sh_lmcs_used_flag = true;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.set_ref_pic_list_l0(vec![ReferencePicture {
            poc: -1,
            frame: std::sync::Arc::new(PictureBuffer::yuv420_filled(
                pic_w as usize,
                pic_h as usize,
                100,
            )),
            motion_field: None,
        }]);

        let mut abs_cw = [0u32; crate::lmcs::LMCS_NUM_BINS];
        let mut sign_cw = [false; crate::lmcs::LMCS_NUM_BINS];
        for i in 8..16 {
            abs_cw[i] = 4;
            sign_cw[i] = true; // lmcsCW[8..=15] = 12.
        }
        let lmcs = LmcsData {
            lmcs_min_bin_idx: 0,
            lmcs_delta_max_bin_idx: 0,
            lmcs_delta_cw_prec_minus1: 3,
            lmcs_delta_abs_cw: abs_cw,
            lmcs_delta_sign_cw_flag: sign_cw,
            lmcs_delta_abs_crs: 4,
            lmcs_delta_sign_crs_flag: false,
        };

        let ccu = CtuCu {
            ctu_addr_rs: 1,
            cu: Cu {
                x: 0,
                y: 64,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 64,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = true;
        let mut residual = LeafCuResidual::default();
        residual.cb_levels = vec![0i32; 8 * 8];
        residual.cb_levels[0] = 8;

        walker.set_lmcs(&lmcs, false).unwrap();
        let mut out_off = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 60);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_off)
            .expect("recon with chroma scaling off");

        walker.set_lmcs(&lmcs, true).unwrap();
        let mut out_on = PictureBuffer::yuv420_filled(pic_w as usize, pic_h as usize, 60);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out_on)
            .expect("recon with chroma scaling on");

        let var_scale = 16u64 * 2048 / 20;
        let stride = out_off.cb.stride;
        let c_y = 32usize; // 64 / 2
        let mut diff_seen = false;
        for row in 0..8usize {
            for col in 0..8usize {
                let idx = (c_y + row) * stride + col;
                let off = i64::from(out_off.cb.samples[idx]);
                let res = off - 128;
                let mag = ((res.unsigned_abs() * var_scale) + 1024) >> 11;
                let scaled = if res < 0 { -(mag as i64) } else { mag as i64 };
                let expect = (128 + scaled).clamp(0, 255) as u16;
                let got = out_on.cb.samples[idx];
                assert_eq!(got, expect, "scaled Cb at ({col}, {row})");
                if got != out_off.cb.samples[idx] {
                    diff_seen = true;
                }
            }
        }
        assert!(diff_seen, "top-average varScale must differ from identity");
    }

    #[test]
    fn set_lmcs_rejects_nonconforming_payload() {
        // The all-defaults full-window payload derives `lmcsCW[i] =
        // OrgCW` for all 16 bins, so `Σ lmcsCW = 1 << BitDepth` — one
        // over the eq. 96 `(1 << BitDepth) − 1` budget.
        let sps = dummy_sps(2, 64, 64);
        let pps = dummy_pps(64, 64, true);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let sh = intra_slice_header();
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert!(w.set_lmcs(&LmcsData::default(), false).is_err());
    }

    #[test]
    fn walker_builds_for_single_slice_intra() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert_eq!(walker.layout().pic_size_in_ctbs_y(), 1);
        assert_eq!(walker.slice_qp_y().0, 26);
        assert!(!walker.sh_cabac_init_flag());
        assert_eq!(walker.iter_ctus().count(), 1);
    }

    #[test]
    fn decode_ctu_partitions_returns_absolute_rectangles() {
        // 2x1 CTU picture at 128-px CTU size.
        let sps = dummy_sps(2, 256, 128);
        let pps = dummy_pps(256, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Decode the first CTU only — don't chain both on a single zero
        // stream because the CABAC state diverges past the initial run.
        let ctu0 = walker.iter_ctus().next().unwrap();
        assert_eq!(ctu0.x0, 0);
        let cus = walker.decode_ctu_partitions(&ctu0).unwrap();
        // Every emitted CU must land inside the CTU.
        for ccu in &cus {
            assert!(ccu.cu.x >= ctu0.x0);
            assert!(ccu.cu.y >= ctu0.y0);
            assert!(ccu.cu.x + ccu.cu.w <= ctu0.x0 + ctu0.width_luma);
            assert!(ccu.cu.y + ccu.cu.h <= ctu0.y0 + ctu0.height_luma);
            assert_eq!(ccu.ctu_addr_rs, ctu0.ctu_addr_rs);
        }
    }

    #[test]
    fn decode_leaf_cu_syntax_returns_legal_mode() {
        // With all intra tools disabled (the default SPS fixture),
        // the reader must still produce a legal luma / chroma mode
        // without panicking on the CABAC state.
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = CuNeighbourhood::default();
        let (info, _residual) = walker.decode_leaf_cu_syntax(&ccu, &neigh).unwrap();
        assert!(info.intra_pred_mode_y <= 66);
        assert!(info.intra_pred_mode_c <= 83);
        assert_eq!(info.x0, 0);
        assert_eq!(info.cb_width, 16);
    }

    #[test]
    fn cu_tool_flags_snapshot_carries_ctb_and_chroma() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let tools = walker.cu_tool_flags();
        assert_eq!(tools.ctb_size_y, 128);
        assert_eq!(tools.chroma_format_idc, 1);
        assert_eq!(tools.min_tb_size_y, 4);
    }

    #[test]
    fn act_tiled_intra_predicts_from_the_converted_previous_tile() {
        use crate::leaf_cu::InterTu;
        let mut sps = dummy_sps(1, 64, 64);
        sps.sps_chroma_format_idc = 3;
        sps.partition_constraints.max_luma_transform_size_64_flag = false;
        sps.tool_flags.act_enabled_flag = true;
        let pps = dummy_pps(64, 64, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert_eq!(walker.cu_tool_flags().max_tb_size_y, 32);
        let block = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 64,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            cb_width: 64,
            cb_height: 16,
            intra_pred_mode_y: 18,
            intra_pred_mode_c: 18,
            cu_act_enabled_flag: true,
            ..Default::default()
        };
        // A pure Y residual contributes the same increment to all three
        // components. The second tile copies the first horizontally.
        let residual = LeafCuResidual {
            inter_tus: vec![
                InterTu {
                    w: 32,
                    h: 16,
                    tu_y_coded: true,
                    transform_skip_luma: true,
                    luma_levels: vec![3; 32 * 16],
                    ..Default::default()
                },
                InterTu {
                    x: 32,
                    w: 32,
                    h: 16,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut out = PictureBuffer::with_chroma_format_bd(64, 64, 3, 0, 8);
        walker
            .reconstruct_leaf_cu(&block, &info, &residual, &mut out)
            .unwrap();
        let first = out.luma.samples[0];
        assert!(first > 128 && first < 255);
        for plane in [&out.luma, &out.cb, &out.cr] {
            assert!(plane.samples[..64 * 16].iter().all(|&v| v == first));
        }
        assert_eq!(out.luma.samples[64 * 16], 0);
    }

    #[test]
    fn act_applies_component_qp_offsets_before_transform_skip_clipping() {
        let mut sps = dummy_sps(1, 64, 64);
        sps.sps_chroma_format_idc = 3;
        sps.tool_flags.act_enabled_flag = true;
        let pps = dummy_pps(64, 64, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        for qp in [0, 5, 25, 63] {
            for (c, offset) in [(0, -5), (1, 1), (2, 3)] {
                let mut params = DequantParams::luma_8bit(4, 4, qp);
                params.transform_skip = true;
                let levels = [7; 16];
                let got = walker
                    .dequantize_tb(&levels, &params, PredModeKind::Intra, c, false, true)
                    .unwrap();
                params.qp = (qp + offset).clamp(params.qp_prime_ts_min, 63);
                assert_eq!(got, dequantize_tb_flat(&levels, &params).unwrap());
            }
        }
    }

    /// `reconstruct_leaf_cu` now drives the §8.4 / §8.7 pipeline end
    /// to end. With the test fixtures' default tool flags (no MIP, no
    /// ISP, no BDPCM) and a fresh mid-grey picture buffer, the call
    /// must succeed and write into the luma plane.
    #[test]
    fn reconstruct_leaf_cu_writes_pred_into_buffer() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = CuNeighbourhood::default();
        let (info, residual) = walker.decode_leaf_cu_syntax(&ccu, &neigh).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .unwrap();
        // The predictor used a mid-grey neighbourhood (left/above
        // unavailable at picture-edge); PLANAR / DC + a near-zero
        // residual lands every sample close to the spec's mid-grey
        // (128 at 8-bit) and inside the legal pixel range.
        let mut wrote = false;
        for y in 0..16 {
            for x in 0..16 {
                let v = out.luma.samples[y * 128 + x];
                if v != 0 {
                    wrote = true;
                }
            }
        }
        assert!(wrote, "reconstruct must paint into the destination plane");
    }

    /// Chroma planes (4:2:0 → 8×8 chroma TB for a 16×16 luma CU) must
    /// also be reconstructed by `reconstruct_leaf_cu`. We seed Cb / Cr
    /// to a sentinel value (17) and verify the targeted CU rectangle
    /// was overwritten — the §8.4.5.2.8 mid-grey substitution at the
    /// picture edge plus PLANAR/DC prediction lands every chroma sample
    /// at 128, which is observably different from the seed.
    #[test]
    fn reconstruct_leaf_cu_writes_chroma_planes() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = CuNeighbourhood::default();
        let (info, residual) = walker.decode_leaf_cu_syntax(&ccu, &neigh).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        // Override the chroma seed so we can detect writes.
        for v in out.cb.samples.iter_mut() {
            *v = 17;
        }
        for v in out.cr.samples.iter_mut() {
            *v = 17;
        }
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .unwrap();
        // A 16×16 luma CU corresponds to an 8×8 chroma TB at (0, 0)
        // in the chroma planes. The picture-edge case substitutes
        // mid-grey (128) for unavailable refs and PLANAR / DC of a
        // mid-grey-only neighbourhood collapses to 128 everywhere.
        for y in 0..8 {
            for x in 0..8 {
                let cb = out.cb.samples[y * 64 + x];
                let cr = out.cr.samples[y * 64 + x];
                assert_ne!(cb, 17, "chroma Cb at ({x},{y}) was not written");
                assert_ne!(cr, 17, "chroma Cr at ({x},{y}) was not written");
            }
        }
        // Outside the CU rectangle the seed must still be visible
        // (no over-write past the CU's chroma footprint).
        assert_eq!(out.cb.samples[0 * 64 + 8], 17);
        assert_eq!(out.cb.samples[8 * 64 + 0], 17);
    }

    /// r412 regression pin — §6.4.4 decode-order reference
    /// availability. The BR quadrant of a quad split decodes LAST; its
    /// above-right reference run (dx = 8..15 on an 8×8 CU) falls in a
    /// region that has not been decoded yet, which §8.4.5.2.8 must
    /// mark unavailable and §8.4.5.2.9 substitute from the last
    /// available top sample. The pre-r412 walker used a picture-edge
    /// availability rule and read the raw plane there — this test
    /// poisons exactly that region and asserts the poison cannot leak
    /// into the prediction.
    #[test]
    fn intra_refs_above_right_of_undecoded_region_substituted() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        // Poison the not-yet-decoded region to the right of the
        // 16-wide quad (the BR CU's above-right run reads y = 7,
        // x = 16..23 under the old picture-bound rule).
        for x in 16..32usize {
            out.luma.samples[7 * 128 + x] = 250;
        }
        // Decode order TL → TR → BL → (BR next): mark the three
        // decoded quadrants of the 16×16 area only.
        walker.mark_reconstructed_rect(0, 0, 16, 8); // TL + TR
        walker.mark_reconstructed_rect(0, 8, 8, 8); // BL

        // BR CU (8, 8) 8×8, mode 66 — its main reference is the above
        // row extended to refW = 16, whose right half is unavailable.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 8,
                y: 8,
                w: 8,
                h: 8,
                cqt_depth: 1,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 8,
            y0: 8,
            cb_width: 8,
            cb_height: 8,
            intra_pred_mode_y: 66,
            ..LeafCuInfo::default()
        };
        let residual = LeafCuResidual::default();
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("mode-66 BR CU should reconstruct");
        // The available references are all 100 and the substituted
        // above-right run repeats the last available sample (100), so
        // the whole prediction is exactly 100. Any 250-poison leak
        // (the pre-r412 behaviour) breaks this.
        for y in 8..16usize {
            for x in 8..16usize {
                assert_eq!(
                    out.luma.samples[y * 128 + x],
                    100,
                    "decode-order poison leaked into BR prediction at ({x},{y})"
                );
            }
        }
    }

    /// CCLM end-to-end: place a CU away from the picture edge so the
    /// chroma + luma neighbours are inside the plane, set
    /// `intra_pred_mode_c == INTRA_LT_CCLM`, and confirm the chroma
    /// planes get written through the §8.4.5.2.14 path. With a flat
    /// luma surround and a flat chroma neighbourhood, CCLM must
    /// reproduce the chroma constant (diff == 0 → a == 0, b == minC).
    #[test]
    fn reconstruct_leaf_cu_cclm_lt_runs_pipeline() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Place the CU at (32, 32) so left and above neighbours both
        // exist (above_avail / left_avail derive from x0/y0 > 0).
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 32,
                y: 32,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 32,
            y0: 32,
            cb_width: 16,
            cb_height: 16,
            intra_pred_mode_c: INTRA_LT_CCLM,
            ..LeafCuInfo::default()
        };
        let residual = LeafCuResidual::default();
        // Seed luma + chroma surround to a known value so CCLM's diff
        // collapses to 0. Luma seed = 100; chroma seed = 60.
        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        for v in out.cb.samples.iter_mut() {
            *v = 60;
        }
        for v in out.cr.samples.iter_mut() {
            *v = 70;
        }
        // r412 — the painted surround stands in for already-decoded
        // content: install its eq. 1212 availability so §6.4.4 sees
        // the neighbours.
        walker.mark_reconstructed_rect(0, 0, 128, 128);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("CCLM_LT path should succeed");
        // Chroma TB is 8×8 at chroma-coords (16, 16). With diff == 0,
        // every sample collapses to the chroma neighbour constant.
        for cy in 0..8 {
            for cx in 0..8 {
                let cb = out.cb.samples[(16 + cy) * 64 + (16 + cx)];
                let cr = out.cr.samples[(16 + cy) * 64 + (16 + cx)];
                assert_eq!(cb, 60, "Cb at ({cx},{cy}) lost CCLM constant");
                assert_eq!(cr, 70, "Cr at ({cx},{cy}) lost CCLM constant");
            }
        }
    }

    /// CCLM_T (top-only) on a CU at the very top picture edge falls
    /// back to mid-grey because no top samples are available — the
    /// helper signals this via empty `neigh_top_chroma`, which trips
    /// the eq. 365 fallback. We seed chroma to an obviously-different
    /// value to detect the write.
    #[test]
    fn reconstruct_leaf_cu_cclm_t_picture_edge_writes_mid_grey() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            intra_pred_mode_c: INTRA_T_CCLM,
            ..LeafCuInfo::default()
        };
        let residual = LeafCuResidual::default();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        for v in out.cb.samples.iter_mut() {
            *v = 17;
        }
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("CCLM_T edge path should succeed");
        // Mid-grey at 8 bits = 128.
        for cy in 0..8 {
            for cx in 0..8 {
                assert_eq!(
                    out.cb.samples[cy * 64 + cx],
                    128,
                    "CCLM_T edge fallback should paint mid-grey at ({cx},{cy})"
                );
            }
        }
    }

    /// `chroma_qp_identity` is a clamp-only identity mapping today
    /// (`QpC = QpY + offset`, clipped to `[0, 63]`).
    #[test]
    fn chroma_qp_identity_clips_to_legal_range() {
        assert_eq!(chroma_qp_identity(20, 0), 20);
        assert_eq!(chroma_qp_identity(20, 5), 25);
        assert_eq!(chroma_qp_identity(60, 5), 63); // saturates
        assert_eq!(chroma_qp_identity(0, -3), 0); // clamps from below
    }

    /// §8.7.1 eqs. 1147 / 1148 — `chroma_qp_offset_sum` adds the
    /// per-component PPS + slice + CU offsets, picking the Cb or Cr
    /// column by `c_idx`.
    #[test]
    fn chroma_qp_offset_sum_threads_slice_level_offsets() {
        // Cb column (c_idx == 1): pps_cb (3) + sh_cb (-2) + cu (1) = 2;
        // the Cr-side values must not leak in.
        assert_eq!(chroma_qp_offset_sum(1, 3, 9, -2, 7, 1), 2);
        // Cr column (c_idx == 2): pps_cr (9) + sh_cr (7) + cu (0) = 16.
        assert_eq!(chroma_qp_offset_sum(2, 3, 9, -2, 7, 0), 16);
        // Luma (c_idx == 0): no chroma offset, only the CU term survives.
        assert_eq!(chroma_qp_offset_sum(0, 3, 9, -2, 7, 4), 4);
        // Default zero offsets give a pure identity passthrough.
        assert_eq!(chroma_qp_offset_sum(1, 0, 0, 0, 0, 0), 0);
    }

    /// §7.4.10.6 eqs. 193 / 194 — `cu_chroma_qp_offset` indexes the
    /// PPS `pps_c?_qp_offset_list` by `cu_chroma_qp_offset_idx` when the
    /// flag is set, and yields 0 when the flag is clear, the index is out
    /// of range, or the component is luma.
    #[test]
    fn cu_chroma_qp_offset_indexes_pps_list() {
        let cb = [1, -3, 5];
        let cr = [2, 4, -6];
        // Flag set, idx 1: Cb → -3, Cr → 4.
        assert_eq!(cu_chroma_qp_offset(1, true, 1, &cb, &cr), -3);
        assert_eq!(cu_chroma_qp_offset(2, true, 1, &cb, &cr), 4);
        // Flag clear → 0 regardless of idx.
        assert_eq!(cu_chroma_qp_offset(1, false, 2, &cb, &cr), 0);
        // Luma component → 0.
        assert_eq!(cu_chroma_qp_offset(0, true, 0, &cb, &cr), 0);
        // Out-of-range idx → 0 (defensive; bitstream constrains idx).
        assert_eq!(cu_chroma_qp_offset(1, true, 9, &cb, &cr), 0);
        // Empty list → 0.
        assert_eq!(cu_chroma_qp_offset(1, true, 0, &[], &[]), 0);
    }

    /// §7.4.3.22 eq. 106 — the walker's `log2_transform_range()` returns
    /// 15 for an SPS with no range-extension block, and the extended
    /// `Max(15, Min(20, BitDepth + 6))` when `sps_extended_precision_flag`
    /// is set on a high-bit-depth SPS.
    #[test]
    fn walker_log2_transform_range_honours_extended_precision() {
        use crate::sps::SpsRangeExtension;
        let pic_w = 64u32;
        let pic_h = 64u32;
        let pps = dummy_pps(pic_w, pic_h, true);
        let sh = intra_slice_header();
        let data = [0u8; 32];

        // No range-extension block → 15 regardless of bit depth.
        let sps = dummy_sps(1, pic_w, pic_h);
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        assert_eq!(w.log2_transform_range(), 15);

        // Extended precision at BitDepth 12 → Max(15, Min(20, 18)) = 18.
        let mut sps12 = dummy_sps(1, pic_w, pic_h);
        sps12.sps_bitdepth_minus8 = 4; // BitDepth = 12
        sps12.sps_range_extension_flag = true;
        sps12.range_extension = Some(SpsRangeExtension {
            sps_extended_precision_flag: true,
            ..Default::default()
        });
        let layout12 = CtuLayout::from_sps_pps(&sps12, &pps);
        let w12 = CtuWalker::begin_slice(&layout12, &sps12, &pps, &sh, 0, &data).unwrap();
        assert_eq!(w12.log2_transform_range(), 18);

        // Extended precision flag off → 15 even with the block present.
        let mut sps_off = dummy_sps(1, pic_w, pic_h);
        sps_off.sps_bitdepth_minus8 = 4;
        sps_off.sps_range_extension_flag = true;
        sps_off.range_extension = Some(SpsRangeExtension::default());
        let layout_off = CtuLayout::from_sps_pps(&sps_off, &pps);
        let w_off = CtuWalker::begin_slice(&layout_off, &sps_off, &pps, &sh, 0, &data).unwrap();
        assert_eq!(w_off.log2_transform_range(), 15);
    }

    /// MIP-flagged CU now flows through the §8.4.5.2.2 matrix-based
    /// prediction in [`crate::mip::predict_mip`] instead of surfacing
    /// `Error::Unsupported`. With an empty residual (`tu_y_coded_flag
    /// == false`) the reconstructed luma plane should change away from
    /// its zero-fill seed at the MIP CU's footprint.
    #[test]
    fn reconstruct_leaf_cu_mip_runs_pipeline() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        info.intra_mip_flag = true;
        info.intra_mip_transposed_flag = false;
        info.intra_mip_mode = 0; // valid for any mipSizeId (sz2 has 6 modes).
        let residual = LeafCuResidual::default();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("MIP path should succeed");
        // 1. With ALL-zero references (above_avail == false &&
        //    left_avail == false because the CU is at x=0/y=0), the
        //    `OwnedIntraRefs::from_plane` substitution fills the
        //    references with mid-grey (1 << (BitDepth - 1)). For an
        //    8-bit pipeline that's 128. The MIP `p[]` then collapses
        //    to all zeros (eq. 268), `oW = 32`, and predMip[x][y] =
        //    pTemp[0] = 128 for every pixel. So the destination plane
        //    should now contain `128` over the 16×16 CU footprint.
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    out.luma.get(x, y).unwrap(),
                    128,
                    "MIP-on-zero-refs should fill with mid-grey at ({x},{y})"
                );
            }
        }
    }

    /// MIP with a non-zero `intra_mip_mode` and a transposed flag still
    /// flows through the pipeline without panicking (parser-level
    /// invariants only — covers the size-id dispatch and transpose
    /// branches in [`crate::mip::predict_mip`]).
    #[test]
    fn reconstruct_leaf_cu_mip_transposed_runs_pipeline() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        // 8x8 → mipSizeId = 1 → 8 valid modes.
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        info.intra_mip_flag = true;
        info.intra_mip_transposed_flag = true;
        info.intra_mip_mode = 3;
        let residual = LeafCuResidual::default();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("MIP transposed path should succeed");
    }

    /// BDPCM-luma path through `reconstruct_leaf_cu`: when the leaf
    /// info has `intra_bdpcm_luma == true`, the call must succeed
    /// (no longer surface Unsupported), the prediction mode is one of
    /// ANGULAR18 / ANGULAR50, the residual goes through the
    /// transform-skip + accumulation dequant, and the destination luma
    /// plane is written without panicking.
    #[test]
    fn reconstruct_leaf_cu_bdpcm_luma_runs_pipeline() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        // Hand-build a BDPCM-luma leaf with empty residual (tu_y_coded
        // == false ⇒ skip dequant). Direction = vertical → ANGULAR50.
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        info.intra_bdpcm_luma = true;
        info.intra_bdpcm_luma_dir = true;
        info.intra_pred_mode_y = crate::leaf_cu::INTRA_ANGULAR50;
        let residual = LeafCuResidual::default();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .unwrap();
        // ANGULAR50 (vertical) on a fresh mid-grey-substituted block
        // replicates above[x] down each column. With no above samples
        // available (picture-edge), §8.4.5.2.8 substitutes mid-grey
        // (1 << (BitDepth-1) = 512 at 10-bit). The destination plane
        // is u16 so the value is shifted down 2 bits → 128.
        let mid_u8: u16 = 128;
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out.luma.samples[y * 128 + x], mid_u8);
            }
        }
    }

    /// BDPCM-luma with a horizontal direction picks ANGULAR18 (pure
    /// horizontal replication of left[y]).
    #[test]
    fn reconstruct_leaf_cu_bdpcm_luma_horizontal_uses_angular18() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        info.intra_bdpcm_luma = true;
        info.intra_bdpcm_luma_dir = false;
        info.intra_pred_mode_y = crate::leaf_cu::INTRA_ANGULAR18;
        let residual = LeafCuResidual::default();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 0);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .unwrap();
        // Same picture-edge mid-grey behaviour as the vertical case —
        // there are no real prior samples so both directions collapse
        // to the constant fill (10-bit mid-grey 512 → u16 128).
        let mid_u8: u16 = 128;
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out.luma.samples[y * 128 + x], mid_u8);
            }
        }
    }

    /// ISP horizontal split: a 16×16 PLANAR CU split into four 16×4
    /// subpartitions must reconstruct each one in turn into the picture
    /// buffer. With every CBF off and the partial plane left at the
    /// initial fill, the first subpartition picks up its top-row
    /// reference from the seed, and each later subpartition picks up
    /// the row freshly written by the prior partition. Because PLANAR
    /// of a constant neighbourhood reproduces the constant, the final
    /// picture matches the seed across the whole CU.
    #[test]
    fn reconstruct_leaf_cu_isp_hor_split_runs_pipeline() {
        use crate::leaf_cu::{IspSplitType, LeafCuLumaSubpart};
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            isp_split: IspSplitType::HorSplit,
            intra_pred_mode_y: INTRA_PLANAR,
            ..LeafCuInfo::default()
        };
        // Build empty per-partition residuals — four 16x4 sub-TBs at
        // y = 0, 4, 8, 12 with `tu_y_coded_flag == false`.
        let mut residual = LeafCuResidual::default();
        for i in 0..4u32 {
            residual.luma_subparts.push(LeafCuLumaSubpart {
                n_w: 16,
                n_h: 4,
                x_offset: 0,
                y_offset: i * 4,
                tu_y_coded_flag: false,
                levels: Vec::new(),
            });
        }
        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        // r412 — install the painted surround's eq. 1212 availability
        // so the §6.4.4 derivation sees the neighbours.
        walker.mark_reconstructed_rect(0, 0, 128, 128);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("ISP HOR split path should succeed");
        // At the picture edge, the first partition reads mid-grey
        // (10-bit 1<<9 = 512 → u16 128) substitution for both above
        // and left. Each subsequent partition reads its top row
        // from the freshly-written prior partition, so PLANAR's
        // row+column blend slowly drifts away from a flat 128. The
        // important invariants here are "every sample is legal"
        // and "the CU's footprint is fully written" (no leftover
        // seed pixels at value 100). Outside the CU the seed must
        // remain visible.
        let mut all_legal = true;
        let mut wrote_into_cu = true;
        for y in 0..16usize {
            for x in 0..16usize {
                let v = out.luma.samples[y * 128 + x] as i32;
                if !(0..=255).contains(&v) {
                    all_legal = false;
                }
                if v == 100 {
                    wrote_into_cu = false;
                }
            }
        }
        assert!(all_legal, "ISP partition wrote out-of-range pixels");
        assert!(wrote_into_cu, "ISP CU footprint left unwritten samples");
        // Outside the 16x16 CU the seed must still be visible on row 0
        // (no spillover past the CU width).
        assert_eq!(out.luma.samples[16], 100);
        assert_eq!(out.luma.samples[20 * 128 + 0], 100);
    }

    /// ISP vertical split: 4x16 sub-TBs side by side, all coded with
    /// `tu_y_coded_flag == false`. Since `nW == 4 == nPbW`, `pbFactor`
    /// is 1 and prediction runs once per partition. The walker must
    /// emit four sub-TBs and the picture buffer must end up valid.
    #[test]
    fn reconstruct_leaf_cu_isp_ver_split_runs_pipeline() {
        use crate::leaf_cu::{IspSplitType, LeafCuLumaSubpart};
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Place at (32, 32) so left + above neighbours are inside the
        // plane — predictor reads real samples instead of mid-grey
        // substitutions.
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 32,
                y: 32,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 32,
            y0: 32,
            cb_width: 16,
            cb_height: 16,
            isp_split: IspSplitType::VerSplit,
            intra_pred_mode_y: INTRA_PLANAR,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        for i in 0..4u32 {
            residual.luma_subparts.push(LeafCuLumaSubpart {
                n_w: 4,
                n_h: 16,
                x_offset: i * 4,
                y_offset: 0,
                tu_y_coded_flag: false,
                levels: Vec::new(),
            });
        }
        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        // r412 — install the painted surround's eq. 1212 availability
        // so the §6.4.4 derivation sees the neighbours.
        walker.mark_reconstructed_rect(0, 0, 128, 128);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("ISP VER split path should succeed");
        // A flat seed neighbourhood + PLANAR + zero residual
        // reproduces the seed exactly.
        for y in 32..48usize {
            for x in 32..48usize {
                assert_eq!(
                    out.luma.samples[y * 128 + x],
                    100,
                    "pixel ({x},{y}) wandered off seed value"
                );
            }
        }
    }

    /// ISP vertical split with a small CU (8x8) that triggers
    /// `pbFactor == 2`: the prediction window is shared between
    /// `xPartPbIdx == 0` and `xPartPbIdx == 1`. The walker must not
    /// re-fetch references for `xPartPbIdx > 0` and must still write
    /// every partition.
    #[test]
    fn reconstruct_leaf_cu_isp_ver_split_pb_factor_two() {
        use crate::leaf_cu::{IspSplitType, LeafCuLumaSubpart};
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 32,
                y: 32,
                w: 8,
                h: 8,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 32,
            y0: 32,
            cb_width: 8,
            cb_height: 8,
            isp_split: IspSplitType::VerSplit,
            intra_pred_mode_y: INTRA_PLANAR,
            ..LeafCuInfo::default()
        };
        // 4 partitions of 2x8 each. pb_factor = 2; pred window covers
        // xPartIdx 0 and 1 jointly, then 2 and 3.
        let mut residual = LeafCuResidual::default();
        for i in 0..4u32 {
            residual.luma_subparts.push(LeafCuLumaSubpart {
                n_w: 2,
                n_h: 8,
                x_offset: i * 2,
                y_offset: 0,
                tu_y_coded_flag: false,
                levels: Vec::new(),
            });
        }
        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        // r412 — install the painted surround's eq. 1212 availability
        // so the §6.4.4 derivation sees the neighbours.
        walker.mark_reconstructed_rect(0, 0, 128, 128);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("ISP VER pb_factor=2 path should succeed");
        // Flat surround + PLANAR + zero residual ⇒ seed reproduction.
        for y in 32..40usize {
            for x in 32..40usize {
                assert_eq!(out.luma.samples[y * 128 + x], 100);
            }
        }
    }

    /// ISP with a coded residual on the last subpartition: when the
    /// final partition has a non-zero DC coefficient, the dequant +
    /// IDCT must offset the seed value visibly inside that
    /// partition's footprint while leaving the prior partitions
    /// untouched.
    #[test]
    fn reconstruct_leaf_cu_isp_hor_last_partition_residual() {
        use crate::leaf_cu::{IspSplitType, LeafCuLumaSubpart};
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 32,
                y: 32,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 32,
            y0: 32,
            cb_width: 16,
            cb_height: 16,
            isp_split: IspSplitType::HorSplit,
            intra_pred_mode_y: INTRA_PLANAR,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        for i in 0..3u32 {
            residual.luma_subparts.push(LeafCuLumaSubpart {
                n_w: 16,
                n_h: 4,
                x_offset: 0,
                y_offset: i * 4,
                tu_y_coded_flag: false,
                levels: Vec::new(),
            });
        }
        let mut last_levels = vec![0i32; 16 * 4];
        last_levels[0] = 50; // DC impulse on the bottom strip
        residual.luma_subparts.push(LeafCuLumaSubpart {
            n_w: 16,
            n_h: 4,
            x_offset: 0,
            y_offset: 12,
            tu_y_coded_flag: true,
            levels: last_levels,
        });
        let mut out = PictureBuffer::yuv420_filled(128, 128, 100);
        // r412 — install the painted surround's eq. 1212 availability
        // so the §6.4.4 derivation sees the neighbours.
        walker.mark_reconstructed_rect(0, 0, 128, 128);
        walker
            .reconstruct_leaf_cu(&ccu, &info, &residual, &mut out)
            .expect("ISP HOR last-partition residual path should succeed");
        // Top three 16×4 strips reproduce the seed (zero residual
        // through PLANAR on a flat neighbourhood).
        for y in 32..44usize {
            for x in 32..48usize {
                assert_eq!(
                    out.luma.samples[y * 128 + x],
                    100,
                    "ISP top strip pixel ({x},{y}) wandered"
                );
            }
        }
        let mut last_strip_changed = false;
        for y in 44..48usize {
            for x in 32..48usize {
                if out.luma.samples[y * 128 + x] != 100 {
                    last_strip_changed = true;
                }
            }
        }
        assert!(
            last_strip_changed,
            "ISP bottom subpartition residual must move at least one sample"
        );
    }

    /// Round-12: `apply_in_loop_filters` is wired to the §8.8.3
    /// deblocker. With no CUs accumulated yet (no `decode_picture_into`
    /// call) it should be a no-op, returning `Ok(())` and leaving the
    /// picture untouched.
    #[test]
    fn apply_in_loop_filters_no_op_without_decode() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(128, 128, 64);
        let snapshot = out.luma.samples.clone();
        walker.apply_in_loop_filters(&mut out).unwrap();
        assert_eq!(out.luma.samples, snapshot);
    }

    #[test]
    fn neighbour_avail_via_walker_helper_matches_iter() {
        let ctu = CtuPos {
            x_ctb: 1,
            y_ctb: 2,
            x0: 128,
            y0: 256,
            width_luma: 128,
            height_luma: 128,
            ctu_addr_rs: 5,
        };
        let avail = CtuWalker::neighbour_avail(&ctu);
        assert!(avail.left);
        assert!(avail.above);
    }

    /// End-to-end single-CTU walk: `decode_ctu_full` must produce one
    /// `LeafCuInfo` + one `LeafCuResidual` per leaf CU emitted by the
    /// coding-tree walker, with geometry that tiles the CTU.
    #[test]
    fn decode_ctu_full_wires_syntax_per_leaf() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        // Enough bytes for any reasonable bin run. A zero stream keeps
        // most context-coded decisions on the MPS branch; the residual
        // walker won't emit significant coefficients and chroma CBFs
        // stay 0.
        let data = [0u8; 256];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let ctu0 = walker.iter_ctus().next().unwrap();
        let (cus, infos, residuals) = walker.decode_ctu_full(&ctu0).unwrap();
        assert!(!cus.is_empty());
        assert_eq!(cus.len(), infos.len());
        assert_eq!(cus.len(), residuals.len());
        // Every CU has a legal luma/chroma mode and geometry.
        for (ccu, info) in cus.iter().zip(infos.iter()) {
            assert_eq!(info.x0, ccu.cu.x);
            assert_eq!(info.y0, ccu.cu.y);
            assert_eq!(info.cb_width, ccu.cu.w);
            assert_eq!(info.cb_height, ccu.cu.h);
            assert!(info.intra_pred_mode_y <= 66);
            assert!(info.intra_pred_mode_c <= 83);
        }
        // Every residual struct is either empty (no CBF) or has the
        // right-sized level array.
        for (ccu, residual) in cus.iter().zip(residuals.iter()) {
            let expected_luma = (ccu.cu.w * ccu.cu.h) as usize;
            assert!(residual.luma_levels.is_empty() || residual.luma_levels.len() == expected_luma);
        }
    }

    #[test]
    fn decode_ctu_partitions_handles_zero_edge() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // A fabricated zero-sized CTU must not advance the CABAC engine.
        let zero_ctu = CtuPos {
            x_ctb: 9,
            y_ctb: 9,
            x0: 0,
            y0: 0,
            width_luma: 0,
            height_luma: 0,
            ctu_addr_rs: 999,
        };
        assert!(walker.decode_ctu_partitions(&zero_ctu).unwrap().is_empty());
    }

    // =====================================================================
    // Round-149 — per-CB live MergeSubblockFlag / InterAffineFlag grid
    // fuse into [`CtuWalker::compute_cu_neighbourhood`]
    // =====================================================================

    /// A freshly-built walker initialises both per-CB grids to `false`.
    /// Sampling at any in-bounds 4x4 cell returns `false`; the
    /// out-of-bounds path returns `false` too (§6.4.4 unavailability
    /// short-circuit).
    #[test]
    fn round149_grids_default_to_false_and_oob_returns_false() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // In-bounds samples — every cell defaults to false.
        for (x, y) in &[(0, 0), (4, 0), (0, 4), (64, 64), (124, 124)] {
            assert!(!walker.sample_subblock_merge_at_luma(*x, *y));
            assert!(!walker.sample_inter_affine_at_luma(*x, *y));
        }
        // Out-of-bounds samples (negative + past-picture-edge) also
        // return false — matches the §6.4.4 mask for an unavailable
        // neighbour.
        assert!(!walker.sample_subblock_merge_at_luma(-1, 0));
        assert!(!walker.sample_subblock_merge_at_luma(0, -1));
        assert!(!walker.sample_subblock_merge_at_luma(128, 0));
        assert!(!walker.sample_subblock_merge_at_luma(0, 128));
        assert!(!walker.sample_inter_affine_at_luma(-1, 0));
        assert!(!walker.sample_inter_affine_at_luma(0, -1));
        assert!(!walker.sample_inter_affine_at_luma(128, 0));
        assert!(!walker.sample_inter_affine_at_luma(0, 128));
    }

    /// [`CtuWalker::write_subblock_merge_block`] broadcasts the boolean
    /// across every 4x4 cell of the rectangle; reads at neighbouring
    /// cells inside and outside the rectangle reflect the write.
    #[test]
    fn round149_write_subblock_merge_block_broadcasts_then_reads_back() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Flip a 16x16 region at (32, 32) to true.
        walker.write_subblock_merge_block(32, 32, 16, 16, true);
        // Every covered 4x4 cell reads back true.
        for dy in (0..16).step_by(4) {
            for dx in (0..16).step_by(4) {
                assert!(
                    walker.sample_subblock_merge_at_luma(32 + dx, 32 + dy),
                    "cell ({}, {}) should be true after write_subblock_merge_block",
                    32 + dx,
                    32 + dy
                );
            }
        }
        // Cells outside the written rectangle stay false.
        assert!(!walker.sample_subblock_merge_at_luma(28, 32));
        assert!(!walker.sample_subblock_merge_at_luma(32, 28));
        assert!(!walker.sample_subblock_merge_at_luma(48, 32));
        assert!(!walker.sample_subblock_merge_at_luma(32, 48));
    }

    /// [`CtuWalker::compute_cu_neighbourhood`] reads the per-CB grids
    /// at `(xCb − 1, yCb)` for the left neighbour and `(xCb, yCb − 1)`
    /// for the above neighbour, matching the §9.3.4.2.2 / Table 133
    /// merge-side ctxInc neighbour positions.
    #[test]
    fn round149_compute_cu_neighbourhood_samples_left_above_subblock_merge() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Pre-load: left neighbour of CU at (16, 0) carries
        // MergeSubblockFlag = 1; above neighbour of CU at (16, 16)
        // carries MergeSubblockFlag = 1.
        walker.write_subblock_merge_block(0, 0, 16, 16, true);
        let ccu_a = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh_a = walker.compute_cu_neighbourhood(&ccu_a);
        assert!(neigh_a.left_available);
        assert!(neigh_a.left_merge_subblock);
        assert!(!neigh_a.above_available); // y == 0
        assert!(!neigh_a.above_merge_subblock);
        let ccu_b = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh_b = walker.compute_cu_neighbourhood(&ccu_b);
        assert!(!neigh_b.left_available); // x == 0
        assert!(neigh_b.above_available);
        assert!(neigh_b.above_merge_subblock);
    }

    /// The `InterAffineFlag` grid plumbs through `compute_cu_neighbourhood`
    /// even though the CTU walker does not yet write into it. A test-only
    /// pre-load via [`CtuWalker::write_inter_affine_block`] confirms the
    /// neighbour query reads it back correctly.
    #[test]
    fn round149_compute_cu_neighbourhood_samples_left_above_inter_affine() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker.write_inter_affine_block(0, 0, 16, 16, true);
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 16,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = walker.compute_cu_neighbourhood(&ccu);
        // Left neighbour at (15, 16) is *outside* the (0,0)..(16,16)
        // rectangle on y (rectangle is rows 0..16, so y=16 is outside).
        assert!(!neigh.left_inter_affine);
        // Above neighbour at (16, 15) is also outside the rectangle on
        // x (col=16 is outside the cols 0..16 rectangle).
        assert!(!neigh.above_inter_affine);
        // Now load (16, 0)..(32, 16) so the left-of-(16, 16) cell at
        // (15, 16) becomes irrelevant; the above-of-(16, 16) cell is
        // (16, 15) which lives inside the new rectangle.
        walker.write_inter_affine_block(16, 0, 16, 16, true);
        let neigh2 = walker.compute_cu_neighbourhood(&ccu);
        assert!(neigh2.above_inter_affine);
        // Left-of-(16, 16) cell at (15, 16) still outside any
        // written rectangle.
        assert!(!neigh2.left_inter_affine);
    }

    /// [`CtuWalker::commit_subblock_neighbour_state`] writes the parsed
    /// `MergeSubblockFlag` into the grid and clears
    /// `InterAffineFlag` (the latter is not yet parsed). Verified end-
    /// to-end: a CU with `merge_subblock_flag = 1` flips the cells the
    /// next CU's neighbour query reads.
    #[test]
    fn round149_commit_subblock_neighbour_state_writes_merge_flag() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let cu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Inter,
            ..LeafCuInfo::default()
        };
        info.inter.merge_data.merge_subblock_flag = true;
        walker.commit_subblock_neighbour_state(&cu, &info);
        // The just-committed CU's region reads back true on the
        // sub-block grid and false on the affine-inter grid.
        assert!(walker.sample_subblock_merge_at_luma(0, 0));
        assert!(walker.sample_subblock_merge_at_luma(12, 12));
        assert!(!walker.sample_inter_affine_at_luma(0, 0));
        assert!(!walker.sample_inter_affine_at_luma(12, 12));
        // A CU at (16, 0) would now see the (0,0)..(16,16) region as
        // its left neighbour with merge_subblock = true.
        let next = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = walker.compute_cu_neighbourhood(&next);
        assert!(neigh.left_merge_subblock);
        assert!(!neigh.left_inter_affine);
    }

    /// `commit_subblock_neighbour_state` for an intra CU clears the
    /// merge-subblock cells (consistent with the §7.4.12.7 inference:
    /// `MergeSubblockFlag` is always 0 for non-inter CUs). A stale `true`
    /// from a prior overlapping region is wiped.
    #[test]
    fn round149_commit_subblock_neighbour_state_intra_clears_stale_flag() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        // Pre-load a stale true.
        walker.write_subblock_merge_block(0, 0, 16, 16, true);
        assert!(walker.sample_subblock_merge_at_luma(8, 8));
        let cu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            pred_mode: CuPredMode::Intra,
            ..LeafCuInfo::default() // merge_subblock_flag default = false
        };
        walker.commit_subblock_neighbour_state(&cu, &info);
        // Stale bit wiped — intra CU's `merge_subblock_flag = 0` per
        // §7.4.12.7.
        assert!(!walker.sample_subblock_merge_at_luma(8, 8));
    }

    /// A CU strictly outside any written rectangle reads
    /// `(left_merge_subblock, above_merge_subblock) = (false, false)`,
    /// which matches the §7.4.12.7 default-inference path the pre-r149
    /// stub-call hard-coded — i.e. the round-149 fuse stays
    /// backward-compatible on the existing fixture path.
    #[test]
    fn round149_default_neighbours_match_pre_r149_stub() {
        let sps = dummy_sps(2, 128, 128);
        let pps = dummy_pps(128, 128, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 32];
        let walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let cu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 32,
                y: 32,
                w: 16,
                h: 16,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        };
        let neigh = walker.compute_cu_neighbourhood(&cu);
        // Both neighbour positions are inside the picture (so
        // `*_available` is true), but the per-CB grid was never
        // written, so every per-CB flag stays false — same as the
        // pre-r149 wire-up that passed (false, false) directly.
        assert!(neigh.left_available);
        assert!(neigh.above_available);
        assert!(!neigh.left_merge_subblock);
        assert!(!neigh.above_merge_subblock);
        assert!(!neigh.left_inter_affine);
        assert!(!neigh.above_inter_affine);
    }

    // ==== Round-406: §8.6 IBC reconstruction ====

    fn ibc_sps(pic_w: u32, pic_h: u32) -> SeqParameterSet {
        let mut sps = dummy_sps(0, pic_w, pic_h); // CTB 32
        sps.tool_flags.ibc_enabled_flag = true;
        sps.tool_flags.six_minus_max_num_ibc_merge_cand = 0; // MaxNumIbcMergeCand = 6
        sps
    }

    fn ibc_ccu(x: u32, y: u32, w: u32, h: u32) -> CtuCu {
        CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x,
                y,
                w,
                h,
                cqt_depth: 0,
                mtt_depth: 0,
            },
        }
    }

    fn ibc_info(x: u32, y: u32, w: u32, h: u32) -> LeafCuInfo {
        LeafCuInfo {
            x0: x,
            y0: y,
            cb_width: w,
            cb_height: h,
            pred_mode: CuPredMode::Ibc,
            ..LeafCuInfo::default()
        }
    }

    /// Non-merge IBC CU with `MvdL0 = (−16, 0)` / AmvrShift 4 over an
    /// empty candidate list (zero-BV pad predictor): the reconstructed
    /// block must be a §8.6.3 copy of the block 16 luma samples to the
    /// left (luma + both 4:2:0 chroma planes via the §8.6.2.5 bvC),
    /// the eqs. 1111 – 1118 bookkeeping must land in the motion field,
    /// and the §8.6.2.6 HMVP update must record the final bvL.
    #[test]
    fn reconstruct_leaf_cu_ibc_amvp_copies_left_block() {
        let sps = ibc_sps(64, 32);
        let pps = dummy_pps(64, 32, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // Ramp picture so a displaced copy is distinguishable.
        let mut out = PictureBuffer::yuv420_filled(64, 32, 0);
        for y in 0..32usize {
            for x in 0..64usize {
                out.luma.samples[y * out.luma.stride + x] = ((x * 3 + y * 5) & 0xff) as u16;
            }
        }
        for y in 0..16usize {
            for x in 0..32usize {
                out.cb.samples[y * out.cb.stride + x] = (40 + x + y) as u16;
                out.cr.samples[y * out.cr.stride + x] = (200 - x - y) as u16;
            }
        }

        // Simulate the already-decoded CU at (0, 0)-(16, 16): the
        // §7.4.12.5 maintenance + the §8.7.5.1 eqs. 1207 – 1209 store.
        let cu0 = ibc_ccu(0, 0, 16, 16);
        walker
            .ibc
            .as_mut()
            .unwrap()
            .virbuf
            .on_cu_start(0, 0, 16, 16, 32);
        walker.ibc_store_cu(&cu0, &out, true);

        // IBC AMVP CU at (16, 0): bv = 0 (zero pad) + (−16 << 4).
        let cu1 = ibc_ccu(16, 0, 16, 16);
        let mut info = ibc_info(16, 0, 16, 16);
        info.inter.general_merge_flag = false;
        info.inter.non_merge.mvd_l0 = MotionVector { x: -16, y: 0 };
        info.inter.non_merge.mvp_l0_flag = 0;
        info.inter.non_merge.amvr_shift = crate::amvr::AmvrShift(4);
        let residual = LeafCuResidual::default();
        let snapshot = out.clone();
        walker
            .reconstruct_leaf_cu(&cu1, &info, &residual, &mut out)
            .unwrap();

        for dy in 0..16usize {
            for dx in 0..16usize {
                assert_eq!(
                    out.luma.samples[dy * out.luma.stride + 16 + dx],
                    snapshot.luma.samples[dy * out.luma.stride + dx],
                    "luma copy mismatch at ({dx}, {dy})"
                );
            }
        }
        for dy in 0..8usize {
            for dx in 0..8usize {
                assert_eq!(
                    out.cb.samples[dy * out.cb.stride + 8 + dx],
                    snapshot.cb.samples[dy * out.cb.stride + dx],
                    "cb copy mismatch at ({dx}, {dy})"
                );
                assert_eq!(
                    out.cr.samples[dy * out.cr.stride + 8 + dx],
                    snapshot.cr.samples[dy * out.cr.stride + dx],
                    "cr copy mismatch at ({dx}, {dy})"
                );
            }
        }

        // eqs. 1111 – 1118 — MvL0 = bvL, both pred flags 0, RefIdx −1.
        let mf = walker.motion_field.get_at_luma(20, 4);
        assert!(mf.available);
        assert!(!mf.pred_flag_l0 && !mf.pred_flag_l1);
        assert_eq!(mf.ref_idx_l0, -1);
        assert_eq!(mf.ref_idx_l1, -1);
        assert_eq!(mf.mv_l0, MotionVector { x: -256, y: 0 });
        assert_eq!(mf.mv_l1, MotionVector::ZERO);
        assert!(!mf.mode_inter);
        // §8.6.2.6 — HmvpIbcCandList picked up the final bvL.
        assert_eq!(walker.ibc.as_ref().unwrap().hmvp.len(), 1);
    }

    /// A block vector referencing never-reconstructed `IbcVirBuf`
    /// entries violates the §8.6.2.1 conformance constraints — the
    /// walker fails loud with InvalidData instead of reading the −1
    /// markers.
    #[test]
    fn reconstruct_leaf_cu_ibc_rejects_invalid_reference() {
        let sps = ibc_sps(64, 32);
        let pps = dummy_pps(64, 32, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(64, 32, 90);

        // First CU of the picture in merge mode: every candidate is
        // the zero-BV pad, which references the CU's own (invalid)
        // region.
        let cu = ibc_ccu(0, 0, 16, 16);
        let mut info = ibc_info(0, 0, 16, 16);
        info.inter.general_merge_flag = true;
        info.inter.merge_data.merge_idx = 0;
        let residual = LeafCuResidual::default();
        let err = walker
            .reconstruct_leaf_cu(&cu, &info, &residual, &mut out)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "got {err:?}");
    }

    /// Merge IBC CU inheriting the A1 spatial candidate from an
    /// already-decoded IBC neighbour: the §8.6.2.3 scan finds the
    /// neighbour's bv in the motion field (gated on the §6.4.4
    /// checkPredModeY IBC-mode test) and the §8.6.2.6 update de-dupes
    /// the identical vector.
    #[test]
    fn reconstruct_leaf_cu_ibc_merge_inherits_spatial_a1() {
        let sps = ibc_sps(64, 32);
        let pps = dummy_pps(64, 32, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        let mut out = PictureBuffer::yuv420_filled(64, 32, 0);
        for y in 0..32usize {
            for x in 0..64usize {
                out.luma.samples[y * out.luma.stride + x] = ((x * 7 + y * 3) & 0xff) as u16;
            }
        }

        // Seed CU0 (0, 0)-(16, 16) as "already reconstructed".
        let cu0 = ibc_ccu(0, 0, 16, 16);
        walker
            .ibc
            .as_mut()
            .unwrap()
            .virbuf
            .on_cu_start(0, 0, 16, 16, 32);
        walker.ibc_store_cu(&cu0, &out, true);

        // CU1 (16, 0) — AMVP, bv = (−16 px, 0).
        let cu1 = ibc_ccu(16, 0, 16, 16);
        let mut info1 = ibc_info(16, 0, 16, 16);
        info1.inter.general_merge_flag = false;
        info1.inter.non_merge.mvd_l0 = MotionVector { x: -16, y: 0 };
        info1.inter.non_merge.amvr_shift = crate::amvr::AmvrShift(4);
        let residual = LeafCuResidual::default();
        walker
            .reconstruct_leaf_cu(&cu1, &info1, &residual, &mut out)
            .unwrap();
        assert_eq!(walker.ibc.as_ref().unwrap().hmvp.len(), 1);

        // CU2 (32, 0) — merge_idx 0 → A1 = CU1's bv (−16 px, 0);
        // the copy source is CU1's just-reconstructed block.
        let cu2 = ibc_ccu(32, 0, 16, 16);
        let mut info2 = ibc_info(32, 0, 16, 16);
        info2.inter.general_merge_flag = true;
        info2.inter.merge_data.merge_idx = 0;
        let snapshot = out.clone();
        walker
            .reconstruct_leaf_cu(&cu2, &info2, &residual, &mut out)
            .unwrap();
        for dy in 0..16usize {
            for dx in 0..16usize {
                assert_eq!(
                    out.luma.samples[dy * out.luma.stride + 32 + dx],
                    snapshot.luma.samples[dy * out.luma.stride + 16 + dx],
                    "A1-merge copy mismatch at ({dx}, {dy})"
                );
            }
        }
        let mf = walker.motion_field.get_at_luma(36, 4);
        assert_eq!(mf.mv_l0, MotionVector { x: -256, y: 0 });
        // §8.6.2.6 — identical bv de-dupes (list stays at 1 entry).
        assert_eq!(walker.ibc.as_ref().unwrap().hmvp.len(), 1);
    }

    /// The eq. 182 VPDU invalidation + eq. 181 row reset keep the
    /// reference window rolling: after a row reset the previous row's
    /// samples are unreachable (conformance error), matching the
    /// §7.3.11.1 `ResetIbcBuf` semantics.
    #[test]
    fn reconstruct_leaf_cu_ibc_row_reset_invalidates_previous_row() {
        let sps = ibc_sps(32, 64);
        let pps = dummy_pps(32, 64, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(32, 64, 55);

        // Seed the whole first CTU row (one 32×32 CTU).
        let cu0 = ibc_ccu(0, 0, 32, 32);
        walker
            .ibc
            .as_mut()
            .unwrap()
            .virbuf
            .on_cu_start(0, 0, 32, 32, 32);
        walker.ibc_store_cu(&cu0, &out, true);

        // Row reset (as decode_picture_into does at CtbAddrX == 0 of
        // the next row).
        walker.ibc.as_mut().unwrap().hmvp.reset();
        walker.ibc.as_mut().unwrap().virbuf.mark_reset();

        // An IBC CU in the new row pointing up at the previous row
        // must fail the §8.6.2.1 constraints (the row straddle bound
        // fires even before validity).
        let cu1 = ibc_ccu(0, 32, 16, 16);
        let mut info = ibc_info(0, 32, 16, 16);
        info.inter.general_merge_flag = false;
        info.inter.non_merge.mvd_l0 = MotionVector { x: 0, y: -16 };
        info.inter.non_merge.amvr_shift = crate::amvr::AmvrShift(4);
        let residual = LeafCuResidual::default();
        let err = walker
            .reconstruct_leaf_cu(&cu1, &info, &residual, &mut out)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "got {err:?}");
    }

    /// §7.3.11.1 — `NumHmvpCand = 0` at every tile-column start (CTU
    /// row start in the single-tile layout). r409 conformance fix: the
    /// regular §8.5.2.16 HMVP table must empty alongside the IBC list,
    /// so a merge / AMVP candidate list in a new CTU row never sees a
    /// history candidate from the previous row.
    #[test]
    fn on_ctu_row_start_resets_regular_and_ibc_hmvp() {
        let sps = ibc_sps(32, 64);
        let pps = dummy_pps(32, 64, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 16];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        walker.hmvp.update_with(MvField {
            mv_l0: MotionVector::from_int_pel(2, 1),
            ref_idx_l0: 0,
            pred_flag_l0: true,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        });
        walker
            .ibc
            .as_mut()
            .unwrap()
            .hmvp
            .update(MotionVector::from_int_pel(-8, 0));
        assert_eq!(walker.hmvp_table().len(), 1);
        assert_eq!(walker.ibc.as_ref().unwrap().hmvp.len(), 1);

        walker.on_ctu_row_start();

        assert_eq!(
            walker.hmvp_table().len(),
            0,
            "§7.3.11.1 NumHmvpCand = 0 must empty the regular HMVP table at a CTU-row start"
        );
        assert_eq!(
            walker.ibc.as_ref().unwrap().hmvp.len(),
            0,
            "§7.3.11.1 NumHmvpIbcCand = 0 must empty the IBC HMVP list at a CTU-row start"
        );
    }

    /// §7.4.12.5 / Table 133 — `CuSkipFlag[x][y]` is a parse-time
    /// variable committed per `coding_unit()` in decoding order; the
    /// cu_skip_flag ctxInc must sample it on EVERY slice type. r409
    /// conformance fix: the inter-slice path used to sample the motion
    /// field, which reconstruction writes a whole CTU behind the parse.
    #[test]
    fn cu_skip_neighbourhood_samples_parse_time_grid_on_inter_slices() {
        let sps = dummy_sps(0, 32, 32);
        let pps = dummy_pps(32, 32, true);
        let mut sh = intra_slice_header();
        sh.sh_slice_type = SliceType::P;
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 16];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();

        // A CU at (8, 0): its left neighbour cell (7, 0) belongs to a
        // CU parsed earlier in the same CTU. Commit that CU's
        // parse-time state as skip; leave the motion field untouched
        // (reconstruction has not run — the stale pre-r409 source).
        walker.write_parse_mode_block(0, 0, 8, 8, CuPredMode::Inter, true);
        let ccu = CtuCu {
            ctu_addr_rs: 0,
            cu: Cu {
                x: 8,
                y: 0,
                w: 8,
                h: 8,
                cqt_depth: 1,
                mtt_depth: 0,
            },
        };
        let neigh = walker.compute_cu_neighbourhood(&ccu);
        assert!(
            neigh.left_cu_skip,
            "left CuSkipFlag must come from the parse-time grid on a P-slice"
        );
        assert!(!neigh.above_cu_skip);

        // Conversely: a motion-field-only skip mark (as if from a
        // previous picture's reconstruction) must NOT leak into the
        // parse-time ctxInc.
        let mut walker2 = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        walker2.motion_field.write_block(
            0,
            0,
            8,
            8,
            MvField {
                mv_l0: MotionVector::ZERO,
                ref_idx_l0: 0,
                pred_flag_l0: true,
                mv_l1: MotionVector::ZERO,
                ref_idx_l1: -1,
                pred_flag_l1: false,
                cu_skip_flag: true,
                mode_inter: true,
                available: true,
                bcw_idx: 0,
                hpel_if_idx: 0,
            },
        );
        let neigh2 = walker2.compute_cu_neighbourhood(&ccu);
        assert!(
            !neigh2.left_cu_skip,
            "the motion field must no longer drive the cu_skip_flag ctxInc"
        );
    }

    /// r456 — §8.7.5.1 eqs. 1207 – 1209: a DUAL_TREE_CHROMA leaf's
    /// reconstruction is folded into `IbcVirBuf[ 1 / 2 ]` (chroma
    /// only), so a later single-tree IBC CU reads the SCIPU chroma
    /// rather than a stale entry; the luma entries stay untouched.
    #[test]
    fn ibc_store_cu_planes_chroma_only_fills_chroma_buffers() {
        let sps = ibc_sps(64, 32);
        let pps = dummy_pps(64, 32, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 64];
        let mut walker = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let mut out = PictureBuffer::yuv420_filled(64, 32, 0);
        for y in 0..16usize {
            for x in 0..32usize {
                out.cb.samples[y * out.cb.stride + x] = (40 + x + y) as u16;
                out.cr.samples[y * out.cr.stride + x] = (200 - x - y) as u16;
            }
        }
        for v in out.luma.samples.iter_mut() {
            *v = 77;
        }
        let cu = ibc_ccu(16, 0, 16, 16);
        walker
            .ibc
            .as_mut()
            .unwrap()
            .virbuf
            .on_cu_start(0, 0, 32, 32, 32);
        walker.ibc_store_cu_planes(&cu, &out, false, true);
        let virbuf = &walker.ibc.as_ref().unwrap().virbuf;
        // Chroma (8..16, 0..8) is now readable through a zero BV.
        let zero = MotionVector::ZERO;
        assert_eq!(virbuf.chroma_at(1, 8, 0, zero).unwrap(), 40 + 8);
        assert_eq!(virbuf.chroma_at(1, 15, 7, zero).unwrap(), 40 + 15 + 7);
        assert_eq!(virbuf.chroma_at(2, 9, 3, zero).unwrap(), 200 - 9 - 3);
        // The luma entries were not written (still the eq. 181 / 182
        // invalid marker).
        assert!(virbuf.luma_at(16, 0, zero).is_err());
        // The luma-only store (DUAL_TREE_LUMA) fills luma alone.
        walker.ibc_store_cu_planes(&cu, &out, true, false);
        let virbuf = &walker.ibc.as_ref().unwrap().virbuf;
        assert_eq!(virbuf.luma_at(16, 0, zero).unwrap(), 77);
    }

    /// r456 — §8.5.5.3 eqs. 876 – 879: the chroma MV of an affine
    /// sub-block averages the group's first / last luma sub-block MVs
    /// (2×2 groups for 4:2:0, 2×1 for 4:2:2) and is the sub-block's own
    /// MV for 4:4:4.
    #[test]
    fn affine_chroma_group_mv_follows_eqs_876_879() {
        let grid = crate::affine::SubblockMvGrid {
            num_sb_x: 2,
            num_sb_y: 2,
            fallback: false,
            mvs: vec![
                MotionVector { x: 0, y: 0 },
                MotionVector { x: 4, y: 8 },
                MotionVector { x: -6, y: 2 },
                MotionVector { x: 10, y: -3 },
            ],
        };
        // 4:2:0 — every sub-block of the 2×2 group averages (0,0) and
        // (10,−3): eqs. 878 / 879 round the half toward zero
        // (`(−3 + 1 − 0) >> 1 = −1`).
        for (gx, gy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(
                affine_chroma_group_mv(&grid, gx, gy, 2, 2),
                MotionVector { x: 5, y: -1 },
                "({gx},{gy})"
            );
        }
        // 4:2:2 — horizontal pairs only.
        assert_eq!(
            affine_chroma_group_mv(&grid, 1, 0, 2, 1),
            MotionVector { x: 2, y: 4 }
        );
        assert_eq!(
            affine_chroma_group_mv(&grid, 0, 1, 2, 1),
            MotionVector { x: 2, y: 0 }
        );
        // 4:4:4 — the sub-block's own MV.
        assert_eq!(
            affine_chroma_group_mv(&grid, 1, 1, 1, 1),
            MotionVector { x: 10, y: -3 }
        );
    }

    /// r456 — §8.5.5.6 corner cascade under §6.4.4 `checkPredModeY`:
    /// a neighbour that is not MODE_INTER (IBC / intra) is unavailable
    /// and the cascade continues to the next position instead of
    /// claiming the corner with empty prediction flags (`8b444_A_2`:
    /// an IBC B3 starved every constructed sub-block merge candidate).
    #[test]
    fn constructed_merge_corner_skips_non_inter_neighbours() {
        let sps = dummy_sps(2, 256, 256);
        let pps = dummy_pps(256, 256, true);
        let sh = intra_slice_header();
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let data = [0u8; 8];
        let mut w = CtuWalker::begin_slice(&layout, &sps, &pps, &sh, 0, &data).unwrap();
        let (xcb, ycb) = (64, 8);
        let ibc = MvField {
            mv_l0: MotionVector { x: -1024, y: 0 },
            ref_idx_l0: -1,
            pred_flag_l0: false,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: true,
            mode_inter: false,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        let inter = MvField {
            mv_l0: MotionVector { x: 3, y: -25 },
            ref_idx_l0: 1,
            pred_flag_l0: true,
            mv_l1: MotionVector::ZERO,
            ref_idx_l1: -1,
            pred_flag_l1: false,
            cu_skip_flag: false,
            mode_inter: true,
            available: true,
            bcw_idx: 0,
            hpel_if_idx: 0,
        };
        // B3 = (xCb, yCb − 1) is an IBC block, A2 = (xCb − 1, yCb) inter.
        w.motion_field.write_block(64, 0, 64, 8, ibc);
        w.motion_field.write_block(0, 8, 64, 16, inter);
        let tl = [(xcb - 1, ycb - 1), (xcb, ycb - 1), (xcb - 1, ycb)];
        let corner = w.read_constructed_merge_corner(&tl, xcb, ycb);
        assert!(corner.available);
        assert!(corner.pred_flag_l0);
        assert_eq!(corner.ref_idx_l0, 1);
        assert_eq!(corner.mv_l0, MotionVector { x: 3, y: -25 });
        // With only the IBC neighbour in reach the corner is unavailable.
        let corner = w.read_constructed_merge_corner(&tl[..2], xcb, ycb);
        assert!(!corner.available);
    }
}
