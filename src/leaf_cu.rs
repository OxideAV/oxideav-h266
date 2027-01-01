//! VVC leaf coding-unit syntax + intra-mode derivation.
//!
//! This module covers the *per-CU* parsing hop between the coding-tree
//! walker (which produces leaf rectangles) and the reconstruction
//! pipeline (which turns an intra mode + residual into pixels). The
//! focus of this round is strictly the syntax reads from the spec's
//! `coding_unit()` structure (§7.3.11.5) plus the derivations
//! in §8.4.2 (luma intra mode) and §8.4.3 (chroma intra mode).
//!
//! Covered syntax elements (I-slice, single-tree subset):
//!
//! * `pred_mode_flag`, `pred_mode_ibc_flag`, `pred_mode_plt_flag` —
//!   coarse prediction-mode dispatch. In I-slices `pred_mode_flag` is
//!   not signalled and is inferred to 1 (MODE_INTRA) per spec §7.4.12.2.
//! * `intra_bdpcm_luma_flag` / `intra_bdpcm_luma_dir_flag` —
//!   block DPCM (§7.4.12.2). Only parsed when the SPS enables it.
//! * `intra_mip_flag` + `intra_mip_transposed_flag` + `intra_mip_mode` —
//!   Matrix-based intra prediction (§8.4.5.2.15). Parsed when the SPS
//!   enables it and the CU size qualifies.
//! * `intra_luma_ref_idx` — multi-reference-line selection (§7.4.12.2).
//!   Parsed via TR(cMax=2) when MRL is enabled and `y0 % CtbSizeY > 0`.
//! * `intra_subpartitions_mode_flag` / `intra_subpartitions_split_flag`
//!   — ISP selector (§7.4.12.2, Table 13).
//! * `intra_luma_mpm_flag`, `intra_luma_not_planar_flag`,
//!   `intra_luma_mpm_idx`, `intra_luma_mpm_remainder` — the MPM cascade
//!   that the luma intra-mode derivation (§8.4.2) reads out of.
//! * `intra_chroma_pred_mode` — Table 130 binarisation (ctx bin 0 +
//!   two bypass bins). Mapped to `IntraPredModeC` via Table 20 in the
//!   caller's derivation step.
//!
//! * Palette coding and single-tree adaptive colour transform signalling.
//!
//! The module is intentionally "parse + derive, don't reconstruct" —
//! [`LeafCuInfo`] captures everything a follow-up round needs to build
//! reference samples + drive the intra predictor, but nothing here
//! touches pixels.
//!
//! Spec reference: ITU-T H.266 | ISO/IEC 23090-3 (V4, 01/2026). The
//! implementation is spec-only; no third-party VVC decoder source was
//! consulted.

use oxideav_core::{Error, Result};

use crate::cabac::{ArithDecoder, ContextModel};
use crate::coding_tree::TreeType;
use crate::ctx::{
    ctx_inc_abs_mvd_greater0_flag, ctx_inc_abs_mvd_greater1_flag, ctx_inc_bcw_idx,
    ctx_inc_cu_affine_type_flag, ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag,
    ctx_inc_inter_affine_flag, ctx_inc_inter_pred_idc_bin0, ctx_inc_inter_pred_idc_bin1,
    ctx_inc_intra_bdpcm_chroma_dir_flag, ctx_inc_intra_bdpcm_chroma_flag,
    ctx_inc_intra_bdpcm_luma_dir_flag, ctx_inc_intra_bdpcm_luma_flag,
    ctx_inc_intra_chroma_pred_mode, ctx_inc_intra_luma_mpm_flag,
    ctx_inc_intra_luma_not_planar_flag, ctx_inc_intra_luma_ref_idx, ctx_inc_intra_mip_flag,
    ctx_inc_intra_subpartitions_mode_flag, ctx_inc_intra_subpartitions_split_flag,
    ctx_inc_merge_subblock_flag, ctx_inc_merge_subblock_idx, ctx_inc_mvp_lx_flag,
    ctx_inc_pred_mode_flag, ctx_inc_pred_mode_ibc_flag, ctx_inc_ref_idx_lx,
    ctx_inc_regular_merge_flag, ctx_inc_sym_mvd_flag,
};
use crate::inter::{InterCuInfo, MergeData, MotionVector, MvField};
use crate::residual::{
    RcOpts, ResidualCtxs, decode_tb_coefficients_opts, read_cu_chroma_qp_offset, read_cu_qp_delta,
    read_tu_cb_coded_flag, read_tu_cr_coded_flag, read_tu_joint_cbcr_residual_flag,
    read_tu_y_coded_flag,
};
use crate::tables::{SyntaxCtx, init_contexts};

/// §7.4.12.11 `TuCResMode[ x0 ][ y0 ]` derivation from the joint Cb-Cr
/// residual flag and the Cb coded flag:
///
/// * `tu_joint_cbcr_residual_flag == 0` → `TuCResMode = 0`.
/// * Else if `tu_cb_coded_flag == 1 && tu_cr_coded_flag == 0` →
///   `TuCResMode = 1`. (The joint flag is only signalled when both
///   chroma CBFs are set, so this arm is unreachable for an inter CU;
///   it is kept for the §7.3.11.10 intra path where the flag may be
///   read with a single chroma CBF set.)
/// * Else if `tu_cb_coded_flag == 1` → `TuCResMode = 2`.
/// * Else → `TuCResMode = 3`.
///
pub fn derive_tu_c_res_mode(
    tu_joint_cbcr_residual_flag: bool,
    tu_cb_coded_flag: bool,
    tu_cr_coded_flag: bool,
) -> u8 {
    if !tu_joint_cbcr_residual_flag {
        0
    } else if tu_cb_coded_flag && !tu_cr_coded_flag {
        1
    } else if tu_cb_coded_flag {
        2
    } else {
        3
    }
}

/// CU prediction mode (§7.4.12.2 — `MODE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuPredMode {
    /// Regular intra-predicted CU.
    Intra,
    /// Inter-predicted (not reachable in I-slices).
    Inter,
    /// Intra-block-copy CU (IBC).
    Ibc,
    /// Palette-mode CU.
    Plt,
}

/// Inter prediction direction (§7.4.12.4 / Table for `inter_pred_idc`).
/// The numeric value matches the spec's `inter_pred_idc` syntax value
/// (`PRED_L0 = 0`, `PRED_L1 = 1`, `PRED_BI = 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterPredDir {
    /// `PRED_L0` — uni-prediction from reference list 0.
    PredL0,
    /// `PRED_L1` — uni-prediction from reference list 1.
    PredL1,
    /// `PRED_BI` — bi-prediction from both reference lists.
    PredBi,
}

impl InterPredDir {
    /// The §7.4.12.4 numeric `inter_pred_idc` value.
    pub fn value(self) -> u32 {
        match self {
            InterPredDir::PredL0 => 0,
            InterPredDir::PredL1 => 1,
            InterPredDir::PredBi => 2,
        }
    }

    fn from_value(v: u32) -> Self {
        match v {
            0 => InterPredDir::PredL0,
            1 => InterPredDir::PredL1,
            _ => InterPredDir::PredBi,
        }
    }
}

/// §7.3.10.5 gate inputs for the `bcw_idx[x0][y0]` syntax element.
///
/// The spec's `coding_unit()` else-branch only signals `bcw_idx` when
/// *all* of these conditions hold (verbatim from §7.3.10.5):
///
/// ```text
/// if( sps_bcw_enabled_flag && inter_pred_idc[x0][y0] == PRED_BI &&
///     luma_weight_l0_flag[ ref_idx_l0[x0][y0] ]   == 0 &&
///     luma_weight_l1_flag[ ref_idx_l1[x0][y0] ]   == 0 &&
///     chroma_weight_l0_flag[ ref_idx_l0[x0][y0] ] == 0 &&
///     chroma_weight_l1_flag[ ref_idx_l1[x0][y0] ] == 0 &&
///     cbWidth * cbHeight >= 256 )
///   bcw_idx[x0][y0]                                    ae(v)
/// ```
///
/// When the gate is closed the value is inferred 0 per §7.4.12.5
/// ("When `bcw_idx[x0][y0]` is not present, it is inferred to be equal
/// to 0").
///
/// The caller (the CTU walker, once it brings the non-merge inter path
/// online) fills this struct from live per-CB state: `inter_pred_idc`
/// comes from [`LeafCuReader::read_inter_pred_idc`], the luma /
/// chroma weight flags from the parsed `pred_weight_table()`
/// (round-29), and `cb_w` / `cb_h` from the leaf rectangle. The
/// `no_backward_pred_flag` field is `NoBackwardPredFlag` from
/// §7.4.11.6 (true ⇔ none of the slice's L1 references are temporally
/// after the current picture, so the BCW weight table's "backward"
/// indices are unreachable and `cMax = 4` instead of `2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BcwIdxGate {
    /// `sps_bcw_enabled_flag` from the active SPS.
    pub sps_bcw_enabled: bool,
    /// `inter_pred_idc[x0][y0]` — the gate closes unless this is
    /// [`InterPredDir::PredBi`].
    pub inter_pred_idc: Option<InterPredDir>,
    /// `luma_weight_l0_flag[ ref_idx_l0[x0][y0] ]` — true closes the
    /// gate (explicit weighted-prediction on L0 luma).
    pub luma_weight_l0_flag: bool,
    /// `luma_weight_l1_flag[ ref_idx_l1[x0][y0] ]` — true closes the
    /// gate.
    pub luma_weight_l1_flag: bool,
    /// `chroma_weight_l0_flag[ ref_idx_l0[x0][y0] ]` — true closes the
    /// gate.
    pub chroma_weight_l0_flag: bool,
    /// `chroma_weight_l1_flag[ ref_idx_l1[x0][y0] ]` — true closes the
    /// gate.
    pub chroma_weight_l1_flag: bool,
    /// CU luma-block width `cbWidth`.
    pub cb_width: u32,
    /// CU luma-block height `cbHeight`.
    pub cb_height: u32,
    /// `NoBackwardPredFlag` per §7.4.11.6. Threads straight into the
    /// `cMax` selection inside [`LeafCuReader::read_bcw_idx`].
    pub no_backward_pred_flag: bool,
}

impl BcwIdxGate {
    /// `true` iff the §7.3.10.5 conditional opens, i.e. the next bin
    /// in the bitstream really is `bcw_idx[x0][y0]`.
    pub fn is_open(&self) -> bool {
        self.sps_bcw_enabled
            && self.inter_pred_idc == Some(InterPredDir::PredBi)
            && !self.luma_weight_l0_flag
            && !self.luma_weight_l1_flag
            && !self.chroma_weight_l0_flag
            && !self.chroma_weight_l1_flag
            && (self.cb_width.saturating_mul(self.cb_height)) >= 256
    }
}

/// Round-164 — §7.3.11.7 non-merge inter CU affine-syntax gate.
///
/// Bundles the §7.3.11.7 gating conditions for the two affine syntax
/// elements (`inter_affine_flag` and `cu_affine_type_flag`) on the
/// non-merge inter branch together with the four neighbour bits the
/// §9.3.4.2.2 / Table 133 ctxInc derivation reads. The caller (the CTU
/// walker, once it brings the non-merge inter path online) fills this
/// struct from live per-CB state — block size + SPS tool flags +
/// neighbour CB descriptors — then passes it to
/// [`LeafCuReader::read_non_merge_inter_affine`].
///
/// The struct is intentionally pure data: the §7.3.11.7 control flow is
/// captured by [`Self::outer_affine_gate_open`] and
/// [`Self::inner_6param_gate_open`] which encode the two `if` tests
/// from the spec verbatim. This keeps the dispatcher itself short while
/// making each gate testable in isolation.
#[derive(Clone, Copy, Debug, Default)]
pub struct NonMergeInterAffineGate {
    /// `sps_affine_enabled_flag` from the active SPS — the outer gate
    /// for the entire affine syntax.
    pub sps_affine_enabled: bool,
    /// `sps_6param_affine_enabled_flag` from the active SPS — the inner
    /// gate that admits `cu_affine_type_flag` on top of
    /// `inter_affine_flag == 1`. The spec defines this flag as
    /// `0 ⇒ 6-param affine is disabled, only 4-param is signalled`.
    pub sps_6param_affine_enabled: bool,
    /// CU luma-block width `cbWidth`. Must be `>= 16` for the outer
    /// affine gate to open.
    pub cb_width: u32,
    /// CU luma-block height `cbHeight`. Must be `>= 16` for the outer
    /// affine gate to open.
    pub cb_height: u32,
    /// `MergeSubblockFlag[xNbL][yNbL]` — left neighbour subblock-merge
    /// status. Used (along with `left_inter_affine`) by the §9.3.4.2.2
    /// Table 133 `condL = MergeSubblockFlag[L] || InterAffineFlag[L]`
    /// derivation for the `inter_affine_flag` ctxInc.
    pub left_merge_subblock: bool,
    /// `InterAffineFlag[xNbL][yNbL]` — left neighbour non-merge affine
    /// status.
    pub left_inter_affine: bool,
    /// `availableL` — left neighbour available per §6.4.4. When `false`
    /// the spec masks both `MergeSubblockFlag[L]` and `InterAffineFlag[L]`
    /// to 0 in the ctxInc derivation.
    pub left_available: bool,
    /// `MergeSubblockFlag[xNbA][yNbA]` — above neighbour subblock-merge
    /// status.
    pub above_merge_subblock: bool,
    /// `InterAffineFlag[xNbA][yNbA]` — above neighbour non-merge affine
    /// status.
    pub above_inter_affine: bool,
    /// `availableA` — above neighbour available per §6.4.4. When `false`
    /// the above masking applies symmetrically.
    pub above_available: bool,
}

impl NonMergeInterAffineGate {
    /// `true` iff the §7.3.11.7 outer affine gate opens — i.e. the next
    /// bin in the bitstream really is `inter_affine_flag[x0][y0]`:
    ///
    /// ```text
    /// sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16
    /// ```
    pub fn outer_affine_gate_open(&self) -> bool {
        self.sps_affine_enabled && self.cb_width >= 16 && self.cb_height >= 16
    }

    /// `true` iff the §7.3.11.7 inner 6-param gate opens for the given
    /// already-decoded `inter_affine_flag`:
    ///
    /// ```text
    /// sps_6param_affine_enabled_flag && inter_affine_flag[x0][y0] == 1
    /// ```
    ///
    /// The outer affine gate is implicitly already open because
    /// `inter_affine_flag == 1` is unreachable otherwise (§7.4.12.7
    /// would have inferred it to 0). Callers don't need to AND with
    /// [`Self::outer_affine_gate_open`].
    pub fn inner_6param_gate_open(&self, inter_affine_flag: bool) -> bool {
        self.sps_6param_affine_enabled && inter_affine_flag
    }
}

/// Round-193 — §7.3.10.10 / §7.3.11.7 gate inputs for the
/// `amvr_flag[x0][y0]` + `amvr_precision_idx[x0][y0]` syntax elements
/// on the non-merge inter branch (not IBC; the IBC branch has its own
/// `amvr_precision_idx` reader path).
///
/// The spec's `coding_unit()` non-merge inter branch signals
/// `amvr_flag` only when one of two cascade conditions holds (verbatim
/// from §7.3.10.10 — both reduce to "AMVR is enabled for this CU's
/// motion model AND at least one of the MVDs the CU just emitted is
/// non-zero"):
///
/// ```text
/// if( ( sps_amvr_enabled_flag && inter_affine_flag == 0 &&
///         ( MvdL0[x0][y0][0] != 0 || MvdL0[x0][y0][1] != 0 ||
///           MvdL1[x0][y0][0] != 0 || MvdL1[x0][y0][1] != 0 ) ) ||
///       ( sps_affine_amvr_enabled_flag && inter_affine_flag == 1 &&
///         ( any |MvdCpL0|/|MvdCpL1| coordinate != 0 over the
///           three control points ) ) )
///   amvr_flag[x0][y0]                                       ae(v)
///   if( amvr_flag[x0][y0] )
///     amvr_precision_idx[x0][y0]                            ae(v)
/// ```
///
/// When the outer gate is closed `amvr_flag` is inferred per §7.4.12.7
/// to `1` for `MODE_IBC` and to `0` otherwise; `amvr_precision_idx` is
/// inferred to `0`.
///
/// The caller (the CTU walker, once it brings the non-merge inter path
/// online) fills this struct from live per-CB state:
/// `sps_amvr_enabled` / `sps_affine_amvr_enabled` from the active SPS,
/// `inter_affine_flag` from the round-164 affine-syntax dispatcher,
/// and the per-list / per-CP MVD-non-zero flags from the round-187
/// `mvd_coding()` decisions.
#[derive(Clone, Copy, Debug, Default)]
pub struct AmvrGate {
    /// `sps_amvr_enabled_flag` from the active SPS — the regular AMVR
    /// outer gate.
    pub sps_amvr_enabled: bool,
    /// `sps_affine_amvr_enabled_flag` from the active SPS — the
    /// affine-AMVR outer gate.
    pub sps_affine_amvr_enabled: bool,
    /// `inter_affine_flag[x0][y0]` — selects which cascade arm gates
    /// the read. `false` ⇒ regular AMVR, `true` ⇒ affine AMVR. When
    /// the §7.4.12.7 inference fires for `inter_affine_flag` the
    /// caller should still pass `false`.
    pub inter_affine_flag: bool,
    /// `true` iff at least one of `MvdL0[*]` / `MvdL1[*]` is non-zero.
    /// Drives the regular AMVR arm (`inter_affine_flag == 0`). The
    /// caller computes this as `|MvdL0.x| | |MvdL0.y| | |MvdL1.x| |
    /// |MvdL1.y| != 0` over the per-list `mvd_coding()` results.
    pub any_mvd_l0_l1_nonzero: bool,
    /// `true` iff at least one of `MvdCpL0[i][*]` / `MvdCpL1[i][*]`
    /// is non-zero across the 3 control points `i ∈ {0, 1, 2}`.
    /// Drives the affine AMVR arm (`inter_affine_flag == 1`). The
    /// `MotionModelIdc == 1` 4-param affine case only populates CPs 0
    /// and 1; the caller should pass `false` for the unused CP-2
    /// inputs (round-177 / round-183 already debug-assert this).
    pub any_mvd_cp_l0_l1_nonzero: bool,
}

impl AmvrGate {
    /// `true` iff the §7.3.10.10 outer gate opens — i.e. the next bin
    /// in the bitstream really is `amvr_flag[x0][y0]`. Per the spec
    /// the disjunction is over the two cascade arms (regular vs
    /// affine); only the arm matching `inter_affine_flag` contributes.
    pub fn is_open(&self) -> bool {
        let regular =
            self.sps_amvr_enabled && !self.inter_affine_flag && self.any_mvd_l0_l1_nonzero;
        let affine =
            self.sps_affine_amvr_enabled && self.inter_affine_flag && self.any_mvd_cp_l0_l1_nonzero;
        regular || affine
    }
}

/// Round-164 — output of [`LeafCuReader::read_non_merge_inter_affine`].
///
/// Carries the two raw flag values (with §7.4.12.7 inferences applied —
/// any flag whose §7.3.11.7 gate was closed comes back `false`) plus
/// the typed [`crate::affine::MotionModel`] folded via
/// [`crate::affine::derive_motion_model_idc`] (§8.5.5.2 eq. 160). The
/// numeric `MotionModelIdc` is recoverable via `motion_model.idc()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonMergeInterAffineDecision {
    /// `inter_affine_flag[x0][y0]` as decoded (or inferred 0 when the
    /// outer affine gate was closed).
    pub inter_affine_flag: bool,
    /// `cu_affine_type_flag[x0][y0]` as decoded (or inferred 0 when the
    /// inner 6-param gate was closed). Per §7.4.12.7 the inferred value
    /// is always 0; the field carries the inference so the caller can
    /// write it into the per-CB grid uniformly.
    pub cu_affine_type_flag: bool,
    /// `MotionModelIdc[x0][y0]` folded into the typed enum per
    /// §8.5.5.2 eq. 160. `MotionModel::Translational` when the affine
    /// path was gated off; `Affine4Param` / `Affine6Param` otherwise.
    pub motion_model: crate::affine::MotionModel,
}

/// Intra subpartitions split type (Table 13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IspSplitType {
    /// `ISP_NO_SPLIT` — ISP disabled for this CU.
    NoSplit,
    /// `ISP_HOR_SPLIT` — horizontal partition.
    HorSplit,
    /// `ISP_VER_SPLIT` — vertical partition.
    VerSplit,
}

/// Tool-enable flags that gate the `coding_unit()` syntax reads in
/// the SPS. Grouped here for test convenience; production callers pass
/// a [`crate::sps::SeqParameterSet`] view into [`LeafCuReader::new`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CuToolFlags {
    /// `sps_ibc_enabled_flag`.
    pub ibc: bool,
    /// `sps_palette_enabled_flag`.
    pub palette: bool,
    /// `sps_bdpcm_enabled_flag`.
    pub bdpcm: bool,
    /// `sps_mip_enabled_flag`.
    pub mip: bool,
    /// `sps_mrl_enabled_flag`.
    pub mrl: bool,
    /// `sps_isp_enabled_flag`.
    pub isp: bool,
    /// `sps_lfnst_enabled_flag` — gates the coding-unit-level
    /// `lfnst_idx` parse (§7.3.11.5) and the §8.7.4.1 inverse-LFNST
    /// reconstruction.
    pub lfnst_enabled: bool,
    /// `sps_cclm_enabled_flag`. On a SINGLE_TREE walk the §8.4.4
    /// `CclmEnabled` derivation collapses to this flag (the complex
    /// 64-grid arm requires `sps_qtbtt_dual_tree_intra_flag == 1` on
    /// an I slice with `CtbLog2SizeY >= 6` — which is a dual-tree
    /// walk), so it alone gates the single-tree `cclm_mode_flag` read.
    pub cclm_enabled: bool,
    /// `sps_act_enabled_flag`.
    pub act: bool,
    /// `MaxTbSizeY` — max transform block size in luma samples.
    pub max_tb_size_y: u32,
    /// `MinTbSizeY` — min transform block size in luma samples.
    pub min_tb_size_y: u32,
    /// `sps_transform_skip_enabled_flag` — gates the
    /// `transform_skip_flag` parse in `transform_unit()` (§7.3.11.5) and,
    /// when set on a TB, routes residual decoding through
    /// `residual_ts_coding()` (§7.3.11.12).
    pub transform_skip_enabled: bool,
    /// `MaxTsSize` — max transform-skip block size in luma samples
    /// (§7.4.3.4 via `sps_transform_skip_enabled_flag`).
    pub max_ts_size: u32,
    /// `sh_ts_residual_coding_rice_idx_minus1 + 1` — the fixed Rice
    /// parameter for the `abs_remainder` binarisation in
    /// `residual_ts_coding()` (§9.3.3.11). Defaults to 1 when the rice
    /// idx is not present in the slice header.
    pub ts_residual_coding_rice_idx: u32,
    /// `CtbSizeY`.
    pub ctb_size_y: u32,
    /// `sps_chroma_format_idc` (0 = monochrome).
    pub chroma_format_idc: u32,
    /// r431 — `BitDepth` (§7.4.3.4 eq. 59). Drives the FL width of
    /// `new_palette_entries` and the palette escape range check.
    pub bit_depth: u32,
    /// r431 — `sps_qtbtt_dual_tree_intra_flag`; with the slice type it
    /// derives the eq. 184 `LocalDualTreeFlag` and gates the eq. 451
    /// predictor-size mirror.
    pub qtbtt_dual_tree_intra: bool,
    /// `pps_cu_qp_delta_enabled_flag` — gates `cu_qp_delta_abs` reads.
    pub cu_qp_delta_enabled: bool,
    /// r418 — `IsCuQpDeltaCoded` carried in from the coding-tree
    /// walker's quantization-group state (§7.3.11.4): when `true` a
    /// prior TU **in the same QG** already carried `cu_qp_delta_abs`,
    /// so this CU's `transform_unit()` must not read another one
    /// (§7.3.11.10 presence condition `!IsCuQpDeltaCoded`). Default
    /// `false` = this CU opens its QG (per-CU arming, the geometry
    /// this crate's encoder declares via the PH maximum subdiv).
    pub cu_qp_delta_already_coded: bool,
    /// `IsCuChromaQpOffsetCoded` — when true the chroma QG already
    /// carried `cu_chroma_qp_offset_flag` and this CU inherits
    /// `CuQpOffset*` instead of reading (§7.3.11.10 presence term).
    pub cu_chroma_qp_offset_already_coded: bool,
    /// `sh_cu_chroma_qp_offset_enabled_flag` — gates
    /// `cu_chroma_qp_offset_flag` reads.
    pub cu_chroma_qp_offset_enabled: bool,
    /// `pps_chroma_qp_offset_list_len_minus1` — cMax for the
    /// `cu_chroma_qp_offset_idx` TR read.
    pub chroma_qp_offset_list_len_minus1: u32,
    /// `sps_joint_cbcr_enabled_flag` — if true, `tu_joint_cbcr_residual_flag`
    /// may appear (currently surfaced as Unsupported when it would be read).
    pub joint_cbcr_enabled: bool,
    /// r449 — `sps_sbt_enabled_flag` — gates the §7.3.11.5 `cu_sbt_*`
    /// parse on coded MODE_INTER CUs.
    pub sbt_enabled: bool,
    /// `sh_ts_residual_coding_disabled_flag`. When set the
    /// `transform_skip_flag` path is elided in the residual walker.
    pub ts_residual_coding_disabled: bool,
    /// True for P/B-slices (i.e. `sh_slice_type != I`). Routes the
    /// reader through the round-21 cu_skip_flag → merge_data path
    /// instead of the I-slice intra path.
    pub slice_is_inter: bool,
    /// `MaxNumMergeCand` derived per §7.4.3.4 eq. 58 (`6 -
    /// sps_six_minus_max_num_merge_cand`). Only meaningful when
    /// `slice_is_inter == true`.
    pub max_num_merge_cand: u32,
    /// `MaxNumIbcMergeCand` derived per §7.4.3.4 eq. 62 (`6 −
    /// sps_six_minus_max_num_ibc_merge_cand` when
    /// `sps_ibc_enabled_flag == 1`, else 0). Drives the IBC
    /// `merge_idx` TR binarisation (`cMax = MaxNumIbcMergeCand − 1`)
    /// and the `mvp_l0_flag` presence on the IBC non-merge arm.
    pub max_num_ibc_merge_cand: u32,
    /// `sps_amvr_enabled_flag` — gates the IBC-arm
    /// `amvr_precision_idx` parse (§7.3.11.5: present when the flag is
    /// set and `MvdL0 != 0`).
    pub amvr_enabled: bool,
    /// `sps_mmvd_enabled_flag` — round-27 §8.5.2.7. Gates the
    /// `mmvd_merge_flag` parse inside `merge_data()` per §7.3.11.7.
    /// When false, the MMVD branch collapses (matches the round-21..26
    /// behaviour where MMVD was not yet wired).
    pub mmvd_enabled: bool,
    /// `ph_mmvd_fullpel_only_flag` — picture-header switch that swaps
    /// Table 17 from the regular `MMVD_DISTANCE_TABLE` to the fullpel-
    /// scaled `MMVD_DISTANCE_TABLE_FULLPEL`. Only meaningful when
    /// `mmvd_enabled` is true. Round-27 plumbs this through
    /// [`crate::inter::derive_mmvd_offset`] at reconstruction time.
    pub ph_mmvd_fullpel_only: bool,
    /// `sps_ciip_enabled_flag` — round-28 §8.5.6.7. Gates the
    /// `regular_merge_flag` parse inside `merge_data()` (without
    /// CIIP / GPM the gate collapses and `regular_merge_flag` is
    /// inferred to 1) and the §7.4.12.7 `ciip_flag` inference. When
    /// `false` the merge-data parser ignores CIIP entirely.
    pub ciip_enabled: bool,
    /// `sps_gpm_enabled_flag` — geometric partitioning merge. Round-40
    /// (this round) wires the §7.3.11.7 GPM branch end-to-end: the
    /// `merge_gpm_partition_idx`, `merge_gpm_idx0`, `merge_gpm_idx1`
    /// syntax elements are parsed and the §8.5.4 / §8.5.7 reconstruction
    /// path runs through [`crate::gpm`]. Pre-round-40 callers can still
    /// leave this `false` to fall back to the round-28 CIIP-only
    /// behaviour.
    pub gpm_enabled: bool,
    /// `MaxNumGpmMergeCand` — derived per §7.4.3.4 eq. 60 from
    /// `sps_max_num_merge_cand_minus_max_num_gpm_cand`. Caps the GPM
    /// merge-cand list size and drives the TR binarisation of
    /// `merge_gpm_idx0` (`cMax = MaxNumGpmMergeCand − 1`) and
    /// `merge_gpm_idx1` (`cMax = MaxNumGpmMergeCand − 2`).
    pub max_num_gpm_merge_cand: u32,
    /// True for B-slices. The §7.3.11.7 GPM branch is gated on this
    /// (P-slices never enter GPM); the round-21..30 paths only ever
    /// consulted `slice_is_inter`.
    pub slice_is_b: bool,
    /// `sps_affine_enabled_flag` — outer gate for the non-merge
    /// `inter_affine_flag` parse (§7.3.11.5, r409 walker wire-up).
    pub affine_enabled: bool,
    /// `sps_6param_affine_enabled_flag` — inner gate for
    /// `cu_affine_type_flag`.
    pub sixparam_affine_enabled: bool,
    /// `sps_affine_amvr_enabled_flag` — the affine arm of the
    /// §7.3.11.5 AMVR cascade.
    pub affine_amvr_enabled: bool,
    /// Resolved §7.3.11.5 SMVD gate: `sps_smvd_enabled_flag &&
    /// !ph_mvd_l1_zero_flag && RefIdxSymL0 > −1 && RefIdxSymL1 > −1`
    /// (the §8.3.5 derivation runs once per slice in the walker).
    pub sym_mvd_gate_open: bool,
    /// `RefIdxSymL0` (§8.3.5) — substituted for `ref_idx_l0` when
    /// `sym_mvd_flag == 1` per §7.4.12.7. `-1` when unavailable.
    pub ref_idx_sym_l0: i32,
    /// `RefIdxSymL1` (§8.3.5) — L1 mirror.
    pub ref_idx_sym_l1: i32,
    /// `ph_mvd_l1_zero_flag` — §7.3.11.5 codes no L1-MVD bins on a
    /// PRED_BI CU when set (every MvdL1 component reads 0).
    pub mvd_l1_zero: bool,
    /// `NumRefIdxActive[0]` — `ref_idx_l0` cMax + presence gate.
    pub num_ref_idx_active_l0: u32,
    /// `NumRefIdxActive[1]` — `ref_idx_l1` cMax + presence gate.
    pub num_ref_idx_active_l1: u32,
    /// `sps_bcw_enabled_flag` — §7.3.11.5 `bcw_idx` gate.
    pub bcw_enabled: bool,
    /// §7.3.11.5 `bcw_idx` gate — `luma_weight_lX_flag[ i ]` of the
    /// slice's `pred_weight_table()` as a bit mask per list (bit `i` =
    /// reference index `i`); all-zero when no explicit tables bind.
    pub wp_luma_flag_mask: [u16; 2],
    /// `chroma_weight_lX_flag[ i ]` bit masks per list.
    pub wp_chroma_flag_mask: [u16; 2],
    /// `NoBackwardPredFlag` (§8.3.6) — selects the `bcw_idx` cMax
    /// (4 when set, 2 otherwise).
    pub no_backward_pred: bool,
    /// `MaxNumSubblockMergeCand` derived per §7.4.3.4 eq. 85 from
    /// `sps_affine_enabled_flag`, `sps_five_minus_max_num_subblock_merge_cand`,
    /// `sps_sbtmvp_enabled_flag` and `ph_temporal_mvp_enabled_flag`
    /// (see [`crate::sps::SeqParameterSet::max_num_subblock_merge_cand`]).
    /// Round-146 wire-up: gates the §7.3.11.7
    /// `merge_subblock_flag` parse (only emitted when this is `> 0`
    /// AND `cbW >= 8 && cbH >= 8`) and caps the `merge_subblock_idx`
    /// TR binarisation (`cMax = MaxNumSubblockMergeCand − 1`). When
    /// `0` the subblock-merge branch collapses entirely and the
    /// §7.4.12.7 inference forces `merge_subblock_flag = 0`,
    /// re-routing the merge sub-tree through the regular / MMVD /
    /// CIIP / GPM path. Only meaningful when `slice_is_inter == true`.
    pub max_num_subblock_merge_cand: u32,
    /// `sps_mts_enabled_flag` — master enable for multiple transform
    /// selection. When `false` both the explicit `mts_idx` parse and the
    /// implicit-MTS DST-VII substitution are suppressed (the §8.7.4.1
    /// `implicitMtsEnabled` derivation requires this set).
    pub mts_enabled: bool,
    /// `sps_explicit_mts_intra_enabled_flag` — gates the `mts_idx` parse
    /// for `MODE_INTRA` CUs (§7.3.11.5). When `false` (and the other
    /// §8.7.4.1 conditions hold) the implicit-MTS branch derives the
    /// kernels from the TB size instead.
    pub explicit_mts_intra_enabled: bool,
    /// `sps_explicit_mts_inter_enabled_flag` — gates the `mts_idx` parse
    /// for `MODE_INTER` CUs (§7.3.11.5).
    pub explicit_mts_inter_enabled: bool,
    /// §7.3.7 slice-level residual-coding switches —
    /// `sh_dep_quant_used_flag` (§7.4.12.11 QState trellis) and
    /// `sh_sign_data_hiding_used_flag` (`signHiddenFlag`), threaded
    /// into every regular `residual_coding()` read.
    pub rc_opts: RcOpts,
}

/// Parsed + derived per-CU state for an intra leaf CU.
///
/// Holds every syntax element read by [`LeafCuReader`] for a single
/// coding unit, plus the spec-derived luma / chroma intra prediction
/// modes (§8.4.2 / §8.4.3). The decoder pipeline in later rounds will
/// consume this struct to drive reference-sample fetch + prediction
/// without replaying the CABAC reads.
///
/// CBFs and the raw coefficient level array live in a sibling
/// [`LeafCuResidual`] because they are not `Copy` (they carry a
/// `Vec<i32>`). The residual struct stays `None` when the CU has no
/// residual to decode (e.g. BDPCM pure-prediction path or a CU where
/// `tu_y_coded_flag == 0` and chroma CBFs are 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafCuInfo {
    /// r443 — the §7.3.11.4 `treeType` this CU was parsed under.
    /// `SingleTree` for the historical walk; `DualTreeLuma` /
    /// `DualTreeChroma` inside a §7.3.11.4 local dual tree (SCIPU —
    /// `modeType == MODE_TYPE_INTRA` on a non-dual-tree slice). The
    /// reconstruct dispatch routes on it.
    pub tree: TreeType,
    /// Top-left luma x (picture-absolute).
    pub x0: u32,
    /// Top-left luma y (picture-absolute).
    pub y0: u32,
    /// CB width in luma samples.
    pub cb_width: u32,
    /// CB height in luma samples.
    pub cb_height: u32,
    /// `CuPredMode[chType][x0][y0]`.
    pub pred_mode: CuPredMode,
    /// `BdpcmFlag[x0][y0][0]`.
    pub intra_bdpcm_luma: bool,
    /// `BdpcmDir[x0][y0][0]` — direction (false = horizontal, true = vertical).
    pub intra_bdpcm_luma_dir: bool,
    /// `BdpcmFlag[x0][y0][1..2]` — BDPCM applied to both Cb and Cr.
    pub intra_bdpcm_chroma: bool,
    /// `BdpcmDir[x0][y0][1..2]` — chroma BDPCM direction (false = horizontal,
    /// true = vertical).
    pub intra_bdpcm_chroma_dir: bool,
    /// `IntraMipFlag[x0][y0]`.
    pub intra_mip_flag: bool,
    /// `intra_mip_transposed_flag`.
    pub intra_mip_transposed_flag: bool,
    /// `intra_mip_mode`.
    pub intra_mip_mode: u32,
    /// `IntraLumaRefLineIdx[x0][y0]`.
    pub intra_luma_ref_idx: u32,
    /// r456 — §8.4.3 `MipChromaDirectFlag[x0][y0]`: a 4:4:4 single-tree
    /// MIP CU whose `intra_chroma_pred_mode` is the direct mode (or
    /// `cu_act_enabled_flag`) predicts its chroma with the luma MIP
    /// matrix (§8.4.5.2.1 → §8.4.5.2.2 with `cIdx != 0`).
    pub mip_chroma_direct: bool,
    /// Single-tree 4:4:4 residuals use the adaptive colour transform.
    pub cu_act_enabled_flag: bool,
    /// Derived ISP split type.
    pub isp_split: IspSplitType,
    /// `intra_luma_mpm_flag[x0][y0]` (inferred 1 if not present).
    pub intra_luma_mpm_flag: bool,
    /// `intra_luma_not_planar_flag[x0][y0]` (inferred 1 if not present).
    pub intra_luma_not_planar_flag: bool,
    /// `intra_luma_mpm_idx[x0][y0]` (0 when MPM flag is 0).
    pub intra_luma_mpm_idx: u32,
    /// `intra_luma_mpm_remainder[x0][y0]` (present only when MPM flag == 0).
    pub intra_luma_mpm_remainder: u32,
    /// `intra_chroma_pred_mode` (inferred 0 when not present).
    pub intra_chroma_pred_mode: u32,
    /// `IntraPredModeY[x0][y0]` derived per §8.4.2 — 0..66 for regular
    /// intra, encoded verbatim when MIP is in use (MIP has its own
    /// mode namespace `intra_mip_mode`).
    pub intra_pred_mode_y: u32,
    /// `IntraPredModeC[x0][y0]` derived per §8.4.3 / Table 20. For
    /// monochrome sequences this remains 0 and callers should ignore
    /// the chroma plane.
    pub intra_pred_mode_c: u32,
    /// `tu_y_coded_flag[x0][y0]` — luma CBF for the single-TB CU case.
    pub tu_y_coded_flag: bool,
    /// `tu_cb_coded_flag[x0][y0]`.
    pub tu_cb_coded_flag: bool,
    /// `tu_cr_coded_flag[x0][y0]`.
    pub tu_cr_coded_flag: bool,
    /// `CuQpDeltaVal` (signed, §7.4.11.8). 0 when `cu_qp_delta_abs == 0`
    /// or the flag was not present in the slice.
    pub cu_qp_delta_val: i32,
    /// r418 — true iff THIS CU's `transform_unit()` read a
    /// `cu_qp_delta_abs` bin (it set `IsCuQpDeltaCoded = 1` per
    /// §7.4.11.8). The coding-tree walker folds this back into its
    /// quantization-group state so later CUs in the same QG inherit
    /// `CuQpDeltaVal` without reading another delta.
    pub cu_qp_delta_read: bool,
    /// `cu_chroma_qp_offset_flag`.
    pub cu_chroma_qp_offset_flag: bool,
    /// `cu_chroma_qp_offset_idx` (0 when the flag is 0).
    pub cu_chroma_qp_offset_idx: u32,
    /// This CU read `cu_chroma_qp_offset_flag` (→ the walker sets
    /// `IsCuChromaQpOffsetCoded = 1` and fixes the QG's offsets).
    pub cu_chroma_qp_offset_read: bool,
    /// `LastSignificantCoeffX` for the luma TB (0 when no residual).
    pub last_sig_x: u32,
    /// `LastSignificantCoeffY` for the luma TB.
    pub last_sig_y: u32,
    /// Inter-coding side state populated by the P/B-slice parse path
    /// (round-21). Empty/default when the CU is intra.
    pub inter: InterCuInfo,
    /// `cu_sbt_flag[x0][y0]` (§7.3.11.5) — sub-block transform active.
    /// When `true` the CU's residual lives in a single sub-region TU
    /// (the other TU has no residual); the §8.7.4.1 Table-40 transform
    /// kernels apply to the residual TU.
    pub cu_sbt_flag: bool,
    /// `cu_sbt_quad_flag` — TU0 is 1/4 (vs 1/2) of the CU.
    pub cu_sbt_quad_flag: bool,
    /// `cu_sbt_horizontal_flag` — split axis (true = horizontal).
    pub cu_sbt_horizontal_flag: bool,
    /// `cu_sbt_pos_flag` — selects which TU carries the residual.
    pub cu_sbt_pos_flag: bool,
    /// `tu_joint_cbcr_residual_flag[x0][y0]` (§7.4.12.11). When `true`
    /// the two chroma residuals share a single coded transform block;
    /// the §8.7.2 derivation reconstructs the non-coded sibling from
    /// the coded one. Inferred 0 when not present.
    pub tu_joint_cbcr_residual_flag: bool,
    /// `TuCResMode[x0][y0]` (0..=3, §7.4.12.11). 0 when JCCR is off.
    pub tu_c_res_mode: u8,
    /// `lfnst_idx[x0][y0]` (§7.3.11.5) — 0 = LFNST off, 1 / 2 select the
    /// non-separable transform kernel within the mode-derived set.
    /// Inferred 0 when not present. Drives `ApplyLfnstFlag` (§8.7.4.1
    /// eqs. 179 / 180) for the intra residual reconstruction path.
    pub lfnst_idx: u8,
    /// `mts_idx[x0][y0]` (§7.3.11.5) — selects the explicit multiple
    /// transform selection kernel pair via Table 39: 0 = DCT-II/DCT-II,
    /// 1 = DST-VII/DST-VII, 2 = DCT-VIII/DST-VII, 3 = DST-VII/DCT-VIII,
    /// 4 = DCT-VIII/DCT-VIII. Inferred 0 when not present. Only read on
    /// the explicit-MTS luma path (§8.7.4.1 Table 39 branch); the
    /// implicit-MTS branch derives the kernels from the TB dimensions
    /// instead and leaves this 0.
    pub mts_idx: u8,
    /// `transform_skip_flag[x0][y0][0]` (§7.3.11.5) for the luma TB.
    /// When set, the luma residual was parsed with `residual_ts_coding()`
    /// (§7.3.11.12) and the inverse transform is bypassed at
    /// reconstruction (§8.7.4.6: `res[x][y] = d[x][y]`). Distinct from
    /// `intra_bdpcm_luma`, which also forces transform-skip but adds the
    /// §8.7.4 BDPCM accumulation pass.
    pub transform_skip_luma: bool,
    /// `transform_skip_flag[xC][yC][1]` (§7.3.11.5) for the Cb TB —
    /// routes the Cb residual through `residual_ts_coding()` and bypasses
    /// the chroma inverse transform at reconstruction.
    pub transform_skip_cb: bool,
    /// `transform_skip_flag[xC][yC][2]` (§7.3.11.5) for the Cr TB.
    pub transform_skip_cr: bool,
}

impl Default for LeafCuInfo {
    fn default() -> Self {
        Self {
            tree: TreeType::SingleTree,
            x0: 0,
            y0: 0,
            cb_width: 0,
            cb_height: 0,
            pred_mode: CuPredMode::Intra,
            intra_bdpcm_luma: false,
            intra_bdpcm_luma_dir: false,
            intra_bdpcm_chroma: false,
            intra_bdpcm_chroma_dir: false,
            intra_mip_flag: false,
            intra_mip_transposed_flag: false,
            intra_mip_mode: 0,
            intra_luma_ref_idx: 0,
            mip_chroma_direct: false,
            cu_act_enabled_flag: false,
            isp_split: IspSplitType::NoSplit,
            intra_luma_mpm_flag: true,
            intra_luma_not_planar_flag: true,
            intra_luma_mpm_idx: 0,
            intra_luma_mpm_remainder: 0,
            intra_chroma_pred_mode: 0,
            intra_pred_mode_y: INTRA_PLANAR,
            intra_pred_mode_c: INTRA_PLANAR,
            tu_y_coded_flag: false,
            tu_cb_coded_flag: false,
            tu_cr_coded_flag: false,
            cu_qp_delta_val: 0,
            cu_qp_delta_read: false,
            cu_chroma_qp_offset_flag: false,
            cu_chroma_qp_offset_idx: 0,
            cu_chroma_qp_offset_read: false,
            last_sig_x: 0,
            last_sig_y: 0,
            inter: InterCuInfo {
                cu_skip_flag: false,
                general_merge_flag: false,
                merge_data: MergeData {
                    regular_merge_flag: false,
                    merge_idx: 0,
                    mmvd_merge_flag: false,
                    mmvd_cand_flag: 0,
                    mmvd_distance_idx: 0,
                    mmvd_direction_idx: 0,
                    ciip_flag: false,
                    gpm_flag: false,
                    gpm_partition_idx: 0,
                    gpm_idx0: 0,
                    gpm_idx1: 0,
                    merge_subblock_flag: false,
                    merge_subblock_idx: 0,
                },
                non_merge: crate::inter::NonMergeInterData::default(),
            },
            cu_sbt_flag: false,
            cu_sbt_quad_flag: false,
            cu_sbt_horizontal_flag: false,
            cu_sbt_pos_flag: false,
            tu_joint_cbcr_residual_flag: false,
            tu_c_res_mode: 0,
            lfnst_idx: 0,
            mts_idx: 0,
            transform_skip_luma: false,
            transform_skip_cb: false,
            transform_skip_cr: false,
        }
    }
}

/// Per-subpartition luma residual entry used when ISP is active.
///
/// One [`LeafCuLumaSubpart`] is emitted per ISP subpartition, in
/// spec walk order (top-to-bottom for `ISP_HOR_SPLIT`, left-to-right
/// for `ISP_VER_SPLIT`). The `levels` array is row-major and sized
/// `(n_w * n_h)`; it stays empty when the subpartition's
/// `tu_y_coded_flag` is 0 (which can happen for partitions
/// `0..numParts-2` — the last partition has its CBF inferred per
/// `InferTuCbfLuma` if every prior partition was zero).
///
/// Spec: §8.4.5.1 eqs. 251 – 260 derive `n_w` / `n_h` per partition.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeafCuLumaSubpart {
    /// Sub-TB width in luma samples.
    pub n_w: u32,
    /// Sub-TB height in luma samples.
    pub n_h: u32,
    /// CB-relative top-left luma position of the subpartition.
    pub x_offset: u32,
    /// CB-relative top-left luma position of the subpartition.
    pub y_offset: u32,
    /// Per-partition `tu_y_coded_flag[x0][y0]`.
    pub tu_y_coded_flag: bool,
    /// Coefficient levels (row-major), empty when not coded.
    pub levels: Vec<i32>,
}

/// Residual side-state for a leaf CU that has at least one coded TB.
/// Held alongside [`LeafCuInfo`] because the level arrays require an
/// allocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeafCuResidual {
    /// Luma coefficient levels, row-major `(cb_width * cb_height)`.
    /// Empty when `tu_y_coded_flag == 0` or when ISP is active (in
    /// which case [`Self::luma_subparts`] holds the per-partition
    /// arrays instead).
    pub luma_levels: Vec<i32>,
    /// Per-subpartition luma residual when ISP is active. Empty when
    /// the CU is not ISP-split (in which case [`Self::luma_levels`]
    /// holds the single-TB residual).
    pub luma_subparts: Vec<LeafCuLumaSubpart>,
    /// Chroma Cb coefficient levels (row-major, chroma-plane size).
    pub cb_levels: Vec<i32>,
    /// Chroma Cr coefficient levels (row-major, chroma-plane size).
    pub cr_levels: Vec<i32>,
    /// r431 — the parsed §7.3.11.6 `palette_coding()` payload when
    /// `pred_mode_plt_flag == 1` (`info.pred_mode == CuPredMode::Plt`).
    pub palette: Option<crate::palette::PaletteCuInfo>,
    /// r443 — §7.3.11.9 multi-TB tiling for an inter / IBC CB
    /// exceeding `MaxTbSizeY`: one record per `transform_unit()` leaf
    /// in the spec recursion order (vertical-first halving of the
    /// longer >64 dimension). Empty for single-TU CUs.
    pub inter_tus: Vec<InterTu>,
}

/// r443 — one §7.3.11.9 / §7.3.11.10 transform unit of a multi-TB
/// inter CU (the `transform_tree()` MaxTbSizeY halving recursion).
/// Offsets are CU-relative luma samples.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InterTu {
    /// CU-relative luma offset of this TU.
    pub x: u32,
    pub y: u32,
    /// TU luma dims (≤ MaxTbSizeY each).
    pub w: u32,
    pub h: u32,
    pub tu_y_coded: bool,
    pub tu_cb_coded: bool,
    pub tu_cr_coded: bool,
    /// §7.3.11.10 `tu_joint_cbcr_residual_flag` + the §7.4.12.11
    /// `TuCResMode` derivation for THIS TU's chroma pair.
    pub joint_cbcr: bool,
    pub tu_c_res_mode: u8,
    /// Transform skip is possible on all planes for 32-sample tiles.
    pub transform_skip_luma: bool,
    pub transform_skip_cb: bool,
    pub transform_skip_cr: bool,
    /// Row-major coefficient levels (empty when the CBF is 0).
    pub luma_levels: Vec<i32>,
    pub cb_levels: Vec<i32>,
    pub cr_levels: Vec<i32>,
}

/// §7.3.11.5 syntax values for the intra-mode constants (Table 19).
pub const INTRA_PLANAR: u32 = 0;
pub const INTRA_DC: u32 = 1;
pub const INTRA_ANGULAR18: u32 = 18;
pub const INTRA_ANGULAR46: u32 = 46;
pub const INTRA_ANGULAR50: u32 = 50;
pub const INTRA_ANGULAR54: u32 = 54;

/// Chroma-direct modes emitted by Table 20 when `cclm_mode_flag == 1`.
pub const INTRA_LT_CCLM: u32 = 81;
pub const INTRA_L_CCLM: u32 = 82;
pub const INTRA_T_CCLM: u32 = 83;

/// CABAC context bundle used by [`LeafCuReader`].
///
/// `Clone` supports the §9.3.2.3 / §9.3.2.4 WPP context
/// storage / synchronization processes.
#[derive(Clone)]
pub struct LeafCuCtxs {
    pub cu_act_enabled_flag: Vec<ContextModel>,
    pub intra_bdpcm_luma_flag: Vec<ContextModel>,
    pub intra_bdpcm_luma_dir_flag: Vec<ContextModel>,
    pub intra_bdpcm_chroma_flag: Vec<ContextModel>,
    pub intra_bdpcm_chroma_dir_flag: Vec<ContextModel>,
    pub intra_mip_flag: Vec<ContextModel>,
    pub intra_luma_ref_idx: Vec<ContextModel>,
    pub intra_subpartitions_mode_flag: Vec<ContextModel>,
    pub intra_subpartitions_split_flag: Vec<ContextModel>,
    pub intra_luma_mpm_flag: Vec<ContextModel>,
    pub intra_luma_not_planar_flag: Vec<ContextModel>,
    pub intra_chroma_pred_mode: Vec<ContextModel>,
    /// `cclm_mode_flag` (Table 79) — 3-entry, one per initType.
    pub cclm_mode_flag: Vec<ContextModel>,
    /// `cclm_mode_idx` (Table 80) — 3-entry, one per initType (bin 0
    /// only; bin 1 is bypass per Table 132).
    pub cclm_mode_idx: Vec<ContextModel>,
    /// `cu_skip_flag` (Table 64) — full 9-entry bundle. The per-slice
    /// `init_type` selects the slot used at parse time: `init_type * 3
    /// + ctxInc`.
    pub cu_skip_flag: Vec<ContextModel>,
    /// `pred_mode_ibc_flag` (Table 65) — full 9-entry bundle indexed
    /// like `cu_skip_flag` (`init_type * 3 + ctxInc`, ctxInc from
    /// [`crate::ctx::ctx_inc_pred_mode_ibc_flag`]).
    pub pred_mode_ibc_flag: Vec<ContextModel>,
    /// `pred_mode_flag` (Table 66) — 4 entries; Table 51 allocates
    /// initType 1 → slots 0..1 and initType 2 → slots 2..3 (I slices
    /// never code the bin). Indexed `(init_type - 1) * 2 + ctxInc`
    /// with ctxInc from [`crate::ctx::ctx_inc_pred_mode_flag`].
    pub pred_mode_flag: Vec<ContextModel>,
    /// `general_merge_flag` (Table 82) — 3-entry, indexed by
    /// `init_type`.
    pub general_merge_flag: Vec<ContextModel>,
    /// `regular_merge_flag` (Table 102) — 4 entries spread across the
    /// non-I initTypes (slots 0-1 for P, 2-3 for B). Indexed at parse
    /// time as `(init_type - 1) * 2 + ctxInc` (init_type 1 / 2 only).
    pub regular_merge_flag: Vec<ContextModel>,
    /// `merge_idx` (Table 109) — 3-entry, indexed by `init_type`.
    pub merge_idx: Vec<ContextModel>,
    /// `abs_mvd_greater0_flag` (Table 110) — 3-entry, one per initType.
    /// Indexed at parse time by `init_type`. Single ctx-coded bin (FL
    /// `cMax = 1`) per Table 132 with `ctxInc = 0`; read once per
    /// component inside `mvd_coding()` §7.3.10.10.
    pub abs_mvd_greater0_flag: Vec<ContextModel>,
    /// `abs_mvd_greater1_flag` (Table 111) — 3-entry, one per initType.
    /// Same shape as `abs_mvd_greater0_flag`.
    pub abs_mvd_greater1_flag: Vec<ContextModel>,
    /// `mmvd_merge_flag` (Table 103) — 2-entry, one per non-I
    /// initType. Indexed at parse time as `(init_type - 1)` (init_type
    /// 1 / 2 only — MMVD is never signalled in I slices).
    pub mmvd_merge_flag: Vec<ContextModel>,
    /// `mmvd_cand_flag` (Table 104) — 2-entry, one per non-I initType.
    /// Indexed as `(init_type - 1)`.
    pub mmvd_cand_flag: Vec<ContextModel>,
    /// r449 — `cu_sbt_flag` (Table 93) — 4-entry, 2 per non-I
    /// initType. Indexed as `(init_type - 1) * 2 + ctxInc` with the
    /// Table 132 ctxInc `(cbWidth * cbHeight <= 256) ? 1 : 0`.
    pub cu_sbt_flag: Vec<ContextModel>,
    /// r449 — `cu_sbt_quad_flag` (Table 94) — 2-entry, one per non-I
    /// initType. Indexed as `(init_type - 1)`.
    pub cu_sbt_quad_flag: Vec<ContextModel>,
    /// r449 — `cu_sbt_horizontal_flag` (Table 95) — 6-entry, 3 per
    /// non-I initType. Indexed as `(init_type - 1) * 3 + ctxInc` with
    /// the Table 132 ctxInc `(cbW == cbH) ? 0 : (cbW < cbH) ? 1 : 2`.
    pub cu_sbt_horizontal_flag: Vec<ContextModel>,
    /// r449 — `cu_sbt_pos_flag` (Table 96) — 2-entry, one per non-I
    /// initType. Indexed as `(init_type - 1)`.
    pub cu_sbt_pos_flag: Vec<ContextModel>,
    /// `mmvd_distance_idx` (Table 105) — 2-entry, one per non-I
    /// initType. Indexed as `(init_type - 1)`. Only the first bin is
    /// ctx-coded; remaining TR bins (cMax = 7) are bypass.
    pub mmvd_distance_idx: Vec<ContextModel>,
    /// `ciip_flag` (Table 106) — 2-entry, one per non-I initType.
    /// Indexed at parse time as `(init_type - 1)`. Single ctx-coded
    /// bin (FL `cMax = 1`) per Table 132.
    pub ciip_flag: Vec<ContextModel>,
    /// `cu_coded_flag` (Table 92) — 3-entry, one per initType. Used
    /// by non-skip merge / non-merge inter CUs to gate the
    /// `transform_tree()` body. Single ctx-coded bin (FL `cMax = 1`)
    /// per Table 132.
    pub cu_coded_flag: Vec<ContextModel>,
    /// `inter_pred_idc` (Table 83) — 12 entries, 6 per non-I initType.
    /// Indexed at parse time as `(init_type - 1) * 6 + ctxInc` (the
    /// per-bin ctxInc is derived from cbWidth / cbHeight per §9.3.3.9).
    /// Only signalled for B slices.
    pub inter_pred_idc: Vec<ContextModel>,
    /// `sym_mvd_flag` (Table 86) — 2 entries, one per non-I initType.
    /// Indexed as `(init_type - 1)`. Single ctx-coded bin (FL
    /// `cMax = 1`).
    pub sym_mvd_flag: Vec<ContextModel>,
    /// `ref_idx_l0` / `ref_idx_l1` (Table 87) — 4 entries, 2 per non-I
    /// initType. Indexed as `(init_type - 1) * 2 + ctxInc` with ctxInc
    /// ∈ {0, 1} for the first two TR bins (bins 2.. bypass).
    pub ref_idx_lx: Vec<ContextModel>,
    /// `mvp_l0_flag` / `mvp_l1_flag` (Table 88) — 3 entries, one per
    /// initType. Indexed by `init_type`. Single ctx-coded bin (FL
    /// `cMax = 1`).
    pub mvp_lx_flag: Vec<ContextModel>,
    /// `bcw_idx` (Table 91) — 2 entries, one per non-I initType.
    /// Indexed at parse time as `(init_type - 1)`. Bin 0 of the TR
    /// sequence is the only context-coded bin (`ctxInc = 0`); the
    /// remaining bins (the syntax element's TR `cMax = NoBackwardPredFlag
    /// ? 4 : 2`) are bypass-coded per Table 132. Only signalled in the
    /// `coding_unit()` else-branch behind the §7.3.10.5 gate
    /// `sps_bcw_enabled_flag && inter_pred_idc == PRED_BI &&
    ///  luma_weight_lX_flag[refIdxLX] == 0 (X = 0, 1) &&
    ///  chroma_weight_lX_flag[refIdxLX] == 0 (X = 0, 1) &&
    ///  cbWidth * cbHeight >= 256`.
    pub bcw_idx: Vec<ContextModel>,
    /// `merge_subblock_flag` (Table 107) — 6 entries split as 3 ctx
    /// slots per non-I initType (initType 1 → slots 0..2, initType 2 →
    /// slots 3..5). Indexed at parse time as `(init_type - 1) * 3 +
    /// ctxInc` with the ctxInc derived via [`ctx_inc_merge_subblock_flag`]
    /// per §9.3.4.2.2 / Table 133. Single ctx-coded bin (FL `cMax = 1`)
    /// gated by §7.3.11.7's `MaxNumSubblockMergeCand > 0 && cbW >= 8 &&
    /// cbH >= 8` size check; merge data is never signalled in I slices.
    pub merge_subblock_flag: Vec<ContextModel>,
    /// `merge_subblock_idx` (Table 108) — 2 entries, one per non-I
    /// initType. Indexed at parse time as `init_type - 1`. Only bin 0
    /// of the TR sequence is context-coded (`ctxInc = 0` per Table
    /// 132); bins 1.. (when `MaxNumSubblockMergeCand ≥ 3`) are
    /// bypass-coded. The TR `cMax = MaxNumSubblockMergeCand − 1`,
    /// `cRiceParam = 0`; only emitted when `merge_subblock_flag == 1
    /// && MaxNumSubblockMergeCand > 1`.
    pub merge_subblock_idx: Vec<ContextModel>,
    /// Round-152 — `inter_affine_flag` (Table 84) — 6 entries split as
    /// 3 ctx slots per non-I initType (initType 1 → slots 0..2,
    /// initType 2 → slots 3..5). Indexed at parse time as
    /// `(init_type - 1) * 3 + ctxInc` with the ctxInc derived via
    /// [`ctx_inc_inter_affine_flag`] per §9.3.4.2.2 / Table 133 (whose
    /// `condL` / `condA` predicates are identical to the
    /// `merge_subblock_flag` row). Single ctx-coded bin (FL `cMax = 1`)
    /// gated by §7.3.11.7's `sps_affine_enabled_flag && cbWidth >= 16
    /// && cbHeight >= 16`; never signalled in I slices nor for the
    /// `general_merge_flag == 1` branch.
    pub inter_affine_flag: Vec<ContextModel>,
    /// Round-159 — `cu_affine_type_flag` (Table 85) — 2 entries, one
    /// per non-I initType (initType 1 → slot 0, initType 2 → slot 1;
    /// never signalled in I slices nor in the merge branch). Indexed
    /// at parse time as `init_type - 1`. Single ctx-coded bin (FL
    /// `cMax = 1`) with deterministic `ctxInc = 0` per Table 132,
    /// gated by §7.3.11.7's `sps_6param_affine_enabled_flag &&
    /// inter_affine_flag == 1`. Selects the affine motion model:
    /// `0 → MotionModelIdc = 1` (4-parameter affine), `1 →
    /// MotionModelIdc = 2` (6-parameter affine).
    pub cu_affine_type_flag: Vec<ContextModel>,
    /// Round-193 — `amvr_flag` (Table 89) — 4 entries split as 2 ctx
    /// slots per non-I initType (initType 1 → slots 0..1, initType 2
    /// → slots 2..3). Indexed at parse time as `(init_type - 1) * 2 +
    /// ctxInc` with the ctxInc derived via [`crate::amvr::ctx_inc_amvr_flag`]
    /// per §9.3.4.2 / Table 132 (`inter_affine_flag ? 1 : 0`). Single
    /// ctx-coded bin (FL `cMax = 1`) gated by §7.3.10.10's
    /// `sps_amvr_enabled_flag` (regular AMVR) or
    /// `sps_affine_amvr_enabled_flag` (affine AMVR) plus a non-zero
    /// MVD-on-list condition; never signalled when `CuPredMode ==
    /// MODE_IBC` (the §7.4.12.7 inference assigns `amvr_flag = 1` in
    /// that case).
    pub amvr_flag: Vec<ContextModel>,
    /// Round-193 — `amvr_precision_idx` (Table 90) — 9 entries split
    /// as 3 ctx slots per initType (initType 0 → slots 0..2, initType
    /// 1 → slots 3..5, initType 2 → slots 6..8). Indexed at parse
    /// time as `init_type * 3 + ctxInc` with ctxInc derived via
    /// [`crate::amvr::ctx_inc_amvr_precision_idx`] /
    /// [`crate::amvr::ctx_inc_amvr_precision_idx_bin1`] per §9.3.4.2
    /// / Table 132. TR binarisation with `cMax = (inter_affine_flag
    /// == 0 && CuPredMode != MODE_IBC) ? 2 : 1`, `cRiceParam = 0`;
    /// both bins are ctx-coded (no bypass). Signalled only when
    /// `amvr_flag == 1` (regular / affine AMVR) or under the IBC
    /// branch's standalone `sps_amvr_enabled_flag && |MvdL0| != 0`
    /// gate.
    pub amvr_precision_idx: Vec<ContextModel>,
    /// Table 97 — `lfnst_idx` (9 ctxIdx, 3 per initType). TR(cMax=2)
    /// binarisation; both bins ctx-coded with ctxInc 0/1 (bin 0,
    /// treeType-dependent) and 2 (bin 1) per Table 132. Indexed at parse
    /// time as `init_type * 3 + ctxInc`.
    pub lfnst_idx: Vec<ContextModel>,
    /// Table 98 — `mts_idx` (12 ctxIdx, 4 per initType). TR(cMax=4)
    /// binarisation; the up-to-four ctx-coded bins use ctxInc = binIdx
    /// (0..3) per Table 132. Indexed at parse time as
    /// `init_type * 4 + ctxInc`.
    pub mts_idx: Vec<ContextModel>,
    /// r431 — the §7.3.11.6 palette contexts (`pred_mode_plt_flag`,
    /// `palette_transpose_flag`, `copy_above_palette_indices_flag`,
    /// `run_copy_flag` — Tables 67 / 99 / 100 / 101).
    pub palette: crate::palette::PaletteCtxs,
    /// Slice initialisation type (§9.3.2.2 / Table 51) — 0 for I,
    /// 1 / 2 for P / B based on `sh_cabac_init_flag`. Used by the
    /// inter-syntax reads to pick the right slot inside the
    /// per-Table CABAC bundles.
    pub init_type: u8,
    /// CBF + residual + last-sig-coeff context arrays. Shared with
    /// [`crate::residual`] so the leaf reader + the residual reader
    /// advance the same CABAC state machine.
    pub residual: ResidualCtxs,
}

impl std::fmt::Debug for LeafCuCtxs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeafCuCtxs")
            .field("intra_mip_flag.len", &self.intra_mip_flag.len())
            .field("intra_luma_ref_idx.len", &self.intra_luma_ref_idx.len())
            .field(
                "intra_subpartitions_mode_flag.len",
                &self.intra_subpartitions_mode_flag.len(),
            )
            .field(
                "intra_subpartitions_split_flag.len",
                &self.intra_subpartitions_split_flag.len(),
            )
            .field("intra_luma_mpm_flag.len", &self.intra_luma_mpm_flag.len())
            .field(
                "intra_luma_not_planar_flag.len",
                &self.intra_luma_not_planar_flag.len(),
            )
            .field(
                "intra_chroma_pred_mode.len",
                &self.intra_chroma_pred_mode.len(),
            )
            .field("residual.tu_y_coded.len", &self.residual.tu_y_coded.len())
            .finish()
    }
}

impl LeafCuCtxs {
    /// Build all context arrays using the supplied SliceQpY. Defaults
    /// to `init_type = 0` (I-slice). For P/B-slices the caller must
    /// invoke [`Self::init_with_init_type`] so the inter-syntax reads
    /// land in the correct row of Tables 64 / 82 / 102 / 109.
    pub fn init(slice_qp_y: i32) -> Self {
        Self::init_with_init_type(slice_qp_y, 0)
    }

    /// Build all context arrays using the supplied SliceQpY and the
    /// per-slice `init_type` (§9.3.2.2 / Table 51 — 0 for I, 1 / 2 for
    /// P / B based on `sh_cabac_init_flag`).
    pub fn init_with_init_type(slice_qp_y: i32, init_type: u8) -> Self {
        Self {
            cu_act_enabled_flag: init_contexts(SyntaxCtx::CuActEnabledFlag, slice_qp_y),
            intra_bdpcm_luma_flag: init_contexts(SyntaxCtx::IntraBdpcmLumaFlag, slice_qp_y),
            intra_bdpcm_luma_dir_flag: init_contexts(SyntaxCtx::IntraBdpcmLumaDirFlag, slice_qp_y),
            intra_bdpcm_chroma_flag: init_contexts(SyntaxCtx::IntraBdpcmChromaFlag, slice_qp_y),
            intra_bdpcm_chroma_dir_flag: init_contexts(
                SyntaxCtx::IntraBdpcmChromaDirFlag,
                slice_qp_y,
            ),
            intra_mip_flag: init_contexts(SyntaxCtx::IntraMipFlag, slice_qp_y),
            intra_luma_ref_idx: init_contexts(SyntaxCtx::IntraLumaRefIdx, slice_qp_y),
            intra_subpartitions_mode_flag: init_contexts(
                SyntaxCtx::IntraSubpartitionsModeFlag,
                slice_qp_y,
            ),
            intra_subpartitions_split_flag: init_contexts(
                SyntaxCtx::IntraSubpartitionsSplitFlag,
                slice_qp_y,
            ),
            intra_luma_mpm_flag: init_contexts(SyntaxCtx::IntraLumaMpmFlag, slice_qp_y),
            intra_luma_not_planar_flag: init_contexts(
                SyntaxCtx::IntraLumaNotPlanarFlag,
                slice_qp_y,
            ),
            intra_chroma_pred_mode: init_contexts(SyntaxCtx::IntraChromaPredMode, slice_qp_y),
            cclm_mode_flag: init_contexts(SyntaxCtx::CclmModeFlag, slice_qp_y),
            cclm_mode_idx: init_contexts(SyntaxCtx::CclmModeIdx, slice_qp_y),
            cu_skip_flag: init_contexts(SyntaxCtx::CuSkipFlag, slice_qp_y),
            pred_mode_ibc_flag: init_contexts(SyntaxCtx::PredModeIbcFlag, slice_qp_y),
            pred_mode_flag: init_contexts(SyntaxCtx::PredModeFlag, slice_qp_y),
            general_merge_flag: init_contexts(SyntaxCtx::GeneralMergeFlag, slice_qp_y),
            regular_merge_flag: init_contexts(SyntaxCtx::RegularMergeFlag, slice_qp_y),
            merge_idx: init_contexts(SyntaxCtx::MergeIdx, slice_qp_y),
            abs_mvd_greater0_flag: init_contexts(SyntaxCtx::AbsMvdGreater0Flag, slice_qp_y),
            abs_mvd_greater1_flag: init_contexts(SyntaxCtx::AbsMvdGreater1Flag, slice_qp_y),
            mmvd_merge_flag: init_contexts(SyntaxCtx::MmvdMergeFlag, slice_qp_y),
            mmvd_cand_flag: init_contexts(SyntaxCtx::MmvdCandFlag, slice_qp_y),
            cu_sbt_flag: init_contexts(SyntaxCtx::CuSbtFlag, slice_qp_y),
            cu_sbt_quad_flag: init_contexts(SyntaxCtx::CuSbtQuadFlag, slice_qp_y),
            cu_sbt_horizontal_flag: init_contexts(SyntaxCtx::CuSbtHorizontalFlag, slice_qp_y),
            cu_sbt_pos_flag: init_contexts(SyntaxCtx::CuSbtPosFlag, slice_qp_y),
            mmvd_distance_idx: init_contexts(SyntaxCtx::MmvdDistanceIdx, slice_qp_y),
            ciip_flag: init_contexts(SyntaxCtx::CiipFlag, slice_qp_y),
            cu_coded_flag: init_contexts(SyntaxCtx::CuCodedFlag, slice_qp_y),
            inter_pred_idc: init_contexts(SyntaxCtx::InterPredIdc, slice_qp_y),
            sym_mvd_flag: init_contexts(SyntaxCtx::SymMvdFlag, slice_qp_y),
            ref_idx_lx: init_contexts(SyntaxCtx::RefIdxLx, slice_qp_y),
            mvp_lx_flag: init_contexts(SyntaxCtx::MvpLxFlag, slice_qp_y),
            bcw_idx: init_contexts(SyntaxCtx::BcwIdx, slice_qp_y),
            merge_subblock_flag: init_contexts(SyntaxCtx::MergeSubblockFlag, slice_qp_y),
            merge_subblock_idx: init_contexts(SyntaxCtx::MergeSubblockIdx, slice_qp_y),
            inter_affine_flag: init_contexts(SyntaxCtx::InterAffineFlag, slice_qp_y),
            cu_affine_type_flag: init_contexts(SyntaxCtx::CuAffineTypeFlag, slice_qp_y),
            amvr_flag: init_contexts(SyntaxCtx::AmvrFlag, slice_qp_y),
            amvr_precision_idx: init_contexts(SyntaxCtx::AmvrPrecisionIdx, slice_qp_y),
            lfnst_idx: init_contexts(SyntaxCtx::LfnstIdx, slice_qp_y),
            mts_idx: init_contexts(SyntaxCtx::MtsIdx, slice_qp_y),
            palette: crate::palette::PaletteCtxs::init(slice_qp_y, init_type),
            init_type,
            residual: ResidualCtxs::init_with_init_type(slice_qp_y, init_type),
        }
    }
}

/// Neighbour state used by §8.4.2 (MPM derivation) and the `intra_mip`
/// context derivation. One of these is held per leaf CU that has been
/// parsed so far; the reader looks up the immediate left / above
/// neighbour entries by `(x0, y0)`.
///
/// Off-picture / off-slice neighbours are encoded as `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntraNeighbour {
    /// `IntraPredModeY[x][y]` of the neighbour (0..66). Only valid
    /// when `pred_mode == Intra` and `mip == false`.
    pub intra_pred_mode_y: u32,
    /// `IntraMipFlag[x][y]`.
    pub mip: bool,
    /// `CuPredMode[0][x][y]`.
    pub pred_mode: Option<CuPredMode>,
}

/// Derive §8.4.2's `candIntraPredModeX` for a given side.
///
/// * `available_x` — §6.4.4 availability flag.
/// * `neighbour` — the neighbour's intra info (ignored if unavailable).
/// * `side_b` — true when deriving the "above" (B) candidate; used to
///   trigger the CTB-row boundary rule that forces PLANAR when the
///   neighbour sits in a prior CTB row.
/// * `crosses_ctb_row` — spec condition
///   `yCb − 1 < (yCb >> CtbLog2SizeY) << CtbLog2SizeY`, i.e. the above
///   neighbour is in a different CTB row than the current CU.
fn cand_intra_mode_for_side(
    available_x: bool,
    neighbour: Option<IntraNeighbour>,
    side_b: bool,
    crosses_ctb_row: bool,
) -> u32 {
    let Some(n) = neighbour else {
        return INTRA_PLANAR;
    };
    if !available_x {
        return INTRA_PLANAR;
    }
    if n.pred_mode != Some(CuPredMode::Intra) {
        return INTRA_PLANAR;
    }
    if n.mip {
        return INTRA_PLANAR;
    }
    if side_b && crosses_ctb_row {
        return INTRA_PLANAR;
    }
    n.intra_pred_mode_y
}

/// Build the 5-entry `candModeList[]` per §8.4.2. Spec equations 210 –
/// 240, covering every branch of the A == B / one-above-DC / neither-
/// above-DC decision tree.
pub fn build_mpm_cand_list(cand_a: u32, cand_b: u32) -> [u32; 5] {
    let mut list = [INTRA_PLANAR; 5];
    if cand_b == cand_a && cand_a > INTRA_DC {
        // eqs 210–214.
        list[0] = cand_a;
        list[1] = 2 + ((cand_a + 61) % 64);
        list[2] = 2 + ((cand_a.wrapping_sub(1)) % 64);
        list[3] = 2 + ((cand_a + 60) % 64);
        list[4] = 2 + (cand_a % 64);
        return list;
    }
    if cand_a != cand_b && (cand_a > INTRA_DC || cand_b > INTRA_DC) {
        let min_ab = cand_a.min(cand_b);
        let max_ab = cand_a.max(cand_b);
        if cand_a > INTRA_DC && cand_b > INTRA_DC {
            // Both > DC (eqs 217 – 230).
            list[0] = cand_a;
            list[1] = cand_b;
            let diff = max_ab - min_ab;
            if diff == 1 {
                list[2] = 2 + ((min_ab + 61) % 64);
                list[3] = 2 + ((max_ab - 1) % 64);
                list[4] = 2 + ((min_ab + 60) % 64);
            } else if diff >= 62 {
                list[2] = 2 + ((min_ab.wrapping_sub(1)) % 64);
                list[3] = 2 + ((max_ab + 61) % 64);
                list[4] = 2 + (min_ab % 64);
            } else if diff == 2 {
                list[2] = 2 + ((min_ab - 1) % 64);
                list[3] = 2 + ((min_ab + 61) % 64);
                list[4] = 2 + ((max_ab - 1) % 64);
            } else {
                list[2] = 2 + ((min_ab + 61) % 64);
                list[3] = 2 + ((min_ab - 1) % 64);
                list[4] = 2 + ((max_ab + 61) % 64);
            }
        } else {
            // Only one > DC (eqs 231 – 235).
            list[0] = max_ab;
            list[1] = 2 + ((max_ab + 61) % 64);
            list[2] = 2 + ((max_ab - 1) % 64);
            list[3] = 2 + ((max_ab + 60) % 64);
            list[4] = 2 + (max_ab % 64);
        }
        return list;
    }
    // Neither > DC (eqs 236 – 240).
    list[0] = INTRA_DC;
    list[1] = INTRA_ANGULAR50;
    list[2] = INTRA_ANGULAR18;
    list[3] = INTRA_ANGULAR46;
    list[4] = INTRA_ANGULAR54;
    list
}

/// §8.4.2 final-step `IntraPredModeY` derivation.
///
/// * `not_planar_flag == 0` → returns `INTRA_PLANAR`.
/// * `bdpcm == true` → returns `INTRA_ANGULAR50` for vertical direction,
///   `INTRA_ANGULAR18` for horizontal.
/// * MPM matched (`mpm_flag == true`): `candModeList[mpm_idx]`.
/// * MPM remainder path: incremented + offset-skipped value.
pub fn derive_intra_pred_mode_y(
    not_planar_flag: bool,
    bdpcm: bool,
    bdpcm_vertical: bool,
    mpm_flag: bool,
    mpm_idx: u32,
    mpm_remainder: u32,
    cand_list: &[u32; 5],
) -> u32 {
    if !not_planar_flag {
        return INTRA_PLANAR;
    }
    if bdpcm {
        return if bdpcm_vertical {
            INTRA_ANGULAR50
        } else {
            INTRA_ANGULAR18
        };
    }
    if mpm_flag {
        // Spec step 4.a: pick candModeList[mpm_idx].
        return cand_list[(mpm_idx as usize).min(4)];
    }
    // Step 4.b: sort candModeList ascending, then add 1, then skip any
    // candidate <= current to produce the final mode outside the MPM
    // set.
    let mut sorted = *cand_list;
    sorted.sort_unstable();
    let mut mode = mpm_remainder + 1;
    for &c in sorted.iter() {
        if mode >= c {
            mode += 1;
        }
    }
    mode
}

/// §8.4.3 / Table 20 chroma intra-mode derivation for `cclm_mode_flag == 0`.
///
/// Table 20 (lower half) maps `intra_chroma_pred_mode ∈ 0..=4` and a
/// representative `lumaIntraPredMode` to the final `IntraPredModeC`.
/// Entries in the table where the luma mode equals 0 / 50 / 18 / 1
/// re-target to a dedicated "alt" mode; the remainder passes the luma
/// mode through untouched.
///
/// Handles the common SINGLE_TREE + non-CCLM + non-BDPCM +
/// `cu_act_enabled_flag == 0` path used in tests.
pub fn derive_intra_pred_mode_c(intra_chroma_pred_mode: u32, luma_intra_pred_mode: u32) -> u32 {
    // Bottom half of Table 20 (cclm_mode_flag == 0).
    match intra_chroma_pred_mode {
        0 => match luma_intra_pred_mode {
            INTRA_PLANAR => INTRA_ANGULAR66,
            _ => INTRA_PLANAR,
        },
        1 => match luma_intra_pred_mode {
            INTRA_ANGULAR50 => INTRA_ANGULAR66,
            _ => INTRA_ANGULAR50,
        },
        2 => match luma_intra_pred_mode {
            INTRA_ANGULAR18 => INTRA_ANGULAR66,
            _ => INTRA_ANGULAR18,
        },
        3 => match luma_intra_pred_mode {
            INTRA_DC => INTRA_ANGULAR66,
            _ => INTRA_DC,
        },
        4 => luma_intra_pred_mode, // DM_CHROMA — direct luma inherit.
        _ => INTRA_PLANAR,
    }
}

/// INTRA_ANGULAR66 (top-right diagonal) — Table 20's "alt" direct mode.
pub const INTRA_ANGULAR66: u32 = 66;

/// §8.4.3 Table 21 — the 4:2:2 mapping from the Table 20 chroma intra
/// prediction mode X to mode Y (`sps_chroma_format_idc == 2`): the
/// angular modes are re-targeted for the horizontally-halved chroma
/// geometry; PLANAR / DC and the CCLM modes (≥ 81) pass through.
pub fn map_chroma_mode_422(mode_x: u32) -> u32 {
    const TABLE_21: [u8; 67] = [
        0, 1, 61, 62, 63, 64, 65, 66, 2, 3, 5, 6, 8, 10, 12, 13, 14, 16, // 0..=17
        18, 20, 22, 23, 24, 26, 28, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, // 18..=35
        41, 42, 43, 43, 44, 44, 45, 45, 46, 47, 48, 48, 49, 49, 50, 51, 51, 52, // 36..=53
        52, 53, 54, 55, 55, 56, 56, 57, 57, 58, 59, 59, 60, // 54..=66
    ];
    match TABLE_21.get(mode_x as usize) {
        Some(&y) => u32::from(y),
        None => mode_x,
    }
}

/// Neighbourhood snapshot passed into [`LeafCuReader`] per CU.
#[derive(Clone, Copy, Debug, Default)]
pub struct CuNeighbourhood {
    pub left_available: bool,
    pub above_available: bool,
    pub left: Option<IntraNeighbour>,
    pub above: Option<IntraNeighbour>,
    /// §8.4.2 candidate-A neighbour — sampled at `(xCb − 1,
    /// yCb + cbHeight − 1)` (the ctxInc neighbours above use the
    /// §9.3.4.2.2 `(x0 − 1, y0)` cell instead; the two positions
    /// differ for any CU taller than 4).
    pub mpm_left: Option<IntraNeighbour>,
    /// §8.4.2 candidate-B neighbour — sampled at `(xCb + cbWidth − 1,
    /// yCb − 1)`.
    pub mpm_above: Option<IntraNeighbour>,
    /// §6.4.4 availability of the candidate-A position.
    pub mpm_left_available: bool,
    /// §6.4.4 availability of the candidate-B position.
    pub mpm_above_available: bool,
    /// `CuSkipFlag[xNbL][yNbL]` — used by §9.3.4.2.2 cu_skip_flag
    /// context derivation.
    pub left_cu_skip: bool,
    /// `CuSkipFlag[xNbA][yNbA]`.
    pub above_cu_skip: bool,
    /// Round-149 — `MergeSubblockFlag[xNbL][yNbL]` per §9.3.4.2.2 /
    /// Table 133 merge-side row. Folded with `left_inter_affine` into
    /// the ctxInc input for `Self::read_merge_subblock_flag` (the
    /// §7.3.11.7 wire-up). Spec semantics: the per-CB merge-side
    /// neighbour flag — `true` only when the neighbouring CB was itself
    /// decoded with `merge_subblock_flag == 1`.
    pub left_merge_subblock: bool,
    /// Round-149 — `MergeSubblockFlag[xNbA][yNbA]` (above neighbour
    /// mirror of [`Self::left_merge_subblock`]).
    pub above_merge_subblock: bool,
    /// Round-149 — `InterAffineFlag[xNbL][yNbL]` per §9.3.4.2.2 /
    /// Table 133. The encoder-side affine inter (non-merge) path is
    /// not yet parsed by the CTU walker, so for round-149 this stays
    /// `false` for every neighbour; the field is plumbed now so the
    /// §7.3.11.7 wire-up no longer hard-codes the `(false, false)`
    /// default and the eventual affine-inter walker has a one-line
    /// drop-in point.
    pub left_inter_affine: bool,
    /// Round-149 — `InterAffineFlag[xNbA][yNbA]` (above neighbour
    /// mirror of [`Self::left_inter_affine`]).
    pub above_inter_affine: bool,
    /// Round-406 — `CuPredMode[chType][xNbL][yNbL] == MODE_IBC` per
    /// §9.3.4.2.2 / Table 133; drives the `pred_mode_ibc_flag`
    /// ctxInc ([`crate::ctx::ctx_inc_pred_mode_ibc_flag`]).
    pub left_ibc: bool,
    /// Round-406 — `CuPredMode[chType][xNbA][yNbA] == MODE_IBC`
    /// (above mirror of [`Self::left_ibc`]).
    pub above_ibc: bool,
    /// Round-409 — `CuPredMode[chType][xNbL][yNbL] == MODE_INTRA` per
    /// §9.3.4.2.2 eq. 1552 / Table 133; drives the `pred_mode_flag`
    /// ctxInc ([`crate::ctx::ctx_inc_pred_mode_flag`]) on P/B slices.
    /// Sampled from the same parse-time mode grid as the IBC cond.
    pub left_intra: bool,
    /// Round-409 — `CuPredMode[chType][xNbA][yNbA] == MODE_INTRA`
    /// (above mirror of [`Self::left_intra`]).
    pub above_intra: bool,
}

/// Leaf-CU syntax reader. Stateless w.r.t. the spec (each call to
/// [`Self::decode`] consumes the full `coding_unit()` bin stream); the
/// caller feeds CABAC state + CU geometry + SPS tool flags.
pub struct LeafCuReader<'a, 'b> {
    dec: &'a mut ArithDecoder<'b>,
    ctxs: &'a mut LeafCuCtxs,
    tools: CuToolFlags,
    /// §7.3.11.4 `treeType` for the CU being parsed. `SingleTree` for
    /// the classic walk; the dual-tree I-slice CTU walk (§7.3.11.2)
    /// parses each implicit-QT node's luma tree with `DualTreeLuma`
    /// (no chroma syntax) and its chroma tree with `DualTreeChroma`
    /// (chroma-only syntax via [`Self::decode_dual_chroma`]).
    tree: TreeType,
    /// r443 — §7.3.11.4 `modeType` for the CU being parsed
    /// (0 = MODE_TYPE_ALL, 1 = MODE_TYPE_INTRA, 2 = MODE_TYPE_INTER).
    /// Drives the §7.3.11.5 prologue presence conditions and the
    /// §7.4.12.5 inferences inside a local dual tree / inter-only
    /// subtree.
    mode_type: u8,
    /// r431 — the slice's running §7.4.12.6 predictor palette. The
    /// §7.3.11.6 reuse loop reads it and the §8.4.5.3 maintenance
    /// (parse-order state — the NEXT palette CU's reuse loop needs it)
    /// mutates it. `None` when the caller has no palette state bound
    /// (a stream with `sps_palette_enabled_flag == 1` then refuses).
    palette_pred: Option<&'a mut crate::palette::PalettePredictor>,
}

impl<'a, 'b> LeafCuReader<'a, 'b> {
    pub fn new(
        dec: &'a mut ArithDecoder<'b>,
        ctxs: &'a mut LeafCuCtxs,
        tools: CuToolFlags,
    ) -> Self {
        Self {
            dec,
            ctxs,
            tools,
            tree: TreeType::SingleTree,
            mode_type: 0,
            palette_pred: None,
        }
    }

    /// §7.3.11.4 — select the component tree this reader parses.
    pub fn with_tree_type(mut self, tree: TreeType) -> Self {
        self.tree = tree;
        self
    }

    /// r443 — §7.3.11.4 `modeType` for this CU (see [`Self::tree`]'s
    /// local-dual-tree notes). Defaults to MODE_TYPE_ALL.
    pub fn with_mode_type(mut self, mode_type: u8) -> Self {
        self.mode_type = mode_type;
        self
    }

    /// r431 — bind the slice's predictor palette (§7.4.12.6) so
    /// `pred_mode_plt_flag == 1` CUs can parse `palette_coding()`.
    pub fn with_palette_predictor(
        mut self,
        pred: &'a mut crate::palette::PalettePredictor,
    ) -> Self {
        self.palette_pred = Some(pred);
        self
    }

    /// Decode the `coding_unit()` body for a leaf CU (any slice type,
    /// single-tree or DUAL_TREE_LUMA pipeline).
    /// `info.x0 / y0 / cb_width / cb_height`
    /// must be populated by the caller; every other field is written
    /// by this method. The residual-level storage (per-plane
    /// coefficient arrays) is filled into `residual` when any CBF
    /// fires; it stays empty when the CU carries no coded residual
    /// (e.g. all CBFs 0 on a zero-stream test fixture).
    pub fn decode(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        neigh: &CuNeighbourhood,
    ) -> Result<()> {
        info.pred_mode = CuPredMode::Intra; // I-slice default (§7.4.12.2).

        // ---- P/B-slice path (§7.3.11.5 inter-slice prologue) ------------
        if self.tools.slice_is_inter {
            return self.decode_inter(info, residual, neigh);
        }

        // ---- Round-406 I-slice IBC prologue (§7.3.11.5) -----------------
        //
        // With `sps_ibc_enabled_flag` an I-slice CU opens with
        // `cu_skip_flag` (gated on cbWidth/cbHeight <= 64) and, when
        // not skipped, `pred_mode_ibc_flag`. A skip CU in an I slice
        // is IBC by the §7.4.12.5 inference; a 128-wide/-tall CU
        // infers `pred_mode_ibc_flag = 0` (no bin) and falls through
        // to the intra cascade.
        if self.tools.ibc {
            // r409 — the prologue applies to SINGLE_TREE and
            // DUAL_TREE_LUMA alike (§7.3.11.5 gates every element on
            // `treeType != DUAL_TREE_CHROMA`; the chroma tree parses
            // through [`Self::decode_dual_chroma`], never here). An
            // IBC CU on the DUAL_TREE_LUMA walk predicts luma only —
            // §8.6.3 runs with cIdx 0 alone.
            let size_gate = info.cb_width <= 64 && info.cb_height <= 64;
            let init_type_offset = (self.ctxs.init_type as usize) * 3;
            let cu_skip = if size_gate {
                let inc = ctx_inc_cu_skip_flag(
                    neigh.left_available,
                    neigh.above_available,
                    neigh.left_cu_skip,
                    neigh.above_cu_skip,
                ) as usize;
                let n = self.ctxs.cu_skip_flag.len() - 1;
                self.dec
                    .decode_decision(&mut self.ctxs.cu_skip_flag[(init_type_offset + inc).min(n)])?
                    == 1
            } else {
                false
            };
            info.inter.cu_skip_flag = cu_skip;
            let mode_ibc = if cu_skip {
                // §7.4.12.5 — a skip CU in an I slice is MODE_IBC.
                true
            } else if size_gate {
                let inc = ctx_inc_pred_mode_ibc_flag(
                    neigh.left_available,
                    neigh.above_available,
                    neigh.left_ibc,
                    neigh.above_ibc,
                ) as usize;
                let n = self.ctxs.pred_mode_ibc_flag.len() - 1;
                self.dec.decode_decision(
                    &mut self.ctxs.pred_mode_ibc_flag[(init_type_offset + inc).min(n)],
                )? == 1
            } else {
                false
            };
            if mode_ibc {
                return self.decode_ibc_tail(info, residual, cu_skip);
            }
        }

        self.decode_intra_body(info, residual, neigh)
    }

    /// §7.3.11.5 — the MODE_INTRA branch of `coding_unit()`: the
    /// palette / ACT gates, the intra luma mode cascade (BDPCM → MIP →
    /// MRL → ISP → MPM), the §8.4.2 / §8.4.3 mode derivations, and the
    /// intra `transform_unit()` reads. Shared between the I-slice path
    /// and a P/B-slice CU whose `pred_mode_flag` (or its §7.4.12.5
    /// inference) resolved to MODE_INTRA — the intra branch of the
    /// syntax table carries no slice-type condition.
    fn decode_intra_body(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        neigh: &CuNeighbourhood,
    ) -> Result<()> {
        info.pred_mode = CuPredMode::Intra;

        // r431 — §7.3.11.5 `pred_mode_plt_flag` gate: CuPredMode ==
        // MODE_INTRA (this body), sps_palette_enabled_flag, cbWidth /
        // cbHeight <= 64, cu_skip_flag == 0 (skip never reaches the
        // intra body), modeType != MODE_TYPE_INTER (this walker has no
        // local dual trees → MODE_TYPE_ALL), and cbWidth * cbHeight >
        // 16 for the non-chroma trees. Table 131 ctxInc 0; Table 67
        // init values via `PaletteCtxs`.
        if self.tools.palette
            && info.cb_width <= 64
            && info.cb_height <= 64
            && info.cb_width * info.cb_height > 16
        {
            let idx =
                (self.ctxs.init_type as usize).min(self.ctxs.palette.pred_mode_plt_flag.len() - 1);
            let plt = self
                .dec
                .decode_decision(&mut self.ctxs.palette.pred_mode_plt_flag[idx])?
                == 1;
            if plt {
                return self.decode_palette_cu(info, residual);
            }
        }

        info.cu_act_enabled_flag = self.read_act_flag()?;

        // intra_bdpcm_luma_flag gate: spec condition is
        // "cbWidth <= MaxTsSize && cbHeight <= MaxTsSize".
        let bdpcm_gate = self.tools.bdpcm
            && info.cb_width <= self.tools.max_ts_size
            && info.cb_height <= self.tools.max_ts_size;
        if bdpcm_gate {
            // Table 132 — ctxInc 0; Table 69 init values plumbed via
            // SyntaxCtx::IntraBdpcmLumaFlag.
            let inc = self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_luma_flag() as usize;
            let n = self.ctxs.intra_bdpcm_luma_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_bdpcm_luma_flag[inc.min(n)])?;
            info.intra_bdpcm_luma = bit == 1;
            if info.intra_bdpcm_luma {
                // intra_bdpcm_luma_dir_flag — Table 70.
                let inc =
                    self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_luma_dir_flag() as usize;
                let n = self.ctxs.intra_bdpcm_luma_dir_flag.len() - 1;
                let bit = self
                    .dec
                    .decode_decision(&mut self.ctxs.intra_bdpcm_luma_dir_flag[inc.min(n)])?;
                info.intra_bdpcm_luma_dir = bit == 1;
                // §8.4.2 / §8.4.3: BdpcmDir == 0 → ANGULAR18 (horizontal),
                // BdpcmDir == 1 → ANGULAR50 (vertical). Chroma is derived
                // independently if intra_bdpcm_chroma_flag fires later;
                // otherwise the §8.4.3 mapping below uses this luma mode.
                info.intra_pred_mode_y = if info.intra_bdpcm_luma_dir {
                    INTRA_ANGULAR50
                } else {
                    INTRA_ANGULAR18
                };
                // r440 conformance fix: fall through to the chroma
                // derivation + `transform_unit()` reads below — a
                // BDPCM CU still carries its full TU (the early
                // return here skipped every CBF / residual bin).
                if self.tree != TreeType::DualTreeLuma {
                    self.derive_chroma(info);
                }
                self.decode_transform_unit(info, residual)?;
                return Ok(());
            }
        }

        // intra_mip_flag.
        if self.tools.mip {
            let inc = ctx_inc_intra_mip_flag(
                info.cb_width,
                info.cb_height,
                neigh.left_available,
                neigh.above_available,
                neigh.left.map(|n| n.mip).unwrap_or(false),
                neigh.above.map(|n| n.mip).unwrap_or(false),
            ) as usize;
            let inc = self.ctxs.init_type as usize * 4 + inc;
            let n = self.ctxs.intra_mip_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_mip_flag[inc.min(n)])?;
            info.intra_mip_flag = bit == 1;
        }

        if info.intra_mip_flag {
            // intra_mip_transposed_flag — bypass (Table 132).
            info.intra_mip_transposed_flag = self.dec.decode_bypass()? == 1;
            // intra_mip_mode — TB with size-dependent cMax.
            let c_max = Self::mip_mode_cmax(info.cb_width, info.cb_height);
            info.intra_mip_mode = decode_tb(self.dec, c_max)?;
            // MIP has its own mode namespace — we still store 0 for
            // intra_pred_mode_y so callers know to branch on the flag.
            info.intra_pred_mode_y = 0;
            // r440 conformance fix: a MIP CU still carries its full
            // §7.3.11.10 `transform_unit()` — the early return here
            // skipped every CBF / residual bin, desynchronising CABAC
            // on any MIP CU with coded residual.
            if self.tree != TreeType::DualTreeLuma {
                self.derive_chroma(info);
            }
            self.decode_transform_unit(info, residual)?;
            return Ok(());
        }

        // intra_luma_ref_idx — only when MRL is enabled and y0 % CtbSizeY > 0.
        // TR(cMax=2, cRice=0) is a context-coded truncated-unary up to 2
        // bins. Each bin gets its own ctxInc per
        // [`ctx_inc_intra_luma_ref_idx`].
        if self.tools.mrl && !info.y0.is_multiple_of(self.tools.ctb_size_y) {
            let off = self.ctxs.init_type as usize * 2;
            let ctxs = &mut self.ctxs.intra_luma_ref_idx;
            let n = ctxs.len() - 1;
            let mut val = 0u32;
            for bin_idx in 0..2u32 {
                let inc = off + ctx_inc_intra_luma_ref_idx(bin_idx) as usize;
                let bit = self.dec.decode_decision(&mut ctxs[inc.min(n)])?;
                if bit == 0 {
                    break;
                }
                val += 1;
            }
            info.intra_luma_ref_idx = val;
        }

        // intra_subpartitions_mode_flag — ISP gated by:
        //   sps_isp_enabled_flag && intra_luma_ref_idx == 0 &&
        //   cbWidth <= MaxTbSizeY && cbHeight <= MaxTbSizeY &&
        //   (cbWidth * cbHeight) > (MinTbSizeY * MinTbSizeY).
        let isp_gate = self.tools.isp
            && !info.cu_act_enabled_flag
            && info.intra_luma_ref_idx == 0
            && info.cb_width <= self.tools.max_tb_size_y
            && info.cb_height <= self.tools.max_tb_size_y
            && info.cb_width * info.cb_height > self.tools.min_tb_size_y * self.tools.min_tb_size_y;
        let mut isp_mode_flag = false;
        if isp_gate {
            let inc =
                self.ctxs.init_type as usize + ctx_inc_intra_subpartitions_mode_flag() as usize;
            let n = self.ctxs.intra_subpartitions_mode_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_subpartitions_mode_flag[inc.min(n)])?;
            isp_mode_flag = bit == 1;
        }
        if isp_mode_flag {
            let inc =
                self.ctxs.init_type as usize + ctx_inc_intra_subpartitions_split_flag() as usize;
            let n = self.ctxs.intra_subpartitions_split_flag.len() - 1;
            let split_bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_subpartitions_split_flag[inc.min(n)])?;
            info.isp_split = if split_bit == 1 {
                IspSplitType::VerSplit
            } else {
                IspSplitType::HorSplit
            };
        } else {
            info.isp_split = IspSplitType::NoSplit;
        }

        // intra_luma_mpm_flag — only present when intra_luma_ref_idx == 0.
        if info.intra_luma_ref_idx == 0 {
            let inc = self.ctxs.init_type as usize + ctx_inc_intra_luma_mpm_flag() as usize;
            let n = self.ctxs.intra_luma_mpm_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_luma_mpm_flag[inc.min(n)])?;
            info.intra_luma_mpm_flag = bit == 1;
        } else {
            // MRL index > 0 implies the MPM is used (not_planar and mpm_idx).
            info.intra_luma_mpm_flag = true;
        }

        if info.intra_luma_mpm_flag {
            if info.intra_luma_ref_idx == 0 {
                // intra_luma_not_planar_flag.
                let inc = self.ctxs.init_type as usize * 2
                    + ctx_inc_intra_luma_not_planar_flag(isp_mode_flag) as usize;
                let n = self.ctxs.intra_luma_not_planar_flag.len() - 1;
                let bit = self
                    .dec
                    .decode_decision(&mut self.ctxs.intra_luma_not_planar_flag[inc.min(n)])?;
                info.intra_luma_not_planar_flag = bit == 1;
            } else {
                info.intra_luma_not_planar_flag = true;
            }
            if info.intra_luma_not_planar_flag {
                // intra_luma_mpm_idx — bypass TR(cMax=4).
                info.intra_luma_mpm_idx = decode_tr_bypass(self.dec, 4, 0)?;
            }
        } else {
            // intra_luma_mpm_remainder — bypass TB(cMax=60).
            info.intra_luma_mpm_remainder = decode_tb_bypass(self.dec, 60)?;
        }

        // Derive luma mode per §8.4.2.
        let crosses_ctb = {
            let ctb_row = (info.y0 / self.tools.ctb_size_y) * self.tools.ctb_size_y;
            info.y0 == ctb_row
        };
        let cand_a = cand_intra_mode_for_side(
            neigh.mpm_left_available,
            neigh.mpm_left,
            /*side_b=*/ false,
            /*crosses_ctb_row=*/ false,
        );
        let cand_b = cand_intra_mode_for_side(
            neigh.mpm_above_available,
            neigh.mpm_above,
            /*side_b=*/ true,
            crosses_ctb,
        );
        let cand_list = build_mpm_cand_list(cand_a, cand_b);
        info.intra_pred_mode_y = derive_intra_pred_mode_y(
            info.intra_luma_not_planar_flag,
            info.intra_bdpcm_luma,
            info.intra_bdpcm_luma_dir,
            info.intra_luma_mpm_flag,
            info.intra_luma_mpm_idx,
            info.intra_luma_mpm_remainder,
            &cand_list,
        );

        // Chroma — skip for monochrome (and for the DUAL_TREE_LUMA
        // walk, where the chroma syntax lives in the sibling chroma
        // coding tree per §7.3.11.5).
        if self.tree != TreeType::DualTreeLuma {
            self.derive_chroma(info);
        }

        // --- transform_unit() reads (§7.3.11.10) ---
        self.decode_transform_unit(info, residual)?;

        Ok(())
    }

    /// §7.3.11.5 — decode the `coding_unit()` body for a
    /// **DUAL_TREE_CHROMA** leaf CU on a dual-tree I-slice.
    ///
    /// Only the chroma-side syntax is present on this tree
    /// (`treeType == SINGLE_TREE || treeType == DUAL_TREE_CHROMA`
    /// guards every chroma element, and the luma branch is gated on
    /// `treeType == SINGLE_TREE || treeType == DUAL_TREE_LUMA`):
    ///
    /// * `intra_bdpcm_chroma_flag` / `intra_bdpcm_chroma_dir_flag`
    ///   (gated on the chroma dims vs `MaxTsSize` +
    ///   `sps_bdpcm_enabled_flag`),
    /// * otherwise `cclm_mode_flag` (only when the §8.4.4
    ///   `CclmEnabled` derivation holds — the caller passes it in) and
    ///   either `cclm_mode_idx` (TR `cMax = 2`, bin 0 ctx-coded per
    ///   Table 132, bin 1 bypass; Table 20 maps idx 0 / 1 / 2 to
    ///   INTRA_LT_CCLM / INTRA_L_CCLM / INTRA_T_CCLM = 81 / 82 / 83)
    ///   or `intra_chroma_pred_mode` (Table 130), folded through the
    ///   §8.4.3 Table 20 derivation against `luma_intra_pred_mode` —
    ///   the collocated luma mode sampled at
    ///   `(xCb + cbWidth / 2, yCb + cbHeight / 2)` from the luma tree
    ///   that parsed *before* this chroma tree (the caller samples its
    ///   per-picture IntraPredModeY store; a MIP collocated luma reads
    ///   as INTRA_PLANAR per §8.4.3),
    /// * the chroma-only `transform_unit()` — `tu_cb_coded_flag` /
    ///   `tu_cr_coded_flag`, the QP-delta / chroma-QP-offset reads,
    ///   and the per-component chroma residuals at
    ///   `(cbWidth / SubWidthC) × (cbHeight / SubHeightC)`.
    ///
    /// The chroma-tree `lfnst_idx` (with its `/ SubWidthC` size
    /// scaling and `treeType != SINGLE_TREE` ctxInc) is parsed after
    /// the residuals; `mts_idx` is never present on this tree.
    /// r431 — the `pred_mode_plt_flag == 1` arm of §7.3.11.5: parse
    /// `palette_coding()` (§7.3.11.6) against the slice's running
    /// predictor palette, run the §8.4.5.3 predictor maintenance in
    /// parse order (the NEXT palette CU's reuse loop reads the updated
    /// state), and record the payload on `residual.palette` for the
    /// reconstruction pass.
    fn decode_palette_cu(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
    ) -> Result<()> {
        info.pred_mode = CuPredMode::Plt;
        // §8.4.3 / §8.7.4 — a later CU reading this CU's collocated
        // luma mode (chroma DM, LFNST predModeIntra) resolves MODE_PLT
        // to INTRA_DC; the §8.4.2 MPM candidates gate on `CuPredMode
        // != MODE_INTRA` first (→ PLANAR), so the grid value never
        // reaches them.
        info.intra_pred_mode_y = INTRA_DC;
        info.intra_pred_mode_c = INTRA_DC;
        let Some(pred) = self.palette_pred.as_deref_mut() else {
            return Err(Error::unsupported(
                "h266 leaf CU: palette CU parsed without a bound predictor palette",
            ));
        };
        let (bw, bh) = if self.tree == TreeType::DualTreeChroma {
            // §7.3.11.5 — palette_coding( x0, y0, cbWidth / SubWidthC,
            // cbHeight / SubHeightC, treeType ).
            let (sw, sh) = match self.tools.chroma_format_idc {
                2 => (2, 1),
                3 => (1, 1),
                _ => (2, 2),
            };
            (info.cb_width / sw, info.cb_height / sh)
        } else {
            (info.cb_width, info.cb_height)
        };
        let p = crate::palette::PaletteParams {
            tree: self.tree,
            chroma_format_idc: self.tools.chroma_format_idc,
            bit_depth: self.tools.bit_depth.max(8),
            bw,
            bh,
            // Eq. 184.
            local_dual_tree: self.tree != TreeType::SingleTree
                && (self.tools.slice_is_inter || !self.tools.qtbtt_dual_tree_intra),
            cu_qp_delta_enabled: self.tools.cu_qp_delta_enabled,
            cu_qp_delta_already_coded: self.tools.cu_qp_delta_already_coded,
            cu_chroma_qp_offset_enabled: self.tools.cu_chroma_qp_offset_enabled,
            cu_chroma_qp_offset_already_coded: self.tools.cu_chroma_qp_offset_already_coded,
            chroma_qp_offset_list_len_minus1: self.tools.chroma_qp_offset_list_len_minus1,
        };
        let cu = crate::palette::read_palette_coding(
            self.dec,
            &mut self.ctxs.palette,
            &mut self.ctxs.residual,
            pred,
            &p,
        )?;
        // Fold the in-CU QP side elements into the same `info` fields
        // the transform path uses, so the walker's quantization-group
        // state machine applies unchanged. When nothing was read the
        // seeded QG inheritance in `info.cu_qp_delta_val` stands.
        if cu.cu_qp_delta_read {
            info.cu_qp_delta_val = cu.cu_qp_delta_val;
            info.cu_qp_delta_read = true;
        }
        if cu.cu_chroma_qp_offset_read {
            info.cu_chroma_qp_offset_flag = cu.cu_chroma_qp_offset_flag;
            info.cu_chroma_qp_offset_idx = cu.cu_chroma_qp_offset_idx;
            info.cu_chroma_qp_offset_read = true;
        }
        // §8.4.5.3 predictor maintenance (eq. 450 / 451) — the eq. 451
        // mirror is gated on the picture actually walking separate
        // luma / chroma trees.
        crate::palette::update_predictor(
            pred,
            &cu,
            &p,
            !self.tools.slice_is_inter && self.tools.qtbtt_dual_tree_intra,
        );
        residual.palette = Some(crate::palette::PaletteCuInfo { params: p, cu });
        Ok(())
    }

    pub fn decode_dual_chroma(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        luma_intra_pred_mode: u32,
        cclm_enabled: bool,
    ) -> Result<()> {
        info.pred_mode = CuPredMode::Intra; // I-slice (§7.4.12.2).
        // sps_ibc_enabled_flag needs no gate here: §7.3.11.5 keys the
        // whole cu_skip / pred_mode_ibc prologue on `treeType !=
        // DUAL_TREE_CHROMA`, and §7.4.12.5 infers `pred_mode_ibc_flag
        // = 0` for a DUAL_TREE_CHROMA CU — the chroma tree is always
        // intra (r409; the pre-r409 reader refused the whole slice).
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            1 => (2u32, 2u32),
            2 => (2, 1),
            3 => (1, 1),
            _ => {
                return Err(Error::invalid(
                    "h266 leaf CU (dual-tree chroma): chroma tree on a monochrome SPS",
                ));
            }
        };

        // r431 — §7.3.11.5 `pred_mode_plt_flag` on the chroma tree:
        // the area gate reads `cbWidth * cbHeight > 16 * SubWidthC *
        // SubHeightC` (luma units), and the `(modeType !=
        // MODE_TYPE_INTRA || treeType != DUAL_TREE_CHROMA)` arm passes
        // because this walker's full dual-tree walk runs with
        // MODE_TYPE_ALL (no local dual trees).
        if self.tools.palette
            && info.cb_width <= 64
            && info.cb_height <= 64
            && info.cb_width * info.cb_height > 16 * sub_w * sub_h
        {
            let idx =
                (self.ctxs.init_type as usize).min(self.ctxs.palette.pred_mode_plt_flag.len() - 1);
            let plt = self
                .dec
                .decode_decision(&mut self.ctxs.palette.pred_mode_plt_flag[idx])?
                == 1;
            if plt {
                return self.decode_palette_cu(info, residual);
            }
        }

        // intra_bdpcm_chroma_flag — §7.3.11.5 gate:
        // cbWidth / SubWidthC <= MaxTsSize && cbHeight / SubHeightC <=
        // MaxTsSize && sps_bdpcm_enabled_flag (ACT is single-tree-only).
        let bdpcm_chroma_gate = self.tools.bdpcm
            && info.cb_width / sub_w <= self.tools.max_ts_size
            && info.cb_height / sub_h <= self.tools.max_ts_size;
        if bdpcm_chroma_gate {
            let inc = self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_chroma_flag() as usize;
            let n = self.ctxs.intra_bdpcm_chroma_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_bdpcm_chroma_flag[inc.min(n)])?;
            info.intra_bdpcm_chroma = bit == 1;
            if info.intra_bdpcm_chroma {
                let inc =
                    self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_chroma_dir_flag() as usize;
                let n = self.ctxs.intra_bdpcm_chroma_dir_flag.len() - 1;
                let bit = self
                    .dec
                    .decode_decision(&mut self.ctxs.intra_bdpcm_chroma_dir_flag[inc.min(n)])?;
                info.intra_bdpcm_chroma_dir = bit == 1;
                // §8.4.3 — BdpcmDir[..][1] ? ANGULAR50 : ANGULAR18.
                info.intra_pred_mode_c = if info.intra_bdpcm_chroma_dir {
                    INTRA_ANGULAR50
                } else {
                    INTRA_ANGULAR18
                };
            }
        }
        if !info.intra_bdpcm_chroma {
            // cclm_mode_flag — present only when CclmEnabled (§8.4.4);
            // inferred 0 otherwise.
            let cclm_flag = if cclm_enabled {
                let idx = (self.ctxs.init_type as usize).min(self.ctxs.cclm_mode_flag.len() - 1);
                self.dec
                    .decode_decision(&mut self.ctxs.cclm_mode_flag[idx])?
                    == 1
            } else {
                false
            };
            if cclm_flag {
                // cclm_mode_idx — TR(cMax = 2, cRice = 0): bin 0 is
                // ctx-coded (ctxInc 0), bin 1 bypass (Table 132).
                let idx = (self.ctxs.init_type as usize).min(self.ctxs.cclm_mode_idx.len() - 1);
                let bin0 = self
                    .dec
                    .decode_decision(&mut self.ctxs.cclm_mode_idx[idx])?;
                let cclm_idx = if bin0 == 0 {
                    0
                } else {
                    let bin1 = self.dec.decode_bypass()?;
                    if bin1 == 0 { 1 } else { 2 }
                };
                // Table 20 (cclm_mode_flag == 1): 81 + cclm_mode_idx.
                info.intra_pred_mode_c = INTRA_LT_CCLM + cclm_idx;
            } else {
                let icp = self.read_intra_chroma_pred_mode()?;
                info.intra_chroma_pred_mode = icp;
                info.intra_pred_mode_c = derive_intra_pred_mode_c(icp, luma_intra_pred_mode);
                if self.tools.chroma_format_idc == 2 {
                    info.intra_pred_mode_c = map_chroma_mode_422(info.intra_pred_mode_c);
                }
            }
        }

        // ---- chroma-only transform_unit() (§7.3.11.10) ----
        let cb_w = info.cb_width as usize;
        let cb_h = info.cb_height as usize;
        info.tu_cb_coded_flag =
            read_tu_cb_coded_flag(self.dec, &mut self.ctxs.residual, info.intra_bdpcm_chroma)?;
        info.tu_cr_coded_flag = read_tu_cr_coded_flag(
            self.dec,
            &mut self.ctxs.residual,
            info.intra_bdpcm_chroma,
            info.tu_cb_coded_flag,
        )?;
        let chroma_cbf = info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        // r434 — §7.3.11.10: `cu_qp_delta_abs` is gated on
        // `treeType != DUAL_TREE_CHROMA`; the chroma tree never carries
        // the luma QP delta (the pre-r434 read here desynced every
        // dual-tree wire with `pps_cu_qp_delta_enabled_flag`).
        if self.tools.cu_chroma_qp_offset_enabled
            && !self.tools.cu_chroma_qp_offset_already_coded
            && chroma_cbf
        {
            let (flag, idx) = read_cu_chroma_qp_offset(
                self.dec,
                &mut self.ctxs.residual,
                self.tools.chroma_qp_offset_list_len_minus1,
            )?;
            info.cu_chroma_qp_offset_flag = flag;
            info.cu_chroma_qp_offset_idx = idx;
            info.cu_chroma_qp_offset_read = true;
        }
        // §7.3.11.10 — tu_joint_cbcr_residual_flag (dual-tree chroma
        // CUs are MODE_INTRA, so the presence condition reduces to any
        // chroma CBF). §7.4.12.11 then derives TuCResMode.
        if self.tools.joint_cbcr_enabled && chroma_cbf {
            info.tu_joint_cbcr_residual_flag = read_tu_joint_cbcr_residual_flag(
                self.dec,
                &mut self.ctxs.residual,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
            )?;
        }
        info.tu_c_res_mode = derive_tu_c_res_mode(
            info.tu_joint_cbcr_residual_flag,
            info.tu_cb_coded_flag,
            info.tu_cr_coded_flag,
        );
        let cw = cb_w / sub_w as usize;
        let ch = cb_h / sub_h as usize;
        // §7.3.11.5 — LfnstDcOnly / LfnstZeroOutSigCoeffFlag accumulate
        // across this CU's coded chroma TBs and gate the chroma-tree
        // lfnst_idx read below.
        let mut res_flags = crate::residual::TbResidualFlags::default();
        if cw >= 2 && ch >= 2 {
            for c_idx in [1u32, 2u32] {
                let coded = if c_idx == 1 {
                    info.tu_cb_coded_flag
                } else {
                    // §7.3.11.10 — the Cr block (transform_skip_flag +
                    // residual coding) is absent when the joint flag
                    // says Cb's coded TB carries both components.
                    info.tu_cr_coded_flag
                        && !(info.tu_cb_coded_flag && info.tu_joint_cbcr_residual_flag)
                };
                if !coded {
                    continue;
                }
                // §7.3.11.5 transform_skip_flag[xC][yC][cIdx] parse gate.
                let ts_present = self.tools.transform_skip_enabled
                    && !info.intra_bdpcm_chroma
                    && (cw as u32) <= self.tools.max_ts_size
                    && (ch as u32) <= self.tools.max_ts_size;
                let ts = if ts_present {
                    crate::residual::read_transform_skip_flag(
                        self.dec,
                        &mut self.ctxs.residual,
                        c_idx,
                    )?
                } else {
                    // §7.4.12.5 — an absent transform_skip_flag on a
                    // BDPCM TB is inferred 1 (r443 fix: the
                    // dual-tree-chroma path previously ran a
                    // BDPCM-chroma TB through regular
                    // residual_coding(), desyncing at the first such
                    // CU; the single-tree paths got this inference in
                    // r440).
                    info.intra_bdpcm_chroma
                };
                let levels = if ts && !self.tools.ts_residual_coding_disabled {
                    crate::residual::decode_ts_tb_coefficients_range(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        c_idx,
                        self.tools.ts_residual_coding_rice_idx,
                        info.intra_bdpcm_chroma,
                        self.tools.rc_opts.log2_transform_range,
                    )?
                } else {
                    let (levels, flags) = decode_tb_coefficients_opts(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        c_idx,
                        self.tools.rc_opts,
                    )?;
                    res_flags.merge(flags);
                    levels
                };
                if c_idx == 1 {
                    info.transform_skip_cb = ts;
                    residual.cb_levels = levels;
                } else {
                    info.transform_skip_cr = ts;
                    residual.cr_levels = levels;
                }
            }
        }
        // §7.3.11.5 — chroma-tree `lfnst_idx`. On DUAL_TREE_CHROMA the
        // size gates use `lfnstWidth = cbWidth / SubWidthC` /
        // `lfnstHeight = cbHeight / SubHeightC`; `lfnstNotTsFlag`
        // reduces to the chroma half of its derivation (the luma term is
        // TRUE for this treeType), and the MIP exception is TRUE. The
        // inner gate is the ISP_NO_SPLIT arm: `LfnstDcOnly == 0 &&
        // LfnstZeroOutSigCoeffFlag == 1`. Inferred 0 when absent. The
        // §8.7.4.1 eq. 180 `ApplyLfnstFlag[cIdx]` then applies the
        // inverse LFNST to BOTH chroma TBs at reconstruction.
        info.lfnst_idx = 0;
        let lfnst_w = info.cb_width / sub_w;
        let lfnst_h = info.cb_height / sub_h;
        let lfnst_not_ts = !info.intra_bdpcm_chroma
            && (!info.tu_cb_coded_flag || !info.transform_skip_cb)
            && (!info.tu_cr_coded_flag || !info.transform_skip_cr);
        let lfnst_gate = self.tools.lfnst_enabled
            && lfnst_w.min(lfnst_h) >= 4
            && info.cb_width.max(info.cb_height) <= self.tools.max_tb_size_y
            && lfnst_not_ts
            && !res_flags.lfnst_dc_only
            && res_flags.lfnst_zero_out_sig_coeff_flag;
        if lfnst_gate {
            // TR(cMax = 2): bin 0, then bin 1 only if bin 0 == 1;
            // ctxInc per §9.3.4.2.2 with `treeType != SINGLE_TREE`.
            let off = (self.ctxs.init_type as usize) * 3;
            let n = self.ctxs.lfnst_idx.len() - 1;
            let inc0 = crate::ctx::ctx_inc_lfnst_idx(0, /*tree_single=*/ false) as usize;
            let bin0 = self
                .dec
                .decode_decision(&mut self.ctxs.lfnst_idx[(off + inc0).min(n)])?;
            if bin0 == 1 {
                let inc1 = crate::ctx::ctx_inc_lfnst_idx(1, false) as usize;
                let bin1 = self
                    .dec
                    .decode_decision(&mut self.ctxs.lfnst_idx[(off + inc1).min(n)])?;
                info.lfnst_idx = if bin1 == 1 { 2 } else { 1 };
            }
        }
        // Chroma-tree mts_idx is never present (§7.3.11.5 gates it on
        // `treeType != DUAL_TREE_CHROMA`).
        Ok(())
    }

    /// Round-21 P/B-slice inter-CU parser. Reads `cu_skip_flag` →
    /// `general_merge_flag` → `merge_data()` (regular-merge subset
    /// only) per §7.3.11.5 + §7.3.11.7. Non-merge inter CUs (which
    /// would carry `mvd_coding()` and friends) surface
    /// `Error::Unsupported` so callers see exactly which construct is
    /// pending — the round-21 decoder pipeline only handles the all-
    /// merge / all-skip case.
    /// §7.3.11.5 MODE_IBC tail — the CU has been established as
    /// `CuPredMode == MODE_IBC` (parsed `pred_mode_ibc_flag == 1` or
    /// the §7.4.12.5 skip inference). Parses `general_merge_flag`
    /// (inferred 1 on skip), then either the §7.3.11.7 IBC merge arm
    /// (`merge_idx`, TR `cMax = MaxNumIbcMergeCand − 1`) or the IBC
    /// non-merge arm — `mvd_coding( x0, y0, 0, 0 )`, `mvp_l0_flag`
    /// when `MaxNumIbcMergeCand > 1`, and `amvr_precision_idx` when
    /// `sps_amvr_enabled_flag` and the parsed MVD is non-zero (Table
    /// 16 IBC column: idx 0 → AmvrShift 4, idx 1 → 6; absent → 4) —
    /// then the residual: the merge arm infers `cu_coded_flag`
    /// (§7.4.12.5: skip → 0, else → 1) while the non-merge arm parses
    /// the bin. The residual body is the same MODE_INTER
    /// `transform_unit()` the inter paths use (SBT / MTS / LFNST
    /// never apply to MODE_IBC per their §7.3.11.5 gates).
    fn decode_ibc_tail(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        cu_skip: bool,
    ) -> Result<()> {
        info.pred_mode = CuPredMode::Ibc;
        // §8.4.3 / §8.7.4.1 eq. 1157 — a collocated MODE_IBC (or
        // MODE_PLT) luma position substitutes INTRA_DC into the chroma
        // DM / LFNST mode derivations; carry it on the parse-time
        // luma-mode grid like the palette arm does (r443 fix — the
        // grid previously read INTRA_PLANAR over IBC CUs, mis-deriving
        // every DM chroma CU collocated with an IBC block).
        info.intra_pred_mode_y = INTRA_DC;
        let general_merge = if cu_skip {
            true
        } else {
            // Table 82 — ONE ctx per initType (index `initType + inc`,
            // not the 3-per-type stride of cu_skip; r443 fix — P
            // slices previously landed on the B column via the cap).
            let inc = ctx_inc_general_merge_flag() as usize;
            let n = self.ctxs.general_merge_flag.len() - 1;
            let slot = (self.ctxs.init_type as usize + inc).min(n);
            self.dec
                .decode_decision(&mut self.ctxs.general_merge_flag[slot])?
                == 1
        };
        info.inter.general_merge_flag = general_merge;
        let max_ibc = self.tools.max_num_ibc_merge_cand;
        if general_merge {
            // §7.3.11.7 merge_data() IBC arm — merge_idx only, and
            // only when MaxNumIbcMergeCand > 1 (read_merge_idx
            // consumes no bins otherwise).
            info.inter.merge_data.merge_idx = self.read_merge_idx(max_ibc)?;
        } else {
            let mvd = self.read_mvd_coding()?;
            info.inter.non_merge.mvd_l0 = mvd;
            info.inter.non_merge.mvp_l0_flag = if max_ibc > 1 {
                self.read_mvp_lx_flag()?
            } else {
                0
            };
            let precision_idx = if self.tools.amvr_enabled && (mvd.x != 0 || mvd.y != 0) {
                self.read_amvr_precision_idx(false, /*mode_ibc=*/ true)?
            } else {
                0
            };
            info.inter.non_merge.amvr_shift = crate::amvr::AmvrShift::for_ibc(precision_idx);
        }
        // ---- Residual (§7.3.11.5 tail) ---------------------------------
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = false;
        info.tu_cr_coded_flag = false;
        if cu_skip {
            return Ok(());
        }
        let cu_coded = if general_merge {
            // §7.4.12.5 inference — not skip, not palette → 1.
            true
        } else {
            // general_merge_flag == 0 → the bin is present.
            let n = self.ctxs.cu_coded_flag.len() - 1;
            let slot = (self.ctxs.init_type as usize).min(n);
            self.dec
                .decode_decision(&mut self.ctxs.cu_coded_flag[slot])?
                == 1
        };
        if cu_coded {
            self.decode_inter_transform_unit(info, residual)?;
        }
        Ok(())
    }

    /// §7.3.11.5 `pred_mode_flag` — one bin, FL cMax = 1 (Table 126).
    /// ctxInc per §9.3.4.2.2 eq. 1552 / Table 133: `(condL && availL)
    /// || (condA && availA)` with `cond = CuPredMode[chType][xNb][yNb]
    /// == MODE_INTRA` sampled from the parse-time mode grid. Table 51
    /// allocates Table 66's 4 contexts as initType 1 → slots 0..1,
    /// initType 2 → slots 2..3 (an I slice never codes the bin).
    /// Returns `true` for MODE_INTRA (`pred_mode_flag == 1`).
    fn read_pred_mode_flag(&mut self, neigh: &CuNeighbourhood) -> Result<bool> {
        let inc = ctx_inc_pred_mode_flag(
            neigh.left_available,
            neigh.above_available,
            neigh.left_intra,
            neigh.above_intra,
        ) as usize;
        let init_off = (self.ctxs.init_type as usize).saturating_sub(1) * 2;
        let n = self.ctxs.pred_mode_flag.len() - 1;
        let bit = self
            .dec
            .decode_decision(&mut self.ctxs.pred_mode_flag[(init_off + inc).min(n)])?;
        Ok(bit == 1)
    }

    fn decode_inter(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        neigh: &CuNeighbourhood,
    ) -> Result<()> {
        // §7.3.11.5 cu_skip_flag gate on a P/B slice (treeType is
        // never DUAL_TREE_CHROMA here):
        //   (!(4x4) && modeType != MODE_TYPE_INTRA) ||
        //   (sps_ibc_enabled_flag && cbW <= 64 && cbH <= 64)
        let cb_is_4x4 = info.cb_width == 4 && info.cb_height == 4;
        let ibc_size_ok = self.tools.ibc && info.cb_width <= 64 && info.cb_height <= 64;
        let init_type_offset = (self.ctxs.init_type as usize) * 3;
        let cu_skip = if (!cb_is_4x4 && self.mode_type != 1) || ibc_size_ok {
            let inc = ctx_inc_cu_skip_flag(
                neigh.left_available,
                neigh.above_available,
                neigh.left_cu_skip,
                neigh.above_cu_skip,
            ) as usize;
            let n = self.ctxs.cu_skip_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.cu_skip_flag[(init_type_offset + inc).min(n)])?;
            bit == 1
        } else {
            false
        };
        info.inter.cu_skip_flag = cu_skip;

        // ---- pred_mode_flag (§7.3.11.5, r409) ---------------------------
        //
        // Presence condition: `cu_skip_flag == 0 && sh_slice_type != I
        // && !(cbWidth == 4 && cbHeight == 4) && modeType ==
        // MODE_TYPE_ALL`. §7.4.12.5 inference when the bin is absent
        // on a P/B slice: a 4x4 CU is intra (bullet 1); otherwise —
        // necessarily a skip CU here — inter (last bullet; a skip 4x4
        // reads intra here too, but the pred_mode_ibc_flag inference
        // below immediately overrides it to MODE_IBC). ctxInc per
        // eq. 1552 samples the parse-time `CuPredMode[0][xNb][yNb] ==
        // MODE_INTRA` committed in coding order.
        let mode_intra = if !cu_skip && !cb_is_4x4 && self.mode_type == 0 {
            self.read_pred_mode_flag(neigh)?
        } else if self.mode_type != 0 {
            // §7.4.12.5 — modeType INTRA infers 1, modeType INTER 0.
            self.mode_type == 1
        } else {
            cb_is_4x4
        };

        // ---- pred_mode_ibc_flag (§7.3.11.5, r409 P/B arm) ---------------
        //
        // Presence condition on a non-I slice (modeType ==
        // MODE_TYPE_ALL, treeType != DUAL_TREE_CHROMA):
        //   (CuPredMode != MODE_INTRA ||
        //    ((4x4 || modeType == MODE_TYPE_INTRA) && cu_skip == 0))
        //   && cbW <= 64 && cbH <= 64 && sps_ibc_enabled_flag
        // §7.4.12.5 inference when absent: skip && 4x4 → 1;
        // 128-wide/-tall → 0; otherwise 0 on a P/B slice.
        let ibc_gate = ibc_size_ok
            && self.mode_type != 2
            && (!mode_intra || ((cb_is_4x4 || self.mode_type == 1) && !cu_skip));
        let mode_ibc = if ibc_gate {
            let inc = ctx_inc_pred_mode_ibc_flag(
                neigh.left_available,
                neigh.above_available,
                neigh.left_ibc,
                neigh.above_ibc,
            ) as usize;
            let n = self.ctxs.pred_mode_ibc_flag.len() - 1;
            self.dec.decode_decision(
                &mut self.ctxs.pred_mode_ibc_flag[(init_type_offset + inc).min(n)],
            )? == 1
        } else {
            // §7.4.12.5 — skip && (4x4 || modeType INTRA) infers 1;
            // modeType INTER infers 0; otherwise 0 on a P/B slice.
            self.mode_type != 2 && cu_skip && (cb_is_4x4 || self.mode_type == 1)
        };
        if mode_ibc {
            return self.decode_ibc_tail(info, residual, cu_skip);
        }
        if mode_intra {
            // MODE_INTRA CU inside a P/B slice — §7.3.11.5 continues
            // with the exact intra branch the I-slice path uses.
            return self.decode_intra_body(info, residual, neigh);
        }
        info.pred_mode = CuPredMode::Inter;

        // §7.3.11.5 inter else-branch: if !cu_skip_flag, read
        // general_merge_flag. Otherwise infer it to 1.
        let general_merge_flag = if !cu_skip {
            // Table 82 — ONE ctx per initType (r443 fix, see the
            // I-slice IBC arm above).
            let inc = ctx_inc_general_merge_flag() as usize;
            let n = self.ctxs.general_merge_flag.len() - 1;
            let ctx_idx = (self.ctxs.init_type as usize + inc).min(n);
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.general_merge_flag[ctx_idx])?;
            bit == 1
        } else {
            true
        };
        info.inter.general_merge_flag = general_merge_flag;

        if !general_merge_flag {
            // ---- r409 — the §7.3.11.5 non-merge inter cascade -----------
            //
            // Composed from the crate's reader-side dispatchers:
            // affine pair → inter_pred_idc → sym_mvd_flag → the L0
            // block (ref_idx_l0 / per-CP mvd_coding / mvp_l0_flag) →
            // the L1 block → the §7.3.11.5 AMVR cascade → bcw_idx.
            let affine_gate = NonMergeInterAffineGate {
                sps_affine_enabled: self.tools.affine_enabled,
                sps_6param_affine_enabled: self.tools.sixparam_affine_enabled,
                cb_width: info.cb_width,
                cb_height: info.cb_height,
                left_merge_subblock: neigh.left_merge_subblock,
                left_inter_affine: neigh.left_inter_affine,
                left_available: neigh.left_available,
                above_merge_subblock: neigh.above_merge_subblock,
                above_inter_affine: neigh.above_inter_affine,
                above_available: neigh.above_available,
            };
            let mvp_gate = crate::non_merge_mvp_syntax_enc::NonMergeMvpSyntaxGate {
                cb_width: info.cb_width,
                cb_height: info.cb_height,
                b_slice: self.tools.slice_is_b,
                sym_mvd_gate_open: self.tools.sym_mvd_gate_open,
                num_ref_idx_active_l0: self.tools.num_ref_idx_active_l0,
                num_ref_idx_active_l1: self.tools.num_ref_idx_active_l1,
                mvd_l1_zero: self.tools.mvd_l1_zero,
            };
            let d =
                crate::non_merge_inter_pre_residual_dec::read_non_merge_inter_pre_residual_affine(
                    self,
                    &affine_gate,
                    &mvp_gate,
                )?;
            // §7.3.11.5 AMVR cascade — the gate's MVD-non-zero inputs
            // come from the just-parsed MVDs.
            let num_cp = d.num_cp_mv();
            let any_cp_nonzero = (0..num_cp).any(|i| {
                d.mvd_cp_l0[i].x != 0
                    || d.mvd_cp_l0[i].y != 0
                    || d.mvd_cp_l1[i].x != 0
                    || d.mvd_cp_l1[i].y != 0
            });
            let is_affine = d.affine.inter_affine_flag;
            let amvr_gate = AmvrGate {
                sps_amvr_enabled: self.tools.amvr_enabled,
                sps_affine_amvr_enabled: self.tools.affine_amvr_enabled,
                inter_affine_flag: is_affine,
                any_mvd_l0_l1_nonzero: !is_affine && any_cp_nonzero,
                any_mvd_cp_l0_l1_nonzero: is_affine && any_cp_nonzero,
            };
            let (_amvr_flag, _amvr_precision_idx, amvr_shift) =
                self.read_amvr_inter_gated(&amvr_gate)?;
            // §7.4.12.7 — under sym_mvd_flag the per-list reference
            // indices are the §8.3.5 RefIdxSymLX.
            let (ref_idx_l0, ref_idx_l1) = if d.mvp.sym_mvd_flag {
                (self.tools.ref_idx_sym_l0, self.tools.ref_idx_sym_l1)
            } else {
                (d.mvp.ref_idx_l0 as i32, d.mvp.ref_idx_l1 as i32)
            };
            // §7.3.11.5 bcw_idx — gated on the slice's
            // pred_weight_table() flags for the CU's reference indices
            // (r453: a flagged reference closes the gate; the value is
            // then inferred 0).
            let wflag = |mask: [u16; 2], list: usize, ri: i32| -> bool {
                (0..16).contains(&ri) && (mask[list] >> ri) & 1 == 1
            };
            let bcw_gate = BcwIdxGate {
                sps_bcw_enabled: self.tools.bcw_enabled,
                inter_pred_idc: Some(d.mvp.inter_pred_idc),
                luma_weight_l0_flag: wflag(self.tools.wp_luma_flag_mask, 0, ref_idx_l0),
                luma_weight_l1_flag: wflag(self.tools.wp_luma_flag_mask, 1, ref_idx_l1),
                chroma_weight_l0_flag: wflag(self.tools.wp_chroma_flag_mask, 0, ref_idx_l0),
                chroma_weight_l1_flag: wflag(self.tools.wp_chroma_flag_mask, 1, ref_idx_l1),
                cb_width: info.cb_width,
                cb_height: info.cb_height,
                no_backward_pred_flag: self.tools.no_backward_pred,
            };
            let bcw_idx = self.read_bcw_idx_gated(bcw_gate)?;
            let (ref_idx_l0, ref_idx_l1) = { (ref_idx_l0, ref_idx_l1) };
            info.inter.non_merge = crate::inter::NonMergeInterData {
                pred_dir: d.mvp.inter_pred_idc,
                ref_idx_l0,
                ref_idx_l1,
                mvp_l0_flag: d.mvp.mvp_l0_flag,
                mvp_l1_flag: d.mvp.mvp_l1_flag,
                mvd_l0: d.mvd_cp_l0[0],
                mvd_l1: d.mvd_cp_l1[0],
                amvr_shift,
                bcw_idx: bcw_idx as u8,
                sym_mvd_flag: d.mvp.sym_mvd_flag,
                inter_affine_flag: is_affine,
                cu_affine_type_flag: d.affine.cu_affine_type_flag,
                mvd_cp1_l0: d.mvd_cp_l0[1],
                mvd_cp2_l0: d.mvd_cp_l0[2],
                mvd_cp1_l1: d.mvd_cp_l1[1],
                mvd_cp2_l1: d.mvd_cp_l1[2],
            };
            // ---- Residual (§7.3.11.5 tail) — general_merge == 0 → the
            // cu_coded_flag bin is present.
            info.tu_y_coded_flag = false;
            info.tu_cb_coded_flag = false;
            info.tu_cr_coded_flag = false;
            let n = self.ctxs.cu_coded_flag.len() - 1;
            let slot = (self.ctxs.init_type as usize).min(n);
            let cu_coded = self
                .dec
                .decode_decision(&mut self.ctxs.cu_coded_flag[slot])?
                == 1;
            if cu_coded {
                self.decode_inter_transform_unit(info, residual)?;
            }
            return Ok(());
        }

        // ---- merge_data() (§7.3.11.7) -----------------------------------
        //
        // Round-146 prologue: §7.3.11.7 opens with the subblock-merge
        // branch *before* the regular_merge_flag tree. The spec text
        // (V4, 01/2026) is:
        //
        //   if (MaxNumSubblockMergeCand > 0 && cbWidth >= 8 && cbHeight >= 8)
        //       merge_subblock_flag[x0][y0]                    ae(v)
        //   if (merge_subblock_flag[x0][y0] == 1) {
        //       if (MaxNumSubblockMergeCand > 1)
        //           merge_subblock_idx[x0][y0]                 ae(v)
        //   } else { /* regular / MMVD / CIIP / GPM tree */ }
        //
        // §7.4.12.7 inference:
        //   * `merge_subblock_flag` not present → 0 (gate closed → no
        //     subblock-merge candidate, fall through to the regular
        //     branch).
        //   * `merge_subblock_idx` not present → 0 (either
        //     `merge_subblock_flag == 0` OR `MaxNumSubblockMergeCand
        //     <= 1`, in which case the single available subblock
        //     candidate is implicit).
        //   * `regular_merge_flag` inferred to
        //     `general_merge_flag && !merge_subblock_flag` — so
        //     `merge_subblock_flag == 1` short-circuits the entire
        //     downstream regular / MMVD / CIIP / GPM tree.
        //
        // Round-149: neighbour state for the §9.3.4.2.2 / Table 133
        // ctxInc derivation (`cond{L,A} = MergeSubblockFlag[{L,A}] ||
        // InterAffineFlag[{L,A}]`) is now sourced from the per-CB
        // [`CuNeighbourhood::{left,above}_merge_subblock`] +
        // [`CuNeighbourhood::{left,above}_inter_affine`] slots that
        // the [`CtuWalker`] populates from the picture-wide live
        // sub-block-merge / affine-inter grid. The walker writes
        // `merge_subblock_flag` per leaf CU after decode (the affine-
        // inter path is not yet parsed, so `inter_affine_flag` stays
        // 0 across the whole picture — the field is plumbed for the
        // future drop-in). When the §7.3.11.7 size gate is closed,
        // §7.4.12.7 infers `merge_subblock_flag = 0` and we skip the
        // reader entirely.
        let max_sb_merge = self.tools.max_num_subblock_merge_cand;
        let subblock_gate_open = max_sb_merge > 0 && info.cb_width >= 8 && info.cb_height >= 8;
        let merge_subblock_flag = if subblock_gate_open {
            self.read_merge_subblock_flag(
                neigh.left_merge_subblock,
                neigh.left_inter_affine,
                neigh.left_available,
                neigh.above_merge_subblock,
                neigh.above_inter_affine,
                neigh.above_available,
            )?
        } else {
            false
        };
        info.inter.merge_data.merge_subblock_flag = merge_subblock_flag;
        if merge_subblock_flag {
            // §7.3.11.7 — merge_subblock_idx is only emitted when
            // MaxNumSubblockMergeCand > 1 (a single candidate degenerates
            // the TR(cMax = 0) syntax). The reader returns 0 without
            // consuming bits in that case, matching the §7.4.12.7
            // inference.
            let merge_subblock_idx = self.read_merge_subblock_idx(max_sb_merge)?;
            info.inter.merge_data.merge_subblock_idx = merge_subblock_idx;
            // Subblock-merge CUs (SbTMVP / affine merge) bypass the rest
            // of merge_data() (regular_merge_flag, MMVD, CIIP, GPM, the
            // merge_idx parse) because §7.4.12.7 infers
            // `regular_merge_flag = general_merge_flag && !merge_subblock_flag`
            // = 0.
            //
            // §7.3.11.5 gates the trailing `cu_coded_flag` on
            // `general_merge_flag == 0` — a merge CU NEVER carries the
            // bin. Per the §7.4.12.5 inference the absent flag reads 0
            // for a skip CU and 1 otherwise, so a non-skip subblock-
            // merge CU always parses the §7.3.11.9 `transform_tree()`
            // body (the same MODE_INTER `transform_unit()` syntax as
            // the regular-merge path). Round-406 fix: the pre-r406
            // reader wrongly consumed a `cu_coded_flag` bin here,
            // desyncing every conforming non-skip merge CU.
            info.tu_y_coded_flag = false;
            info.tu_cb_coded_flag = false;
            info.tu_cr_coded_flag = false;
            if !cu_skip {
                self.decode_inter_transform_unit(info, residual)?;
            } else {
                let _ = residual;
            }
            return Ok(());
        }
        // §7.3.11.7 — `merge_subblock_flag == 0` falls through to the
        // regular / MMVD / CIIP / GPM tree (rounds 21 / 27 / 28 / 40).
        //
        // Round-28: §7.3.11.7 `regular_merge_flag` gate now light up
        // when CIIP and / or GPM is enabled in the SPS. The gate per
        // §7.3.11.7 reads (paraphrased):
        //
        //   if cbWidth < 128 && cbHeight < 128 &&
        //      ((sps_ciip_enabled && cu_skip_flag == 0 && cbW*cbH >= 64) ||
        //       (sps_gpm_enabled && B-slice && cbW >= 8 && cbH >= 8 &&
        //         cbW < 8*cbH && cbH < 8*cbW))
        //     → parse regular_merge_flag
        //   otherwise → regular_merge_flag inferred to 1
        //
        // When `regular_merge_flag == 1`, the spec optionally inserts
        // the round-27 §8.5.2.7 MMVD sub-tree (gated by
        // `sps_mmvd_enabled_flag`); when `regular_merge_flag == 0`,
        // round-28 picks the §8.5.6.7 CIIP branch:
        //
        //   if sps_ciip && sps_gpm && B-slice && cu_skip_flag == 0
        //      && cbW >= 8 && cbH >= 8 && cbW < 8*cbH && cbH < 8*cbW
        //      && cbW < 128 && cbH < 128 → parse ciip_flag
        //   otherwise → ciip_flag inferred per §7.4.12.7 (= 1 if the
        //              CIIP gates are met and CIIP is the only enabled
        //              non-regular branch, else 0).
        //   if (ciip_flag && MaxNumMergeCand > 1) → parse merge_idx
        //   if (!ciip_flag) → GPM branch (parse merge_gpm_*) — out of
        //                     scope; surfaces Error::Unsupported.
        //
        // Per §7.4.12.7, when `mmvd_merge_flag == 1`, `merge_idx` is
        // inferred to `mmvd_cand_flag`; otherwise it's inferred to 0.
        // The downstream pipeline reads `mergeCandList[merge_idx]`
        // uniformly regardless of which branch (regular / MMVD / CIIP)
        // produced the index.
        let cb_w = info.cb_width;
        let cb_h = info.cb_height;
        let cb_under_128 = cb_w < 128 && cb_h < 128;
        let ciip_size_ok = (cb_w as u64 * cb_h as u64) >= 64;
        // §7.3.11.7 (V4) regular_merge_flag presence — CIIP arm:
        // `sps_ciip_enabled_flag && cu_skip_flag == 0 &&
        // (cbWidth * cbHeight) >= 64` (the ≥ 64 term sits INSIDE this
        // arm; the < 128 bound is the shared outer condition).
        let ciip_branch_open = self.tools.ciip_enabled && !cu_skip && ciip_size_ok;
        // GPM arm: `sps_gpm_enabled_flag && sh_slice_type == B &&
        // cbWidth >= 8 && cbHeight >= 8 && cbWidth < 8 * cbHeight &&
        // cbHeight < 8 * cbWidth`. r447 conformance fix: the pre-r447
        // gate additionally required `cu_skip_flag == 0` and
        // `MaxNumGpmMergeCand >= 2` — neither appears in the V4
        // listing, so a GPM-eligible SKIP CU inferred
        // `regular_merge_flag = 1` instead of reading the bin,
        // desyncing every GPM-enabled wire at its first GPM skip CU.
        let gpm_size_ok = cb_w >= 8
            && cb_h >= 8
            && (cb_w as u64) < 8u64 * cb_h as u64
            && (cb_h as u64) < 8u64 * cb_w as u64;
        let gpm_branch_open = self.tools.gpm_enabled && self.tools.slice_is_b && gpm_size_ok;

        let regular_merge_flag = if cb_under_128 && (ciip_branch_open || gpm_branch_open) {
            let inc = ctx_inc_regular_merge_flag(cu_skip) as usize;
            // Table 102: 4 entries split as initType 1 → slots 0-1,
            // initType 2 → slots 2-3. Indexed at parse time as
            // `(init_type - 1) * 2 + ctxInc`.
            let init_off = (self.ctxs.init_type as usize).saturating_sub(1) * 2;
            let n = self.ctxs.regular_merge_flag.len() - 1;
            let slot = (init_off + inc).min(n);
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.regular_merge_flag[slot])?;
            bit == 1
        } else {
            true
        };
        info.inter.merge_data.regular_merge_flag = regular_merge_flag;

        let max_merge = self.tools.max_num_merge_cand;

        if regular_merge_flag {
            let mmvd_merge_flag = if self.tools.mmvd_enabled {
                let n = self.ctxs.mmvd_merge_flag.len();
                // MMVD is only signalled in inter slices; init_type ∈
                // {1, 2} → ctx slot 0 / 1.
                let slot = (self.ctxs.init_type as usize).saturating_sub(1).min(n - 1);
                self.dec
                    .decode_decision(&mut self.ctxs.mmvd_merge_flag[slot])?
                    == 1
            } else {
                false
            };
            info.inter.merge_data.mmvd_merge_flag = mmvd_merge_flag;

            if mmvd_merge_flag {
                // §8.5.2.7 — MMVD sub-tree.
                let mmvd_cand_flag = if max_merge > 1 {
                    let n = self.ctxs.mmvd_cand_flag.len();
                    let slot = (self.ctxs.init_type as usize).saturating_sub(1).min(n - 1);
                    self.dec
                        .decode_decision(&mut self.ctxs.mmvd_cand_flag[slot])?
                } else {
                    0
                };
                info.inter.merge_data.mmvd_cand_flag = mmvd_cand_flag as u32;
                info.inter.merge_data.mmvd_distance_idx = self.read_mmvd_distance_idx()?;
                info.inter.merge_data.mmvd_direction_idx = self.read_mmvd_direction_idx()?;
                // §7.4.12.7 — merge_idx is inferred to mmvd_cand_flag.
                info.inter.merge_data.merge_idx = mmvd_cand_flag as u32;
            } else {
                let merge_idx = if max_merge > 1 {
                    self.read_merge_idx(max_merge)?
                } else {
                    0
                };
                info.inter.merge_data.merge_idx = merge_idx;
            }
        } else {
            // §7.3.11.7 — `regular_merge_flag == 0` branch. Either CIIP
            // or GPM fires. Round-40 lights up the GPM path; CIIP stays
            // wired from round-28. The §7.3.11.7 ciip_flag bin is parsed
            // **only** when both CIIP and GPM gates are open
            // simultaneously (forcing the decoder to disambiguate); when
            // only one of the two is open, §7.4.12.7 infers ciip_flag
            // (= 1 for CIIP-only, = 0 for GPM-only).
            // §7.3.11.7 (V4) ciip_flag presence: both tools enabled, B
            // slice, cu_skip == 0, GPM geometry, under 128 (no ≥ 64
            // term — the ≥ 8 sides imply it).
            let ciip_parse_gate = self.tools.ciip_enabled
                && self.tools.gpm_enabled
                && self.tools.slice_is_b
                && !cu_skip
                && gpm_size_ok
                && cb_under_128;
            let ciip_flag = if ciip_parse_gate {
                let n = self.ctxs.ciip_flag.len();
                let slot = (self.ctxs.init_type as usize).saturating_sub(1).min(n - 1);
                self.dec.decode_decision(&mut self.ctxs.ciip_flag[slot])? == 1
            } else {
                // §7.4.12.7 inference: 1 iff sps_ciip && merge &&
                // !subblock && !regular && !skip && both dims < 128 &&
                // cbW*cbH >= 64; else 0.
                self.tools.ciip_enabled && !cu_skip && cb_under_128 && ciip_size_ok
            };
            info.inter.merge_data.ciip_flag = ciip_flag;

            if ciip_flag {
                // CIIP branch — read merge_idx if MaxNumMergeCand > 1.
                let merge_idx = if max_merge > 1 {
                    self.read_merge_idx(max_merge)?
                } else {
                    0
                };
                info.inter.merge_data.merge_idx = merge_idx;
            } else if gpm_branch_open {
                // §7.3.11.7 GPM branch — read merge_gpm_partition_idx,
                // merge_gpm_idx0, merge_gpm_idx1.
                info.inter.merge_data.gpm_flag = true;
                info.inter.merge_data.gpm_partition_idx = self.read_merge_gpm_partition_idx()?;
                let max_gpm = self.tools.max_num_gpm_merge_cand;
                info.inter.merge_data.gpm_idx0 = self.read_merge_gpm_idx0(max_gpm)?;
                info.inter.merge_data.gpm_idx1 = if max_gpm >= 3 {
                    self.read_merge_gpm_idx1(max_gpm)?
                } else {
                    0
                };
                // §7.4.12.7 — merge_idx is unused in the GPM branch,
                // mergeCandList[m] / [n] are looked up directly.
                info.inter.merge_data.merge_idx = 0;
            } else {
                // Truly neither branch open and regular_merge_flag was
                // explicitly parsed as 0 — spec-illegal in any well-
                // formed VVC stream, but bail cleanly.
                return Err(Error::invalid(
                    "h266 leaf CU inter: regular_merge_flag = 0 with neither CIIP nor GPM \
                     branches open (spec §7.3.11.7 violation)",
                ));
            }
        }

        // Skip CUs (cu_skip_flag == 1) carry no residual. For a
        // non-skip merge / MMVD / CIIP / GPM CU §7.3.11.5 gates the
        // `cu_coded_flag` bin on `general_merge_flag == 0`, so the
        // flag is NEVER present here; the §7.4.12.5 inference reads 1
        // (not skip, not palette) and the §7.3.11.9 `transform_tree()`
        // body always follows (chroma CBFs + the MODE_INTER luma-CBF
        // condition + residual coefficients). The live inter
        // reconstruction adds the inverse-transformed residual to the
        // motion-compensated prediction per §8.5.8 + §8.7.5.1.
        // Round-406 fix: the pre-r406 reader wrongly consumed a
        // `cu_coded_flag` bin here, desyncing every conforming
        // non-skip merge CU.
        info.tu_y_coded_flag = false;
        info.tu_cb_coded_flag = false;
        info.tu_cr_coded_flag = false;
        if !cu_skip {
            self.decode_inter_transform_unit(info, residual)?;
        } else {
            let _ = residual;
        }

        Ok(())
    }

    /// Decode `mmvd_distance_idx[x0][y0]` — TR binarisation with
    /// `cMax = 7, cRiceParam = 0`. Bin 0 is ctx-coded (ctx 0 of
    /// `MmvdDistanceIdx` per Table 132); bins 1..6 are bypass-coded.
    /// Returns the decoded index in `0..=7`.
    ///
    /// TR with cRiceParam = 0 behaves like a truncated-unary code over
    /// `[0, 7]`: emit a `1` to advance, terminate with a `0` until you
    /// reach `cMax = 7`, where the decoder exits without consuming a
    /// terminator bin.
    fn read_mmvd_distance_idx(&mut self) -> Result<u32> {
        let cmax = 7u32;
        let n = self.ctxs.mmvd_distance_idx.len();
        let slot = (self.ctxs.init_type as usize).saturating_sub(1).min(n - 1);
        let bit0 = self
            .dec
            .decode_decision(&mut self.ctxs.mmvd_distance_idx[slot])?;
        if bit0 == 0 {
            return Ok(0);
        }
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Decode `mmvd_direction_idx[x0][y0]` — FL binarisation with
    /// `cMax = 3` (Table 132 entry: 2 bypass-coded bins, no ctx).
    /// Returns the decoded index in `0..=3`.
    ///
    /// FL(cMax = 3) emits exactly `ceil(log2(4)) = 2` bins, MSB first,
    /// per §9.3.3.5.
    fn read_mmvd_direction_idx(&mut self) -> Result<u32> {
        let b0 = self.dec.decode_bypass()? as u32;
        let b1 = self.dec.decode_bypass()? as u32;
        Ok((b0 << 1) | b1)
    }

    /// Decode `merge_idx[x0][y0]` per Table 132 — bin 0 context-coded
    /// (ctx 0 of MergeIdx table), bins 1..4 bypass-coded. Truncated-
    /// unary binarisation with `cMax = max_merge - 1`. Returns the
    /// decoded index (0..=cMax).
    fn read_merge_idx(&mut self, max_merge: u32) -> Result<u32> {
        if max_merge < 2 {
            return Ok(0);
        }
        let cmax = max_merge - 1;
        let init_type_offset = self.ctxs.init_type as usize;
        let n = self.ctxs.merge_idx.len() - 1;
        let ctx_idx = init_type_offset.min(n);
        let bit0 = self
            .dec
            .decode_decision(&mut self.ctxs.merge_idx[ctx_idx])?;
        if bit0 == 0 {
            return Ok(0);
        }
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Decode the absolute magnitude `abs_mvd_minus2` per §9.3.3.14 —
    /// the *limited* k-th order Exp-Golomb binarisation (§9.3.3.6) with
    /// `k = 1`, `maxPreExtLen = 15`, `truncSuffixLen = 17`. Returns the
    /// raw `abs_mvd_minus2` value (so the caller adds 2 for the absolute
    /// MVD component). All bins are bypass-coded.
    ///
    /// The decode mirrors the §9.3.3.6 binarisation in reverse: read the
    /// `preExtLen` unary prefix (a run of `1`s, capped at `maxPreExtLen`,
    /// terminated by a `0` unless the cap is reached), pick the suffix
    /// length (`truncSuffixLen` at the cap, else `preExtLen + k`), read
    /// that many fixed-length suffix bits MSB-first, then reconstruct
    /// `symbolVal = suffix + (((1 << preExtLen) − 1) << k)`.
    fn read_abs_mvd_minus2(&mut self) -> Result<u32> {
        const K: u32 = 1;
        const MAX_PRE_EXT_LEN: u32 = 15;
        const TRUNC_SUFFIX_LEN: u32 = 17;

        let mut pre_ext_len = 0u32;
        while pre_ext_len < MAX_PRE_EXT_LEN {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            pre_ext_len += 1;
        }
        let escape_length = if pre_ext_len == MAX_PRE_EXT_LEN {
            // The cap was hit; the spec emits no terminating `0` and the
            // suffix is the fixed `truncSuffixLen`-bit escape field.
            TRUNC_SUFFIX_LEN
        } else {
            // We already consumed the terminating `0` above when the loop
            // broke on a 0 bin.
            pre_ext_len + K
        };
        let mut suffix = 0u32;
        for _ in 0..escape_length {
            let bit = self.dec.decode_bypass()? as u32;
            suffix = (suffix << 1) | bit;
        }
        // symbolVal = symbolVal_low + ((( 1 << preExtLen ) − 1 ) << k):
        // `suffix` carries the low `escapeLength` bits of `symbolVal`,
        // and the prefix run contributes the `(2^preExtLen − 1) << k`
        // base. (For preExtLen == maxPreExtLen the base uses the same
        // formula — the escape path widens only the suffix.)
        let base = ((1u32 << pre_ext_len) - 1) << K;
        Ok(suffix + base)
    }

    /// Decode one `mvd_coding(x0, y0, refList, cpIdx)` syntax structure
    /// (§7.3.10.10) and return the resulting `lMvd[0..1]` pair packed
    /// into a [`MotionVector`] (`x = lMvd[0]`, `y = lMvd[1]`). These are
    /// the raw, pre-AMVR motion-vector differences in the spec's
    /// 1/16-pel storage convention (the §7.4.11.6 AMVR shift, when
    /// signalled, is applied separately by [`crate::amvr`]).
    ///
    /// Bin order per §7.3.10.10:
    ///   1. `abs_mvd_greater0_flag[0]`, `abs_mvd_greater0_flag[1]`
    ///      (both ctx-coded, Table 110 slot = `init_type`).
    ///   2. for each component whose greater0 flag is 1:
    ///      `abs_mvd_greater1_flag[c]` (ctx-coded, Table 111).
    ///   3. for each component whose greater0 flag is 1:
    ///      `abs_mvd_minus2[c]` (only when greater1 == 1, §9.3.3.14
    ///      bypass EG) then `mvd_sign_flag[c]` (bypass).
    ///
    /// `lMvd[c] = greater0 ? (abs_mvd_minus2 + 2) * (1 − 2*sign) : 0`
    /// (eq. 190), where `abs_mvd_minus2` is inferred to −1 when greater1
    /// is 0 (so the magnitude collapses to 1) and to its decoded value
    /// otherwise.
    ///
    /// Exposed `pub` so the (still-deferred) non-merge inter / affine
    /// AMVP CU paths and the round-103 conformance tests can drive the
    /// shared CABAC engine through one `mvd_coding()` structure without
    /// duplicating the bin sequence.
    pub fn read_mvd_coding(&mut self) -> Result<MotionVector> {
        let init_type = self.ctxs.init_type as usize;
        let g0n = self.ctxs.abs_mvd_greater0_flag.len() - 1;
        let g1n = self.ctxs.abs_mvd_greater1_flag.len() - 1;
        let g0_slot = (init_type + ctx_inc_abs_mvd_greater0_flag() as usize).min(g0n);
        let g1_slot = (init_type + ctx_inc_abs_mvd_greater1_flag() as usize).min(g1n);

        // Step 1: both greater0 flags, components 0 then 1.
        let greater0 = [
            self.dec
                .decode_decision(&mut self.ctxs.abs_mvd_greater0_flag[g0_slot])?
                == 1,
            self.dec
                .decode_decision(&mut self.ctxs.abs_mvd_greater0_flag[g0_slot])?
                == 1,
        ];

        // Step 2: greater1 flag per component that was non-zero (in the
        // spec's component-major order: c0 greater1, then c1 greater1).
        let mut greater1 = [false; 2];
        for c in 0..2 {
            if greater0[c] {
                greater1[c] = self
                    .dec
                    .decode_decision(&mut self.ctxs.abs_mvd_greater1_flag[g1_slot])?
                    == 1;
            }
        }

        // Step 3: per non-zero component, the magnitude tail then sign.
        let mut lmvd = [0i32; 2];
        for c in 0..2 {
            if !greater0[c] {
                // abs_mvd_minus2 inferred −1, sign inferred 0 ⇒ lMvd = 0.
                continue;
            }
            // abs_mvd_minus2 is present only when greater1; otherwise it
            // is inferred to −1 so the absolute magnitude is exactly 1.
            let abs = if greater1[c] {
                self.read_abs_mvd_minus2()? as i32 + 2
            } else {
                1
            };
            let sign = self.dec.decode_bypass()?;
            lmvd[c] = if sign == 1 { -abs } else { abs };
        }

        Ok(MotionVector {
            x: lmvd[0],
            y: lmvd[1],
        })
    }

    /// Round-233 — decode one `mvd_coding(x0, y0, refList, cpIdx)`
    /// structure (§7.3.10.10) and return the underlying syntax
    /// elements explicitly as a
    /// [`crate::mvd_coding_enc::MvdCodingDecision`].
    ///
    /// Functionally equivalent to [`Self::read_mvd_coding`]: the
    /// reader walks the same bin sequence per §7.3.10.10, but the
    /// returned struct carries the eight underlying syntax elements
    /// directly (`abs_mvd_greater0_flag` × 2, `abs_mvd_greater1_flag`
    /// × 2, `abs_mvd_minus2` × 2, `mvd_sign_flag` × 2) instead of the
    /// post-eq.-190 fold into a `MotionVector`. The eq. 190 fold is
    /// recoverable via
    /// [`crate::mvd_coding_enc::MvdCodingDecision::to_motion_vector`].
    ///
    /// Mirror of
    /// [`crate::mvd_coding_enc::encode_mvd_coding_decomposed`] — the
    /// wire produced by that encoder round-trips through this reader
    /// bit-identically, including the §7.4.10.10 inferred slots
    /// (`abs_mvd_greater1_flag` / `mvd_sign_flag` left at `false` and
    /// `abs_mvd_minus2` left at `0` when the corresponding `greater0`
    /// flag is `false`, or when greater1 == 0 leaves `abs_mvd_minus2`
    /// inferred).
    ///
    /// # Returns
    ///
    /// A [`crate::mvd_coding_enc::MvdCodingDecision`] populated per the
    /// §7.3.10.10 bin order:
    ///
    ///   1. `abs_mvd_greater0_flag[0]`, `abs_mvd_greater0_flag[1]`
    ///      — both ctx-coded against Table 110 slot `init_type`,
    ///      `ctxInc = 0`.
    ///   2. for each component with `greater0[c] == 1`:
    ///      `abs_mvd_greater1_flag[c]` — ctx-coded against Table 111,
    ///      ctxInc 0.
    ///   3. for each component with `greater0[c] == 1`:
    ///      `abs_mvd_minus2[c]` (only when `greater1[c] == 1`,
    ///      §9.3.3.6 bypass limited-EGk) then `mvd_sign_flag[c]`
    ///      (bypass FL `cMax = 1`).
    ///
    /// Components with `greater0[c] == 0` leave the corresponding
    /// `abs_mvd_greater1_flag[c]` / `mvd_sign_flag[c]` slots `false`
    /// and `abs_mvd_minus2[c]` slot `0` per §7.4.10.10 inference;
    /// components with `greater0[c] == 1 && greater1[c] == 0` leave
    /// `abs_mvd_minus2[c]` at `0` per the same inference (the eq. 190
    /// fold collapses the magnitude to `1` in that case).
    pub fn read_mvd_coding_decomposed(
        &mut self,
    ) -> Result<crate::mvd_coding_enc::MvdCodingDecision> {
        let init_type = self.ctxs.init_type as usize;
        let g0n = self.ctxs.abs_mvd_greater0_flag.len() - 1;
        let g1n = self.ctxs.abs_mvd_greater1_flag.len() - 1;
        let g0_slot = (init_type + ctx_inc_abs_mvd_greater0_flag() as usize).min(g0n);
        let g1_slot = (init_type + ctx_inc_abs_mvd_greater1_flag() as usize).min(g1n);

        // Step 1: both greater0 flags, components 0 then 1.
        let greater0 = [
            self.dec
                .decode_decision(&mut self.ctxs.abs_mvd_greater0_flag[g0_slot])?
                == 1,
            self.dec
                .decode_decision(&mut self.ctxs.abs_mvd_greater0_flag[g0_slot])?
                == 1,
        ];

        // Step 2: greater1 flag per component that was non-zero.
        let mut greater1 = [false; 2];
        for c in 0..2 {
            if greater0[c] {
                greater1[c] = self
                    .dec
                    .decode_decision(&mut self.ctxs.abs_mvd_greater1_flag[g1_slot])?
                    == 1;
            }
        }

        // Step 3: per non-zero component, the magnitude tail then sign.
        let mut abs_mvd_minus2 = [0u32; 2];
        let mut mvd_sign_flag = [false; 2];
        for c in 0..2 {
            if !greater0[c] {
                continue;
            }
            if greater1[c] {
                abs_mvd_minus2[c] = self.read_abs_mvd_minus2()?;
            }
            mvd_sign_flag[c] = self.dec.decode_bypass()? == 1;
        }

        Ok(crate::mvd_coding_enc::MvdCodingDecision {
            abs_mvd_greater0_flag: greater0,
            abs_mvd_greater1_flag: greater1,
            abs_mvd_minus2,
            mvd_sign_flag,
        })
    }

    /// Decode `inter_pred_idc[x0][y0]` per §9.3.3.9 / Table 131. The
    /// binarisation depends on `cbWidth + cbHeight`:
    ///
    /// * `> 12` — bin 0 distinguishes `PRED_BI` (`1`) from the uni-pred
    ///   pair (`0`); when the uni-pred pair is taken bin 1 picks
    ///   `PRED_L0` (`0`) vs `PRED_L1` (`1`), giving `PRED_L0 = 00`,
    ///   `PRED_L1 = 01`, `PRED_BI = 1`.
    /// * `== 12` — `PRED_BI` is not allowed; a single bin gives
    ///   `PRED_L0 = 0` / `PRED_L1 = 1`.
    ///
    /// Bin 0's ctxInc is the cbWidth / cbHeight expression
    /// (`ctx_inc_inter_pred_idc_bin0`); bin 1's ctxInc is fixed 5
    /// (`ctx_inc_inter_pred_idc_bin1`). Per Table 51 the per-initType
    /// slot block is `(init_type − 1) * 6` (initType 1 → 0..5,
    /// initType 2 → 6..11; the I-slice initType-0 block is unused since
    /// `inter_pred_idc` is only signalled for inter slices, and the
    /// two-bin form only for B slices).
    pub fn read_inter_pred_idc(&mut self, cb_width: u32, cb_height: u32) -> Result<InterPredDir> {
        let block = (self.ctxs.init_type as usize).saturating_sub(1) * 6;
        let n = self.ctxs.inter_pred_idc.len();
        if cb_width + cb_height > 12 {
            let inc0 = ctx_inc_inter_pred_idc_bin0(cb_width, cb_height) as usize;
            let slot0 = (block + inc0).min(n - 1);
            let bin0 = self
                .dec
                .decode_decision(&mut self.ctxs.inter_pred_idc[slot0])?;
            if bin0 == 1 {
                return Ok(InterPredDir::PredBi);
            }
            let inc1 = ctx_inc_inter_pred_idc_bin1() as usize;
            let slot1 = (block + inc1).min(n - 1);
            let bin1 = self
                .dec
                .decode_decision(&mut self.ctxs.inter_pred_idc[slot1])?;
            Ok(InterPredDir::from_value(bin1))
        } else {
            // (cbWidth + cbHeight) == 12: single bin, PRED_BI suppressed.
            let inc0 = ctx_inc_inter_pred_idc_bin0(cb_width, cb_height) as usize;
            let slot0 = (block + inc0).min(n - 1);
            let bin0 = self
                .dec
                .decode_decision(&mut self.ctxs.inter_pred_idc[slot0])?;
            Ok(InterPredDir::from_value(bin0))
        }
    }

    /// Decode `sym_mvd_flag[x0][y0]` per Table 132 — FL `cMax = 1`, a
    /// single ctx-coded bin with `ctxInc = 0`. Per Table 51 the slot is
    /// `init_type - 1` (only signalled in inter slices). Returns the
    /// flag as a `bool`.
    pub fn read_sym_mvd_flag(&mut self) -> Result<bool> {
        let _ = ctx_inc_sym_mvd_flag();
        let slot = (self.ctxs.init_type as usize)
            .saturating_sub(1)
            .min(self.ctxs.sym_mvd_flag.len() - 1);
        let bit = self
            .dec
            .decode_decision(&mut self.ctxs.sym_mvd_flag[slot])?;
        Ok(bit == 1)
    }

    /// Decode `ref_idx_l0[x0][y0]` / `ref_idx_l1[x0][y0]` per Table 127 —
    /// TR binarisation with `cMax = NumRefIdxActive[X] − 1`,
    /// `cRiceParam = 0`. Bin 0 ctxInc = 0, bin 1 ctxInc = 1, bins 2..
    /// bypass-coded (Table 132). Per Table 51 the slot block is
    /// `(init_type - 1) * 2`. `num_ref_idx_active` is `NumRefIdxActive[X]`
    /// (the value of the syntax element, not minus one); a value of 1
    /// (or 0) makes `cMax == 0` so no bins are read and the index is 0.
    pub fn read_ref_idx_lx(&mut self, num_ref_idx_active: u32) -> Result<u32> {
        let cmax = num_ref_idx_active.saturating_sub(1);
        if cmax == 0 {
            return Ok(0);
        }
        let block = (self.ctxs.init_type as usize).saturating_sub(1) * 2;
        let n = self.ctxs.ref_idx_lx.len();
        let mut val = 0u32;
        while val < cmax {
            let inc = ctx_inc_ref_idx_lx(val) as usize;
            let bit = if val < 2 {
                let slot = (block + inc).min(n - 1);
                self.dec.decode_decision(&mut self.ctxs.ref_idx_lx[slot])?
            } else {
                self.dec.decode_bypass()?
            };
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Decode `mvp_l0_flag[x0][y0]` / `mvp_l1_flag[x0][y0]` per Table 132
    /// — FL `cMax = 1`, a single ctx-coded bin with `ctxInc = 0`. Per
    /// Table 51 the slot is `init_type`. The returned flag is the AMVP
    /// candidate-list index in `0..=1`.
    pub fn read_mvp_lx_flag(&mut self) -> Result<u32> {
        let _ = ctx_inc_mvp_lx_flag();
        let slot = (self.ctxs.init_type as usize).min(self.ctxs.mvp_lx_flag.len() - 1);
        let bit = self.dec.decode_decision(&mut self.ctxs.mvp_lx_flag[slot])?;
        Ok(bit)
    }

    /// Decode `bcw_idx[x0][y0]` per §7.3.10.5 / Table 91 / Table 132.
    ///
    /// TR binarisation (`cMax = NoBackwardPredFlag ? 4 : 2`,
    /// `cRiceParam = 0`): only bin 0 is context-coded against the
    /// Table 91 slot `init_type - 1` (initType 1 → ctxIdx 0,
    /// initType 2 → ctxIdx 1) with `ctxInc = 0`; the remaining TR bins
    /// are bypass-coded. When `cMax == 0` no bins are read and the
    /// value is 0 (the `NoBackwardPredFlag == 0 && cMax == 2` case is
    /// the common B-slice path; with backward prediction absent
    /// `cMax = 4`).
    ///
    /// The caller is responsible for gating this read behind the
    /// §7.3.10.5 conditional (`sps_bcw_enabled_flag &&
    /// inter_pred_idc == PRED_BI && no per-list weighted-prediction
    /// flags set on the chosen reference indices && cbWidth * cbHeight
    /// >= 256`). When the gate is closed `bcw_idx` is inferred 0 per
    /// §7.4.12.5 (the caller skips the read and assigns 0 directly —
    /// the existing per-block default in [`crate::ctu`] and
    /// [`crate::affine_merge`] already pin `bcw_idx == 0` on inferred
    /// paths).
    ///
    /// Returns the decoded `bcw_idx` value in `0..=cMax`. The caller
    /// maps the value into the eq. 981 BCW weight lookup
    /// `bcwWLut[k] = {4, 5, 3, 10, -2}` (see the `inter::bcw_lut`
    /// note in the round-29 work).
    pub fn read_bcw_idx(&mut self, no_backward_pred_flag: bool) -> Result<u32> {
        let cmax = if no_backward_pred_flag { 4u32 } else { 2u32 };
        if cmax == 0 {
            return Ok(0);
        }
        // Bin 0 — context-coded against Table 91, slot
        // `init_type - 1`. Per Table 132 the ctxInc is fixed 0; the
        // `ctx_inc_bcw_idx` helper enforces this via debug_assert.
        let block = (self.ctxs.init_type as usize).saturating_sub(1);
        let n = self.ctxs.bcw_idx.len();
        let inc = ctx_inc_bcw_idx(0) as usize;
        let slot = (block + inc).min(n - 1);
        let bit0 = self.dec.decode_decision(&mut self.ctxs.bcw_idx[slot])?;
        if bit0 == 0 {
            return Ok(0);
        }
        // Bins 1..cMax — all bypass per Table 132. TR with
        // cRiceParam = 0: a `0` terminates the truncated-unary
        // sequence; reaching `cMax - 1` ones implies the value is
        // exactly `cMax` (the truncation point — no trailing zero
        // sent).
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Read `bcw_idx[x0][y0]` *with the §7.3.10.5 gate evaluated for
    /// you*: when [`BcwIdxGate::is_open`] is true the reader is invoked
    /// against the supplied `no_backward_pred_flag` (so the TR uses
    /// `cMax = NoBackwardPredFlag ? 4 : 2`); otherwise the syntax
    /// element is not signalled and the inferred value 0 is returned
    /// (per §7.4.12.5 "When `bcw_idx[ x0 ][ y0 ]` is not present, it is
    /// inferred to be equal to 0").
    ///
    /// This is the fuse the round-126 reader-side note called out: the
    /// CTU walker fills in a [`BcwIdxGate`] from live per-CB state
    /// (`(sps_bcw_enabled, inter_pred_idc, luma_weight_lX,
    /// chroma_weight_lX, cb_w * cb_h)`), this routine decides whether to
    /// pull bins, and the returned value drops straight into
    /// [`MvField::bcw_idx`].
    ///
    /// Returns the decoded (or inferred) `bcw_idx` value. The caller
    /// is responsible for broadcasting the value across every 4x4 block
    /// the CU covers (the existing CTU writer in [`crate::ctu`] does
    /// this for the merge path; the non-merge inter path consumes this
    /// helper).
    pub fn read_bcw_idx_gated(&mut self, gate: BcwIdxGate) -> Result<u32> {
        if !gate.is_open() {
            return Ok(0);
        }
        self.read_bcw_idx(gate.no_backward_pred_flag)
    }

    /// Convenience wrapper around [`Self::read_bcw_idx_gated`] that
    /// also writes the decoded value into the supplied
    /// [`MvField::bcw_idx`] slot in place. Returns the value written
    /// (for assertion / RDO bookkeeping). This is the spec's "set
    /// `BcwIdx[x0][y0] = bcw_idx[x0][y0]`" assignment from §7.4.12.5 +
    /// the §8.5.2.1 final paragraph (the latter pins `bcwIdx = 0` when
    /// the spec's symmetric / parallel-merge collapse fires; that
    /// collapse is the CTU walker's responsibility — this helper only
    /// handles the per-CU read / infer step).
    pub fn read_bcw_idx_into(&mut self, gate: BcwIdxGate, mvf: &mut MvField) -> Result<u32> {
        let v = self.read_bcw_idx_gated(gate)?;
        mvf.bcw_idx = v as u8;
        Ok(v)
    }

    /// Decode `merge_subblock_flag[x0][y0]` per §7.3.11.7 / Table 107 /
    /// Table 132.
    ///
    /// Binarisation: FL `cMax = 1` — a single ctx-coded bin per Table
    /// 132. The ctx-slot is `(init_type - 1) * 3 + ctxInc` with the
    /// ctxInc derived by [`ctx_inc_merge_subblock_flag`] (§9.3.4.2.2 /
    /// eq. 1551 with the Table 133 merge-side row
    /// `cond{L,A} = MergeSubblockFlag[{L,A}] || InterAffineFlag[{L,A}]`).
    /// Returns the decoded flag as a `bool`.
    ///
    /// **The caller is responsible for the §7.3.11.7 size gate**
    /// (`MaxNumSubblockMergeCand > 0 && cbW >= 8 && cbH >= 8`). When
    /// the gate is closed, `merge_subblock_flag` is inferred to 0
    /// per §7.4.12.7 and this reader must NOT be invoked. Likewise the
    /// reader assumes the slice is non-I (initType ∈ {1, 2}); merge
    /// data is never signalled in I slices.
    pub fn read_merge_subblock_flag(
        &mut self,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) -> Result<bool> {
        let inc = ctx_inc_merge_subblock_flag(
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        ) as usize;
        // Table 107: 6 entries split as initType 1 → slots 0..2, initType
        // 2 → slots 3..5 (per Table 51). Indexed as `(init_type - 1) * 3
        // + ctxInc`.
        let init_off = (self.ctxs.init_type as usize).saturating_sub(1) * 3;
        let n = self.ctxs.merge_subblock_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = self
            .dec
            .decode_decision(&mut self.ctxs.merge_subblock_flag[slot])?;
        Ok(bit == 1)
    }

    /// Decode `merge_subblock_idx[x0][y0]` per §7.3.11.7 / Table 108 /
    /// Table 132.
    ///
    /// Binarisation: TR with `cMax = MaxNumSubblockMergeCand − 1`,
    /// `cRiceParam = 0`. Bin 0 is ctx-coded against the Table 108 slot
    /// `init_type - 1` (initType 1 → ctxIdx 0, initType 2 → ctxIdx 1)
    /// with `ctxInc = 0` per Table 132; bins 1.. (only present when
    /// `MaxNumSubblockMergeCand ≥ 3`) are bypass-coded.
    ///
    /// `max_num_subblock_merge_cand` is `MaxNumSubblockMergeCand` per
    /// §7.4.3.4 eq. 85 (clipped to `[0, 5]`). §7.3.11.7 only emits this
    /// syntax element when `MaxNumSubblockMergeCand > 1`; with
    /// `max_num_subblock_merge_cand ≤ 1` the reader returns 0 without
    /// consuming a bit (matching the §7.4.12.7 inference). Returns the
    /// decoded sub-block-merge-candidate index in `0..=cMax`.
    pub fn read_merge_subblock_idx(&mut self, max_num_subblock_merge_cand: u32) -> Result<u32> {
        if max_num_subblock_merge_cand <= 1 {
            return Ok(0);
        }
        let cmax = max_num_subblock_merge_cand - 1;
        // Bin 0 — context-coded against Table 108, slot `init_type - 1`.
        // Per Table 132 the ctxInc is fixed 0.
        let _ = ctx_inc_merge_subblock_idx();
        let block = (self.ctxs.init_type as usize).saturating_sub(1);
        let n = self.ctxs.merge_subblock_idx.len();
        let slot = block.min(n - 1);
        let bin0 = self
            .dec
            .decode_decision(&mut self.ctxs.merge_subblock_idx[slot])?;
        if bin0 == 0 {
            return Ok(0);
        }
        // Bypass tail.
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Round-152 — Decode `inter_affine_flag[x0][y0]` per §7.3.11.7 /
    /// Table 84 / Table 132.
    ///
    /// Binarisation: FL `cMax = 1` — a single ctx-coded bin per Table
    /// 132. The ctx-slot is `(init_type - 1) * 3 + ctxInc` with the
    /// ctxInc derived by [`ctx_inc_inter_affine_flag`] (§9.3.4.2.2 /
    /// eq. 1551 with the Table 133 row whose `condL` / `condA` rules
    /// are identical to `merge_subblock_flag`:
    /// `cond{L,A} = MergeSubblockFlag[{L,A}] || InterAffineFlag[{L,A}]`).
    /// Returns the decoded flag as a `bool`.
    ///
    /// **The caller is responsible for the §7.3.11.7 gates**:
    /// `sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16` AND
    /// the surrounding `general_merge_flag == 0` (`inter_affine_flag` is
    /// only parsed on the non-merge inter branch). When any gate is
    /// closed the syntax element is not present and §7.4.12.7 infers
    /// it to 0 — this reader must NOT be invoked. Likewise the reader
    /// assumes the slice is non-I (initType ∈ {1, 2}); affine flags are
    /// never signalled in I slices.
    pub fn read_inter_affine_flag(
        &mut self,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) -> Result<bool> {
        let inc = ctx_inc_inter_affine_flag(
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        ) as usize;
        // Table 84: 6 entries split as initType 1 → slots 0..2, initType
        // 2 → slots 3..5 (per Table 51). Indexed as `(init_type - 1) * 3
        // + ctxInc`.
        let init_off = (self.ctxs.init_type as usize).saturating_sub(1) * 3;
        let n = self.ctxs.inter_affine_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = self
            .dec
            .decode_decision(&mut self.ctxs.inter_affine_flag[slot])?;
        Ok(bit == 1)
    }

    /// Round-159 — Decode `cu_affine_type_flag[x0][y0]` per §7.3.11.7 /
    /// Table 85 / Table 132.
    ///
    /// Binarisation: FL `cMax = 1` — a single ctx-coded bin per Table
    /// 132. The per-initType ctx-slot is `init_type - 1` (initType 1 →
    /// slot 0, initType 2 → slot 1); the ctxInc derivation per Table 132
    /// is the deterministic `0` (no §9.3.4.2.2 neighbourhood lookup
    /// applies — the spec entry simply lists "0" for this syntax
    /// element). Returns the decoded flag value.
    ///
    /// The flag drives §8.5.5.2's `MotionModelIdc` derivation
    /// (eq. 160 — `MotionModelIdc = inter_affine_flag + cu_affine_type_flag`):
    /// * `cu_affine_type_flag == 0` → `MotionModelIdc = 1` (4-parameter
    ///   affine, 2 CPMVs at corners A / B).
    /// * `cu_affine_type_flag == 1` → `MotionModelIdc = 2` (6-parameter
    ///   affine, 3 CPMVs at corners A / B / C).
    ///
    /// **The caller is responsible for the §7.3.11.7 gates**:
    /// `sps_6param_affine_enabled_flag && inter_affine_flag[x0][y0] == 1`
    /// (the outer affine gate `sps_affine_enabled_flag && cbWidth >= 16
    /// && cbHeight >= 16` is already implicit because `inter_affine_flag`
    /// itself is gated by it). When any gate is closed the syntax
    /// element is not present and §7.4.12.7 infers it to 0 — this reader
    /// must NOT be invoked in that case. Likewise the reader assumes the
    /// slice is non-I (initType ∈ {1, 2}); the affine syntax is never
    /// signalled in I slices.
    pub fn read_cu_affine_type_flag(&mut self) -> Result<bool> {
        // Table 85: 2 entries — initType 1 → slot 0, initType 2 → slot 1.
        // Per Table 132 / Table 133 the ctxInc derivation is the
        // deterministic `0`, so no neighbour inputs are required. We
        // still route through `ctx_inc_cu_affine_type_flag` for spec
        // traceability and so a future Table 133 amendment that
        // introduces a non-trivial derivation is caught in one place.
        debug_assert!(
            self.ctxs.init_type >= 1,
            "cu_affine_type_flag is not signalled in I slices"
        );
        let inc = ctx_inc_cu_affine_type_flag() as usize;
        let n = self.ctxs.cu_affine_type_flag.len() - 1;
        let slot = ((self.ctxs.init_type as usize).saturating_sub(1) + inc).min(n);
        let bit = self
            .dec
            .decode_decision(&mut self.ctxs.cu_affine_type_flag[slot])?;
        Ok(bit == 1)
    }

    /// Round-164 — §7.3.11.7 non-merge inter CU affine-syntax dispatcher.
    ///
    /// Composes the round-152 [`Self::read_inter_affine_flag`] and the
    /// round-159 [`Self::read_cu_affine_type_flag`] CABAC readers into
    /// one entry point that mirrors the spec's `coding_unit()` text on
    /// the **non-merge** inter branch (`general_merge_flag == 0` /
    /// `cu_skip_flag == 0`). It is intentionally pure-bitstream — no
    /// reconstruction-side state is touched and no encoder mirror is
    /// invoked from here; the helper merely walks the two syntax
    /// elements and returns the §8.5.5.2 eq. 160
    /// `MotionModelIdc = inter_affine_flag + cu_affine_type_flag`
    /// derivation alongside the raw bit values for the caller to fold
    /// into the per-CB affine-grid record.
    ///
    /// The §7.3.11.7 control flow this helper implements (simplified
    /// to the affine portion):
    ///
    /// ```text
    /// /* outer affine gate */
    /// if (sps_affine_enabled_flag &&
    ///     cbWidth >= 16 && cbHeight >= 16)
    ///   inter_affine_flag[x0][y0]            ae(v)
    /// /* inner 6-param gate */
    /// if (sps_6param_affine_enabled_flag &&
    ///     inter_affine_flag[x0][y0] == 1)
    ///   cu_affine_type_flag[x0][y0]          ae(v)
    /// ```
    ///
    /// When either gate is closed the corresponding syntax element is
    /// not present and §7.4.12.7 infers it to 0; the helper records the
    /// inferred value(s) and returns `MotionModel::Translational` (the
    /// inferred `MotionModelIdc == 0`).
    ///
    /// **Caller responsibility (the outer inter-branch gates).** The
    /// helper assumes the surrounding non-merge inter gate is open —
    /// i.e. the caller has already established:
    ///
    /// * the slice is non-I (`init_type >= 1` — affine syntax is never
    ///   signalled in I slices), AND
    /// * the parser is on the `general_merge_flag == 0 &&
    ///   cu_skip_flag == 0` branch of §7.3.11.5.
    ///
    /// In particular the helper does **not** parse `cu_skip_flag`,
    /// `pred_mode_flag`, `general_merge_flag`, `inter_pred_idc`, MVD,
    /// `ref_idx`, `mvp_lX_flag`, `bcw_idx`, or `cu_qp_delta` — those
    /// belong to the broader non-merge inter CU walker (a separate
    /// follow-up) and the affine syntax sits inside that walker, not
    /// in place of it.
    ///
    /// Returns a [`NonMergeInterAffineDecision`] carrying the raw flag
    /// values (with §7.4.12.7 inferences applied) plus the typed
    /// [`MotionModel`] folded via [`crate::affine::derive_motion_model_idc`].
    pub fn read_non_merge_inter_affine(
        &mut self,
        gate: &NonMergeInterAffineGate,
    ) -> Result<NonMergeInterAffineDecision> {
        // §7.4.12.7 inference defaults — overwritten below only when the
        // matching gate opens.
        let mut inter_affine_flag = false;
        let mut cu_affine_type_flag = false;

        // Outer affine gate (§7.3.11.7):
        //   sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16
        if gate.outer_affine_gate_open() {
            inter_affine_flag = self.read_inter_affine_flag(
                gate.left_merge_subblock,
                gate.left_inter_affine,
                gate.left_available,
                gate.above_merge_subblock,
                gate.above_inter_affine,
                gate.above_available,
            )?;
        }

        // Inner 6-param gate (§7.3.11.7):
        //   sps_6param_affine_enabled_flag && inter_affine_flag == 1
        if gate.inner_6param_gate_open(inter_affine_flag) {
            cu_affine_type_flag = self.read_cu_affine_type_flag()?;
        }

        let motion_model =
            crate::affine::derive_motion_model_idc(inter_affine_flag, cu_affine_type_flag);

        Ok(NonMergeInterAffineDecision {
            inter_affine_flag,
            cu_affine_type_flag,
            motion_model,
        })
    }

    /// Round-193 — Decode `amvr_flag[x0][y0]` per §7.3.10.10 / Table
    /// 89 / Table 132.
    ///
    /// Binarisation: FL `cMax = 1` — a single ctx-coded bin per Table
    /// 132. The Table 89 ctx-slot is `(init_type - 1) * 2 + ctxInc`
    /// with `ctxInc = inter_affine_flag ? 1 : 0` derived via
    /// [`crate::amvr::ctx_inc_amvr_flag`]. Returns the decoded flag as
    /// a `bool` (`false` ⇒ 1/4-luma resolution, `true` ⇒ extended
    /// resolution further specified by `amvr_precision_idx`).
    ///
    /// **The caller is responsible for the §7.3.10.10 outer gate**
    /// ([`AmvrGate::is_open`]). When the gate is closed
    /// `amvr_flag` is inferred per §7.4.12.7 (1 for `MODE_IBC`, 0
    /// otherwise) and this reader must NOT be invoked. The IBC branch
    /// has its own bitstream path that skips `amvr_flag` entirely and
    /// reads `amvr_precision_idx` directly.
    ///
    /// The reader assumes the slice is non-I (`init_type ∈ {1, 2}`);
    /// AMVR is never signalled in I slices because the non-merge
    /// inter branch is unreachable there.
    pub fn read_amvr_flag(&mut self, inter_affine_flag: bool) -> Result<bool> {
        debug_assert!(
            self.ctxs.init_type >= 1,
            "amvr_flag is not signalled in I slices (non-merge inter branch is unreachable)"
        );
        let inc = crate::amvr::ctx_inc_amvr_flag(inter_affine_flag, false) as usize;
        // Table 89: 4 entries split as initType 1 → slots 0..1,
        // initType 2 → slots 2..3 (per Table 51). Indexed as
        // `(init_type - 1) * 2 + ctxInc`.
        let init_off = (self.ctxs.init_type as usize).saturating_sub(1) * 2;
        let n = self.ctxs.amvr_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = self.dec.decode_decision(&mut self.ctxs.amvr_flag[slot])?;
        Ok(bit == 1)
    }

    /// Round-193 — Decode `amvr_precision_idx[x0][y0]` per §7.3.10.10
    /// / Table 90 / Table 132.
    ///
    /// Binarisation: TR with `cMax = (inter_affine_flag == 0 &&
    /// !mode_ibc) ? 2 : 1`, `cRiceParam = 0`. Both bins are
    /// ctx-coded:
    ///
    /// * Bin 0 ctx-slot: `init_type * 3 + ctxInc` with `ctxInc =
    ///   (mode_ibc) ? 1 : (inter_affine_flag == 0 ? 0 : 2)` per
    ///   [`crate::amvr::ctx_inc_amvr_precision_idx`].
    /// * Bin 1 ctx-slot: `init_type * 3 + 1` per
    ///   [`crate::amvr::ctx_inc_amvr_precision_idx_bin1`] — the
    ///   deterministic Table 132 entry `1`. Only the regular AMVR
    ///   path (`cMax = 2`) reaches bin 1; affine and IBC truncate at
    ///   bin 0.
    ///
    /// Returns the decoded value in `0..=cMax`. The caller maps the
    /// triple `(amvr_flag, value, inter_affine_flag / mode_ibc)`
    /// through [`crate::amvr::AmvrShift::for_inter`] /
    /// [`crate::amvr::AmvrShift::for_affine`] /
    /// [`crate::amvr::AmvrShift::for_ibc`] to get the §7.4.11.6
    /// `AmvrShift` per Table 16, then applies it via
    /// [`crate::amvr::apply_amvr_shift`].
    ///
    /// **The caller is responsible for the §7.3.10.10 gate**: this
    /// reader must NOT be invoked when `amvr_flag == 0` on the
    /// non-merge inter branch (the syntax element is not present and
    /// §7.4.12.7 infers it to 0), and must NOT be invoked on the IBC
    /// branch when `MvdL0[x0][y0][0] == 0 && MvdL0[x0][y0][1] == 0`
    /// (the §7.3.10.5 IBC AMVR cascade closes).
    pub fn read_amvr_precision_idx(
        &mut self,
        inter_affine_flag: bool,
        mode_ibc: bool,
    ) -> Result<u32> {
        let cmax = crate::amvr::amvr_precision_idx_c_max(inter_affine_flag, mode_ibc);
        let init_off = self.ctxs.init_type as usize * 3;
        let n = self.ctxs.amvr_precision_idx.len() - 1;
        // Bin 0 — ctx-coded.
        let inc0 = crate::amvr::ctx_inc_amvr_precision_idx(inter_affine_flag, mode_ibc) as usize;
        let slot0 = (init_off + inc0).min(n);
        let bit0 = self
            .dec
            .decode_decision(&mut self.ctxs.amvr_precision_idx[slot0])?;
        if bit0 == 0 {
            return Ok(0);
        }
        if cmax < 2 {
            // Truncation point — affine / IBC stop after bin 0 = 1.
            return Ok(1);
        }
        // Bin 1 — ctx-coded against the deterministic Table 132 slot
        // `init_type * 3 + 1` (per Table 132 bin 1 always uses
        // `ctxInc = 1`).
        let inc1 = crate::amvr::ctx_inc_amvr_precision_idx_bin1() as usize;
        let slot1 = (init_off + inc1).min(n);
        let bit1 = self
            .dec
            .decode_decision(&mut self.ctxs.amvr_precision_idx[slot1])?;
        // TR with cMax = 2: bin 0 = 1, bin 1 = 0 ⇒ value 1; bin 0 = 1,
        // bin 1 = 1 ⇒ value 2 (truncation, no trailing zero).
        Ok(if bit1 == 0 { 1 } else { 2 })
    }

    /// Round-193 — §7.3.10.10 AMVR dispatcher for the non-merge inter
    /// branch (not IBC; see [`Self::read_amvr_precision_idx`] for the
    /// standalone IBC AMVR read).
    ///
    /// Walks the §7.3.10.10 conditional:
    ///
    /// ```text
    /// if( amvr-gate-open )
    ///   amvr_flag = read_amvr_flag( inter_affine_flag )
    ///   if( amvr_flag )
    ///     amvr_precision_idx = read_amvr_precision_idx( inter_affine_flag, false )
    /// ```
    ///
    /// Returns `(amvr_flag, amvr_precision_idx, AmvrShift)`. When the
    /// gate is closed the §7.4.12.7 inferences apply (regular /
    /// affine path ⇒ `amvr_flag = 0`, `amvr_precision_idx = 0`,
    /// `AmvrShift = 2` for the default 1/4-luma resolution).
    ///
    /// The returned [`crate::amvr::AmvrShift`] is already folded
    /// through [`crate::amvr::AmvrShift::for_inter`] or
    /// [`crate::amvr::AmvrShift::for_affine`] per `gate.inter_affine_flag`
    /// — the caller passes it straight to [`crate::amvr::apply_amvr_shift`]
    /// on each per-list (or per-CP) MVD.
    pub fn read_amvr_inter_gated(
        &mut self,
        gate: &AmvrGate,
    ) -> Result<(bool, u32, crate::amvr::AmvrShift)> {
        if !gate.is_open() {
            // §7.4.12.7: amvr_flag inferred to 0 on the non-IBC path,
            // amvr_precision_idx inferred to 0. AmvrShift defaults to
            // 1/4-luma (= 2) per the `amvr_flag = 0` rows of Table 16.
            return Ok((false, 0, crate::amvr::AmvrShift(2)));
        }
        let amvr_flag = self.read_amvr_flag(gate.inter_affine_flag)?;
        if !amvr_flag {
            // amvr_precision_idx is not present per §7.4.12.7.
            return Ok((false, 0, crate::amvr::AmvrShift(2)));
        }
        let amvr_precision_idx = self.read_amvr_precision_idx(gate.inter_affine_flag, false)?;
        let shift = if gate.inter_affine_flag {
            crate::amvr::AmvrShift::for_affine(amvr_flag, amvr_precision_idx)
        } else {
            crate::amvr::AmvrShift::for_inter(amvr_flag, amvr_precision_idx)
        };
        Ok((amvr_flag, amvr_precision_idx, shift))
    }

    /// Decode `merge_gpm_partition_idx[x0][y0]` per Table 132 — FL
    /// binarisation with `cMax = 63` (six bypass-coded bins, MSB first).
    /// Returns the decoded value in `0..=63`.
    fn read_merge_gpm_partition_idx(&mut self) -> Result<u32> {
        let mut val = 0u32;
        for _ in 0..6 {
            let bit = self.dec.decode_bypass()? as u32;
            val = (val << 1) | bit;
        }
        Ok(val)
    }

    /// Decode `merge_gpm_idx0[x0][y0]` per Table 132 — TR binarisation
    /// with `cMax = MaxNumGpmMergeCand − 1` and `cRiceParam = 0`. Bin 0
    /// is ctx-coded against the Table 109 `merge_idx` slot (initType-
    /// indexed); subsequent bins are bypass-coded. Returns the decoded
    /// index in `0..=cMax`.
    fn read_merge_gpm_idx0(&mut self, max_gpm: u32) -> Result<u32> {
        if max_gpm < 2 {
            return Ok(0);
        }
        let cmax = max_gpm - 1;
        let init_type_offset = self.ctxs.init_type as usize;
        let n = self.ctxs.merge_idx.len() - 1;
        let ctx_idx = init_type_offset.min(n);
        let bit0 = self
            .dec
            .decode_decision(&mut self.ctxs.merge_idx[ctx_idx])?;
        if bit0 == 0 {
            return Ok(0);
        }
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// Decode `merge_gpm_idx1[x0][y0]` per Table 132 — TR binarisation
    /// with `cMax = MaxNumGpmMergeCand − 2` and `cRiceParam = 0`. Bin 0
    /// is ctx-coded against the same Table 109 slot as
    /// `merge_gpm_idx0`; subsequent bins are bypass-coded. Returns the
    /// decoded index in `0..=cMax`. The §8.5.4.2 eq. 647 increment past
    /// `merge_gpm_idx0` is applied later by [`crate::gpm::derive_gpm_mn`].
    fn read_merge_gpm_idx1(&mut self, max_gpm: u32) -> Result<u32> {
        if max_gpm < 3 {
            return Ok(0);
        }
        let cmax = max_gpm - 2;
        let init_type_offset = self.ctxs.init_type as usize;
        let n = self.ctxs.merge_idx.len() - 1;
        let ctx_idx = init_type_offset.min(n);
        let bit0 = self
            .dec
            .decode_decision(&mut self.ctxs.merge_idx[ctx_idx])?;
        if bit0 == 0 {
            return Ok(0);
        }
        let mut val = 1u32;
        while val < cmax {
            let bit = self.dec.decode_bypass()?;
            if bit == 0 {
                break;
            }
            val += 1;
        }
        Ok(val)
    }

    /// `transform_tree() + transform_unit()` walk for a **non-skip
    /// inter** CU whose `cu_coded_flag == 1` (§7.3.11.5 → §7.3.11.9 →
    /// §7.3.11.10, `treeType == SINGLE_TREE`, `MODE_INTER`).
    ///
    /// Scope: single transform block — `cbWidth <= MaxTbSizeY &&
    /// cbHeight <= MaxTbSizeY`, `cu_sbt_flag == 0`, `IspSplit ==
    /// NO_SPLIT` (the affine / SBT / multi-TB-per-CU tilings are the
    /// `transform_tree()` recursion and SBT split, which are deferred).
    /// Within that scope the §7.3.11.9 recursion collapses to a single
    /// `transform_unit()` call.
    ///
    /// The §7.3.11.10 syntax differs from the intra path in the luma
    /// CBF read condition only: for `MODE_INTER` (no SBT, no ISP), the
    /// `tu_y_coded_flag` element is present **only** when
    /// `chromaAvailable && (tu_cb_coded_flag || tu_cr_coded_flag)` or
    /// the CB exceeds `MaxTbSizeY` (the `MODE_INTRA` term of the spec's
    /// condition is false). When the element is absent it is inferred
    /// to 1 (§7.4.12.10: `cu_coded_flag == 1`, no SBT, no ISP →
    /// inferred 1). The chroma CBFs, `cu_qp_delta`,
    /// `cu_chroma_qp_offset_*` and the residual coefficient walk are
    /// otherwise identical to the intra single-TB path.
    /// r443 — §7.3.11.9 `transform_tree()` MaxTbSizeY tiling for an
    /// inter / IBC CB whose luma dims exceed `MaxTbSizeY`: the
    /// vertical-first halving recursion yields raster-ordered
    /// ≤MaxTbSizeY leaves, and each leaf runs the §7.3.11.10
    /// `transform_unit()` reads — per-TU chroma CBFs, an ALWAYS-coded
    /// `tu_y_coded_flag` (the `CbWidth > MaxTbSizeY ||
    /// CbHeight > MaxTbSizeY` presence arm), the once-per-CU
    /// `cu_qp_delta` / `cu_chroma_qp_offset` (their gates open on the
    /// literal `CbWidth > 64 || CbHeight > 64` arm or on a coded flag of
    /// the TU at hand), the per-TU
    /// `tu_joint_cbcr_residual_flag`, and the per-TB residual walks.
    /// At the 32-sample transform limit even tiled luma blocks
    /// can signal transform skip. Test the gate on each component.
    fn decode_inter_transform_tree_tiled(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        is_intra: bool,
    ) -> Result<()> {
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            2 => (2u32, 1u32),
            3 => (1, 1),
            _ => (2, 2),
        };
        let tiles = crate::transform::transform_tree_tiles(
            info.cb_width,
            info.cb_height,
            self.tools.max_tb_size_y,
        );
        let chroma_available =
            self.tools.chroma_format_idc != 0 && self.tree != TreeType::DualTreeLuma;
        let mut qp_delta_done = self.tools.cu_qp_delta_already_coded;
        // Chroma-offset QGs are armed per CU on this walker (matching
        // the single-TU inter path): the first eligible TU reads the
        // pair, later TUs of the CU inherit it.
        let mut chroma_off_done = false;
        for t in &tiles {
            let mut tu = InterTu {
                x: t.x,
                y: t.y,
                w: t.w,
                h: t.h,
                ..InterTu::default()
            };
            if chroma_available {
                tu.tu_cb_coded = read_tu_cb_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_chroma=*/ false,
                )?;
                tu.tu_cr_coded = read_tu_cr_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_chroma=*/ false,
                    tu.tu_cb_coded,
                )?;
            }
            // §7.3.11.10 — tu_y_coded_flag is PRESENT on every tiled
            // TU (the CbWidth/CbHeight > MaxTbSizeY presence arm).
            tu.tu_y_coded = read_tu_y_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_y=*/ false,
                /*isp_split=*/ false,
                /*prev_tu_cbf_y=*/ false,
            )?;
            // §7.3.11.10 — the cu_qp_delta / cu_chroma_qp_offset gates
            // open on `CbWidth > 64 || CbHeight > 64` (a literal 64, NOT
            // MaxTbSizeY) or on a coded flag of THIS TU: a 64-wide CU
            // tiled at MaxTbSizeY = 32 waits for its first TU with a
            // CBF (r453 — the old unconditional first-TU read desynced
            // every sps_max_luma_transform_size_64_flag = 0 wire).
            let big_cu = info.cb_width > 64 || info.cb_height > 64;
            let tu_chroma_cbf = chroma_available && (tu.tu_cb_coded || tu.tu_cr_coded);
            if self.tools.cu_qp_delta_enabled
                && !qp_delta_done
                && (big_cu || tu.tu_y_coded || tu_chroma_cbf)
            {
                info.cu_qp_delta_val = read_cu_qp_delta(self.dec, &mut self.ctxs.residual)?;
                info.cu_qp_delta_read = true;
                qp_delta_done = true;
            }
            if self.tools.cu_chroma_qp_offset_enabled
                && !self.tools.cu_chroma_qp_offset_already_coded
                && chroma_available
                && !chroma_off_done
                && (big_cu || tu_chroma_cbf)
            {
                let (flag, idx) = read_cu_chroma_qp_offset(
                    self.dec,
                    &mut self.ctxs.residual,
                    self.tools.chroma_qp_offset_list_len_minus1,
                )?;
                info.cu_chroma_qp_offset_flag = flag;
                info.cu_chroma_qp_offset_idx = idx;
                info.cu_chroma_qp_offset_read = true;
                chroma_off_done = true;
            }
            // §7.3.11.10 joint-CbCr gate: an intra TU reads the flag
            // when EITHER chroma CBF is set; an inter TU only when
            // both are.
            let joint_gate = if is_intra {
                tu.tu_cb_coded || tu.tu_cr_coded
            } else {
                tu.tu_cb_coded && tu.tu_cr_coded
            };
            if self.tools.joint_cbcr_enabled && chroma_available && joint_gate {
                tu.joint_cbcr = read_tu_joint_cbcr_residual_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    tu.tu_cb_coded,
                    tu.tu_cr_coded,
                )?;
            }
            tu.tu_c_res_mode = derive_tu_c_res_mode(tu.joint_cbcr, tu.tu_cb_coded, tu.tu_cr_coded);
            if tu.tu_y_coded {
                tu.transform_skip_luma = self.tools.transform_skip_enabled
                    && t.w.max(t.h) <= self.tools.max_ts_size
                    && crate::residual::read_transform_skip_flag(
                        self.dec,
                        &mut self.ctxs.residual,
                        0,
                    )?;
                tu.luma_levels =
                    if tu.transform_skip_luma && !self.tools.ts_residual_coding_disabled {
                        crate::residual::decode_ts_tb_coefficients_range(
                            self.dec,
                            &mut self.ctxs.residual,
                            t.w as usize,
                            t.h as usize,
                            0,
                            self.tools.ts_residual_coding_rice_idx,
                            false,
                            self.tools.rc_opts.log2_transform_range,
                        )?
                    } else {
                        decode_tb_coefficients_opts(
                            self.dec,
                            &mut self.ctxs.residual,
                            t.w as usize,
                            t.h as usize,
                            0,
                            self.tools.rc_opts,
                        )?
                        .0
                    };
            }
            let cw = (t.w / sub_w) as usize;
            let ch = (t.h / sub_h) as usize;
            if chroma_available && cw >= 2 && ch >= 2 {
                let ts_present_chroma = self.tools.transform_skip_enabled
                    && (cw as u32) <= self.tools.max_ts_size
                    && (ch as u32) <= self.tools.max_ts_size;
                for c_idx in [1u32, 2u32] {
                    let coded = if c_idx == 1 {
                        tu.tu_cb_coded
                    } else {
                        // §7.3.11.10 — the Cr block is absent when the
                        // joint flag says Cb's coded TB carries both.
                        tu.tu_cr_coded && !(tu.tu_cb_coded && tu.joint_cbcr)
                    };
                    if !coded {
                        continue;
                    }
                    let ts = if ts_present_chroma {
                        crate::residual::read_transform_skip_flag(
                            self.dec,
                            &mut self.ctxs.residual,
                            c_idx,
                        )?
                    } else {
                        false
                    };
                    let levels = if ts && !self.tools.ts_residual_coding_disabled {
                        crate::residual::decode_ts_tb_coefficients_range(
                            self.dec,
                            &mut self.ctxs.residual,
                            cw,
                            ch,
                            c_idx,
                            self.tools.ts_residual_coding_rice_idx,
                            /*bdpcm=*/ false,
                            self.tools.rc_opts.log2_transform_range,
                        )?
                    } else {
                        decode_tb_coefficients_opts(
                            self.dec,
                            &mut self.ctxs.residual,
                            cw,
                            ch,
                            c_idx,
                            self.tools.rc_opts,
                        )?
                        .0
                    };
                    if c_idx == 1 {
                        tu.transform_skip_cb = ts;
                        tu.cb_levels = levels;
                    } else {
                        tu.transform_skip_cr = ts;
                        tu.cr_levels = levels;
                    }
                }
            }
            // Aggregate CU-level markers (deblock records + the
            // walker's "has coded residual" consumers).
            info.tu_y_coded_flag |= tu.tu_y_coded;
            info.tu_cb_coded_flag |= tu.tu_cb_coded;
            info.tu_cr_coded_flag |= tu.tu_cr_coded;
            residual.inter_tus.push(tu);
        }
        Ok(())
    }

    /// r449 — §7.3.11.9 SBT arm of `transform_tree()`: the CU splits
    /// into two sub-TUs at the [`crate::transform::sbt_geometry`]
    /// boundary. The `pos_flag`-selected zero TU consumes NO syntax
    /// (every CBF inferred 0 per §7.4.12.5 / §7.4.12.10); the residual
    /// TU reads its chroma CBFs, the §7.4.12.10-conditioned luma CBF
    /// (present only when a chroma CBF is set, else inferred 1), the
    /// QG `cu_qp_delta` / chroma-offset elements, the joint-CbCr flag,
    /// and the coefficient blocks at the SUB-TU dims — luma through
    /// the §7.3.11.11 SBT 32 → 16 zero-out arms, transform-skip never
    /// present (`!cu_sbt_flag` in every TS gate).
    fn decode_inter_transform_unit_sbt(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
    ) -> Result<()> {
        let geo = crate::transform::sbt_geometry(
            info.cb_width,
            info.cb_height,
            info.cu_sbt_quad_flag,
            info.cu_sbt_horizontal_flag,
            info.cu_sbt_pos_flag,
        );
        let res_w = geo.res_w as usize;
        let res_h = geo.res_h as usize;
        let chroma = self.tools.chroma_format_idc != 0;
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            0 => (1usize, 1usize),
            1 => (2, 2),
            2 => (2, 1),
            3 => (1, 1),
            _ => {
                return Err(Error::invalid(
                    "h266 leaf CU: unknown sps_chroma_format_idc value",
                ));
            }
        };
        // An inter CU never walks DUAL_TREE_LUMA.
        let chroma_available = chroma && self.tree != TreeType::DualTreeLuma;
        if chroma_available {
            info.tu_cb_coded_flag = read_tu_cb_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_chroma=*/ false,
            )?;
            info.tu_cr_coded_flag = read_tu_cr_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_chroma=*/ false,
                info.tu_cb_coded_flag,
            )?;
        }
        let chroma_cbf = info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        info.tu_y_coded_flag = if chroma_available && chroma_cbf {
            read_tu_y_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_y=*/ false,
                /*isp_split=*/ false,
                /*prev_tu_cbf_y=*/ false,
            )?
        } else {
            // §7.4.12.10 — cu_coded_flag == 1 and this is the SBT
            // residual TU.
            true
        };
        let any_cbf = info.tu_y_coded_flag || chroma_cbf;
        if self.tools.cu_qp_delta_enabled && !self.tools.cu_qp_delta_already_coded && any_cbf {
            info.cu_qp_delta_val = read_cu_qp_delta(self.dec, &mut self.ctxs.residual)?;
            info.cu_qp_delta_read = true;
        }
        if self.tools.cu_chroma_qp_offset_enabled
            && !self.tools.cu_chroma_qp_offset_already_coded
            && chroma_available
            && chroma_cbf
        {
            let (flag, idx) = read_cu_chroma_qp_offset(
                self.dec,
                &mut self.ctxs.residual,
                self.tools.chroma_qp_offset_list_len_minus1,
            )?;
            info.cu_chroma_qp_offset_flag = flag;
            info.cu_chroma_qp_offset_idx = idx;
            info.cu_chroma_qp_offset_read = true;
        }
        if self.tools.joint_cbcr_enabled
            && chroma_available
            && info.tu_cb_coded_flag
            && info.tu_cr_coded_flag
        {
            info.tu_joint_cbcr_residual_flag = read_tu_joint_cbcr_residual_flag(
                self.dec,
                &mut self.ctxs.residual,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
            )?;
        }
        info.tu_c_res_mode = derive_tu_c_res_mode(
            info.tu_joint_cbcr_residual_flag,
            info.tu_cb_coded_flag,
            info.tu_cr_coded_flag,
        );
        if info.tu_y_coded_flag {
            let levels = crate::residual::decode_tb_coefficients_opts_sbt(
                self.dec,
                &mut self.ctxs.residual,
                res_w,
                res_h,
                0,
                self.tools.rc_opts,
                /*sbt_luma=*/ true,
                /*mts_enabled=*/ self.tools.mts_enabled,
            )?
            .0;
            residual.luma_levels = levels;
        }
        self.read_inter_chroma_residual(
            info,
            residual,
            res_w,
            res_h,
            sub_w,
            sub_h,
            chroma_available,
        )?;
        Ok(())
    }

    fn decode_inter_transform_unit(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
    ) -> Result<()> {
        let cb_w = info.cb_width as usize;
        let cb_h = info.cb_height as usize;
        // r443 — §7.3.11.9 multi-TB tiling: a CB exceeding MaxTbSizeY
        // splits into ≤MaxTbSizeY transform units (vertical-first
        // halving of the longer oversized dimension), each with its
        // own §7.3.11.10 CBF / joint-CbCr / residual reads.
        if info.cb_width > self.tools.max_tb_size_y || info.cb_height > self.tools.max_tb_size_y {
            info.cu_act_enabled_flag = self.read_act_flag()?;
            return self
                .decode_inter_transform_tree_tiled(info, residual, /*is_intra=*/ false);
        }
        // r449 — §7.3.11.5 SBT flags: read for a coded MODE_INTER CU
        // when `sps_sbt_enabled_flag && !ciip_flag` and both dims are
        // within MaxTbSizeY (guaranteed above). MODE_IBC CUs share
        // this residual reader but never carry SBT.
        if self.tools.sbt_enabled
            && matches!(info.pred_mode, CuPredMode::Inter)
            && !info.inter.merge_data.ciip_flag
        {
            let allow_ver_h = info.cb_width >= 8;
            let allow_ver_q = info.cb_width >= 16;
            let allow_hor_h = info.cb_height >= 8;
            let allow_hor_q = info.cb_height >= 16;
            if allow_ver_h || allow_hor_h {
                // Table 132 — ctxInc = (cbWidth * cbHeight <= 256) ? 1 : 0,
                // slot-offset by (initType − 1) per the Table 93 columns.
                let it = (self.ctxs.init_type as usize).saturating_sub(1).min(1);
                let inc = usize::from(info.cb_width * info.cb_height <= 256);
                let sbt_flag = self
                    .dec
                    .decode_decision(&mut self.ctxs.cu_sbt_flag[it * 2 + inc])?
                    == 1;
                info.cu_sbt_flag = sbt_flag;
                if sbt_flag {
                    let quad = if (allow_ver_h || allow_hor_h) && (allow_ver_q || allow_hor_q) {
                        self.dec
                            .decode_decision(&mut self.ctxs.cu_sbt_quad_flag[it])?
                            == 1
                    } else {
                        false
                    };
                    info.cu_sbt_quad_flag = quad;
                    let hor_present = (quad && allow_ver_q && allow_hor_q)
                        || (!quad && allow_ver_h && allow_hor_h);
                    info.cu_sbt_horizontal_flag = if hor_present {
                        // Table 132 — ctxInc = (cbW == cbH) ? 0
                        //   : (cbW < cbH) ? 1 : 2.
                        let hinc = if info.cb_width == info.cb_height {
                            0
                        } else if info.cb_width < info.cb_height {
                            1
                        } else {
                            2
                        };
                        self.dec
                            .decode_decision(&mut self.ctxs.cu_sbt_horizontal_flag[it * 3 + hinc])?
                            == 1
                    } else {
                        // §7.4.12.5 inference.
                        if quad { allow_hor_q } else { allow_hor_h }
                    };
                    info.cu_sbt_pos_flag = self
                        .dec
                        .decode_decision(&mut self.ctxs.cu_sbt_pos_flag[it])?
                        == 1;
                }
            }
        }
        info.cu_act_enabled_flag = self.read_act_flag()?;
        if info.cu_sbt_flag {
            return self.decode_inter_transform_unit_sbt(info, residual);
        }
        let chroma = self.tools.chroma_format_idc != 0;
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            0 => (1usize, 1usize),
            1 => (2, 2),
            2 => (2, 1),
            3 => (1, 1),
            _ => {
                return Err(Error::invalid(
                    "h266 leaf CU: unknown sps_chroma_format_idc value",
                ));
            }
        };

        // §7.3.11.10 — chroma CBFs (Cb then Cr) precede the luma CBF.
        // `chromaAvailable = treeType != DUAL_TREE_LUMA &&
        // sps_chroma_format_idc != 0` (ISP never applies to an inter /
        // IBC CU). r443 fix: an IBC CU on the DUAL_TREE_LUMA walk has
        // no chroma — the reader consumed two spurious chroma-CBF bins
        // per coded dual-luma IBC CU (and mis-gated the luma CBF),
        // desyncing every dual-tree wire whose IBC CUs carry residuals.
        let chroma_available = chroma && self.tree != TreeType::DualTreeLuma;
        if chroma_available {
            info.tu_cb_coded_flag = read_tu_cb_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_chroma=*/ false,
            )?;
            info.tu_cr_coded_flag = read_tu_cr_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_chroma=*/ false,
                info.tu_cb_coded_flag,
            )?;
        } else {
            info.tu_cb_coded_flag = false;
            info.tu_cr_coded_flag = false;
        }

        // §7.3.11.10 luma CBF condition for MODE_INTER (no SBT, no ISP,
        // CB <= MaxTbSizeY guaranteed above). The element is present
        // only when a chroma CBF is set; otherwise it is inferred to 1.
        let chroma_cbf = info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        let read_luma_cbf = chroma_available && chroma_cbf;
        info.tu_y_coded_flag = if read_luma_cbf {
            read_tu_y_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                /*bdpcm_y=*/ false,
                /*isp_split=*/ false,
                /*prev_tu_cbf_y=*/ false,
            )?
        } else {
            // §7.4.12.10 inference: cu_coded_flag == 1, no SBT, no ISP.
            true
        };

        // cu_qp_delta — gated on (any CBF || CB > 64) + enable. CB > 64
        // is excluded by the MaxTbSizeY guard above.
        let any_cbf = info.tu_y_coded_flag || info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        if self.tools.cu_qp_delta_enabled && !self.tools.cu_qp_delta_already_coded && any_cbf {
            info.cu_qp_delta_val = read_cu_qp_delta(self.dec, &mut self.ctxs.residual)?;
            info.cu_qp_delta_read = true;
        }
        // cu_chroma_qp_offset — gated on chroma CBF + enable.
        if self.tools.cu_chroma_qp_offset_enabled
            && !self.tools.cu_chroma_qp_offset_already_coded
            && chroma_available
            && chroma_cbf
        {
            let (flag, idx) = read_cu_chroma_qp_offset(
                self.dec,
                &mut self.ctxs.residual,
                self.tools.chroma_qp_offset_list_len_minus1,
            )?;
            info.cu_chroma_qp_offset_flag = flag;
            info.cu_chroma_qp_offset_idx = idx;
            info.cu_chroma_qp_offset_read = true;
        }
        // tu_joint_cbcr_residual_flag — for MODE_INTER it is read when
        // both chroma CBFs are set (§7.3.11.10). The §7.4.12.11
        // TuCResMode derivation then selects which single chroma
        // component carries the coded residual.
        if self.tools.joint_cbcr_enabled
            && chroma_available
            && info.tu_cb_coded_flag
            && info.tu_cr_coded_flag
        {
            info.tu_joint_cbcr_residual_flag = read_tu_joint_cbcr_residual_flag(
                self.dec,
                &mut self.ctxs.residual,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
            )?;
        }
        info.tu_c_res_mode = derive_tu_c_res_mode(
            info.tu_joint_cbcr_residual_flag,
            info.tu_cb_coded_flag,
            info.tu_cr_coded_flag,
        );

        // Residual coefficient walk per plane. §7.3.11.5 parses
        // `transform_skip_flag[x0][y0][0]` before `residual_coding()` for
        // the inter path on exactly the same gate as intra: the element
        // is present when `sps_transform_skip_enabled_flag &&
        // tbW <= MaxTsSize && tbH <= MaxTsSize && !cu_sbt_flag` (the
        // BDPCM and ISP gates of the spec condition never fire for an
        // inter CU — BDPCM is intra-only and ISP is intra-only). When the
        // flag is 1 and TS residual coding is enabled, `residual_ts_coding()`
        // replaces the regular `residual_coding()` walk (§8.7.4.6 then
        // bypasses the inverse transform: res[x][y] = d[x][y]).
        if info.tu_y_coded_flag {
            let ts_present = self.tools.transform_skip_enabled
                && (cb_w as u32) <= self.tools.max_ts_size
                && (cb_h as u32) <= self.tools.max_ts_size
                && !info.cu_sbt_flag;
            let transform_skip = if ts_present {
                crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 0)?
            } else {
                false
            };
            info.transform_skip_luma = transform_skip;
            let levels = if transform_skip && !self.tools.ts_residual_coding_disabled {
                crate::residual::decode_ts_tb_coefficients_range(
                    self.dec,
                    &mut self.ctxs.residual,
                    cb_w,
                    cb_h,
                    0,
                    self.tools.ts_residual_coding_rice_idx,
                    /*bdpcm=*/ false,
                    self.tools.rc_opts.log2_transform_range,
                )?
            } else {
                decode_tb_coefficients_opts(
                    self.dec,
                    &mut self.ctxs.residual,
                    cb_w,
                    cb_h,
                    0,
                    self.tools.rc_opts,
                )?
                .0
            };
            let mut lx = 0u32;
            let mut ly = 0u32;
            for y in 0..cb_h {
                for x in 0..cb_w {
                    if levels[y * cb_w + x] != 0 {
                        lx = lx.max(x as u32);
                        ly = ly.max(y as u32);
                    }
                }
            }
            info.last_sig_x = lx;
            info.last_sig_y = ly;
            residual.luma_levels = levels;
        }
        self.read_inter_chroma_residual(
            info,
            residual,
            cb_w,
            cb_h,
            sub_w,
            sub_h,
            chroma_available,
        )?;
        Ok(())
    }

    /// Decode the chroma residual coefficient blocks for an inter CU,
    /// honouring §7.4.12.11 joint Cb-Cr coding. When
    /// `tu_joint_cbcr_residual_flag == 1` only the coded component's
    /// residual (Cb for `TuCResMode` 1 / 2, Cr for mode 3) is present in
    /// the bitstream, mirroring the §7.3.11.10 `transform_unit()` gate
    /// `!( tu_cb_coded_flag && tu_joint_cbcr_residual_flag )` on the Cr
    /// `residual_coding()` invocation.
    #[allow(clippy::too_many_arguments)]
    fn read_inter_chroma_residual(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
        cb_w: usize,
        cb_h: usize,
        sub_w: usize,
        sub_h: usize,
        chroma_available: bool,
    ) -> Result<()> {
        if !chroma_available {
            return Ok(());
        }
        let cw = cb_w / sub_w;
        let ch = cb_h / sub_h;
        if cw < 2 || ch < 2 {
            return Ok(());
        }
        // §7.3.11.5 chroma transform_skip_flag parse gate (per component).
        // BDPCM is intra-only so `BdpcmFlag[..][cIdx]` is always 0 here; the
        // inter chroma TB has no ISP/SBT split contribution to the gate.
        let ts_present_chroma = self.tools.transform_skip_enabled
            && (cw as u32) <= self.tools.max_ts_size
            && (ch as u32) <= self.tools.max_ts_size
            && !info.cu_sbt_flag;
        if info.tu_cb_coded_flag {
            let ts = if ts_present_chroma {
                crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 1)?
            } else {
                false
            };
            info.transform_skip_cb = ts;
            residual.cb_levels = if ts && !self.tools.ts_residual_coding_disabled {
                crate::residual::decode_ts_tb_coefficients_range(
                    self.dec,
                    &mut self.ctxs.residual,
                    cw,
                    ch,
                    1,
                    self.tools.ts_residual_coding_rice_idx,
                    /*bdpcm=*/ false,
                    self.tools.rc_opts.log2_transform_range,
                )?
            } else {
                decode_tb_coefficients_opts(
                    self.dec,
                    &mut self.ctxs.residual,
                    cw,
                    ch,
                    1,
                    self.tools.rc_opts,
                )?
                .0
            };
        }
        // §7.3.11.10 — Cr residual_coding() is skipped when the joint
        // flag is set and Cb is the coded component (TuCResMode 1 / 2).
        let skip_cr = info.tu_cb_coded_flag && info.tu_joint_cbcr_residual_flag;
        if info.tu_cr_coded_flag && !skip_cr {
            let ts = if ts_present_chroma {
                crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 2)?
            } else {
                false
            };
            info.transform_skip_cr = ts;
            residual.cr_levels = if ts && !self.tools.ts_residual_coding_disabled {
                crate::residual::decode_ts_tb_coefficients_range(
                    self.dec,
                    &mut self.ctxs.residual,
                    cw,
                    ch,
                    2,
                    self.tools.ts_residual_coding_rice_idx,
                    /*bdpcm=*/ false,
                    self.tools.rc_opts.log2_transform_range,
                )?
            } else {
                decode_tb_coefficients_opts(
                    self.dec,
                    &mut self.ctxs.residual,
                    cw,
                    ch,
                    2,
                    self.tools.rc_opts,
                )?
                .0
            };
        }
        Ok(())
    }

    /// Read the transform_unit()-level syntax (CBFs, cu_qp_delta,
    /// cu_chroma_qp_offset_*) and drive the residual walker.
    ///
    /// Scope: single-TB CU and ISP-split CU (no SBT). The CBF read
    /// gates per §7.3.11.10 reduce to:
    ///   * chroma CBFs are always read when the chroma format is not
    ///     monochrome and the CU is in single-tree mode. For ISP CUs
    ///     they are read **only on the last** subpartition (subTuIndex
    ///     == NumIntraSubPartitions − 1).
    ///   * luma CBF is always read in the intra path. For ISP CUs
    ///     `tu_y_coded_flag` is read per subpartition; the last
    ///     partition's CBF is inferred to 1 when every prior
    ///     partition's CBF was 0 (§7.3.11.10's `InferTuCbfLuma`).
    ///
    /// The residual decode path surfaces `Error::Unsupported` if
    /// `sps_joint_cbcr_enabled_flag` is set and the joint-cbcr flag
    /// would be read — that binarisation has a separate context init
    /// that is not plumbed yet.
    fn decode_transform_unit(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
    ) -> Result<()> {
        if info.isp_split != IspSplitType::NoSplit {
            return self.decode_transform_unit_isp(info, residual);
        }
        // r443 — §7.3.11.9 multi-TB tiling for an intra CB exceeding
        // MaxTbSizeY (the §7.3.11.5 lfnst/mts gates exclude such CBs,
        // so the per-CU tail reads below never apply to them).
        if info.cb_width > self.tools.max_tb_size_y || info.cb_height > self.tools.max_tb_size_y {
            return self.decode_inter_transform_tree_tiled(info, residual, /*is_intra=*/ true);
        }
        // §7.3.11.5 transform_unit() init: the LFNST / MTS gating flags
        // accumulate across this CU's per-plane residual_coding() calls.
        let mut res_flags = crate::residual::TbResidualFlags::default();
        let cb_w = info.cb_width as usize;
        let cb_h = info.cb_height as usize;
        // §7.3.11.10 — the chroma CBFs / residuals are present only when
        // the tree carries chroma (`treeType != DUAL_TREE_LUMA`); on the
        // dual-tree luma walk they live in the sibling chroma tree.
        let chroma = self.tools.chroma_format_idc != 0 && self.tree != TreeType::DualTreeLuma;
        // Chroma dims: 4:2:0 halves both, 4:2:2 halves width only, 4:4:4 keeps.
        // We only support 4:2:0 here (chroma_format_idc == 1); other formats
        // surface Unsupported the moment the code would diverge.
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            0 => (1, 1),
            1 => (2, 2),
            2 => (2, 1),
            3 => (1, 1),
            _ => {
                return Err(Error::invalid(
                    "h266 leaf CU: unknown sps_chroma_format_idc value",
                ));
            }
        };
        // Read tu_cb/tu_cr_coded first (spec order — chroma CBFs come
        // before luma within transform_unit()). r456 — Table 131:
        // `tu_cb_coded_flag` ctxInc = intra_bdpcm_chroma_flag and
        // `tu_cr_coded_flag` ctxInc = intra_bdpcm_chroma_flag ? 2 :
        // tu_cb_coded_flag — the single-tree intra path passed a
        // constant 0, desyncing every single-tree chroma-BDPCM CU
        // (8b444_A_2's screen content codes them from its first
        // picture; the 4:2:0 corpus only carries chroma BDPCM on the
        // dual chroma tree).
        if chroma {
            info.tu_cb_coded_flag =
                read_tu_cb_coded_flag(self.dec, &mut self.ctxs.residual, info.intra_bdpcm_chroma)?;
            info.tu_cr_coded_flag = read_tu_cr_coded_flag(
                self.dec,
                &mut self.ctxs.residual,
                info.intra_bdpcm_chroma,
                info.tu_cb_coded_flag,
            )?;
        }
        // In an unsplit ACT TU with no coded chroma the luma CBF
        // is inferred as one (§7.3.11.10).
        info.tu_y_coded_flag =
            if info.cu_act_enabled_flag && !info.tu_cb_coded_flag && !info.tu_cr_coded_flag {
                true
            } else {
                read_tu_y_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_y=*/ info.intra_bdpcm_luma,
                    /*isp_split=*/ info.isp_split != IspSplitType::NoSplit,
                    /*prev_tu_cbf_y=*/ false,
                )?
            };

        // cu_qp_delta_abs + sign (spec gates on CB > 64 || any CBF + enable).
        let any_cbf = info.tu_y_coded_flag || info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        if self.tools.cu_qp_delta_enabled && !self.tools.cu_qp_delta_already_coded && any_cbf {
            info.cu_qp_delta_val = read_cu_qp_delta(self.dec, &mut self.ctxs.residual)?;
            info.cu_qp_delta_read = true;
        }
        // cu_chroma_qp_offset_flag + idx.
        let chroma_cbf = info.tu_cb_coded_flag || info.tu_cr_coded_flag;
        if self.tools.cu_chroma_qp_offset_enabled
            && !self.tools.cu_chroma_qp_offset_already_coded
            && chroma
            && chroma_cbf
        {
            let (flag, idx) = read_cu_chroma_qp_offset(
                self.dec,
                &mut self.ctxs.residual,
                self.tools.chroma_qp_offset_list_len_minus1,
            )?;
            info.cu_chroma_qp_offset_flag = flag;
            info.cu_chroma_qp_offset_idx = idx;
            info.cu_chroma_qp_offset_read = true;
        }
        // §7.3.11.10 — tu_joint_cbcr_residual_flag: read for intra CUs
        // with any chroma CBF, and for others when both CBFs are set.
        // §7.4.12.11 then derives TuCResMode.
        if self.tools.joint_cbcr_enabled
            && chroma
            && ((info.pred_mode == CuPredMode::Intra && chroma_cbf)
                || (info.tu_cb_coded_flag && info.tu_cr_coded_flag))
        {
            info.tu_joint_cbcr_residual_flag = read_tu_joint_cbcr_residual_flag(
                self.dec,
                &mut self.ctxs.residual,
                info.tu_cb_coded_flag,
                info.tu_cr_coded_flag,
            )?;
        }
        info.tu_c_res_mode = derive_tu_c_res_mode(
            info.tu_joint_cbcr_residual_flag,
            info.tu_cb_coded_flag,
            info.tu_cr_coded_flag,
        );

        // Residual decode per plane.
        if info.tu_y_coded_flag {
            // §7.3.11.5 transform_skip_flag[x0][y0][0] parse gate:
            // sps_transform_skip_enabled && !BdpcmFlag[..][0] &&
            // tbW <= MaxTsSize && tbH <= MaxTsSize && ISP NoSplit &&
            // !cu_sbt_flag. BDPCM already forces transform-skip via its
            // own path (transform_skip_flag is inferred 1, not parsed),
            // so the explicit read is gated on !intra_bdpcm_luma.
            let ts_flag_present = self.tools.transform_skip_enabled
                && !info.intra_bdpcm_luma
                && (cb_w as u32) <= self.tools.max_ts_size
                && (cb_h as u32) <= self.tools.max_ts_size
                && info.isp_split == IspSplitType::NoSplit
                && !info.cu_sbt_flag;
            let transform_skip = if ts_flag_present {
                crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 0)?
            } else {
                // §7.4.12.5 — when the flag is absent it is inferred 1
                // for a BDPCM TB (BdpcmFlag == 1) and 0 otherwise.
                info.intra_bdpcm_luma
            };
            info.transform_skip_luma = transform_skip;

            // §7.3.11.5: residual_ts_coding() is used when
            // transform_skip_flag is set AND TS residual coding is not
            // disabled for the slice; otherwise the regular
            // residual_coding() path runs (which still carries the LFNST /
            // MTS gating flags).
            let levels = if transform_skip && !self.tools.ts_residual_coding_disabled {
                crate::residual::decode_ts_tb_coefficients_range(
                    self.dec,
                    &mut self.ctxs.residual,
                    cb_w,
                    cb_h,
                    0,
                    self.tools.ts_residual_coding_rice_idx,
                    /*bdpcm=*/ info.intra_bdpcm_luma,
                    self.tools.rc_opts.log2_transform_range,
                )?
            } else {
                let (levels, flags) = decode_tb_coefficients_opts(
                    self.dec,
                    &mut self.ctxs.residual,
                    cb_w,
                    cb_h,
                    0,
                    self.tools.rc_opts,
                )?;
                res_flags.merge(flags);
                levels
            };
            // Find max (x, y) with non-zero level as a best-effort
            // proxy for LastSignificantCoeffX/Y. (The TS path has no
            // last-sig signalling; this proxy is only used by downstream
            // bookkeeping that does not affect the TS reconstruction.)
            let mut lx = 0u32;
            let mut ly = 0u32;
            for y in 0..cb_h {
                for x in 0..cb_w {
                    if levels[y * cb_w + x] != 0 {
                        lx = lx.max(x as u32);
                        ly = ly.max(y as u32);
                    }
                }
            }
            info.last_sig_x = lx;
            info.last_sig_y = ly;
            residual.luma_levels = levels;
        }
        if info.tu_cb_coded_flag && chroma {
            let cw = cb_w / sub_w;
            let ch = cb_h / sub_h;
            if cw >= 2 && ch >= 2 {
                // §7.3.11.5 transform_skip_flag[xC][yC][1] parse gate.
                let ts_present = self.tools.transform_skip_enabled
                    && !info.intra_bdpcm_chroma
                    && (cw as u32) <= self.tools.max_ts_size
                    && (ch as u32) <= self.tools.max_ts_size
                    && !info.cu_sbt_flag;
                let ts = if ts_present {
                    crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 1)?
                } else {
                    // §7.4.12.5 inference — 1 for a BDPCM chroma TB.
                    info.intra_bdpcm_chroma
                };
                info.transform_skip_cb = ts;
                let levels = if ts && !self.tools.ts_residual_coding_disabled {
                    crate::residual::decode_ts_tb_coefficients_range(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        1,
                        self.tools.ts_residual_coding_rice_idx,
                        info.intra_bdpcm_chroma,
                        self.tools.rc_opts.log2_transform_range,
                    )?
                } else {
                    let (levels, flags) = decode_tb_coefficients_opts(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        1,
                        self.tools.rc_opts,
                    )?;
                    res_flags.merge(flags);
                    levels
                };
                residual.cb_levels = levels;
            }
        }
        if info.tu_cr_coded_flag
            && chroma
            && !(info.tu_cb_coded_flag && info.tu_joint_cbcr_residual_flag)
        {
            let cw = cb_w / sub_w;
            let ch = cb_h / sub_h;
            if cw >= 2 && ch >= 2 {
                // §7.3.11.5 transform_skip_flag[xC][yC][2] parse gate.
                let ts_present = self.tools.transform_skip_enabled
                    && !info.intra_bdpcm_chroma
                    && (cw as u32) <= self.tools.max_ts_size
                    && (ch as u32) <= self.tools.max_ts_size
                    && !info.cu_sbt_flag;
                let ts = if ts_present {
                    crate::residual::read_transform_skip_flag(self.dec, &mut self.ctxs.residual, 2)?
                } else {
                    // §7.4.12.5 inference — 1 for a BDPCM chroma TB.
                    info.intra_bdpcm_chroma
                };
                info.transform_skip_cr = ts;
                let levels = if ts && !self.tools.ts_residual_coding_disabled {
                    crate::residual::decode_ts_tb_coefficients_range(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        2,
                        self.tools.ts_residual_coding_rice_idx,
                        info.intra_bdpcm_chroma,
                        self.tools.rc_opts.log2_transform_range,
                    )?
                } else {
                    let (levels, flags) = decode_tb_coefficients_opts(
                        self.dec,
                        &mut self.ctxs.residual,
                        cw,
                        ch,
                        2,
                        self.tools.rc_opts,
                    )?;
                    res_flags.merge(flags);
                    levels
                };
                residual.cr_levels = levels;
            }
        }

        // §7.3.11.5 — `lfnst_idx` is read at the coding-unit level after
        // `transform_tree()`, gated on the accumulated §7.3.11.11 flags.
        self.read_lfnst_idx(info, &res_flags)?;
        // §7.3.11.5 — `mts_idx` follows `lfnst_idx`, gated on
        // `lfnst_idx == 0` plus the §7.3.11.11 MTS flags.
        self.read_mts_idx(info, &res_flags)?;
        Ok(())
    }

    /// §7.3.11.5 `mts_idx` read. Present only when:
    ///
    /// * `lfnst_idx == 0`,
    /// * the luma TB is **not** transform-skipped (this single-TB intra
    ///   path never transform-skips, so the flag is always 0 here),
    /// * `Max(cbWidth, cbHeight) <= 32`,
    /// * `IntraSubPartitionsSplitType == ISP_NO_SPLIT`,
    /// * `cu_sbt_flag == 0`,
    /// * `MtsZeroOutSigCoeffFlag == 1 && MtsDcOnly == 0`, and
    /// * the explicit-MTS enable for the CU's prediction mode is set
    ///   (`sps_explicit_mts_intra_enabled_flag` for `MODE_INTRA`,
    ///   `sps_explicit_mts_inter_enabled_flag` for `MODE_INTER`).
    ///
    /// Inferred 0 when absent. Binarisation is TR(`cMax = 4`,
    /// `cRiceParam = 0`): up to four ctx-coded bins, each with
    /// ctxInc = binIdx ([`crate::ctx::ctx_inc_mts_idx`]), slotted by
    /// `init_type * 4` against the Table 98 contexts.
    fn read_mts_idx(
        &mut self,
        info: &mut LeafCuInfo,
        res_flags: &crate::residual::TbResidualFlags,
    ) -> Result<()> {
        info.mts_idx = 0;
        // The §8.7.4.1 explicit-MTS Table-39 branch requires the master
        // enable; without it `mts_idx` is never coded.
        if !self.tools.mts_enabled {
            return Ok(());
        }
        if info.lfnst_idx != 0
            || info.isp_split != IspSplitType::NoSplit
            || info.cu_sbt_flag
            || info.cb_width.max(info.cb_height) > 32
        {
            return Ok(());
        }
        // MtsZeroOutSigCoeffFlag == 1 && MtsDcOnly == 0.
        if !res_flags.mts_zero_out_sig_coeff_flag || res_flags.mts_dc_only {
            return Ok(());
        }
        let explicit_for_mode = match info.pred_mode {
            CuPredMode::Intra => self.tools.explicit_mts_intra_enabled,
            CuPredMode::Inter => self.tools.explicit_mts_inter_enabled,
            // IBC / palette never reach the explicit-MTS branch.
            _ => false,
        };
        if !explicit_for_mode {
            return Ok(());
        }
        // TR(cMax=4): up to four ctx-coded bins. The unary prefix stops
        // at the first 0 bin or after cMax bins; since cMax == cRiceParam
        // boundary == cMax here the whole value is the truncated-unary
        // prefix (no suffix when cMax is a power-of-two-minus boundary).
        let off = (self.ctxs.init_type as usize) * 4;
        let n = self.ctxs.mts_idx.len() - 1;
        let mut value: u8 = 0;
        for bin_idx in 0..4u32 {
            let inc = crate::ctx::ctx_inc_mts_idx(bin_idx) as usize;
            let bin = self
                .dec
                .decode_decision(&mut self.ctxs.mts_idx[(off + inc).min(n)])?;
            if bin == 0 {
                break;
            }
            value += 1;
        }
        info.mts_idx = value;
        Ok(())
    }

    /// §7.3.11.5 `lfnst_idx` read. The element is present only for an
    /// intra (`MODE_INTRA`) CU where `sps_lfnst_enabled_flag` is set,
    /// both lfnst dims (CB dims, ISP-scaled along the split direction)
    /// are >= 4 and the CB fits in `MaxTbSizeY`, no coded TB of the CU
    /// is transform-skipped (`lfnstNotTsFlag`), and the MIP exception
    /// holds (non-MIP, or `Min(w, h) >= 16`). The inner
    /// `(ISP != NO_SPLIT || LfnstDcOnly == 0) &&
    /// LfnstZeroOutSigCoeffFlag == 1` gate decides whether the bin is
    /// coded. Inferred 0 when absent.
    ///
    /// Binarisation is TR(cMax=2): two ctx-coded bins (the second only
    /// read when the first is 1), ctxInc via
    /// [`crate::ctx::ctx_inc_lfnst_idx`], slotted by `init_type * 3`.
    fn read_lfnst_idx(
        &mut self,
        info: &mut LeafCuInfo,
        res_flags: &crate::residual::TbResidualFlags,
    ) -> Result<()> {
        info.lfnst_idx = 0;
        if info.pred_mode != CuPredMode::Intra || !self.tools.lfnst_enabled {
            return Ok(());
        }
        let cb_w = info.cb_width;
        let cb_h = info.cb_height;
        // §7.3.11.5 lfnstWidth / lfnstHeight: the CB dims, scaled down
        // by `NumIntraSubPartitions` along the ISP split direction
        // (`cbWidth / NumIntraSubPartitions` for ISP_VER_SPLIT, the
        // height analogously for ISP_HOR_SPLIT). The DUAL_TREE_CHROMA
        // scaling does not apply on this intra-luma path.
        let num_parts = crate::isp::iter_isp_partitions(info.isp_split, cb_w, cb_h).len() as u32;
        let (lfnst_w, lfnst_h) = match info.isp_split {
            IspSplitType::NoSplit => (cb_w, cb_h),
            IspSplitType::VerSplit => (cb_w / num_parts.max(1), cb_h),
            IspSplitType::HorSplit => (cb_w, cb_h / num_parts.max(1)),
        };
        let lfnst_min = lfnst_w.min(lfnst_h);
        // lfnstNotTsFlag (§7.3.11.5): cleared when any coded TB of the
        // CU used transform-skip — the luma TB term
        // (`!tu_y_coded_flag || transform_skip_flag[..][0] == 0`) and,
        // on trees that carry chroma, the Cb / Cr terms.
        let lfnst_not_ts = !info.transform_skip_luma
            && (!info.tu_cb_coded_flag || !info.transform_skip_cb)
            && (!info.tu_cr_coded_flag || !info.transform_skip_cr);
        // MIP exception (§7.3.11.5): allowed when non-MIP or min dim >= 16.
        let mip_ok = !info.intra_mip_flag || lfnst_min >= 16;
        let size_ok = lfnst_min >= 4 && cb_w.max(cb_h) <= self.tools.max_tb_size_y;
        if !(size_ok && lfnst_not_ts && mip_ok) {
            return Ok(());
        }
        // Inner gate (§7.3.11.5): `(IntraSubPartitionsSplitType !=
        // ISP_NO_SPLIT || LfnstDcOnly == 0) && LfnstZeroOutSigCoeffFlag
        // == 1` — the DcOnly term only applies to non-ISP CUs.
        if (info.isp_split == IspSplitType::NoSplit && res_flags.lfnst_dc_only)
            || !res_flags.lfnst_zero_out_sig_coeff_flag
        {
            return Ok(());
        }
        // TR(cMax=2): bin 0, then bin 1 only if bin 0 == 1.
        let off = (self.ctxs.init_type as usize) * 3;
        let n = self.ctxs.lfnst_idx.len() - 1;
        // §9.3.4.2.2 Table 132 — bin 0 ctxInc is
        // `(treeType != SINGLE_TREE) ? 1 : 0`; this reader also runs
        // the DUAL_TREE_LUMA walk (r440 conformance fix: was hard-wired
        // to the SINGLE_TREE arm).
        let tree_single = self.tree == TreeType::SingleTree;
        let inc0 = crate::ctx::ctx_inc_lfnst_idx(0, tree_single) as usize;
        let bin0 = self
            .dec
            .decode_decision(&mut self.ctxs.lfnst_idx[(off + inc0).min(n)])?;
        if bin0 == 0 {
            info.lfnst_idx = 0;
            return Ok(());
        }
        let inc1 = crate::ctx::ctx_inc_lfnst_idx(1, tree_single) as usize;
        let bin1 = self
            .dec
            .decode_decision(&mut self.ctxs.lfnst_idx[(off + inc1).min(n)])?;
        info.lfnst_idx = if bin1 == 1 { 2 } else { 1 };
        Ok(())
    }

    /// `transform_tree() + transform_unit()` walk for an ISP-split CU
    /// (§7.3.11.9 + §7.3.11.10). Each subpartition issues its own
    /// `transform_unit()` call with `subTuIndex = partIdx`; chroma
    /// CBFs and chroma residuals are read only on the last
    /// subpartition. The luma CBF for the last subpartition is
    /// **inferred** to 1 when every prior subpartition reported
    /// `tu_y_coded_flag == 0` (the spec's `InferTuCbfLuma`).
    ///
    /// This routine does *not* perform `cu_sbt_*` reads — ISP and SBT
    /// are mutually exclusive (§7.3.11.5) and the leaf-CU path here
    /// always has `cu_sbt_flag == 0`.
    fn decode_transform_unit_isp(
        &mut self,
        info: &mut LeafCuInfo,
        residual: &mut LeafCuResidual,
    ) -> Result<()> {
        let cb_w = info.cb_width;
        let cb_h = info.cb_height;
        // §7.3.11.10 — same DUAL_TREE_LUMA chroma-absence rule as the
        // non-ISP path (the last-subpartition chroma reads are skipped).
        let chroma = self.tools.chroma_format_idc != 0 && self.tree != TreeType::DualTreeLuma;
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            0 => (1u32, 1u32),
            1 => (2, 2),
            2 => (2, 1),
            3 => (1, 1),
            _ => {
                return Err(Error::invalid(
                    "h266 leaf CU ISP: unknown sps_chroma_format_idc value",
                ));
            }
        };
        let parts = crate::isp::iter_isp_partitions(info.isp_split, cb_w, cb_h);
        if parts.is_empty() {
            return Err(Error::invalid(
                "h266 leaf CU ISP: subpartition walk produced no entries",
            ));
        }
        let num_parts = parts.len();
        residual.luma_subparts.clear();
        residual.luma_subparts.reserve(num_parts);

        // Walk subpartitions in the spec's §7.3.11.9 order — each
        // subpartition is one §7.3.11.10 `transform_unit()` invocation
        // and every element of that TU is read inline, in syntax
        // order. (r440 conformance fix: the previous shape deferred
        // `cu_qp_delta` / `cu_chroma_qp_offset` /
        // `tu_joint_cbcr_residual_flag` and the chroma residuals to a
        // trailing pass after every partition's `residual_coding()`,
        // which desynchronised the CABAC bin stream against foreign
        // wires the moment any of those elements was present.)
        let mut infer_tu_cbf_luma = true;
        let mut last_tu_cbf_y = false;
        let mut any_cbf_y = false;
        // §7.3.11.11 LFNST / MTS gating flags accumulate across every
        // `residual_coding()` call of the CU (luma partitions and the
        // last-partition chroma TBs alike) and gate the CU-trailing
        // `lfnst_idx` read below.
        let mut res_flags = crate::residual::TbResidualFlags::default();
        let mut sub_records: Vec<LeafCuLumaSubpart> = Vec::with_capacity(num_parts);

        for (i, p) in parts.iter().enumerate() {
            let is_last = i == num_parts - 1;

            // §7.3.11.10: chroma CBFs are read only in the last
            // subpartition's TU (and only when the tree carries
            // chroma).
            if is_last && chroma {
                info.tu_cb_coded_flag = read_tu_cb_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_chroma=*/ false,
                )?;
                info.tu_cr_coded_flag = read_tu_cr_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_chroma=*/ false,
                    info.tu_cb_coded_flag,
                )?;
            }

            // §7.3.11.10: tu_y_coded_flag read condition for ISP
            // simplifies to `subTuIndex < NumIntraSubPartitions - 1
            // || !InferTuCbfLuma`. When neither is true (last
            // partition, all priors zero) the flag is inferred to 1.
            let read_y_cbf = !is_last || !infer_tu_cbf_luma;
            let cbf_y = if read_y_cbf {
                read_tu_y_coded_flag(
                    self.dec,
                    &mut self.ctxs.residual,
                    /*bdpcm_y=*/ info.intra_bdpcm_luma,
                    /*isp_split=*/ true,
                    /*prev_tu_cbf_y=*/ last_tu_cbf_y,
                )?
            } else {
                true
            };
            last_tu_cbf_y = cbf_y;
            // §7.3.11.10: InferTuCbfLuma stays true only while every
            // partition has reported zero.
            infer_tu_cbf_luma = infer_tu_cbf_luma && !cbf_y;
            any_cbf_y |= cbf_y;

            let chroma_cbf_here =
                is_last && chroma && (info.tu_cb_coded_flag || info.tu_cr_coded_flag);

            // §7.3.11.10 — `cu_qp_delta_abs` is read inside the first
            // TU whose CBFs open the gate (before that partition's
            // residual_coding), not once per CU at the tail.
            if (cbf_y || chroma_cbf_here)
                && self.tools.cu_qp_delta_enabled
                && !self.tools.cu_qp_delta_already_coded
                && !info.cu_qp_delta_read
            {
                info.cu_qp_delta_val = read_cu_qp_delta(self.dec, &mut self.ctxs.residual)?;
                info.cu_qp_delta_read = true;
            }
            // §7.3.11.10 — `cu_chroma_qp_offset_*` +
            // `tu_joint_cbcr_residual_flag` live in the last
            // partition's TU, after `cu_qp_delta` and before its luma
            // `residual_coding()`.
            if chroma_cbf_here {
                if self.tools.cu_chroma_qp_offset_enabled
                    && !self.tools.cu_chroma_qp_offset_already_coded
                {
                    let (flag, idx) = read_cu_chroma_qp_offset(
                        self.dec,
                        &mut self.ctxs.residual,
                        self.tools.chroma_qp_offset_list_len_minus1,
                    )?;
                    info.cu_chroma_qp_offset_flag = flag;
                    info.cu_chroma_qp_offset_idx = idx;
                    info.cu_chroma_qp_offset_read = true;
                }
                // ISP CUs are MODE_INTRA, so the §7.3.11.10 joint
                // condition is just "any chroma CBF".
                if self.tools.joint_cbcr_enabled {
                    info.tu_joint_cbcr_residual_flag = read_tu_joint_cbcr_residual_flag(
                        self.dec,
                        &mut self.ctxs.residual,
                        info.tu_cb_coded_flag,
                        info.tu_cr_coded_flag,
                    )?;
                }
            }

            // This partition's luma residual. `transform_skip_flag`
            // is never present on an ISP TB (§7.3.11.10 gates it on
            // ISP_NO_SPLIT).
            let n_w = p.n_w as usize;
            let n_h = p.n_h as usize;
            let levels = if cbf_y {
                let (levels, flags) = decode_tb_coefficients_opts(
                    self.dec,
                    &mut self.ctxs.residual,
                    n_w,
                    n_h,
                    0,
                    self.tools.rc_opts,
                )?;
                res_flags.merge(flags);
                levels
            } else {
                Vec::new()
            };
            sub_records.push(LeafCuLumaSubpart {
                n_w: p.n_w,
                n_h: p.n_h,
                x_offset: p.x_offset,
                y_offset: p.y_offset,
                tu_y_coded_flag: cbf_y,
                levels,
            });

            // Chroma TBs close the last partition's TU (spec order:
            // after its luma residual_coding). Chroma is not split for
            // ISP (eqs. 251 – 254) — one full-CU TB per component, each
            // preceded by its §7.3.11.10 `transform_skip_flag` when
            // the gate opens.
            if is_last && chroma {
                let cw = (cb_w / sub_w) as usize;
                let ch = (cb_h / sub_h) as usize;
                if cw >= 2 && ch >= 2 {
                    let ts_gate = |tools: &CuToolFlags| {
                        tools.transform_skip_enabled
                            && (cw as u32) <= tools.max_ts_size
                            && (ch as u32) <= tools.max_ts_size
                    };
                    if info.tu_cb_coded_flag {
                        let ts = if ts_gate(&self.tools) {
                            crate::residual::read_transform_skip_flag(
                                self.dec,
                                &mut self.ctxs.residual,
                                1,
                            )?
                        } else {
                            false
                        };
                        info.transform_skip_cb = ts;
                        residual.cb_levels = if ts && !self.tools.ts_residual_coding_disabled {
                            crate::residual::decode_ts_tb_coefficients_range(
                                self.dec,
                                &mut self.ctxs.residual,
                                cw,
                                ch,
                                1,
                                self.tools.ts_residual_coding_rice_idx,
                                /*bdpcm=*/ false,
                                self.tools.rc_opts.log2_transform_range,
                            )?
                        } else {
                            let (levels, flags) = decode_tb_coefficients_opts(
                                self.dec,
                                &mut self.ctxs.residual,
                                cw,
                                ch,
                                1,
                                self.tools.rc_opts,
                            )?;
                            res_flags.merge(flags);
                            levels
                        };
                    }
                    if info.tu_cr_coded_flag
                        && !(info.tu_cb_coded_flag && info.tu_joint_cbcr_residual_flag)
                    {
                        let ts = if ts_gate(&self.tools) {
                            crate::residual::read_transform_skip_flag(
                                self.dec,
                                &mut self.ctxs.residual,
                                2,
                            )?
                        } else {
                            false
                        };
                        info.transform_skip_cr = ts;
                        residual.cr_levels = if ts && !self.tools.ts_residual_coding_disabled {
                            crate::residual::decode_ts_tb_coefficients_range(
                                self.dec,
                                &mut self.ctxs.residual,
                                cw,
                                ch,
                                2,
                                self.tools.ts_residual_coding_rice_idx,
                                /*bdpcm=*/ false,
                                self.tools.rc_opts.log2_transform_range,
                            )?
                        } else {
                            let (levels, flags) = decode_tb_coefficients_opts(
                                self.dec,
                                &mut self.ctxs.residual,
                                cw,
                                ch,
                                2,
                                self.tools.rc_opts,
                            )?;
                            res_flags.merge(flags);
                            levels
                        };
                    }
                }
            }
        }

        // The combined `tu_y_coded_flag` captured into `LeafCuInfo` is
        // the OR across partitions: the deblocker / chroma-CBF logic
        // only cares about "did this CU produce any luma residual".
        info.tu_y_coded_flag = any_cbf_y;
        info.tu_c_res_mode = derive_tu_c_res_mode(
            info.tu_joint_cbcr_residual_flag,
            info.tu_cb_coded_flag,
            info.tu_cr_coded_flag,
        );

        residual.luma_subparts = sub_records;

        // §7.3.11.5 — `lfnst_idx` follows `transform_tree()` on ISP
        // CUs too: the presence gate scales the CB dims by the split
        // (`lfnstWidth = cbWidth / NumIntraSubPartitions` for
        // ISP_VER_SPLIT, height analogously) and the `LfnstDcOnly`
        // term is bypassed (`IntraSubPartitionsSplitType !=
        // ISP_NO_SPLIT || LfnstDcOnly == 0`). r440 conformance fix:
        // this read was previously missing entirely on the ISP path.
        self.read_lfnst_idx(info, &res_flags)?;
        // §7.3.11.5 — `mts_idx` is never present on an ISP CU (its
        // gate requires ISP_NO_SPLIT); the call keeps the inference.
        self.read_mts_idx(info, &res_flags)?;
        Ok(())
    }

    fn read_act_flag(&mut self) -> Result<bool> {
        if !self.tools.act || self.tree != TreeType::SingleTree {
            return Ok(false);
        }
        let ctx = &mut self.ctxs.cu_act_enabled_flag[self.ctxs.init_type as usize];
        Ok(self.dec.decode_decision(ctx)? == 1)
    }

    fn derive_chroma(&mut self, info: &mut LeafCuInfo) {
        if info.cu_act_enabled_flag {
            // §8.4.3 derives chroma directly, with no chroma mode bins.
            info.mip_chroma_direct = info.intra_mip_flag;
            info.intra_pred_mode_c = info.intra_pred_mode_y;
            return;
        }
        if self.tools.chroma_format_idc == 0 {
            info.intra_pred_mode_c = 0;
            return;
        }
        // intra_bdpcm_chroma_flag — gated by:
        //   cbW/SubWidthC <= MaxTsSize && cbH/SubHeightC <= MaxTsSize
        //   && sps_bdpcm_enabled_flag && !cu_act_enabled_flag.
        // We approximate SubWidthC/SubHeightC as 2 for 4:2:0 (the only
        // chroma layout currently supported by reconstruct_leaf_cu).
        let (sub_w, sub_h) = match self.tools.chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        let bdpcm_chroma_gate = self.tools.bdpcm
            && info.cb_width / sub_w <= self.tools.max_ts_size
            && info.cb_height / sub_h <= self.tools.max_ts_size;
        if bdpcm_chroma_gate {
            let inc = self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_chroma_flag() as usize;
            let n = self.ctxs.intra_bdpcm_chroma_flag.len() - 1;
            let bit = self
                .dec
                .decode_decision(&mut self.ctxs.intra_bdpcm_chroma_flag[inc.min(n)])
                .unwrap_or(0);
            info.intra_bdpcm_chroma = bit == 1;
            if info.intra_bdpcm_chroma {
                let inc =
                    self.ctxs.init_type as usize + ctx_inc_intra_bdpcm_chroma_dir_flag() as usize;
                let n = self.ctxs.intra_bdpcm_chroma_dir_flag.len() - 1;
                let bit = self
                    .dec
                    .decode_decision(&mut self.ctxs.intra_bdpcm_chroma_dir_flag[inc.min(n)])
                    .unwrap_or(0);
                info.intra_bdpcm_chroma_dir = bit == 1;
                // Chroma uses the same vertical/horizontal mapping as
                // luma BDPCM (§7.4.5.1 + chroma derivation in §8.4.3).
                info.intra_pred_mode_c = if info.intra_bdpcm_chroma_dir {
                    INTRA_ANGULAR50
                } else {
                    INTRA_ANGULAR18
                };
                return;
            }
        }
        // §7.3.11.5 — `cclm_mode_flag` precedes `intra_chroma_pred_mode`
        // whenever the §8.4.4 `CclmEnabled` derivation holds. On this
        // SINGLE_TREE path that derivation collapses to
        // `sps_cclm_enabled_flag` (see the `CuToolFlags::cclm_enabled`
        // note). r440 conformance fix: this read was missing entirely —
        // every single-tree intra CU with chroma desynchronised the
        // CABAC bin stream against wires that code CCLM.
        let cclm_flag = if self.tools.cclm_enabled {
            let idx = (self.ctxs.init_type as usize).min(self.ctxs.cclm_mode_flag.len() - 1);
            self.dec
                .decode_decision(&mut self.ctxs.cclm_mode_flag[idx])
                .unwrap_or(0)
                == 1
        } else {
            false
        };
        if cclm_flag {
            // `cclm_mode_idx` — TR(cMax = 2, cRice = 0): bin 0
            // ctx-coded, bin 1 bypass (Table 132); Table 20 maps
            // cclm_mode_flag == 1 to modes 81 + idx.
            let idx = (self.ctxs.init_type as usize).min(self.ctxs.cclm_mode_idx.len() - 1);
            let bin0 = self
                .dec
                .decode_decision(&mut self.ctxs.cclm_mode_idx[idx])
                .unwrap_or(0);
            let cclm_idx = if bin0 == 0 {
                0
            } else if self.dec.decode_bypass().unwrap_or(0) == 0 {
                1
            } else {
                2
            };
            info.intra_chroma_pred_mode = 4 + 1 + cclm_idx; // raw namespace marker
            info.intra_pred_mode_c = INTRA_LT_CCLM + cclm_idx;
            return;
        }
        // Read intra_chroma_pred_mode — Table 130, bin 0 ctx, bins 1-2 bypass.
        let icp = self.read_intra_chroma_pred_mode().unwrap_or_default();
        info.intra_chroma_pred_mode = icp;
        // §8.4.3 — a SINGLE_TREE 4:4:4 MIP CU: `lumaIntraPredMode = −1`
        // (no Table 20 "alt" substitution fires) and the direct mode
        // sets `MipChromaDirectFlag` (chroma predicted by the luma MIP
        // matrix); every other MIP CU reads INTRA_PLANAR.
        let mip_444 = self.tools.chroma_format_idc == 3 && info.intra_mip_flag;
        let luma = if mip_444 {
            u32::MAX
        } else {
            info.intra_pred_mode_y
        };
        info.intra_pred_mode_c = derive_intra_pred_mode_c(icp, luma);
        if mip_444 && icp == 4 {
            info.mip_chroma_direct = true;
            info.intra_pred_mode_c = info.intra_pred_mode_y;
        }
        if self.tools.chroma_format_idc == 2 {
            info.intra_pred_mode_c = map_chroma_mode_422(info.intra_pred_mode_c);
        }
    }

    fn read_intra_chroma_pred_mode(&mut self) -> Result<u32> {
        // Binarisation Table 130:
        //   val==4 → "0", val∈0..3 → "1" + FL(2 bits).
        let inc = self.ctxs.init_type as usize + ctx_inc_intra_chroma_pred_mode() as usize;
        let n = self.ctxs.intra_chroma_pred_mode.len() - 1;
        let bin0 = self
            .dec
            .decode_decision(&mut self.ctxs.intra_chroma_pred_mode[inc.min(n)])?;
        if bin0 == 0 {
            return Ok(4);
        }
        let bin1 = self.dec.decode_bypass()?;
        let bin2 = self.dec.decode_bypass()?;
        Ok((bin1 << 1) | bin2)
    }

    fn mip_mode_cmax(cb_w: u32, cb_h: u32) -> u32 {
        if cb_w == 4 && cb_h == 4 {
            15
        } else if cb_w == 4 || cb_h == 4 || (cb_w == 8 && cb_h == 8) {
            7
        } else {
            5
        }
    }
}

/// Truncated-Rice binarisation decode for the bypass-only variant
/// (intra_luma_mpm_idx).
fn decode_tr_bypass(dec: &mut ArithDecoder<'_>, c_max: u32, c_rice: u32) -> Result<u32> {
    let prefix_max = c_max >> c_rice;
    let mut prefix = 0u32;
    for _ in 0..prefix_max {
        let bit = dec.decode_bypass()?;
        if bit == 0 {
            break;
        }
        prefix += 1;
    }
    if c_rice == 0 {
        return Ok(prefix);
    }
    let suffix = dec.decode_bypass_bits(c_rice)?;
    Ok((prefix << c_rice) | suffix)
}

/// Truncated-binary binarisation decode (§9.3.3.4) — context-coded
/// bins, not currently used.
#[allow(dead_code)]
fn decode_tb(dec: &mut ArithDecoder<'_>, c_max: u32) -> Result<u32> {
    decode_tb_bypass(dec, c_max)
}

/// Truncated-binary binarisation decode for the bypass-only
/// variant (§9.3.3.4). `cMax == 0` decodes to 0 with no bin consumed.
fn decode_tb_bypass(dec: &mut ArithDecoder<'_>, c_max: u32) -> Result<u32> {
    if c_max == 0 {
        return Ok(0);
    }
    let n = c_max + 1;
    let k = 31 - n.leading_zeros(); // floor(log2(n))
    let u = (1u32 << (k + 1)) - n;
    // Read k bits.
    let prefix = dec.decode_bypass_bits(k)?;
    if prefix < u {
        return Ok(prefix);
    }
    // Read one more bit and remap.
    let extra = dec.decode_bypass()?;
    let combined = (prefix << 1) | extra;
    Ok(combined - u)
}

#[cfg(test)]
mod tests {
    use super::*;

    // === MPM candidate-list derivation tests (§8.4.2 eqs 210–240) ===

    #[test]
    fn mpm_list_both_above_dc_equal() {
        // candA == candB == 34 (angular). eqs 210–214.
        let l = build_mpm_cand_list(34, 34);
        assert_eq!(l[0], 34);
        assert_eq!(l[1], 2 + ((34 + 61) % 64)); // = 2 + 31 = 33
        assert_eq!(l[2], 2 + ((34 - 1) % 64)); // = 2 + 33 = 35
        assert_eq!(l[3], 2 + ((34 + 60) % 64)); // = 2 + 30 = 32
        assert_eq!(l[4], 2 + (34 % 64)); // = 2 + 34 = 36
    }

    #[test]
    fn mpm_list_both_above_dc_diff_1() {
        // candA=10, candB=11. diff=1. eqs 217-221.
        let l = build_mpm_cand_list(10, 11);
        assert_eq!(l[0], 10); // candA
        assert_eq!(l[1], 11); // candB
        // minAB=10, maxAB=11.
        assert_eq!(l[2], 2 + ((10 + 61) % 64)); // = 2 + 7 = 9
        assert_eq!(l[3], 2 + ((11 - 1) % 64)); // = 2 + 10 = 12
        assert_eq!(l[4], 2 + ((10 + 60) % 64)); // = 2 + 6 = 8
    }

    #[test]
    fn mpm_list_both_above_dc_diff_ge_62() {
        // candA=3, candB=65 → diff=62.
        let l = build_mpm_cand_list(3, 65);
        assert_eq!(l[0], 3); // candA
        assert_eq!(l[1], 65); // candB
        // eqs 222-224.
        assert_eq!(l[2], 2 + ((3u32.wrapping_sub(1)) % 64)); // = 2 + 2 = 4
        assert_eq!(l[3], 2 + ((65 + 61) % 64)); // = 2 + 62 = 64
        assert_eq!(l[4], 2 + (3 % 64)); // = 2 + 3 = 5
    }

    #[test]
    fn mpm_list_both_above_dc_diff_2() {
        // candA=10, candB=12 → diff=2. eqs 225-227.
        let l = build_mpm_cand_list(10, 12);
        assert_eq!(l[0], 10);
        assert_eq!(l[1], 12);
        assert_eq!(l[2], 2 + ((10 - 1) % 64)); // 11
        assert_eq!(l[3], 2 + ((10 + 61) % 64)); // 9
        assert_eq!(l[4], 2 + ((12 - 1) % 64)); // 13
    }

    #[test]
    fn mpm_list_both_above_dc_other_diff() {
        // candA=10, candB=20 → diff=10 (not 1, not 2, not ≥62). eqs 228-230.
        let l = build_mpm_cand_list(10, 20);
        assert_eq!(l[0], 10);
        assert_eq!(l[1], 20);
        assert_eq!(l[2], 2 + ((10 + 61) % 64)); // 9
        assert_eq!(l[3], 2 + ((10 - 1) % 64)); // 11
        assert_eq!(l[4], 2 + ((20 + 61) % 64)); // 19
    }

    #[test]
    fn mpm_list_one_above_dc() {
        // A planar, B angular. eqs 231-235 with maxAB=50.
        let l = build_mpm_cand_list(INTRA_PLANAR, 50);
        assert_eq!(l[0], 50);
        assert_eq!(l[1], 2 + ((50 + 61) % 64));
        assert_eq!(l[2], 2 + ((50 - 1) % 64));
        assert_eq!(l[3], 2 + ((50 + 60) % 64));
        assert_eq!(l[4], 2 + (50 % 64));
    }

    #[test]
    fn mpm_list_neither_above_dc() {
        // Both planar → eqs 236-240.
        let l = build_mpm_cand_list(INTRA_PLANAR, INTRA_DC);
        assert_eq!(
            l,
            [
                INTRA_DC,
                INTRA_ANGULAR50,
                INTRA_ANGULAR18,
                INTRA_ANGULAR46,
                INTRA_ANGULAR54
            ]
        );

        let l = build_mpm_cand_list(INTRA_PLANAR, INTRA_PLANAR);
        assert_eq!(
            l,
            [
                INTRA_DC,
                INTRA_ANGULAR50,
                INTRA_ANGULAR18,
                INTRA_ANGULAR46,
                INTRA_ANGULAR54
            ]
        );
    }

    // === derive_intra_pred_mode_y ===

    #[test]
    fn derive_luma_mode_planar_shortcircuit() {
        let mode = derive_intra_pred_mode_y(
            /*not_planar=*/ false,
            /*bdpcm=*/ false,
            /*bdpcm_v=*/ false,
            /*mpm_flag=*/ true,
            /*mpm_idx=*/ 3,
            /*remainder=*/ 0,
            &[10, 20, 30, 40, 50],
        );
        assert_eq!(mode, INTRA_PLANAR);
    }

    #[test]
    fn derive_luma_mode_bdpcm_vertical_and_horizontal() {
        let mode_v = derive_intra_pred_mode_y(true, true, true, false, 0, 0, &[0; 5]);
        let mode_h = derive_intra_pred_mode_y(true, true, false, false, 0, 0, &[0; 5]);
        assert_eq!(mode_v, INTRA_ANGULAR50);
        assert_eq!(mode_h, INTRA_ANGULAR18);
    }

    #[test]
    fn derive_luma_mode_mpm_match_picks_list_entry() {
        let list = [10, 20, 30, 40, 50];
        let mode = derive_intra_pred_mode_y(true, false, false, true, 2, 0, &list);
        assert_eq!(mode, 30);
    }

    #[test]
    fn derive_luma_mode_remainder_increments_and_skips() {
        // Sorted candModeList = [2, 5, 10, 20, 50].
        // remainder = 0 → mode starts at 1. Not >= 2, so stays at 1.
        let l = [10, 20, 2, 5, 50];
        let sorted = [2, 5, 10, 20, 50];
        // remainder=0 → mode = 1.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 0, &l);
        assert_eq!(mode, 1);

        // remainder = 1 → initial 2; equals sorted[0]=2, so ++ → 3; not ≥5, stops → 3.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 1, &l);
        assert_eq!(mode, 3);

        // remainder = 4 → initial 5; ≥ sorted[0]=2 → 6; ≥ sorted[1]=5 → 7; not ≥ 10 → 7.
        // Wait: sorted has [2,5,10,20,50]. At mode=5, compare against sorted[0]=2: 5>=2, mode=6.
        // sorted[1]=5: 6>=5, mode=7. sorted[2]=10: 7<10, no change. 7<20 and 7<50.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 4, &l);
        assert_eq!(mode, 7);

        // Verify list sort worked: compare against manual calculation.
        assert_eq!(
            {
                let mut s = l;
                s.sort_unstable();
                s
            },
            sorted
        );
    }

    // === derive_intra_pred_mode_c (Table 20) ===

    #[test]
    fn chroma_derivation_table_20_rows() {
        // Row (icp=0): luma=0 → 66, luma=50/18/1 → 0.
        assert_eq!(derive_intra_pred_mode_c(0, 0), 66);
        assert_eq!(derive_intra_pred_mode_c(0, 50), 0);
        assert_eq!(derive_intra_pred_mode_c(0, 18), 0);
        assert_eq!(derive_intra_pred_mode_c(0, 1), 0);
        // Row (icp=1): luma=50 → 66, else 50.
        assert_eq!(derive_intra_pred_mode_c(1, 0), 50);
        assert_eq!(derive_intra_pred_mode_c(1, 50), 66);
        assert_eq!(derive_intra_pred_mode_c(1, 18), 50);
        // Row (icp=2): luma=18 → 66, else 18.
        assert_eq!(derive_intra_pred_mode_c(2, 0), 18);
        assert_eq!(derive_intra_pred_mode_c(2, 18), 66);
        assert_eq!(derive_intra_pred_mode_c(2, 50), 18);
        // Row (icp=3): luma=1 → 66, else 1.
        assert_eq!(derive_intra_pred_mode_c(3, 0), 1);
        assert_eq!(derive_intra_pred_mode_c(3, 1), 66);
        // Row (icp=4): passthrough.
        assert_eq!(derive_intra_pred_mode_c(4, 0), 0);
        assert_eq!(derive_intra_pred_mode_c(4, 50), 50);
        assert_eq!(derive_intra_pred_mode_c(4, 25), 25);
    }

    // === cand_intra_mode_for_side corners ===

    #[test]
    fn cand_mode_unavailable_is_planar() {
        let v = cand_intra_mode_for_side(false, None, false, false);
        assert_eq!(v, INTRA_PLANAR);
        let v = cand_intra_mode_for_side(
            false,
            Some(IntraNeighbour {
                intra_pred_mode_y: 30,
                mip: false,
                pred_mode: Some(CuPredMode::Intra),
            }),
            false,
            false,
        );
        assert_eq!(v, INTRA_PLANAR);
    }

    #[test]
    fn cand_mode_mip_neighbour_is_planar() {
        let nb = IntraNeighbour {
            intra_pred_mode_y: 30,
            mip: true,
            pred_mode: Some(CuPredMode::Intra),
        };
        let v = cand_intra_mode_for_side(true, Some(nb), false, false);
        assert_eq!(v, INTRA_PLANAR);
    }

    #[test]
    fn cand_mode_non_intra_neighbour_is_planar() {
        let nb = IntraNeighbour {
            intra_pred_mode_y: 30,
            mip: false,
            pred_mode: Some(CuPredMode::Inter),
        };
        let v = cand_intra_mode_for_side(true, Some(nb), false, false);
        assert_eq!(v, INTRA_PLANAR);
    }

    #[test]
    fn cand_mode_side_b_crossing_ctb_row_is_planar() {
        let nb = IntraNeighbour {
            intra_pred_mode_y: 30,
            mip: false,
            pred_mode: Some(CuPredMode::Intra),
        };
        let v = cand_intra_mode_for_side(true, Some(nb), true, true);
        assert_eq!(v, INTRA_PLANAR);
        // Side A is never subject to the CTB-row rule, even if the
        // crossing flag is somehow set.
        let v = cand_intra_mode_for_side(true, Some(nb), false, true);
        assert_eq!(v, 30);
    }

    // === TB decode correctness (bypass path) ===

    #[test]
    fn tb_cmax_60_decodes_full_range() {
        // A carefully crafted 64-byte all-zero stream returns 0 from
        // every bypass bit (ivlOffset stays 0 forever). A bypass-TB
        // decode with cMax=60 needs k=5, u=64-61=3. Reading 5 zero
        // bits yields prefix=0 < 3 → returns 0. Good.
        let data = [0u8; 64];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let v = decode_tb_bypass(&mut dec, 60).unwrap();
        assert_eq!(v, 0);
    }

    // === CuToolFlags defaults: all disabled, chroma 4:2:0 ===

    #[test]
    fn leaf_cu_default_round_trip_without_mip_isp_mrl() {
        // Set up a stream with known deterministic behaviour: all zero.
        // With all tools disabled, the reader must read:
        //   - intra_luma_mpm_flag (ctx) → 0 (depending on init bias)
        //   - depending on flag value, either not_planar + mpm_idx or
        //     mpm_remainder.
        //   - intra_chroma_pred_mode.
        // On all-zero streams the specific answers depend on init; we
        // just check that decoding succeeds and produces legal modes.
        let tools = CuToolFlags {
            ibc: false,
            palette: false,
            bdpcm: false,
            mip: false,
            mrl: false,
            isp: false,
            lfnst_enabled: false,
            act: false,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ctb_size_y: 128,
            chroma_format_idc: 1,
            cu_qp_delta_enabled: false,
            cu_chroma_qp_offset_enabled: false,
            chroma_qp_offset_list_len_minus1: 0,
            joint_cbcr_enabled: false,
            sbt_enabled: false,
            ts_residual_coding_disabled: false,
            slice_is_inter: false,
            max_num_merge_cand: 6,
            max_num_ibc_merge_cand: 0,
            amvr_enabled: false,
            mmvd_enabled: false,
            ph_mmvd_fullpel_only: false,
            ciip_enabled: false,
            gpm_enabled: false,
            max_num_gpm_merge_cand: 0,
            slice_is_b: false,
            max_num_subblock_merge_cand: 0,
            mts_enabled: false,
            explicit_mts_intra_enabled: false,
            explicit_mts_inter_enabled: false,
            rc_opts: RcOpts::default(),
            ..CuToolFlags::default()
        };
        let data = [0u8; 128];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        // Legal luma mode range.
        assert!(info.intra_pred_mode_y <= 66);
        assert!(info.intra_pred_mode_c <= 83);
    }

    /// `read_lfnst_idx` round-trips a TR(cMax=2) value through the
    /// CABAC engine when the §7.3.11.5 gate is open, and infers 0 when
    /// `sps_lfnst_enabled_flag` is off or the DC-only gate is closed.
    #[test]
    fn lfnst_idx_parse_round_trip_and_gating() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::ctx_inc_lfnst_idx;
        use crate::residual::TbResidualFlags;

        let tools = CuToolFlags {
            lfnst_enabled: true,
            max_tb_size_y: 64,
            chroma_format_idc: 1,
            ..CuToolFlags::default()
        };
        // Open gate: LFNST is allowed only when LfnstDcOnly == 0 and
        // LfnstZeroOutSigCoeffFlag == 1.
        let open = TbResidualFlags {
            lfnst_dc_only: false,
            lfnst_zero_out_sig_coeff_flag: true,
            ..TbResidualFlags::default()
        };

        for expected in [0u8, 1, 2] {
            // Encode the TR(cMax=2) binarisation: bin0 = (val>0), bin1 =
            // (val==2) only when bin0 == 1. init_type 0 → slot offset 0.
            // A leading warmup decision bin (decoded but discarded) keeps
            // the stream out of the degenerate single-bin init corner —
            // `lfnst_idx` is never the first CABAC bin of a real slice.
            let mut enc = ArithEncoder::new();
            // Leading bypass 0 commits a clean high-zero bit so the
            // decoder's 9-bit init (`ivlOffset < 510`, §9.3.2.5) never
            // lands on the all-ones corner.
            let warmup_bypass = [0u32, 0, 0];
            for &b in &warmup_bypass {
                enc.encode_bypass(b).unwrap();
            }
            let mut enc_ctx = init_contexts(SyntaxCtx::LfnstIdx, 26);
            let inc0 = ctx_inc_lfnst_idx(0, true) as usize;
            enc.encode_decision(&mut enc_ctx[inc0], (expected > 0) as u32)
                .unwrap();
            if expected > 0 {
                let inc1 = ctx_inc_lfnst_idx(1, true) as usize;
                enc.encode_decision(&mut enc_ctx[inc1], (expected == 2) as u32)
                    .unwrap();
            }
            enc.encode_terminate(1).unwrap();
            let mut bytes = enc.finish();
            bytes.extend_from_slice(&[0u8; 32]); // pad for decoder init

            let mut dec = ArithDecoder::new(&bytes).unwrap();
            // Consume the warmup bin with a matching context.
            for &b in &warmup_bypass {
                assert_eq!(dec.decode_bypass().unwrap(), b);
            }
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_lfnst_idx(&mut info, &open).unwrap();
            assert_eq!(info.lfnst_idx, expected, "round-trip lfnst_idx {expected}");
        }

        // Gate closed when sps_lfnst_enabled is off → inferred 0 with no
        // bins consumed.
        {
            let off_tools = CuToolFlags {
                lfnst_enabled: false,
                max_tb_size_y: 64,
                ..CuToolFlags::default()
            };
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, off_tools);
            reader.read_lfnst_idx(&mut info, &open).unwrap();
            assert_eq!(info.lfnst_idx, 0);
        }

        // Gate closed when LfnstDcOnly == 1 (DC-only TB) → inferred 0.
        {
            let closed = TbResidualFlags {
                lfnst_dc_only: true,
                lfnst_zero_out_sig_coeff_flag: true,
                ..TbResidualFlags::default()
            };
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_lfnst_idx(&mut info, &closed).unwrap();
            assert_eq!(info.lfnst_idx, 0);
        }
    }

    /// `read_mts_idx` round-trips the TR(cMax=4) prefix through the CABAC
    /// engine when the §7.3.11.5 explicit-MTS gate is open, and infers 0
    /// when the gate is closed (`sps_mts_enabled_flag == 0`,
    /// `sps_explicit_mts_intra_enabled_flag == 0`, or the MTS DC-only /
    /// zero-out flags forbid it).
    #[test]
    fn mts_idx_parse_round_trip_and_gating() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::ctx_inc_mts_idx;
        use crate::residual::TbResidualFlags;

        let tools = CuToolFlags {
            mts_enabled: true,
            explicit_mts_intra_enabled: true,
            chroma_format_idc: 1,
            ..CuToolFlags::default()
        };
        // Open gate: MtsZeroOutSigCoeffFlag == 1 && MtsDcOnly == 0.
        let open = TbResidualFlags {
            mts_dc_only: false,
            mts_zero_out_sig_coeff_flag: true,
            ..TbResidualFlags::default()
        };

        for expected in [0u8, 1, 2, 3, 4] {
            // TR(cMax=4): truncated-unary prefix — `expected` ones
            // followed by a terminating zero (omitted at cMax). init_type
            // 0 → slot offset 0. The warmup bypass keeps the decoder out
            // of the all-ones init corner (see lfnst test).
            let mut enc = ArithEncoder::new();
            let warmup_bypass = [0u32, 0, 0];
            for &b in &warmup_bypass {
                enc.encode_bypass(b).unwrap();
            }
            let mut enc_ctx = init_contexts(SyntaxCtx::MtsIdx, 26);
            for bin_idx in 0..4u32 {
                let inc = ctx_inc_mts_idx(bin_idx) as usize;
                let bit = if (bin_idx as u8) < expected { 1 } else { 0 };
                enc.encode_decision(&mut enc_ctx[inc], bit).unwrap();
                if bit == 0 {
                    break;
                }
            }
            enc.encode_terminate(1).unwrap();
            let mut bytes = enc.finish();
            bytes.extend_from_slice(&[0u8; 32]);

            let mut dec = ArithDecoder::new(&bytes).unwrap();
            for &b in &warmup_bypass {
                assert_eq!(dec.decode_bypass().unwrap(), b);
            }
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_mts_idx(&mut info, &open).unwrap();
            assert_eq!(info.mts_idx, expected, "round-trip mts_idx {expected}");
        }

        // Gate closed: sps_mts_enabled == 0 → inferred 0, no bins.
        {
            let off_tools = CuToolFlags {
                mts_enabled: false,
                ..CuToolFlags::default()
            };
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, off_tools);
            reader.read_mts_idx(&mut info, &open).unwrap();
            assert_eq!(info.mts_idx, 0);
        }

        // Gate closed: lfnst_idx != 0 → mts_idx inferred 0.
        {
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                lfnst_idx: 1,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_mts_idx(&mut info, &open).unwrap();
            assert_eq!(info.mts_idx, 0);
        }

        // Gate closed: cbWidth > 32 → mts_idx inferred 0.
        {
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 64,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_mts_idx(&mut info, &open).unwrap();
            assert_eq!(info.mts_idx, 0);
        }

        // Gate closed: MtsDcOnly == 1 → inferred 0.
        {
            let closed = TbResidualFlags {
                mts_dc_only: true,
                mts_zero_out_sig_coeff_flag: true,
                ..TbResidualFlags::default()
            };
            let data = [0u8; 8];
            let mut dec = ArithDecoder::new(&data).unwrap();
            let mut ctxs = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                cb_width: 16,
                cb_height: 16,
                pred_mode: CuPredMode::Intra,
                ..LeafCuInfo::default()
            };
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            reader.read_mts_idx(&mut info, &closed).unwrap();
            assert_eq!(info.mts_idx, 0);
        }
    }

    #[test]
    fn leaf_cu_with_mip_reads_transposed_and_mode() {
        let tools = CuToolFlags {
            mip: true,
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ..CuToolFlags::default()
        };
        let data = [0u8; 128];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            x0: 0,
            y0: 0,
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        // With 8x8 CU + MIP enabled, cMax = 7 → 3 bypass bits; parse
        // must yield mip_mode ∈ 0..=7.
        if info.intra_mip_flag {
            assert!(info.intra_mip_mode <= 7);
        }
    }

    /// BDPCM-luma path: when `sps_bdpcm_enabled_flag` is set and the
    /// CU fits inside `MaxTsSize`, the reader consumes the
    /// `intra_bdpcm_luma_flag` (Table 69) and — when set — the
    /// `intra_bdpcm_luma_dir_flag` (Table 70). The luma intra mode is
    /// then derived per §8.4.2 from `BdpcmDir`: 0 → ANGULAR18,
    /// 1 → ANGULAR50. With a zero-only stream the LPS path is not
    /// taken, so the flag stays at 0; the test still verifies the new
    /// code path no longer surfaces Unsupported (compared to r17
    /// behaviour).
    #[test]
    fn bdpcm_luma_flag_parses_zero_stream_does_not_error() {
        let tools = CuToolFlags {
            bdpcm: true,
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ..CuToolFlags::default()
        };
        let data = [0u8; 64];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        // The CU fits the BDPCM gate, the flag is read, and the
        // pipeline must not surface the previous "Table 69 init not
        // plumbed" Unsupported.
        let res = reader.decode(&mut info, &mut residual, &neigh);
        match res {
            Ok(()) => {}
            Err(Error::Unsupported(msg)) => {
                assert!(
                    !msg.contains("BDPCM"),
                    "BDPCM flag parsing should no longer be Unsupported: {msg}"
                );
            }
            Err(_) => {
                // Other errors (e.g. truncated bitstream past the CU
                // header) are acceptable — we only care that BDPCM is
                // not the blocker.
            }
        }
        // When BDPCM-luma did fire, the derived intra mode must be one
        // of the two angular modes mandated by §8.4.2.
        if info.intra_bdpcm_luma {
            assert!(
                info.intra_pred_mode_y == INTRA_ANGULAR18
                    || info.intra_pred_mode_y == INTRA_ANGULAR50
            );
        }
    }

    /// Tools that disable BDPCM at the SPS level (`sps_bdpcm_enabled_flag
    /// == 0`) leave the BDPCM flag unread and `intra_bdpcm_luma`
    /// stays at the default `false`.
    #[test]
    fn bdpcm_disabled_skips_flag_read() {
        let tools = CuToolFlags {
            bdpcm: false,
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ..CuToolFlags::default()
        };
        let data = [0u8; 64];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        let _ = reader.decode(&mut info, &mut residual, &neigh);
        assert!(!info.intra_bdpcm_luma);
        assert!(!info.intra_bdpcm_luma_dir);
    }

    // === MPM-remainder swap + skip behaviour end-to-end via derivation ===

    #[test]
    fn end_to_end_neither_above_dc_remainder() {
        // Both neighbours planar → candModeList per eq 236-240.
        let cand_list = build_mpm_cand_list(INTRA_PLANAR, INTRA_PLANAR);
        // sorted = [1, 18, 46, 50, 54] (after sorting DC, 50, 18, 46, 54).
        // remainder 0 → mode 1 → ≥1 → 2 → <18 → stop → 2.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 0, &cand_list);
        assert_eq!(mode, 2);
        // remainder 15 → initial 16 → ≥1 → 17 → <18 → stop → 17.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 15, &cand_list);
        assert_eq!(mode, 17);
        // remainder 20 → initial 21 → ≥1 → 22 → ≥18 → 23 → <46 → stop → 23.
        let mode = derive_intra_pred_mode_y(true, false, false, false, 0, 20, &cand_list);
        assert_eq!(mode, 23);
    }

    #[test]
    fn mip_mode_cmax_sizes() {
        assert_eq!(LeafCuReader::mip_mode_cmax(4, 4), 15);
        assert_eq!(LeafCuReader::mip_mode_cmax(8, 4), 7);
        assert_eq!(LeafCuReader::mip_mode_cmax(8, 8), 7);
        assert_eq!(LeafCuReader::mip_mode_cmax(16, 16), 5);
        assert_eq!(LeafCuReader::mip_mode_cmax(32, 16), 5);
    }

    #[test]
    fn palette_flag_one_without_predictor_surfaces_unsupported() {
        // r431 — `pred_mode_plt_flag` is parsed live. A wire whose flag
        // decodes to 1 while the caller bound no predictor palette
        // surfaces the precise Unsupported; a flag decoding to 0 falls
        // through to the intra cascade (covered by the whole-stream
        // paths, which bind the predictor).
        let mut enc = crate::cabac_enc::ArithEncoder::new();
        let mut ectx = crate::palette::PaletteCtxs::init(26, 0);
        enc.encode_decision(&mut ectx.pred_mode_plt_flag[0], 1)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let data = enc.finish();
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();

        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            palette: true,
            bit_depth: 8,
            ..CuToolFlags::default()
        };
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        assert!(matches!(
            reader.decode(&mut info, &mut residual, &neigh),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn palette_cu_parses_through_leaf_reader_with_predictor() {
        // r431 — end-to-end leaf parse: pred_mode_plt_flag = 1 +
        // palette_coding() through `LeafCuReader::decode`, with the
        // §8.4.5.3 predictor maintenance running in parse order.
        let p = crate::palette::PaletteParams {
            tree: TreeType::SingleTree,
            chroma_format_idc: 1,
            bit_depth: 8,
            bw: 16,
            bh: 16,
            local_dual_tree: false,
            cu_qp_delta_enabled: false,
            cu_qp_delta_already_coded: false,
            cu_chroma_qp_offset_enabled: false,
            cu_chroma_qp_offset_already_coded: false,
            chroma_qp_offset_list_len_minus1: 0,
        };
        let mut map = vec![0u8; 256];
        for (i, m) in map.iter_mut().enumerate() {
            *m = ((i / 16) % 2) as u8;
        }
        let plan = crate::palette::PalettePlan {
            reuse: vec![],
            new_entries: [vec![50, 200], vec![60, 90], vec![70, 80]],
            escape_present: false,
            transpose: false,
            index_map: map.clone(),
            escape_vals: [vec![], vec![], vec![]],
            cu_qp_delta: 0,
            cu_chroma_qp_offset_flag: false,
            cu_chroma_qp_offset_idx: 0,
        };
        let mut enc = crate::cabac_enc::ArithEncoder::new();
        let mut ectx = crate::palette::PaletteCtxs::init(26, 0);
        let mut erctx = ResidualCtxs::init(26);
        enc.encode_decision(&mut ectx.pred_mode_plt_flag[0], 1)
            .unwrap();
        let epred = crate::palette::PalettePredictor::new();
        crate::palette::write_palette_coding(&mut enc, &mut ectx, &mut erctx, &epred, &p, &plan)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let data = enc.finish();

        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            palette: true,
            bit_depth: 8,
            ..CuToolFlags::default()
        };
        let mut pred = crate::palette::PalettePredictor::new();
        let mut reader =
            LeafCuReader::new(&mut dec, &mut ctxs, tools).with_palette_predictor(&mut pred);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Plt);
        assert_eq!(info.intra_pred_mode_y, INTRA_DC);
        let pal = residual.palette.expect("palette payload");
        assert_eq!(pal.cu.index_map, map);
        assert_eq!(pal.cu.entries[0][..2], [50, 200]);
        // Parse-order predictor maintenance ran (eq. 450).
        assert_eq!(pred.size, [2, 2]);
        assert_eq!(pred.entries[0][..2], [50, 200]);
    }

    #[test]
    fn palette_cu_parses_on_dual_tree_chroma() {
        // r431 — §7.3.11.5 chroma-tree arm: pred_mode_plt_flag under
        // the `cbWidth * cbHeight > 16 * SubWidthC * SubHeightC` gate,
        // then palette_coding( cbWidth / 2, cbHeight / 2,
        // DUAL_TREE_CHROMA ).
        let p = crate::palette::PaletteParams {
            tree: TreeType::DualTreeChroma,
            chroma_format_idc: 1,
            bit_depth: 8,
            bw: 8,
            bh: 8,
            local_dual_tree: false,
            cu_qp_delta_enabled: false,
            cu_qp_delta_already_coded: false,
            cu_chroma_qp_offset_enabled: false,
            cu_chroma_qp_offset_already_coded: false,
            chroma_qp_offset_list_len_minus1: 0,
        };
        let mut map = vec![0u8; 64];
        for (i, m) in map.iter_mut().enumerate() {
            *m = (i % 2) as u8;
        }
        let plan = crate::palette::PalettePlan {
            reuse: vec![],
            new_entries: [vec![], vec![80, 170], vec![170, 80]],
            escape_present: false,
            transpose: false,
            index_map: map.clone(),
            escape_vals: [vec![], vec![], vec![]],
            cu_qp_delta: 0,
            cu_chroma_qp_offset_flag: false,
            cu_chroma_qp_offset_idx: 0,
        };
        let mut enc = crate::cabac_enc::ArithEncoder::new();
        let mut ectx = crate::palette::PaletteCtxs::init(26, 0);
        let mut erctx = ResidualCtxs::init(26);
        enc.encode_decision(&mut ectx.pred_mode_plt_flag[0], 1)
            .unwrap();
        let epred = crate::palette::PalettePredictor::new();
        crate::palette::write_palette_coding(&mut enc, &mut ectx, &mut erctx, &epred, &p, &plan)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let data = enc.finish();

        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            palette: true,
            bit_depth: 8,
            qtbtt_dual_tree_intra: true,
            ..CuToolFlags::default()
        };
        let mut pred = crate::palette::PalettePredictor::new();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools)
            .with_tree_type(TreeType::DualTreeChroma)
            .with_palette_predictor(&mut pred);
        reader
            .decode_dual_chroma(&mut info, &mut residual, INTRA_PLANAR, false)
            .unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Plt);
        let pal = residual.palette.expect("palette payload");
        assert_eq!(pal.params.bw, 8);
        assert_eq!(pal.cu.index_map, map);
        assert_eq!(pal.cu.entries[1][..2], [80, 170]);
        // DUAL_TREE_CHROMA maintenance updates chType 1 only (the
        // dual-tree-structure arm skips the eq. 451 mirror).
        assert_eq!(pred.size, [0, 2]);
    }

    #[test]
    fn mpm_idx_exercises_all_five_candidates_via_derivation() {
        // Take a cand_list with distinct modes and verify every index
        // picks the right entry.
        let list = [20u32, 30, 40, 50, 60];
        for idx in 0..5u32 {
            let m = derive_intra_pred_mode_y(true, false, false, true, idx, 0, &list);
            assert_eq!(m, list[idx as usize], "mpm_idx={idx} failed");
        }
    }

    /// Hand-built 4×4 intra-only CU decode: verifies that the full
    /// coding_unit() + transform_unit() chain runs end-to-end on a
    /// zero-stream without panicking, producing CBFs and a coefficient
    /// array of the right shape.
    #[test]
    fn intra_4x4_cu_runs_full_decode_chain() {
        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ..CuToolFlags::default()
        };
        let data = [0u8; 256];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 4,
            cb_height: 4,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        // CBFs read as MPS on the zero-stream for this QP; regardless
        // of exact values the reader must produce legal output.
        // When tu_y_coded_flag is true, the luma residual array must
        // have the expected shape.
        if info.tu_y_coded_flag {
            assert_eq!(residual.luma_levels.len(), 16);
        } else {
            assert!(residual.luma_levels.is_empty());
        }
        // Chroma CBFs must also yield either 0 or a 2x2 level array
        // (4:2:0 chroma plane of a 4x4 luma is 2x2).
        if info.tu_cb_coded_flag {
            assert_eq!(residual.cb_levels.len(), 4);
        }
        if info.tu_cr_coded_flag {
            assert_eq!(residual.cr_levels.len(), 4);
        }
        // QP delta stays 0 because cu_qp_delta_enabled is false.
        assert_eq!(info.cu_qp_delta_val, 0);
    }

    /// QP delta path: enable `cu_qp_delta_enabled` and verify that a
    /// zero-stream at least runs the read. Cannot assert on the exact
    /// value without hand-crafting the bit pattern.
    #[test]
    fn cu_qp_delta_is_read_when_enabled_and_cbf_fires() {
        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            cu_qp_delta_enabled: true,
            ..CuToolFlags::default()
        };
        let data = [0u8; 256];
        let mut dec = ArithDecoder::new(&data).unwrap();
        let mut ctxs = LeafCuCtxs::init(26);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        // cu_qp_delta_val is in the legal signed range; on zero stream
        // it's almost always 0 (MPS branch). We can't bound it tighter
        // without re-implementing the CABAC engine math here.
        assert!(info.cu_qp_delta_val.abs() < 64);
    }

    #[test]
    fn tb_bypass_reads_small_cmax_cases() {
        // cMax = 3 → n=4 → k=2 → u=0. pure FL(2 bits).
        // All-zero stream → decodes 0.
        let data = [0u8; 4];
        let mut dec = ArithDecoder::new(&data).unwrap();
        assert_eq!(decode_tb_bypass(&mut dec, 3).unwrap(), 0);

        // cMax = 4 → n=5 → k=2 → u=8-5=3. prefix∈[0..3) is FL 2-bit
        // (values 0..2); ≥3 needs an extra bit. 0-stream → prefix=0<3 → v=0.
        let data = [0u8; 4];
        let mut dec = ArithDecoder::new(&data).unwrap();
        assert_eq!(decode_tb_bypass(&mut dec, 4).unwrap(), 0);
    }

    // === mvd_coding() syntax (§7.3.10.10 / §9.3.3.14) ===

    use crate::cabac_enc::ArithEncoder;

    /// Encode `abs_mvd_minus2` per the §9.3.3.6 limited k-th order
    /// Exp-Golomb binarisation with `k = 1`, `maxPreExtLen = 15`,
    /// `truncSuffixLen = 17` — the encode counterpart of
    /// `read_abs_mvd_minus2`. All bins bypass-coded.
    fn encode_abs_mvd_minus2(enc: &mut ArithEncoder, symbol_val: u32) {
        const K: u32 = 1;
        const MAX_PRE_EXT_LEN: u32 = 15;
        const TRUNC_SUFFIX_LEN: u32 = 17;

        let code_value = symbol_val >> K;
        let mut pre_ext_len = 0u32;
        while pre_ext_len < MAX_PRE_EXT_LEN && code_value > ((2u32 << pre_ext_len) - 2) {
            pre_ext_len += 1;
            enc.encode_bypass(1).unwrap();
        }
        let escape_length = if pre_ext_len == MAX_PRE_EXT_LEN {
            TRUNC_SUFFIX_LEN
        } else {
            enc.encode_bypass(0).unwrap();
            pre_ext_len + K
        };
        let val = symbol_val - (((1u32 << pre_ext_len) - 1) << K);
        for i in (0..escape_length).rev() {
            enc.encode_bypass((val >> i) & 1).unwrap();
        }
    }

    /// Encode one `mvd_coding()` structure bin-for-bin per §7.3.10.10,
    /// driving the supplied context bundle (the mirror of
    /// `read_mvd_coding`). `lmvd` is the `(lMvd[0], lMvd[1])` pair.
    fn encode_mvd_coding(enc: &mut ArithEncoder, ctxs: &mut LeafCuCtxs, lmvd: (i32, i32)) {
        let init_type = ctxs.init_type as usize;
        let g0_slot = init_type.min(ctxs.abs_mvd_greater0_flag.len() - 1);
        let g1_slot = init_type.min(ctxs.abs_mvd_greater1_flag.len() - 1);
        let comp = [lmvd.0, lmvd.1];
        let greater0 = [comp[0] != 0, comp[1] != 0];
        let greater1 = [comp[0].abs() > 1, comp[1].abs() > 1];

        // Step 1: both greater0 flags.
        for c in 0..2 {
            enc.encode_decision(&mut ctxs.abs_mvd_greater0_flag[g0_slot], greater0[c] as u32)
                .unwrap();
        }
        // Step 2: greater1 per non-zero component.
        for c in 0..2 {
            if greater0[c] {
                enc.encode_decision(&mut ctxs.abs_mvd_greater1_flag[g1_slot], greater1[c] as u32)
                    .unwrap();
            }
        }
        // Step 3: magnitude tail + sign per non-zero component.
        for c in 0..2 {
            if greater0[c] {
                if greater1[c] {
                    encode_abs_mvd_minus2(enc, comp[c].unsigned_abs() - 2);
                }
                enc.encode_bypass((comp[c] < 0) as u32).unwrap();
            }
        }
    }

    fn mvd_coding_round_trip(lmvd: (i32, i32), init_type: u8) -> MotionVector {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_mvd_coding(&mut enc, &mut enc_ctxs, lmvd);
        enc.encode_terminate(1).unwrap();
        let bytes = enc.finish();
        let mut padded = bytes;
        padded.extend_from_slice(&[0u8; 32]);

        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_mvd_coding().unwrap()
    }

    #[test]
    fn mvd_coding_zero_both_components() {
        let mv = mvd_coding_round_trip((0, 0), 1);
        assert_eq!(mv, MotionVector { x: 0, y: 0 });
    }

    #[test]
    fn mvd_coding_unit_magnitude_skips_minus2() {
        // |lMvd| == 1 ⇒ greater1 == 0 ⇒ no abs_mvd_minus2 bin, just the
        // sign. Both signs and one positive / one negative.
        assert_eq!(
            mvd_coding_round_trip((1, -1), 1),
            MotionVector { x: 1, y: -1 }
        );
        assert_eq!(
            mvd_coding_round_trip((-1, 1), 2),
            MotionVector { x: -1, y: 1 }
        );
    }

    #[test]
    fn mvd_coding_mixed_zero_and_nonzero() {
        // x == 0 (no greater1/minus2/sign for x), y == 5 (greater1 set,
        // abs_mvd_minus2 == 3).
        assert_eq!(
            mvd_coding_round_trip((0, 5), 1),
            MotionVector { x: 0, y: 5 }
        );
        assert_eq!(
            mvd_coding_round_trip((-7, 0), 2),
            MotionVector { x: -7, y: 0 }
        );
    }

    #[test]
    fn mvd_coding_large_magnitudes_round_trip() {
        // Values spanning small, sub-pel-scale, and large magnitudes to
        // exercise the §9.3.3.6 unary-prefix growth of the EG1 suffix.
        for &(x, y) in &[
            (2, 2),
            (-2, 3),
            (16, -16),
            (255, -255),
            (1000, -1234),
            (65535, -65535),
            (131070, -131070), // 2^17 − 2: the max |lMvd| for abs_mvd
        ] {
            let mv = mvd_coding_round_trip((x, y), 1);
            assert_eq!(
                mv,
                MotionVector { x, y },
                "mvd round trip failed at ({x},{y})"
            );
        }
    }

    #[test]
    fn mvd_coding_eq190_derivation_matches_components() {
        // Spot-check eq. 190 directly: lMvd[c] = greater0 *
        // (abs_mvd_minus2 + 2) * (1 − 2*sign). For lMvd = 9 the encoder
        // emits abs_mvd_minus2 = 7, sign = 0; the decoder must rebuild 9.
        // For lMvd = −9 sign = 1.
        assert_eq!(
            mvd_coding_round_trip((9, -9), 2),
            MotionVector { x: 9, y: -9 }
        );
    }

    #[test]
    fn abs_mvd_minus2_limited_egk_round_trip() {
        // Directly exercise the §9.3.3.6 limited-EGk codec across the
        // value range, including the escape boundary (maxPreExtLen).
        for sym in [0u32, 1, 2, 3, 7, 8, 100, 1000, 65533, 131068] {
            let mut enc = ArithEncoder::new();
            encode_abs_mvd_minus2(&mut enc, sym);
            enc.encode_terminate(1).unwrap();
            let mut padded = enc.finish();
            padded.extend_from_slice(&[0u8; 32]);
            let mut dec = ArithDecoder::new(&padded).unwrap();
            let mut ctxs = LeafCuCtxs::init_with_init_type(26, 1);
            let tools = CuToolFlags::default();
            let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
            let got = reader.read_abs_mvd_minus2().unwrap();
            assert_eq!(got, sym, "abs_mvd_minus2 round trip failed at {sym}");
        }
    }

    // ---- Round-108: inter MVP-side syntax (inter_pred_idc /
    // sym_mvd_flag / ref_idx_lX / mvp_lX_flag) ----

    /// Encoder mirror of `read_inter_pred_idc` driving the same context
    /// bundle bin-for-bin (§9.3.3.9 / Table 131).
    fn encode_inter_pred_idc(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        dir: InterPredDir,
        cb_width: u32,
        cb_height: u32,
    ) {
        let block = (ctxs.init_type as usize).saturating_sub(1) * 6;
        let n = ctxs.inter_pred_idc.len();
        if cb_width + cb_height > 12 {
            let inc0 = ctx_inc_inter_pred_idc_bin0(cb_width, cb_height) as usize;
            let slot0 = (block + inc0).min(n - 1);
            let bin0 = if dir == InterPredDir::PredBi { 1 } else { 0 };
            enc.encode_decision(&mut ctxs.inter_pred_idc[slot0], bin0)
                .unwrap();
            if dir != InterPredDir::PredBi {
                let inc1 = ctx_inc_inter_pred_idc_bin1() as usize;
                let slot1 = (block + inc1).min(n - 1);
                let bin1 = if dir == InterPredDir::PredL1 { 1 } else { 0 };
                enc.encode_decision(&mut ctxs.inter_pred_idc[slot1], bin1)
                    .unwrap();
            }
        } else {
            let inc0 = ctx_inc_inter_pred_idc_bin0(cb_width, cb_height) as usize;
            let slot0 = (block + inc0).min(n - 1);
            let bin0 = if dir == InterPredDir::PredL1 { 1 } else { 0 };
            enc.encode_decision(&mut ctxs.inter_pred_idc[slot0], bin0)
                .unwrap();
        }
    }

    fn inter_pred_idc_round_trip(
        dir: InterPredDir,
        cb_width: u32,
        cb_height: u32,
        init_type: u8,
    ) -> InterPredDir {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_inter_pred_idc(&mut enc, &mut enc_ctxs, dir, cb_width, cb_height);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_inter_pred_idc(cb_width, cb_height).unwrap()
    }

    #[test]
    fn inter_pred_idc_two_bin_form_round_trips() {
        // (cbWidth + cbHeight) > 12: PRED_L0 = 00, PRED_L1 = 01,
        // PRED_BI = 1. 32x32 sum = 64 > 12. B-slice init_type = 2.
        for dir in [
            InterPredDir::PredL0,
            InterPredDir::PredL1,
            InterPredDir::PredBi,
        ] {
            assert_eq!(inter_pred_idc_round_trip(dir, 32, 32, 2), dir);
        }
    }

    #[test]
    fn inter_pred_idc_single_bin_form_when_sum_is_12() {
        // (cbWidth + cbHeight) == 12: PRED_BI suppressed, single bin
        // gives PRED_L0 = 0 / PRED_L1 = 1. 4x8 sum = 12.
        assert_eq!(
            inter_pred_idc_round_trip(InterPredDir::PredL0, 4, 8, 2),
            InterPredDir::PredL0
        );
        assert_eq!(
            inter_pred_idc_round_trip(InterPredDir::PredL1, 8, 4, 2),
            InterPredDir::PredL1
        );
    }

    #[test]
    fn inter_pred_idc_bin0_ctx_inc_matches_spec() {
        // Bin 0 ctxInc = 7 − ((1 + Log2(W) + Log2(H)) >> 1) for sum > 12,
        // else 5. Spot-check a few power-of-two sizes.
        // 32x32: 7 − ((1 + 5 + 5) >> 1) = 7 − (11 >> 1) = 7 − 5 = 2.
        assert_eq!(ctx_inc_inter_pred_idc_bin0(32, 32), 2);
        // 16x16: 7 − ((1 + 4 + 4) >> 1) = 7 − 4 = 3.
        assert_eq!(ctx_inc_inter_pred_idc_bin0(16, 16), 3);
        // 8x8: 7 − ((1 + 3 + 3) >> 1) = 7 − 3 = 4. sum = 16 > 12.
        assert_eq!(ctx_inc_inter_pred_idc_bin0(8, 8), 4);
        // 64x64: 7 − ((1 + 6 + 6) >> 1) = 7 − 6 = 1.
        assert_eq!(ctx_inc_inter_pred_idc_bin0(64, 64), 1);
        // sum == 12 → 5.
        assert_eq!(ctx_inc_inter_pred_idc_bin0(4, 8), 5);
        // Both P (init 1) and B (init 2) slot blocks must stay in range.
        // Block offset is (init_type - 1) * 6 per Table 51.
        for it in [1u8, 2] {
            let ctxs = LeafCuCtxs::init_with_init_type(26, it);
            let block = (it as usize - 1) * 6;
            let inc = ctx_inc_inter_pred_idc_bin0(64, 64) as usize;
            assert!(block + inc < ctxs.inter_pred_idc.len());
            // Bin 1 ctxInc = 5 → top slot of the per-initType block.
            assert!(block + 5 < ctxs.inter_pred_idc.len());
        }
    }

    fn sym_mvd_flag_round_trip(flag: bool, init_type: u8) -> bool {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let slot = (init_type as usize)
            .saturating_sub(1)
            .min(enc_ctxs.sym_mvd_flag.len() - 1);
        enc.encode_decision(&mut enc_ctxs.sym_mvd_flag[slot], flag as u32)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_sym_mvd_flag().unwrap()
    }

    #[test]
    fn sym_mvd_flag_round_trips_both_init_types() {
        for it in [1u8, 2] {
            assert!(!sym_mvd_flag_round_trip(false, it));
            assert!(sym_mvd_flag_round_trip(true, it));
        }
    }

    /// Encoder mirror of `read_ref_idx_lx` (TR, cMax = numActive − 1).
    fn encode_ref_idx_lx(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        value: u32,
        num_ref_idx_active: u32,
    ) {
        let cmax = num_ref_idx_active.saturating_sub(1);
        if cmax == 0 {
            return;
        }
        let block = (ctxs.init_type as usize).saturating_sub(1) * 2;
        let n = ctxs.ref_idx_lx.len();
        let mut i = 0u32;
        while i < cmax {
            let bit = if i < value { 1 } else { 0 };
            if i < 2 {
                let inc = ctx_inc_ref_idx_lx(i) as usize;
                let slot = (block + inc).min(n - 1);
                enc.encode_decision(&mut ctxs.ref_idx_lx[slot], bit)
                    .unwrap();
            } else {
                enc.encode_bypass(bit).unwrap();
            }
            if bit == 0 {
                break;
            }
            i += 1;
        }
    }

    fn ref_idx_lx_round_trip(value: u32, num_ref_idx_active: u32, init_type: u8) -> u32 {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_ref_idx_lx(&mut enc, &mut enc_ctxs, value, num_ref_idx_active);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_ref_idx_lx(num_ref_idx_active).unwrap()
    }

    #[test]
    fn ref_idx_lx_single_ref_reads_no_bins() {
        // cMax = 0 ⇒ no bins, always 0. Verified by feeding an all-zero
        // stream and reading numActive = 1; the result must be exactly 0
        // regardless of bytes available.
        for it in [1u8, 2] {
            assert_eq!(ref_idx_lx_round_trip(0, 1, it), 0);
        }
    }

    #[test]
    fn ref_idx_lx_truncated_unary_round_trip() {
        // numActive = 4 ⇒ cMax = 3. Values 0..=3 cover ctx-coded bins 0/1
        // plus the bypass tail (bin 2) and the cMax-truncation (value 3
        // stops without a terminating zero bin).
        for it in [1u8, 2] {
            for v in 0..=3u32 {
                assert_eq!(
                    ref_idx_lx_round_trip(v, 4, it),
                    v,
                    "ref_idx_lx round trip failed for v={v} init={it}"
                );
            }
        }
    }

    #[test]
    fn ref_idx_lx_two_ref_uses_only_ctx_bin0() {
        // numActive = 2 ⇒ cMax = 1 ⇒ a single ctx-coded bin (ctxInc 0).
        for it in [1u8, 2] {
            assert_eq!(ref_idx_lx_round_trip(0, 2, it), 0);
            assert_eq!(ref_idx_lx_round_trip(1, 2, it), 1);
        }
    }

    fn mvp_lx_flag_round_trip(value: u32, init_type: u8) -> u32 {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let slot = (init_type as usize).min(enc_ctxs.mvp_lx_flag.len() - 1);
        enc.encode_decision(&mut enc_ctxs.mvp_lx_flag[slot], value)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_mvp_lx_flag().unwrap()
    }

    #[test]
    fn mvp_lx_flag_round_trips_all_init_types() {
        for it in [0u8, 1, 2] {
            assert_eq!(mvp_lx_flag_round_trip(0, it), 0);
            assert_eq!(mvp_lx_flag_round_trip(1, it), 1);
        }
    }

    // ---- Round-126: §7.3.10.5 bcw_idx CABAC reader ----

    /// Encoder mirror of `read_bcw_idx`. TR with `cMax = NoBackwardPredFlag
    /// ? 4 : 2`, `cRiceParam = 0`: bin 0 is ctx-coded against Table 91
    /// slot `init_type - 1` (ctxInc = 0), bins 1.. are bypass-coded.
    fn encode_bcw_idx(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        value: u32,
        no_backward_pred_flag: bool,
    ) {
        let cmax = if no_backward_pred_flag { 4u32 } else { 2u32 };
        if cmax == 0 {
            return;
        }
        let block = (ctxs.init_type as usize).saturating_sub(1);
        let n = ctxs.bcw_idx.len();
        let slot = block.min(n - 1);
        let bin0 = if value == 0 { 0 } else { 1 };
        enc.encode_decision(&mut ctxs.bcw_idx[slot], bin0).unwrap();
        if bin0 == 0 {
            return;
        }
        // bypass tail
        let mut i = 1u32;
        while i < cmax {
            let bit = if i < value { 1 } else { 0 };
            enc.encode_bypass(bit).unwrap();
            if bit == 0 {
                break;
            }
            i += 1;
        }
    }

    fn bcw_idx_round_trip(value: u32, no_backward_pred_flag: bool, init_type: u8) -> u32 {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_bcw_idx(&mut enc, &mut enc_ctxs, value, no_backward_pred_flag);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_bcw_idx(no_backward_pred_flag).unwrap()
    }

    #[test]
    fn bcw_idx_b_slice_round_trips_all_values_cmax_2() {
        // NoBackwardPredFlag == 0 ⇒ cMax = 2. Three legal values
        // {0, 1, 2}. value 0 = bin0=0; value 1 = bin0=1, bypass=0;
        // value 2 = bin0=1, bypass=1 (truncation point, no trailing
        // zero). Cover both non-I initTypes (1 = P, 2 = B).
        for it in [1u8, 2] {
            for v in 0..=2u32 {
                assert_eq!(
                    bcw_idx_round_trip(v, false, it),
                    v,
                    "cMax=2 round trip failed for v={v} init={it}"
                );
            }
        }
    }

    #[test]
    fn bcw_idx_no_backward_pred_round_trips_all_values_cmax_4() {
        // NoBackwardPredFlag == 1 ⇒ cMax = 4. Five legal values
        // {0, 1, 2, 3, 4}. value 4 hits the truncation point — four
        // bypass-1 bins with no terminating zero.
        for it in [1u8, 2] {
            for v in 0..=4u32 {
                assert_eq!(
                    bcw_idx_round_trip(v, true, it),
                    v,
                    "cMax=4 round trip failed for v={v} init={it}"
                );
            }
        }
    }

    #[test]
    fn bcw_idx_value_zero_reads_exactly_one_ctx_bin() {
        // Spec sanity: value 0 corresponds to `bin0 = 0`, no bypass
        // tail. Build a stream with exactly that one bin (no termination
        // emitted past the single context decision) — the reader must
        // still return 0 and consume no bypass bits.
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let slot = (init_type as usize - 1).min(enc_ctxs.bcw_idx.len() - 1);
        enc.encode_decision(&mut enc_ctxs.bcw_idx[slot], 0).unwrap();
        // Mark a sentinel bypass bit AFTER the bcw_idx so we can prove
        // the reader did not consume it.
        enc.encode_bypass(1).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);

        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let bcw = reader.read_bcw_idx(false).unwrap();
        assert_eq!(bcw, 0);
        // The sentinel bypass bit must still be in the stream — confirm
        // by reading it via the decoder directly.
        let sentinel = reader.dec.decode_bypass().unwrap();
        assert_eq!(
            sentinel, 1,
            "read_bcw_idx must not consume bypass bins when bin0 == 0"
        );
    }

    #[test]
    fn bcw_idx_ctx_inc_is_fixed_zero() {
        // Table 132 pins bin 0's ctxInc to 0; the helper must agree.
        assert_eq!(crate::ctx::ctx_inc_bcw_idx(0), 0);
    }

    #[test]
    fn bcw_idx_table_91_init_matches_spec() {
        // Round-126 transcription: initValue = [4, 5], shiftIdx = [1, 1].
        assert_eq!(crate::tables::BCW_IDX_INIT, &[4u8, 5]);
        assert_eq!(crate::tables::BCW_IDX_SHIFT, &[1u8, 1]);
        assert_eq!(crate::tables::ctx_count(SyntaxCtx::BcwIdx), 2);
    }

    #[test]
    fn bcw_idx_per_inittype_slot_isolation() {
        // P-slice (init 1) and B-slice (init 2) must address different
        // ctxIdx slots so a single CLVS replay does not bleed pState
        // updates between the two slice-type initialisation bundles.
        // The bundle is 2 entries — slot 0 is initType 1 (P), slot 1
        // is initType 2 (B) per Table 51.
        let p_ctxs = LeafCuCtxs::init_with_init_type(26, 1);
        let b_ctxs = LeafCuCtxs::init_with_init_type(26, 2);
        assert_eq!(p_ctxs.bcw_idx.len(), 2);
        assert_eq!(b_ctxs.bcw_idx.len(), 2);
        // Round-trip every legal value on both initTypes to prove the
        // slot wiring keeps the two bundles independent (any mis-
        // address would cause one initType's CABAC state to drift
        // against the encoder's mirror and corrupt the result).
        for v in 0..=2u32 {
            assert_eq!(bcw_idx_round_trip(v, false, 1), v);
            assert_eq!(bcw_idx_round_trip(v, false, 2), v);
        }
    }

    // ---- Round-129: §7.3.10.5 bcw_idx gate evaluator + MvField fuse ----

    /// Build a fully-open gate: all five "weighted-prediction off"
    /// preconditions met, `inter_pred_idc == PRED_BI`, SPS bit set,
    /// CU 16x16 = 256 luma samples (the boundary).
    fn open_gate() -> BcwIdxGate {
        BcwIdxGate {
            sps_bcw_enabled: true,
            inter_pred_idc: Some(InterPredDir::PredBi),
            luma_weight_l0_flag: false,
            luma_weight_l1_flag: false,
            chroma_weight_l0_flag: false,
            chroma_weight_l1_flag: false,
            cb_width: 16,
            cb_height: 16,
            no_backward_pred_flag: false,
        }
    }

    #[test]
    fn bcw_idx_gate_open_when_all_conditions_met() {
        let g = open_gate();
        assert!(g.is_open());
    }

    #[test]
    fn bcw_idx_gate_closes_on_sps_disable() {
        let mut g = open_gate();
        g.sps_bcw_enabled = false;
        assert!(!g.is_open());
    }

    #[test]
    fn bcw_idx_gate_closes_on_uni_pred() {
        // PRED_L0 and PRED_L1 both close the gate (only PRED_BI opens).
        let mut g = open_gate();
        g.inter_pred_idc = Some(InterPredDir::PredL0);
        assert!(!g.is_open());
        g.inter_pred_idc = Some(InterPredDir::PredL1);
        assert!(!g.is_open());
        // None (no inter_pred_idc decoded yet) also closes.
        g.inter_pred_idc = None;
        assert!(!g.is_open());
    }

    #[test]
    fn bcw_idx_gate_closes_on_any_weighted_prediction_flag() {
        // Each of the four weighted-prediction flags closes the gate
        // individually — there's no "AND" relaxation in the §7.3.10.5
        // conditional.
        for set in [
            |g: &mut BcwIdxGate| g.luma_weight_l0_flag = true,
            |g: &mut BcwIdxGate| g.luma_weight_l1_flag = true,
            |g: &mut BcwIdxGate| g.chroma_weight_l0_flag = true,
            |g: &mut BcwIdxGate| g.chroma_weight_l1_flag = true,
        ] {
            let mut g = open_gate();
            set(&mut g);
            assert!(!g.is_open(), "any wp flag should close the gate");
        }
    }

    #[test]
    fn bcw_idx_gate_area_threshold_is_inclusive_at_256() {
        // cbWidth * cbHeight >= 256 — the spec uses `>=`, so the 256-
        // sample minimum (e.g. 16x16, 8x32, 32x8) opens; 8x16 = 128 and
        // 16x8 = 128 close.
        for (w, h, expect) in [
            (16u32, 16u32, true),
            (8, 32, true),
            (32, 8, true),
            (8, 16, false),
            (16, 8, false),
            (8, 8, false),
            (32, 16, true),
            (4, 64, true),
            (4, 32, false),
        ] {
            let mut g = open_gate();
            g.cb_width = w;
            g.cb_height = h;
            assert_eq!(g.is_open(), expect, "gate for {w}x{h} ({} samples)", w * h);
        }
    }

    #[test]
    fn read_bcw_idx_gated_returns_zero_without_consuming_when_closed() {
        // Gate closed ⇒ no bins consumed ⇒ value inferred 0 per
        // §7.4.12.5. Prove the bitstream pointer hasn't moved by
        // letting the reader bypass-decode a sentinel bit right after.
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        let _ctxs_for_enc = LeafCuCtxs::init_with_init_type(26, init_type);
        // Sentinel-only stream: just a single bypass `1`.
        enc.encode_bypass(1).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);

        // Closed gate: any of the §7.3.10.5 preconditions failing.
        let mut g = open_gate();
        g.sps_bcw_enabled = false;
        assert_eq!(reader.read_bcw_idx_gated(g).unwrap(), 0);
        // Stream still parked at the sentinel bypass bit.
        assert_eq!(reader.dec.decode_bypass().unwrap(), 1);
    }

    #[test]
    fn read_bcw_idx_gated_reads_when_open() {
        // Gate open with `no_backward_pred_flag = false` (cMax = 2).
        // Encode value 1 (bin0=1, bypass=0) and verify the gated read
        // returns it.
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_bcw_idx(&mut enc, &mut enc_ctxs, 1, false);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        assert_eq!(reader.read_bcw_idx_gated(open_gate()).unwrap(), 1);
    }

    #[test]
    fn read_bcw_idx_into_writes_decoded_value_into_mvfield() {
        // Round-trip value 2 with cMax = 2 (max-truncation point) and
        // confirm the MvField slot is updated in place.
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_bcw_idx(&mut enc, &mut enc_ctxs, 2, false);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);

        let mut mvf = MvField::UNAVAILABLE;
        // Seed with a non-zero "stale" value to prove the helper
        // actually writes (not merely defaults).
        mvf.bcw_idx = 7;
        let returned = reader.read_bcw_idx_into(open_gate(), &mut mvf).unwrap();
        assert_eq!(returned, 2);
        assert_eq!(mvf.bcw_idx, 2);
    }

    #[test]
    fn read_bcw_idx_into_clears_stale_when_gate_closed() {
        // Closed gate ⇒ MvField.bcw_idx must be set to 0 per §7.4.12.5
        // (the spec's "inferred to be equal to 0" rule applies to the
        // *array slot*, not just the local variable — the CTU writer
        // broadcasts this 0 across every 4x4 covered block).
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);

        let mut mvf = MvField::UNAVAILABLE;
        mvf.bcw_idx = 3;
        let mut g = open_gate();
        g.cb_width = 8;
        g.cb_height = 16; // 128 < 256 ⇒ closed
        let returned = reader.read_bcw_idx_into(g, &mut mvf).unwrap();
        assert_eq!(returned, 0);
        assert_eq!(mvf.bcw_idx, 0);
    }

    #[test]
    fn bcw_idx_gate_threads_no_backward_pred_flag_into_cmax() {
        // When `no_backward_pred_flag = true` the reader must see
        // `cMax = 4`, allowing values up to 4. Confirm via end-to-end
        // gated round-trip of value 4 (the truncation-point max).
        let init_type = 1; // P-slice with NoBackwardPredFlag = 1
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_bcw_idx(&mut enc, &mut enc_ctxs, 4, true);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let mut g = open_gate();
        g.no_backward_pred_flag = true;
        assert_eq!(reader.read_bcw_idx_gated(g).unwrap(), 4);
    }

    // ---- Round-139: §7.3.11.7 `merge_subblock_flag` + `merge_subblock_idx`
    // reader round-trips ----

    /// Encoder mirror of `read_merge_subblock_flag` driving the same
    /// context bundle bin-for-bin per §9.3.4.2.2 / eq. 1551 with the
    /// Table 133 merge-side row. Used by the round-trip tests below.
    fn encode_merge_subblock_flag(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        flag: bool,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) {
        let inc = crate::ctx::ctx_inc_merge_subblock_flag(
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        ) as usize;
        let init_off = (ctxs.init_type as usize).saturating_sub(1) * 3;
        let n = ctxs.merge_subblock_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = if flag { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.merge_subblock_flag[slot], bit)
            .unwrap();
    }

    /// Encoder mirror of `read_merge_subblock_idx` driving the same
    /// context bundle bin-for-bin per Table 108 / Table 132.
    fn encode_merge_subblock_idx(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        value: u32,
        max_num_subblock_merge_cand: u32,
    ) {
        if max_num_subblock_merge_cand <= 1 {
            // §7.3.11.7 suppression — nothing on the wire.
            return;
        }
        let cmax = max_num_subblock_merge_cand - 1;
        let block = (ctxs.init_type as usize).saturating_sub(1);
        let n = ctxs.merge_subblock_idx.len();
        let slot = block.min(n - 1);
        let bin0 = if value == 0 { 0 } else { 1 };
        enc.encode_decision(&mut ctxs.merge_subblock_idx[slot], bin0)
            .unwrap();
        if bin0 == 0 {
            return;
        }
        // Bypass tail.
        let mut i = 1u32;
        while i < cmax {
            let bit = if i < value { 1 } else { 0 };
            enc.encode_bypass(bit).unwrap();
            if bit == 0 {
                break;
            }
            i += 1;
        }
    }

    /// Per-bin round-trip helper for `merge_subblock_flag`.
    fn merge_subblock_flag_round_trip(
        flag: bool,
        init_type: u8,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) -> bool {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_merge_subblock_flag(
            &mut enc,
            &mut enc_ctxs,
            flag,
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        );
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .read_merge_subblock_flag(
                left_merge_subblock,
                left_inter_affine,
                left_available,
                above_merge_subblock,
                above_inter_affine,
                above_available,
            )
            .unwrap()
    }

    /// Per-value round-trip helper for `merge_subblock_idx`.
    fn merge_subblock_idx_round_trip(
        value: u32,
        max_num_subblock_merge_cand: u32,
        init_type: u8,
    ) -> u32 {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_merge_subblock_idx(&mut enc, &mut enc_ctxs, value, max_num_subblock_merge_cand);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .read_merge_subblock_idx(max_num_subblock_merge_cand)
            .unwrap()
    }

    #[test]
    fn merge_subblock_flag_round_trips_no_neighbours_both_init_types() {
        // No neighbour info (cond_l = cond_a = 0). Both P-slice (init 1)
        // and B-slice (init 2) initTypes round-trip the flag value.
        for it in [1u8, 2] {
            for flag in [false, true] {
                assert_eq!(
                    merge_subblock_flag_round_trip(
                        flag, it, false, false, true, false, false, true,
                    ),
                    flag,
                    "merge_subblock_flag round trip failed at init={it} flag={flag}"
                );
            }
        }
    }

    #[test]
    fn merge_subblock_flag_round_trips_with_one_active_neighbour() {
        // Left neighbour was a sub-block-merge or affine CU → cond_l = 1
        // → ctxInc = 1.
        for flag in [false, true] {
            assert_eq!(
                merge_subblock_flag_round_trip(
                    flag, 2, // B-slice
                    true, false, true, // left MergeSubblockFlag, available
                    false, false, true,
                ),
                flag
            );
            // Above neighbour was an affine CU → cond_a = 1 → ctxInc = 1.
            assert_eq!(
                merge_subblock_flag_round_trip(flag, 2, false, false, true, false, true, true,),
                flag
            );
        }
    }

    #[test]
    fn merge_subblock_flag_round_trips_with_both_active_neighbours() {
        // Both neighbours contribute → ctxInc = 2 (max).
        for flag in [false, true] {
            for it in [1u8, 2] {
                assert_eq!(
                    merge_subblock_flag_round_trip(flag, it, true, false, true, false, true, true,),
                    flag
                );
            }
        }
    }

    #[test]
    fn merge_subblock_flag_unavailable_neighbour_masks_active_flags() {
        // MergeSubblockFlag set on left but available_l = false should
        // produce ctxInc = 0 → still round-trips through that slot.
        for flag in [false, true] {
            assert_eq!(
                merge_subblock_flag_round_trip(flag, 2, true, true, false, false, false, true,),
                flag
            );
        }
    }

    #[test]
    fn merge_subblock_idx_round_trips_max_cand_2() {
        // MaxNumSubblockMergeCand = 2 → cMax = 1 → only the ctx bin
        // (value 0 vs 1) is on the wire.
        for it in [1u8, 2] {
            for v in 0..=1u32 {
                assert_eq!(
                    merge_subblock_idx_round_trip(v, 2, it),
                    v,
                    "merge_subblock_idx round trip failed at init={it} v={v} cMax=1"
                );
            }
        }
    }

    #[test]
    fn merge_subblock_idx_round_trips_full_range_cand_5() {
        // MaxNumSubblockMergeCand = 5 (clip cap of eq. 85) → cMax = 4
        // → values 0..=4, with value 4 hitting the TR truncation point
        // (four bins, no trailing zero).
        for it in [1u8, 2] {
            for v in 0..=4u32 {
                assert_eq!(
                    merge_subblock_idx_round_trip(v, 5, it),
                    v,
                    "merge_subblock_idx round trip failed at init={it} v={v} cMax=4"
                );
            }
        }
    }

    #[test]
    fn merge_subblock_idx_suppressed_when_max_cand_le_1() {
        // §7.3.11.7 only emits `merge_subblock_idx` when
        // `MaxNumSubblockMergeCand > 1`. With 0 or 1 candidate, the
        // reader returns 0 without consuming any bits — prove this by
        // letting a sentinel bypass bit survive past the call.
        for max_cand in [0u32, 1] {
            let init_type = 2;
            let mut enc = ArithEncoder::new();
            // Sentinel-only stream: a single bypass `1`.
            enc.encode_bypass(1).unwrap();
            enc.encode_terminate(1).unwrap();
            let mut padded = enc.finish();
            padded.extend_from_slice(&[0u8; 32]);
            let mut dec = ArithDecoder::new(&padded).unwrap();
            let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
            let tools = CuToolFlags::default();
            let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
            assert_eq!(reader.read_merge_subblock_idx(max_cand).unwrap(), 0);
            // Sentinel bit must still be on the wire.
            assert_eq!(reader.dec.decode_bypass().unwrap(), 1);
        }
    }

    #[test]
    fn merge_subblock_idx_value_zero_reads_exactly_one_ctx_bin() {
        // Spec sanity: value 0 corresponds to `bin0 = 0`, no bypass
        // tail. Encode exactly that bin then a sentinel bypass-1; the
        // reader must return 0 and leave the sentinel for the next read.
        let init_type = 2;
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let slot = (init_type as usize - 1).min(enc_ctxs.merge_subblock_idx.len() - 1);
        enc.encode_decision(&mut enc_ctxs.merge_subblock_idx[slot], 0)
            .unwrap();
        enc.encode_bypass(1).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        // cMax = 4 chosen to make sure the reader doesn't accidentally
        // consume the sentinel as part of the bypass tail.
        assert_eq!(reader.read_merge_subblock_idx(5).unwrap(), 0);
        assert_eq!(reader.dec.decode_bypass().unwrap(), 1);
    }

    #[test]
    fn merge_subblock_flag_per_ctx_slots_are_addressable() {
        // Defensive: confirm that for every legal (init_type, ctxInc)
        // pair the slot index lands inside the per-Table 107 6-entry
        // bundle. This guards against future expansions of the table or
        // a stale clamp.
        for it in [1u8, 2] {
            let ctxs = LeafCuCtxs::init_with_init_type(26, it);
            let init_off = (it as usize - 1) * 3;
            for inc in 0..=2usize {
                let slot = init_off + inc;
                assert!(
                    slot < ctxs.merge_subblock_flag.len(),
                    "slot {slot} out of range for init_type {it}"
                );
            }
        }
    }

    // ---- Round-152: §7.3.11.7 `inter_affine_flag` reader round-trips ----
    //
    // The encoder mirror duplicates the reader's CABAC bin emission so a
    // round-trip can be staged without a live encoder pipeline. The same
    // pattern is used by the round-139 `merge_subblock_flag` tests above.

    /// Encoder mirror of `read_inter_affine_flag` driving the same
    /// context bundle bin-for-bin per §9.3.4.2.2 / eq. 1551 with the
    /// Table 133 row identical to `merge_subblock_flag` and the Table 84
    /// per-initType slot.
    fn encode_inter_affine_flag(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        flag: bool,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) {
        let inc = crate::ctx::ctx_inc_inter_affine_flag(
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        ) as usize;
        let init_off = (ctxs.init_type as usize).saturating_sub(1) * 3;
        let n = ctxs.inter_affine_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = if flag { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.inter_affine_flag[slot], bit)
            .unwrap();
    }

    /// Per-bin round-trip helper for `inter_affine_flag`. Builds a
    /// fresh CABAC stream with one bin and reads it back through the
    /// matching context slot.
    #[allow(clippy::too_many_arguments)]
    fn inter_affine_flag_round_trip(
        flag: bool,
        init_type: u8,
        left_merge_subblock: bool,
        left_inter_affine: bool,
        left_available: bool,
        above_merge_subblock: bool,
        above_inter_affine: bool,
        above_available: bool,
    ) -> bool {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_inter_affine_flag(
            &mut enc,
            &mut enc_ctxs,
            flag,
            left_merge_subblock,
            left_inter_affine,
            left_available,
            above_merge_subblock,
            above_inter_affine,
            above_available,
        );
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .read_inter_affine_flag(
                left_merge_subblock,
                left_inter_affine,
                left_available,
                above_merge_subblock,
                above_inter_affine,
                above_available,
            )
            .unwrap()
    }

    #[test]
    fn inter_affine_flag_round_trips_no_neighbours_both_init_types() {
        // No neighbour info (cond_l = cond_a = 0). Both P-slice (init 1)
        // and B-slice (init 2) initTypes round-trip the flag value.
        for it in [1u8, 2] {
            for flag in [false, true] {
                assert_eq!(
                    inter_affine_flag_round_trip(flag, it, false, false, true, false, false, true,),
                    flag,
                    "inter_affine_flag round trip failed at init={it} flag={flag}"
                );
            }
        }
    }

    #[test]
    fn inter_affine_flag_round_trips_with_one_active_neighbour() {
        // Left neighbour was an affine inter CU → cond_l = 1 → ctxInc = 1.
        for flag in [false, true] {
            assert_eq!(
                inter_affine_flag_round_trip(
                    flag, 2, // B-slice
                    false, true, true, // left InterAffineFlag, available
                    false, false, true,
                ),
                flag
            );
            // Above neighbour was a sub-block-merge CU → cond_a = 1.
            assert_eq!(
                inter_affine_flag_round_trip(flag, 2, false, false, true, true, false, true,),
                flag
            );
        }
    }

    #[test]
    fn inter_affine_flag_round_trips_with_both_active_neighbours() {
        // Both neighbours contribute → ctxInc = 2 (max).
        for flag in [false, true] {
            for it in [1u8, 2] {
                assert_eq!(
                    inter_affine_flag_round_trip(flag, it, true, false, true, false, true, true,),
                    flag
                );
            }
        }
    }

    #[test]
    fn inter_affine_flag_unavailable_neighbour_masks_active_flags() {
        // InterAffineFlag set on left but available_l = false should
        // contribute 0 to ctxInc — the round-trip still works.
        for flag in [false, true] {
            assert_eq!(
                inter_affine_flag_round_trip(
                    flag, 2, false, true, false, // left affine but unavail
                    false, true, true, // above affine + avail
                ),
                flag
            );
        }
    }

    #[test]
    fn inter_affine_flag_per_ctx_slots_are_addressable() {
        // Defensive: confirm that for every legal (init_type, ctxInc)
        // pair the slot index lands inside the per-Table 84 6-entry
        // bundle. Mirrors `merge_subblock_flag_per_ctx_slots_are_addressable`
        // because the two tables share shape.
        for it in [1u8, 2] {
            let ctxs = LeafCuCtxs::init_with_init_type(26, it);
            let init_off = (it as usize - 1) * 3;
            for inc in 0..=2usize {
                let slot = init_off + inc;
                assert!(
                    slot < ctxs.inter_affine_flag.len(),
                    "slot {slot} out of range for init_type {it}"
                );
            }
        }
    }

    #[test]
    fn inter_affine_flag_ctx_bundle_disjoint_from_merge_subblock_flag() {
        // The reader uses *separate* CABAC state machines for the two
        // syntax elements (Table 84 vs Table 107). Confirm the two
        // bundles are independent vectors of contexts — flipping one
        // must not perturb the other's `pState`.
        let mut ctxs = LeafCuCtxs::init_with_init_type(26, 1);
        let baseline_subblock: Vec<_> = ctxs
            .merge_subblock_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        let baseline_affine: Vec<_> = ctxs
            .inter_affine_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        // Sanity: the two tables must NOT initialise to identical
        // pState pairs — Table 84 and Table 107 carry different
        // initValue / shiftIdx rows per the spec transcription.
        assert_ne!(
            baseline_subblock, baseline_affine,
            "Tables 84 and 107 should initialise to different ctx state"
        );
        // Drive a couple of decisions through one bundle and confirm
        // the other is untouched.
        let mut enc = ArithEncoder::new();
        enc.encode_decision(&mut ctxs.inter_affine_flag[0], 1)
            .unwrap();
        enc.encode_decision(&mut ctxs.inter_affine_flag[1], 0)
            .unwrap();
        let after_subblock: Vec<_> = ctxs
            .merge_subblock_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        assert_eq!(
            after_subblock, baseline_subblock,
            "driving inter_affine_flag must not perturb merge_subblock_flag state"
        );
    }

    // ---- Round-159: §7.3.11.7 `cu_affine_type_flag` reader round-trips ----
    //
    // The encoder mirror duplicates the reader's CABAC bin emission so a
    // round-trip can be staged without a live encoder pipeline. The same
    // pattern is used by the round-152 `inter_affine_flag` tests above.

    /// Encoder mirror of `read_cu_affine_type_flag` driving the same
    /// context bundle bin-for-bin per Table 132's deterministic
    /// `ctxInc = 0` and the Table 85 per-initType slot.
    fn encode_cu_affine_type_flag(enc: &mut ArithEncoder, ctxs: &mut LeafCuCtxs, flag: bool) {
        // Per Table 132 / Table 133 the ctxInc is the deterministic 0
        // (no neighbour lookup). The per-initType slot picks
        // `init_type - 1` directly into the 2-entry Table 85 bundle.
        debug_assert!(ctxs.init_type >= 1);
        let n = ctxs.cu_affine_type_flag.len() - 1;
        let slot = (ctxs.init_type as usize).saturating_sub(1).min(n);
        let bit = if flag { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.cu_affine_type_flag[slot], bit)
            .unwrap();
    }

    /// Per-bin round-trip helper for `cu_affine_type_flag`. Builds a
    /// fresh CABAC stream with one bin and reads it back through the
    /// matching context slot.
    fn cu_affine_type_flag_round_trip(flag: bool, init_type: u8) -> bool {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_cu_affine_type_flag(&mut enc, &mut enc_ctxs, flag);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_cu_affine_type_flag().unwrap()
    }

    #[test]
    fn cu_affine_type_flag_round_trips_both_init_types() {
        // The deterministic `ctxInc = 0` means there is exactly one
        // ctx-coded path per non-I initType. Both P-slice (init 1) and
        // B-slice (init 2) round-trip both flag values bit-for-bit.
        for it in [1u8, 2] {
            for flag in [false, true] {
                assert_eq!(
                    cu_affine_type_flag_round_trip(flag, it),
                    flag,
                    "cu_affine_type_flag round trip failed at init={it} flag={flag}"
                );
            }
        }
    }

    #[test]
    fn cu_affine_type_flag_per_init_type_slots_are_addressable() {
        // Defensive: confirm every legal init_type lands inside the
        // 2-entry Table 85 bundle.
        for it in [1u8, 2] {
            let ctxs = LeafCuCtxs::init_with_init_type(26, it);
            let slot = (it as usize) - 1;
            assert!(
                slot < ctxs.cu_affine_type_flag.len(),
                "slot {slot} out of range for init_type {it}"
            );
        }
    }

    #[test]
    fn cu_affine_type_flag_ctx_bundle_disjoint_from_inter_affine_flag() {
        // The reader uses *separate* CABAC state machines for
        // `inter_affine_flag` (Table 84, 6 ctxIdx) and
        // `cu_affine_type_flag` (Table 85, 2 ctxIdx). Confirm the two
        // bundles initialise independently and that driving one does
        // not perturb the other.
        let mut ctxs = LeafCuCtxs::init_with_init_type(26, 2);
        let baseline_inter: Vec<_> = ctxs
            .inter_affine_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        let baseline_type: Vec<_> = ctxs
            .cu_affine_type_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        // Sanity: the two tables MUST initialise to different pState
        // pairs (Table 84 initValue {12,13,14,19,13,6} vs Table 85
        // initValue {35,35}).
        assert_ne!(
            baseline_inter, baseline_type,
            "Tables 84 and 85 should initialise to different ctx state"
        );
        // Drive a decision through cu_affine_type_flag and verify
        // inter_affine_flag is untouched.
        let mut enc = ArithEncoder::new();
        enc.encode_decision(&mut ctxs.cu_affine_type_flag[0], 1)
            .unwrap();
        enc.encode_decision(&mut ctxs.cu_affine_type_flag[1], 0)
            .unwrap();
        let after_inter: Vec<_> = ctxs
            .inter_affine_flag
            .iter()
            .map(|c| (c.p_state_idx0, c.p_state_idx1, c.shift_idx))
            .collect();
        assert_eq!(
            after_inter, baseline_inter,
            "driving cu_affine_type_flag must not perturb inter_affine_flag state"
        );
    }

    #[test]
    fn cu_affine_type_flag_init_pstate_matches_table_85() {
        // Pin the per-initType ctx initialisation: Table 85 says
        // initValue = [35, 35], shiftIdx = [4, 4]. Both initType 1 and
        // initType 2 share the same row.
        let ctxs1 = LeafCuCtxs::init_with_init_type(26, 1);
        let ctxs2 = LeafCuCtxs::init_with_init_type(26, 2);
        assert_eq!(ctxs1.cu_affine_type_flag[0].shift_idx, 4);
        assert_eq!(ctxs2.cu_affine_type_flag[1].shift_idx, 4);
        // Both contexts share initValue 35 → identical pState pair
        // after initialisation against the same SliceQpY.
        assert_eq!(
            (
                ctxs1.cu_affine_type_flag[0].p_state_idx0,
                ctxs1.cu_affine_type_flag[0].p_state_idx1,
            ),
            (
                ctxs2.cu_affine_type_flag[1].p_state_idx0,
                ctxs2.cu_affine_type_flag[1].p_state_idx1,
            ),
            "Table 85 has identical rows for both initTypes (initValue 35 / shiftIdx 4)"
        );
    }

    #[test]
    fn cu_affine_type_flag_round_trip_independent_runs_recover_both_values() {
        // Two independent fresh-stream round-trips (no shared CABAC
        // state) should each recover the flag — verifying the reader
        // doesn't depend on a prior decision having been consumed off
        // a different bundle.
        assert!(!cu_affine_type_flag_round_trip(false, 2));
        assert!(cu_affine_type_flag_round_trip(true, 2));
        assert!(!cu_affine_type_flag_round_trip(false, 1));
        assert!(cu_affine_type_flag_round_trip(true, 1));
    }

    // ---- Round-164: §7.3.11.7 non-merge inter affine-syntax
    // dispatcher ----
    //
    // The dispatcher composes the round-152 `read_inter_affine_flag` and
    // the round-159 `read_cu_affine_type_flag` readers under the
    // §7.3.11.7 affine-portion gating cascade, then folds the two
    // decisions through `crate::affine::derive_motion_model_idc`
    // (§8.5.5.2 eq. 160) into a typed `MotionModel`.

    /// Build a hand-rolled CABAC bitstream that emits the two affine
    /// syntax bins corresponding to the given gate state + expected
    /// flag pair, then drive the dispatcher and return the resulting
    /// decision. Mirrors the encoder-side helpers above for the
    /// individual readers but bundles them so the dispatcher's
    /// gating cascade is exercised end-to-end.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_non_merge_inter_affine_round_trip(
        init_type: u8,
        gate: NonMergeInterAffineGate,
        inter_affine_flag: bool,
        cu_affine_type_flag: bool,
    ) -> NonMergeInterAffineDecision {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);

        // Only emit a bin for `inter_affine_flag` if the outer gate is
        // open — otherwise the dispatcher won't read one.
        if gate.outer_affine_gate_open() {
            encode_inter_affine_flag(
                &mut enc,
                &mut enc_ctxs,
                inter_affine_flag,
                gate.left_merge_subblock,
                gate.left_inter_affine,
                gate.left_available,
                gate.above_merge_subblock,
                gate.above_inter_affine,
                gate.above_available,
            );
        }
        // Only emit a bin for `cu_affine_type_flag` if the inner gate is
        // open against the value we just (notionally) emitted.
        let effective_inter_affine = if gate.outer_affine_gate_open() {
            inter_affine_flag
        } else {
            false
        };
        if gate.inner_6param_gate_open(effective_inter_affine) {
            encode_cu_affine_type_flag(&mut enc, &mut enc_ctxs, cu_affine_type_flag);
        }
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .read_non_merge_inter_affine(&gate)
            .expect("dispatcher succeeds")
    }

    #[test]
    fn dispatcher_translational_when_outer_gate_closed_sps() {
        // sps_affine_enabled_flag == 0 → outer gate closed → both flags
        // inferred 0 → MotionModel::Translational regardless of block
        // size or neighbour state.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: false,
            sps_6param_affine_enabled: true, // irrelevant when outer closed
            cb_width: 32,
            cb_height: 32,
            left_available: true,
            above_available: true,
            left_inter_affine: true,
            above_inter_affine: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, true);
        assert_eq!(
            d,
            NonMergeInterAffineDecision {
                inter_affine_flag: false,
                cu_affine_type_flag: false,
                motion_model: crate::affine::MotionModel::Translational,
            }
        );
    }

    #[test]
    fn dispatcher_translational_when_outer_gate_closed_block_size() {
        // sps_affine_enabled_flag == 1 but cbWidth < 16 (or cbHeight <
        // 16) → outer gate closed.
        for (cb_w, cb_h) in [(8u32, 32u32), (32, 8), (16, 8), (8, 16)] {
            let gate = NonMergeInterAffineGate {
                sps_affine_enabled: true,
                sps_6param_affine_enabled: true,
                cb_width: cb_w,
                cb_height: cb_h,
                left_available: true,
                above_available: true,
                ..NonMergeInterAffineGate::default()
            };
            assert!(!gate.outer_affine_gate_open());
            let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, true);
            assert!(!d.inter_affine_flag);
            assert!(!d.cu_affine_type_flag);
            assert_eq!(d.motion_model, crate::affine::MotionModel::Translational);
        }
    }

    #[test]
    fn dispatcher_translational_when_inter_affine_flag_reads_zero() {
        // Outer gate open, but the bitstream encodes inter_affine_flag
        // = 0 — the inner 6-param gate then stays closed and
        // cu_affine_type_flag is not signalled.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: true,
            cb_width: 16,
            cb_height: 16,
            left_available: true,
            above_available: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, false, false);
        assert!(!d.inter_affine_flag);
        assert!(!d.cu_affine_type_flag);
        assert_eq!(d.motion_model, crate::affine::MotionModel::Translational);
    }

    #[test]
    fn dispatcher_affine4param_when_inner_gate_closed_by_sps() {
        // sps_6param_affine_enabled_flag == 0 → only inter_affine_flag
        // is signalled. inter_affine_flag = 1 → MotionModelIdc = 1
        // (4-param affine), cu_affine_type_flag inferred 0.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: false,
            cb_width: 32,
            cb_height: 16,
            left_available: true,
            above_available: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, false);
        assert!(d.inter_affine_flag);
        assert!(!d.cu_affine_type_flag);
        assert_eq!(d.motion_model, crate::affine::MotionModel::Affine4Param);
        assert_eq!(d.motion_model.idc(), 1);
    }

    #[test]
    fn dispatcher_affine4param_when_inner_bin_reads_zero() {
        // Both gates open; the encoder emits inter_affine_flag = 1
        // followed by cu_affine_type_flag = 0 → MotionModelIdc = 1.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: true,
            cb_width: 16,
            cb_height: 32,
            left_available: true,
            above_available: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, false);
        assert!(d.inter_affine_flag);
        assert!(!d.cu_affine_type_flag);
        assert_eq!(d.motion_model, crate::affine::MotionModel::Affine4Param);
    }

    #[test]
    fn dispatcher_affine6param_full_path() {
        // Both gates open; encoder emits inter_affine_flag = 1 +
        // cu_affine_type_flag = 1 → MotionModelIdc = 2 (6-param).
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: true,
            cb_width: 32,
            cb_height: 32,
            left_available: true,
            above_available: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, true);
        assert!(d.inter_affine_flag);
        assert!(d.cu_affine_type_flag);
        assert_eq!(d.motion_model, crate::affine::MotionModel::Affine6Param);
        assert_eq!(d.motion_model.idc(), 2);
    }

    #[test]
    fn dispatcher_round_trips_both_init_types() {
        // Both non-I initTypes (P-slice = 1, B-slice = 2) round-trip the
        // full 4×combination matrix of (gate-open, gate-closed) for the
        // 6-param inner gate together with the outer-gate-open case.
        let cases = [
            // (sps_6param_enabled, inter_affine, cu_affine_type,
            //  expected motion model)
            (
                false,
                false,
                false,
                crate::affine::MotionModel::Translational,
            ),
            (false, true, false, crate::affine::MotionModel::Affine4Param),
            (
                true,
                false,
                false,
                crate::affine::MotionModel::Translational,
            ),
            (true, true, false, crate::affine::MotionModel::Affine4Param),
            (true, true, true, crate::affine::MotionModel::Affine6Param),
        ];
        for it in [1u8, 2] {
            for (sps_6p, ia, cat, expected) in cases {
                let gate = NonMergeInterAffineGate {
                    sps_affine_enabled: true,
                    sps_6param_affine_enabled: sps_6p,
                    cb_width: 16,
                    cb_height: 16,
                    left_available: true,
                    above_available: true,
                    ..NonMergeInterAffineGate::default()
                };
                let d = dispatch_non_merge_inter_affine_round_trip(it, gate, ia, cat);
                assert_eq!(
                    d.motion_model, expected,
                    "init={it} sps_6p={sps_6p} ia={ia} cat={cat}: expected {:?}, got {:?}",
                    expected, d.motion_model
                );
                assert_eq!(d.inter_affine_flag, ia);
                // cu_affine_type_flag is only `cat` when the inner gate
                // was actually opened (sps_6p && ia); otherwise it's
                // the §7.4.12.7 inferred 0.
                let expected_cat = sps_6p && ia && cat;
                assert_eq!(d.cu_affine_type_flag, expected_cat);
            }
        }
    }

    #[test]
    fn dispatcher_uses_neighbour_state_for_inter_affine_flag_ctxinc() {
        // Vary the neighbour state across the three ctxInc values (0 /
        // 1 / 2) and confirm the round-trip still recovers the flag in
        // every case — i.e. the dispatcher really threads neighbour
        // state into the inter_affine_flag CABAC ctxInc derivation.
        let neighbour_configs: &[(bool, bool, bool, bool, bool, bool)] = &[
            // (left_msb, left_inter, left_avail, above_msb, above_inter, above_avail)
            (false, false, true, false, false, true), // cond_l=0, cond_a=0 → ctxInc=0
            (true, false, true, false, false, true),  // cond_l=1, cond_a=0 → ctxInc=1
            (false, false, true, false, true, true),  // cond_l=0, cond_a=1 → ctxInc=1
            (true, false, true, false, true, true),   // cond_l=1, cond_a=1 → ctxInc=2
        ];
        for (l_msb, l_inter, l_avail, a_msb, a_inter, a_avail) in neighbour_configs.iter().copied()
        {
            for flag in [false, true] {
                let gate = NonMergeInterAffineGate {
                    sps_affine_enabled: true,
                    sps_6param_affine_enabled: true,
                    cb_width: 16,
                    cb_height: 16,
                    left_merge_subblock: l_msb,
                    left_inter_affine: l_inter,
                    left_available: l_avail,
                    above_merge_subblock: a_msb,
                    above_inter_affine: a_inter,
                    above_available: a_avail,
                };
                // For flag == true, also drive cu_affine_type_flag = 0
                // so the inner gate exercises one bin too.
                let d = dispatch_non_merge_inter_affine_round_trip(2, gate, flag, false);
                assert_eq!(
                    d.inter_affine_flag, flag,
                    "neighbour=({l_msb},{l_inter},{l_avail},{a_msb},{a_inter},{a_avail}) flag={flag}"
                );
            }
        }
    }

    #[test]
    fn dispatcher_inferences_match_section_7_4_12_7() {
        // §7.4.12.7 inference: any syntax element not present is
        // inferred to 0. Walk every gate-closed combination and check
        // the decision struct carries (false, false, Translational) /
        // (true, false, Affine4Param) as appropriate.
        //
        // Case 1: outer gate closed via sps_affine_enabled = 0 →
        //         both flags inferred 0.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: false,
            sps_6param_affine_enabled: true,
            cb_width: 32,
            cb_height: 32,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, false, false);
        assert!(!d.inter_affine_flag);
        assert!(!d.cu_affine_type_flag);
        // Case 2: outer open, inner closed by sps_6p = 0,
        //         inter_affine_flag = 1 → cu_affine_type_flag inferred 0.
        let gate = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: false,
            cb_width: 16,
            cb_height: 16,
            left_available: true,
            above_available: true,
            ..NonMergeInterAffineGate::default()
        };
        let d = dispatch_non_merge_inter_affine_round_trip(2, gate, true, false);
        assert!(d.inter_affine_flag);
        assert!(!d.cu_affine_type_flag);
        assert_eq!(d.motion_model, crate::affine::MotionModel::Affine4Param);
    }

    #[test]
    fn dispatcher_gate_outer_affine_gate_open_matches_spec_text() {
        // Pin the boolean function in `outer_affine_gate_open` against
        // the §7.3.11.7 text: requires sps_affine_enabled_flag AND both
        // dimensions >= 16. Any single failure closes the gate.
        let base = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: true,
            cb_width: 16,
            cb_height: 16,
            ..NonMergeInterAffineGate::default()
        };
        assert!(base.outer_affine_gate_open());
        let mut g = base;
        g.sps_affine_enabled = false;
        assert!(!g.outer_affine_gate_open());
        let mut g = base;
        g.cb_width = 8;
        assert!(!g.outer_affine_gate_open());
        let mut g = base;
        g.cb_height = 8;
        assert!(!g.outer_affine_gate_open());
        // 128x128 / 16x128 etc. obviously remain open.
        let mut g = base;
        g.cb_width = 128;
        g.cb_height = 128;
        assert!(g.outer_affine_gate_open());
    }

    #[test]
    fn dispatcher_gate_inner_6param_gate_requires_both_inputs() {
        // `inner_6param_gate_open(inter_affine_flag)` is a 2-input AND
        // — sps_6param_affine_enabled_flag && inter_affine_flag.
        let g_off = NonMergeInterAffineGate {
            sps_affine_enabled: true,
            sps_6param_affine_enabled: false,
            cb_width: 16,
            cb_height: 16,
            ..NonMergeInterAffineGate::default()
        };
        assert!(!g_off.inner_6param_gate_open(true));
        assert!(!g_off.inner_6param_gate_open(false));
        let g_on = NonMergeInterAffineGate {
            sps_6param_affine_enabled: true,
            ..g_off
        };
        assert!(!g_on.inner_6param_gate_open(false));
        assert!(g_on.inner_6param_gate_open(true));
    }

    // ---- Round-146: §7.3.11.7 merge_data() wire-up of
    // merge_subblock_flag / merge_subblock_idx ----

    /// Build a hand-rolled CABAC payload that drives `decode_inter()`
    /// through the subblock-merge prologue: cu_skip_flag = 0,
    /// general_merge_flag = 1, then merge_subblock_flag plus
    /// (optionally) merge_subblock_idx. The CU is a non-skip merge CU,
    /// so per §7.3.11.5 no `cu_coded_flag` bin is present (the
    /// §7.4.12.5 inference reads 1) and the MODE_INTER
    /// `transform_unit()` follows directly: `tu_cb_coded_flag(0)`,
    /// `tu_cr_coded_flag(0)` (luma CBF then inferred to 1 — no bin)
    /// and a `cb_w × cb_h` luma `residual_coding()` TB carrying a
    /// single DC level of 5.
    fn build_subblock_merge_payload(
        slice_qp: i32,
        init_type: u8,
        merge_subblock_flag: bool,
        merge_subblock_idx: Option<(u32, u32)>, // (value, max_num_subblock_merge_cand)
        cb_w: usize,
        cb_h: usize,
    ) -> Vec<u8> {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag, ctx_inc_merge_subblock_flag,
        };
        use crate::residual_enc::{
            encode_tb_coefficients, write_tu_cb_coded_flag, write_tu_cr_coded_flag,
        };

        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);

        // cu_skip_flag(0). ctxInc derivation: no neighbours available.
        let skip_inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        let skip_slot = (init_type as usize) * 3 + skip_inc;
        enc.encode_decision(&mut ctxs.cu_skip_flag[skip_slot], 0)
            .unwrap();

        // pred_mode_flag(0) — MODE_INTER (r409: §7.3.11.5 parses the
        // bin on P/B when cu_skip == 0 and the CU is not 4x4).
        let pm_inc = crate::ctx::ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        let pm_n = ctxs.pred_mode_flag.len() - 1;
        let pm_slot = ((init_type as usize).saturating_sub(1) * 2 + pm_inc).min(pm_n);
        enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 0)
            .unwrap();

        // general_merge_flag(1).
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        let gm_slot = (init_type as usize + gm_inc).min(gm_n);
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_slot], 1)
            .unwrap();

        // merge_subblock_flag — Table 107 / §9.3.4.2.2 ctxInc with no
        // neighbours (all-false).
        let inc = ctx_inc_merge_subblock_flag(false, false, false, false, false, false) as usize;
        let init_off = (init_type as usize).saturating_sub(1) * 3;
        let n = ctxs.merge_subblock_flag.len() - 1;
        let sb_slot = (init_off + inc).min(n);
        let sb_bit = if merge_subblock_flag { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.merge_subblock_flag[sb_slot], sb_bit)
            .unwrap();

        if merge_subblock_flag {
            if let Some((value, max_cand)) = merge_subblock_idx {
                encode_merge_subblock_idx(&mut enc, &mut ctxs, value, max_cand);
            }
            // transform_unit() (cu_coded_flag inferred 1 per §7.4.12.5):
            // tu_cb_coded(0), tu_cr_coded(0) → luma CBF inferred 1 (no
            // bin), then a single-DC luma residual TB.
            write_tu_cb_coded_flag(&mut enc, &mut ctxs.residual, false, false).unwrap();
            write_tu_cr_coded_flag(&mut enc, &mut ctxs.residual, false, false, false).unwrap();
            let mut levels = vec![0i32; cb_w * cb_h];
            levels[0] = 5;
            encode_tb_coefficients(&mut enc, &mut ctxs.residual, cb_w, cb_h, 0, &levels).unwrap();
        }

        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        padded
    }

    /// Round-338 (re-shaped r406): like [`build_subblock_merge_payload`]
    /// but with a caller-supplied luma residual. Per §7.3.11.5 a merge
    /// CU carries no `cu_coded_flag` bin (inference = 1 for non-skip),
    /// so the MODE_INTER `transform_unit()` follows directly:
    /// `tu_cb_coded_flag(0)`, `tu_cr_coded_flag(0)` (so the
    /// luma CBF is inferred to 1 with no bin), then a `cbW × cbH`
    /// luma `residual_coding()` carrying `levels`. `cu_qp_delta` is
    /// not enabled in `tools_for_subblock_merge`, so no QP-delta bins
    /// are emitted.
    fn build_subblock_merge_payload_with_residual(
        slice_qp: i32,
        init_type: u8,
        cb_w: usize,
        cb_h: usize,
        levels: &[i32],
    ) -> Vec<u8> {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag, ctx_inc_merge_subblock_flag,
        };
        use crate::residual_enc::{
            encode_tb_coefficients, write_tu_cb_coded_flag, write_tu_cr_coded_flag,
        };

        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);

        let skip_inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        let skip_slot = (init_type as usize) * 3 + skip_inc;
        enc.encode_decision(&mut ctxs.cu_skip_flag[skip_slot], 0)
            .unwrap();

        // pred_mode_flag(0) — MODE_INTER (r409: §7.3.11.5 parses the
        // bin on P/B when cu_skip == 0 and the CU is not 4x4).
        let pm_inc = crate::ctx::ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        let pm_n = ctxs.pred_mode_flag.len() - 1;
        let pm_slot = ((init_type as usize).saturating_sub(1) * 2 + pm_inc).min(pm_n);
        enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 0)
            .unwrap();

        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        let gm_slot = (init_type as usize + gm_inc).min(gm_n);
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_slot], 1)
            .unwrap();

        // merge_subblock_flag(1) → short-circuits the regular tree.
        let inc = ctx_inc_merge_subblock_flag(false, false, false, false, false, false) as usize;
        let init_off = (init_type as usize).saturating_sub(1) * 3;
        let n = ctxs.merge_subblock_flag.len() - 1;
        let sb_slot = (init_off + inc).min(n);
        enc.encode_decision(&mut ctxs.merge_subblock_flag[sb_slot], 1)
            .unwrap();
        // merge_subblock_idx(0) with max_cand = 5.
        encode_merge_subblock_idx(&mut enc, &mut ctxs, 0, 5);

        // transform_unit() (no cu_coded_flag bin — §7.4.12.5 inference
        // = 1 for a non-skip merge CU): tu_cb_coded(0),
        // tu_cr_coded(0) → luma CBF
        // inferred 1 (no bin), then the luma residual_coding TB.
        write_tu_cb_coded_flag(&mut enc, &mut ctxs.residual, false, false).unwrap();
        write_tu_cr_coded_flag(&mut enc, &mut ctxs.residual, false, false, false).unwrap();
        encode_tb_coefficients(&mut enc, &mut ctxs.residual, cb_w, cb_h, 0, levels).unwrap();

        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        padded
    }

    fn tools_for_subblock_merge(max_num_subblock_merge_cand: u32) -> CuToolFlags {
        CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            slice_is_inter: true,
            max_num_merge_cand: 6,
            max_num_subblock_merge_cand,
            ..CuToolFlags::default()
        }
    }

    /// Round-146: §7.3.11.7 size gate closed (`cbW < 8` or `cbH < 8`)
    /// → `merge_subblock_flag` is NOT parsed and inferred to 0
    /// per §7.4.12.7; the reader falls through to the regular-merge
    /// path. We pick a 4×8 CU so the gate `cbWidth >= 8 && cbHeight
    /// >= 8` is closed by the width side.
    #[test]
    fn merge_subblock_gate_closed_by_cb_width_no_bin_consumed() {
        let slice_qp = 26;
        let init_type = 1u8;
        // Payload built for a *non*-subblock path (only cu_skip + gm).
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag};
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let skip_inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        let skip_slot = (init_type as usize) * 3 + skip_inc;
        enc.encode_decision(&mut ctxs.cu_skip_flag[skip_slot], 0)
            .unwrap();

        // pred_mode_flag(0) — MODE_INTER (r409: §7.3.11.5 parses the
        // bin on P/B when cu_skip == 0 and the CU is not 4x4).
        let pm_inc = crate::ctx::ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        let pm_n = ctxs.pred_mode_flag.len() - 1;
        let pm_slot = ((init_type as usize).saturating_sub(1) * 2 + pm_inc).min(pm_n);
        enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 0)
            .unwrap();
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        let gm_slot = (init_type as usize + gm_inc).min(gm_n);
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_slot], 1)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 64]);

        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 4,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        // Falls through to the regular-merge path. The remaining
        // syntax may surface Unsupported (round-30 cu_coded_flag etc.)
        // — what matters here is the merge_subblock_flag inference.
        let _ = reader.decode(&mut info, &mut residual, &neigh);
        assert!(
            !info.inter.merge_data.merge_subblock_flag,
            "gate closed by cb_width=4 should infer merge_subblock_flag = 0"
        );
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 0);
    }

    /// Round-146: `MaxNumSubblockMergeCand == 0` (eq. 85 produces 0
    /// when both `sps_affine_enabled_flag == 0` and
    /// `sps_sbtmvp_enabled_flag * ph_temporal_mvp_enabled_flag == 0`)
    /// → §7.3.11.7 gate closed; `merge_subblock_flag` not parsed,
    /// inferred to 0.
    #[test]
    fn merge_subblock_gate_closed_by_max_cand_zero() {
        let slice_qp = 26;
        let init_type = 1u8;
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag};
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let skip_inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        let skip_slot = (init_type as usize) * 3 + skip_inc;
        enc.encode_decision(&mut ctxs.cu_skip_flag[skip_slot], 0)
            .unwrap();

        // pred_mode_flag(0) — MODE_INTER (r409: §7.3.11.5 parses the
        // bin on P/B when cu_skip == 0 and the CU is not 4x4).
        let pm_inc = crate::ctx::ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        let pm_n = ctxs.pred_mode_flag.len() - 1;
        let pm_slot = ((init_type as usize).saturating_sub(1) * 2 + pm_inc).min(pm_n);
        enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 0)
            .unwrap();
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        let gm_slot = (init_type as usize + gm_inc).min(gm_n);
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_slot], 1)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 64]);

        let tools = tools_for_subblock_merge(0);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let _ = reader.decode(&mut info, &mut residual, &neigh);
        assert!(!info.inter.merge_data.merge_subblock_flag);
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 0);
    }

    /// Round-146: gate OPEN (cbW=cbH=16, MaxNumSubblockMergeCand=5)
    /// and the wire-side `merge_subblock_flag` decodes 0; the reader
    /// must not consume a `merge_subblock_idx` bin and must continue
    /// into the regular-merge tree. We can't easily assert on the
    /// downstream tree outcome here (the all-zero / hand-crafted
    /// stream may surface Unsupported on later syntax), so we just
    /// verify that the wired flag is 0.
    #[test]
    fn merge_subblock_gate_open_flag_zero_falls_through() {
        let slice_qp = 26;
        let init_type = 1u8;
        let payload = build_subblock_merge_payload(slice_qp, init_type, false, None, 16, 16);

        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let _ = reader.decode(&mut info, &mut residual, &neigh);
        assert!(!info.inter.merge_data.merge_subblock_flag);
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 0);
    }

    /// Round-146: gate OPEN, `merge_subblock_flag = 1`, then the
    /// `merge_subblock_idx` TR bin selects slot 0. The reader takes
    /// the subblock-merge branch and short-circuits the regular tree
    /// (no `regular_merge_flag` bin consumed). Per §7.3.11.5 no
    /// `cu_coded_flag` bin follows a merge CU — the inferred value 1
    /// puts the `transform_unit()` directly on the wire (chroma CBFs
    /// 0 → luma CBF inferred 1 → single-DC luma TB).
    #[test]
    fn merge_subblock_gate_open_flag_one_idx_zero_decodes_clean() {
        let slice_qp = 26;
        let init_type = 1u8;
        let payload = build_subblock_merge_payload(slice_qp, init_type, true, Some((0, 5)), 16, 16);

        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("subblock-merge path with merge_subblock_idx=0 must decode clean");
        assert!(info.inter.merge_data.merge_subblock_flag);
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 0);
        assert!(!info.inter.merge_data.regular_merge_flag); // not parsed.
        assert!(!info.inter.merge_data.mmvd_merge_flag);
        assert!(!info.inter.merge_data.ciip_flag);
        assert!(!info.inter.merge_data.gpm_flag);
        // §7.4.12.5 cu_coded_flag inference = 1 (non-skip merge) →
        // chroma CBFs read 0 → luma CBF inferred 1.
        assert!(info.tu_y_coded_flag);
        assert!(!info.tu_cb_coded_flag);
        assert!(!info.tu_cr_coded_flag);
        assert_eq!(residual.luma_levels[0], 5);
    }

    /// Round-146: gate OPEN, `merge_subblock_flag = 1`, with a non-
    /// zero `merge_subblock_idx` (value 3 out of cMax = 4). Exercises
    /// the TR ctx-coded bin0 + bypass tail to drive the
    /// `subblockMergeCandList` slot selector beyond the head.
    #[test]
    fn merge_subblock_gate_open_flag_one_idx_three_decodes_clean() {
        let slice_qp = 26;
        let init_type = 2u8; // also exercise init_type-2 slot offset.
        let payload = build_subblock_merge_payload(slice_qp, init_type, true, Some((3, 5)), 32, 32);

        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 32,
            cb_height: 32,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("subblock-merge path with merge_subblock_idx=3 must decode clean");
        assert!(info.inter.merge_data.merge_subblock_flag);
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 3);
    }

    /// Round-338 (re-shaped r406): a non-skip subblock-merge inter CU
    /// decodes its MODE_INTER `transform_unit()` residual directly —
    /// per §7.3.11.5 there is no `cu_coded_flag` bin for a merge CU
    /// (§7.4.12.5 inference = 1). With both chroma CBFs 0 the
    /// luma CBF is inferred to 1 (no bin), and a luma `residual_coding`
    /// TB carrying a single DC level round-trips into
    /// `residual.luma_levels`.
    #[test]
    fn merge_subblock_cu_coded_one_decodes_inter_residual() {
        let slice_qp = 26;
        let init_type = 1u8;
        let cb_w = 16usize;
        let cb_h = 16usize;
        let mut levels = vec![0i32; cb_w * cb_h];
        levels[0] = 5; // DC.
        let payload =
            build_subblock_merge_payload_with_residual(slice_qp, init_type, cb_w, cb_h, &levels);

        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: cb_w as u32,
            cb_height: cb_h as u32,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("subblock-merge CU with cu_coded=1 must decode its inter residual");
        assert!(info.inter.merge_data.merge_subblock_flag);
        // Luma CBF inferred 1; chroma CBFs read as 0.
        assert!(info.tu_y_coded_flag);
        assert!(!info.tu_cb_coded_flag);
        assert!(!info.tu_cr_coded_flag);
        // Residual coefficients round-tripped.
        assert_eq!(residual.luma_levels.len(), cb_w * cb_h);
        assert_eq!(residual.luma_levels[0], 5);
        assert!(residual.cb_levels.is_empty());
        assert!(residual.cr_levels.is_empty());
    }

    /// Round-146: gate OPEN, `merge_subblock_flag = 1`, and
    /// `MaxNumSubblockMergeCand == 1` — §7.3.11.7 suppresses the
    /// `merge_subblock_idx` parse (cMax = 0). The reader's existing
    /// `read_merge_subblock_idx` returns 0 without consuming bits,
    /// matching the §7.4.12.7 inference.
    #[test]
    fn merge_subblock_idx_suppressed_when_max_cand_equals_one() {
        let slice_qp = 26;
        let init_type = 1u8;
        let payload = build_subblock_merge_payload(slice_qp, init_type, true, None, 8, 8);

        let tools = tools_for_subblock_merge(1);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("subblock-merge path with cMax=0 idx-suppression must decode clean");
        assert!(info.inter.merge_data.merge_subblock_flag);
        assert_eq!(info.inter.merge_data.merge_subblock_idx, 0);
    }

    /// Round-146: confirm that `CuToolFlags::default()` keeps
    /// `max_num_subblock_merge_cand == 0` so pre-r146 tests
    /// (slice_is_inter = false / intra-only) never accidentally open
    /// the new gate.
    #[test]
    fn cu_tool_flags_default_keeps_max_num_subblock_merge_cand_zero() {
        let tools = CuToolFlags::default();
        assert_eq!(tools.max_num_subblock_merge_cand, 0);
    }

    // ---- Round-193: §7.3.10.10 amvr_flag + amvr_precision_idx readers ----

    /// Test-private encoder mirror of `read_amvr_flag`. Single ctx-coded
    /// FL `cMax = 1` bin at slot `(init_type - 1) * 2 +
    /// ctx_inc_amvr_flag(inter_affine_flag, false)`.
    fn encode_amvr_flag(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        flag: bool,
        inter_affine_flag: bool,
    ) {
        let inc = crate::amvr::ctx_inc_amvr_flag(inter_affine_flag, false) as usize;
        let init_off = (ctxs.init_type as usize).saturating_sub(1) * 2;
        let n = ctxs.amvr_flag.len() - 1;
        let slot = (init_off + inc).min(n);
        let bit = if flag { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.amvr_flag[slot], bit).unwrap();
    }

    /// Test-private encoder mirror of `read_amvr_precision_idx`. TR
    /// with `cMax = (non-affine && non-IBC) ? 2 : 1`; bin 0 ctx-coded
    /// at slot `init_type * 3 + ctx_inc_amvr_precision_idx(...)`, bin
    /// 1 (when reached) ctx-coded at slot `init_type * 3 + 1`.
    fn encode_amvr_precision_idx(
        enc: &mut ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        value: u32,
        inter_affine_flag: bool,
        mode_ibc: bool,
    ) {
        let cmax = crate::amvr::amvr_precision_idx_c_max(inter_affine_flag, mode_ibc);
        let init_off = ctxs.init_type as usize * 3;
        let n = ctxs.amvr_precision_idx.len() - 1;
        // Bin 0.
        let inc0 = crate::amvr::ctx_inc_amvr_precision_idx(inter_affine_flag, mode_ibc) as usize;
        let slot0 = (init_off + inc0).min(n);
        let bit0 = if value == 0 { 0 } else { 1 };
        enc.encode_decision(&mut ctxs.amvr_precision_idx[slot0], bit0)
            .unwrap();
        if bit0 == 0 {
            return;
        }
        if cmax < 2 {
            // Truncation: bin 0 = 1 ⇒ value = 1, no further bin.
            return;
        }
        // Bin 1.
        let inc1 = crate::amvr::ctx_inc_amvr_precision_idx_bin1() as usize;
        let slot1 = (init_off + inc1).min(n);
        let bit1 = if value >= 2 { 1 } else { 0 };
        enc.encode_decision(&mut ctxs.amvr_precision_idx[slot1], bit1)
            .unwrap();
    }

    fn amvr_flag_round_trip(flag: bool, inter_affine_flag: bool, init_type: u8) -> bool {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_amvr_flag(&mut enc, &mut enc_ctxs, flag, inter_affine_flag);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader.read_amvr_flag(inter_affine_flag).unwrap()
    }

    fn amvr_precision_idx_round_trip(
        value: u32,
        inter_affine_flag: bool,
        mode_ibc: bool,
        init_type: u8,
    ) -> u32 {
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        encode_amvr_precision_idx(&mut enc, &mut enc_ctxs, value, inter_affine_flag, mode_ibc);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, init_type);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        reader
            .read_amvr_precision_idx(inter_affine_flag, mode_ibc)
            .unwrap()
    }

    #[test]
    fn amvr_flag_round_trips_regular_path_both_init_types() {
        // Regular AMVR (inter_affine_flag = false) → ctxInc = 0. Both
        // P-slice (init 1) and B-slice (init 2) round-trip both flag
        // values.
        for it in [1u8, 2] {
            for flag in [false, true] {
                assert_eq!(
                    amvr_flag_round_trip(flag, false, it),
                    flag,
                    "regular amvr_flag round trip failed at init={it} flag={flag}"
                );
            }
        }
    }

    #[test]
    fn amvr_flag_round_trips_affine_path_both_init_types() {
        // Affine-AMVR (inter_affine_flag = true) → ctxInc = 1 → slot
        // (init_type - 1) * 2 + 1.
        for it in [1u8, 2] {
            for flag in [false, true] {
                assert_eq!(
                    amvr_flag_round_trip(flag, true, it),
                    flag,
                    "affine amvr_flag round trip failed at init={it} flag={flag}"
                );
            }
        }
    }

    #[test]
    fn amvr_precision_idx_regular_round_trips_all_values() {
        // Regular AMVR (non-affine && non-IBC) — cMax = 2 ⇒ {0, 1, 2}.
        // value 0 = bin0=0 (no trailing zero); value 1 = bin0=1,
        // bin1=0; value 2 = bin0=1, bin1=1 (TR truncation, no trailing
        // zero). Cover initType 1 (P) and 2 (B); initType 0 (I) is
        // included for spec completeness (the IBC-only path can hit
        // it).
        for it in [0u8, 1, 2] {
            for v in 0..=2u32 {
                assert_eq!(
                    amvr_precision_idx_round_trip(v, false, false, it),
                    v,
                    "regular amvr_precision_idx round trip failed at init={it} v={v}"
                );
            }
        }
    }

    #[test]
    fn amvr_precision_idx_affine_round_trips_all_values() {
        // Affine AMVR — cMax = 1 ⇒ {0, 1}. value 0 = bin0=0; value 1
        // = bin0=1 (TR truncation, no further bin).
        for it in [1u8, 2] {
            for v in 0..=1u32 {
                assert_eq!(
                    amvr_precision_idx_round_trip(v, true, false, it),
                    v,
                    "affine amvr_precision_idx round trip failed at init={it} v={v}"
                );
            }
        }
    }

    #[test]
    fn amvr_precision_idx_ibc_round_trips_all_values() {
        // IBC AMVR — cMax = 1 ⇒ {0, 1}. value 0 = bin0=0 (1 luma);
        // value 1 = bin0=1 (4 luma). IBC can appear in I, P, or B
        // slices so cover all three initTypes.
        for it in [0u8, 1, 2] {
            for v in 0..=1u32 {
                assert_eq!(
                    amvr_precision_idx_round_trip(v, false, true, it),
                    v,
                    "IBC amvr_precision_idx round trip failed at init={it} v={v}"
                );
            }
        }
    }

    #[test]
    fn amvr_gate_open_regular_arm() {
        // sps_amvr_enabled + not affine + any |Mvd*L0|/|Mvd*L1| != 0.
        let gate = AmvrGate {
            sps_amvr_enabled: true,
            sps_affine_amvr_enabled: false,
            inter_affine_flag: false,
            any_mvd_l0_l1_nonzero: true,
            any_mvd_cp_l0_l1_nonzero: false,
        };
        assert!(gate.is_open());
        // Zero MVD ⇒ gate closes.
        let gate2 = AmvrGate {
            any_mvd_l0_l1_nonzero: false,
            ..gate
        };
        assert!(!gate2.is_open());
        // SPS bit off ⇒ gate closes.
        let gate3 = AmvrGate {
            sps_amvr_enabled: false,
            ..gate
        };
        assert!(!gate3.is_open());
    }

    #[test]
    fn amvr_gate_open_affine_arm() {
        // sps_affine_amvr_enabled + inter_affine_flag + any CP-MVD != 0.
        let gate = AmvrGate {
            sps_amvr_enabled: false,
            sps_affine_amvr_enabled: true,
            inter_affine_flag: true,
            any_mvd_l0_l1_nonzero: false,
            any_mvd_cp_l0_l1_nonzero: true,
        };
        assert!(gate.is_open());
        // CP-MVD all-zero ⇒ gate closes.
        let gate2 = AmvrGate {
            any_mvd_cp_l0_l1_nonzero: false,
            ..gate
        };
        assert!(!gate2.is_open());
        // Affine-AMVR SPS bit off ⇒ gate closes.
        let gate3 = AmvrGate {
            sps_affine_amvr_enabled: false,
            ..gate
        };
        assert!(!gate3.is_open());
    }

    #[test]
    fn amvr_gate_arms_dont_cross() {
        // affine arm should NOT open just because the regular SPS bit
        // is set and the regular MVDs are non-zero.
        let gate = AmvrGate {
            sps_amvr_enabled: true,
            sps_affine_amvr_enabled: false,
            inter_affine_flag: true,
            any_mvd_l0_l1_nonzero: true,
            any_mvd_cp_l0_l1_nonzero: false,
        };
        assert!(!gate.is_open(), "affine CU must not open via regular MVD");
        // regular arm should NOT open under inter_affine_flag = 1.
        let gate2 = AmvrGate {
            sps_amvr_enabled: true,
            sps_affine_amvr_enabled: true,
            inter_affine_flag: true,
            any_mvd_l0_l1_nonzero: true,
            any_mvd_cp_l0_l1_nonzero: false,
        };
        assert!(!gate2.is_open(), "affine CU with no CP-MVD must not open");
    }

    #[test]
    fn amvr_dispatcher_closed_gate_returns_inference_defaults() {
        // Closed outer gate ⇒ amvr_flag = 0, amvr_precision_idx = 0,
        // AmvrShift = 2 (the §7.4.12.7 inference for non-IBC paths).
        // No bins are consumed from the bitstream; the dispatcher
        // doesn't touch the decoder state.
        let bytes = vec![0u8; 64];
        let mut dec = ArithDecoder::new(&bytes).unwrap();
        let mut ctxs = LeafCuCtxs::init_with_init_type(26, 2);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut ctxs, tools);
        let gate = AmvrGate::default();
        let (flag, idx, shift) = reader.read_amvr_inter_gated(&gate).unwrap();
        assert!(!flag);
        assert_eq!(idx, 0);
        assert_eq!(shift, crate::amvr::AmvrShift(2));
    }

    #[test]
    fn amvr_dispatcher_open_regular_round_trips() {
        // Open gate, regular arm, amvr_flag = 1, precision idx = 2
        // (4-luma) ⇒ shift = 6.
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, 2);
        encode_amvr_flag(&mut enc, &mut enc_ctxs, true, false);
        encode_amvr_precision_idx(&mut enc, &mut enc_ctxs, 2, false, false);
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, 2);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let gate = AmvrGate {
            sps_amvr_enabled: true,
            sps_affine_amvr_enabled: false,
            inter_affine_flag: false,
            any_mvd_l0_l1_nonzero: true,
            any_mvd_cp_l0_l1_nonzero: false,
        };
        let (flag, idx, shift) = reader.read_amvr_inter_gated(&gate).unwrap();
        assert!(flag);
        assert_eq!(idx, 2);
        assert_eq!(shift, crate::amvr::AmvrShift(6));
    }

    #[test]
    fn amvr_dispatcher_open_affine_round_trips_both_idx_values() {
        // Open affine arm, amvr_flag = 1, precision idx ∈ {0, 1} ⇒
        // shift ∈ {0, 4} (1/16-luma vs 1-luma).
        for (idx_in, expected_shift) in [(0u32, 0u32), (1u32, 4u32)] {
            let mut enc = ArithEncoder::new();
            let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, 2);
            encode_amvr_flag(&mut enc, &mut enc_ctxs, true, true);
            encode_amvr_precision_idx(&mut enc, &mut enc_ctxs, idx_in, true, false);
            enc.encode_terminate(1).unwrap();
            let mut padded = enc.finish();
            padded.extend_from_slice(&[0u8; 32]);
            let mut dec = ArithDecoder::new(&padded).unwrap();
            let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, 2);
            let tools = CuToolFlags::default();
            let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
            let gate = AmvrGate {
                sps_amvr_enabled: false,
                sps_affine_amvr_enabled: true,
                inter_affine_flag: true,
                any_mvd_l0_l1_nonzero: false,
                any_mvd_cp_l0_l1_nonzero: true,
            };
            let (flag, idx_out, shift) = reader.read_amvr_inter_gated(&gate).unwrap();
            assert!(flag);
            assert_eq!(idx_out, idx_in);
            assert_eq!(shift, crate::amvr::AmvrShift(expected_shift));
        }
    }

    #[test]
    fn amvr_dispatcher_open_gate_amvr_flag_zero_skips_precision_idx() {
        // Open gate but amvr_flag = 0 ⇒ precision_idx not consumed
        // (§7.4.12.7 inference applies). AmvrShift stays at 2.
        let mut enc = ArithEncoder::new();
        let mut enc_ctxs = LeafCuCtxs::init_with_init_type(26, 1);
        encode_amvr_flag(&mut enc, &mut enc_ctxs, false, false);
        // Deliberately do NOT emit a precision_idx bin; the reader
        // must not pull one.
        enc.encode_terminate(1).unwrap();
        let mut padded = enc.finish();
        padded.extend_from_slice(&[0u8; 32]);
        let mut dec = ArithDecoder::new(&padded).unwrap();
        let mut dec_ctxs = LeafCuCtxs::init_with_init_type(26, 1);
        let tools = CuToolFlags::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dec_ctxs, tools);
        let gate = AmvrGate {
            sps_amvr_enabled: true,
            sps_affine_amvr_enabled: false,
            inter_affine_flag: false,
            any_mvd_l0_l1_nonzero: true,
            any_mvd_cp_l0_l1_nonzero: false,
        };
        let (flag, idx, shift) = reader.read_amvr_inter_gated(&gate).unwrap();
        assert!(!flag);
        assert_eq!(idx, 0);
        assert_eq!(shift, crate::amvr::AmvrShift(2));
    }

    /// Round-387 — `CuToolFlags::rc_opts` threads the §7.3.7 slice-level
    /// dependent-quantization switch into the regular
    /// `residual_coding()` read of the leaf-CU walker.
    ///
    /// A minimal monochrome tools-off intra CU is hand-encoded
    /// (`intra_luma_mpm_flag = 1`, `intra_luma_not_planar_flag = 0` →
    /// PLANAR, `tu_y_coded_flag = 1`, then the §7.3.11.11 residual) with
    /// dep_quant on / off, and the reader must recover the matching
    /// `TransCoeffLevel` array for each mode — the two differ because
    /// the trellis leaves state 0 on odd-parity levels.
    #[test]
    fn leaf_cu_reader_threads_rc_opts_into_residual_coding() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{ctx_inc_intra_luma_mpm_flag, ctx_inc_intra_luma_not_planar_flag};
        use crate::residual::{RcOpts, q_state_advance};
        use crate::residual_enc::{encode_tb_coefficients_opts, write_tu_y_coded_flag};
        use crate::scan::coeff_scan_positions;

        // AbsLevel pattern over the DC 4×4 sub-block of an 8×8 TB with
        // odd parities (drives the trellis out of state 0).
        let mut abs = vec![0u32; 64];
        for (i, a) in [3u32, 1, 2, 1, 4, 1, 2, 5].iter().enumerate() {
            abs[(i / 4) * 8 + (i % 4)] = *a;
        }
        let neg: Vec<bool> = (0..64).map(|i| i % 3 == 0).collect();

        // Plain (dep_quant off) TransCoeffLevels.
        let plain: Vec<i32> = abs
            .iter()
            .zip(&neg)
            .map(|(&a, &n)| if n { -(a as i32) } else { a as i32 })
            .collect();
        // dep-quant TransCoeffLevels via the eq. 198 trellis walk.
        let positions = coeff_scan_positions(8, 8);
        let mut dq = vec![0i32; 64];
        let mut q: i32 = 0;
        for &(xc, yc) in positions.iter().rev() {
            let idx = (yc as usize) * 8 + (xc as usize);
            let a = abs[idx];
            if a > 0 {
                let mag = 2 * (a as i32) - i32::from(q > 1);
                dq[idx] = if neg[idx] { -mag } else { mag };
            }
            q = q_state_advance(q, a);
        }
        assert_ne!(dq, plain, "trellis must move the magnitudes");

        for dep_quant in [false, true] {
            let opts = RcOpts {
                dep_quant,
                sign_data_hiding: false,
                log2_transform_range: crate::residual::DEFAULT_LOG2_TRANSFORM_RANGE,
            };
            let levels = if dep_quant { &dq } else { &plain };

            // ---- Encode the leaf-CU bin sequence --------------------
            let mut enc = ArithEncoder::new();
            let mut ectx = LeafCuCtxs::init(26);
            let inc = ctx_inc_intra_luma_mpm_flag() as usize;
            enc.encode_decision(&mut ectx.intra_luma_mpm_flag[inc], 1)
                .unwrap();
            let inc = ctx_inc_intra_luma_not_planar_flag(false) as usize;
            enc.encode_decision(&mut ectx.intra_luma_not_planar_flag[inc], 0)
                .unwrap();
            write_tu_y_coded_flag(&mut enc, &mut ectx.residual, true, false, false, false).unwrap();
            encode_tb_coefficients_opts(&mut enc, &mut ectx.residual, 8, 8, 0, levels, opts)
                .unwrap();
            let mut bytes = enc.finish();
            bytes.extend_from_slice(&[0u8; 64]);

            // ---- Decode through the leaf-CU reader ------------------
            let tools = CuToolFlags {
                chroma_format_idc: 0, // monochrome — no chroma bins
                max_tb_size_y: 64,
                min_tb_size_y: 4,
                max_ts_size: 32,
                ctb_size_y: 128,
                rc_opts: opts,
                ..CuToolFlags::default()
            };
            let mut dec = ArithDecoder::new(&bytes).unwrap();
            let mut dctx = LeafCuCtxs::init(26);
            let mut info = LeafCuInfo {
                x0: 0,
                y0: 0,
                cb_width: 8,
                cb_height: 8,
                ..LeafCuInfo::default()
            };
            let mut residual = LeafCuResidual::default();
            let neigh = CuNeighbourhood::default();
            let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
            reader.decode(&mut info, &mut residual, &neigh).unwrap();

            assert!(info.tu_y_coded_flag, "dep_quant={dep_quant}");
            assert_eq!(info.intra_pred_mode_y, INTRA_PLANAR);
            assert_eq!(
                residual.luma_levels, *levels,
                "TransCoeffLevel mismatch with dep_quant={dep_quant}"
            );
        }
    }

    // ==== Round-406: I-slice IBC parse (§7.3.11.5 prologue + tail) ====

    fn tools_for_ibc(max_num_ibc_merge_cand: u32, amvr: bool) -> CuToolFlags {
        CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            transform_skip_enabled: false,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            ibc: true,
            max_num_ibc_merge_cand,
            amvr_enabled: amvr,
            ..CuToolFlags::default()
        }
    }

    /// Encoder mirror of the I-slice IBC prologue: cu_skip_flag then
    /// (when not skipped) pred_mode_ibc_flag, both with the
    /// no-neighbour ctxInc = 0 and init_type 0 slots.
    fn emit_ibc_prologue(
        enc: &mut crate::cabac_enc::ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        cu_skip: bool,
        pred_mode_ibc: bool,
    ) {
        use crate::ctx::ctx_inc_cu_skip_flag;
        let init_off = (ctxs.init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        let n = ctxs.cu_skip_flag.len() - 1;
        enc.encode_decision(
            &mut ctxs.cu_skip_flag[(init_off + inc).min(n)],
            cu_skip as u32,
        )
        .unwrap();
        if !cu_skip {
            let inc = ctx_inc_pred_mode_ibc_flag(false, false, false, false) as usize;
            let n = ctxs.pred_mode_ibc_flag.len() - 1;
            enc.encode_decision(
                &mut ctxs.pred_mode_ibc_flag[(init_off + inc).min(n)],
                pred_mode_ibc as u32,
            )
            .unwrap();
        }
    }

    fn emit_merge_idx(
        enc: &mut crate::cabac_enc::ArithEncoder,
        ctxs: &mut LeafCuCtxs,
        value: u32,
        cmax: u32,
    ) {
        let slot = (ctxs.init_type as usize).min(ctxs.merge_idx.len() - 1);
        enc.encode_decision(&mut ctxs.merge_idx[slot], (value > 0) as u32)
            .unwrap();
        let mut v = 1;
        while v < value {
            enc.encode_bypass(1).unwrap();
            v += 1;
        }
        if value > 0 && value < cmax {
            enc.encode_bypass(0).unwrap();
        }
    }

    /// IBC merge CU: cu_skip(0), pred_mode_ibc(1), general_merge(1),
    /// merge_idx(2), then the inferred transform_unit() (chroma CBFs
    /// 0 → luma CBF inferred 1, single-DC luma TB).
    #[test]
    fn ibc_merge_cu_parses_to_mode_ibc_with_residual() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::ctx_inc_general_merge_flag;
        use crate::residual_enc::{
            encode_tb_coefficients, write_tu_cb_coded_flag, write_tu_cr_coded_flag,
        };
        let slice_qp = 26;
        let cb_w = 16usize;
        let cb_h = 16usize;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        emit_ibc_prologue(&mut enc, &mut ctxs, false, true);
        // general_merge_flag(1) — init_type 0 slot.
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_inc.min(gm_n)], 1)
            .unwrap();
        emit_merge_idx(&mut enc, &mut ctxs, 2, 5);
        write_tu_cb_coded_flag(&mut enc, &mut ctxs.residual, false, false).unwrap();
        write_tu_cr_coded_flag(&mut enc, &mut ctxs.residual, false, false, false).unwrap();
        let mut levels = vec![0i32; cb_w * cb_h];
        levels[0] = 3;
        encode_tb_coefficients(&mut enc, &mut ctxs.residual, cb_w, cb_h, 0, &levels).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = tools_for_ibc(6, false);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: cb_w as u32,
            cb_height: cb_h as u32,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(!info.inter.cu_skip_flag);
        assert!(info.inter.general_merge_flag);
        assert_eq!(info.inter.merge_data.merge_idx, 2);
        assert!(info.tu_y_coded_flag);
        assert_eq!(residual.luma_levels[0], 3);
    }

    /// IBC skip CU: cu_skip(1) → pred_mode_ibc inferred 1, general
    /// merge inferred 1, merge_idx(1), no residual.
    #[test]
    fn ibc_skip_cu_infers_mode_ibc_no_residual() {
        use crate::cabac_enc::ArithEncoder;
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        emit_ibc_prologue(&mut enc, &mut ctxs, true, false);
        emit_merge_idx(&mut enc, &mut ctxs, 1, 5);
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = tools_for_ibc(6, false);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(info.inter.cu_skip_flag);
        assert!(info.inter.general_merge_flag);
        assert_eq!(info.inter.merge_data.merge_idx, 1);
        assert!(!info.tu_y_coded_flag);
        assert!(residual.luma_levels.is_empty());
    }

    /// IBC non-merge (BV-predictor + MVD) CU: cu_skip(0),
    /// pred_mode_ibc(1), general_merge(0), mvd_coding((3, -2)),
    /// mvp_l0_flag(1), amvr_precision_idx(1) → AmvrShift 6 (4-pel),
    /// cu_coded_flag(0).
    #[test]
    fn ibc_non_merge_cu_parses_mvd_mvp_amvr() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::ctx_inc_general_merge_flag;
        use crate::mvd_coding_enc::encode_mvd_coding;
        use crate::non_merge_mvp_syntax_enc::encode_mvp_lx_flag;
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        emit_ibc_prologue(&mut enc, &mut ctxs, false, true);
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_inc.min(gm_n)], 0)
            .unwrap();
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector { x: 3, y: -2 }).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 1).unwrap();
        crate::amvr_enc::encode_amvr_precision_idx(&mut enc, &mut ctxs, 1, false, true).unwrap();
        // cu_coded_flag(0) — parsed on the non-merge arm.
        let cc_slot = (ctxs.init_type as usize).min(ctxs.cu_coded_flag.len() - 1);
        enc.encode_decision(&mut ctxs.cu_coded_flag[cc_slot], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = tools_for_ibc(6, true);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(!info.inter.general_merge_flag);
        assert_eq!(info.inter.non_merge.mvd_l0, MotionVector { x: 3, y: -2 });
        assert_eq!(info.inter.non_merge.mvp_l0_flag, 1);
        assert_eq!(info.inter.non_merge.amvr_shift.value(), 6);
        assert!(!info.tu_y_coded_flag);
    }

    /// IBC AMVR inference: a zero MVD suppresses the
    /// amvr_precision_idx bin and AmvrShift infers to 4 (1-pel,
    /// Table 16 IBC column with amvr_precision_idx = 0).
    #[test]
    fn ibc_non_merge_zero_mvd_infers_amvr_shift_4() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::ctx_inc_general_merge_flag;
        use crate::mvd_coding_enc::encode_mvd_coding;
        use crate::non_merge_mvp_syntax_enc::encode_mvp_lx_flag;
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        emit_ibc_prologue(&mut enc, &mut ctxs, false, true);
        let gm_inc = ctx_inc_general_merge_flag() as usize;
        let gm_n = ctxs.general_merge_flag.len() - 1;
        enc.encode_decision(&mut ctxs.general_merge_flag[gm_inc.min(gm_n)], 0)
            .unwrap();
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector::ZERO).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 0).unwrap();
        // No amvr_precision_idx bin (MvdL0 == 0); cu_coded_flag(0).
        let cc_slot = (ctxs.init_type as usize).min(ctxs.cu_coded_flag.len() - 1);
        enc.encode_decision(&mut ctxs.cu_coded_flag[cc_slot], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = tools_for_ibc(6, true);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert_eq!(info.inter.non_merge.mvd_l0, MotionVector::ZERO);
        assert_eq!(info.inter.non_merge.mvp_l0_flag, 0);
        assert_eq!(info.inter.non_merge.amvr_shift.value(), 4);
    }

    /// pred_mode_ibc_flag == 0 falls through to the intra cascade —
    /// the CU decodes as a regular intra CU.
    #[test]
    fn ibc_flag_zero_falls_through_to_intra() {
        use crate::cabac_enc::ArithEncoder;
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        emit_ibc_prologue(&mut enc, &mut ctxs, false, false);
        // Leave the rest of the stream to the zero tail — the intra
        // cascade decodes deterministic (if arbitrary) legal modes.
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 64]);

        let tools = tools_for_ibc(6, false);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader.decode(&mut info, &mut residual, &neigh).unwrap();
        assert_eq!(info.pred_mode, CuPredMode::Intra);
    }

    /// A 128-wide CU never signals cu_skip_flag / pred_mode_ibc_flag
    /// in an I slice (both inferred; pred_mode_ibc_flag = 0 per the
    /// 128-size arm) — no prologue bins are consumed.
    #[test]
    fn ibc_128_cu_consumes_no_prologue_bins() {
        use crate::cabac_enc::ArithEncoder;
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        // No prologue bins at all — straight to the intra cascade.
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 64]);

        let tools = tools_for_ibc(6, false);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 128,
            cb_height: 128,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        // A 128x128 intra CU exceeds MaxTbSizeY on the leaf-level
        // parse path — the point here is only that the IBC prologue
        // consumed no bins before that surface; decode may error
        // further down.
        let _ = reader.decode(&mut info, &mut residual, &neigh);
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        assert!(!info.inter.cu_skip_flag);
    }

    // ==== Round-409: §7.3.11.5 pred_mode_flag on P/B slices ====

    fn tools_for_pb_intra() -> CuToolFlags {
        CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            slice_is_inter: true,
            max_num_merge_cand: 6,
            ..CuToolFlags::default()
        }
    }

    /// Encoder mirror of the r409 P/B prologue + a minimal intra CU:
    /// cu_skip_flag(0), pred_mode_flag(1), intra_luma_mpm_flag(1),
    /// intra_luma_not_planar_flag(0) → PLANAR, intra_chroma_pred_mode
    /// bin0 = 0 → DM (mode 4), then the intra `transform_unit()` CBFs
    /// all 0.
    fn build_pb_intra_cu_payload(
        slice_qp: i32,
        init_type: u8,
        pm_inc: u32,
        skip_inc: u32,
        with_prologue: bool,
    ) -> Vec<u8> {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_intra_chroma_pred_mode, ctx_inc_intra_luma_mpm_flag,
            ctx_inc_intra_luma_not_planar_flag,
        };
        use crate::residual_enc::{
            write_tu_cb_coded_flag, write_tu_cr_coded_flag, write_tu_y_coded_flag,
        };
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        if with_prologue {
            let skip_slot = (init_type as usize) * 3 + skip_inc as usize;
            enc.encode_decision(&mut ctxs.cu_skip_flag[skip_slot], 0)
                .unwrap();
            let pm_n = ctxs.pred_mode_flag.len() - 1;
            let pm_slot = ((init_type as usize).saturating_sub(1) * 2 + pm_inc as usize).min(pm_n);
            enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 1)
                .unwrap();
        }
        let inc = init_type as usize + ctx_inc_intra_luma_mpm_flag() as usize;
        enc.encode_decision(&mut ctxs.intra_luma_mpm_flag[inc], 1)
            .unwrap();
        let inc = init_type as usize * 2 + ctx_inc_intra_luma_not_planar_flag(false) as usize;
        enc.encode_decision(&mut ctxs.intra_luma_not_planar_flag[inc], 0)
            .unwrap();
        let inc = init_type as usize + ctx_inc_intra_chroma_pred_mode() as usize;
        enc.encode_decision(&mut ctxs.intra_chroma_pred_mode[inc], 0)
            .unwrap();
        write_tu_cb_coded_flag(&mut enc, &mut ctxs.residual, false, false).unwrap();
        write_tu_cr_coded_flag(&mut enc, &mut ctxs.residual, false, false, false).unwrap();
        write_tu_y_coded_flag(&mut enc, &mut ctxs.residual, false, false, false, false).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);
        payload
    }

    /// §7.3.11.5 — `pred_mode_flag == 1` on a P-slice CU decodes the
    /// full intra branch (PLANAR + DM chroma + all-zero CBFs) and sets
    /// `CuPredMode = MODE_INTRA`.
    #[test]
    fn pred_mode_flag_one_decodes_intra_cu_on_p_slice() {
        let slice_qp = 26;
        let init_type = 1u8; // P-slice.
        let payload = build_pb_intra_cu_payload(slice_qp, init_type, 0, 0, true);
        let tools = tools_for_pb_intra();
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("P-slice intra CU must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        assert!(!info.inter.cu_skip_flag);
        assert!(!info.inter.general_merge_flag);
        assert_eq!(info.intra_pred_mode_y, INTRA_PLANAR);
        assert_eq!(info.intra_chroma_pred_mode, 4); // DM
        assert!(!info.tu_y_coded_flag);
        assert!(!info.tu_cb_coded_flag);
        assert!(!info.tu_cr_coded_flag);
    }

    /// §9.3.4.2.2 eq. 1552 — an intra left neighbour flips the
    /// pred_mode_flag ctxInc to 1; on a B-slice (initType 2) the slot
    /// is `(2 - 1) * 2 + 1 = 3`. The encoder writes that exact slot
    /// and the reader must land on it via `CuNeighbourhood`.
    #[test]
    fn pred_mode_flag_ctx_inc_samples_intra_neighbour() {
        let slice_qp = 26;
        let init_type = 2u8; // B-slice.
        let payload = build_pb_intra_cu_payload(slice_qp, init_type, 1, 0, true);
        let tools = tools_for_pb_intra();
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            x0: 8,
            cb_width: 8,
            cb_height: 8,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood {
            left_available: true,
            left_intra: true,
            ..CuNeighbourhood::default()
        };
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("B-slice intra CU with intra left neighbour must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        assert_eq!(info.intra_pred_mode_y, INTRA_PLANAR);
    }

    /// §7.4.12.5 — a 4x4 CU on a P/B slice parses NEITHER cu_skip_flag
    /// (no IBC) NOR pred_mode_flag; both infer and the CU is
    /// MODE_INTRA. The payload starts directly at the intra cascade.
    #[test]
    fn pred_mode_flag_inferred_intra_on_4x4_pb_cu() {
        let slice_qp = 26;
        let init_type = 1u8;
        let payload = build_pb_intra_cu_payload(slice_qp, init_type, 0, 0, false);
        let tools = tools_for_pb_intra();
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 4,
            cb_height: 4,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("4x4 P-slice CU must decode as inferred-intra");
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        assert!(!info.inter.cu_skip_flag);
        assert_eq!(info.intra_pred_mode_y, INTRA_PLANAR);
    }

    /// §7.3.11.5 — `pred_mode_flag == 0` falls through to the
    /// MODE_INTER merge tail exactly as before (regression guard for
    /// the r409 prologue insertion).
    #[test]
    fn pred_mode_flag_zero_falls_through_to_merge_path() {
        let slice_qp = 26;
        let init_type = 1u8;
        // Reuse the subblock-merge builder: cu_skip(0) →
        // pred_mode_flag(0) → general_merge(1) → merge_subblock(1) +
        // idx(0) → residual.
        let payload = build_subblock_merge_payload(slice_qp, init_type, true, Some((0, 5)), 16, 16);
        let tools = tools_for_subblock_merge(5);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("pred_mode_flag == 0 must continue into merge_data()");
        assert_eq!(info.pred_mode, CuPredMode::Inter);
        assert!(info.inter.general_merge_flag);
        assert!(info.inter.merge_data.merge_subblock_flag);
    }

    // ==== Round-409: §7.3.11.5 IBC on P/B slices + DUAL_TREE_LUMA ====

    /// P-slice IBC skip CU: cu_skip(1) → pred_mode_ibc_flag(1) →
    /// merge inferred → merge_idx.
    #[test]
    fn p_slice_ibc_skip_merge_parses_prologue() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{ctx_inc_cu_skip_flag, ctx_inc_merge_idx, ctx_inc_pred_mode_ibc_flag};
        let slice_qp = 26;
        let init_type = 1u8;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let init_off = (init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[init_off + inc], 1)
            .unwrap();
        // Skip non-4x4 → CuPredMode != MODE_INTRA → the IBC gate is
        // open and the bin distinguishes IBC skip from inter skip.
        let inc = ctx_inc_pred_mode_ibc_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.pred_mode_ibc_flag[init_off + inc], 1)
            .unwrap();
        // merge_idx(0) — TR cMax = MaxNumIbcMergeCand − 1 = 5.
        let inc = ctx_inc_merge_idx() as usize;
        let n = ctxs.merge_idx.len() - 1;
        enc.encode_decision(&mut ctxs.merge_idx[(init_type as usize + inc).min(n)], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = CuToolFlags {
            slice_is_inter: true,
            max_num_merge_cand: 6,
            ..tools_for_ibc(6, false)
        };
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("P-slice IBC skip CU must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(info.inter.cu_skip_flag);
        assert!(info.inter.general_merge_flag);
        assert_eq!(info.inter.merge_data.merge_idx, 0);
    }

    /// P-slice IBC non-merge (AMVP) CU: cu_skip(0) →
    /// pred_mode_flag(0) → pred_mode_ibc_flag(1) →
    /// general_merge_flag(0) → mvd_coding + mvp_l0_flag +
    /// cu_coded_flag(0).
    #[test]
    fn p_slice_ibc_amvp_parses_prologue_and_tail() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag, ctx_inc_pred_mode_flag,
            ctx_inc_pred_mode_ibc_flag,
        };
        use crate::mvd_coding_enc::encode_mvd_coding;
        use crate::non_merge_mvp_syntax_enc::encode_mvp_lx_flag;
        let slice_qp = 26;
        let init_type = 1u8;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let init_off = (init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[init_off + inc], 0)
            .unwrap();
        let inc = ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        let pm_slot = (init_type as usize - 1) * 2 + inc;
        enc.encode_decision(&mut ctxs.pred_mode_flag[pm_slot], 0)
            .unwrap();
        let inc = ctx_inc_pred_mode_ibc_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.pred_mode_ibc_flag[init_off + inc], 1)
            .unwrap();
        let inc = ctx_inc_general_merge_flag() as usize;
        let n = ctxs.general_merge_flag.len() - 1;
        // Table 82 — ONE ctx per initType (r443).
        enc.encode_decision(
            &mut ctxs.general_merge_flag[(ctxs.init_type as usize + inc).min(n)],
            0,
        )
        .unwrap();
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector { x: -4, y: 0 }).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 1).unwrap();
        // (no amvr_precision_idx — amvr disabled in tools)
        let n = ctxs.cu_coded_flag.len() - 1;
        enc.encode_decision(&mut ctxs.cu_coded_flag[(init_type as usize).min(n)], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = CuToolFlags {
            slice_is_inter: true,
            max_num_merge_cand: 6,
            ..tools_for_ibc(6, false)
        };
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("P-slice IBC AMVP CU must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(!info.inter.cu_skip_flag);
        assert!(!info.inter.general_merge_flag);
        assert_eq!(info.inter.non_merge.mvd_l0, MotionVector { x: -4, y: 0 });
        assert_eq!(info.inter.non_merge.mvp_l0_flag, 1);
        assert!(!info.tu_y_coded_flag);
    }

    /// §7.3.11.5 P/B gate — a non-4x4 CU whose pred_mode_flag reads 1
    /// (MODE_INTRA) does NOT carry a pred_mode_ibc_flag bin (the gate
    /// arm `(4x4 || modeType INTRA) && !skip` is closed): the intra
    /// cascade follows directly even with sps_ibc_enabled_flag on.
    #[test]
    fn p_slice_intra_cu_with_ibc_enabled_reads_no_ibc_bin() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_intra_chroma_pred_mode, ctx_inc_intra_luma_mpm_flag,
            ctx_inc_intra_luma_not_planar_flag, ctx_inc_pred_mode_flag,
        };
        use crate::residual_enc::{
            write_tu_cb_coded_flag, write_tu_cr_coded_flag, write_tu_y_coded_flag,
        };
        let slice_qp = 26;
        let init_type = 1u8;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let init_off = (init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[init_off + inc], 0)
            .unwrap();
        let inc = ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        enc.encode_decision(
            &mut ctxs.pred_mode_flag[(init_type as usize - 1) * 2 + inc],
            1,
        )
        .unwrap();
        // NO pred_mode_ibc_flag bin — straight to the intra cascade.
        let inc = init_type as usize + ctx_inc_intra_luma_mpm_flag() as usize;
        enc.encode_decision(&mut ctxs.intra_luma_mpm_flag[inc], 1)
            .unwrap();
        let inc = init_type as usize * 2 + ctx_inc_intra_luma_not_planar_flag(false) as usize;
        enc.encode_decision(&mut ctxs.intra_luma_not_planar_flag[inc], 0)
            .unwrap();
        let inc = init_type as usize + ctx_inc_intra_chroma_pred_mode() as usize;
        enc.encode_decision(&mut ctxs.intra_chroma_pred_mode[inc], 0)
            .unwrap();
        write_tu_cb_coded_flag(&mut enc, &mut ctxs.residual, false, false).unwrap();
        write_tu_cr_coded_flag(&mut enc, &mut ctxs.residual, false, false, false).unwrap();
        write_tu_y_coded_flag(&mut enc, &mut ctxs.residual, false, false, false, false).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = CuToolFlags {
            slice_is_inter: true,
            max_num_merge_cand: 6,
            ..tools_for_ibc(6, false)
        };
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("P-slice intra CU with IBC enabled must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Intra);
        assert_eq!(info.intra_pred_mode_y, INTRA_PLANAR);
    }

    /// r409 — the I-slice IBC prologue runs on the DUAL_TREE_LUMA
    /// coding tree (a skip CU is IBC by the §7.4.12.5 inference) and
    /// the CU parses luma-only (no chroma CBF reads).
    #[test]
    fn dual_tree_luma_ibc_skip_cu_decodes() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{ctx_inc_cu_skip_flag, ctx_inc_merge_idx};
        let slice_qp = 26;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init(slice_qp);
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[inc], 1).unwrap();
        let inc = ctx_inc_merge_idx() as usize;
        enc.encode_decision(&mut ctxs.merge_idx[inc], 0).unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = tools_for_ibc(6, false);
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init(slice_qp);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader =
            LeafCuReader::new(&mut dec, &mut dctx, tools).with_tree_type(TreeType::DualTreeLuma);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("dual-tree-luma IBC skip CU must decode clean");
        assert_eq!(info.pred_mode, CuPredMode::Ibc);
        assert!(info.inter.cu_skip_flag);
        assert!(info.inter.general_merge_flag);
        assert!(!info.tu_cb_coded_flag && !info.tu_cr_coded_flag);
    }

    // ==== Round-409: §7.3.11.5 non-merge inter cascade in decode() ====

    /// P-slice non-merge (AMVP) CU end-to-end through
    /// `LeafCuReader::decode`: cu_skip(0) → pred_mode_flag(0) →
    /// general_merge_flag(0) → [affine gates closed, PRED_L0
    /// inferred, SMVD closed] → ref_idx_l0 → mvd_coding →
    /// mvp_l0_flag → [AMVR gate open on the non-zero MVD] →
    /// amvr_flag(0) → [BCW closed] → cu_coded_flag(0).
    #[test]
    fn p_slice_non_merge_amvp_cu_decodes_through_walker_path() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag, ctx_inc_pred_mode_flag,
        };
        use crate::mvd_coding_enc::encode_mvd_coding;
        use crate::non_merge_mvp_syntax_enc::{encode_mvp_lx_flag, encode_ref_idx_lx};
        let slice_qp = 26;
        let init_type = 1u8;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let init_off = (init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[init_off + inc], 0)
            .unwrap();
        let inc = ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        enc.encode_decision(
            &mut ctxs.pred_mode_flag[(init_type as usize - 1) * 2 + inc],
            0,
        )
        .unwrap();
        let inc = ctx_inc_general_merge_flag() as usize;
        let n = ctxs.general_merge_flag.len() - 1;
        // Table 82 — ONE ctx per initType (r443).
        enc.encode_decision(
            &mut ctxs.general_merge_flag[(ctxs.init_type as usize + inc).min(n)],
            0,
        )
        .unwrap();
        // ---- L0 block, spec order (NumRefIdxActive[0] = 2) ----
        encode_ref_idx_lx(&mut enc, &mut ctxs, 1, 2).unwrap();
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector { x: 3, y: -1 }).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 1).unwrap();
        // ---- AMVR: sps_amvr on + non-zero MVD → amvr_flag(0) ----
        enc.encode_decision(&mut ctxs.amvr_flag[0], 0).unwrap();
        // ---- cu_coded_flag(0) ----
        let n = ctxs.cu_coded_flag.len() - 1;
        enc.encode_decision(&mut ctxs.cu_coded_flag[(init_type as usize).min(n)], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            slice_is_inter: true,
            max_num_merge_cand: 6,
            amvr_enabled: true,
            num_ref_idx_active_l0: 2,
            num_ref_idx_active_l1: 0,
            ..CuToolFlags::default()
        };
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("P-slice AMVP CU must decode through the walker path");
        assert_eq!(info.pred_mode, CuPredMode::Inter);
        assert!(!info.inter.general_merge_flag);
        let nm = &info.inter.non_merge;
        assert_eq!(nm.pred_dir, InterPredDir::PredL0);
        assert_eq!(nm.ref_idx_l0, 1);
        assert_eq!(nm.mvd_l0, MotionVector { x: 3, y: -1 });
        assert_eq!(nm.mvp_l0_flag, 1);
        assert_eq!(nm.amvr_shift, crate::amvr::AmvrShift(2));
        assert!(!nm.inter_affine_flag);
        assert!(!info.tu_y_coded_flag);
    }

    /// B-slice bi-predicted non-merge CU through `decode()` with the
    /// spec L0-block-first element order and ph_mvd_l1_zero = 0.
    #[test]
    fn b_slice_non_merge_bi_pred_cu_decodes_through_walker_path() {
        use crate::cabac_enc::ArithEncoder;
        use crate::ctx::{
            ctx_inc_cu_skip_flag, ctx_inc_general_merge_flag, ctx_inc_pred_mode_flag,
        };
        use crate::mvd_coding_enc::encode_mvd_coding;
        use crate::non_merge_mvp_syntax_enc::{encode_inter_pred_idc, encode_mvp_lx_flag};
        let slice_qp = 26;
        let init_type = 2u8;
        let mut enc = ArithEncoder::new();
        let mut ctxs = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let init_off = (init_type as usize) * 3;
        let inc = ctx_inc_cu_skip_flag(false, false, false, false) as usize;
        enc.encode_decision(&mut ctxs.cu_skip_flag[init_off + inc], 0)
            .unwrap();
        let inc = ctx_inc_pred_mode_flag(false, false, false, false) as usize;
        enc.encode_decision(
            &mut ctxs.pred_mode_flag[(init_type as usize - 1) * 2 + inc],
            0,
        )
        .unwrap();
        let inc = ctx_inc_general_merge_flag() as usize;
        let n = ctxs.general_merge_flag.len() - 1;
        // Table 82 — ONE ctx per initType (r443).
        enc.encode_decision(
            &mut ctxs.general_merge_flag[(ctxs.init_type as usize + inc).min(n)],
            0,
        )
        .unwrap();
        encode_inter_pred_idc(&mut enc, &mut ctxs, InterPredDir::PredBi, 16, 16).unwrap();
        // L0 block (NumRefIdxActive[0] = 1 → no ref_idx bin).
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector { x: -2, y: 0 }).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 0).unwrap();
        // L1 block (NumRefIdxActive[1] = 1 → no ref_idx bin).
        encode_mvd_coding(&mut enc, &mut ctxs, MotionVector { x: 5, y: 4 }).unwrap();
        encode_mvp_lx_flag(&mut enc, &mut ctxs, 1).unwrap();
        // AMVR off in SPS → no bins; BCW off → no bins; cu_coded(0).
        let n = ctxs.cu_coded_flag.len() - 1;
        enc.encode_decision(&mut ctxs.cu_coded_flag[(init_type as usize).min(n)], 0)
            .unwrap();
        enc.encode_terminate(1).unwrap();
        let mut payload = enc.finish();
        payload.extend_from_slice(&[0u8; 32]);

        let tools = CuToolFlags {
            chroma_format_idc: 1,
            ctb_size_y: 128,
            max_tb_size_y: 64,
            min_tb_size_y: 4,
            max_ts_size: 32,
            ts_residual_coding_rice_idx: 1,
            slice_is_inter: true,
            slice_is_b: true,
            max_num_merge_cand: 6,
            num_ref_idx_active_l0: 1,
            num_ref_idx_active_l1: 1,
            ..CuToolFlags::default()
        };
        let mut dec = ArithDecoder::new(&payload).unwrap();
        let mut dctx = LeafCuCtxs::init_with_init_type(slice_qp, init_type);
        let mut info = LeafCuInfo {
            cb_width: 16,
            cb_height: 16,
            ..LeafCuInfo::default()
        };
        let mut residual = LeafCuResidual::default();
        let neigh = CuNeighbourhood::default();
        let mut reader = LeafCuReader::new(&mut dec, &mut dctx, tools);
        reader
            .decode(&mut info, &mut residual, &neigh)
            .expect("B-slice bi-pred AMVP CU must decode through the walker path");
        let nm = &info.inter.non_merge;
        assert_eq!(nm.pred_dir, InterPredDir::PredBi);
        assert_eq!(nm.mvd_l0, MotionVector { x: -2, y: 0 });
        assert_eq!(nm.mvd_l1, MotionVector { x: 5, y: 4 });
        assert_eq!(nm.mvp_l0_flag, 0);
        assert_eq!(nm.mvp_l1_flag, 1);
        assert_eq!(nm.bcw_idx, 0);
    }

    /// r456 — §8.4.3 Table 21: the 4:2:2 chroma mode map re-targets
    /// the angular modes (spot-checked against the staged table),
    /// passes PLANAR / DC through and leaves the CCLM modes (≥ 81)
    /// untouched.
    #[test]
    fn table_21_maps_422_chroma_modes() {
        for (x, y) in [
            (0, 0),
            (1, 1),
            (2, 61),
            (7, 66),
            (8, 2),
            (17, 16),
            (18, 18),
            (19, 20),
            (35, 41),
            (36, 41),
            (44, 46),
            (53, 52),
            (54, 52),
            (66, 60),
            (81, 81),
            (83, 83),
        ] {
            assert_eq!(map_chroma_mode_422(x), y, "mode X = {x}");
        }
    }
}
