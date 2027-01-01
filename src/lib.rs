//! Pure-Rust VVC / H.266 (ITU-T H.266 | ISO/IEC 23090-3) decoder and
//! stills encoder.
//!
//! The decoder reconstructs every staged JVET conformance stream
//! byte-exactly through [`stream::StreamDecoder`] (the direct API:
//! whole Annex B streams or NAL-by-NAL pushes) and, since r477,
//! through the framework face [`decoder::H266Decoder`] — the
//! `oxideav_core::Decoder` the registry hands out: Annex B or
//! ISO/IEC 14496-15 length-prefixed packets, `vvcC` extradata
//! ([`vvcc`]), access-unit assembly, POC output order under the SPS
//! `dpb_parameters()` bumping bounds, truthful pixel-format labels
//! (4:0:0 / 4:2:0 / 4:2:2 / 4:4:4 at 8 / 10 / 12 / 16 bits), decoder
//! limits honoured before allocation. The encoder
//! ([`encoder_pipeline`], [`encoder::EncoderConfig`]; the registry
//! face [`h266_encoder::H266CodecEncoder`] with its typed options)
//! codes intra pictures of any geometry and format at 8 – 10 bits,
//! lossy and lossless, with matrix-based intra prediction, intra
//! sub-partitions (opt-in) and lossless BDPCM in its per-CU decision,
//! and hands containers a `vvcC` record.
//!
//! ## Crate layout
//!
//! * [`bitreader`] — MSB-first reader, `u(n)` / `ue(v)` / `se(v)` helpers
//!   (§9.2).
//! * [`nal`] — start-code scanner, length-prefix iterator, 2-byte NAL
//!   header parsing (§7.3.1.2), emulation-prevention byte stripping.
//! * [`rbsp_trailing`] — `rbsp_trailing_bits()` (§7.3.2.16) and
//!   `byte_alignment()` (§7.3.2.17) reader-side validators. The two
//!   grammars are textually identical (a `1` stop bit followed by `0`
//!   bits to the next byte boundary); the §7.4.3.16 / §7.4.3.17
//!   semantics give the same two `shall be equal` constraints, which
//!   the validators surface as typed errors instead of silently
//!   tolerating framing bugs.
//! * [`decoder`] — the registry decoder ([`decoder::H266Decoder`],
//!   [`decoder::make_decoder`]): packet framing, access units, output
//!   order, timestamps, labels and limits over [`stream`].
//! * [`vvcc`] — ISO/IEC 14496-15 §11.2.4 `VvcDecoderConfigurationRecord`
//!   (builder from Annex B, parser, sample re-framing).
//! * [`stream`] — the whole-stream / push-NAL decode driver (parameter
//!   set pools, POC, reference lists, DPB retention, CLVS handling).
//! * [`dci`] — Decoding Capability Information parser (§7.3.2.1).
//! * [`opi`] — Operating Point Information parser (§7.3.2.2).
//! * [`ctu`] — CTU walker scaffold: picture → CTU-address scan, per-CTU
//!   geometry + neighbour availability, slice-scope CABAC init, and
//!   coding_tree dispatch that surfaces `Error::Unsupported` for any
//!   construct below the partition tree (reconstruction, in-loop filters).
//! * [`leaf_cu`] — per-CU syntax reads from `coding_unit()` (§7.3.11.5)
//!   plus the §8.4.2 / §8.4.3 luma / chroma intra-mode derivations, now
//!   extended with the `transform_unit()` CBF + `cu_qp_delta` reads and
//!   a single-TB residual walker driver. The module is still "parse +
//!   derive, don't reconstruct": it captures the MPM cascade, MIP flags,
//!   ISP split selector, chroma mode, CBFs, quantised levels and
//!   `LastSignificantCoeff{X,Y}` in a [`leaf_cu::LeafCuInfo`] +
//!   [`leaf_cu::LeafCuResidual`] pair for later reconstruction rounds.
//! * [`residual`] — `tu_y/cb/cr_coded_flag`, `cu_qp_delta_abs`,
//!   `cu_chroma_qp_offset_*`, `last_sig_coeff_{x,y}_{prefix,suffix}`
//!   and the full §7.3.11.11 three-pass residual walker
//!   (`sb_coded_flag` / `sig_coeff_flag` / `par_level_flag` /
//!   `abs_level_gtx_flag` / `abs_remainder` / `dec_abs_level` /
//!   `coeff_sign_flag`). Spec-exact ctxInc with the §9.3.4.2.7
//!   `locNumSig` / `locSumAbsPass1` neighbourhood accumulators, the
//!   §9.3.3.2 `locSumAbs` + Table 128 Rice-parameter derivation, and
//!   the `remBinsPass1` budget (eq. 5018).
//! * [`deblock`] — §8.8.3 in-loop deblocking filter (vertical-then-
//!   horizontal pass per CU, short-tap luma + weak/strong chroma
//!   filters with Table 43 β/tC). Wired into
//!   [`ctu::CtuWalker::apply_in_loop_filters`].
//! * [`sao`] — §8.8.4 sample adaptive offset (Edge Offset + Band
//!   Offset, Table 10 / Table 11 / Table 44). The apply pass runs after
//!   deblocking inside [`ctu::CtuWalker::apply_in_loop_filters`].
//! * [`sao_syntax`] — §7.3.11.3 `sao(rx, ry)` CABAC parser (Tables 57 /
//!   58 + Table 132 ctxInc + merge inference). Wired into
//!   [`ctu::CtuWalker::decode_picture_into`] so the per-CTB params are
//!   populated automatically from the slice CABAC stream; tests may
//!   still inject programmatic params via
//!   [`ctu::CtuWalker::set_sao_picture`].
//! * [`alf`] — §8.8.5 adaptive loop filter apply pass. Owns
//!   [`alf::AlfPicture`] (per-CTB on/off + filter-set selection) and
//!   the §8.8.5.2 luma + §8.8.5.4 chroma diamond-filter math; consumes
//!   the [`aps::AlfApsData`] populated by the ALF APS parser. The
//!   §8.8.5.3 classification (25 classes × 4 transposes), the
//!   §7.4.3.18 fixed-filter family (`AlfFixFiltCoeff` /
//!   `AlfClassToFiltMap` from [`alf_fixed`]), and the §8.8.5.7 CC-ALF
//!   second-pass cross-component refinement all run end-to-end.
//! * [`alf_fixed`] — `AlfFixFiltCoeff[64][12]` and
//!   `AlfClassToFiltMap[16][25]` (§7.4.3.18 eqs. 90 / 91). Wired into
//!   the §8.8.5.2 apply pass via [`alf::AlfApsBinding`] for the
//!   `AlfCtbFiltSetIdxY < 16` fixed-filter branch.
//! * [`dequant`] — §8.7.3 scaled-transform-coefficient derivation
//!   (eqs. 1141 – 1156). Flat scaling list, the `levelScale[]` table
//!   (eq. 1148), Table 38 scaling-matrix `id` derivation, and
//!   `ScalingMatrixRec` expansion via eq. 1149 / eq. 1150
//!   (`matrixSize × matrixSize` → `nTbW × nTbH`). Transform-skip
//!   (eqs. 1145 / 1146 — `bdShift = 10`, `rectNonTsFlag = 0`) and
//!   BDPCM accumulation (eqs. 1153 / 1154) are now wired through
//!   `DequantParams::transform_skip` / `DequantParams::bdpcm` /
//!   `DequantParams::bdpcm_dir`.
//! * [`cabac_enc`] — round-16 forward-side CABAC engine (`encode_decision`
//!   / `encode_bypass` / `encode_terminate` + `finish`). Uses
//!   a bounded 10-bit low register with outstanding-bit carry
//!   resolution so the emitted byte stream
//!   round-trips bit-identically through [`cabac::ArithDecoder`].
//!   Shares [`cabac::ContextModel`] with the decoder so probability
//!   state stays in lockstep.
//! * [`transform_fwd`] — round-16 forward-side DCT-II + flat
//!   quantisation primitives ([`transform_fwd::forward_dct_ii_1d`] /
//!   [`transform_fwd::forward_dct_ii_2d`] /
//!   [`transform_fwd::quantize_tb_flat`]). Encoder-side duals of
//!   [`transform`] / [`dequant`]; future rounds wire these into the
//!   per-TB residual emit pipeline.
//! * [`mip`] — round-19 §8.4.5.2.2 Matrix-based Intra Prediction
//!   (MIP). [`mip::predict_mip`] runs the boundary downsampling
//!   (§8.4.5.2.3), 32-bit matrix-vector product against the spec
//!   weight tables (§8.4.5.2.4), optional transpose, and §8.4.5.2.5
//!   upsampling. Wired into [`ctu::CtuWalker::reconstruct_leaf_cu`]
//!   so leaf CUs flagged with `intra_mip_flag` reconstruct end to end
//!   instead of surfacing `Error::Unsupported`.
//! * [`mip_tables`] — §8.4.5.2.4 weight matrices for all 30 MIP modes
//!   (sizeId 0: 16 modes, sizeId 1: 8 modes, sizeId 2: 6 modes),
//!   transcribed from ITU-T H.266 (V4, 01/2026) Tables 276..305.
//! * [`cclm`] — round-19 §8.4.5.2.14 Cross-Component Linear Model
//!   intra prediction. [`cclm::predict_cclm`] runs the §6.4.4-style
//!   neighbour-availability collapse, the eqs. 366 – 369 down-sampled
//!   luma kernel (4:2:0 — collocated and non-collocated branches),
//!   the eqs. 370 – 377 selected-neighbour kernels (incl. the
//!   `bCTUboundary` 3-tap fallback per eq. 373), the 4-point min-max
//!   regression of eqs. 386 – 389, the eqs. 390 – 403 `(a, b, k)`
//!   derivation including the `divSigTable[]` of eq. 400, and the
//!   eq. 404 `Clip1` predictor. Wired into
//!   `ctu::CtuWalker::reconstruct_chroma_plane` so chroma TBs
//!   flagged with `IntraPredModeC ∈ {81, 82, 83}` reconstruct end to
//!   end through `INTRA_LT_CCLM` / `INTRA_L_CCLM` / `INTRA_T_CCLM`
//!   instead of being collapsed to PLANAR.
//!
//! ## Spec reference
//!
//! All section numbers in this crate refer to **ITU-T H.266 | ISO/IEC
//! 23090-3 (V4, 01/2026)**. The implementation is spec-only; no
//! third-party VVC decoder source was consulted.

#![allow(clippy::too_many_arguments)]
// The parser-foundation modules (landed in earlier rounds) carry a
// handful of clippy nits — `div_ceil` manual implementations, field
// reassign-after-default patterns, explicit lifetime sugar etc. — that
// do not affect correctness. They are tracked for cleanup but are
// suppressed here so the CTU-walker increment gates on its own diff.
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::needless_lifetimes)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::if_same_then_else)]
#![allow(clippy::manual_memcpy)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::needless_bool)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::derivable_impls)]
#![allow(clippy::identity_op)]
#![allow(clippy::erasing_op)]
#![allow(clippy::same_item_push)]

// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod affine;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod affine_amvp;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod affine_merge;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod affine_syntax_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod alf;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod alf_aps_design;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod alf_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod alf_fixed;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod alf_syntax;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod amvp;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod amvr;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod amvr_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod aps;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod aps_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod aud;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod bcw_idx_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod bdof;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod bitreader;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod buffering_period;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod cabac;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod cabac_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod cclm;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod coding_tree;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod constrained_rasl_encoding_indication;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod ctu;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod ctx;
mod dbg_env;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod dci;
// internal — exposed for tests/fuzz; not part of the stable API
mod annex_b;
#[doc(hidden)]
pub mod deblock;
pub mod decoder;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod decoding_unit_info;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod dequant;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod dmvr;
pub mod encoder;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod encoder_inter;
pub mod encoder_pipeline;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod end_of_bitstream;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod end_of_seq;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod filler_data;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod gpm;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod hrd;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod ibc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod inter;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod intra;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod isp;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod leaf_cu;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod lfnst;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod lfnst_matrices;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod lmcs;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod mip;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod mip_tables;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod mvd_coding_enc;
pub mod nal;
pub mod picture_hash;
pub mod sei_payload;
pub mod video_encoder;
pub mod vui;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod non_merge_inter_pre_residual_dec;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod non_merge_inter_pre_residual_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod non_merge_mvp_syntax_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod opi;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod palette;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod picture_header;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod picture_timing;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod pps;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod ptl;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod rbsp_trailing;
pub mod reconstruct;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod ref_pic_list;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod residual;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod residual_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sao;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sao_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sao_syntax;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sbtmvp;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod scaling_list;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod scan;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sei_manifest;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sei_message;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sei_prefix_indication;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod sei_rbsp;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod slice_header;
pub mod sps;
// r434 — stream-level decode driver (AU assembly, POC, RPL/DPB, walker wiring)
pub mod h266_encoder;
pub mod stream;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod subpic_level_info;
pub mod vvcc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod syntax_enc;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod tables;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod tile_scan;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod transform;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod transform_fwd;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod vps;

use oxideav_core::{CodecCapabilities, CodecId, CodecTag};
use oxideav_core::{CodecInfo, CodecRegistry};

/// Canonical oxideav codec id for H.266 / VVC.
pub const CODEC_ID_STR: &str = "h266";

/// Register the VVC implementation with a codec registry: the
/// streaming decoder ([`decoder::make_decoder`]) and the stills
/// encoder ([`h266_encoder::make_encoder`], options
/// [`h266_encoder::H266EncoderOptions`]) under the `h266` codec id
/// and the ISOBMFF sample-entry FourCCs.
///
/// Prefer the unified [`register`] entry point when you have a
/// [`oxideav_core::RuntimeContext`] in hand.
pub fn register_codecs(reg: &mut CodecRegistry) {
    let caps = CodecCapabilities::video("h266_sw")
        .with_lossy(true)
        .with_lossless(true)
        .with_intra_only(false)
        .with_max_size(decoder::MAX_DIMENSION, decoder::MAX_DIMENSION)
        // r477 — the encoder input layouts (8 / 10-bit 4:0:0 / 4:2:0 /
        // 4:2:2 / 4:4:4); the gateway ladder reads this list.
        .with_pixel_formats(h266_encoder::accepted_pixel_formats().to_vec());
    // ISOBMFF sample-description FourCCs defined in ISO/IEC 14496-15:
    //   `vvc1` — in-band parameter sets
    //   `vvi1` — inband parameter sets, VVC inband picture header
    // `VVC1`/`H266` are additional casings / informal aliases.
    reg.register(
        CodecInfo::new(CodecId::new(CODEC_ID_STR))
            .capabilities(caps)
            .decoder(decoder::make_decoder)
            .decoder_options::<decoder::H266DecoderOptions>()
            .encoder(h266_encoder::make_encoder)
            .encoder_options::<h266_encoder::H266EncoderOptions>()
            .tags([
                CodecTag::fourcc(b"vvc1"),
                CodecTag::fourcc(b"vvi1"),
                CodecTag::fourcc(b"VVC1"),
                CodecTag::fourcc(b"H266"),
                CodecTag::fourcc(b"h266"),
            ]),
    );
}

/// Register the VVC codec and raw Annex B reader and writer (`.vvc`,
/// `.h266` and `.266`).
///
/// Also wired into `oxideav_meta::register_all` via the
/// [`oxideav_core::register!`] macro below.
pub fn register(ctx: &mut oxideav_core::RuntimeContext) {
    register_codecs(&mut ctx.codecs);
    annex_b::register(&mut ctx.containers);
}

oxideav_core::register!("h266", register);

#[cfg(test)]
mod register_tests {
    use super::*;

    #[test]
    fn register_via_runtime_context_installs_codec_factory() {
        let mut ctx = oxideav_core::RuntimeContext::new();
        register(&mut ctx);
        let id = CodecId::new(CODEC_ID_STR);
        assert!(
            ctx.codecs.has_decoder(&id),
            "decoder factory not installed via RuntimeContext"
        );
    }
}
