//! r434 — whole-bitstream decode driver.
//!
//! Everything below the picture level (CTU walk, reconstruction,
//! in-loop filters) has lived in [`crate::ctu`] for many rounds; what
//! was missing was the stream-level glue an Annex-B *elementary
//! stream* needs: parameter-set pools, access-unit assembly, §8.3.1
//! picture-order-count derivation, §8.3.2 reference-picture-list
//! resolution against a decoded-picture buffer, §8.3.3-style DPB
//! retention, CLVSS / RASL handling across concatenated CVSs, and the
//! per-slice walker wiring (ALF / LMCS / scaling-list APS bindings,
//! temporal-MVP collocated selection, the PH inter-tool switches).
//!
//! [`StreamDecoder::decode_annex_b`] drives a caller-supplied sink
//! with every decoded picture in decode order; each carries its CVS
//! index, `PicOrderCntVal`, output flag and conformance-crop window,
//! so output-order sequencing (ascending POC within a CVS for these
//! single-AU-per-picture streams) is a caller-side sort.
//!
//! Remaining fail-fast gates surface as `Error::Unsupported` with a
//! precise reason (so a conformance triage can classify streams) from
//! the tool that lacks them.
//! Reconstruction runs on BitDepth-parametric `u16` planes (8..=16).

use std::collections::HashMap;
use std::sync::Arc;

use oxideav_core::{ColorSignal, Error, Result, TransferCharacteristics};

use crate::alf::AlfApsBinding;
use crate::alf_syntax::AlfSyntaxConfig;
use crate::aps::{AlfApsData, ApsParamsType, parse_aps};
use crate::ctu::{CtuLayout, CtuWalker};
use crate::inter::{ExplicitWpTables, MotionField, ReferencePicture};
use crate::lmcs::LmcsData;
use crate::nal::{NalHeader, NalUnitType, extract_rbsp, iter_annex_b};
use crate::picture_hash::PictureHashStatus;
use crate::picture_header::{PictureHeader, parse_picture_header, parse_picture_header_stateful};
use crate::pps::{PicParameterSet, parse_pps};
use crate::reconstruct::PictureBuffer;
use crate::ref_pic_list::{
    BuiltRefPicEntry, HeaderRefPicList, RefPicKind, RefPicListInputs, build_ref_pic_list,
};
use crate::scaling_list::ScalingListData;
use crate::sei_payload::{
    ContentLightLevelInfo, MasteringDisplayColourVolume, SeiPayload, parse_sei_payload,
};
use crate::slice_header::{
    PhAlfState, PhState, SliceType, StatefulSliceHeader, parse_slice_header_stateful_with_scan,
};
use crate::sps::{SeqParameterSet, parse_sps};
use crate::tile_scan::TileScan;
use crate::vui::VuiParameters;

/// One decoded picture, in decode order.
#[non_exhaustive]
pub struct DecodedPicture {
    /// 0-based index of the CVS this picture belongs to (increments at
    /// every CLVSS picture — IDR, or CRA/GDR starting the sequence).
    pub cvs_idx: u32,
    /// `PicOrderCntVal` (§8.3.1).
    pub poc: i32,
    /// NAL layer ID. Different layers in one access unit share a POC.
    pub layer_id: u8,
    /// Whether this picture is selected for presentation by the picture
    /// header and the target output layer set.
    pub output_flag: bool,
    /// Full (uncropped) reconstruction. Chroma planes are meaningful
    /// only for `chroma_format_idc != 0`, at the format's
    /// `SubWidthC` / `SubHeightC` geometry.
    pub frame: PictureBuffer,
    /// Conformance-crop window in luma samples: `(left, top, width,
    /// height)`.
    pub crop: (usize, usize, usize, usize),
    /// `sps_chroma_format_idc`.
    pub chroma_format_idc: u8,
    /// Luma/chroma bit depth (from the SPS).
    pub bit_depth: u32,
    /// r487 — the stream-level facts in force for this picture: the
    /// output-order bounds and timing of its SPS, the VUI colour
    /// description, and the CLVS-persistent SEI state (mastering
    /// display, content light level, preferred transfer
    /// characteristics) as of this picture.
    pub output_info: OutputInfo,
    /// r487 — the SEI messages of this picture's access unit, typed:
    /// the prefix SEI NAL units that preceded its first slice, then
    /// its suffix SEI NAL units (at most [`MAX_SEI_MESSAGES_PER_PICTURE`]).
    pub sei: Vec<SeiPayload>,
    /// r487 — the result of checking the reconstruction against the
    /// picture's decoded picture hash SEI message. `None` when the
    /// check is off ([`StreamDecoder::set_verify_picture_hash`]), the
    /// picture carried no such message, or the message is one a
    /// decoder ignores (reserved hash type).
    pub hash_status: Option<PictureHashStatus>,
}

/// Most SEI messages kept per picture (prefix and suffix together); a
/// hostile access unit cannot grow the per-picture list past this.
pub const MAX_SEI_MESSAGES_PER_PICTURE: usize = 64;

/// A reference picture retained in the decoded-picture buffer.
struct DpbEntry {
    layer: u8,
    poc: i32,
    frame: std::sync::Arc<PictureBuffer>,
    motion: Option<std::sync::Arc<MotionField>>,
    /// r490 — the picture size and scaling window the picture was
    /// coded with ([`ref_geometry`]).
    geometry: [i64; 6],
}

/// §7.4.3.5 — the facts §8.3.2 derives `RefPicScale` /
/// `RefPicIsScaled` from and §8.5.6.3.1 positions a reference fetch
/// with: the picture size and the scaling window offsets (the
/// conformance window offsets when
/// `pps_scaling_window_explicit_signalling_flag` is 0). Two pictures
/// with equal values reference each other sample for sample.
fn ref_geometry(pps: &PicParameterSet) -> [i64; 6] {
    let win = match (pps.scaling_window, pps.conformance_window) {
        (Some(w), _) => [
            i64::from(w.left_offset),
            i64::from(w.right_offset),
            i64::from(w.top_offset),
            i64::from(w.bottom_offset),
        ],
        (None, Some(c)) => [
            i64::from(c.left_offset),
            i64::from(c.right_offset),
            i64::from(c.top_offset),
            i64::from(c.bottom_offset),
        ],
        (None, None) => [0; 4],
    };
    [
        i64::from(pps.pps_pic_width_in_luma_samples),
        i64::from(pps.pps_pic_height_in_luma_samples),
        win[0],
        win[1],
        win[2],
        win[3],
    ]
}

/// One picture's NAL bundle while its slices are being collected.
struct PictureUnit {
    layer: u8,
    nal_type: NalUnitType,
    temporal_id: u8,
    ph: PictureHeader,
    /// Parsed slice headers in decode order.
    slices: Vec<StatefulSliceHeader>,
    /// SEI messages of the picture (prefix, then suffix).
    sei: Vec<SeiPayload>,
}

/// Each layer has its own random-access state, POC anchor and persistent
/// metadata. A sibling IDR must leave those intact.
#[derive(Clone, Copy, Default)]
struct LayerState {
    prev_tid0: Option<(u32, i32)>,
    discard_rasl: bool,
    sei: ClvsSeiState,
}

/// Annex-B VVC elementary-stream decoder (stream-level glue over the
/// CTU walker).
#[derive(Default)]
pub struct StreamDecoder {
    vps_layers: HashMap<u8, crate::vps::LayerSets>,
    opi_ols: Option<usize>,
    selected_ols: Option<usize>,
    spss: HashMap<u8, SeqParameterSet>,
    ppss: HashMap<u8, PicParameterSet>,
    /// §6.5.1 picture layout (tile grid, CTB lists of the slices,
    /// slice ↔ subpicture tables) per PPS id — derived when the first
    /// slice header or picture needs it and kept until that PPS or any
    /// SPS is replaced, so a slice header costs its own syntax only. A
    /// pair that fails the §7.4.3.5 cross-checks or the derivation
    /// keeps its error: every further slice referring to it is refused
    /// without repeating the work.
    layouts: HashMap<u8, Result<Arc<TileScan>>>,
    /// RBSP bytes of the SPS / PPS held per id: a parameter set sent
    /// again unchanged (as streams do at every random access point)
    /// leaves the derived layouts in place.
    sps_bytes: HashMap<u8, Vec<u8>>,
    pps_bytes: HashMap<u8, Vec<u8>>,
    alf_apss: HashMap<u8, AlfApsData>,
    lmcs_apss: HashMap<u8, LmcsData>,
    sl_apss: HashMap<u8, ScalingListData>,
    dpb: Vec<DpbEntry>,
    layers: HashMap<u8, LayerState>,
    cvs_idx: u32,
    /// r477 — the picture header NAL waiting for its first slice
    /// (separate-PH streams), held across [`Self::push_nal`] calls.
    pending_ph: Option<PictureHeader>,
    /// r477 — the picture whose slices are being collected, held
    /// across [`Self::push_nal`] calls until the next picture starts
    /// or [`Self::finish_picture`] runs.
    cur: Option<PictureUnit>,
    /// r477 — `width × height` ceiling (luma samples) checked against
    /// every SPS / PPS before the parameter set is accepted, so a
    /// hostile header never reaches an allocation.
    max_pixels: Option<u64>,
    /// r477 — output-process parameters of the SPS the most recently
    /// decoded picture referenced (DPB sizing + timing), for the
    /// framework decoder's output-order bumping.
    last_output_info: Option<OutputInfo>,
    /// r487 — prefix SEI messages waiting for the picture they
    /// precede.
    pending_sei: Vec<SeiPayload>,
    /// r487 — check each picture against its decoded picture hash SEI
    /// message.
    verify_picture_hash: bool,
    /// r487 — worker threads the per-picture parallel stages may use
    /// (0 and 1 both mean serial).
    threads: usize,
}

/// The SEI messages whose content persists from the picture that
/// carries them to the end of the CLVS (Rec. ITU-T H.274 §8.9.2,
/// §8.10.2, §8.12.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClvsSeiState {
    mastering_display: Option<MasteringDisplayColourVolume>,
    content_light_level: Option<ContentLightLevelInfo>,
    preferred_transfer_characteristics: Option<u8>,
}

/// r477 — the SPS-level facts a presentation layer needs per decoded
/// picture: the §C.5.2 output-order bumping bounds and the
/// §7.4.6.1 timing pair. Read through
/// [`StreamDecoder::last_output_info`] after a picture reaches the
/// sink.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputInfo {
    /// `dpb_max_num_reorder_pics[ Htid ]` — the maximum number of
    /// pictures that may precede any picture in decoding order and
    /// follow it in output order. Multilayer sets use the VPS bounds.
    pub max_num_reorder_pics: u32,
    /// `dpb_max_latency_increase_plus1[ Htid ]` (0 = no latency
    /// limit); `MaxLatencyPictures = max_num_reorder_pics +
    /// max_latency_increase_plus1 − 1`.
    pub max_latency_increase_plus1: u32,
    /// `dpb_max_dec_pic_buffering_minus1[ Htid ] + 1`.
    pub max_dec_pic_buffering: u32,
    /// `num_units_in_tick` / `time_scale` of the SPS
    /// `general_timing_hrd_parameters()` when signalled.
    pub num_units_in_tick: Option<u32>,
    /// See [`Self::num_units_in_tick`].
    pub time_scale: Option<u32>,
    /// `sps_max_sublayers_minus1 + 1`.
    pub num_sublayers: u32,
    /// r487 — the SPS `vui_parameters()` (Rec. ITU-T H.274 §7), when
    /// the SPS carries one.
    pub vui: Option<VuiParameters>,
    /// r487 — `sps_field_seq_flag`: the pictures of the CLVS are
    /// fields.
    pub field_seq_flag: bool,
    /// r487 — the mastering display colour volume SEI message in
    /// force for the CLVS.
    pub mastering_display: Option<MasteringDisplayColourVolume>,
    /// r487 — the content light level information SEI message in
    /// force for the CLVS.
    pub content_light_level: Option<ContentLightLevelInfo>,
    /// r487 — `preferred_transfer_characteristics` of the alternative
    /// transfer characteristics SEI message in force for the CLVS.
    pub preferred_transfer_characteristics: Option<u8>,
}

impl OutputInfo {
    fn from_sps(sps: &SeqParameterSet) -> Self {
        let last = sps
            .dpb_parameters
            .as_ref()
            .and_then(|d| d.sublayers.last().copied());
        Self {
            max_num_reorder_pics: last.map(|l| l.max_num_reorder_pics).unwrap_or(0),
            max_latency_increase_plus1: last.map(|l| l.max_latency_increase_plus1).unwrap_or(0),
            max_dec_pic_buffering: last
                .map(|l| l.max_dec_pic_buffering_minus1 + 1)
                .unwrap_or(1),
            num_units_in_tick: sps.general_timing_hrd.as_ref().map(|t| t.num_units_in_tick),
            time_scale: sps.general_timing_hrd.as_ref().map(|t| t.time_scale),
            num_sublayers: u32::from(sps.sps_max_sublayers_minus1) + 1,
            vui: sps.vui,
            field_seq_flag: sps.sps_field_seq_flag,
            mastering_display: None,
            content_light_level: None,
            preferred_transfer_characteristics: None,
        }
    }

    /// The colour description of the output as a core
    /// [`ColorSignal`]: the VUI colour description, with the transfer
    /// characteristics replaced by the alternative transfer
    /// characteristics SEI message's preferred value when one is in
    /// force (H.274 §8.12.2 — the value a decoder that understands the
    /// message should interpret the pictures with). Unspecified
    /// without a VUI colour description and without that message.
    pub fn color_signal(&self) -> ColorSignal {
        let mut signal = self
            .vui
            .map(|v| v.color_signal())
            .unwrap_or_else(ColorSignal::unspecified);
        if let Some(t) = self.preferred_transfer_characteristics {
            signal = signal.with_transfer(TransferCharacteristics(t));
        }
        signal
    }
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// r477 — cap the picture area (`pps_pic_width_in_luma_samples ×
    /// pps_pic_height_in_luma_samples`, and the SPS maxima) accepted
    /// from parameter sets. A parameter set above the cap is refused
    /// with [`Error::ResourceExhausted`] before any plane is
    /// allocated. `None` (the default) keeps the level-independent
    /// 16384 × 16384 parser bound only.
    pub fn set_max_pixels(&mut self, max_pixels: Option<u64>) {
        self.max_pixels = max_pixels;
    }

    /// r477 — the output-process parameters of the SPS referenced by
    /// the most recently decoded picture (`None` before the first
    /// picture).
    pub fn last_output_info(&self) -> Option<OutputInfo> {
        self.last_output_info
    }

    /// r487 — check every decoded picture against its decoded picture
    /// hash SEI message (Rec. ITU-T H.274 §8.8: MD5, CRC or checksum
    /// per colour component) and report the outcome in
    /// [`DecodedPicture::hash_status`]. Off by default — hashing a
    /// picture costs a pass over its samples. A mismatch is reported,
    /// not turned into an error: the picture is still handed out.
    pub fn set_verify_picture_hash(&mut self, on: bool) {
        self.verify_picture_hash = on;
    }

    /// r490 — the motion field stored with the most recently decoded
    /// picture (what a later picture's §8.5.2.11 collocated derivation
    /// reads); `None` before the first picture.
    #[doc(hidden)]
    pub fn newest_picture_motion(&self) -> Option<std::sync::Arc<MotionField>> {
        self.dpb.last().and_then(|d| d.motion.clone())
    }

    /// r487 — let the stages of a picture that are independent per
    /// CTB row (today: the adaptive loop filter, the largest single
    /// stage of a decode) run on up to `threads` threads. The default
    /// is serial. Decoded pictures are identical for every value.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// Parse the messages of one SEI NAL unit. A malformed SEI NAL
    /// unit or message body is dropped — SEI never stops the decode
    /// (§D.1: not required for constructing the samples).
    fn collect_sei(&self, rbsp: &[u8], suffix: bool, into: &mut Vec<SeiPayload>) {
        let Ok(sei) = crate::sei_rbsp::parse_sei_rbsp(rbsp) else {
            return;
        };
        for m in &sei.messages {
            if into.len() >= MAX_SEI_MESSAGES_PER_PICTURE {
                break;
            }
            if let Ok(p) = parse_sei_payload(m.payload_type, m.payload, suffix) {
                into.push(p);
            }
        }
    }

    /// r477 — a parameter set already in the pools, by id.
    pub fn sps(&self, id: u8) -> Option<&SeqParameterSet> {
        self.spss.get(&id)
    }

    /// r477 — the SPS a presentation layer should describe the stream
    /// with before the first picture decodes: the one the most recent
    /// PPS references, else the lowest-id SPS in the pool.
    pub fn any_sps(&self) -> Option<&SeqParameterSet> {
        let mut ids: Vec<u8> = self.spss.keys().copied().collect();
        ids.sort_unstable();
        ids.first().and_then(|id| self.spss.get(id))
    }

    /// Override the output layer set index before decoding. Passing `None`
    /// restores OPI signalling or the default derived from the VPS.
    /// Reference layers still reach the sink with `output_flag` cleared.
    pub fn set_output_layer_set(&mut self, index: Option<usize>) {
        self.selected_ols = index;
    }

    /// r477 — mark the end of the current coded video sequence: the
    /// next IRAP / GDR picture starts a new CLVS (what an EOS / EOB
    /// NAL unit does in-band). The in-flight picture is finished first
    /// through `sink`.
    pub fn end_of_sequence(&mut self, sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        self.finish_picture(sink)?;
        self.layers.clear();
        self.dpb.clear();
        Ok(())
    }

    /// r477 — forget every decoded picture and the in-flight state
    /// (a container seek): the DPB, the POC anchor, the pending
    /// picture header and the picture being collected. Parameter sets
    /// stay in their pools (the ones a configuration record supplied
    /// must survive the seek); the next IRAP / GDR picture starts a
    /// new CLVS.
    pub fn reset_pictures(&mut self) {
        self.dpb.clear();
        self.pending_ph = None;
        self.cur = None;
        self.pending_sei.clear();
        self.opi_ols = None;
        self.layers.clear();
    }

    fn check_area(&self, what: &str, w: u64, h: u64) -> Result<()> {
        if let Some(cap) = self.max_pixels {
            let area = w.saturating_mul(h);
            if area > cap {
                return Err(Error::resource_exhausted(format!(
                    "h266 stream: {what} {w}x{h} ({area} luma samples) exceeds the {cap}-sample \
                     decoder limit"
                )));
            }
        }
        Ok(())
    }

    /// Decode a whole Annex-B elementary stream, feeding every decoded
    /// picture (in decode order) to `sink`.
    pub fn decode_annex_b(
        &mut self,
        bs: &[u8],
        sink: &mut dyn FnMut(DecodedPicture),
    ) -> Result<()> {
        for nal in iter_annex_b(bs) {
            self.push_nal(nal.raw, sink)?;
        }
        self.finish_picture(sink)
    }

    /// r477 — finish the picture whose slices are being collected (if
    /// any): decode it and hand it to `sink`. Call at the end of an
    /// access unit / packet, before a flush, and whenever the caller
    /// knows no further slice of the current picture will arrive.
    pub fn finish_picture(&mut self, sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        if let Some(pic) = self.cur.take() {
            self.decode_picture(pic, sink)?;
        }
        Ok(())
    }

    /// r477 — push one NAL unit (`raw` = the 2-byte NAL header plus the
    /// still emulation-prevented payload, no start code / length
    /// prefix). Parameter sets go to the pools, a picture header /
    /// first slice opens a picture (decoding the previous one through
    /// `sink`), further slices join it, EOS / EOB end the CVS. The
    /// picture a packet ends with is NOT decoded here —
    /// [`Self::finish_picture`] does that — so a picture may span
    /// several pushes.
    pub fn push_nal(&mut self, raw: &[u8], sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        let header = NalHeader::parse(raw)?;
        let payload = &raw[2..];
        let t = header.nal_unit_type;
        match t {
            NalUnitType::OpiNut
            | NalUnitType::VpsNut
            | NalUnitType::SpsNut
            | NalUnitType::PpsNut
            | NalUnitType::PrefixApsNut => {
                // A prefix non-VCL NAL opens a new access unit —
                // finish the picture in flight before the pools
                // change under it.
                self.finish_picture(sink)?;
                let rbsp = extract_rbsp(payload);
                match t {
                    NalUnitType::VpsNut => {
                        let (vps, sets) = crate::vps::parse_vps_with_layers(&rbsp)?;
                        self.vps_layers.insert(vps.vps_video_parameter_set_id, sets);
                    }
                    NalUnitType::OpiNut => {
                        if let Some(idx) = crate::opi::parse_opi(&rbsp)?.opi_ols_idx {
                            self.opi_ols = Some(idx as usize);
                        }
                    }
                    NalUnitType::SpsNut => {
                        let sps = parse_sps(&rbsp)?;
                        self.check_area(
                            "SPS maximum picture size",
                            u64::from(sps.sps_pic_width_max_in_luma_samples),
                            u64::from(sps.sps_pic_height_max_in_luma_samples),
                        )?;
                        let id = sps.sps_seq_parameter_set_id;
                        if self.sps_bytes.get(&id) != Some(&rbsp) {
                            self.layouts.clear();
                            self.sps_bytes.insert(id, rbsp);
                        }
                        self.spss.insert(id, sps);
                    }
                    NalUnitType::PpsNut => {
                        let pps = parse_pps(&rbsp)?;
                        self.check_area(
                            "PPS picture size",
                            u64::from(pps.pps_pic_width_in_luma_samples),
                            u64::from(pps.pps_pic_height_in_luma_samples),
                        )?;
                        let id = pps.pps_pic_parameter_set_id;
                        if self.pps_bytes.get(&id) != Some(&rbsp) {
                            self.layouts.remove(&id);
                            self.pps_bytes.insert(id, rbsp);
                        }
                        self.ppss.insert(id, pps);
                    }
                    _ => self.stash_aps(&rbsp)?,
                }
            }
            NalUnitType::SuffixApsNut => {
                self.finish_picture(sink)?;
                let rbsp = extract_rbsp(payload);
                self.stash_aps(&rbsp)?;
            }
            NalUnitType::PhNut => {
                self.finish_picture(sink)?;
                let rbsp = extract_rbsp(payload);
                let lead = parse_picture_header(&rbsp)?;
                let (sps, pps) = self.resolve_ps(lead.ph_pic_parameter_set_id)?;
                self.pending_ph = Some(parse_picture_header_stateful(&rbsp, sps, pps)?);
            }
            NalUnitType::EosNut | NalUnitType::EobNut => {
                self.finish_picture(sink)?;
                self.layers.clear();
                self.dpb.clear();
            }
            _ if t.is_vcl() => {
                let rbsp = extract_rbsp(payload);
                let temporal_id = header.nuh_temporal_id_plus1.saturating_sub(1);
                // Peek the first bit: PH-in-SH starts a new picture.
                let ph_in_sh = rbsp.first().map(|b| b & 0x80 != 0).unwrap_or(false);
                if ph_in_sh {
                    self.finish_picture(sink)?;
                    let lead = crate::slice_header::parse_slice_header(&rbsp)?;
                    let pps_id = lead
                        .embedded_picture_header
                        .as_ref()
                        .map(|l| l.ph_pic_parameter_set_id)
                        .ok_or_else(|| Error::invalid("h266 stream: PH-in-SH without PH"))?;
                    let scan = self.layout(pps_id)?;
                    let (sps, pps) = self.resolve_ps(pps_id)?;
                    let ph_state = PhState {
                        nal_unit_type: t,
                        num_extra_sh_bits: sps.num_extra_sh_bits,
                        ..Default::default()
                    };
                    let sh =
                        parse_slice_header_stateful_with_scan(&rbsp, sps, pps, &ph_state, &scan)?;
                    let ph = sh
                        .embedded_ph
                        .as_deref()
                        .cloned()
                        .ok_or_else(|| Error::invalid("h266 stream: embedded PH missing"))?;
                    self.cur = Some(PictureUnit {
                        layer: header.nuh_layer_id,
                        nal_type: t,
                        temporal_id,
                        ph,
                        slices: vec![sh],
                        sei: std::mem::take(&mut self.pending_sei),
                    });
                } else if let Some(ph) = self.pending_ph.take() {
                    // Separate PH: the pending PhNut opens a new picture.
                    self.finish_picture(sink)?;
                    let sh = self.parse_slice_with_ph(&rbsp, &ph, t)?;
                    self.cur = Some(PictureUnit {
                        layer: header.nuh_layer_id,
                        nal_type: t,
                        temporal_id,
                        ph,
                        slices: vec![sh],
                        sei: std::mem::take(&mut self.pending_sei),
                    });
                } else {
                    // …or this slice continues the current picture.
                    let ph = self.cur.as_ref().map(|pic| pic.ph.clone()).ok_or_else(|| {
                        Error::invalid("h266 stream: VCL NAL before any picture header")
                    })?;
                    let sh = self.parse_slice_with_ph(&rbsp, &ph, t)?;
                    if let Some(pic) = self.cur.as_mut() {
                        pic.slices.push(sh);
                    }
                }
            }
            NalUnitType::PrefixSeiNut => {
                // A prefix SEI NAL unit precedes the first VCL NAL
                // unit of its picture unit: the picture in flight is
                // complete.
                self.finish_picture(sink)?;
                let rbsp = extract_rbsp(payload);
                let mut pending = std::mem::take(&mut self.pending_sei);
                self.collect_sei(&rbsp, false, &mut pending);
                self.pending_sei = pending;
            }
            NalUnitType::SuffixSeiNut => {
                // A suffix SEI NAL unit follows the last VCL NAL unit
                // of the picture it belongs to.
                if let Some(mut pic) = self.cur.take() {
                    let rbsp = extract_rbsp(payload);
                    self.collect_sei(&rbsp, true, &mut pic.sei);
                    self.cur = Some(pic);
                }
            }
            _ => {} // AUD / filler / reserved — no decode state.
        }
        Ok(())
    }

    fn stash_aps(&mut self, rbsp: &[u8]) -> Result<()> {
        let aps = parse_aps(rbsp)?;
        match aps.aps_params_type {
            ApsParamsType::Alf => {
                if let Some(d) = aps.alf_data {
                    self.alf_apss.insert(aps.aps_adaptation_parameter_set_id, d);
                }
            }
            ApsParamsType::Lmcs => {
                if let Some(d) = aps.lmcs_data {
                    self.lmcs_apss
                        .insert(aps.aps_adaptation_parameter_set_id, d);
                }
            }
            ApsParamsType::Scaling => {
                if let Some(d) = aps.scaling_data {
                    self.sl_apss.insert(aps.aps_adaptation_parameter_set_id, d);
                }
            }
            ApsParamsType::Reserved(_) => {}
        }
        Ok(())
    }

    fn resolve_ps(&self, pps_id: u32) -> Result<(&SeqParameterSet, &PicParameterSet)> {
        let pps = self
            .ppss
            .get(&(pps_id as u8))
            .ok_or_else(|| Error::invalid(format!("h266 stream: unknown PPS id {pps_id}")))?;
        let sps = self
            .spss
            .get(&pps.pps_seq_parameter_set_id)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "h266 stream: unknown SPS id {}",
                    pps.pps_seq_parameter_set_id
                ))
            })?;
        Ok((sps, pps))
    }

    /// The §6.5.1 layout of PPS `pps_id` and the SPS it refers to,
    /// from the cache or derived now (after the §7.4.3.5 cross-checks
    /// of the pair, so a PPS that does not fit its SPS never reaches
    /// the derivation).
    fn layout(&mut self, pps_id: u32) -> Result<Arc<TileScan>> {
        let key = pps_id as u8;
        if let Some(cached) = self.layouts.get(&key) {
            return match cached {
                Ok(scan) => Ok(scan.clone()),
                Err(e) => Err(replay_error(e)),
            };
        }
        // An unknown parameter set is not cached: it may still arrive.
        let (sps, pps) = self.resolve_ps(pps_id)?;
        let derived = check_pps_against_sps(sps, pps)
            .and_then(|()| TileScan::derive(sps, pps))
            .map(Arc::new);
        let out = match &derived {
            Ok(scan) => Ok(scan.clone()),
            Err(e) => Err(replay_error(e)),
        };
        self.layouts.insert(key, derived);
        out
    }

    fn parse_slice_with_ph(
        &mut self,
        rbsp: &[u8],
        ph: &PictureHeader,
        nal_type: NalUnitType,
    ) -> Result<StatefulSliceHeader> {
        let scan = self.layout(ph.ph_pic_parameter_set_id)?;
        let (sps, pps) = self.resolve_ps(ph.ph_pic_parameter_set_id)?;
        let ph_state = PhState {
            ph_inter_slice_allowed_flag: ph.ph_inter_slice_allowed_flag,
            ph_intra_slice_allowed_flag: ph.ph_intra_slice_allowed_flag,
            ph_alf_enabled_flag: ph.ph_alf_enabled_flag,
            ph_lmcs_enabled_flag: ph.ph_lmcs_enabled_flag,
            ph_explicit_scaling_list_enabled_flag: ph.ph_explicit_scaling_list_enabled_flag,
            ph_temporal_mvp_enabled_flag: ph.ph_temporal_mvp_enabled_flag,
            ph_sao_luma_enabled_flag: ph.ph_sao_luma_enabled_flag,
            ph_sao_chroma_enabled_flag: ph.ph_sao_chroma_enabled_flag,
            num_extra_sh_bits: sps.num_extra_sh_bits,
            nal_unit_type: nal_type,
            num_ref_entries: [
                ph.ref_pic_lists
                    .as_ref()
                    .map(|r| r[0].rpls.entries.len() as u32)
                    .unwrap_or(0),
                ph.ref_pic_lists
                    .as_ref()
                    .map(|r| r[1].rpls.entries.len() as u32)
                    .unwrap_or(0),
            ],
            ph_collocated_from_l0_flag: ph.ph_collocated_from_l0_flag,
            ph_collocated_ref_idx: ph.ph_collocated_ref_idx,
            ph_alf: PhAlfState::from_ph(ph),
        };
        let sh = parse_slice_header_stateful_with_scan(rbsp, sps, pps, &ph_state, &scan)?;
        // Triage aid (`H266_DBG_SH`): one Debug dump per parsed slice
        // header (the PH state it resolved against first).
        if crate::dbg_env::var_os("H266_DBG_SH").is_some() {
            eprintln!("SH dbg: ph_state={ph_state:?}\nSH dbg: {sh:?}");
        }
        Ok(sh)
    }

    /// §8.3.1 — PicOrderCntVal.
    fn derive_poc(
        previous: Option<(u32, i32)>,
        sps: &SeqParameterSet,
        ph: &PictureHeader,
        is_clvss: bool,
    ) -> i32 {
        let lsb_bits = sps.sps_log2_max_pic_order_cnt_lsb_minus4 as u32 + 4;
        let max_lsb = 1i32 << lsb_bits;
        let lsb = ph.ph_pic_order_cnt_lsb as i32;
        let msb = if ph.ph_poc_msb_cycle_present_flag {
            ph.ph_poc_msb_cycle_val as i32 * max_lsb
        } else if is_clvss {
            0
        } else if let Some((prev_lsb, prev_msb)) = previous {
            let prev_lsb = prev_lsb as i32;
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        } else {
            0
        };
        msb + lsb
    }

    /// §8.3.2 — resolve one list against the DPB into walker-ready
    /// reference pictures. `active` truncates to `NumRefIdxActive`.
    fn resolve_list(
        &self,
        built: &[BuiltRefPicEntry],
        active: usize,
        max_poc_lsb: i32,
        layer: u8,
        direct_refs: &[u8],
    ) -> Result<Vec<ReferencePicture>> {
        let mut out = Vec::new();
        for entry in built.iter().take(active) {
            let found = match entry.kind {
                RefPicKind::ShortTerm => self
                    .dpb
                    .iter()
                    .find(|d| d.layer == layer && d.poc == entry.poc),
                RefPicKind::LongTerm => {
                    if entry.is_poc_lsb_only {
                        self.dpb.iter().find(|d| {
                            d.layer == layer
                                && d.poc & (max_poc_lsb - 1) == entry.poc & (max_poc_lsb - 1)
                        })
                    } else {
                        self.dpb
                            .iter()
                            .find(|d| d.layer == layer && d.poc == entry.poc)
                    }
                }
                RefPicKind::InterLayer => {
                    let ref_layer = *direct_refs.get(entry.ilrp_idx as usize).ok_or_else(|| {
                        Error::invalid(format!(
                            "h266 stream: layer {layer} has no direct reference at index {}",
                            entry.ilrp_idx
                        ))
                    })?;
                    self.dpb
                        .iter()
                        .find(|d| d.layer == ref_layer && d.poc == entry.poc)
                }
            };
            let found = found.ok_or_else(|| {
                Error::invalid(format!(
                    "h266 stream: reference POC {} not in DPB (have {:?})",
                    entry.poc,
                    self.dpb.iter().map(|d| d.poc).collect::<Vec<_>>()
                ))
            })?;
            out.push(ReferencePicture {
                poc: found.poc,
                frame: found.frame.clone(),
                motion_field: found.motion.clone(),
            });
        }
        Ok(out)
    }

    fn decode_picture(
        &mut self,
        mut pic: PictureUnit,
        sink: &mut dyn FnMut(DecodedPicture),
    ) -> Result<()> {
        // §7.4.8 — when the PPS routes deblocking parameters through a
        // separate PH NAL, absent slice-level parameters inherit the
        // PH-carried values (the SH parser handles the embedded-PH and
        // PPS arms itself).
        if let Some(pps) = self.ppss.get(&(pic.ph.ph_pic_parameter_set_id as u8)) {
            if pps.pps_dbf_info_in_ph_flag && pic.ph.deblocking.present_flag {
                let d = pic.ph.deblocking;
                for sh in &mut pic.slices {
                    if !sh.sh_deblocking_params_present_flag && sh.embedded_ph.is_none() {
                        sh.sh_deblocking_filter_disabled_flag = d.filter_disabled_flag;
                        sh.sh_luma_beta_offset_div2 = d.luma_beta_offset_div2;
                        sh.sh_luma_tc_offset_div2 = d.luma_tc_offset_div2;
                        sh.sh_cb_beta_offset_div2 = d.cb_beta_offset_div2;
                        sh.sh_cb_tc_offset_div2 = d.cb_tc_offset_div2;
                        sh.sh_cr_beta_offset_div2 = d.cr_beta_offset_div2;
                        sh.sh_cr_tc_offset_div2 = d.cr_tc_offset_div2;
                    }
                }
            }
        }
        let sei = std::mem::take(&mut pic.sei);
        let ph = &pic.ph;
        // Triage aid (`H266_DBG_PH`): one Debug dump per picture header.
        if crate::dbg_env::var_os("H266_DBG_PH").is_some() {
            eprintln!(
                "PH full dbg: nal={:?} tid={} {ph:?}",
                pic.nal_type, pic.temporal_id
            );
        }
        let scan = self.layout(ph.ph_pic_parameter_set_id)?;
        let (sps, pps) = self.resolve_ps(ph.ph_pic_parameter_set_id)?;
        let sps = sps.clone();
        let pps = pps.clone();
        check_pps_against_sps(&sps, &pps)?;
        self.last_output_info = Some(OutputInfo::from_sps(&sps));

        // §7.4.3.4 / §7.4.3.7 eq. 77 — VirtualBoundariesPresentFlag and
        // the VirtualBoundaryPosX / Y arrays (units of 8 luma samples).
        let (vb_cols, vb_rows): (Vec<u32>, Vec<u32>) =
            if sps.tool_flags.virtual_boundaries_enabled_flag {
                if let Some(v) = sps.tool_flags.virtual_boundaries.as_ref() {
                    (
                        v.pos_x_minus1.iter().map(|p| (p + 1) * 8).collect(),
                        v.pos_y_minus1.iter().map(|p| (p + 1) * 8).collect(),
                    )
                } else if let Some(v) = ph.ph_virtual_boundaries.as_ref() {
                    (
                        v.pos_x_minus1.iter().map(|p| (p + 1) * 8).collect(),
                        v.pos_y_minus1.iter().map(|p| (p + 1) * 8).collect(),
                    )
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            };

        let is_irap = matches!(
            pic.nal_type,
            NalUnitType::IdrWRadl | NalUnitType::IdrNLp | NalUnitType::CraNut
        );
        let is_idr = matches!(pic.nal_type, NalUnitType::IdrWRadl | NalUnitType::IdrNLp);
        let is_clvss = (is_irap || pic.nal_type == NalUnitType::GdrNut)
            && (is_idr || !self.layers.contains_key(&pic.layer));
        if is_clvss {
            // IDRs in successive layers of the same access unit share
            // an output-order domain. Restart on the first layer.
            if self.layers.is_empty() || self.layers.keys().min() == Some(&pic.layer) {
                self.cvs_idx += 1;
            }
            self.dpb.retain(|d| d.layer != pic.layer);
            self.layers.remove(&pic.layer);
        }
        let layer = self.layers.entry(pic.layer).or_default();
        if is_irap || pic.nal_type == NalUnitType::GdrNut {
            layer.discard_rasl = is_clvss && is_irap && !is_idr;
        }
        let poc = Self::derive_poc(layer.prev_tid0, &sps, ph, is_clvss);
        let max_poc_lsb = 1i32 << (sps.sps_log2_max_pic_order_cnt_lsb_minus4 as u32 + 4);

        // RASL pictures of a CLVSS CRA reference pre-RAP pictures that
        // were never decoded — the spec discards them.
        if pic.nal_type == NalUnitType::RaslNut && layer.discard_rasl {
            return Ok(());
        }

        // CLVS-persistent SEI messages carried by this picture.
        for m in &sei {
            match m {
                SeiPayload::MasteringDisplayColourVolume(v) => {
                    layer.sei.mastering_display = Some(*v);
                }
                SeiPayload::ContentLightLevelInfo(v) => {
                    layer.sei.content_light_level = Some(*v);
                }
                SeiPayload::AlternativeTransferCharacteristics {
                    preferred_transfer_characteristics,
                } => {
                    layer.sei.preferred_transfer_characteristics =
                        Some(*preferred_transfer_characteristics);
                }
                _ => {}
            }
        }
        let mut output_info = OutputInfo {
            mastering_display: layer.sei.mastering_display,
            content_light_level: layer.sei.content_light_level,
            preferred_transfer_characteristics: layer.sei.preferred_transfer_characteristics,
            ..OutputInfo::from_sps(&sps)
        };
        let sets = self.vps_layers.get(&sps.sps_video_parameter_set_id);
        let direct_refs = sets
            .and_then(|v| v.direct_refs(pic.layer))
            .unwrap_or_default();
        let output_layer = if let Some(v) = sets {
            let idx = self
                .selected_ols
                .or(self.opi_ols)
                .unwrap_or(v.default_ols());
            if let Some(limits) = v.buffering(idx) {
                output_info.max_dec_pic_buffering =
                    limits.max_dec_pic_buffering_minus1.saturating_add(1);
                output_info.max_num_reorder_pics = limits.max_num_reorder_pics;
                output_info.max_latency_increase_plus1 = limits.max_latency_increase_plus1;
            }
            v.output_sets()
                .get(idx)
                .ok_or_else(|| {
                    Error::invalid("h266 stream: OPI output layer set index out of range")
                })?
                .contains(&pic.layer)
        } else if self.selected_ols.unwrap_or(0) > 0 {
            return Err(Error::invalid(
                "h266 stream: no multilayer VPS for selected output layer set",
            ));
        } else {
            true
        };
        self.last_output_info = Some(output_info);

        // §8.3.1 — prevTid0Pic update happens for the *decoded*
        // picture below (after RASL discard), before the next call.

        // --- per-slice RPL resolution + DPB retention ---------------
        // Every slice re-derives its lists; slice 0's union drives the
        // §8.3.3-style retention sweep after the picture decodes.
        let header_rpls_of = |sh: &StatefulSliceHeader| -> Option<[HeaderRefPicList; 2]> {
            sh.sh_ref_pic_lists
                .clone()
                .or_else(|| ph.ref_pic_lists.clone())
        };

        let build_lists = |sh: &StatefulSliceHeader| -> Result<[Vec<BuiltRefPicEntry>; 2]> {
            match header_rpls_of(sh) {
                Some(rpls) => {
                    let mut out: [Vec<BuiltRefPicEntry>; 2] = [Vec::new(), Vec::new()];
                    for i in 0..2 {
                        out[i] = build_ref_pic_list(&RefPicListInputs {
                            current_poc: poc,
                            max_poc_lsb: max_poc_lsb as u32,
                            rpls: &rpls[i].rpls,
                            lt_info: &rpls[i].lt_info,
                        })?;
                    }
                    Ok(out)
                }
                None => Ok([Vec::new(), Vec::new()]),
            }
        };

        // --- decode ----------------------------------------------------
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let sh0 = &pic.slices[0];

        // r453 — §8.5.6.3.2 horizontal reference wraparound:
        // §7.4.3.5 PpsRefWraparoundOffset → the §8.5.6.3 eq. 5 ClipH
        // offset in luma samples (0 = off); set per picture so every
        // reference fetch on this thread wraps horizontally.
        {
            let min_cb = 1i32
                << (sps
                    .partition_constraints
                    .log2_min_luma_coding_block_size_minus2
                    + 2);
            let wrap = if pps.pps_ref_wraparound_enabled_flag {
                (pps.pps_pic_width_in_luma_samples as i32 / min_cb
                    - pps.pps_pic_width_minus_wraparound_offset as i32)
                    * min_cb
            } else {
                0
            };
            // `H266_DBG_WRAP=off` — triage aid: decode as if the PPS
            // flag were 0.
            let wrap = if crate::dbg_env::var_os("H266_DBG_WRAP").is_some_and(|v| v == "off") {
                0
            } else {
                wrap
            };
            crate::inter::set_ref_wraparound(wrap);
        }
        // r452 — §8.5.6.6.1 `weightedPredFlag` base per slice: the
        // explicit tables (PH-carried under `pps_wp_info_in_ph_flag`,
        // else the slice header's own `pred_weight_table()`) are bound
        // per slice below.
        let explicit_wp_for = |sh: &StatefulSliceHeader| -> Result<Option<ExplicitWpTables>> {
            let weighted = (pps.pps_weighted_pred_flag && sh.sh_slice_type == SliceType::P)
                || (pps.pps_weighted_bipred_flag && sh.sh_slice_type == SliceType::B);
            if !weighted {
                return Ok(None);
            }
            let table = if pps.pps_wp_info_in_ph_flag {
                &ph.pred_weight_table
            } else {
                sh.sh_pred_weight_table.as_ref().ok_or_else(|| {
                    Error::invalid(
                        "h266 stream: weighted slice without a slice-header pred_weight_table()",
                    )
                })?
            };
            Ok(Some(ExplicitWpTables::from_pred_weight_table(table)))
        };

        let cabacs: Vec<Vec<u8>> = pic
            .slices
            .iter()
            .map(|sh| {
                let mut c = sh.trailing_bits.clone();
                c.extend_from_slice(&[0u8; 64]);
                c
            })
            .collect();

        let mut walker =
            CtuWalker::begin_slice(&layout, &sps, &pps, sh0, ph.ph_qp_delta, &cabacs[0])?;
        walker.set_tile_scan(scan);

        // §7.4.3.8 — apply the PH partition-constraints override: the
        // PH values replace the SPS set for this picture, per section
        // (intra fields only when `ph_intra_slice_allowed_flag`, inter
        // fields only when `ph_inter_slice_allowed_flag` — the absent
        // sections keep the SPS values).
        if let Some(ov) = &ph.partition_override {
            let mut pc = sps.partition_constraints.clone();
            if ph.ph_intra_slice_allowed_flag {
                pc.log2_diff_min_qt_min_cb_intra_slice_luma =
                    ov.log2_diff_min_qt_min_cb_intra_slice_luma;
                pc.max_mtt_hierarchy_depth_intra_slice_luma =
                    ov.max_mtt_hierarchy_depth_intra_slice_luma;
                if ov.max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                    pc.log2_diff_max_bt_min_qt_intra_slice_luma =
                        ov.log2_diff_max_bt_min_qt_intra_slice_luma;
                    pc.log2_diff_max_tt_min_qt_intra_slice_luma =
                        ov.log2_diff_max_tt_min_qt_intra_slice_luma;
                } else {
                    // §7.4.3.8 inference: zero MTT depth pins MaxBt /
                    // MaxTt at MinQt (the log2 diffs read as 0).
                    pc.log2_diff_max_bt_min_qt_intra_slice_luma = 0;
                    pc.log2_diff_max_tt_min_qt_intra_slice_luma = 0;
                }
                if sps.partition_constraints.qtbtt_dual_tree_intra_flag {
                    pc.log2_diff_min_qt_min_cb_intra_slice_chroma =
                        ov.log2_diff_min_qt_min_cb_intra_slice_chroma;
                    pc.max_mtt_hierarchy_depth_intra_slice_chroma =
                        ov.max_mtt_hierarchy_depth_intra_slice_chroma;
                    if ov.max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                        pc.log2_diff_max_bt_min_qt_intra_slice_chroma =
                            ov.log2_diff_max_bt_min_qt_intra_slice_chroma;
                        pc.log2_diff_max_tt_min_qt_intra_slice_chroma =
                            ov.log2_diff_max_tt_min_qt_intra_slice_chroma;
                    } else {
                        pc.log2_diff_max_bt_min_qt_intra_slice_chroma = 0;
                        pc.log2_diff_max_tt_min_qt_intra_slice_chroma = 0;
                    }
                }
            }
            if ph.ph_inter_slice_allowed_flag {
                pc.log2_diff_min_qt_min_cb_inter_slice = ov.log2_diff_min_qt_min_cb_inter_slice;
                pc.max_mtt_hierarchy_depth_inter_slice = ov.max_mtt_hierarchy_depth_inter_slice;
                if ov.max_mtt_hierarchy_depth_inter_slice != 0 {
                    pc.log2_diff_max_bt_min_qt_inter_slice = ov.log2_diff_max_bt_min_qt_inter_slice;
                    pc.log2_diff_max_tt_min_qt_inter_slice = ov.log2_diff_max_tt_min_qt_inter_slice;
                } else {
                    pc.log2_diff_max_bt_min_qt_inter_slice = 0;
                    pc.log2_diff_max_tt_min_qt_inter_slice = 0;
                }
            }
            pc.validate(u32::from(sps.sps_log2_ctu_size_minus5) + 5)?;
            walker.set_partition_constraints(pc);
        }

        // PH-level switches.
        if pps.pps_cu_qp_delta_enabled_flag {
            walker.set_cu_qp_delta_subdiv(if sh0.sh_slice_type == SliceType::I {
                ph.ph_cu_qp_delta_subdiv_intra_slice
            } else {
                ph.ph_cu_qp_delta_subdiv_inter_slice
            });
        }
        // §7.4.3.7 eqs. 124 / 134 — CuChromaQpOffsetSubdiv.
        if sh0.sh_cu_chroma_qp_offset_enabled_flag {
            walker.set_cu_chroma_qp_offset_subdiv(if sh0.sh_slice_type == SliceType::I {
                ph.ph_cu_chroma_qp_offset_subdiv_intra_slice
            } else {
                ph.ph_cu_chroma_qp_offset_subdiv_inter_slice
            });
        }
        walker.set_loop_filter_workers(self.threads);
        walker.set_ph_mvd_l1_zero(ph.ph_mvd_l1_zero_flag);
        walker.set_ph_bdof_disabled(ph.ph_bdof_disabled_flag);
        walker.set_ph_dmvr_disabled(ph.ph_dmvr_disabled_flag);
        if crate::dbg_env::var_os("H266_DBG_TB").is_some()
            && !(vb_cols.is_empty() && vb_rows.is_empty())
        {
            eprintln!("VB dbg: cols={vb_cols:?} rows={vb_rows:?}");
        }
        walker.set_virtual_boundaries(vb_cols, vb_rows);
        walker.set_ph_prof_disabled(ph.ph_prof_disabled_flag);
        walker.set_ph_mmvd_fullpel_only(ph.ph_mmvd_fullpel_only_flag);
        walker.set_ph_joint_cbcr_sign(ph.ph_joint_cbcr_sign_flag);

        // ALF CTU-prefix decode config (per continue_slice contract the
        // ALF selections must agree across the picture's slices).
        if sh0.sh_alf_enabled_flag {
            let chroma_aps = self.alf_apss.get(&sh0.sh_alf_aps_id_chroma);
            let cc_cb_aps = self.alf_apss.get(&sh0.sh_alf_cc_cb_aps_id);
            let cc_cr_aps = self.alf_apss.get(&sh0.sh_alf_cc_cr_aps_id);
            walker.set_alf_decode(AlfSyntaxConfig {
                alf_enabled: true,
                cb_enabled: sh0.sh_alf_cb_enabled_flag,
                cr_enabled: sh0.sh_alf_cr_enabled_flag,
                cc_cb_enabled: sh0.sh_alf_cc_cb_enabled_flag,
                cc_cr_enabled: sh0.sh_alf_cc_cr_enabled_flag,
                sh_num_alf_aps_ids_luma: sh0.sh_num_alf_aps_ids_luma,
                alf_chroma_num_alt_filters_minus1: chroma_aps
                    .map(|a| a.alf_chroma_num_alt_filters_minus1 as u8)
                    .unwrap_or(0),
                alf_cc_cb_filters_signalled_minus1: cc_cb_aps
                    .map(|a| a.cc_cb_coeff.len().saturating_sub(1) as u8)
                    .unwrap_or(0),
                alf_cc_cr_filters_signalled_minus1: cc_cr_aps
                    .map(|a| a.cc_cr_coeff.len().saturating_sub(1) as u8)
                    .unwrap_or(0),
                chroma_format_idc: sps.sps_chroma_format_idc as u32,
                slice_type: sh0.sh_slice_type,
                sh_cabac_init_flag: sh0.sh_cabac_init_flag,
            });
        }
        // Debug aid (shares the `H266_DBG_TB` gate): one line of
        // slice-level tool state per decoded slice for corpus triage.
        if crate::dbg_env::var_os("H266_DBG_TB").is_some() {
            eprintln!(
                "SLICE dbg: lmcs_used={} crs={} qp_y={} dep_quant={} sdh={} explicit_sl={} alf={} alf_aps={:?} cb={} cr={} cc_cb={} cc_cr={} type={:?}",
                sh0.sh_lmcs_used_flag,
                ph.ph_chroma_residual_scale_flag,
                sh0.sh_qp_delta,
                sh0.sh_dep_quant_used_flag,
                sh0.sh_sign_data_hiding_used_flag,
                sh0.sh_explicit_scaling_list_used_flag,
                sh0.sh_alf_enabled_flag,
                sh0.sh_alf_aps_id_luma,
                sh0.sh_alf_cb_enabled_flag,
                sh0.sh_alf_cr_enabled_flag,
                sh0.sh_alf_cc_cb_enabled_flag,
                sh0.sh_alf_cc_cr_enabled_flag,
                sh0.sh_slice_type,
            );
            eprintln!(
                "PH dbg: part_override={:?} qp_delta_subdiv_intra={} chroma_off_subdiv_intra={} dmvr_dis={} bdof_dis={} prof_dis={} mvd_l1_zero={} tmvp={} col_l0={} col_idx={}",
                ph.partition_override,
                ph.ph_cu_qp_delta_subdiv_intra_slice,
                ph.ph_cu_chroma_qp_offset_subdiv_intra_slice,
                ph.ph_dmvr_disabled_flag,
                ph.ph_bdof_disabled_flag,
                ph.ph_prof_disabled_flag,
                ph.ph_mvd_l1_zero_flag,
                ph.ph_temporal_mvp_enabled_flag,
                ph.ph_collocated_from_l0_flag,
                ph.ph_collocated_ref_idx,
            );
            eprintln!(
                "DBLK dbg: disabled={} beta={} tc={} cb=({},{}) cr=({},{})",
                sh0.sh_deblocking_filter_disabled_flag,
                sh0.sh_luma_beta_offset_div2,
                sh0.sh_luma_tc_offset_div2,
                sh0.sh_cb_beta_offset_div2,
                sh0.sh_cb_tc_offset_div2,
                sh0.sh_cr_beta_offset_div2,
                sh0.sh_cr_tc_offset_div2,
            );
        }
        // §7.4.8 — sh_lmcs_used_flag is per slice (LMCS_A_3 mixes on /
        // off slices in one picture): bind the PH-referenced payload
        // whenever ANY slice of the picture uses it.
        if pic.slices.iter().any(|sh| sh.sh_lmcs_used_flag) {
            let data = self.lmcs_apss.get(&ph.ph_lmcs_aps_id).ok_or_else(|| {
                Error::invalid(format!(
                    "h266 stream: LMCS APS id {} not seen",
                    ph.ph_lmcs_aps_id
                ))
            })?;
            walker.set_lmcs(data, ph.ph_chroma_residual_scale_flag)?;
        }
        if sh0.sh_explicit_scaling_list_used_flag {
            let data = self
                .sl_apss
                .get(&ph.ph_scaling_list_aps_id)
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "h266 stream: scaling-list APS id {} not seen",
                        ph.ph_scaling_list_aps_id
                    ))
                })?;
            walker.set_scaling_list(data);
        }

        let w = pps.pps_pic_width_in_luma_samples as usize;
        let h = pps.pps_pic_height_in_luma_samples as usize;
        let mut out = PictureBuffer::with_chroma_format_bd(
            w,
            h,
            sps.sps_chroma_format_idc as u32,
            0,
            sps.bit_depth_y(),
        );

        // Union of all RPL entries as (poc, lsb_only) match specs —
        // the §8.3.3 retention sweep must match the same way the
        // resolver does (an LTRP named by LSB only still retains).
        // ALF APS bindings from the last slice (continue_slice enforces
        // cross-slice agreement); built before the slice loop so the
        // `H266_DUMP_PARTIAL` triage dump can run the §8.8 filters too.
        let sh_last = pic.slices.last().unwrap();
        let luma_slots: Vec<Option<&AlfApsData>> = sh_last
            .sh_alf_aps_id_luma
            .iter()
            .map(|id| self.alf_apss.get(id))
            .collect();
        let binding = AlfApsBinding {
            luma_apses: &luma_slots,
            chroma_aps: if sh_last.sh_alf_cb_enabled_flag || sh_last.sh_alf_cr_enabled_flag {
                self.alf_apss.get(&sh_last.sh_alf_aps_id_chroma)
            } else {
                None
            },
            cc_cb_aps: if sh_last.sh_alf_cc_cb_enabled_flag {
                self.alf_apss.get(&sh_last.sh_alf_cc_cb_aps_id)
            } else {
                None
            },
            cc_cr_aps: if sh_last.sh_alf_cc_cr_enabled_flag {
                self.alf_apss.get(&sh_last.sh_alf_cc_cr_aps_id)
            } else {
                None
            },
        };
        let mut union_refs: Vec<(i32, bool)> = Vec::new();
        for (i, sh) in pic.slices.iter().enumerate() {
            if i > 0 {
                walker.continue_slice(sh, ph.ph_qp_delta, &cabacs[i])?;
            }
            let wp_tables = explicit_wp_for(sh)?;
            if crate::dbg_env::var_os("H266_DBG_WP").is_some() {
                eprintln!(
                    "WP poc={poc} slice={i} type={:?} tables={wp_tables:?}",
                    sh.sh_slice_type
                );
            }
            walker.set_explicit_wp(wp_tables);
            // Per-slice reference lists + collocated selection.
            let built = build_lists(sh)?;
            for l in &built {
                for e in l {
                    if e.kind == RefPicKind::InterLayer {
                        continue;
                    }
                    let key = (e.poc, e.is_poc_lsb_only);
                    if !union_refs.contains(&key) {
                        union_refs.push(key);
                    }
                }
            }
            if crate::dbg_env::var_os("H266_DBG_SHQP").is_some() {
                eprintln!(
                    "SHQP poc={poc} slice={i} type={:?} shqpd={} cb={} cr={} joint={} jsign={}",
                    sh.sh_slice_type,
                    sh.sh_qp_delta,
                    sh.sh_cb_qp_offset,
                    sh.sh_cr_qp_offset,
                    sh.sh_joint_cbcr_qp_offset,
                    ph.ph_joint_cbcr_sign_flag,
                );
            }
            walker.sampling = Default::default();
            if sh.sh_slice_type != SliceType::I {
                let geometry = ref_geometry(&pps);
                let l0 = self.resolve_list(
                    &built[0],
                    sh.num_ref_idx_active[0] as usize,
                    max_poc_lsb,
                    pic.layer,
                    direct_refs,
                )?;
                let l1 = self.resolve_list(
                    &built[1],
                    sh.num_ref_idx_active[1] as usize,
                    max_poc_lsb,
                    pic.layer,
                    direct_refs,
                )?;
                if crate::dbg_env::var_os("H266_DBG_RPL").is_some() {
                    eprintln!(
                        "RPL poc={poc} slice={i} type={:?} nact=[{},{}] L0={:?} L1={:?} col_l0={} col_idx={}",
                        sh.sh_slice_type,
                        sh.num_ref_idx_active[0],
                        sh.num_ref_idx_active[1],
                        l0.iter().map(|r| r.poc).collect::<Vec<_>>(),
                        l1.iter().map(|r| r.poc).collect::<Vec<_>>(),
                        sh.sh_collocated_from_l0_flag,
                        sh.sh_collocated_ref_idx,
                    );
                }
                // Preserve the resolved POC (including LSB-only lookups)
                // with this picture's motion, independent of future DPB marking.
                for (entries, refs) in built.iter().zip([&l0, &l1]) {
                    for (entry, reference) in entries.iter().zip(refs) {
                        if entry.kind != RefPicKind::ShortTerm {
                            walker.mark_long_term(reference.poc);
                        }
                    }
                }
                for entry in &self.dpb {
                    if entry.geometry != geometry
                        && l0
                            .iter()
                            .chain(&l1)
                            .any(|reference| std::sync::Arc::ptr_eq(&entry.frame, &reference.frame))
                    {
                        walker
                            .sampling
                            .add(&entry.frame, geometry, entry.geometry, &sps)?;
                    }
                }
                walker.set_ref_pic_list_l0(l0);
                walker.set_ref_pic_list_l1(l1);
                walker.set_temporal_mvp(
                    poc,
                    ph.ph_temporal_mvp_enabled_flag,
                    sh.sh_collocated_from_l0_flag,
                    sh.sh_collocated_ref_idx,
                );
            } else {
                walker.set_ref_pic_list_l0(Vec::new());
                walker.set_ref_pic_list_l1(Vec::new());
                walker.set_temporal_mvp(poc, false, true, 0);
            }
            if let Err(e) = walker.decode_picture_into(&mut out) {
                // Debug aid (`H266_DUMP_PARTIAL=dir`): keep the
                // partially reconstructed picture of a failing decode
                // for sample-level triage against an oracle.
                if let Ok(dir) = crate::dbg_env::var("H266_DUMP_PARTIAL") {
                    // Run the §8.8 filters over what was decoded so the
                    // dump compares exactly (away from the desync) with
                    // a post-filter oracle.
                    let _ = walker.apply_in_loop_filters_with_alf(&mut out, &binding);
                    let mut raw: Vec<u8> = Vec::new();
                    for p in [&out.luma, &out.cb, &out.cr] {
                        for y in 0..p.height {
                            for &v in &p.samples[y * p.stride..y * p.stride + p.width] {
                                raw.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let _ = std::fs::write(format!("{dir}/partial_poc{poc}.yuv"), raw);
                }
                return Err(e);
            }
            // `H266_DBG_IGNORE_EOS` (debug aid): downgrade a slice-end
            // marker mismatch to a warning so the reconstructed picture
            // can still be inspected against the conformance sidecars.
            if crate::dbg_env::var_os("H266_DBG_IGNORE_EOS").is_some() {
                if let Err(e) = walker.finish_slice() {
                    eprintln!("finish_slice: {e}");
                }
            } else {
                walker.finish_slice()?;
            }
        }

        // §8.8 in-loop filters (ALF APS bindings from the last slice —
        // continue_slice enforces cross-slice agreement); built above
        // the slice loop so a partial-picture dump can filter too.
        // `H266_DBG_NO_LF` (debug aid): skip the §8.8 in-loop filter
        // stack so the raw reconstruction can be diffed sample-level
        // against an oracle away from filtered edges.
        // Debug aid: dump the pre-filter (mapped-domain) reconstruction
        // for sample-level triage against a spec-model — the in-loop
        // filters still run afterwards, so reference pictures stay
        // byte-exact (unlike `H266_DBG_NO_LF`).
        if let Ok(dir) = crate::dbg_env::var("H266_DUMP_PREFILTER") {
            let mut raw: Vec<u8> = Vec::new();
            for p in [&out.luma, &out.cb, &out.cr] {
                for y in 0..p.height {
                    for &v in &p.samples[y * p.stride..y * p.stride + p.width] {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let cvs = self.cvs_idx.saturating_sub(1);
            let _ = std::fs::write(format!("{dir}/prefilter_cvs{cvs}_poc{poc}.yuv"), raw);
        }
        if crate::dbg_env::var_os("H266_DBG_NO_LF").is_none() {
            walker.apply_in_loop_filters_with_alf(&mut out, &binding)?;
        }

        let motion = walker.motion_field_for_temporal();
        if crate::dbg_env::var_os("H266_DBG_TB").is_some() {
            let inter = motion
                .field
                .iter()
                .filter(|f| f.available && f.mode_inter)
                .count();
            let avail = motion.field.iter().filter(|f| f.available).count();
            eprintln!(
                "MF export dbg: poc={poc} cells={} available={avail} inter={inter}",
                motion.field.len()
            );
        }
        if let Ok(spec) = crate::dbg_env::var("H266_DBG_MFCELL") {
            if let Some((xs, ys)) = spec.split_once(',') {
                if let (Ok(x), Ok(y)) = (xs.parse::<i32>(), ys.parse::<i32>()) {
                    eprintln!(
                        "MFCELL poc={poc} ({x},{y}) {:?} ref_pocs={:?}",
                        motion.get_at_luma(x, y),
                        motion.ref_pocs_at_luma(x, y)
                    );
                }
            }
        }
        drop(walker);

        // §8.3.3-style retention: keep only pictures the just-decoded
        // picture's RPL union still names (the spec marks everything
        // else "unused for reference" when the lists are built).
        self.dpb.retain(|d| {
            d.layer != pic.layer
                || union_refs.iter().any(|&(p, lsb_only)| {
                    if lsb_only {
                        d.poc & (max_poc_lsb - 1) == p & (max_poc_lsb - 1)
                    } else {
                        d.poc == p
                    }
                })
        });

        // Store the current picture for future reference.
        self.dpb.push(DpbEntry {
            layer: pic.layer,
            poc,
            frame: std::sync::Arc::new(out.clone()),
            motion: Some(std::sync::Arc::new(motion)),
            geometry: ref_geometry(&pps),
        });

        // prevTid0Pic (§8.3.1).
        if pic.temporal_id == 0
            && !matches!(pic.nal_type, NalUnitType::RaslNut | NalUnitType::RadlNut)
        {
            let lsb = ph.ph_pic_order_cnt_lsb;
            let msb = poc - lsb as i32;
            self.layers.entry(pic.layer).or_default().prev_tid0 = Some((lsb, msb));
        }

        // Conformance crop (§7.4.3.5: the PPS window applies when
        // present; a PPS at the SPS max size inherits the SPS window).
        let (sub_w, sub_h) = match sps.sps_chroma_format_idc {
            1 => (2usize, 2usize),
            2 => (2, 1),
            _ => (1, 1),
        };
        let win = pps
            .conformance_window
            .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
            .or_else(|| {
                sps.conformance_window
                    .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
            });
        let (left, top, right, bottom) = win
            .map(|(l, t, r, b)| {
                (
                    l as usize * sub_w,
                    t as usize * sub_h,
                    r as usize * sub_w,
                    b as usize * sub_h,
                )
            })
            .unwrap_or((0, 0, 0, 0));
        let crop_w = w - left - right;
        let crop_h = h - top - bottom;

        // Decoded picture hash (Rec. ITU-T H.274 §8.8) over the whole
        // decoded picture, before the conformance crop.
        let hash_status = if self.verify_picture_hash {
            sei.iter().find_map(|m| match m {
                SeiPayload::DecodedPictureHash(msg) => crate::picture_hash::verify(
                    msg,
                    &out,
                    w,
                    h,
                    sps.sps_chroma_format_idc,
                    sps.bit_depth_y(),
                ),
                _ => None,
            })
        } else {
            None
        };

        sink(DecodedPicture {
            cvs_idx: self.cvs_idx.saturating_sub(1),
            poc,
            layer_id: pic.layer,
            output_flag: ph.ph_pic_output_flag && output_layer,
            frame: out,
            crop: (left, top, crop_w, crop_h),
            chroma_format_idc: sps.sps_chroma_format_idc,
            bit_depth: sps.bit_depth_y(),
            output_info,
            sei,
            hash_status,
        });
        Ok(())
    }
}

/// A copy of a cached error (the error type does not clone).
fn replay_error(e: &Error) -> Error {
    match e {
        Error::InvalidData(m) => Error::InvalidData(m.clone()),
        Error::Unsupported(m) => Error::Unsupported(m.clone()),
        Error::ResourceExhausted(m) => Error::ResourceExhausted(m.clone()),
        other => Error::invalid(other.to_string()),
    }
}

/// §7.4.3.5 cross-checks of a PPS against the SPS it activates — the
/// relations the picture decode relies on (picture size inside the SPS
/// maximum and on the minimum-coding-block grid, conformance window
/// inside the picture, wraparound offset inside its range). The PPS
/// parser cannot check these on its own: it does not see the SPS.
fn check_pps_against_sps(sps: &SeqParameterSet, pps: &PicParameterSet) -> Result<()> {
    let (w, h) = (
        pps.pps_pic_width_in_luma_samples,
        pps.pps_pic_height_in_luma_samples,
    );
    let min_cb_log2 = sps
        .partition_constraints
        .log2_min_luma_coding_block_size_minus2
        + 2;
    let unit = 8u32.max(1 << min_cb_log2);
    if w > sps.sps_pic_width_max_in_luma_samples
        || h > sps.sps_pic_height_max_in_luma_samples
        || w % unit != 0
        || h % unit != 0
    {
        return Err(Error::invalid(format!(
            "h266 stream: PPS picture size {w}x{h} does not fit the SPS ({}x{} maximum, {unit}-sample grid)",
            sps.sps_pic_width_max_in_luma_samples, sps.sps_pic_height_max_in_luma_samples
        )));
    }
    if !sps.sps_res_change_in_clvs_allowed_flag
        && (w != sps.sps_pic_width_max_in_luma_samples
            || h != sps.sps_pic_height_max_in_luma_samples)
    {
        return Err(Error::invalid(
            "h266 stream: PPS picture size differs from the SPS maximum without resolution change",
        ));
    }
    let win = pps
        .conformance_window
        .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
        .or_else(|| {
            sps.conformance_window
                .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
        });
    if let Some((left, top, right, bottom)) = win {
        let (sub_w, sub_h): (u64, u64) = match sps.sps_chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        if sub_w * (u64::from(left) + u64::from(right)) >= u64::from(w)
            || sub_h * (u64::from(top) + u64::from(bottom)) >= u64::from(h)
        {
            return Err(Error::invalid(
                "h266 stream: conformance window exceeds the picture",
            ));
        }
    }
    if pps.pps_ref_wraparound_enabled_flag {
        // §7.4.3.5: pps_pic_width_minus_wraparound_offset <=
        // ( width / MinCbSizeY ) − ( CtbSizeY / MinCbSizeY ) − 2.
        let ctb_log2 = u32::from(sps.sps_log2_ctu_size_minus5) + 5;
        let cap = i64::from(w >> min_cb_log2) - i64::from(1u32 << (ctb_log2 - min_cb_log2)) - 2;
        if i64::from(pps.pps_pic_width_minus_wraparound_offset) > cap {
            return Err(Error::invalid(format!(
                "h266 stream: pps_pic_width_minus_wraparound_offset out of range ({})",
                pps.pps_pic_width_minus_wraparound_offset
            )));
        }
    }
    Ok(())
}
