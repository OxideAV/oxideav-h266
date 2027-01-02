# Changelog

All notable changes to this crate are recorded here.

## [Unreleased]

## [0.0.17](https://github.com/OxideAV/oxideav-h266/compare/v0.0.16...v0.0.17) - 2027-01-01

### Added

- stream raw VVC Annex B input and write VVC from raw or length-prefixed packets
- decode 12- and 16-bit VVC range extensions and expose layer selection
- decode VVC inter-layer references and select output layer sets
- resample VVC references and isolate independent video layers
- decode VVC adaptive colour transform and 32-sample transform tiles

### Other

- reuse one VVC inverse transform buffer and vectorize across samples
- derive both VVC joint chroma residuals with one inverse transform

## [0.0.16](https://github.com/OxideAV/oxideav-h266/compare/v0.0.15...v0.0.16) - 2027-01-01

### Fixed

- retain VVC long-term reference markings for temporal and bidirectional prediction

### Other

- check 86 JVET streams through the decoder and registry with exact tool diagnostics
- use a reproducible scalar VVC decoder for external pixel checks

## [0.0.15](https://github.com/OxideAV/oxideav-h266/compare/v0.0.14...v0.0.15) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.0.14](https://github.com/OxideAV/oxideav-h266/compare/v0.0.13...v0.0.14) - 2026-12-25

### Other

- Document the partition layout limits and the per-pair layout cache
- Test and bench slice-header cost over partition layouts
- Bound partition layouts by the picture and derive them once per SPS + PPS

### Fixed

- Picture partitioning layouts are checked against the standard's own
  limits, and a slice header no longer pays for the layout of the whole
  picture (OxideAV/oxideav-h266#13).
  - SPS: the subpictures must partition the picture (§6.3.1) — at most
    as many as the picture has CTUs, each inside it, no two
    overlapping, no CTU left out; with `sps_subpic_same_size_flag` the
    size must divide the picture and the count must match the grid
    (§7.4.3.4). `sps_num_subpics_minus1` is also held to
    `MaxSlicesPerAu − 1` of the level the SPS states (Table A.2; level
    15.5 and an SPS without a level have no such limit).
  - PPS: at most one rectangular slice per CTU row of a tile, and the
    slices must cover the picture exactly once — a slice list that
    revisits tiles is refused as soon as the covered CTUs pass the
    picture size. `pps_num_slices_in_pic_minus1` is held to the level's
    `MaxSlicesPerAu − 1` when the PPS is activated against its SPS.
  - The fixed caps of 4096 subpictures and 2048 slices are gone: a
    large picture may carry as many as its CTUs (and its level) allow.
    A 4096x4096 picture with 16384 one-CTU slices parses; before, a PPS
    with more than 2048 slices was refused.
  - The stream decoder derives the §6.5.1 layout (tile grid, CTB lists
    of the slices, slice ↔ subpicture tables) once per SPS + PPS pair
    and keeps it until one of them is replaced; slice headers and the
    CTU walk of every slice share it. The PPS is checked against its
    SPS before the derivation, and a refused pair keeps its error, so
    further slices referring to it cost a table lookup. A parameter set
    that arrives again unchanged (as at every random access point)
    leaves the layouts in place.
  - `SubpicIdxForSlice` / `NumSlicesInSubpic` (eq. 23) come from a CTB
    → subpicture map (one lookup per slice instead of a comparison
    with every subpicture); `sh_subpic_id` and `sh_slice_address`
    resolve through sorted / grouped tables instead of scans.
  - Measured (release, one thread, Apple M5 Max under other load): the reported
    stream (64x32 picture, 4096 subpictures, 2048 slices) took 11.4 ms
    per slice NAL and is now refused at its SPS; on a conforming
    45x45-CTU picture with 2025 slices a slice NAL went from 105 µs to
    0.2 µs, and stays at 0.2 µs with 16384 slices. The stream decoder
    allocates 1.7 kB per slice NAL whatever the layout size. Whole
    decodes of the staged multi-slice streams (`SLICES_A_3`,
    `SUBPIC_C_1`, `TILE_A_2`) are unchanged within the noise of the
    measurement: their layouts were small next to the slice data.

### Added

- `slice_header::parse_slice_header_stateful_with_scan` parses a slice
  header against a layout the caller derived once;
  `parse_slice_header_stateful` keeps deriving it per call.
- `benches/throughput.rs` mode `layout`: slice-header cost over
  hand-written partitioning layouts.

## [0.0.13](https://github.com/OxideAV/oxideav-h266/compare/v0.0.12...v0.0.13) - 2026-12-13

### Other

- Repair rustdoc links and mark literal notation as code
- separate h266 usage from engineering notes

## [0.0.12](https://github.com/OxideAV/oxideav-h266/compare/v0.0.11...v0.0.12) - 2026-11-21

### Other

- parse only this decoder's own option keys
- r490 README / CHANGELOG — P pictures with the loop filter decision, temporal motion vector prediction, IDR QP offset; tool-by-tool rate table
- r490 video encoder — IDR pictures two QP steps finer than the P pictures
- r490 P pictures — temporal motion vector prediction
- r490 fuzz crash — PPS slice width / height in tiles and explicit slice heights range-checked as read
- r490 CI repair — duplicated allow attribute on add_inter_residual_plane
- r490 P pictures — adaptive loop filter decision (fixed filter sets per luma CTB)
- r490 README / CHANGELOG — decoder conformance table, decode profile and throughput (1.67x corpus CPU, 1080p 14.7 to 25.1 fps), worker budget
- r490 scaled references are refused, not read unscaled
- r490 worker budget — deblocking and SAO filter the colour components side by side
- r490 BDOF and ALF classification share their overlapping windows
- r490 motion compensation over clamped reference rectangles — block-form 8-tap / 4-tap passes, DMVR bilinear rows, affine sub-blocks
- r490 README / CHANGELOG — video encoder section, options, rate against all-intra, encode speed
- r490 P pictures — widened zero bin in the inter quantiser, forward DCT from cached kernels, final skip CUs
- r490 registry encoder options keyint / effort / scene_cut, video bench mode, multi-picture fuzz encodes
- r490 video encoder — IDR + P pictures in one conforming stream
- r490 encoder headers for inter pictures — SPS profile / DPB parameters, P picture header, P slice header
- r490 vvcC record — the SPS profile_tier_level() presence bit is bit 15
- r487 test wording — the black-box leg names no decoder
- r487 encoder — chroma-mode bins priced from running context states; B-vs-P test on exact references
- r487 worker budget — the adaptive loop filter runs its CTB rows on the ExecutionContext thread budget (identical output, 13 – 20 % wall on 1080p)
- r487 decode throughput 3.3x, peak memory −42 % — shared reference pictures, per-sub-block ALF, cached triage switches, hoisted reference clamps, flattened transform kernels
- r487 chroma mode decision in the encoder — cross-component linear-model modes + explicit chroma modes (−16.4 % bytes, +1.06 dB chroma on luma-correlated content)
- r487 VUI + SEI (H.274) — colour description on the stream parameters, typed SEI payloads, decoded picture hash as a conformance oracle (1777/1777 pictures on 56/56 streams)
- r487 fuzz crashes — SPS / PPS / PH range checks before the decode (24 artifacts, six panic sites)
- API hygiene: non_exhaustive encoder/stream records, hide syntax-structure modules

### Added

- r490 — P pictures: **adaptive loop filter decision** (`VideoEncoderConfig::with_alf`, efforts 1 – 4; `InterStats::alf_ctbs`): the access unit is decoded once unfiltered, every luma CTB elects one of the 16 fixed filter sets or none against that picture, and the slice is emitted again with `sh_alf_enabled_flag` + the per-CTU ALF syntax (no APS). At equal luma PSNR against all-intra coding: `RAP_B_1` −50.0 % → −52.9 %, `8b420_A_2` −71.6 % → −72.6 %.
- r490 — P pictures: **temporal motion vector prediction** (`sps_temporal_mvp_enabled_flag` / `ph_temporal_mvp_enabled_flag` on the inter configuration): the collocated candidate of §8.5.2.11 joins the merge list and the motion vector predictor list through the decoder's derivations, read from the motion field the decoder stored with the previous picture (`StreamDecoder::newest_picture_motion`). −52.9 % → −53.8 %, −72.6 % → −72.9 %.
- r490 — video encoder: `VideoEncoderConfig::idr_qp_offset` (default −2, `keyint > 1` only) codes the IDR pictures finer than the P pictures. −53.8 % → −53.9 %, −72.9 % → −73.5 %.
- r490 — **video encoder: P pictures** (`video_encoder::VideoEncoder` / `VideoEncoderConfig`, registry options `keyint`, `effort`, `scene_cut`; `keyint` defaults to 1, so the registry encoder's stills behaviour is unchanged). An `I P P P …` low-delay sequence in one conforming Annex B / `vvcC` stream: the SPS states `profile_tier_level()` and `dpb_parameters()` when the sequence carries inter pictures (`EncoderConfig::inter_pictures`), the P picture's PH / slice header carry `ph_inter_slice_allowed_flag`, the POC and a one-entry `ref_pic_lists()`. P coding: a quad tree from the 128x128 CTB to 8x8 decided by `SSE + λ · bits`; skip, merge + residual and explicit-vector CUs (`cu_skip_flag`, `general_merge_flag`, `merge_idx`, `mvd_coding()`, `mvp_l0_flag`, `cu_coded_flag`, the inter `transform_unit()`); merge and motion-vector-predictor lists from the decoder's own §8.5.2 derivations on an encoder-side motion field + history table; a seeded step-halving integer motion search refined to half / quarter sample; an effort ladder 0..=4 (default 2); IDR on `keyint` and on scene changes. The reference of the next picture is the access unit decoded by this crate's decoder, so encoder and decoder predict from the same samples by construction. Every chroma format at 8 and 10 bits, any size. `tests/r490_inter_encoder.rs` (own decoder from scratch == encoder references, PSNR floors, black-box decoder agreement, rate against all-intra), `tests/registry_encoder.rs` (`keyint` through the registry in both framings).
- r490 — P pictures: the inter residual quantiser rounds at a quarter step (12 – 16 % fewer bytes at equal luma PSNR); measured against all-intra coding at equal luma PSNR the P coding needs 50.0 % (416x240) / 71.6 % (832x480) fewer bytes on pictures decoded from two staged conformance streams; 13.8 / 6.0 / 1.26 P pictures per second at 416x240 / 832x480 / 1920x1080, default effort, one thread.
- r490 — `benches/throughput.rs -- video`: P-picture encode speed on pictures decoded from the staged conformance streams.
- r490 — fuzz target `encode_roundtrip` also drives 2..=4-picture IDR + P encodes through the registry decoder.

### Fixed

- decoder: option keys this decoder does not define (a container's track records such as the MP4 edit-list entries, or the producing encoder's options) no longer fail the decoder factory; only its own keys are parsed, and a malformed value of one of them is still an error. Such streams could not be opened through the registry at all.

- r490 — PPS: `pps_slice_width_in_tiles_minus1`, `pps_slice_height_in_tiles_minus1` and `pps_exp_slice_height_in_ctus_minus1` are held to their §7.4.3.5 ranges as they are read; a value near 2^32 overflowed the slice-rectangle sum (a panic in overflow-checked builds, found by the `parse_annexb` fuzz target; the input is replayed by `tests/fuzz_regressions.rs`).
- r490 — `vvcc`: the record builder looked for `sps_ptl_dpb_hrd_params_present_flag` one bit too far (the first bit of `general_profile_idc`) when it extracted the general constraint bytes, so `VvcDecoderConfigurationRecord::from_annex_b` refused every SPS that carries a `profile_tier_level()` with a profile below 64 (every Main 10 stream). Found by the video encoder's SPS, which is the first of this encoder to carry one.

### Changed

- r490 — **decode throughput**, bit-identical (the 56 conformance streams keep their output identities, per-plane MD5s and in-stream picture hashes): the corpus decodes in 38.4 CPU s instead of 64.2 (27.7 → 46.3 pictures per CPU second, old and new binaries run alternately on the same machine); 1080p single-thread 14.7 → 25.1 fps (`8b420_B_2`), 12.2 → 23.7 fps (`DMVR_A_3`). Motion compensation fetches one clamped reference rectangle per prediction and filters row slices (luma, chroma, the DMVR-bounded variants, affine sub-blocks); the DMVR bilinear arrays and SADs run over rows; BDOF derives its gradients and correlation summands once per block; the ALF classification shares its 2x2 Laplacian cells between the overlapping windows. Each rewrite is unit-tested against the per-sample / per-window form.
- r490 — **worker budget**: with two or more granted workers deblocking and SAO filter the three colour components side by side (serial by default, identical output; `tests/r490_worker_budget.rs`); 1080p at 8 workers 16.8 → 29.1 fps (`8b420_B_2`), 16.9 → 27.8 fps (`LMCS_B_2`).
- r490 — a reference picture coded at another size or under another scaling window (reference picture resampling) is refused with a typed `Unsupported` at reference list construction; it used to be read at unscaled positions.
- r490 — README: per-stream decoder conformance table (56 pass / 0 fail / 0 unsupported) and the list of tools the staged set does not reach.
- r490 — the forward DCT-II multiplies by one cached kernel per size (identical coefficients, pinned against the per-entry sums); stills encode is faster for it (416x240 IDR at QP 32: 1.26 s → 0.62 s).
- r487 — **decode throughput and memory**, bit-identical (the 56 conformance streams keep their per-plane MD5s and match their in-stream picture hashes): the corpus decodes in 86.1 CPU s instead of 283.3 (1777 pictures; 6.3 → 20.6 pictures per CPU second, one worker) at 283 MiB peak instead of 515 MiB. Reference list entries share the decoded picture and its motion field (`inter::ReferencePicture::frame` / `motion_field` are `Arc`s — construction sites wrap with `Arc::new`); the ALF resolves filter and padding rule per 4x4 sub-block and reads interior taps directly (luma four samples at a time, chroma, classification, CC-ALF); the `H266_DBG_*` / `H266_DUMP_*` / `H266_ENC_*` triage switches are consulted through one cached gate (sampled once per process — set them before the first picture); reference fetches load the wraparound / subpicture clamp state once per sample and read in-picture tap runs as slices; DMVR bilinear arrays precompute their clamped rows / columns; the inverse transform multiplies through flattened per-(type, size) kernels without per-line allocation; CCLM borrows the luma plane instead of copying it per transform block; SAO queries the region map on the CTB ring only. The stills encoder inherits the transform / switch work (four-picture bench 12.7 → 8.5 CPU s with the chroma decision on).

### Added

- r487 — **worker budget**: the registry decoder honours `Decoder::set_execution_context` (`StreamDecoder::set_threads`, `CtuWalker::set_loop_filter_workers`): the adaptive loop filter runs its CTB rows on up to that many scoped threads, each owning its sample rows of the three planes (`alf::apply_alf_regions_with_workers`). Output is identical for every budget; 1080p streams decode 13 – 20 % faster in wall time with 8 workers at unchanged CPU time (the rest of a picture stays serial).
- r487 — `benches/throughput.rs` (`cargo bench --bench throughput -- decode [filter] | encode`): corpus decode and synthetic stills encode timing with an output identity per stream; `H266_BENCH_THREADS` / `H266_BENCH_REPS`.
- r487 — **chroma mode decision in the encoder** (`EncoderConfig::intra_cclm` / `intra_chroma_modes`, registry `cclm` / `chroma_modes`, both default on; `EncodeStats::cclm_cus` / `explicit_chroma_cus`): every lossy CU ranks the direct mode, the four explicit `intra_chroma_pred_mode` values and the three §8.4.5.2.14 cross-component linear-model modes (LT / L / T) on both chroma planes by Hadamard SATD + mode bins; `sps_cclm_enabled_flag`, `cclm_mode_flag`, `cclm_mode_idx` and the Table 130 explicit-mode bins go on the wire. The linear-model prediction is the decoder's own (`cclm::predict_cclm` with the §6.4.4 neighbour probes against the encoder's availability mask and tile / WPP region). 256x192 luma-correlated chroma, direct only → decision on, nine cells (4:2:0 / 4:2:2 / 4:4:4 x QP 22 / 32 / 37): 100669 → 84226 B (−16.3 %) at +1.08 dB mean chroma PSNR (the chroma-mode bins are priced from running context states, which the CU-size and MTT decisions share); byte-exact through this crate's decoder and a black-box decoder in every chroma format at 8 and 10 bits (`tests/r487_chroma_tools.rs`).
- r487 — **VUI** (`vui`): Rec. ITU-T H.274 §7 `vui_parameters()` inside the H.266 §7.3.2.21 `vui_payload()` — source scan flags, non-packed / non-projected constraints, sample aspect ratio (idc or explicit), overscan, colour description, chroma sample location; reserved extension data + stop bit skipped as §7.4.3.21 requires. `SeqParameterSet::vui` holds the parsed structure (a payload that breaks its own syntax leaves it `None`; the pictures still decode), `sps_vui_payload_size_minus1` is held to `0..=1023`. `VuiParameters::write_payload` is the writer; `EncoderConfig::with_vui` puts it in the SPS.
- r487 — **typed SEI payloads** (`sei_payload::parse_sei_payload` → `SeiPayload`): decoded picture hash, mastering display colour volume, content light level, alternative transfer characteristics, ambient viewing environment, content colour volume, frame-field information, sample aspect ratio information, display orientation, parameter sets inclusion indication, dependent RAP indication, user data (registered / unregistered, capped at 1 MiB), filler; `write_sei_message` + per-message `write_payload` for the hash and HDR messages. `stream::StreamDecoder` attaches each access unit's prefix and suffix messages to the picture (`DecodedPicture::sei`, at most 64) and never fails on a malformed one.
- r487 — **decoded picture hash** (`picture_hash`): MD5, CRC (H.274 eq. 35) and checksum (eq. 36) per colour component; `StreamDecoder::set_verify_picture_hash` → `DecodedPicture::hash_status`; registry decoder option `verify_picture_hash` (a mismatch is `InvalidData` from `send_packet`, the picture is still output) and `H266Decoder::picture_hash_stats`. As a conformance oracle over the staged JVET streams: 56 / 56 streams carry an MD5 on every picture, 1777 / 1777 pictures match (`tests/r487_picture_hash.rs`). The encoder writes the message on request (`EncoderConfig::with_picture_hash`, registry option `picture_hash=none|md5|crc|checksum`).
- r487 — **stream parameters on the registry decoder**: `Decoder::output_params` (cropped size, pixel format, frame rate, the VUI colour description as `ColorSignal` with the alternative-transfer-characteristics override), `output_params_generation` and the in-band `Frame::StreamParams` event on a change between coded video sequences; `H266Decoder::stream_info` (`stream::OutputInfo`: VUI, `sps_field_seq_flag`, mastering display, content light level, preferred transfer characteristics); `DecodedPicture::output_info`. `decoder::H266DecoderOptions` is registered as the decoder option schema.
- r487 — registry encoder: `CodecParameters::color_signal` is written as the SPS VUI colour description and repeated in `output_params()` (matrix coefficients 0 / 16 / 17 outside 4:4:4 become 2).
- r487 — fuzz target `vui_sei` (VUI payload and SEI payload parsers with their write → parse identities); `parse_annexb` now drives the typed SEI parser too.

### Fixed

- r487 — `tests/round60_bslice_basic.rs`: the B-vs-P comparison runs on exact reference pictures (what the stills encoder reproduced for those stripes before the chroma mode decision changed its CU sizes); with a lossy reference the B scaffold's `SSE + λ · bits` choice need not reach the P-slice PSNR, and the test went red on the chroma-decision commit.
- r487 — **the scheduled Fuzz workflow's crashes** (red on every run since the harness landed; 24 artifacts, six panic sites, all library defects reached through `registry_decode` / `parse_annexb` on parameter sets whose values lie outside the ranges §7.4.3.4 / §7.4.3.5 / §7.4.3.8 state): the SPS parser now enforces the partition-constraint ranges (`sps_log2_min_luma_coding_block_size_minus2`, the min-QT / MTT-depth / max-BT / max-TT differences of all three slice classes — the coding-tree walk shifts by them), the chroma QP mapping-table pivots (`qpInVal` / `qpOutVal` inside `−QpBdOffset..=63` — the table build indexes with them), `sps_six_minus_max_num_merge_cand <= 5` (the GPM gate subtracted it from 6 unchecked), `sps_log2_transform_skip_max_size_minus2 <= 3` (a larger transform-skip block reached the 4x4-sub-block scan with a size it has no order for), the subblock / GPM / IBC merge-candidate counts, `sps_log2_parallel_merge_level_minus2`, `sps_min_qp_prime_ts`, the LADF offsets and thresholds, the virtual-boundary positions, the picture size on the `Max( 8, MinCbSizeY )` grid and the conformance window inside the picture; the stream decoder cross-checks every PPS against the SPS it activates before a picture decodes (size inside the SPS maximum and on the grid, equal to it without `sps_res_change_in_clvs_allowed_flag`, conformance window inside the picture — the output crop subtracted it unchecked —, `pps_pic_width_minus_wraparound_offset` inside its range) and validates the picture-level partition constraints after a PH override. `sps::PartitionConstraints::validate` and `sps::ChromaQpTable::validate` are the two new checks; `tests/fuzz_regressions.rs` replays all 24 artifacts (`tests/data/fuzz_regressions/`).

### Changed

- API hygiene: `encoder::EncoderConfig`, `encoder::EmittedNalKind`, `stream::DecodedPicture` and `sps::ToolFlags` are now `#[non_exhaustive]` (build `EncoderConfig` with `EncoderConfig::new` and assign fields; `ToolFlags` with `ToolFlags::default()`).
- API hygiene: the syntax-structure and decode-tool modules `aps`, `aud`, `bitreader`, `buffering_period`, `constrained_rasl_encoding_indication`, `dci`, `decoding_unit_info`, `encoder_inter`, `end_of_bitstream`, `end_of_seq`, `filler_data`, `hrd`, `lmcs`, `opi`, `palette`, `picture_header`, `picture_timing`, `pps`, `ptl`, `rbsp_trailing`, `ref_pic_list`, `scaling_list`, `sei_manifest`, `sei_message`, `sei_prefix_indication`, `sei_rbsp`, `slice_header`, `subpic_level_info` and `vps` are now `#[doc(hidden)]`, as are `encoder::BitWriter` and `encoder::AlfPhChain`. They stay `pub` for tests and fuzzing. The documented surface is the registry, `decoder`, `stream`, `encoder`, `encoder_pipeline`, `h266_encoder`, `reconstruct`, `vvcc`, `nal` and `sps`.
- `sps::SeqParameterSet` stays exhaustive because the integration tests build it directly as a fixture. `nal::NalUnitType` and `nal::NalHeader` stay exhaustive because the 2-byte NAL header fixes them.

## [0.0.11](https://github.com/OxideAV/oxideav-h266/compare/v0.0.10...v0.0.11) - 2026-10-23

### Other

- edition 2024, MSRV 1.95
- r477 lossless BDPCM in the encoder, README framework / tool sections, EncodeStats bdpcm_cus
- r477 intra sub-partitions in the encoder (opt-in) — ISP splits in the per-TB RD decision, the §7.3.11.9 transform tree with CBF inference, partition edges in the deblocker
- r477 matrix-based intra prediction in the encoder — MIP candidates in the per-TB RD decision, intra_mip_flag / transposed / mode syntax, MipChromaDirect 4:4:4 chroma, EncodeStats
- r477 cargo-fuzz sub-crate (parse_annexb / registry_decode / encode_roundtrip) + daily Fuzz workflow; eight hostile-input fixes it found
- r477 registry encoder — declared 8/10-bit 4:0:0/4:2:0/4:2:2/4:4:4 layouts, quality→QP (100 = lossless), format=annexb|vvcc with the vvcC record as extradata
- r477 registry decoder — streaming Annex B / vvcC packets, POC output order, labels, limits; 56/56 JVET streams through the registry

### Changed

- edition 2024, MSRV 1.95

### Added

- r477 — **cargo-fuzz sub-crate** (`fuzz/`, the fleet's daily `Fuzz` workflow): `parse_annexb` (Annex B walk through every header / SEI parser and the stateful picture-header / slice-header parses), `registry_decode` (a `vvcC` record + packet through `decoder::make_decoder` — the whole decode under a 512 × 512 limit, plus a `reset` + re-feed), `encode_roundtrip` (fuzz-shaped pictures and tool sets through the stills encoder, then the registry decoder in both framings must reproduce the encoder's reconstruction). Seeds under `fuzz/corpus/*/seed-*`.
- r477 — **the registry decoder is real**: `decoder::H266Decoder` (`decoder::make_decoder`, what `register` installs) is a streaming `oxideav_core::Decoder` over `stream::StreamDecoder` — Annex B packets or ISO/IEC 14496-15 §4.2.3 length-prefixed samples (the prefix size from a `vvcC` record in `CodecParameters::extradata`, whose parameter-set arrays are pushed before the first sample; without a record every packet is sniffed), access-unit assembly (a packet holds one or more access units; the picture a packet ends with is decoded at the end of the packet), output in `PicOrderCntVal` order under the §C.5.2.2 bumping bounds of the SPS `dpb_parameters()` (`dpb_max_num_reorder_pics`, `MaxLatencyPictures`, CLVS boundaries, `flush`), packet `pts` carried to the picture it completes else a POC-derived presentation clock in `num_units_in_tick / time_scale` ticks (`H266Decoder::output_time_base` / `output_frame_rate`), truthful labels (`Gray8` … `Yuv444P16Le` for 4:0:0 / 4:2:0 / 4:2:2 / 4:4:4 at 8 / 10 / 12 / 16 bits, a typed `Unsupported` for any other depth before a picture decodes, `Decoder::output_pixel_format` from the record or the first SPS), `CodecParameters::limits` and the 16384 × 16384 ceiling checked against every SPS / PPS before any plane is allocated, `reset` for seeks. `tests/registry_decoder.rs` runs **every staged JVET conformance stream through the registry** one packet per access unit (and a sample as whole-stream packets): 56 / 56 match the `.opl` plane MD5s row for row in output order.
- r477 — `vvcc`: ISO/IEC 14496-15 §11.2.4 `VvcDecoderConfigurationRecord` builder (`from_annex_b` — DCI / OPI / VPS / SPS / PPS / prefix APS arrays, the `VvcPTLRecord` from the SPS's or the VPS's `profile_tier_level()` with the raw `general_constraints_info()` bytes), parser, serialiser and `annex_b_to_length_prefixed` sample re-framing.
- r477 — `stream::StreamDecoder` gains the push face the framework decoder is built on: `push_nal` / `finish_picture` / `end_of_sequence` / `reset_pictures`, `set_max_pixels` (SPS / PPS area refused with `ResourceExhausted` before allocation), `last_output_info` (`stream::OutputInfo`: DPB bumping bounds + timing of the active SPS), `sps` / `any_sps`. `decode_annex_b` is unchanged in behaviour. `decoder::split_access_units` splits an Annex B stream at the §7.4.2.4.3 boundaries.
- r477 — the registry descriptor declares `lossless` (the encoder's transform-skip path) next to `lossy`.
- r477 — **matrix-based intra prediction in the encoder** (`EncoderConfig::intra_mip`, registry `mip`, default on): every luma TB's decision ranks the §8.4.5.2.2 matrix candidates (all modes of the TB's size class, plain and transposed, predicted with the decoder's own `mip::predict_mip` from the eq. 263 – 266 reference rows) next to the 67 angular modes by Hadamard SATD plus rate, the best matrix candidate always joins the RD stage, and a MIP CU codes `intra_mip_flag` (§9.3.4.2.2 ctxInc from the left / above `IntraMipFlag`, tracked in the prepare masks and the emit-time CU map), `intra_mip_transposed_flag` and `intra_mip_mode` (TB, `cMax` = modes − 1) in place of the MPM cascade; its chroma follows §8.4.3 (DM reads PLANAR; a 4:4:4 single-tree CU predicts its chroma planes with the luma matrix — `MipChromaDirectFlag`); neighbours read PLANAR from it in `candModeList`; the SPS signals `sps_mip_enabled_flag`. `encoder_pipeline::EncodeStats` / `encode_idr_with_stats_cfg` report the per-picture tool counts. Measured (256x256, 8-bit 4:2:0, QP 22 / 27 / 32 / 37): a pseudo-random textured picture 40068 → 39506, 30749 → 30596, 23108 → 22907, 16169 → 15975 bytes (−0.5 … −1.4 %) at +0.01 … +0.04 dB with 26 – 28 % of the CUs matrix-predicted; a smooth structured picture within ±0.3 % at equal PSNR. `tests/r477_intra_tools.rs`: MIP elected in every chroma format at 8 / 10 bits, byte-exact through this crate's decoder and a black-box decoder (the 4:4:4 chroma-direct arm included), across QPs, with the MTT pickers, odd geometry, dependent quantisation and sign hiding; the eight cells together are smaller with MIP than without at no PSNR loss. `examples/encode_probe` takes `MIP=0` / `ISP=0` / `BDPCM=0`.
- r477 — **intra sub-partitions in the encoder** (`EncoderConfig::intra_isp`, registry `isp`; **opt-in**): the per-TB decision codes the best-ranked angular mode under each §8.4.5.1 split with 4-sample-or-wider partitions (horizontal / vertical, 2 or 4 partitions), each partition predicted from the ones reconstructed before it (the decoder's `predict_intra` with the eq. 315 / 316 reference extension on the CU dims), coded as its own transform block through the §7.3.11.9 / §7.3.11.10 tree (`intra_subpartitions_mode_flag` / `_split_flag` before the MPM cascade, Table 132's ISP-dependent `intra_luma_not_planar_flag` ctxInc, `tu_y_coded_flag` with the `2 + prev_tu_cbf_y` ctxInc and the last-partition inference — an all-zero split is never elected — chroma CBFs and residuals closing the last TU, `cu_qp_delta` on the first TU with coded levels), the partition boundaries entering the §8.8.3.3 deblocking as transform edges, and the SPS signalling `sps_isp_enabled_flag`. Byte-exact through this crate's decoder and a black-box decoder in every chroma format at 8 / 10 bits, next to MIP, the MTT pickers, dependent quantisation / sign hiding and odd geometry. **Why opt-in**: the pre-filter `SSE + λ · bits` measure does not see the bS = 2 deblocking of the new partition edges; measured on a 256x256 pseudo-random textured picture ISP cost +0.2 … +0.7 % bytes at −0.03 … −0.04 dB (QP 22 / 32 / 37) and on a smooth picture traded −3.8 % bytes for −0.32 dB at QP 37, while the eight 128x96 textured cells of `tests/r477_intra_tools.rs` came out −0.3 % at +0.02 dB — a decision that prices the deblocking is the follow-up.
- r477 — **BDPCM in the lossless encoder** (`EncoderConfig::intra_bdpcm`, registry `bdpcm`, default on; lossless path): next to the 67 plain modes, the per-TB decision codes the horizontal / vertical DPCM of the ANGULAR18 / ANGULAR50 residual (predicted with the §8.4.5.2 BDPCM switches — no PDPC) and keeps it when its eq. 1153 / 1154 difference magnitudes undercut the best plain residual; a BDPCM CU codes `intra_bdpcm_luma_flag` / `_dir_flag` in place of the cascade, `tu_y_coded_flag` at Table 127 ctxInc 1, no `transform_skip_flag`, its levels through the BDPCM arms of `residual_ts_coding()`, and `intra_bdpcm_chroma_flag = 0` before the DM bin on every chroma TB within MaxTsSize; neighbours read ANGULAR18 / ANGULAR50; the SPS signals `sps_bdpcm_enabled_flag` with transform skip. Measured (lossless): gradient cells in every chroma format at 8 / 10 bits 51499 → 36937 bytes (−28 %), a 256x256 pseudo-random textured picture 110341 → 99151 (−10 %), a smooth picture −0.2 %; always bit-exact through this crate's decoder and a black-box decoder (`tests/r477_intra_tools.rs`).
- r477 — README: framework (registry) section — decoder framing / output order / timestamps / labels / limits, the encoder's declared layouts and option table, the intra-tool table with the measurements, registry usage snippets.
- r477 — **registry encoder**: `h266_encoder::H266CodecEncoder` (`h266_encoder::make_encoder`, installed by `register` with the typed option schema `h266_encoder::H266EncoderOptions`) drives the stills encoder through `oxideav_core::Encoder` — every frame one IDR access unit (`pts == dts`, keyframe, duration one tick of `1 / frame_rate`). Declared input layouts (`accepted_pixel_formats`, on the registry descriptor for the gateway ladder): `Yuv420P` / `Yuv422P` / `Yuv444P` / `Gray8` and the `*P10Le` / `Gray10Le` variants, each coded natively (grey as 4:0:0) at the input depth; 12- / 16-bit input is a typed `Unsupported`, odd dimensions along a subsampled axis a typed `InvalidData`. Options: `qp` (0..=63), `quality` (0..=100 — 100 lossless, 0..=99 → QP 51..=2; `h266_encoder::quality_to_qp`), `lossless`, `format=annexb|vvcc` (`vvcc`: 4-byte length-prefixed samples without VPS / SPS / PPS, `output_params().extradata` = the `VvcDecoderConfigurationRecord` built from the session's parameter sets), `rdo`, `mtt`, `dep_quant`, `sign_data_hiding`, `tile_columns` / `tile_rows`, `wpp`, `palette`, `mip` / `isp` / `bdpcm` (the intra-tool candidates, `EncoderConfig::intra_mip` / `intra_isp` / `intra_bdpcm`). `tests/registry_encoder.rs`: every layout round-trips through the registry encoder and decoder in both framings (labels, pts, extradata contents checked), the quality ladder is monotone in size and PSNR and ends lossless, refusals are typed, tools / tiles / WPP round-trip, and a black-box decoder (where installed) reproduces the registry decoder's output for the `vvcc` samples of every layout.

### Fixed

- r477 (fuzz finds, all hostile-input robustness): `BitReader::ue` accepted 32 leading zeros and overflowed the `1 << 32` shift (31 is the §9.2 ceiling); `sps_num_points_in_qp_table_minus1`, `sps_num_ver_virtual_boundaries` / `sps_num_hor_virtual_boundaries` and `sps_poc_msb_cycle_len_minus1` were unbounded (an 8 GiB `Vec` reservation, a `u(v)` read wider than 32 bits in the picture header); a subpicture rectangle outside the PPS picture indexed past the tile maps; `sh_slice_address` beyond `NumTilesInPic` underflowed the tile-count arithmetic; a TB thinner than its §7.3.11.11 sub-block shape (a 1-wide or 2×4 block a hostile coding tree reaches) walked a scan longer than the block; the EGk bypass prefix and `cu_qp_delta_abs` were unbounded (shift / `QpY` arithmetic overflow). Every one is now a typed `InvalidData`.

## [0.0.10](https://github.com/OxideAV/oxideav-h266/compare/v0.0.9...v0.0.10) - 2026-10-12

### Other

- r474 intra decision + CU-size RDO; CABAC encoder carry overflow fixed
- r474 chroma formats + bit depth — 4:0:0 / 4:2:2 / 4:4:4 and 10-bit encode, lossy and lossless
- r474 lossless encoding — transform-skip residual coding at Qp' = QpPrimeTsMin
- r474 encoder geometry — any picture size encodes to a conforming stream
- README install snippet drops the retired oxideav-codec/oxideav-container crates
- README examples use the current registry API
- r456 conformance tranche 3 — 4:2:2 / 4:4:4 chroma formats: §6.2 Table 2 SubWidthC/SubHeightC replaces every 4:2:0 constant (coding tree, §8.4.3 Table 21 4:2:2 mode map, 4:4:4 MipChromaDirectFlag, CCLM, §8.5.6.3.1 chroma MVs, §8.5.5.3 eqs. 876-879 affine chroma groups, GPM eqs. 1011/1012, §8.6.2.5 bvC, §8.8.3.6.5 eq. 1335 maxK, PictureBuffer::with_chroma_format_bd); Table 131 tu_cb/tu_cr_coded_flag ctxInc under chroma BDPCM on the single-tree TU; §8.5.5.6 constructed affine-merge corners skip non-MODE_INTER neighbours (§6.4.4 checkPredModeY). 10b422_B_5 + 8b444_A_2 byte-exact — corpus saturated 54P/0F/2U -> 56P/0F/0U/0E. examples/mutate_smoke bounded mutation harness; unit tests for each new rule
- r456 conformance tranche 2 — §8.7.5.1 eqs. 1207-1209 on the chroma tree: SCIPU (local dual tree) chroma leaves fold into IbcVirBuf[1/2], so a later single-tree IBC CU predicts chroma from reconstructed samples instead of stale entries; IBC_A_2 byte-exact (53P/1F/2U -> 54P/0F/2U, no FAIL rows)
- r456 conformance tranche 1 — subpictures: §7.4.8 eq. 114 bounds gate every reference fetch (§8.5.6.3.2 eqs. 928/929 incl. the integer-pel copy), the temporal collocated positions (§8.5.2.11/§8.5.5.3/§8.5.5.4/§8.5.5.6) and the §8.8 across-subpicture loop-filter gates; CTB-granular slice/subpicture gates (alf::LfRegionMap / FetchClip, §8.8.5.5 corner rule); §7.4.8 sh_alf_* inferred from the PH under pps_alf_info_in_ph_flag; §8.8.3.6.2 LADF qpOffset; picture-level slice index in the slice-data walk. SUBPIC_C_1 + CodingToolsSets_E_1 + LMCS_B_2 byte-exact (50P/1F/5U -> 53P/1F/2U)

### Added

- r474 — **real intra decision**: every CU picks its luma mode among PLANAR / DC / the 65 angular modes (§8.4.5.2 prediction with reference filtering, wide-angle remap and PDPC — the decoder's own `intra::predict_intra`): Hadamard-SATD ranking of all 67 modes plus a mode-rate term, then full RD (`SSE + λ · bits` with a fractional CABAC bit estimate, `cabac_enc::ArithEncoder::estimated_bits`) over the best three, PLANAR and DC; the §7.3.11.5 cascade (`intra_luma_mpm_flag` / `intra_luma_not_planar_flag` / `intra_luma_mpm_idx` TR / `intra_luma_mpm_remainder` TB) is resolved against the §8.4.2 `candModeList[]` (A / B neighbours with the §6.4.4 region gates and the CTB-row rule, palette neighbours → PLANAR); chroma follows DM (Table 20, Table 21 for 4:2:2); the lossless path picks the minimum-SAD mode. Plus a **CU-size RDO** (`EncoderConfig::rdo_cu_split`, default on): every fully-inside 64x64 node is coded as one CU and as an explicit quad split down to 8x8 (`PreparedCu::QtSplit`, region-local state snapshots), keeping the lower `SSE(Y+Cb+Cr) + λ · bits`. On a 256x256 structured test picture: QP 22 25.72 dB → 41.66 dB, QP 27 25.67 → 37.56, QP 32 25.58 → 34.14, QP 37 25.42 → 31.29 (the old 64x64-DC-only layout capped quality at ~25.7 dB regardless of QP); lossless 74083 → 57736 bytes; a 128x128 noise picture 18.35 → 33.53 dB at QP 30. The MTT pickers now sit on top of the CU-size RDO. `examples/encode_probe` takes `PATTERN=smooth`.
- r474 — **chroma formats + bit depth**: the encoder codes 4:0:0 / 4:2:0 / 4:2:2 / 4:4:4 (`EncoderConfig::chroma_format_idc`) at 8 – 10 bits (the source planes' depth; `sps_bitdepth_minus8`, quantisers at Qp′ = QpY + QpBdOffset, §8.7.1 chroma QP clipped at −QpBdOffset, lossless Qp′ = 4 at every depth), lossy and lossless. Chroma TBs follow SubWidthC / SubHeightC (§6.2 Table 2; 64-point chroma TBs zero out their 32-corner), monochrome CUs carry no chroma CBFs / `intra_chroma_pred_mode`, the SPS gates `sps_qtbtt_dual_tree_intra_flag` / the chroma QP table / `sps_ccalf_enabled_flag` / `sps_cclm_enabled_flag` / the collocated flags on the format, the slice header its CC-ALF flags, and the VPS signals Main 10 4:4:4 (idc 33) for 4:2:2 / 4:4:4. `tests/r474_formats.rs` round-trips every format at 8 and 10 bits (lossy QP 8 / 30 / 51, lossless, MTT pickers, odd sizes) through this crate's decoder and a black-box external decoder.
- r474 — **lossless encoding** (`EncoderConfig::lossless`): every TB is coded with `transform_skip_flag = 1` through `residual_ts_coding()` (§7.3.11.12 — `residual_enc::encode_ts_tb_coefficients` / `write_transform_skip_flag`, the exact dual of the decoder incl. the `RemCcbs` budget and the inverse level-prediction fold) at `Qp′ = QpPrimeTsMin = 4`, where the §8.7.3 transform-skip scaling is the identity, with leaf CUs capped at `MaxTsSize = 32`, the SPS `sps_transform_skip_enabled_flag` / `sps_min_qp_prime_ts`, the PPS `pps_deblocking_filter_disabled_flag = 1`, `sh_alf_enabled_flag = 0`, `sh_ts_residual_coding_disabled_flag = 0`; the decoded picture is bit-identical to the source (`tests/r474_lossless.rs`: noise and smooth sources, every square 1..=40, odd sizes, a black-box external-decoder leg).
- r474 — triage hooks: `H266_ENC_DBG_CU=1` (one line per emitted leaf CU — position, size, luma mode, depth, CBFs, TS, QP; `H266_ENC_DBG_LEVELS=1` adds the level arrays), `H266_ENC_DBG_BINS=1` (second-pass bin trace, the dual of the decoder's `H266_DBG_BINS`), `cabac_enc::ArithEncoder::debug_state`.
- r474 — the encoder accepts ANY picture geometry: the coded size pads the source to the §7.4.3.5 `Max(8, MinCbSizeY)` multiple (edge replication) and the SPS carries the §7.4.3.4 conformance window (`EncoderConfig::coded_width` / `coded_height` / `conformance_window` / `output_size` / `chroma_subsampling`, `encoder::CODED_SIZE_ALIGN`); the prepare and emit passes walk the §7.4.12.4 picture-boundary coding tree exactly like the decoder (`syntax_enc::encode_coding_quadtree_implicit_split` — inferred bin-less quad split, `split_qt_flag` coded only where an MTT split is also allowed, outside quadrants skipped, z-order leaf CUs of 64 / 32 / 16 / 8); the returned reconstruction is cropped back to the source size. `tests/r474_encoder_sizes.rs` (every square 1..=70, prime / awkward rectangles, MTT pickers on boundary CTBs, tiny pictures across the QP range, a black-box external-decoder leg that runs where the binary is installed) and `examples/encode_probe`.

- r456 — subpicture decoding: the slice header's `CurrSubpicIdx` resolves the §7.4.8 eq. 114 `Subpic*BoundaryPos` set, which clamps every reference fetch when `sps_subpic_treated_as_pic_flag` is set (§8.5.6.3.2 eqs. 928 / 929, the §8.5.6.3.4 chroma, §8.5.3.2.2 DMVR and §8.5.6.3.3 integer twins, and the integer-pel copy path), bounds the temporal collocated positions (§8.5.2.11 eqs. 594 / 595, §8.5.5.3 eq. 723, §8.5.5.4 eq. 730, §8.5.5.6 eqs. 772 / 773) and gates the §8.8 loop filters at `sps_loop_filter_across_subpic_enabled_flag = 0` boundaries. `SUBPIC_C_1`, `CodingToolsSets_E_1` and `LMCS_B_2` decode byte-exact (JVET scorecard 50P/1F/5U/0E → 53P/1F/2U/0E).
- r456 — `alf::LfRegionMap` / `FetchClip`: the `pps_loop_filter_across_slices_enabled_flag = 0` and subpicture loop-filter gates are CTB-granular (§8.8.3.2 `filterEdgeFlag`, §8.8.4.2 `edgeIdx = 0`, §8.8.5.5 clip positions with the slice-only `clipTopLeftFlag` / `clipBotRightFlag` corner rule) instead of full grid lines; non-line slice layouts no longer surface `Unsupported`.
- r456 — §8.8.3.6.2 eqs. 1272 / 1273 luma-adaptive deblocking (`sps_ladf_enabled_flag`): `deblock::LadfTable` + the per-segment `lumaLevel` `qpOffset`.
- r456 — triage hooks `H266_DBG_SH`, `H266_DBG_PH`, `H266_DBG_SUBPIC_CLIP=off|shrink`, `H266_DBG_LF_REGION=off`, `H266_DBG_TILE_GATE=off`, `H266_DBG_BINS=<x>,<y>`, `H266_DBG_GPM_FORCE_A|B` + `_PIC`, `H266_DBG_SKIP=<pic>,res`, `H266_DBG_LENIENT`; `examples/sps_dump` prints the subpicture layout, the PPS info-in-PH flags and the range extension; `H266_DUMP_PARTIAL` runs the loop filters on the partial picture.
- r456 — 4:2:2 / 4:4:4 chroma formats: the §6.2 Table 2 `SubWidthC` / `SubHeightC` pair replaces every 4:2:0 constant across the coding tree, intra chroma (§8.4.3 Table 21 4:2:2 mode map, the 4:4:4 `MipChromaDirectFlag` MIP chroma prediction, CCLM sampling), MC (§8.5.6.3.1 chroma MVs, §8.5.5.3 eqs. 876 – 879 affine chroma groups, GPM eqs. 1011 / 1012), IBC (§8.6.2.5 `bvC`), the chroma deblocker (§8.8.3.6.5 eq. 1335 `maxK`) and the picture buffer (`PictureBuffer::with_chroma_format_bd`, `reconstruct::chroma_subsampling`); the former `Unsupported` gate is gone. `10b422_B_5` and `8b444_A_2` decode byte-exact — **the staged JVET corpus is saturated at 56P/0F/0U/0E**.

### Fixed

- r474 — non-64-multiple picture sizes produced undecodable streams (the prepare pass tiled a flat 64-grid and rounded the picture remainder UP to a power of two, coding CUs a conforming decoder never walks — `TB does not fit in destination` / `end_of_slice_one_bit decoded as 0`); every geometry now round-trips byte-exact through this crate's decoder and a conforming third-party decoder invoked black-box.
- r474 — **CABAC encoder carry overflow**: `cabac_enc::ArithEncoder` kept every undetermined interval bit in a `u64 low`; a periodic bypass run (the §7.3.11.12 transform-skip tail of a repeating residual — bins 1,1,0,0,… at `range = 310`) keeps the interval straddling the window midpoint indefinitely, the window passed 64 bits and the slice tail was corrupt (lossless 4:4:4 / 4:2:2 pictures hit `end_of_slice_one_bit decoded as 0` / `read past end of slice data`). The engine now runs a bounded 10-bit register with outstanding-bit carry resolution (the classical dual of the §9.3.4.3 decoder); the terminate flush ends on the stop bit as before. Regression: a 3000-bin periodic-bypass test over six patterns and 64 range prefixes; `examples/cabac_replay` replays an `H266_ENC_DBG_BINS=1` bin log through the engine pair and checks it against the stream payload.
- r474 — `transform_fwd::forward_dct_ii_2d` normalised for 8-bit only (its final shift ignored `bit_depth`): 10-bit coefficients were coded 4x too large and lossy 10-bit reconstructions landed ~8 dB below the 8-bit result at the same QP; the shift is now `(log2W + log2H) + BitDepth − 10`, the dual of the §8.7.4.1 `20 − BitDepth` inverse shift.
- r474 — 7x5 (and any odd-sized) pictures panicked in the chroma ALF (`alf.rs` index out of bounds): `alf::ClipRegions::clamp_to_plane` bounds the component extent by the actual plane instead of the ceil-derived chroma geometry (SAO's region clip gets the same clamp).
- r456 — §7.4.8: under `pps_alf_info_in_ph_flag = 1` every `sh_alf_*` element infers to its `ph_alf_*` value (`slice_header::PhAlfState` on `PhState`); the parser previously left such slices ALF-off and desynced on the first CTU's ALF bins.
- r456 — the integer-pel MC copy (`inter::mc_copy_block_int`) clamps through the same reference helpers as the fractional paths (eq. 5 `ClipH` wraparound + the subpicture arm) instead of a bare picture-edge `Clip3`.
- r456 — the slice-data walk keys `CtbAddrInCurrSlice[]` on the eq. 23-resolved picture-level slice index rather than the subpicture-level `sh_slice_address`.
- r456 — Table 131: `tu_cb_coded_flag` / `tu_cr_coded_flag` ctxInc honour `intra_bdpcm_chroma_flag` on the single-tree TU path too (the 4:4:4 stream desynced on its first chroma-BDPCM CU).
- r456 — §8.5.5.6 constructed affine-merge corners: the §6.4.4 `checkPredModeY` rule makes a non-MODE_INTER neighbour (IBC / intra / palette) unavailable so the cascade continues (B2 → B3 → A2 …) instead of claiming the corner with empty prediction flags; a sub-block merge index pointing past the starved list previously landed on the zero candidate.
- r456 — §8.7.5.1 eqs. 1207 – 1209: DUAL_TREE_CHROMA (local dual tree / SCIPU) leaves fold their chroma into `IbcVirBuf[ 1 / 2 ]`, so a later single-tree IBC CU predicts its chroma from the reconstructed samples instead of stale buffer entries; `IBC_A_2` is byte-exact (JVET scorecard 53P/1F/2U/0E → 54P/0F/2U/0E, no FAIL rows remain).

## [0.0.9](https://github.com/OxideAV/oxideav-h266/compare/v0.0.8...v0.0.9) - 2026-08-30

### Other

- README — r453 rollup (scorecard 43P/4F/9U/0E -> 50P/1F/5U/0E; margin family closed as per-TB TuCResMode; IBC_A_2 SCIPU-chroma family documented; r453 triage hooks)
- r453 conformance tranche 5 — per-slice LMCS inverse mapping, §8.8.1 explicit virtual boundaries, tiled-TU QG gates; LMCS_A_3 + GDR_A_2 byte-exact
- r453 conformance tranche 4 — explicit WP on affine / SbTMVP CUs + the §7.3.11.5 bcw_idx weight-flag gate; WP_A_3 byte-exact
- r453 conformance tranche 3 — §8.5.6.3 eq. 5 ClipH reference picture wraparound; DMVR_A_3 byte-exact
- r453 tranche 2 — §7.3.11.4/§7.3.11.10 chroma quantization-group state (IsCuChromaQpOffsetCoded, CuChromaQpOffsetSubdiv, CuQpOffset inheritance)
- r453 conformance tranche 1 — §8.8.3.6.4/§8.8.3.5 per-transform-block TuCResMode in the chroma deblocker
- README — r452 rollup (scorecard 34P/12F/9U/1E -> 43P/4F/9U/0E; chroma-deblock margin signature + triage aids documented)
- r452 conformance tranche 4 — §8.5.6.6.3 explicit weighted prediction on the translational inter path
- r452 conformance tranche 3 — §9.3.3.6 limited-EGk escape for abs_remainder / dec_abs_level; LOSSLESS_B_3 byte-exact
- r452 conformance tranche 2 — §8.4.5.2.14 step 2 pY unavailable-side substitutions in CCLM
- r452 conformance tranche 1 — §8.5.2.1 (cbWidth + cbHeight) == 12 collapse clears the unused list's motion
- README — r450 rollup (poc-1-luma inter family collapses; scorecard 14P/31F/9U/2E -> 34P/12F/9U/1E) + cached H266_DBG_PIX lookup
- r450 — fix the two spatial-merge unit fixtures for the §6.4.4 checkPredModeY gate
- r450 conformance tranche 7 — §6.4.4 checkPredModeY in the spatial-merge scan
- r450 conformance tranche 6 — implicit >MaxTbSizeY transform-block tiling reaches the deblocker
- r450 conformance tranche 5 — §8.5.2.7 MMVD offset derivation rebuilt per eqs. 555-580
- r450 conformance tranche 4 — DMVR chroma bounding window + affine fallback bounding box
- r450 conformance tranche 3 — §8.5.2.3 pruning keys on RAW availability, not availableFlag
- r450 conformance tranche 2 — §8.5.5.2 sub-block merge list gated on sps_affine_enabled_flag
- r450 conformance tranche 1 — §8.5.6.1 CIIP chroma-width gate + §8.8.3.6.4 per-TB joint-mode deblock QP
- README — r449 rollup (all corpus intra pictures byte-exact; SBT parse dissolves the desync E family; scorecard 2P/17F/8U/29E -> 14P/31F/9U/2E)
- r449 conformance tranche 6 — §8.5.6.1 sym_mvd_flag bars BDOF on SMVD CUs
- r449 conformance tranche 5 — TbSplit deblock records on the GPM/affine/SbTMVP/sub-block-merge paths
- r449 conformance tranche 4 — §8.5.6.1 sbBdofFlag sub-block skip + §8.5.6.3.2 hpelIfIdx alternative half-pel filter
- r449 conformance tranche 3 — §7.3.11.5/§7.3.11.9 SBT parse lands; parse-desync E family dissolved (29E -> 2E)
- r449 conformance tranche 2 — inter merge/AMVP/HMVP + chroma-deblock spec fixes
- r449 conformance tranche 1 — every corpus intra picture byte-exact (2P/17F -> 12P/7F)
- README — r447 rollup (affine non-merge gate dissolved; scorecard 1P/14F/33U/8E -> 2P/17F/8U/29E) + per-slice deblock-param debug line
- r447 conformance tranche 3 — SbTMVP bi-pred MC composes the §8.5.6.6.2 high-precision arrays
- r447 conformance tranche 2 — spec-exact temporal motion (§8.5.2.12/15), GPM (§7.3.11.7/§8.5.7), PROF/BDOF borders (§8.5.6.3.2), per-16x16 BDOF, bounded DMVR MC
- r447 conformance tranche 1 — affine non-merge gate dissolved; §7.3.11.5 cascade order + §7.4.3.7 PH inferences; §8.8.3.4/§8.8.3.5 deblocking; §8.5.6.6.2 high-precision bi-pred
- README — r443 conformance-triage rollup (V4 print-transposition erratum generalized, initType columns, TS/BDPCM/IBC/DMVR fixes, multi-TB tiling, SCIPU; scorecard 1P/14F/33U/8E)
- r443 conformance tranche 4 — §7.3.11.4 local dual tree (SCIPU) in the single-tree walker; §8.5.1 DMVR sub-block dims
- r443 conformance tranche 3 — §7.3.11.9 multi-TB tiling for inter and intra CBs above MaxTbSizeY
- r443 conformance tranche 2 — dual-tree IBC transform_unit chromaAvailable, §8.4.3 INTRA_DC substitution for MODE_IBC, Table 82 general_merge_flag ctxIdx
- r443 conformance tranche 1 — §8.7.4.5 print-transposition erratum generalized (DST-VII orientation), §9.3.2.2 initType context columns for P/B slices, §7.3.11.12 TS gtX budget, dual-tree-chroma BDPCM TS inference
- README — r440 conformance-triage rollup (desync family dissolved, first corpus PASS, V4 errata notes)
- §8.4.5.2.14 CCLM neighbour-array bound (2*nTbW / 2*nTbH) — CodingToolsSets_A_2 is the first fully byte-exact corpus stream
- §8.8.3.6.4 chroma deblock QPs (per-TB Qp'Cb/Qp'Cr/Qp'CbCr, eq. 1343) + §8.7.1 dual-tree chroma QpY from the collocated-centre luma CU
- r440 corpus re-triage — desync family dissolved; baseline 0P/8F/26U/22E; decode_dump fixture oracle example
- dual-tree CTB-128 conformance — §8.4.4 64-grid CqtDepth threshold, §7.3.11.2 implicit-QT cbSubdiv/QG declaration, PH partition-constraints override
- single-tree intra conformance — cclm_mode_flag read, MIP/BDPCM transform units, BDPCM transform-skip inference
- corpus-triage aids — per-slice tool-state dump under H266_DBG_TB, sps_dump example; r440 CHANGELOG entries
- ISP transform-unit conformance — spec-ordered per-partition reads, ISP lfnst_idx, implicit-MTS/LFNST partition reconstruction, Table-132 lfnst ctxInc tree arm
- V4 publication erratum — §8.7.4.3 LFNST matrices are printed transposed; eq. 1176 multiply indexes them accordingly
- V4 publication erratum — §8.7.4.5 32-point DST-VII/DCT-VIII Col16to31 sub-tables are the top-right kernel block, not rows 16..31
- r437 regression pins — Qp'-domain dequant invariant (8-bit qp == 10-bit qp+12), eq. 1141/1144 internal clips + TS floor, 10/12-bit deblock beta/tC scaling, CCLM extension truncation at the first unavailable cell
- CCLM neighbour extensions probe §6.4.4 availability per cell — numTopRight/numLeftBelow stop at the first undecoded/out-of-region cell (dual-tree walk frontier no longer leaks initial-fill samples into the 4-point model)
- >8-bit decode live + corpus-driven conformance fixes — §8.4.2 MPM candidate positions, §8.7.3 Qp' domain (+TS floor clips), eqs. 1135-1139 JCCR qP selection, §8.8.3 chroma-tree deblock edges + chroma 8x8-grid in chroma units; CodingToolsSets_A_2 luma byte-exact
- BitDepth-parametric u16 picture planes — fold PicturePlane16 into PicturePlane, generalize the 8-bit-specialized MC/blend/filter clamps to the spec BitDepth derivations
- README — JVET conformance triage section (stream driver, scorecard, r434 fix inventory)
- deblocking parameter inheritance — PPS beta/tC offsets stored and inherited per §7.4.8
- dual-tree walk rebuilt — interleaved spec bin order + §7.4.12.4 boundary walk + implicit-QT cqtDepth + luma QG arming; chroma-tree cu_qp_delta read removed (§7.3.11.10)
- intra joint Cb-Cr — §7.3.11.10 parse on all three intra TU paths + §8.7.2 reconstruction
- §7.3.11.11 sub-block shape — thin-TB residual walks (2x8/8x2/2x2 sub-blocks), scan module spec-exact
- stream-level decode driver + JVET conformance decode triage (baseline 0/0/54/2)
- full §7.3.7 slice-header parse for foreign wires — 56/56 JVET FDIS-r1 conformance streams header-parse clean
- README + corpus rollup — palette (decode arm, encoder arm, deblock suppression) and multi-slice (continue_slice, rect/raster emission) documented; corpus at 136/136 externally byte-exact
- multi-slice-per-picture decode + encode — CtuWalker::continue_slice (per-slice §9.3.2.2 CABAC init at the slice QP, §7.3.11.1 first-CTU resets incl. predictor palette, §6.4.4 slice-rect/slice-map availability, across-slices §8.8 gates composable with the tile gates), encoder rect one-slice-per-tile + raster N-slice layouts (per-slice VCL NALs, sh_slice_address, slice-local entry points), 7 new axes — 136/136 externally byte-exact; fix single-tile slice stamping regression the axes caught
- encoder palette arm + §8.8.3.6.7/.6.8/.6.10 palette-side deblock suppression — 129/129 corpus streams externally byte-exact. EncoderConfig::palette (SPS palette flag + min_qp_prime_ts), per-CU colour-set chooser (exact table <=31 colours, top-31 + eq. 442-quantized EG5 escapes <=37), emit-time predictor-reuse split against a decoder-mirrored predictor (per-tile reset, WPP store/sync), QG-threaded cu_qp_delta on escape CUs, mandatory pred_mode_plt_flag=0 on transform CUs; DeblockCu.plt suppresses every palette-side filter write on both decode and encode; 5 new axes: screen/mixed/escape/tiles/wpp
- palette decode arm in the CTU walker — pred_mode_plt_flag behind the full §7.3.11.5 gates (intra body + DUAL_TREE_CHROMA area arm), parse-order §8.4.5.3 predictor maintenance with §9.3.2.1 resets and §9.3.2.6/§9.3.2.7 WPP storage/sync, QG-threaded in-CU cu_qp_delta, and §8.4.5.3 reconstruction into the planes (QpPrimeTsMin-floored escape dequant, Plt parse grids, INTRA_DC collocated-mode substitution); hand-built walker wires pin colours + cross-CU predictor propagation
- §7.3.11.6 palette_coding core — parse + emitter mirror (predictor-run reuse loop, eq. 185 CurrentPaletteEntries incl. local-dual-tree arm, §9.3.3.13 TB palette_idx_idc with eq. 186/187 adjustedRefPaletteIndex, Table 134 run_copy ctxIncs, EG5 escapes with the single-tree chroma subsampling gate), §8.4.5.3 recon math (eq. 438 + eqs. 439-443 escape dequant) and predictor maintenance (eq. 450, eqs. 444-449, eq. 451); ctx Tables 67/99/100/101
- tiles+WPP+across-tiles-off combined axis (qp34) externally byte-exact — 124/124; corpus/README rollup
- raster-scan slice layout end-to-end — pps_rect_slice_flag=0 emission (SH sh_slice_address + sh_num_tiles_in_slice_minus1), decode via the §6.5.1 raster tile-run arm; 123/123 externally byte-exact, plane hash pins raster ≡ rect walk
- WPP column-cap + tile-rect merge-scan pins (§8.5.2.3 B0 gated, B1 survives) and tile-aware doc refresh for the row-reset/iterator surfaces
- §7.4.8 entry-point conformance cross-check — every end_of_tile/end_of_subset boundary verifies the closed subset's EP-aware on-wire byte length against sh_entry_point_offset_minus1[k]+1 (nal::emulation_prevention_len, inserter-mirror-tested); boundary overrun fails loudly; encoder offset computation shares the helper
- pps_loop_filter_across_tiles_enabled_flag == 0 — §8.8.3.1 deblock tile-edge exclusion, §8.8.4.2 SAO cross-tile edgeIdx=0, §8.8.5.5/§8.8.5.6 ALF tile-rectangle fetch padding on decode + encoder recon/RDO (clipped filter variants, EncoderConfig::loop_filter_across_tiles); two new axes externally byte-exact (122/122)
- encoder tiles/WPP emission + 8 whole-stream axes externally byte-exact (120/120) — PPS §7.3.2.5 partition block (rect single-slice tile-scan layout), SPS entropy-sync/entry-point flags, §7.4.8 EP-aware entry-point offsets emitted post-CABAC, per-subset ArithEncoders (per-tile §9.3.2.2 ctx re-init, WPP §9.3.2.3/§9.3.2.4 store/sync, first-QG-in-tile SliceQpY reset), and §6.4.4 tile/WPP-region mirroring across the eq. 1212 masks, CuStateMap ctxIncs, SAO/ALF prefixes and the invAvgLuma gather
- decoder tiles/WPP slice-data walk — §7.3.11.1 tile-scan CTU order with per-tile §9.3.2.2 context re-init + engine re-init at byte-aligned subsets (end_of_tile/end_of_subset terminate bins, §9.3.2.5 reinit_at_next_byte), WPP §9.3.2.3/§9.3.2.4 context storage/sync, row-in-tile HMVP/IBC resets, and the §6.4.4 different-tile + WPP column-cap availability gates across intra ref masks, parse grids, motion/affine fields, split-flag ctxIncs, qPY_PRED, invAvgLuma, SAO/ALF prefixes
- tile_scan coverage — eq. 20 single-slice-per-subpic arms (whole-tile subpictures + the subpicHeightLessThanOneTileFlag CTU-row arm) and the explicit rectangular-slice geometry replay (multi-slice-per-tile CtbAddrInSlice rectangles, full-picture cover pins)
- tiles/WPP parse-side prep — §6.5.1 tile_scan (eqs. 14–22 boundary/CTB maps + CtbAddrInSlice incl. eq. 20 subpic and eq. 21 multi-slice-per-tile arms), faithful §7.3.2.5 rect-slice loop (NumSlicesInTile syntax advance + uniform replication + height-inheritance inference), §7.4.8 eq. 141 NumEntryPoints with sh_entry_point_offset parsing for WPP/tile slices
- §7.4.12.4 picture-boundary coding-tree walk (full-CTB square, inferred edge splits, coded boundary BT, depthOffset via allows_off, implicit-level cqtDepth) + corpus extension to 112/112 external byte-exact — deep-QP 51/57/63, MTT + 256x256 at qp45 (step-6 CTB-row rule live externally), 192x128 partial-CTU column
- §7.3.11.4 quantization-group declarations + §8.7.1 qPY_PRED in the single-tree walker — cbSubdiv/qgOnY threading (QT/TT-side +2, BT/TT-centre +1, qgNextOnY), one cu_qp_delta_abs per QG with CuQpDeltaVal inheritance, per-4x4 QpY map with qPY_A/qPY_B CTB fall-backs + first-QG-in-CTB-row arm + eq. 1119/1120; set_cu_qp_delta_subdiv takes the eq. 123/133 value; hand-built foreign-wire CABAC pins
- 104/104 external byte-exact — §8.8.3.6.7 weak-filter clip bound −(tC>>1) (eqs. 1385/1387, the odd-tC r415 remainder) + the full §8.8.3.6.2 decision: step-6 luma CTB-row rule (eq. 1294 asymmetric (3,7) at CTB rows), asymmetric §8.8.3.6.8 long filters (eqs. 1391–1394 + eq. 1401/1402 3-deep arrays), §8.8.3.3 either-side ≤4 rule, step-9 strong/dEp/dEq gates
- external-decoder probe corpus (~60 single-feature streams) + r415 validation matrix — 101/104 corpus+probe streams byte-exact through a conforming external decoder (black-box); corpus doc records the five fixed root-cause families and the remaining §8.8.3 luma long-filter corner (3 streams, 14-49 luma samples, recon-only)
- wire + reconstruction conformance — §7.4.3.7 per-CU QG declaration (PH signals max ph_cu_qp_delta_subdiv_intra_slice; subdiv 0 declared one QG per CTU while the pipeline arms cu_qp_delta per CU), §7.4.3.4 chroma QP table emitted as true identity (sps_delta_qp_diff_val = 1; the all-zero point derived to QpC = QpY - 1 above QP 27) with §8.7.1 table-mapped chroma QP in the walker, and the §8.8.3.3 chroma CTB-row deblock rule (maxFilterLengthP = 1 on horizontal edges at chroma CTB boundaries; §8.8.3.6.4 p3=p2=p1 decision substitution + §8.8.3.6.10 asymmetric (1,3) filter)
- §8.8.5.5 (vbOffset=4) + §8.8.5.6 ALF virtual-boundary padding in the luma classification — gradient taps of the two 4x4 sub-block rows around yCtb + CtbSizeY - 4 clamp at the boundary instead of reading through it; the raw picture-clamped reads mis-classified the carve-out rows (external recon mismatch on the last 8 rows of every full-height CTB)
- §7.3.11.2 alf_use_aps_flag presence — the bin exists only when sh_num_alf_aps_ids_luma > 0 (inferred 0 -> fixed-filter branch); the unconditional read/write under alf_ctb_flag == 1 put a spurious bin on every ALF-on CTB
- §9.3.4.2.4 chroma last_sig_coeff_*_prefix ctxShift — Clip3(0,2, 2^log2TbSize >> 3): the spec's 2 carries log2TbSize as an EXPONENT ((1 << log2TbSize) >> 3), not a factor; chroma TBs of log2 >= 3 mis-bucketed prefix bins from binIdx 2 up (every off-DC chroma residual desynced externally)
- §9.3.2.2 residual context-init tables retranscribed — Tables 120-125 carried dropped/duplicated initValue/shiftIdx entries (~615 wrong cells, incl. shiftIdx errors inside the I-slice initType-0 blocks); wrong rate adaptation drifted the probability state off conforming decoders and flipped marginal bins content-dependently (the r412 sparse-residual desync corner)
- doc(hidden) the 49 internal modules — stable surface is registry + NAL/parameter-set/SEI parsing + documented encoder entry points
- h266 README + CHANGELOG: r412 — whole-stream decode conformance corpus, full §8.4.5.2 intra pipeline + decode-order availability, interleaved coding_tree + allowed-split conformance, 64-point zero-out, encoder wire-conformance
- §6.4.1–§6.4.3 allowed-split constraints drive split-bin presence + ctxIncs; §9.3.4.3.5 termination flush; last_sig full-vs-Zo ctx split; MaxTbSizeY=64 on the wire — first whole stream byte-exact through a conforming external decoder
- whole-stream decode conformance — §7.3.11.4 interleaved coding_tree, §7.3.11.2 in-stream ALF CTU decode, §7.3.11.11 64-point zero-out, encoder wire-conformance (intra-mode bins, DC+PDPC coding loop, end_of_slice_one_bit, signalled-only SAO) — 11-axis byte-exact corpus
- regression pin — §6.4.4 decode-order availability on the BR-quadrant above-right reference run
- §6.4.4 / eq. 1212 decode-order reference availability + the full §8.4.5.2 intra pipeline live in the CTU walker
- §8.4.5.2 full intra sample prediction machinery — Table 24/25 general angular, wide-angle remap, spec-order reference substitution, [1 2 1] reference filter, PDPC
- h266 README: r409 — P/B pred_mode_flag + intra-in-inter, IBC on P/B + dual-tree, walker AMVP cascade, dispatcher order + cu_skip ctxInc + HMVP row-reset + MPM threading fixes
- §8.4.2 MPM candidate threading — parse-time IntraPredModeY/IntraMipFlag/CuPredMode neighbour views in the CTU walker (planar-only stub removed)
- §7.3.11.5 non-merge inter (AMVP) cascade live in the full-CABAC walker — P/B AMVP CUs to pixels (RefIdxSym/NoBackwardPred/NumRefIdxActive slice inputs, AMVR+BCW gates, affine parse + precise recon refusal)
- §7.3.11.5 non-merge inter dispatchers — L0-block-first spec element order (bi-pred desync fix) + ph_mvd_l1_zero_flag L1-MVD suppression arm
- §7.3.11.5/§8.6 IBC on P/B slices + DUAL_TREE_LUMA — inter-slice prologue IBC arms, tree-aware IBC reconstruction, dual-tree IbcVirBuf maintenance + parse-grid commits
- §7.3.11.5 pred_mode_flag on P/B slices — intra CUs inside inter slices decode to pixels (eq. 1552 ctxInc + parse-time MODE_INTRA grid + §7.4.12.5 inferences)
- §9.3.4.2.2 cu_skip_flag ctxInc parse-time CuSkipFlag sourcing on inter slices (stale-motion-field fix) + §7.3.11.1 per-CTU-row NumHmvpCand=0 reset
- h266 README + CHANGELOG: r406 — I-slice IBC to pixels (§7.3.11.5 / §8.6) + cu_coded_flag merge-inference conformance fix; IBC skip/merge/AMVR chain fixture
- §8.6 IBC reconstruction to pixels — IbcVirBuf maintenance in the walker (row reset, eq. 181/182 invalidation, eq. 1207-1209 fill), §8.6.2 BV derivation with spatial A1/B1 + HmvpIbc + AMVR fold, §8.6.3 luma+chroma copy, §8.6.2.1 conformance enforcement, eqs. 1111-1118 bookkeeping
- §7.3.11.5 I-slice IBC parse — cu_skip/pred_mode_ibc_flag prologue (Table 65 ctxs, eq. 1551 ctxInc), merge_idx IBC cMax, mvd+mvp_l0+amvr IBC arm, parse-time MODE_IBC/CuSkipFlag neighbour grids
- §8.6.2 IBC block-vector machinery — HmvpIbcCandList, bvCandList build, 18-bit BV fold, chroma BV, IbcVirBuf with eqs. 181/182 invalidation + eqs. 1207-1209 fill + §8.6.3 reads
- §7.3.11.5 cu_coded_flag merge-CU inference fix — no bin on merge CUs (§7.4.12.5 infers skip→0, else→1); re-shape merge fixtures + GPM fixture qp-init fix
- h266 README + CHANGELOG: r391 — dual-tree intra decode, §8.4.4 all arms, chroma-tree LFNST, DMVR completion, encoder LMCS chroma scaling
- §8.7.5.3 encoder LMCS chroma residual scaling — ph_chroma_residual_scale_flag on the wire
- §7.3.11.5 chroma-tree lfnst_idx + §8.7.4.1 eq. 180 chroma inverse LFNST
- §8.4.4 CclmEnabled 64-grid derivation — CCLM + dual-tree at CTB >= 64
- §7.3.11.2 dual-tree intra decode — implicit QT split + DUAL_TREE_LUMA/CHROMA walks to pixels
- §8.5.1 DMVR completion — per-sub-block BDOF + MvDmvrLX temporal-field split
- add CI / crates.io / docs.rs / MIT-license badges
- h266 README: r387 — dep-quant/SDH + scaling lists in decode, encoder knobs, wire-conformance sweep
- §8.7.3 explicit scaling lists live in the CTU walker
- §7.3.2.21 scaling_list_data() APS parse + §7.4.3.20 ScalingMatrixRec derivation
- encoder-side sign data hiding — parity conditioner + pipeline knob
- encoder-side dependent quantization — greedy TCQ knob through the IDR pipeline
- §7.4.3.5 pps_*_info_in_ph_flag inference fix — PH/SH information split was inverted
- §7.3.2.3 single-layer VPS wire conformance (vps_num_ptls_minus1 inference + vps_extension_flag)
- §7.3.7 dep-quant + sign-data-hiding accepted by the CTU walker
- §7.3.11.11 dependent quantization + sign data hiding in the residual reader/writer; last_sig_coeff group-index/TR-cMax fix

- round 453 (tranche 5): **§8.8.2.2 per-slice LMCS — the picture inverse mapping is gated by the `sh_lmcs_used_flag` of the slice containing each sample.** The §8.8.1 step-1 pass walked the whole picture under the last slice's flag and the walker refused any picture whose slices disagreed on it; the walker now records the flag per slice id and inverse-maps CTB by CTB through the slice map, the LMCS APS binds whenever any slice of the picture uses it, and the per-slice divergence refusal no longer counts LMCS. `LMCS_A_3` (4 tiles / 4 rectangular slices, LMCS on odd slices only) goes UNSUPPORTED → **64/64 byte-exact**; scorecard **49P/1F/6U/0E**. **§8.8.1 explicit virtual boundaries** (`sps/ph_virtual_boundaries_*`, GDR refresh columns at multiples of 8): the positions join the loop-filter boundary lists — §8.8.3.5 sets bS = 0 on coinciding edges, §8.8.4.2 forces edgeIdx = 0 across them, and §8.8.5.5 / §8.8.5.6 clip the ALF / CC-ALF fetches and the §8.8.5.3 gradient windows at them. Because a virtual boundary sits mid-CTB, the SAO / ALF clip rectangle is now the region containing each SAMPLE (`ClipRegions::rect_at`) rather than the CTB's tile rectangle — identical for CTB-aligned tile / slice boundaries, and equivalent to the clause's `clipTopPos / clipBottomPos / clipLeftPos / clipRightPos` distance rules for the 7x7 / 5x5 / cross supports. `GDR_A_2` (176x144, 20-picture GDR refresh) goes UNSUPPORTED → **29/29 byte-exact**; scorecard **50P/1F/5U/0E**. Also §7.3.11.10: in the >MaxTbSizeY tiled transform-unit walk the `cu_qp_delta` / `cu_chroma_qp_offset` gates open on the literal `CbWidth > 64 || CbHeight > 64` arm or a coded flag of the TU at hand — a 64-wide CU tiled at `sps_max_luma_transform_size_64_flag = 0` no longer reads them at a CBF-less first TU.

- round 453 (tranche 4): **explicit weighted prediction on affine / sub-block CUs and the `bcw_idx` gate (§8.5.6.6.1 / §8.5.6.6.3 / §7.3.11.5).** Affine AMVP and affine-merge CUs compose their per-list §8.5.5.9 high-precision luma (PROF included) and §8.5.5.3-averaged chroma arrays through eqs. 992 – 994 when a used reference carries signalled weights and `bcwIdx == 0`; SbTMVP composes per sub-block (both lists reference index 0). GPM is left on its own path: §8.5.7.1 feeds the §8.5.6.3 arrays straight into the §8.5.7.2 blend, so the §8.5.6.6 weighted prediction never applies and the r452 "WP on GPM" refusal was unfounded. The parse side was the actual blocker: the `bcw_idx` presence test hard-coded the four `luma/chroma_weight_lX_flag[ ref_idx_lX ]` terms to 0, so a flagged reference desynced the CU right after the AMVR cascade; the reader now takes the slice's `pred_weight_table()` flags per reference index (resolved through `RefIdxSymLX` under `sym_mvd_flag`). All three r452 refusals are gone. `WP_A_3` (fade-to-black RA, WP estimated per picture, affine / SbTMVP / GPM / BCW / CIIP on) goes UNSUPPORTED → **17/17 byte-exact**. Scorecard **48P/1F/7U/0E**.

- round 453 (tranche 3): **§8.5.6.3 reference picture wraparound (`pps_ref_wraparound_enabled_flag`).** Eq. 5 `ClipH( PpsRefWraparoundOffset * MinCbSizeY, picW, x )` now precedes the `Clip3( 0, picW − 1, · )` picture clamp on every horizontal reference fetch: the luma 8-tap / half-pel paths (eqs. 928 / 930), the §8.5.6.3.3 integer fetch behind the BDOF border (eqs. 937 / 939), the chroma 4-tap paths with `xOffset = PpsRefWraparoundOffset * MinCbSizeY / SubWidthC` (eqs. 946 / 948), the §8.5.3.2.2 DMVR bilinear search (eqs. 631 / 633), the DMVR-bounded final MC (eqs. 926 / 927 then 930 — the bounded window is fetched through `ClipH` and the patch predictor runs with wraparound suspended, since eq. 5 must not fire on patch-local coordinates) and the affine sub-block fetches. The walker derives `PpsRefWraparoundOffset` (§7.4.3.5) per picture and the former inter-picture refusal is gone. `DMVR_A_3` (1920-wide, wrap offset 384 luma samples, DMVR searching wrapped samples) goes UNSUPPORTED → **9/9 byte-exact**. Scorecard 46P/1F/9U → **47P/1F/8U/0E**.

- round 453 (tranche 2): **§7.3.11.4 / §7.3.11.10 chroma quantization groups — `IsCuChromaQpOffsetCoded`, `CuChromaQpOffsetSubdiv` and the `CuQpOffsetCb/Cr/CbCr` inheritance are walked.** The walker had no chroma-QG state at all: every CU with a chroma CBF read `cu_chroma_qp_offset_flag` (the §7.3.11.10 `!IsCuChromaQpOffsetCoded` term was missing), later CUs of the group never inherited the group's offsets, `cu_chroma_qp_offset_idx` was binarised with cMax 0 regardless of `pps_chroma_qp_offset_list_len_minus1`, and the PH `ph_cu_chroma_qp_offset_subdiv_{intra,inter}_slice` values were parsed but never applied. The walker now mirrors the luma QG machinery (`qgOnC` propagation through BT/TT/QT and the SCIPU chroma call, arming at `cbSubdiv <= CuChromaQpOffsetSubdiv`, per-leaf `IsCuChromaQpOffsetCoded` gating on the single-tree, dual-tree luma/chroma and SCIPU chroma leaves plus the palette escape path, and the §7.4.12.10 fold). Pinned black-box: a VVenC wire with `--MaxCuChromaQpOffsetSubdiv 0` now decodes its dual-tree I picture byte-exactly where it previously refused at the second CTU row; the same wire at subdiv 2 (dual tree) and its inter pictures still diverge (follow-up, see README). No corpus stream signals `pps_cu_chroma_qp_offset_list_enabled_flag`; scorecard unchanged at 46P/1F/9U/0E.

- round 453 (tranche 1): **§8.8.3.6.4 / §8.8.3.5 — the chroma deblock QP and bS terms are per TRANSFORM BLOCK, not per CU.** A >MaxTbSizeY CU's implicit TB tiles and an SBT CU's sub-TUs each carry their own `tu_joint_cbcr_residual_flag`, so the `TuCResMode == 2` test that switches eq. 1343's QpP/QpQ to `Qp′CbCr` now routes through per-TB maps (`Tu64CbfMap::jc2` / `TbSplit::jc2`); the multi-TB record previously reported the CU-level mode (never set by the §7.3.11.9 walk), so every joint-coded 64-tile deblocked with `Qp′Cb`/`Qp′Cr` — with `pps_joint_cbcr_qp_offset_value = -1` that is one β table step, exactly enough to strong-filter a §8.8.3.6.9 decision unit the reference weak-filters (the r452 "margin" signature: DEBLOCKING_A_3 poc 8 Cb (444..445,157..162) has dpq1 = 34 vs the joint-QP β>>2 = 34). The §8.8.3.5 chroma bS sums now also fold `tu_joint_cbcr_residual_flag` into BOTH component arms (a `TuCResMode` 1/3 TB counts for the uncoded component too). Scorecard 43P/4F -> **46P/1F**: DEBLOCKING_A_3 17/17, MMVD_A_3 300/300, SLICES_A_3 25/25 byte-exact; IBC_A_2 (12/17, poc 5 Cb+Cr, zero strong-chroma units — a different family) is the one FAIL left.

### Other

- round 452 (tranche 4): **§8.5.6.6.1 / §8.5.6.6.3 explicit weighted prediction reaches the translational inter path.** The walker binds the per-slice §7.4.9-derived tables (`ExplicitWpTables::from_pred_weight_table`: `LumaWeightLX`, `luma_offset_lX`, `ChromaWeightLX`, the eq. 144 `ChromaOffsetLX` fold, inferred defaults for unflagged entries) from the PH- or SH-carried `pred_weight_table()`; every `bcwIdx == 0`, non-DMVR uni-/bi-pred CU whose references carry a signalled weight composes its luma and 4:2:0 chroma from the §8.5.6.3 high-precision arrays through eqs. 992 – 994 (offsets lifted by `bitDepth − 8`, eqs. 984 – 991), and the §8.5.1 DMVR / BDOF gates now read the real `luma_weight_lX_flag` / `chroma_weight_lX_flag` of the CU's references. Affine, sub-block-merge and GPM CUs on a slice with signalled weights still refuse (narrowed `Unsupported`). The stream-level refusal that rejected every weighted slice is gone: `DMVR_A_3` decodes its poc-0 / poc-8 pictures byte-exactly and then refuses on its **reference picture wraparound** (`pps_ref_wraparound_enabled_flag`, the §8.5.6.3.2 `ClipH` fetch — not modelled, now an explicit refusal); `WP_A_3` refuses at its first GPM CU. Scorecard unchanged (43 P / 4 F / 9 U / 0 E).

- round 452 (tranche 3): **§9.3.3.11 / §9.3.3.12 — the `abs_remainder[]` / `dec_abs_level[]` escape suffix is the §9.3.3.6 LIMITED k-th order Exp-Golomb code (`maxPreExtLen = 26 − Log2TransformRange`, `truncSuffixLen = Log2TransformRange`): `LOSSLESS_B_3` stops ERRORING and is byte-exact (scorecard 42 P / 4 F / 9 U / 1 E -> 43 P / 4 F / 9 U / 0 E).** The decoder read the escape as an unlimited EGk: once the unary prefix reached the 11-bin cap the fixed 15-bit suffix's leading 1-bits were consumed as more prefix, so every level beyond 2^14 desynced the slice — LOSSLESS_B_3's first 64×64 luma TB (QpY 0, a DC level ≈ −23000) misparsed to −18130 and the phantom IBC skip CU that tripped the §8.6.2.1 reference-region guard was the desync's wreckage. `RcOpts` now carries `log2_transform_range` (15 without extended precision; the SPS range extension value otherwise), the TS residual path has a range-aware entry (`decode_ts_tb_coefficients_range`), and the encoder's `abs_remainder` emit mirrors the limited code. Also: `H266_DUMP_PARTIAL` keeps the partially reconstructed picture of a failing decode, `H266_DUMP_MIDLF` dumps each deblocking pass's input, and `H266_DBG_DBLK_CHROMA` prints the per-side QPs.

- round 452 (tranche 2): **§8.4.5.2.14 step 2 — the CCLM collocated-luma reads honour the unavailable-side substitutions (`pY[ −1 ][ y ] = pY[ 0 ][ y ]` when `availL == FALSE`, `pY[ x ][ −2..−1 ] = pY[ x ][ 0 ]` when `availT == FALSE`).** The eqs. 366 – 377 down-sample and neighbour-pick filters read the raw reconstructed-luma snapshot across tile / slice / picture boundaries that the §6.4.4 derivation declares unavailable, so every CCLM TB whose left neighbour sits in another tile predicted its first column through foreign-tile luma (and the wrong column then seeded the angular/planar neighbours of every CU after it — `SLICES_A_3`'s 5×5-tile layouts lost whole one-CTU-wide tile columns to a propagated ±1). All `pY` reads now route through a substituting accessor. `SLICES_A_3` goes 24/25 → 4/25 diverging pictures (poc 0 and every intra picture byte-exact); pinned by a black-box per-CTB-tile fixture (VVenC wire, loop filters off) that decodes byte-exactly end-to-end.

- round 452 (tranche 1): **§8.5.2.1 `(cbWidth + cbHeight) == 12` bi→uni collapse clears the collapsed list's motion — EIGHT streams flip to byte-exact PASS (scorecard 34 P / 12 F / 9 U / 1 E -> 42 P / 4 F / 9 U / 1 E): `8b420_A_2`, `AMVR_A_3`, `BDOF_A_4`, `MERGE_A_2`, `SBT_A_2`, `TILE_A_2`, `TMVP_A_3`, `WPP_A_3`.** The collapse set `predFlagL1 = 0` / `refIdxL1 = −1` / `bcwIdx = 0` but left the derived `mvL1` in the stored motion-field record, so the §8.5.2.3 spatial redundancy gates, the §8.5.2.6 HMVP `sameMotion` check and the §8.5.2.16 HMVP-table duplicate search compared a stale L1 vector on an UNUSED list: a collapsed 4×8 / 8×4 MMVD / bi-merge CU never matched an identical uni-L0 neighbour, B2 + HMVP duplicates entered every downstream merge list and shifted Col / pairwise / zero candidates one slot (TILE_A_2 poc 1: a GPM CU's partition A took the un-pruned B2 duplicate instead of Col). The record now carries `mvL1 = 0` for the collapsed list, and `mvf_matches` compares `mvLX` / `refIdxLX` only when `predFlagLX` is set.

- round 450 (tranche 7): **§6.4.4 `checkPredModeY` reaches the spatial-merge scan — `IBC_A_2` stops ERRORING and decodes end-to-end (scorecard 34 P / 11 F / 2 E -> 34 P / 12 F / 1 E, 12/17 pictures diverging, first at poc 5 chroma).** A regular-merge neighbour must itself be MODE_INTER: the §8.5.2.3 availability derivation runs §6.4.4 with `checkPredModeY == TRUE`, but the scan accepted any written motion-field cell, so a MODE_IBC neighbour's record (block vector in the L0 slot, both `PredFlagLX == 0`) entered the list and a merge CU picking it died on the "no active prediction list" guard.

- round 450 (tranche 6): **§8.8.3.3 reads the implicit >MaxTbSizeY transform-block tiling regardless of residual — THIRTEEN streams flip to byte-exact PASS (scorecard 21 P / 24 F -> 34 P / 11 F): `8b400_A_2`, `8b420_B_2`, `AFF_A_2`, `DEBLOCKING_C_3`, `DEBLOCKING_E_3`, `LMCS_C_1`, `MIP_B_3`, `PROF_B_3`, `QUANT_B_2`, `RAP_B_1`, `SAO_A_3`, `SMVD_A_2`, `SbTMVP_A_3`.** A CU above `MaxTbSizeY` tiles into implicit transform blocks even when `cu_coded_flag == 0`, so a 128-wide skip CU still has a §8.8.3.3 TB boundary at offset 64: its interior sub-block edge there is a TB edge too, taking `maxFilterLength` from the 64-sample TB dims (7, then `Min(5, ·)` via the §8.8.3.4 eqs. 1231/1232 overlay) — the record built no `tu64` map without residual, so those edges filtered with the eqs. 1237/1238 length-3 arm instead (the corpus-wide ±1‥6 "long-filter halo" divergence on every big skip/affine/SbTMVP CU). The `Tu64CbfMap` now carries `tile_log2` (5 when `sps_max_luma_transform_size_64_flag == 0` — the 32-sample tiling previously collapsed onto one 64-tile) with a 4×4 tile grid, and is built for every inter CU above `MaxTbSizeY` residual or not. Corpus fallout: MMVD_A_3 295 -> 21 divergent pictures (first divergence poc 1 -> 33 chroma), 8b420_A_2 29 -> 15, DEBLOCKING_A_3 10 -> 9 (now chroma-first). Debug aids: `H266_DUMP_PREFILTER` pre-filter picture dump, `H266_DBG_PIX` pixel trace, `H266_DBG_AFFUNI`/`H266_DBG_AFFBI` affine sub-block probes.

- round 450 (tranche 5): **§8.5.2.7 merge-MVD (MMVD) offset derivation rebuilt per eqs. 555 – 580 — `GPM_A_3` and `LFNST_B_4` flip to byte-exact PASS (scorecard 19 P / 26 F -> 21 P / 24 F).** Two deviations: (1) on a bi-pred base the RAW `MmvdOffset` lands on the list whose reference is FARTHER (|currPocDiff| larger, ties to L0) — the decoder always gave it to L0; (2) short-term references ALWAYS take the eqs. 563 – 568 / 573 – 578 distScaleFactor chain — the decoder short-circuited opposite-sign distances to plain negation, which is the long-term-only eqs. 569 / 570 / 579 / 580 arm (numerically identical only for equal-magnitude brackets, which is why random-access GOP centres masked it). Corpus fallout: AMVR_A_3 29 -> 6 (first divergence poc 1 -> 11), 8b400_A_2 39 -> 19, SbTMVP_A_3 37 -> 26 (poc 2 -> 5), SBT_A_2 50 -> 44 (poc 2 -> 8), 8b420_A_2 36 -> 29, MERGE_A_2 6 -> 5, WPP_A_3 43 -> 42. Debug aids: `H266_DBG_AFFCU` affine-AMVP CPMV/sub-block trace, `H266_DBG_LMCS` derived-table dump, `H266_DBG_SHQP` retained.

- round 450 (tranche 4): **two prediction-window/threshold fixes — `QUANT_A_2` flips to byte-exact PASS (scorecard 18 P / 27 F -> 19 P / 26 F) and `RAP_B_1` collapses 28 -> 1 divergent pictures.** (1) §8.5.6.3.4 eqs. 944 / 945: the DMVR chroma bounding block is `[xSbIntC − 1, xSbIntC + sbWidth − 1 + 2]` — a (w + 3)-wide window; the MC patch was (w + 4), so a refined MV whose integer part moved forward read one true reference sample past the window instead of the clamped edge sample (sparse ±1 chroma diffs on DMVR sub-block tails). (2) §8.5.5.9 eqs. 858 – 861: the affine fallback bounding box mixes X-partials on the width axis (`2048 + dHorX` / `dVerX`) with Y-partials on the height axis (`dHorY` / `2048 + dVerY`); the check used `dHorY` / `dVerY` on BOTH axes, so wild constructed candidates never tripped `fallbackModeTriggered` and ran per-sub-block affine MC where the spec collapses to one CU-centre MV. Corpus fallout: LFNST_B_4 38 -> 8 (first divergence poc 1 -> 9), AMVR_A_3 50 -> 29, SbTMVP_A_3 44 -> 37, 8b420_A_2 46 -> 36, GPM_A_3 13 -> 11 (poc 1 -> 3), QUANT_B_2 / SMVD / AFF / WPP / DEBLOCKING_C shrink. Debug aid: `H266_DBG_DMVR` per-unit refinement trace + sub-block merge list-kind dump.

- round 450 (tranche 3): **§8.5.2.3 spatial-merge redundancy gates key on the RAW §6.4.4 block availability (`availableX`), not the post-prune candidate flags (`availableFlagX`) — `CodingToolsSets_B_2` / `CodingToolsSets_D_2` / `JCCR_C_3` flip to byte-exact PASS (scorecard 15 P / 30 F -> 18 P / 27 F).** The A0-vs-A1 and B2-vs-A1 comparisons ran against the candidate flag, so whenever A1 had itself been pruned (== B1) a duplicate A0 == B1 entered the merge list and every later candidate (Col, HMVP, pairwise) shifted one slot — mispicking skip/merge/GPM/MMVD motion across whole pictures (root-caused twice independently: the `CodingToolsSets_D_2` poc-3 skip cascade and the `LFNST_B_4` poc-8 GPM CU whose two partitions degenerated to the same MV). Corpus fallout: GPM_A_3 16 -> 13, SbTMVP_A_3 47 -> 44 (first divergence poc 1 -> 2), SBT_A_2 52 -> 50 (poc 1 -> 2), 8b400_A_2 46 -> 39, AMVR/TMVP/WPP/QUANT/AFF/SMVD/DEBLOCKING_C rows all shrink.

- round 450 (tranche 2): **§8.5.5.2 steps 3 – 6 are gated on `sps_affine_enabled_flag == 1`** — on an affine-off SbTMVP wire the sub-block merge list holds only the SbCol candidate plus eqs. 686 – 696 zero-MV pads, but the decoder built inherited-A/B and constructed Const1-6 affine candidates anyway, so every `merge_subblock_flag == 1` CU whose SbCol was unavailable picked a phantom constructed candidate and ran affine MC with garbage CPMVs (self-reinforcing: the affine CPMV records those CUs wrote made later inherited scans light up too). `CodingToolsSets_D_2` first divergence poc 1 -> poc 3 (8/9 -> 6/9 divergent). Debug aids: `H266_DBG_SBTMVP` per-CU SbTMVP grid + record trace.

- round 450 (tranche 1): **`JCCR_A_2` flips to byte-exact PASS (scorecard 14 P / 31 F -> 15 P / 30 F) on two spec fixes in the inter chroma tail.** (1) §8.5.6.1 gates the CIIP chroma arms on `cbWidth / SubWidthC >= 4`: a 4-wide luma CIIP CU (2-wide chroma TB) keeps its PURE INTER chroma prediction — the decoder blended the planar intra part into every CIIP chroma block, wrecking whole 2xN chroma TBs. (2) §8.8.3.6.4 reads `TuCResMode` of the TRANSFORM BLOCK containing p0,0 / q0,0 for the chroma deblock QP pick — the record's CU-wide flag made an SBT CU's residual-free sub-TU deblock at `Qp′CbCr` instead of its per-component `Qp′Cb` / `Qp′Cr` (new `DeblockCu::joint2_at`, threading the p/q sample positions into `compute_thresholds_chroma`). Corpus fallout: `AMVR_A_3` 68/85 -> 52/85, `CodingToolsSets_B_2` first divergence poc 1 -> poc 2, `LFNST_B_4` 44 -> 42, `MERGE_A_2` 7 -> 6, `RAP_B_1` 31 -> 28 divergent pictures. Debug aid: `H266_DBG_SHQP` per-slice chroma-QP-offset trace.

- round 449 (tranche 6): **§8.5.6.1 — `sym_mvd_flag == 0` is a `bdofFlag` bullet: an SMVD CU never runs BDOF.** The gate call sites hardcoded `false`, so every SMVD bi-pred CU on an equidistant bracket ran spurious optical-flow corrections; `NonMergeInterData` now carries the parsed `sym_mvd_flag` and both BDOF gates consume it. Pinned with a screen-content 9-frame black-box fixture (the SCC detection enables `sps_mmvd_fullpel_only` / IBC / BDPCM, and the encoder picks SMVD on the moving elements) that went from ~600 divergent luma samples per inter picture to 4 chroma ±1 samples across the whole sequence. Debug aids: `H266_DBG_NO_BDOF` stage-kill, `H266_DBG_AFFAMVP` affine-AMVP list trace, `H266_DBG_MFCELL` temporal-export cell probe.

- round 449 (tranche 5): **the SBT deblock record reaches every inter reconstruction path** — the GPM / affine-AMVP / SbTMVP / sub-block-merge deblock pushes now carry the §8.8.3.3 `TbSplit` record (previously only the translational merge/AMVP tail did), so an SBT CU on those paths deblocks with per-sub-TU CBFs and TB dims instead of CU-wide ones. The r449 SBT fixture matrices (SBT ± GPM ± full default toolset) go byte-exact end-to-end; corpus: `PROF_B_3` 15/16 → 5/16 divergent (first divergence poc 1 → poc 11), `JCCR_A_2`'s poc-1 luma goes byte-exact.

- round 449 (tranche 4): **the ±1 skip-CU luma family root-caused to the missing §8.5.6.1 `sbBdofFlag` sub-block skip — `ALF_A_3` / `ALF_B_3` flip to byte-exact PASS (scorecard 12 P / 33 F → 14 P / 31 F).** Under DMVR, BDOF is skipped PER SUB-BLOCK when that sub-block's bilateral-refinement SAD came in under `2 * sbWidth * sbHeight`; the decoder ran BDOF on every DMVR sub-block, scattering ±1 optical-flow corrections across whole skip CUs. Also landed: **§8.5.6.3.2 `hpelIfIdx`** — the Table 27 alternative 6-tap half-sample luma interpolation filter is live end-to-end: `MvField` carries `HpelIfIdx` (eq. 475 — set by a half-pel-AMVR non-merge CU, inherited by spatial-merge / HMVP / MMVD candidates, the §8.5.2.4 equal-inputs pairwise rule, zero for temporal / pairwise-mixed / zero-pad / GPM / IBC / affine records), and the translational MC paths (uni / high-precision / bi-pred BCW / DMVR — new `*_hpel` variants) select the `p == 8 (hpelIfIdx == 1)` row.

- round 449 (tranche 3): **the "post-affine-gate parse desync" ERROR family is DISSOLVED — scorecard 12 P / 7 F / 8 U / 29 E → 12 P / 33 F / 9 U / 2 E.** Root cause: the stream walker never parsed the §7.3.11.5 `cu_sbt_*` syntax, so every SBT-enabled wire (VTM CTC random-access enables SBT) desynced at its first coded eligible inter CU. Landed:
  - **§7.3.11.5 SBT parse** — `cu_sbt_flag` / `cu_sbt_quad_flag` / `cu_sbt_horizontal_flag` (with the §7.4.12.5 inference when absent) / `cu_sbt_pos_flag`, the Table 93 – 96 context tables and the Table 132 ctxIncs (`cbW * cbH <= 256` for the flag; the `==` / `<` shape split for the horizontal flag), gated exactly (`MODE_INTER && sps_sbt_enabled_flag && !ciip_flag && dims <= MaxTbSizeY` with the allowSbt cascade).
  - **§7.3.11.9 SBT transform-tree arm** — the zero sub-TU consumes no syntax (all CBFs inferred 0), the residual sub-TU reads its chroma CBFs, the §7.4.12.10-conditioned luma CBF (inferred 1 when no chroma CBF is set), QG elements, joint-CbCr, and coefficients at the SUB-TU dims with the §7.3.11.11 SBT 32 → 16 zero-out arms (`log2ZoTb = 4` for a 32-length luma dimension when `sps_mts_enabled_flag == 1`; new `decode_tb_coefficients_opts_sbt`).
  - **SBT reconstruction fixes** — the Table 40 DST-VII / DCT-VIII pair applies only under `implicitMtsEnabled` (`sps_mts_enabled_flag == 1 && Max(nTbW, nTbH) <= 32`; DCT-II otherwise), and the chroma residual reconstructs at the residual sub-TU's chroma rect (previously the CU rect).
  - **§8.5.7.2 eq. 1014 GPM blend fix** — `weightIdxL = partFlip ? 32 + weightIdx : 32 − weightIdx`; the arms were INVERTED, mirroring partition A and B across the split line. Masked whenever both partitions predict near-identical content (which the r447 single-tool fixtures and global-motion scenes do); exposed at picture-edge GPM CUs where reference-sample clamping breaks the equivalence, and pinned with a GPM 9-frame black-box fixture that now decodes byte-exactly.
  - **§8.5.2.5 zero-MV merge pad** — the pad's refIdx follows the `zeroIdx` counter (`(zeroIdx < numRefIdx) ? zeroIdx : 0`), not a constant 0.
  - Every stream of the former E family now decodes end-to-end and joins the poc-1-luma inter FAIL class under triage; `GDR_A_2` surfaces its real gate (§8.8.1 explicit virtual boundaries, honest UNSUPPORTED) and `IBC_A_2` its real desync (under triage).

- round 449 (tranche 2): **inter-path conformance fixes pinned with black-box RA fixture matrices (2-frame and 9-frame hierarchical-GOP streams at 10-bit decode byte-exactly end-to-end on static-, moving- and noise-content sources):**
  - **§8.5.2.1 — the `(cbWidth + cbHeight) == 12` bi→uni collapse** (applies after the merge / MMVD / AMVP branches alike): a bi-pred result on a 4×8 / 8×4 CU drops L1 (`refIdxL1 = −1`, `predFlagL1 = 0`, `bcwIdx = 0`; `mvL1` stays as derived — the spec never resets it, and the §8.5.2.16 history push carries it). Previously unimplemented — every small-CU bi-pred merge choice mis-predicted AND poisoned the motion field / HMVP chain.
  - **§8.5.2.1 — the HMVP update is gated on Log2ParMrgLevel**: the history push runs only when the CU completes a parallel-merge region in both dimensions; `Log2ParMrgLevel` now comes from `sps_log2_parallel_merge_level_minus2 + 2` (eq. 85) instead of a hardcoded spec-minimum 2.
  - **§8.5.2.9 — the AMVP HMVP fill counts the candidate list AFTER the step-4 A == B dedup** (an equal-MV B is dropped, freeing a slot the history must fill; the pre-dedup count starved it into the zero pad — `mvp_lX_flag == 1` then selected a zero MV instead of the history candidate).
  - **§8.5.2.1 eqs. 471 – 474 — the mvp + mvd fold WRAPS into the signed 18-bit range** (`& (2^18 − 1)` with the sign fold), it does not clamp.
  - **§8.8.3.6.4 — a chroma edge with `maxFilterLengthP == maxFilterLengthQ == 1` filters only at `bS == 2`** (the spec zeroes both lengths otherwise); the EDGE_VER path applied the weak filter at `bS == 1` (the EDGE_HOR path already had the rule).
  - **§8.8.3.2 — single-tree slices with §7.3.11.4 local dual trees (SCIPU) now deblock chroma over the FULL chroma-CB set**: the SCIPU chroma leaves previously REPLACED the picture's chroma record list (one record!), silencing chroma deblocking everywhere else on that picture; the merged set is the luma-tree records outside every SCIPU rect plus the SCIPU chroma leaves (chroma deblocking has no same-direction sample dependency, so group order is immaterial).
  - Debug aids: `H266_DBG_RPL` / `H266_DBG_MERGE` / `H266_DBG_AMVP` / `H266_DBG_DBLK_CHROMA` traces; the `CU` dump line carries the chroma CBFs.
  - Corpus effect: `CodingToolsSets_B_2` reaches its first byte-exact inter picture (first divergence moves poc 1 → poc 2), `AMVR_A_3` drops to 79/85 divergent; the remaining 7 F rows stay under triage.

- round 449: **every intra picture in the JVET conformance corpus is byte-exact — scorecard 2 P / 17 F / 8 U / 29 E → 12 P / 7 F / 8 U / 29 E** (ALF_C_3, BDPCM_A_2, CCLM_A_2, CST_A_4, CodingToolsSets_C_2, ISP_A_3, LFNST_A_4, MIP_A_3, MTS_A_4, RAP_A_1 join the byte-exact set; the seven remaining F rows all first diverge on their first INTER picture). Three root causes, each isolated with locally-built single-tool black-box fixture streams (the staged encoder produces them at 10-bit, an independent black-box decoder is the oracle) and pinned by re-running the corpus:
  - **§8.8.3.2 – §8.8.3.5 deblocking rebuilt as the spec's per-coding-block edge walk** — the r447-diagnosed "data-dependent intra deblock tail" root-caused to the driver's one-TB-per-CU transform model and its edge ordering. The new `deblock_cu_dir` walks each CU's edges in geometric order (leading CU edge first, then interior edges ascending — the §8.8.3.1 same-direction data dependency is now realised exactly, observable whenever edges sit 4 or 8 samples apart), derives interior transform-block edges per §8.8.3.3 (`edgeIdc = 1`) including the previously-unfiltered **ISP subpartition and SBT sub-TU edges** (new `DeblockCu::tb_split` / `TbSplit` record with per-sub-TB coded flags; ISP is `luma_only` per §8.4.5.1), takes **every `maxFilterLength` from the adjacent TRANSFORM-BLOCK dims** (`≤ 4 → 1`, `≥ 32 → 7`, else 3 — a CU edge adjoining a ≤4-wide ISP partition now caps both sides at 1; previously CU dims over-filtered), applies the §8.8.3.4 sub-block overlay with its `edgeTbFlags` snapshot semantics (eqs. 1229 – 1238), and gates the §8.8.3.5 arms exactly (tu-coded arm only on transform-block edges, prediction-mode / IBC-BV / motion-difference arms only at `edgeIdc == 2` — CU boundaries and sub-block edges).
  - **§8.7.5.3 eq. 1216 `invAvgLuma` double-scaled every >8-bit stream** — the LMCS chroma-residual-scaling neighbour average summed the native-BitDepth picture samples through a stale `<< (BitDepth − 8)` lift left over from the pre-r437 8-bit-plane era, driving `idxYInv` off the top of the piecewise model on every 10-bit wire (all corpus streams are 10-bit; this crate's own 8-bit encoder round-trips could never fire it). A 3-frame 10-bit LMCS fixture reproduced the corpus signature exactly (luma byte-exact, chroma wrecked) and decodes byte-exactly after the fix.
  - **§7.4.3.18 CC-ALF coefficients are MAPPED** — `alf_cc_{cb,cr}_mapped_coeff_abs` codes `0` or `±2^(abs − 1)`; the APS parse used the raw magnitude, so any filter with a tap magnitude ≥ 3 (i.e. real value 4/8/16/32/64) filtered wrongly — the ISP_A_3 per-CTB triage showed exactly the CTBs bound to such filters diverging. The APS emit now writes the mapped magnitude (and rejects non-power-of-two coefficient values); `AlfConfig` additionally gained `cc_cb_enabled` / `cc_cr_enabled` so the CC-ALF pass is gated on its OWN §7.3.7 slice flags instead of the chroma-ALF ones (a slice can run CC-ALF on a component whose chroma ALF is off).
  - Triage aids: `triage_dbg` dump files are now `ours_cvs<K>_poc<N>.yuv` (multi-CVS corpus streams overwrote each other's POC-0 dumps), and the env hooks `H266_DBG_NO_CCALF` / `H266_DBG_NO_CHROMA_ALF` / `H266_DBG_ALF_CTB` stage-kill or trace the ALF pass for oracle diffing.

- round 447: **the affine non-merge (AMVP) gate in the stream walker is DISSOLVED — and dissolving it exposed two systemic conformance defects the gate had masked.** (1) **§7.3.11.5 cascade order**: the non-merge dispatchers read/emitted the affine pair BEFORE `inter_pred_idc` while the listing puts `inter_pred_idc` first, and the `sym_mvd_flag` presence condition was missing its explicit `!inter_affine_flag` term — both sides mirrored the same divergence, so round-trips passed while every conforming affine-enabled ≥16×16 non-merge CU on a B slice desynced (the reason the corpus' affine rows were UNSUPPORTED-at-first-affine-CU instead of failing: the old reconstruction refusal fired before the desync could surface). (2) **§7.4.3.7 PH inferences**: absent `ph_bdof_disabled_flag` / `ph_dmvr_disabled_flag` / `ph_prof_disabled_flag` now infer `1 − sps_*_enabled_flag` (or 1 under control-present with the block absent) and an absent `ph_mvd_l1_zero_flag` infers 1 — previously all defaulted to "enabled", running PROF on streams whose SPS never enabled it. The walker hookup itself (`reconstruct_leaf_cu_inter_affine_amvp_walker`) re-shapes the parsed per-CP MVDs (§7.4.11.6 eqs. 173 – 176 AMVR left-shift), drives the standalone §8.5.5.5/§8.5.5.7 reconstruction, adds the §8.5.8 residual without re-running the §8.7.5.2 LMCS map, broadcasts the §8.5.5.9 per-4×4 sub-block MV grid into the motion field, and skips the HMVP update per §8.5.2.16.
- round 447: **§8.8.3 deblocking — the §8.8.3.5 boundary-strength derivation is now the full cascade and §8.8.3.4 sub-block boundaries are filtered.** New per-4×4 `DeblockMvGrid` (pred flags, resolved reference POCs per NOTE 1, unrefined MVs per the §8.5.1 NOTE) feeds the motion-difference `bS = 1` arms (reference-set mismatch, MV-count mismatch, ≥ half-luma component difference incl. the same-reference bi-pred straight/crossed double test), plus the CIIP `bS = 2` arm, the MODE_IBC mode-difference and BV-difference arms. Affine / sub-block-merge CUs carry `NumSbX/Y` so their interior 8-grid edges filter with the §8.8.3.4 maxFilterLength cascade (5 on TB edges, 1 within 4 of one, 2 on the first/last 8-grid edge, else 3) and the eqs. 1229 / 1230 / 1240 / 1241 `Min(5, …)` caps apply at CU edges adjoining sub-block CUs. Multi-TB CUs (> MaxTbSizeY) carry a per-64-tile CBF map (`Tu64CbfMap`) so the tu-coded arm reads the PER-TB flag at each edge and the interior 64-line TB edges (luma 7/7, chroma 3/3 at the 32-chroma line) are filtered — previously the whole interior of a 128-wide CU went unfiltered and its CU edges over-filtered off a CU-wide CBF OR.
- round 447: **§8.5.6.6.2 default-weighted bi-prediction now composes the HIGH-PRECISION per-list arrays (eqs. 978 – 981)** — the translational and affine bi-pred paths previously rounded each list to final precision and then averaged (`(a + b + 1) >> 1`), double-rounding every fractional-MV bi-pred block (+1-biased half the time). `predict_luma_block_bipred_bcw` / `predict_chroma_block_bipred_bcw` now run their per-list MC at BitDepth + 6 (`predict_chroma_block_high_precision` is new) and blend per eq. 980 (`>> shift2`) / eq. 981 (`>> (shift1 + 3)` with `offset3`); the affine bi path gets `predict_luma_block_affine_prof_hp` (PROF-refined intermediates) and a per-sub-block HP chroma driver. Validated with black-box affine fixture streams: a 2-frame affine stream decodes byte-exactly end-to-end and `DMVR_B_4` (corpus) flips to byte-exact PASS. Corpus scorecard: 1 P / 14 F / 33 U / 8 E → **2 P / 15 F / 8 U / 31 E** (the 24 former affine-U rows now parse past their first affine CU and hit a later desync — under triage; `AFF_A_2` decodes end-to-end).
- round 447 (tranche 2): **temporal motion, GPM and the optical-flow tools go spec-exact — six black-box single-tool fixture matrices (affine, affine-AMVR, SMVD, MMVD, CIIP, BDOF, PROF) now decode byte-exactly end-to-end.** Root causes, each pinned with staged-encoder fixtures against an independent black-box decoder: (1) **§8.5.2.12 collocated MVs** — the temporal export now resolves per-4×4-cell reference POCs (`MotionField::ref_pocs`) so eq. 598 `colPocDiff` reads the collocated block's OWN reference distance (previously a forced equal-distance shortcut disabled the eqs. 601 – 605 scaling on every hierarchical picture), the both-lists arm implements `listCol = LX` under `NoBackwardPredFlag` / `LN` with `N = sh_collocated_from_l0_flag` (previously always L0), and **§8.5.2.15** is the real eqs. 611 – 615 mantissa/exponent rounding (previously integer-pel truncation, wrecking every fractional collocated MV). (2) **§8.5.5.6 fourth corner** — bottom-right position only, no centre fallback, no AMVR rounding, no ≤ 32-area gate. (3) **§7.3.11.7 GPM presence** — the V4 `regular_merge_flag` GPM arm carries NO `cu_skip_flag` / `MaxNumGpmMergeCand` terms (a GPM-eligible SKIP CU desynced every GPM wire), and `ciip_flag`'s parse/inference conditions now match §7.4.12.7. (4) **GPM reconstruction** — per-partition §8.5.6.3 HP predictions at the CU's PICTURE-ABSOLUTE origin (the scaffold anchored reads at (0,0)), eq. 1016 blending on real intermediates, the §8.5.7.3 eqs. 1017 – 1050 per-4×4 sType motion storage, the §7.3.11.10 residual decode (previously dropped), and no HMVP update. (5) **§8.5.6.3.2 PROF/BDOF borders** — integer sample fetch at the fraction-rounded position (previously interpolated/replicated), and **§8.5.6.1 eqs. 888/889** — BDOF runs per ≤16×16 sub-block with per-sub-block borders. (6) **DMVR MC** — every read bounded by the eqs. 926/927 (+§8.5.6.3.4) window anchored at the UNREFINED MV, realised via bounded reference patches; the 1×1 case unified into the sub-block walk.
- round 447 (tranche 3): the historical `predict_luma_block_bipred` / `predict_chroma_block_bipred` helpers delegate to the §8.5.6.6.2 high-precision composition, closing the last final-domain `(a + b + 1) >> 1` averager (the SbTMVP per-8×8-sub-block bi-pred MC still used it) — the SbTMVP single-tool fixture matrix now decodes byte-exactly end-to-end.
- round 443: **V4 publication erratum GENERALIZED — every §8.7.4.5 MTS table body is printed transposed; the inverse DST-VII ran in the wrong orientation at every size**. The r440 32-point finding resolves into the same body-transposition class r440 established for the §8.7.4.3 LFNST matrices: the equations declare `transMatrix[ m ][ n ]` with `m` the transformed-sample position and `n` the coefficient index (visible in the Recommendation's own text — eq. 1179 declares `transMatrixCol0to15[ m ][ n ] with m = 0..15, n = 0..63` over a printed 64×16 body, and the eq. 1183 / 1184 reflections index the first axis with `47 − m` / `63 − m`, m up to 63), while every printed body carries `n` as the printed row. The DCT-II path already read the bodies transposed (`dct_ii_entry`'s `[ n ][ m ]` — byte-exact across the whole external corpus); the eq. 1178 DST-VII / DCT-VIII multiply did not, so every DST-VII TB (explicit MTS, implicit MTS, ISP, SBT) reconstructed through the transposed kernel — asymptomatic for the symmetric DCT-VIII, wrong for DST-VII. `apply_matrix` and the 32-point split-table multiply now index `printed[ j ][ i ]`; the r440 `DST_VII_32_ROWS_16_31` / `DCT_VIII_32_ROWS_16_31` derived constants are retired (under the corrected reading the printed Col0to15 ∥ Col16to31 pair IS the complete inverse — the r440-derived DST-VII rows were the never-used high-frequency basis). Pinned by `dst_vii_first_basis_is_monotone` (the response to a lone DC coefficient rises monotonically — true of every printed row 0, false of every printed column 0), the folded-index one-kernel consistency tests, near-orthogonality of the transposed reading, and black-box fixture streams (explicit + implicit MTS at 8-bit and 10-bit) decoding sample-exactly against an independent decoder.
- round 443: **§9.3.2.2 initType column selection for the coding-tree + residual context bundles — every P/B slice previously initialised these CABAC contexts from the I-slice rows**. `TreeCtxs` (split_cu / split_qt / mtt_split_vertical / mtt_split_binary / intra_luma_mpm) and `ResidualCtxs` (sig / sb_coded / gtx / par / last-prefix / CBFs / cu_qp_delta_abs / chroma-QP-offset / joint-CbCr / transform-skip / TS coeff-sign) now carry ONLY the active initType's models (`init_contexts_for_type` slices the initValue tables' 3-way column split), so the walkers' plain-`ctxInc` indices are the spec ctxIdx on every slice type; the leaf reader's intra-family elements (bdpcm luma/chroma flags + dirs, MIP flag, MRL index, ISP mode/split, MPM flag, not-planar, chroma_pred_mode) gain the per-site initType offsets the inter-family reads already had. `non_inter_flag` contexts (Table 63) land in `TreeCtxs` for the §7.3.11.4 `ModeTypeCondition == 2` read. Corpus effect (with the erratum + TS/BDPCM entries below): the r440 "22 inter-picture desyncs" scorecard moves 1 P / 8 F / 26 U / 22 E → **1 P / 11 F / 34 U / 10 E** — the desync cluster's intra pictures decode, `DMVR_B_4` reaches 10 of 11 pictures byte-exact, `MIP_A_3` / `CCLM_A_2` luma planes go byte-exact, and 12 streams progress to the named affine-non-merge / inter-multi-TB feature gates.
- round 443: **§7.3.11.12 transform-skip residual — the gtX cascade's RemCcbs budget is checked once per coefficient, not per flag**. The spec's second pass admits a coefficient while `RemCcbs >= 4` and then reads its whole `j = 1..4` `abs_level_gtx_flag` cascade; the reader's additional per-flag budget break skipped wire bins whenever the budget ran out mid-cascade, desyncing any busy TS sub-block (root-caused on a black-box fixture where one level parsed −8 against a wire −10). Also **§7.4.12.5 BDPCM transform-skip inference on the dual-tree-chroma TU path**: an absent `transform_skip_flag` on a BDPCM-chroma TB is inferred 1 — the DUAL_TREE_CHROMA reader ran such TBs through regular `residual_coding()` (the single-tree paths got this inference in r440), desyncing at the first BDPCM-chroma CU of a dual-tree wire.
- round 443: **IBC on foreign dual-tree wires — §7.3.11.10 `chromaAvailable`, the §8.4.3 INTRA_DC collocated-mode substitution, and the Table 82 `general_merge_flag` ctxIdx**. Three fixes root-caused on black-box IBC fixture streams: (1) the MODE_INTER / MODE_IBC `transform_unit()` reader treated `chromaAvailable` as "SPS has chroma" — on the DUAL_TREE_LUMA walk an IBC CU has no chroma (`chromaAvailable = treeType != DUAL_TREE_LUMA && sps_chroma_format_idc != 0`), so every coded dual-luma IBC CU consumed two spurious chroma-CBF bins and mis-gated its luma CBF, desyncing the slice; (2) a parsed MODE_IBC CU now stamps INTRA_DC on the parse-time luma-mode grid (like the r431 palette arm) so the §8.4.3 chroma DM and §8.7.4.1 eq. 1157 LFNST derivations of collocated DUAL_TREE_CHROMA CUs read the substituted mode instead of INTRA_PLANAR; (3) `general_merge_flag` (Table 82 — ONE context per initType) was indexed with the 3-per-initType stride of its neighbours, landing P slices on the B column. IBC fixtures (8-bit + 10-bit, CTU 64 / 128, with and without AMVR) decode byte-exactly; `IBC_A_2` moves from the spurious-BV error to the inter multi-TB feature gate.
- round 443: **§7.3.11.9 multi-TB tiling — inter AND intra CBs above `MaxTbSizeY` parse and reconstruct**. The `transform_tree()` MaxTbSizeY halving recursion (vertical-first on the longer oversized dimension) now runs on both residual paths: each ≤MaxTbSizeY leaf reads its own §7.3.11.10 chroma CBFs, an always-present `tu_y_coded_flag` (the `CbWidth/CbHeight > MaxTbSizeY` presence arm), the once-per-CU `cu_qp_delta` / `cu_chroma_qp_offset` (the same >64 arm opens their gates at the first TU regardless of CBFs), a per-TU `tu_joint_cbcr_residual_flag` (intra: either-CBF gate; inter: both), and per-TB residual walks (tiled luma TBs never carry `transform_skip_flag` — one dim is the 64-sample half, above the 32-sample MaxTsSize cap; the ≤32 chroma TBs keep their TS gate). Reconstruction adds each TU's residual at its offset — the intra path recurses per tile with a synthetic ≤MaxTbSizeY CU so the §8.4.5.1 eq. 248 – 250 per-transform-block prediction runs at tile dims with per-tile availability marking, and per-tile deblock records carry the per-TB coded flags §8.8.3.2 wants. Validated against a black-box multi-frame fixture whose 128×128 inter CUs decode byte-exactly; corpus effect: the 12-stream inter-multi-TB gate and the intra-128 gate dissolve — 8 streams progress to the affine-non-merge gate, 5 to deeper (post-tiling) desyncs under triage.
- round 443: **§7.3.11.4 local dual tree (SCIPU) — `ModeTypeCondition`, `non_inter_flag`, DUAL_TREE_LUMA subtrees and the single chroma leaf are live in the single-tree walker**. The §7.4.12.4 `ModeTypeCondition` runs at every resolved split (the area-64 QT/TT and area-32 BT arms → MODE_TYPE_INTRA; the area-64-BT / area-128-TT 4:2:0 arms and the width-8-BT-VER / width-16-TT-VER arms → `1 + (sh_slice_type != I)`, reading `non_inter_flag` on P/B slices with the eq. 1552 ctxInc off the parse-time MODE_INTRA grid and the Table 63 contexts). A `modeType == MODE_TYPE_INTRA` subtree walks its CUs as DUAL_TREE_LUMA (luma-only — the §7.3.11.5 prologue honours the modeType presence conditions and §7.4.12.5 inferences for `cu_skip_flag` / `pred_mode_flag` / `pred_mode_ibc_flag`), then the SAME region parses exactly one DUAL_TREE_CHROMA `coding_unit()` (all §6.4.1 – §6.4.3 splits are disallowed under `treeType == DUAL_TREE_CHROMA && modeType == MODE_TYPE_INTRA`, so no split bin exists) with the §8.4.3 collocated-centre DM, the §8.4.4 CclmEnabled collapse, and the §8.7.1 collocated-centre `QpY`. A `non_inter_flag == 0` subtree walks MODE_TYPE_INTER with the §6.4.2 / §6.4.3 area-32-BT / area-64-TT prohibitions. Reconstruction dispatches per CU on the parsed treeType (chroma-leaf CUs run the dual-chroma path; DUAL_TREE_LUMA CUs the luma-only pipeline with luma-only IBC bookkeeping). Root-caused from the r440 fixture matrix's one persistently-desyncing class; black-box single-tree fixtures (two content classes, CTU 64 / 128, ±TS) decode byte-exactly.
- round 443: **§8.5.1 eqs. 456 / 457 DMVR sub-block dims** — `sbWidth/sbHeight = cbWidth/cbHeight ÷ numSbX/Y`, not a hard-coded 16: a bottom-edge 16x8 / 8x16 DMVR CU previously overran the picture (the `SMVD_A_2` BDOF out-of-bounds error) and refined/blended with the wrong sub-block geometry.
- round 443: **triage aids** — `H266_DBG_CU` lines carry `bdpcm` / `ts` (luma) and `bdpcmC` / `tsCb` / `tsCr` (dual-tree chroma) markers plus an `IBC` per-CU line (merge flag, candidate index, final BV, MVD, AmvrShift), and `H266_DBG_IBC` dumps the §8.6.2.2 candidate list when the §8.6.2.1 BV-conformance check fires.
- round 440: **V4 publication erratum — §8.7.4.5 32-point DST-VII / DCT-VIII sub-tables**. The 2026-01 edition prints the eq. 1191 / 1198 `transMatrixCol16to31` tables as the *top-right block* of the full kernel (output rows 0..15 at coefficient columns 16..31) while eqs. 1190 / 1197 place them at output rows 16..31 — read literally, the assembled 32×16 inverse matrix is far from orthogonal (basis cross-correlations up to ~76 % of a column norm) and 32-point MTS TBs reconstruct garbage. The output rows 16..31 are derived mechanically from the Recommendation's own printed data: the 512 printed entries of each kernel are mutually consistent as one folded-index value table (`(2m+1)(n+1) mod 130` for DST-VII, `(2m+1)(2n+1) mod 260` for DCT-VIII) covering every index, and the new `DST_VII_32_ROWS_16_31` / `DCT_VIII_32_ROWS_16_31` constants follow from the same mapping (for the symmetric DCT-VIII kernel this is exactly the transpose of the printed block). `apply_dst_vii_32` / `apply_dct_viii_32` now select those rows; derivation + near-orthogonality tests (`dst_vii_32_rows_16_31_derivation`, `dct_viii_32_rows_16_31_derivation`, `mts_32_point_matrices_near_orthogonal`) pin the resolution from the printed sub-tables alone.

- round 440: **V4 publication erratum — §8.7.4.3 LFNST matrices are printed transposed**. Every `lowFreqTransMatrix` sub-block in the 2026-01 edition carries the *input* (coefficient) index as the printed row and the *output* index as the printed column — the transpose of the `[m][n]` layout the equations declare. Read literally, the assembled 48×16 matrices have basis-column norms 33..46076 (a 128-scaled kernel's true columns all sit at ~16384) and LFNST-coded conformance TBs reconstruct garbage. The `lfnst_matrices.rs` statics stay byte-for-byte as printed; the eq. 1176 multiply in `lfnst_1d` now indexes them transposed (`M[i][j] = stacked[16·(i >> 4) + j][i & 15]`), which makes all sixteen matrices near-orthogonal — pinned by `lfnst_matrices_near_orthogonal` (norms within ~1 %, cross terms ≤ 183).

- round 440: **ISP transform-unit conformance — spec-ordered per-partition reads, the missing ISP `lfnst_idx`, per-partition implicit-MTS / LFNST reconstruction, and the Table-132 `lfnst_idx` ctxInc tree arm**. Corpus-driven fixes to the §7.3.11.9 / §7.3.11.10 ISP walk, which the whole-stream corpus never exercised (this crate's encoder does not emit ISP): (1) `decode_transform_unit_isp` now reads every element inside its own partition's `transform_unit()` in syntax order — `cu_qp_delta` fires in the first TU whose CBFs open the gate (it was deferred to a post-loop tail after every partition's `residual_coding()`, desynchronising CABAC the moment a QG-armed ISP CU carried residuals), the last partition's TU reads chroma CBFs → `cu_qp_delta` → `cu_chroma_qp_offset` → `tu_joint_cbcr_residual_flag` → its luma residual → the chroma TBs, and the chroma TBs gain their §7.3.11.10 `transform_skip_flag` reads. (2) The §7.3.11.5 `lfnst_idx` read now happens on ISP CUs too (it was skipped entirely — missing bins): the presence gate scales the CB dims by `NumIntraSubPartitions` along the split direction and the `LfnstDcOnly` term is bypassed per the `(ISP != NO_SPLIT || LfnstDcOnly == 0)` arm, with the §7.3.11.11 flags accumulated across every partition + chroma `residual_coding()`. (3) `lfnstNotTsFlag` now includes the chroma transform-skip terms on both the ISP and single-TB paths. (4) ISP reconstruction stops hard-coding DCT-II: per §8.7.4.1 an ISP TB has `implicitMtsEnabled = 1`, so `lfnst_idx == 0` selects the eqs. 1167 / 1168 DST-VII kernels per partition dimension while `lfnst_idx > 0` pins DCT-II and routes the partition through the §8.7.4.2 inverse LFNST (new `apply_inverse_lfnst_remap` — the §8.4.5.2.7 wide-angle remap runs on the CU dims for ISP luma per the §8.4.5.2.7 `nW/nH` derivation, the eqs. 1158 – 1161 sizes keep the partition dims). (5) The `lfnst_idx` bin-0 ctxInc honours the Table 132 `(treeType != SINGLE_TREE) ? 1 : 0` arm (it was hard-wired to the SINGLE_TREE value on the dual-tree luma walk). Verified against the corpus oracle: `8b420_A_2`'s first CTU quadrant — previously diverging at its first ISP CU — now reconstructs cleanly through the ISP + LFNST CUs.

- round 440: **single-tree intra conformance — the missing `cclm_mode_flag` read, MIP / BDPCM transform units, and the BDPCM transform-skip inference**. Root-caused with locally-built single-tool fixture streams (a staged black-box encoder produces them; an independent black-box decoder is the oracle): (1) the single-tree intra chroma derivation never read `cclm_mode_flag` — on a SINGLE_TREE walk the §8.4.4 `CclmEnabled` derivation collapses to `sps_cclm_enabled_flag`, so every single-tree intra CU with chroma desynchronised CABAC on wires that code CCLM (this also covers intra CUs inside P/B slices); the read + `cclm_mode_idx` + Table 20 mode mapping now run before `intra_chroma_pred_mode`. (2) The MIP and BDPCM arms of `decode_intra_body` returned before the §7.3.11.10 `transform_unit()` reads — every MIP / BDPCM CU with coded residual desynchronised the bin stream; both arms now fall through to the chroma derivation + TU reads. (3) A BDPCM TB routes through `residual_ts_coding()`: the absent `transform_skip_flag` is inferred 1 per §7.4.12.5 (the intra path treated it as 0 and ran regular `residual_coding()`), on luma, Cb and Cr.

- round 440: **dual-tree CTB-128 conformance — §8.4.4 64-grid `CqtDepth` threshold, §7.3.11.2 implicit-QT `cbSubdiv` seed + CTU-level QG declaration, and the PH partition-constraints override**. (1) `cclm_enabled_64_grid` compared the walker's CTB-rooted `cqt_depth` against the pre-r434 node-local 0, so under a 128 CTB the `CqtDepth > CtbLog2SizeY − 6` arm was true for every chroma CB and `cclm_mode_flag` was read where the §8.4.4 derivation says 0 — the comparisons now run against `depth64 = CtbLog2SizeY − 6`. (2) The component walk of an implicit-QT node seeded `cbSubdiv = 0`, re-declaring a quantization group at every 64-node; §7.3.11.2 carries `cbSubdiv = 2 · cqtDepth` into `coding_tree()` and performs the QG declaration at the implicit levels — with `CuQpDeltaSubdiv = 0` wires this read one spurious `cu_qp_delta` per node. Both seeds are fixed and `decode_dual_tree_node` performs the §7.3.11.2 QG declaration. (3) The §7.3.2.8 `ph_partition_constraints_override_flag` block was parsed and dropped; the stream driver now builds the §7.4.3.8 picture-level effective constraint set (per-section replacement, gated on `ph_intra/inter_slice_allowed_flag`) and installs it via `CtuWalker::set_partition_constraints`, so every §6.4.1 – §6.4.3 allowed-split derivation (split-bin presence and ctxIncs) runs on the effective values. Corpus effect of the r440 conformance batch (this + the two erratum entries + the ISP and single-tree entries): the 46-stream "CTC-toolset desync" family is dissolved — the scorecard moves from 0 P / 2 F / 8 U / 46 E to 0 P / **8 F** / 26 U / 22 E, where the 8 FAIL streams (`RAP_A_1`, `MTS_A_4`, `MIP_A_3`, `LFNST_A_4`, `ALF_C_3`, `CCLM_A_2`, `CodingToolsSets_A_2/C_2`) decode end-to-end with localized plane divergences and the 26 UNSUPPORTED rows are precise named feature gates (affine non-merge in the stream walker, inter multi-TB residual tiling, per-slice loop-filter divergence, subpictures, 4:2:2/4:4:4, explicit WP).

- round 440: **§8.8.3.6.4 chroma deblock QPs + §8.7.1 dual-tree chroma `QpY`**. Two corpus/fixture-driven conformance fixes in the chroma quantization plumbing: (1) the chroma deblock thresholds averaged the two CUs' `QpY` plus a plane-level offset; §8.8.3.6.4 defines `QpP` / `QpQ` as the per-TB `Qp′Cb` / `Qp′Cr` (or `Qp′CbCr` when the TB's `TuCResMode == 2`) — the ChromaQpTable-mapped values with the eqs. 1147 / 1148 PPS / SH / CU additive offsets — averaged in the `− QpBdOffset` domain (eq. 1343). `DeblockCu` now carries per-component `qp_c: [Cb, Cr, CbCr]` + the `TuCResMode == 2` marker (decode-side records computed via `CtuWalker::deblock_chroma_qps`; encoder-side designs keep the identity arm via a sentinel, their SPS derives an identity table). (2) On a DUAL_TREE_CHROMA CU, §8.7.1 sets `QpY` to that of the luma CU covering the CB-centre luma location — the chroma tree previously dequantised (and recorded deblock QPs) at the plain slice QP, diverging whenever the collocated luma QG carried a `cu_qp_delta`. Black-box fixture matrix (single-tool + CTU 32/64/128 dual-tree sweeps at QP 22..42): all byte-exact.

- round 440: **§8.4.5.2.14 CCLM neighbour-array bound — `CodingToolsSets_A_2` is the first fully byte-exact corpus stream**. The T-CCLM top-right / L-CCLM below-left collection extended up to `nTbW + nTbH` (resp. `nTbH + nTbW`) neighbour cells; the Recommendation's neighbour array only reaches `p[0..2*nTbW − 1][−1]` / `p[−1][0..2*nTbH − 1]` — the numTopRight probe runs `x = nTbW..2*nTbW − 1` (at most nTbW extension cells) and eq. 361's `Min(numTopRight, nTbH)` caps the *use*, not the probe. On tall T-CCLM TBs (`nTbH > nTbW`, and mirrored for wide L-CCLM TBs) the oversized array shifted `numSampT` and with it every eq. 364-driven pick position, selecting the wrong 4-point model. Root-caused on `CodingToolsSets_A_2`'s first divergent CB (an 8×16 T-CCLM CB at a CTU-row boundary) by hand-checking the eqs. 390 – 403 model derivation against the dumped picks (`H266_DBG_CCLM=x,y` — new debug aid). Scorecard: **1 PASS** / 7 FAIL / 26 U / 22 E — `CodingToolsSets_A_2` decodes both pictures byte-exactly on all three planes.

- round 440: **corpus-triage debug aids** — `H266_DBG_TB=x,y` dumps the single-TB intra luma pipeline state (parsed levels, prediction, residual slices) for one CU plus per-slice tool-state / PH-state lines, `examples/sps_dump.rs` prints a stream's full SPS tool-flag set for corpus family diffing, and `examples/decode_dump.rs` decodes any Annex-B file to raw YUV for oracle diffing against locally-built fixture streams.

- round 437: **§8.4.5.2.14 CCLM neighbour availability — the numTopRight / numLeftBelow extensions probe §6.4.4 per cell**. The T-CCLM top-right and L-CCLM below-left neighbour extensions read the chroma plane with only a picture-bounds cap, so a dual-tree chroma walk (which lags the picture) pulled NOT-YET-DECODED cells (initial-fill grey) into the 4-point model selection — a wrong α/β for any CCLM CB near the walk frontier. `cclm_chroma_neighbours` now takes a per-cell availability probe (decode-order `avail_chroma` mask + the r429 tile / WPP region gates) and stops each extension at the first unavailable cell, matching the spec's numTopRight / numLeftBelow loops. On `CodingToolsSets_A_2` this removes the dominant chroma error family (first divergent CB now traces to a pre-existing neighbour-edge class, under investigation). Debug aid: `H266_DBG_NO_LF` skips the in-loop filter stack so raw reconstruction can be oracle-diffed away from filtered edges.

- round 437: **>8-bit decoding enabled end-to-end + four cross-cutting conformance fixes (§8.4.2 MPM positions, §8.7.3 Qp′ domain, JCCR qP selection, §8.8.3 chroma-tree edges + chroma 8-grid)**. The stream driver's 10-bit fail-fast gate is gone — the output `PictureBuffer` allocates at the SPS bit depth and the JVET triage hashes >8-bit output as 2-byte little-endian. Fixes found by driving the corpus with a black-box reference decoder as a sample-level oracle: (1) **§8.4.2 MPM candidate positions** — the parse sampled both neighbour modes at the §9.3.4.2.2 ctxInc cells `(xCb − 1, yCb)` / `(xCb, yCb − 1)`; the spec's candidates live at `A = (xCb − 1, yCb + cbHeight − 1)`, `B = (xCb + cbWidth − 1, yCb − 1)` — new `CuNeighbourhood::mpm_left/mpm_above` sampled at the corner cells (§6.4.4-region-gated) while the ctxInc cells stay put. This was the r434 "mode 11 vs ours 7" divergence: with identical parsed bins the corrected candidate list yields the reference modes, and `CodingToolsSets_A_2` decodes its full LUMA plane byte-exactly on both pictures. (2) **§8.7.3 dequant runs in the Qp′ domain** — every walker dequant site passed QpY / QpC *without* `QpBdOffset` (invisible at 8-bit, a 12-step QP error at 10-bit); all six sites now pass `Qp′ = Qp + QpBdOffset` and `DequantParams` applies the eq. 1141 / 1144 clips internally (`qp_prime_ts_min` field carries the §7.4.3.4 eq. 61 TS floor); the intra chroma site also folds the CU's QG delta into the QpY input (eqs. 1134 / 1135). (3) **JCCR qP selection (eqs. 1135 – 1139)** — a joint-Cb-Cr TB dequantised at Qp′CbCr unconditionally; the joint QP applies ONLY to `TuCResMode == 2`, modes 1 / 3 use the coded component's own Qp′Cb / Qp′Cr (both intra and inter JCCR sites). (4) **§8.8.3 chroma deblocking** — on dual-tree slices the chroma edges now derive from the CHROMA coding tree (`deblock_cus_chroma` records pushed by every chroma-tree CU; `apply_deblocking_clipped` takes an optional chroma-record list), and the §8.8.3.1 "8×8 sample grid of the chroma component" exclusion tests the edge position in CHROMA samples (the old gate used luma units — half the spec grid); the four deblock filter kernels also stop hardcoding `bd = 8` (the plane's own bit depth reaches eqs. 1276 – 1279 / 1345 – 1348), and `apply_dmvr` passes the reference plane's bit depth into the §8.5.3 refinement. All 46 encoder corpus wires re-validated byte-exact through an external black-box decoder after the deblock changes. Scorecard motion (r434 → r437): 54 U + 2 E → **2 FAIL (bin-exact, localized recon divergence — `CodingToolsSets_A_2` luma now byte-exact) + 8 U (named tools: subpictures, 4:2:2/4:4:4, WP, intra multi-TB) + 46 E** — the 46 errors are the CTC-toolset streams which now DECODE (previously gated on 10-bit) and expose a shared desync family; per-stream notes live in the tracked baseline. New `examples/triage_dbg` decodes one corpus stream against its `.opl` with optional plane dumps; `H266_CONFORMANCE_FILTER` restricts the triage run; `H266_DBG_CU` / `H266_DBG_IGNORE_EOS` are decode-side debug switches.

- round 437: **BitDepth-parametric picture planes — the reconstruction pipeline stores `u16` samples at the SPS bit depth**. `PicturePlane` now carries `samples: Vec<u16>` plus an explicit `bit_depth` (8..=16), absorbing the former `PicturePlane16` / `PictureBuffer16` twins (`filled_bd` / `yuv420_filled_bd` construct at depth; `reconstruct_tb_into` writes the §8.7.5.1 eq. 1426 `Clip1(pred + res)` with no narrowing at any depth). The BitDepth-specialized 8-bit arms are generalized to the spec derivations: the §8.5.6.6.2 per-list closing clamp (`shift1 = Max(2, 14 − BitDepth)`, eqs. 978/979) and the eq. 981 BCW blend clip in `inter` / `affine` / the walker's plane blends, the §8.5.6.3 H-pass `>> Min(4, BitDepth − 8)` + integer-pel `<< (14 − BitDepth)` lift on the clipped luma / chroma / affine MC paths (the HP paths already carried them; the duplicate `_u16` tap helpers collapse into the primary ones), the §8.5.6.4 PROF driver's `dILimit` / clamp at the plane depth, the eq. 1016 GPM re-lift (`<< shift1` instead of `<< 6`), and the SAO / ALF / deblock / palette / IBC / LMCS writes clip at `Clip1(BitDepth)` (the LMCS picture maps and BDPCM/TS in-place reconstruction drop their `<< up` 8-bit-plane workaround and operate on full-depth samples). The JVET conformance harness hashes 8-bit output as 1 byte/sample and >8-bit as 2-byte little-endian per the corpus convention. Behaviour at `bit_depth == 8` is byte-identical — the whole-stream corpus and every reconstruction pin hold unchanged.

- round 434: **deblocking parameter inheritance (§7.4.8 / §7.4.3.5) — PPS-level β / tC offsets now reach the filter**. The PPS parser previously discarded `pps_luma_beta_offset_div2` / `pps_luma_tc_offset_div2` and the four chroma offsets (now stored on `PicParameterSet`, with the §7.4.3.5 chroma-inherits-luma arm when `pps_chroma_tool_offsets_present_flag == 0`), and a slice without its own deblocking parameters left every offset at 0 and the filter enabled — mis-filtering any wire with non-default PPS deblocking offsets or a PPS-level disable. The slice-header parser now applies the §7.4.8 inheritance chain (embedded-PH values when `pps_dbf_info_in_ph_flag` routes them there, else PPS values, including `pps_deblocking_filter_disabled_flag`), the SH-carried chroma offsets inherit the luma pair when the PPS chroma-tool gate is off, and the stream driver folds separate-PH-NAL deblocking parameters into slices the same way (`PhDeblockingParams` is now `Copy`).

- round 434: **dual-tree coding-tree walk rebuilt — spec bin order (interleaved), §7.4.12.4 picture-boundary inferred splits, implicit-QT cqtDepth seed, luma-tree QG arming, and the §7.3.11.10 chroma-tree cu_qp_delta fix**. The dual-tree path previously batched ALL split bins of a component tree before any leaf's `coding_unit()` bins (the §7.3.11.4 recursion interleaves them — the r412 finding, fixed then only for single tree) and CLIPPED boundary nodes to the picture instead of walking the full node square with inferred (bin-less) splits — both desynced every real dual-tree wire (all JVET conformance streams are dual-tree intra). New `walk_dual_tree_component` mirrors the single-tree iterative walk for DUAL_TREE_LUMA / DUAL_TREE_CHROMA: per-tree §6.4.1 – §6.4.3 constraints and neighbour maps, boundary `split_cu_flag` / `split_qt_flag` inference + implicit-BT `depthOffset`, out-of-picture child skipping, `cqtDepth` seeded with the §7.3.11.2 implicit-QT levels, luma-tree §7.3.11.4 quantization-group declarations (with the §8.7.1 eq. 1120 QpY fold + per-CU QpY map commits — the dual-tree walk never armed QGs before), the parse-order grid/palette/luma-mode commits per leaf, and an incrementally-built `MttSplitMode` log feeding the §8.4.4 CclmEnabled 64-grid derivation (ancestor splits + already-decoded chroma CBs + the current CB). Also per §7.3.11.10 the DUAL_TREE_CHROMA transform unit no longer reads `cu_qp_delta_abs` (gated `treeType != DUAL_TREE_CHROMA`; the read desynced every dual-tree wire with `pps_cu_qp_delta_enabled_flag = 1`). JVET triage: `CodingToolsSets_A_2` now consumes both pictures bin-exactly to `end_of_slice_one_bit` (verdict moves E → F: a localized reconstruction divergence remains, first at an 8x4 planar CU corner), and the remaining 8-bit streams progress deeper before desyncing.

- round 434: **intra joint Cb-Cr (§7.3.11.10 / §8.7.2) — parse + reconstruction on all three intra TU paths**. `tu_joint_cbcr_residual_flag` now parses on the single-tree intra TU, the ISP trailing TU and the DUAL_TREE_CHROMA TU (previously all three surfaced `Unsupported`), with the §7.3.11.10 Cr-block suppression (`!(tu_cb_coded_flag && tu_joint_cbcr_residual_flag)` gates the Cr transform-skip flag AND its residual coding) and the §7.4.12.11 `TuCResMode` derivation. Reconstruction: new `add_intra_joint_cbcr_residual` — both chroma predictions are written first, then the single coded TB is dequantised at the §8.7.1 joint QP (ChromaQpTable index 2, `pps_joint_cbcr_qp_offset_value + sh_joint_cbcr_qp_offset + CuQpOffsetCbCr` from the §7.4.10.6 JOINT offset list), run through the transform-skip / BDPCM-chroma / chroma-LFNST (dual-tree, eq. 1157 mode) arms, and both components' residuals derive via the §8.7.2 eqs. 1130 – 1132 sign/shift rules (`ph_joint_cbcr_sign_flag`), with §8.7.5.3 chroma residual scaling applied to both. JVET triage: the four 8-bit 4:2:0 streams (`8b420_A_2`, `8b420_B_2`, `CodingToolsSets_A_2`, `CodingToolsSets_B_2`) now parse past every JCCR CU and expose the next family — the dual-tree coding-tree walk batches all split bins before the leaf CU bins (spec order interleaves per §7.3.11.4) and clips boundary nodes instead of running the §7.4.12.4 inferred-split walk.

- round 434: **§7.3.11.11 sub-block SHAPE fix — thin TBs (one dim < 4) no longer desync residual coding**. The scan module hardcoded 4x4 sub-blocks with TB-boundary clipping; the spec's `log2SbW` / `log2SbH` derivation instead stretches the other sub-block dimension for thin TBs with 16+ coefficients (2x8 / 8x2 / 1x16 / 16x1 — `numSbCoeff` stays 16) and uses 2x2 sub-blocks when both dims are small (`numSbCoeff` = 4). New `scan::sb_log2_dims` / `num_sb_coeff`, spec-exact `sb_coeff_dims` / `sb_grid` / `sb_scan_positions` / `coeff_scan_positions`, and every sub-block walk in `residual` (regular + transform-skip) and `residual_enc` (incl. dep-quant trellis inversion and the sign-data-hiding conditioner) indexes by the derived `numSbCoeff` and sub-block dims instead of `*16` / `/4`. Kills the out-of-range panic the JVET triage hit on `8b400_A_2` / `8b420_A_2` (2xN chroma TBs from narrow CUs) — the whole corpus now fails cleanly with named tool gaps: r434 scorecard 0 pass / 0 fail / 56 unsupported / 0 error; next families are intra multi-TB-per-CU tiling and dual-tree-chroma JCCR parse.

- round 434: **stream-level decode driver (`stream::StreamDecoder`) + JVET conformance decode triage with a tracked baseline scorecard**. New `stream` module: Annex-B elementary-stream glue over the CTU walker — parameter-set pools (SPS/PPS by id, ALF/LMCS/scaling-list APS by id with in-order replacement), access-unit assembly (PH NAL, PH-in-SH, multi-slice pictures), §8.3.1 `PicOrderCntVal` (msb-cycle / CLVSS / prevTid0Pic wraparound arms), §8.3.2 RPL resolution against a decoded-picture buffer (STRP exact-POC, LTRP lsb-only match), §8.3.3-style DPB retention from the picture's RPL union, CLVSS handling across concatenated CVSs (IDR always; CRA/GDR at stream start or after EOS), CLVSS-CRA RASL discard, per-slice walker wiring (per-slice reference lists + NumRefIdxActive truncation, collocated selection, ALF CTU-prefix config + APS bindings, LMCS + chroma-residual-scale, explicit scaling lists, CuQpDeltaSubdiv intra/inter arm, the six PH inter-tool switches), and conformance-crop propagation (§7.4.3.5 PPS-window-wins). Fail-fast `Unsupported` gates name the missing tool: >8-bit reconstruction, 4:2:2/4:4:4, explicit weighted prediction, explicit §8.8.1 virtual boundaries (subpictures gate in `begin_slice`). `tests/jvet_conformance.rs` decodes all 56 staged conformance streams, hashes every output picture's cropped planes (in-tree RFC-1321 MD5, no new dependency) against the `.opl` sidecars, and pins a per-stream verdict baseline: **r434 baseline 0 pass / 0 fail / 54 unsupported / 2 error** — families: 10-bit output pipeline (49 streams), residual sub-block panic on the 8-bit RA streams (2), dual-tree-chroma JCCR parse gap (3), 4:2:2/4:4:4 (2). A CI-runnable pin decodes this crate's own encoder output byte-exactly through the driver.

- round 434: **slice-header completion for foreign wires — 56 of 56 JVET FDIS-r1 conformance streams now parse every SPS / PPS / APS / PH / SH through the crate's own parsers**. The stateful slice-header parser drops its "info-in-PH" shortcut assumptions and walks the full §7.3.7 syntax: an embedded `picture_header_structure()` is parsed in FULL through the stateful PH parser (`StatefulSliceHeader::embedded_ph`; the previous lead-only skip desynced every real PH-in-SH wire) with the effective PH projection rebuilt from it; the slice-header `ref_pic_lists()` (§7.3.9, `sh_ref_pic_lists`) with the §7.4.10 `rpl_sps_flag` / `rpl_idx` inferences; the `sh_num_ref_idx_active_override` block plus the §7.4.8 eq. 139 `NumRefIdxActive` derivation (`num_ref_idx_active`); `sh_collocated_from_l0_flag` / `sh_collocated_ref_idx` with their §7.4.8 inferences; and the slice-header-carried `pred_weight_table()` (§7.3.8 via the new `parse_pred_weight_table_sh` — `NumWeightsLN` from `NumRefIdxActive` per §7.4.7 eqs. 144/145). Subpicture-aware slice addressing: `TileScan` now derives the §6.5.1 eq. 23 `NumSlicesInSubpic[]` / `SubpicLevelSliceIdx[]` / `SubpicIdxForSlice[]` lists, and the SH parser resolves `CurrSubpicIdx` from `sh_subpic_id` via the §7.4.3.4 eq. 75 `SubpicIdVal[]` and maps `(CurrSubpicIdx, sh_slice_address)` to the picture-level slice index (`pic_level_slice_idx`) for the entry-point derivation — closing the 2-subpicture streams. SPS: `sps_rpl1_same_as_rpl0_flag` now materialises the §7.4.3.4 inference (list-1 count + candidates mirror list 0); leaving them empty sent every non-IDR slice header down the inline `ref_pic_list_struct` branch and desynced the parse. `PhState` grows `num_ref_entries` / `ph_collocated_*` for separate-PH-NAL callers. New `tests/jvet_conformance.rs` triage harness (docs-corpus-gated): full-stream header walk over all 56 staged conformance bitstreams.

- round 431: **multi-slice-per-picture decode + encode — rectangular and raster multi-slice pictures end-to-end, 136 of 136 corpus streams externally byte-exact**. Decoder: `CtuWalker::continue_slice` walks a picture's next slice on the same walker — fresh CABAC engine + §9.3.2.2 context initialisation at the NEW slice's SliceQpY / `sh_cabac_init_flag` (per-slice QP deltas honoured), the §7.3.11.1 first-CTU-in-slice resets (HMVP / IBC-HMVP / `ResetIbcBuf`, the §9.3.2.1 predictor-palette reset, `FirstCtbRowInSlice`, cleared WPP storage), the §8.7.1 first-QG-predicts-SliceQpY arm, and a re-derived §6.5.1 walk plan from the new `sh_slice_address` — while every picture-level store (reconstruction masks, parse grids, QpY map, deblock records, SAO / ALF pictures, motion field, IBC buffer) carries across. §6.4.4 different-slice availability: rectangular slices intersect the per-CTU region with the slice's bounding CTB rectangle (verified rectangular; multi-slice-per-tile CTU-row slices resolve through the same arm), raster slices are unions of complete tiles (the different-tile arm already blocks every cross-slice neighbour), and the SAO / ALF CTU-prefix availability consults a per-CTB slice map. `pps_loop_filter_across_slices_enabled_flag == 0` gates deblocking (§8.8.3.1 edge exclusion — including combined with across-TILES enabled), SAO (§8.8.4.2 edgeIdx = 0) and ALF (§8.8.5.5 / §8.8.5.6 fetch padding) on slice-map-derived grid lines (a non-line-expressible map surfaces Unsupported, as does per-slice loop-filter parameter divergence — the §8.8 pass runs once per picture). Encoder: `EncoderConfig::slice_per_tile` (rect layout — §7.3.2.5 slice loop with 1x1-tile slices, `sh_slice_address` = slice index), `raster_slice_count` (raster layout — near-uniform tile runs, `sh_slice_address` + `sh_num_tiles_in_slice_minus1` per slice) and `loop_filter_across_slices`; each slice is its own VCL NAL with full per-slice context/predictor/QG re-initialisation, `end_of_slice_one_bit` at its last CTU, and slice-local entry-point lists. Axes (own receive path AND external reference decoder byte-exact): `slices_rect_2x2` / `slices_rect_3x1_qp34` (plane hashes EQUAL to the single-slice tile twins — only the slice structuring differs), `slices_raster_2`, `slices_rect_noxlf_2x2` (slice gating with across-tiles open; plane hash equals the tile-gated twin), `slices_raster_noxlf_3rows_qp45` (deep-QP long filters everywhere but the slice rows), `slices_rect_wpp` (WPP subsets inside each slice), `palette_slices_rect_2x2` (predictor reset per slice). Also fixes a fresh r431 regression the axes caught: the per-CTB slice stamping now happens in `decode_picture_into` so the single-tile walk stamps too (the ALF-prefix availability read unstamped cells and desynced any multi-CTU-row single-tile stream).

- round 431: **encoder palette arm + 5 whole-stream palette axes, 129 of 129 corpus streams externally byte-exact — and the §8.8.3.6.7/.6.8/.6.10 palette-side deblock suppression**. `EncoderConfig::palette` signals `sps_palette_enabled_flag` (+ `sps_min_qp_prime_ts`), and the pipeline palette-codes any CU whose source block draws from a small colour set: exact table colours at ≤ 31 distinct `(Y, Cb, Cr)` triples, the 31 most frequent plus EG5 escape samples quantized at `max(QpPrimeTsMin, cuQp)` at ≤ 37, transform fallback (with the now-mandatory `pred_mode_plt_flag = 0` bin) otherwise. The prepare pass fixes colour content + reconstruction (predictor-independent); the CABAC pass derives the wire-level reuse split from a decoder-mirrored predictor palette carried with the context bundles — per-tile §9.3.2.1 reset, WPP §9.3.2.6/§9.3.2.7 storage/sync — and escape-carrying palette CUs thread `cu_qp_delta` through the shared QG state. The MTT pickers are barred alongside palette (validate(); their trial re-encodes would fork predictor state). External validation surfaced exactly one divergence, root-caused to a missed spec rule: §8.8.3.6.7 forces `nDp`/`nDq` to 0 and §8.8.3.6.8/§8.8.3.6.10 substitute the input samples when the containing CU is palette-coded — the deblocker reads across a palette edge but never modifies palette samples. `DeblockCu` now carries `plt`, every luma/chroma filter arm suppresses palette-side writes, and both the decoder's and the encoder's own deblock application share the rule. Axes (all byte-exact through the crate's own receive path AND the external reference decoder): `palette_screen_128x128` (lossless, predictor reuse across CUs/CTBs), `palette_mixed_256x128` (palette + transform CUs interleaved; the seam exercises the suppression), `palette_escape_64x64_qp30` (34 colours → 31 entries + eq. 442-quantized escapes; the decoded plane pins two non-source values), `palette_tiles_2x2_256x256` (per-tile predictor reset) and `palette_wpp_256x256` (WPP predictor storage/sync) — the last two share one plane hash (lossless content ⇒ only the wire structure differs), pinning that the reset/sync arms reconstruct identically.

- round 431: **palette decode arm live in the CTU walker**. `pred_mode_plt_flag` parses behind its full §7.3.11.5 gate on the intra body (single-tree / DUAL_TREE_LUMA, I and P/B intra branches alike) and on the DUAL_TREE_CHROMA tree (the `16 * SubWidthC * SubHeightC` area arm); a set flag routes into `palette_coding()` with the eq. 184 `LocalDualTreeFlag` derived from the slice type + `sps_qtbtt_dual_tree_intra_flag`. The walker owns the running `PalettePredictor`: predictor maintenance runs in PARSE order (the next palette CU's reuse loop needs it — the walker parses a whole CTU before reconstructing), the §9.3.2.1 reset rides the per-slice/per-tile context re-initialization, and the WPP storage/sync arms (§9.3.2.6 / §9.3.2.7) carry the predictor next to the context-variable tables. Palette CUs thread the in-CU `cu_qp_delta` through the r418 quantization-group state machine unchanged (escape-present CUs read it; escape-free CUs inherit the QG value). Reconstruction (`reconstruct_leaf_cu_palette`) writes the §8.4.5.3 samples straight into the planes — Qp′Y / Qp′Cb / Qp′Cr with the `QpPrimeTsMin` floor for escapes, the SINGLE_TREE chroma pass sampling the luma-resolution index map at `x * SubWidthC` — and commits the walker bookkeeping: deblock records with `intra = false` and no coded TBs (§8.8.3.5 — bS 2 only from an intra neighbour side), `CuPredMode::Plt` on the parse grids (not-intra ⇒ §8.4.2 MPM candidates read PLANAR), and INTRA_DC on the luma-mode grid (§8.4.3 / §8.7.4 collocated-mode substitution). Pins: leaf-reader parse (single-tree + dual-tree-chroma, predictor maintenance visible), walker-level hand-built wires — a 16x16 palette CU reconstructing exact table colours on all three planes, and a quad-split whose four palette CUs propagate the predictor (pure-reuse CU, re-ordered reuse after a new entry, eq. 442 escape dequant at slice QP in luma + subsampled chroma).

- round 431: **§7.3.11.6 `palette_coding()` core — parse, emission mirror, §8.4.5.3 reconstruction math, predictor maintenance**. New `palette` module: the §6.5.3 horizontal / vertical traverse scan arrays (eqs. 25 / 26); `PalettePredictor` (`PredictorPaletteSize[chType]` + `PredictorPaletteEntries[cIdx][i]`, §7.4.12.6) with the §9.3.2.1 reset; `read_palette_coding` walking the full syntax — the predictor-reuse EG0 run loop (with the run ≤ size − idx conformance check), `num_signalled_palette_entries` + FL(BitDepth) `new_palette_entries` folded into `CurrentPaletteEntries` per eq. 185 (including the LocalDualTreeFlag three-component reuse arm), the `palette_escape_val_present_flag` inference at `CurrentPaletteSize == 0`, `palette_transpose_flag`, the in-CU `cu_qp_delta` / `cu_chroma_qp_offset` reads behind their §7.3.11.6 tree/escape gates, and the 16-position subset loop: the run_copy / copy_above pass (§9.3.4.2.11 Table 134 ctxInc from `binDist` + `PreviousRunType`), the §9.3.3.13 truncated-binary `palette_idx_idc` (first-in-block cMax = MaxPaletteIndex, then − 1) with the eq. 186 / 187 `adjustedRefPaletteIndex` fold, and the EG5 `palette_escape_val` pass with the SINGLE_TREE chroma sub-sampling gate. `write_palette_coding` is the exact emitter mirror — it derives the run structure from a target index map with the same state machine (continuation-first, then copy-above) and replays the decoder-visible map to prove convergence. `PaletteCu::reconstruct_component` implements eq. 438 + the eqs. 439 – 443 escape dequantisation (`QpPrimeTsMin` floor, eq. 442 levelScale); `update_predictor` implements eq. 450 with the eqs. 444 – 449 local-dual-tree fold and the eq. 451 chType-1 mirror. CABAC context tables 67 / 99 / 100 / 101 transcribed (`pred_mode_plt_flag`, `copy_above_palette_indices_flag`, `palette_transpose_flag`, `run_copy_flag`) and bundled as `PaletteCtxs` inside `LeafCuCtxs`. Round-trip pins: TB binarisation over all cMax ≤ 32, stripes / transpose / escape-diagonal / predictor-reuse / cap-at-63 / dual-tree-chroma / all-escape-empty-palette / single-index blocks, and the eq. 442 dequant corners.

- round 429: **raster-scan slice layout end-to-end (`pps_rect_slice_flag = 0`)**. `EncoderConfig::raster_slice_layout` re-signals the tile grid as a raster layout: the PPS skips the single-slice flag / slice loop, and the slice header carries `sh_slice_address` (u(v), `Ceil(Log2(NumTilesInPic))` bits) + `sh_num_tiles_in_slice_minus1`; the decoder resolves the CTB plan through `TileScan::raster_slice_ctbs` (the §6.5.1 tile-run arm) instead of `CtbAddrInSlice`. The `tiles_2x2_raster_256x256` axis decodes byte-exactly through both receive paths, and `tiles_2x1_wpp_noxlf_qp34` combines tiles + WPP + the across-tiles filter gates in one slice (124 of 124 externally byte-exact) with a plane hash equal to the rectangular-layout axis — only the signalling differs, pinning that both arms produce the identical walk. Also: §8.5.2.3 merge-scan pins for the §6.4.4 WPP column cap (B0 gated, B1 unaffected) and the tile-rectangle arm at the `MotionField` level.

- round 429: **§7.4.8 entry-point conformance cross-check in the subset walk**. At every `end_of_tile_one_bit` / `end_of_subset_one_bit` boundary the walker now verifies that the closed subset's on-wire byte length — its RBSP span plus the §7.4.1 emulation-prevention bytes the span re-acquires (`nal::emulation_prevention_len`, mirror-tested against the inserter) — equals `sh_entry_point_offset_minus1[k] + 1`, and that the boundary count never exceeds `NumEntryPoints`; a mismatching stream now fails loudly instead of decoding from a silently different position than a parallel decoder would. Streams without entry points keep the sequential byte-alignment walk unchanged. The encoder's offset computation now shares the same helper. Every r429 tile / WPP corpus axis exercises the check live (their SHs carry real offsets).

- round 429: **`pps_loop_filter_across_tiles_enabled_flag == 0` — the §8.8 tile-boundary loop-filter gates are live on both sides (122 of 122 streams externally byte-exact)**. Decoder: `apply_in_loop_filters_with_alf` derives the tile-boundary lists from the parsed PPS partition and routes through the new clipped filter variants — `deblock::apply_deblocking_clipped` skips edges coinciding with tile boundaries (§8.8.3.1 exclusion list), `sao::apply_sao_clipped` forces `edgeIdx = 0` when any EO neighbour sample lies in a different tile (§8.8.4.2), and `alf::apply_alf_clipped` pads every classification / filter / CC-ALF fetch at the containing tile's rectangle (the §8.8.5.5 tile-boundary clip positions realised as the §8.8.5.6 clamp — the generalised `sample()` clamp treats tile edges exactly like picture edges; the ALF virtual-boundary handling is unchanged and composes). Encoder: `EncoderConfig::loop_filter_across_tiles` (default `true`) drives the PPS bit, and the encoder's own deblock / SAO application plus the whole ALF trial RDO chain (`alf_enc::*_clipped` variants) reconstruct through the identical gated paths, so the RDO evaluates exactly what a conforming decoder reconstructs. Axes: `tiles_2x2_noxlf_256x256` (both boundary directions) and `tiles_3x1_noxlf_qp45` (deep-QP long filters live everywhere but the tile columns) — byte-exact through the crate's own receive path AND the external reference decoder.

- round 429: **encoder tiles / WPP emission + whole-stream validation — 8 new tile/WPP corpus axes decode byte-exactly through both the crate's own receive path and a conforming external reference decoder (120 of 120 total streams)**. `EncoderConfig` grows `tile_columns` / `tile_rows` (near-uniform §6.5.1 CTB grid) and `wpp`: the SPS signals `sps_entropy_coding_sync_enabled_flag` / `sps_entry_point_offsets_present_flag`, the PPS emits the §7.3.2.5 partition block (explicit column widths / row heights, `pps_rect_slice_flag = 1` + `pps_single_slice_per_subpic_flag = 1` — one slice covering the picture in tile-scan order, `pps_loop_filter_across_tiles_enabled_flag = 1`, the four `pps_*_info_in_ph_flag` gates at 0), and the slice header carries the §7.4.8 `sh_entry_offset_len_minus1` / `sh_entry_point_offset_minus1[]` (emitted after the CABAC pass; offsets are emulation-prevention-aware per-subset byte lengths — subset boundaries land on alignment stop bytes so per-chunk EP counting equals the whole-RBSP count). The CABAC pass walks tile-scan order with one `ArithEncoder` per subset (the §9.3.4.3.5-faithful terminate flush ends on the byte-alignment stop bit, so chunks concatenate into the spec wire): `end_of_tile_one_bit` + per-tile §9.3.2.2 re-init of every context bundle, `end_of_subset_one_bit` + the §9.3.2.3 / §9.3.2.4 WPP context storage (after each row's first CTU) / synchronization, and the §8.7.1 first-QG-in-tile `SliceQpY` reset. Encoder-side §6.4.4 mirroring: the eq. 1212 availability masks, the split-flag ctxInc `CuStateMap`, the SAO-merge presence conditions (`leftCtbAvailable` / `upCtbAvailable` with `FirstCtbRowInSlice`), the ALF-prefix ctxIncs, and the §8.7.5.3 `invAvgLuma` gather all honour the tile rectangle + WPP column cap. Axes: tiles 2x1 / 2x2 / 3x1(qp34) / 2x1-partial-right-column(192x128) / 2x2+MTT, WPP 2-row / 3-row(qp34), tiles+WPP combined; `tests/WHOLE_STREAM_CORPUS.md` records hashes + notes.

- round 429: **decoder tiles / WPP slice-data walk — the §7.3.11.1 tile-scan walk, per-tile CABAC re-initialization, WPP context storage/sync, and the §6.4.4 tile/WPP availability gates are live in the CTU walker**. `decode_picture_into` now resolves a §6.5.1 walk plan (`CtbAddrInCurrSlice[]` via `tile_scan::TileScan` — rectangular layouts from `sh_slice_address`, raster layouts via `sh_num_tiles_in_slice_minus1`) and walks CTUs in tile-scan order; `begin_slice` accepts partitioned PPSes (subpicture layouts stay refused). Per the §7.3.11.1 loop: the HMVP / IBC-HMVP / `ResetIbcBuf` row resets fire at `CtbAddrX == CtbToTileColBd[CtbAddrX]` (every CTU-row start *within a tile*, not just picture x = 0); `end_of_tile_one_bit` / `end_of_subset_one_bit` decode as terminate bins (must be 1) followed by `byte_alignment()` — the arithmetic engine re-initializes at the next byte boundary (`ArithDecoder::reinit_at_next_byte`, §9.3.2.5 re-read of 9 bits; `next_subset_byte_offset` surfaces the §7.4.8 entry-point anchor); a tile start re-initializes every context bundle (§9.3.2.2, `initType`-faithful), a WPP row start synchronizes them from the §9.3.2.3 storage taken when the parse of the row-above's first CTU ended (§9.3.2.4 / §9.3.1). Availability: §6.4.4's "different tile" and WPP `xNbCtb >= xCurrCtb + 1` arms now gate every spatial read — the per-sample intra reference masks (all five fetch sites, luma + chroma), the parse-time 4x4 grids (`CuPredMode`/`CuSkipFlag`/MIP/IBC/affine/sub-block-merge — MPM neighbours ride the intra grid), the `MotionField` / `AffineCpmvField` spatial scans (region installed per CTU on the field structs; the temporal export clone clears it), the `CuNeighbourMap` split-flag ctxIncs (`set_region`), the §8.7.1 `qPY_PRED` neighbour reads (plus the "first QG in a tile → SliceQpY" reset and the first-QG-in-CTB-row-of-tile arm), the §8.7.5.3 `invAvgLuma` availL/availT, and the §7.3.11.3 SAO merge (`leftCtbAvailable` / `upCtbAvailable` with the live `FirstCtbRowInSlice`) + §7.3.11.2 ALF-prefix ctxInc availability. Single-tile no-WPP streams take the identical historical path (whole corpus re-verified byte-exact).
- round 418: **external decode conformance — 104 of 104 corpus + probe streams decode byte-exactly through a conforming external decoder (black-box); the r415 luma deblocking remainder is closed**. The three remaining streams (`qp45`, `mtt_bt`, `mtt_bt_tt`; 14 – 49 luma samples each, reconstruction-only) root-caused to a §8.8.3.6.7 weak-filter transcription slip: the p1/q1 clip bound (eqs. 1385/1387) was coded `(−tC) >> 1` instead of `−(tC >> 1)` — the arithmetic right-shift rounds toward −∞, over-widening the bound by 1 exactly when tC is odd and the clip binds (tC = 13 at QP 45 / bS 2 was the first corpus point to hit it; ALF then spread each ±1 across its 7x7 diamond). Found by running an independent §8.8.3.6.2/.6/.7/.8 transcription sample-exact against per-stage filter dumps of the failing stream. The same commit lands the rest of §8.8.3.6.2 faithfully, restructured as one decision (steps 1 – 9) + one dispatch (§8.8.3.6.3):
  - the **step-6 luma CTB-row rule** — an EDGE_HOR edge with `(yCb + yBl) % CtbSizeY == 0` forces `sidePisLargeBlk = 0`, so eq. 1294 caps `maxFilterLengthP` at 3 and a 32-tall-plus CU above a CTB row deblocks with the asymmetric (3, 7) long filter instead of reaching 7 rows into the line buffer;
  - the **asymmetric §8.8.3.6.8 long filters** — all refMiddle arms (eqs. 1391 – 1394: 7/5, 5/3, 3/7, 7/3) and the 3-deep `fi = {53, 32, 11}` / `tCPDi = {6, 4, 2}` arrays (eqs. 1401/1402); the pre-r418 code ran the long path only for the symmetric 5/5 and 7/7 shapes and silently fell back to the short filter on every asymmetric MTT pairing;
  - the **§8.8.3.3 either-side rule** — a ≤ 4-sample TB on *either* side of a luma edge caps *both* `maxFilterLength`s at 1 (each of the spec's P and Q derivations tests both adjacent TBs; the old code tested only the own side);
  - the **step-9 gates** — the strong-short §8.8.3.6.6 check runs only when both maxFilterLengths exceed 2, and `dEp` / `dEq` only arm when both exceed 1 (4-sample blocks never touch p1/q1).

  Unit pins: the odd-tC clip corner (exact p0'/p1'/q0'/q1' at QP 45), the (7, 3) asymmetric vertical long filter (exact 7 + 3 filtered columns), and the step-6 CTB-row cap (exact 3 + 7 filtered rows, rows 4 – 7 above the boundary untouched). `tests/WHOLE_STREAM_CORPUS.md` records the refreshed validation matrix — no known external divergence remains.

- round 418: **§7.3.11.4 quantization-group declarations + §8.7.1 luma QP prediction in the single-tree walker — foreign `CuQpDeltaSubdiv` wires decode correctly**. r415 characterized the walker's per-CU `cu_qp_delta` arming as matching only the geometry this crate's encoder signals (PH maximum subdiv → every CU its own QG). The walker now implements the spec state machine: `decode_ctu_full` threads `cbSubdiv` / `qgOnY` through the coding-tree recursion (QT and TT-side children +2, BT and TT-centre +1, `qgNextOnY` on the TT arms), a node with `qgOnY && cbSubdiv <= CuQpDeltaSubdiv` opens a quantization group (`IsCuQpDeltaCoded = 0`, `CuQpDeltaVal = 0`), only the first coded TU inside the QG reads `cu_qp_delta_abs` (§7.3.11.10 `!IsCuQpDeltaCoded`; later CUs inherit `CuQpDeltaVal` per §7.4.11.8), and each QG derives the §8.7.1 `qPY_PRED` — `qPY_PREV` from the last CU parsed before the declaration (SliceQpY at the slice start), `qPY_A` / `qPY_B` from a per-4x4 decode-order `QpY` map with the CTB-containment fall-backs, the first-QG-in-CTB-row arm, and the eq. 1119 average — feeding the eq. 1120 `QpY` mod-wrap (QpBdOffset-aware). `CtuWalker::set_cu_qp_delta_subdiv` takes the §7.4.3.7 eq. 123/133 resolved value (the whole-stream harness now passes the PH-signalled subdiv); the default declares a QG at every node, which is exactly the per-CU arming the crate's own wires need. Synthetic foreign-wire pins (hand-built CABAC): a `CuQpDeltaSubdiv = 0` quad-split where only the first coded TU carries the delta and all four CUs inherit it, and a per-CU-QG wire whose uncoded fourth CU must take the eq. 1119 neighbour-average QP (+2 vs the slice QP — distinguishable from slice-relative accumulation). The dual-tree walk keeps per-CU arming (its QG threading is a follow-up).

- round 418: **§7.4.12.4 picture-boundary coding-tree walk + corpus extension to 112 externally byte-exact streams**. `decode_ctu_full` now walks the full `CtbSizeY` square instead of a pre-clipped remainder: a node extending beyond the picture takes the §7.4.12.4 inferences (`split_cu_flag` = 1 at the edges; `split_qt_flag` = 1 when every allowed split is FALSE — while boundary nodes where the §6.4.2 arms still permit a BT DO code `split_qt_flag`, so coded boundary splits parse), children wholly outside the picture are skipped (the §7.3.11.4 x1/y1 gates), the implicit-BT `depthOffset` raises the effective `maxMttDepth` (`SplitConstraints::allows_off`), and `cqtDepth` counts the implicit levels (the encoder's sub-CTB leaf emission now passes the matching depth for the `split_qt_flag` ctxInc). This unlocks non-CTB-multiple layouts end-to-end — a 192x128 picture's 64-wide right CTB column previously failed with a 64x128 pseudo-leaf. Corpus extension (all byte-exact through the external reference decoder, 112 of 112 total): deep-QP sweep qp 51 / 57 / 63 (odd-tC deblock band to the table maxima), MTT pickers at qp 45, 256x256 at qp 45 with and without MTT (the §8.8.3.6.2 step-6 CTB-row rule live externally on the interior CTB row), and the 192x128 partial-CTU-column layout. The r409 BDOF fixture was re-shaped for the spec boundary walk (its 16x8 picture in a 32 CTB codes `split_qt_flag = 0` at the 16x16 boundary node → implicit BT_HOR).

- round 418: **tiles / WPP parse-side prep — the §6.5.1 tile-scan derivations, a faithful §7.3.2.5 rectangular-slice loop, and real §7.4.8 entry-point parsing**. New `tile_scan::TileScan` derives, from a parsed SPS + PPS pair: `TileColBdVal` / `TileRowBdVal` (eqs. 16/17), the `CtbToTileColBd` / `ctbToTileColIdx` maps and row mirrors (eqs. 18/19), and `CtbAddrInSlice[i][j]` for rectangular layouts (`AddCtbsToSlice`, eq. 22 — the single-slice-per-subpic arms including the eq. 20 subpicture-in-tiles derivation with the height-less-than-one-tile flag, and the explicit rectangular-slice arm), plus `raster_slice_ctbs` for raster-scan layouts and the §7.4.8 eq. 141 `NumEntryPoints` count (tile transitions + the WPP per-CTU-row arm). The PPS rectangular-slice loop is now §6.5.1-eq.-21-faithful: a 1x1-tile slice whose tile splits into CTU-row slices consumes `NumSlicesInTile` picture-level indices from one syntax iteration (`i += NumSlicesInTile − 1` — the previous parser skipped that advance, misaligning every later PPS field on such wires), the explicit heights uniform-replicate with the remainder row, the absent slice-height inference inherits the previous slice's value (not 1), the zero-delta `pps_tile_idx_delta_val` conformance check fires, and the per-slice geometry (`sliceWidth/HeightInTiles`, `sliceHeightInCtus`, sub-tile CTU-row offsets) is retained on `PicPartition`. The slice header parses `sh_entry_offset_len_minus1` + `sh_entry_point_offset_minus1[]` whenever the derived `NumEntryPoints > 0` (WPP and multi-tile slices — previously refused as unsupported). The slice-data walkers remain single-tile; this round is the parse-side foundation.

- round 415: **external decode conformance — 101 of 104 corpus + probe streams decode byte-exactly through a conforming external decoder (black-box); every r412-characterized divergence root-caused and fixed**. The r412 "sparse residual" desync and the dual-tree bin-interleave characterization resolved into five families of matched encoder/decoder deviations (self-consistent internally, divergent against the spec), found by differential probing plus an independent spec-derived bin-level re-decode of the failing streams:
  1. **§9.3.2.2 residual ctx-init tables retranscribed** (Tables 120 – 125): the `last_sig_coeff_y_prefix`, `sb_coded_flag`, `sig_coeff_flag`, `par_level_flag` and `abs_level_gtx_flag` `initValue`/`shiftIdx` arrays carried dropped/duplicated entries (~615 wrong cells, including shiftIdx errors inside the initType-0 blocks used by every I-slice: sig 28..62, gtx 13..71, par 10, last-y 22) — wrong rate-adaptation drifted the probability state away from conforming decoders and flipped marginal bins content-dependently. All seven residual tables now match a fresh extraction verified against the rendered spec pages.
  2. **§7.3.11.2 `alf_use_aps_flag` presence** — the bin was read/written unconditionally under `alf_ctb_flag == 1`; the spec codes it only when `sh_num_alf_aps_ids_luma > 0` (inferred 0 → fixed-filter branch). Every stream whose ALF RDO enabled the CTB flag carried a spurious bin.
  3. **§9.3.4.2.4 chroma `last_sig_coeff_*_prefix` ctxShift** — transcribed as `2 * log2TbSize >> 3`; the spec's `2` carries `log2TbSize` as an exponent: `Clip3(0, 2, (1 << log2TbSize) >> 3)`. Chroma TBs of log2 ≥ 3 mis-bucketed prefix bins from binIdx 2 up.
  4. **§7.4.3.7 quantization-group wire mismatch** — the PH signalled `ph_cu_qp_delta_subdiv_intra_slice = 0` (one QG per CTU) while the pipeline arms `cu_qp_delta` per CU; every second-and-later `cu_qp_delta_abs` bin in a multi-CU CTU was spurious. The PH now signals the §7.4.3.7 maximum subdiv so per-CU QGs are the declared geometry.
  5. **Reconstruction-stage conformance**: ALF classification now applies the §8.8.5.5 (vbOffset = 4) / §8.8.5.6 virtual-boundary padding to its gradient taps (the two 4x4 sub-block rows around `yCtb + CtbSizeY − 4` mis-classified before); the emitted chroma QP table now derives to the identity (`sps_delta_qp_diff_val = 1` — the previous all-zero point derived to `QpC = QpY − 1` above QP 27 per §7.4.3.4, desyncing every chroma plane at QP > 27) and the walker maps chroma QP through the parsed `ChromaQpTable` (§8.7.1) instead of assuming identity; chroma deblocking implements the §8.8.3.3 chroma-CTB-row rule (`maxFilterLengthP = 1` on horizontal edges at `(yCb+y) % CtbHeightC == 0`) with the §8.8.3.6.4 `p3=p2=p1` decision substitution and the §8.8.3.6.10 asymmetric (1,3) filter (eqs. 1417 – 1420).

  `tests/external_probe_corpus.rs` (new) adds ~60 deterministic single-feature probe streams (TB sizes 8..64, single luma/chroma coefficients by frequency position, amplitude sweeps, chroma-only planes, QP sweep, the 128x128 four-CU walk) for black-box external validation; all pass byte-exact. Remaining known divergence (3 streams, reconstruction-only, 14 – 49 luma samples): a §8.8.3 luma long-filter corner at high QP / MTT block sizes — see `tests/WHOLE_STREAM_CORPUS.md`.

- API surface hygiene: the 49 wholly-internal modules (CTU walker, CABAC engines, reconstruction/in-loop-filter primitives, encoder emit plumbing, context/scan/matrix tables) are now `#[doc(hidden)]` — they remain `pub` for the integration tests but are not part of the stable API, which stays: registry (`register` / `register_codecs` / `decoder::make_decoder`), NAL + parameter-set/SEI parsing, and the documented encoder entry points (`encoder::EncoderConfig` / `VvcEncoder`, `encoder_pipeline`, `encoder_inter`).

- round 412: **whole-stream decode conformance — the r412 corpus decodes byte-exactly through the crate's own full receive path on 11 tool axes, and (first) a whole emitted stream decodes byte-exactly through a conforming external decoder invoked black-box**. `tests/whole_stream_conformance.rs` encodes with the IDR pipeline and drives NAL walk → SPS/PPS/APS/PH/SH parsers → the CABAC CTU walker → §8.8 in-loop filters, asserting byte-equality with the encoder reconstruction across: QP {10,17,26,34,45}, flat + structured content, 256x256 multi-CTU, chroma SAO merge, MTT BT and BT+TT, LMCS, LMCS chroma residual scaling, dependent quantization, sign data hiding. Generation commands + SHA-256 and the external-validation matrix live in `tests/WHOLE_STREAM_CORPUS.md`.

- round 412: **§8.4.5.2 full intra sample prediction** — Table 24/25 general angular (−14..=80 with wide-angle remap, invAngle side projection, fC/fG 4-tap luma + 2-tap chroma interpolation, Table 23 filter selection), PDPC (§8.4.5.2.15, luma + chroma, all arms, spec-unbounded weight shifts), the [1 2 1] reference filter (§8.4.5.2.10), spec-scan-order reference substitution (§8.4.5.2.9), MRL reference-line reconstruction, and MIP eqs. 263–266 reference rows — replacing the cardinal-subset/nearest-snap foundation. Reference availability now runs §6.4.4 against per-sample decoding-order `IsAvailable` masks (eq. 152 / eq. 1212) on every intra path (single-TB, ISP per-partition, chroma, dual-tree, CIIP intra parts, MIP), fixing the r409-observed decode-order availability bug (a BR-quadrant's above-right reference run read stale plane bytes; regression-pinned).

- round 412: **§7.3.11.4 interleaved coding_tree + §6.4.1–§6.4.3 allowed-split conformance**. The single-tree walker decoded ALL partition bins of a CTU before any CU body — a spec-divergent bin order desyncing on any conforming multi-CU CTU; `decode_ctu_full` now interleaves depth-first (leaf CU bins immediately after `split_cu_flag == 0`). New `coding_tree::SplitConstraints`/`SplitAllows` derive the five §6.4.1–§6.4.3 outcomes from the SPS partition constraints (MinQt/MaxMttDepth/MaxBt/MaxTt, boundary + VPDU + parallel-TT arms, dual-tree chroma kills) and drive both the §7.3.11.4 bin presence (§7.4.12.4 inferences when absent) and the §9.3.4.2.2 ctxIncs, on the decoder walkers AND the encoder emit shells. The walker also consumes the §7.3.11.2 ALF CTU prefix in-stream (`set_alf_decode`) — previously ALF-enabled streams desynced — and `finish_slice()` verifies `end_of_slice_one_bit == 1`.

- round 412: **§7.3.11.11 / §8.7.4.1 64-point zero-out** — the coded residual geometry (last-sig cMax, sub-block grid/scan, pass-1 budget, dep-quant trellis scan) runs on `Log2ZoTb = Min(log2Tb, 5)`; the §9.3.4.2.4 last-sig prefix ctxInc keeps the FULL TB dims; the encoder zeroes out-of-corner coefficients before quantisation (reader/writer fail loud on violations). Previously the full 64x64 scan was coded and reconstruction silently diverged from the eqs. 1171/1172 inverse-transform extents.

- round 412: **encoder wire-conformance** — the coding_unit() body now carries the §7.3.11.5 intra-mode cascade (INTRA_DC via the MPM path + DM chroma; the r387-reported external-decode gap was that NO intra-mode bins were emitted); the coding loop predicts real §8.4.5.2.12 DC (+ PDPC) from the partially-reconstructed planes with encoder-side eq. 1212 availability masks (MTT-picker snapshot/restored); `end_of_slice_one_bit` is emitted only after the LAST CTU (§7.3.11.1 — the HEVC-style per-CTU terminate bin desynced conforming decoders); the final CABAC flush follows §9.3.4.3.5 (last consumed bit = `rbsp_stop_one_bit`); SAO only modifies the reconstruction when signalled (the pre-r412 pipeline applied un-signalled luma+chroma SAO), offsets clip to the Table 127 signallable range, and Cr's SAO decision is constrained to Cb's shared `sao_type_idx_chroma`/`sao_eo_class_chroma`; `sps_max_luma_transform_size_64_flag = 1`; with the MTT pickers on the SPS signals MTT depth 1 + MaxBt/MaxTt 64; the second-pass CABAC neighbour map updates per emitted leaf (decoding-order semantics). PSNR floors calibrated against the non-conformant pipeline were re-baselined.

- round 409: **§8.4.2 MPM candidate threading — neighbour `IntraPredModeY` / `IntraMipFlag` / `CuPredMode` live in the walker**. The pre-r409 walker passed empty intra-neighbour views to every leaf CU, so the §8.4.2 `candIntraPredModeA/B` derivation always read PLANAR and any MPM-coded mode depending on a non-planar neighbour derived wrong (on I slices too). `commit_subblock_neighbour_state` now commits each parsed CU's `IntraPredModeY` (reusing the r391 per-picture store, previously dual-tree-only) and a new parse-time `IntraMipFlag` grid in coding order, and `compute_cu_neighbourhood` assembles real `IntraNeighbour` views (parse-time `CuPredMode` gate: non-intra → PLANAR; MIP → PLANAR; the above-in-prior-CTU-row rule was already applied downstream). End-to-end pin: an I-slice quad split where TL codes an angular mode via `mpm_idx = 1` and TR's `mpm_idx = 0` must resolve `candModeList[0] = TL's mode` — distinguishable from the pre-r409 planar-only list.

- round 409: **§7.3.11.5 non-merge inter (AMVP) parse LIVE in the full-CABAC walker — P/B AMVP CUs decode to pixels through `decode_picture_into`**. The `general_merge_flag == 0` branch of the walker's `coding_unit()` reader (which had refused every non-merge CU since r21) now runs the whole cascade: the affine pair (`inter_affine_flag` / `cu_affine_type_flag` with the Table 133 merge-side ctxIncs off the live neighbour grids), `inter_pred_idc`, the resolved SMVD gate, the spec-ordered L0 / L1 blocks (per-CP `mvd_coding`, `mvp_lX_flag`, the `ph_mvd_l1_zero_flag` arm), the AMVR cascade (gate fed by the just-parsed MVD non-zero state), `bcw_idx` (weight flags 0 — the walker profile carries no `pred_weight_table()`), and the trailing `cu_coded_flag` + MODE_INTER `transform_unit()`. Slice-level inputs derived once per slice: §8.3.5 `RefIdxSymL0/L1` (substituted for the per-list `ref_idx_lX` under `sym_mvd_flag` per §7.4.12.7), §8.3.6 `NoBackwardPredFlag` (bcw cMax), `NumRefIdxActive` from the resolved lists, and a new `ph_mvd_l1_zero` walker input (`set_ph_mvd_l1_zero`). `NonMergeInterData` gains the affine flags + per-CP MVD slots and the walker broadcasts the parsed `InterAffineFlag` into the Table 133 neighbour grid (previously hard-wired 0); an affine non-merge CU parses correctly and surfaces a precise `Error::Unsupported` at reconstruction (the standalone `reconstruct_leaf_cu_inter_affine_amvp` path is not yet fused into the picture loop). Fixtures: leaf-level P-slice AMVP + B-slice bi-pred walker-path decodes, and end-to-end CABAC pictures — a P-slice AMVP CU reconstructing a 4-px-shifted reference sample-exactly (motion-field + HMVP pinned) and a B-slice bi-pred CU reconstructing the eq. 980 default-weighted average.

- round 409: **§7.3.11.5 non-merge inter dispatchers — spec element-order conformance fix + the `ph_mvd_l1_zero_flag` arm**. The composite pre-residual dispatchers (reader and encoder, translational and per-CP affine) walked `ref_idx_l0 → ref_idx_l1 → mvd(L0) → mvd(L1) → mvp_l0_flag → mvp_l1_flag`; §7.3.11.5 orders the two per-list blocks L0-FULLY-FIRST — `ref_idx_l0 → mvd_coding(L0, cpIdx 0..numCpMv) → mvp_l0_flag → ref_idx_l1 → (MvdL1 arm) → mvp_l1_flag` — so every bi-predicted B-slice CU had a spec-divergent wire layout (uni-pred and P-slice CUs degenerate to the same order, which is why the crate-internal round-trips never caught it). Both sides are reordered, and the previously unmodelled §7.3.11.5 `ph_mvd_l1_zero_flag && PRED_BI` arm now codes ZERO L1-MVD bins (every `MvdL1` / `MvdCpL1` component reads 0) via a new `NonMergeMvpSyntaxGate::mvd_l1_zero` input. New pins: a per-element spec-order fixture the pre-r409 reader desyncs on, `ph_mvd_l1_zero` round-trips (bi suppressed / uni-L1 kept), and the six hand-walked round-trip harnesses re-shaped to the spec order.

- round 409: **§7.3.11.5 / §8.6 IBC on P/B slices and the dual-tree cases — the r406 `Error::Unsupported` arms close**. Parse: the inter-slice prologue gains the IBC arms — the `cu_skip_flag` gate widens to `!(4x4) || (sps_ibc_enabled_flag && cbW <= 64 && cbH <= 64)`, and `pred_mode_ibc_flag` is read per the P/B presence condition `(CuPredMode != MODE_INTRA || ((4x4) && cu_skip == 0)) && cbW <= 64 && cbH <= 64` (Table 65 contexts, eq. 1551 ctxInc off the parse-time MODE_IBC grid) with the §7.4.12.5 inferences (skip 4x4 → 1; otherwise 0 on P/B — including the 128 arm); a skip 4x4's transient intra inference is overridden to MODE_IBC exactly as the spec orders the derivations. The DUAL_TREE_LUMA walk runs the same prologue (every element keys on `treeType != DUAL_TREE_CHROMA`), and the DUAL_TREE_CHROMA reader drops its blanket `sps_ibc_enabled_flag` refusal (the chroma tree never parses the prologue; `pred_mode_ibc_flag` infers 0 there). Reconstruction: `reconstruct_leaf_cu_ibc` is tree-aware — a dual-luma IBC CU predicts luma only (§8.6.3 with cIdx 0) and the sibling chroma tree paints the chroma; the dual-tree walker now commits the parse-time CuPredMode/CuSkipFlag grids per luma-tree CU (coding order), runs the §7.4.12.5 eqs. 181/182 `IbcVirBuf` maintenance per luma-tree `coding_unit()`, and folds the reconstructed luma into the buffer (§8.7.5.1; luma-only — the chroma half is never read on that walk). P/B IBC CUs feed `HmvpIbcCandList`, never the regular §8.5.2.16 table. Fixtures: leaf-level P-slice IBC skip-merge / AMVP / intra-no-IBC-bin gates + a dual-luma IBC skip CU; end-to-end a P-slice CTU-copy chain (skip-merge ramp CTU → IBC AMVP copy, byte-exact luma+chroma, HMVP isolation pinned) and a dual-tree I-slice chain (intra-residual luma tree → IBC luma copy, chroma trees PLANAR-flat).

- round 409: **§7.3.11.5 `pred_mode_flag` — parsed on P/B slices; intra CUs inside inter slices decode to pixels**. This closes the r406 self-reported gap: the inter-slice `coding_unit()` prologue forced every CU to MODE_INTER and never consumed the bin, desyncing on any conforming P/B stream with an intra CU. Now: the bin is read when `cu_skip_flag == 0 && sh_slice_type != I && !(4x4) && modeType == MODE_TYPE_ALL` (this walker never enters a local dual tree, so modeType is always ALL), with the §9.3.4.2.2 eq. 1552 ctxInc (`cond = CuPredMode[0][xNb][yNb] == MODE_INTRA`) sampled from a new parse-time MODE_INTRA grid committed in coding order, the Table 51 slot split (`(initType − 1) * 2 + ctxInc` over Table 66's 4 contexts), and the §7.4.12.5 inferences (4x4 → intra; absent otherwise on P/B → inter). A MODE_INTRA CU then runs the exact I-slice intra branch — the cascade was factored into `decode_intra_body` (palette/ACT gates, BDPCM → MIP → MRL → ISP → MPM, §8.4.2/§8.4.3 derivations, intra `transform_unit()`) — and reconstructs through the existing intra pipeline; its motion-field cells stay unavailable so §6.4.4 + the candidate-list `CuPredMode != MODE_INTER` gates reject it as a merge/AMVP source. The redundant `coding_tree::read_pred_mode_flag` scaffold (a second, divergent context array for the same element) was removed. Fixtures: leaf-level P/B intra decode + eq. 1552 intra-neighbour ctxInc + 4x4 inference + merge fall-through, and an end-to-end P-slice quad-split (3 skip-merge CUs + 1 intra PLANAR CU) that pins the parse-time skip/intra grids through the wire. All non-skip inter-CU fixtures gained the spec-required `pred_mode_flag` bin (the pre-r409 GPM fixture decoded correctly only by CABAC coincidence).

- round 409: **§7.4.12.5 / Table 133 `cu_skip_flag` ctxInc conformance fix — the inter-slice path sampled a stale motion field**. `CuSkipFlag[x][y]` is a parse-time variable committed per `coding_unit()` in decoding order; the pre-r409 inter-slice neighbourhood sampled the per-picture motion field instead, which reconstruction writes a whole CTU behind the parse — so every within-CTU left / above neighbour read `false` and the eq. 1551 ctxInc was wrong on any conforming stream with adjacent skip CUs inside one CTU. All slice types now sample the parse-time `CuSkipFlag` grid (the one the I-slice IBC prologue introduced in r406). The multi-CU P-slice fixtures were re-shaped for the spec ctxInc sequence (TL 0 → TR 1 → BL 1 → BR 2 on an all-skip quad split).

- round 409: **§7.3.11.1 per-CTU-row `NumHmvpCand = 0` reset**. The regular §8.5.2.16 HMVP candidate list now empties at every tile-column start (CTU-row start in the single-tile layout) alongside the r406 `NumHmvpIbcCand = 0` / `ResetIbcBuf = 1` resets — pre-r409 it persisted across rows, so a merge / AMVP candidate list on any picture taller than one CTU could pull in a history candidate the spec had discarded.

- round 406: **§7.3.11.5 / §8.6 IBC (intra block copy) — single-tree I-slice decode to pixels**. Parse: the I-slice `cu_skip_flag` / `pred_mode_ibc_flag` prologue (new Table 65 context bundle; §9.3.4.2.2 eq. 1551 ctxInc with `cond = CuPredMode[nb] == MODE_IBC` sampled from a new parse-time per-4×4 MODE_IBC grid committed in coding order — a parse-time `CuSkipFlag` grid feeds the I-slice cu_skip ctxInc the same way), the §7.4.12.5 inferences (skip → IBC; 128-wide/-tall → 0), the §7.3.11.7 IBC merge arm (`merge_idx` TR `cMax = MaxNumIbcMergeCand − 1`, §7.4.3.4 eq. 62) and the non-merge arm (`mvd_coding(x0, y0, 0, 0)`, `mvp_l0_flag` when `MaxNumIbcMergeCand > 1`, `amvr_precision_idx` on `sps_amvr_enabled_flag && MvdL0 != 0` with the Table 16 IBC column), and the correct residual gating (merge → inference; non-merge → `cu_coded_flag` bin). Reconstruction: a new `ibc` module carries `HmvpIbcCandList` (§8.6.2.4 / §8.6.2.6), the §8.6.2.2 candidate-list build (spatial A1/B1 via the §6.4.4 `checkPredModeY` gate + §8.6.2.3 B1 pruning, newest-first HMVP fill with the hMvpIdx-1 sameMotion prune, zero pad), the eqs. 1092 – 1095 18-bit BV fold, the §8.6.2.5 chroma BV, and the `IbcVirBuf` virtual buffer (§7.4.3.4 eqs. 45 – 47; §7.4.12.5 eq. 181 `ResetIbcBuf` + eq. 182 VPDU invalidation run per `coding_unit()` in the walker; §8.7.5.1 eqs. 1207 – 1209 folds every reconstructed CU — any mode — into the buffer; §7.3.11.1 per-CTU-row `NumHmvpIbcCand = 0` / `ResetIbcBuf = 1`). `reconstruct_leaf_cu_ibc` drives §8.6.3 luma + 4:2:0 chroma prediction to pixels, enforces the §8.6.2.1 reference-region conformance constraints (fail-loud on violation), reuses the MODE_INTER residual tail *without* the §8.7.5.2 LMCS forward map (IBC predictions are already mapped-domain), and writes the eqs. 1111 – 1118 motion-field state (`MvL0 = bvL`, `PredFlagLX = 0`, `RefIdxLX = −1`, `BcwIdx = 0`). End-to-end CABAC fixtures cover the AMVP copy, a 4-CTU intra→AMVP→skip-merge(A1)→AMVP(mvp_l0_flag = 1 + 1-pel AMVR) chain, and the conformance rejections. Dual-tree-luma IBC and P/B-slice IBC surface a precise `Error::Unsupported`.

- round 406: **§7.3.11.5 `cu_coded_flag` merge-CU inference fix — the reader consumed a bin the spec never codes**. The `coding_unit()` tail gates `cu_coded_flag` on `CuPredMode != MODE_INTRA && !pred_mode_plt_flag && general_merge_flag == 0`; a merge CU therefore never carries the bin, and the §7.4.12.5 inference reads 0 for a skip CU and 1 otherwise. The pre-r406 reader decoded a `cu_coded_flag` bin for every non-skip merge / MMVD / CIIP / GPM / subblock-merge CU, desyncing on any conforming stream with a non-skip merge CU. Both merge tails (regular tree + subblock branch) now parse the §7.3.11.9 `transform_tree()` body directly when `cu_skip_flag == 0`. The hand-built merge fixtures were re-shaped for the spec syntax (a non-skip merge CU always codes a residual — chroma CBFs 0 force the luma CBF inference to 1), and the GPM pipeline fixture's latent `ph_qp_delta = 1` vs ctx-init-at-26 divergence (masked by the old, shorter bin stream) was fixed.

- round 391: **§7.3.11.2 dual-tree intra decode to pixels** — an I-slice with `sps_qtbtt_dual_tree_intra_flag` now decodes end-to-end. The CTU walker runs `dual_tree_implicit_qt_split` (bin-less quad recursion while `cbSize > 64`, picture-bound quadrant gating); per surviving ≤64×64 node it walks one DUAL_TREE_LUMA coding tree (luma-only CUs — chroma CBFs/residuals absent per §7.3.11.10) then one DUAL_TREE_CHROMA coding tree with a separate neighbour map for the §9.3.4.2 split ctxIncs and the §6.4.1 – §6.4.3 chroma leaf floor (an 8×8 luma-sample node is an unsplittable 4×4 chroma CB). Chroma-tree CUs parse `intra_bdpcm_chroma_flag`/dir, `cclm_mode_flag` (Table 79 ctx) + `cclm_mode_idx` (Table 80; TR cMax=2 → modes 81–83) or `intra_chroma_pred_mode`, then the chroma-only `transform_unit()`. §8.4.3 DM samples a new per-picture `IntraPredModeY` store at the collocated luma centre. Reconstruction: dual-luma CUs run the intra luma pipeline (ISP included) without the chroma pass; dual-chroma CUs run the chroma pipeline with CCLM reading the node's already-reconstructed collocated luma.

- round 391: **§8.4.4 CclmEnabled — all arms** — the simple arms (sps off → 0, `CtbLog2SizeY < 6` → 1) plus the per-CB 64-grid derivation at CTB ≥ 64: the TreeWalker now logs `MttSplitMode[x0][y0][mttDepth]`, and the four 64-node enabling conditions (64×64 chroma CB at the eqs. 242 – 244 anchor / QT-deeper-than-64 / the two SPLIT_BT_HOR shapes) + the two luma-side suppressions (64×64 ISP collocated CU; luma CB < 64 with `CqtDepth == CtbLog2SizeY − 6`) are evaluated per chroma CB against the node's two trees.

- round 391: **§7.3.11.5 chroma-tree `lfnst_idx` + §8.7.4.1 eq. 180 chroma inverse LFNST** — the dual-chroma parse accumulates `LfnstDcOnly` / `LfnstZeroOutSigCoeffFlag` across the CU's coded chroma TBs and reads `lfnst_idx` with the `/ SubWidthC` size gates + the chroma-half `lfnstNotTsFlag`; reconstruction applies the §8.7.4.2 / §8.7.4.3 inverse LFNST to both chroma TBs with the eq. 1157 `predModeIntra` (CCLM resolved to the collocated luma centre mode) and the eqs. 1169 / 1170 non-zero corner caps. Single-tree chroma provably never applies LFNST.

- round 391: **§8.5.1 DMVR completion** — the multi-sub-block path (eqs. 452 – 459) now runs §8.5.6.5 BDOF per 16×16 DMVR sub-block on that sub-block's refined MV pair, and the §8.5.1 NOTE `MvLX` / `MvDmvrLX` split is modelled: every refined DMVR unit records its refined pair, and `CtuWalker::motion_field_for_temporal()` folds them over the unrefined store so DPB glue exports the refined MVs to a later picture's §8.5.2.11/.12 collocated derivation while in-picture spatial-MVP + deblocking keep the unrefined field.

- round 391: **§8.7.5.3 encoder LMCS chroma residual scaling** — opt-in `EncoderConfig::lmcs_chroma_scaling`: per-CU `varScale` derived decoder-mirrored from the eq. 1216 mapped-domain neighbour-luma average (eq. 1217 mid-grey fallback), each chroma TB coded with the forward-scaled residual (exact inverse of the decoder's eqs. 1219 / 1220 fold), encoder reconstruction rescaled decoder-exact, and `ph_chroma_residual_scale_flag = 1` emitted + parse-verified.

- round 387: **encoder-side dependent quantization** — `EncoderConfig::dep_quant` drives the IDR pipeline through the §7.4.12.11 eq. 198 trellis end-to-end. New `transform_fwd::quantize_tb_dep_quant` walks the TB in reverse diagonal scan (the trellis coding order; state 0 is a parity-0 fixed point above the last significant coefficient) making a greedy hard decision per coefficient against the CURRENT state's quantizer — inverting the §8.7.3 dep-quant dequant arms (eq. 1143 `bdShift` + 1, eq. 1151 `(qP + 1)`-scaled levelScale) combined with the §7.3.11.11 `TransCoeffLevel = 2·AbsLevel − (QState > 1)` magnitude map — then advances the state on the chosen level's parity, so the output is trellis-consistent by construction (a full 4-state Viterbi search is a quality follow-up, not a conformance need). The pipeline quantises luma + chroma TBs with it, reconstructs through `DequantParams { dep_quant: true, .. }`, threads `RcOpts { dep_quant: true }` through every residual emit (including the MTT picker's bit-measurement pass), and signals `sps_dep_quant_enabled_flag = 1` + `sh_dep_quant_used_flag = 1` (§7.3.7 — the SDH gate collapses). Tests: greedy-TCQ feasibility + exact reader round-trip + dequant-within-one-step accuracy across 8×8 / 16×16 / 4×8 at three QPs; pipeline-level SPS/SH flag parse-back; PSNR_Y ≥ 30 dB with dep-quant on and within 1 dB of (in practice above) the flat-ladder floor at equal QP; wire-delta sanity.

- round 387: §7.4.3.5 **`pps_*_info_in_ph_flag` inference fix — the whole PH/SH information split was inverted**. "When not present, the value of pps_{rpl,dbf,sao,alf,wp,qp_delta}_info_in_ph_flag is inferred to be equal to **0**" — the PPS parser inferred **1**, so with `pps_no_pic_partition_flag = 1` (our whole no-partition profile) every emitted and parsed picture header wrongly carried the ALF chain, ref-pic lists, `ph_qp_delta`, SAO flags and the deblocking gate that §7.3.7 places in the slice header. Fixed across the stack: the PPS parser inferences flip to 0; the emitted PH shrinks to the spec-minimal IRAP form (gdr/irap flags + PPS id + POC + optional LMCS chain + `ph_cu_qp_delta_subdiv_intra_slice`); a new `VvcEncoder::emit_idr_slice_header_bytes` emits the §7.3.7 slice header with the ALF chain (per-APS RDO ship/skip decisions), `sh_lmcs_used_flag`, `sh_qp_delta` and the SAO used flags — the slice-level QP is now actually signalled on the wire (`SliceQpY = 26 + sh_qp_delta`) instead of being implicitly pinned at 26. The encoder pipeline emits the slice header after the in-loop-filter RDO (the chain values are decisions of that pass). Black-box validated: a conforming third-party VVC decoder now parses the full emitted header chain — VPS, SPS, PPS, the ALF/CC-ALF/LMCS APSes, PH and slice header — and proceeds into the CTU payload (the remaining gap is the coding_unit() intra-mode bins, a known follow-up).

- round 387: §7.3.2.3 **single-layer VPS wire conformance** — validated against a conforming third-party VVC decoder as a black-box. Two shared parser/writer misreadings fixed: (1) `vps_num_ptls_minus1` sits *inside* the `if( vps_max_layers_minus1 > 0 )` block and infers to 0 for a single-layer VPS (§7.4.3.3) — both sides moved it out of the unconditional path, un-shifting the whole PTL by one byte; (2) the emitter omitted the mandatory `vps_extension_flag` before `rbsp_trailing_bits()` (for a single-layer VPS the whole DPB / HRD block including `vps_timing_hrd_params_present_flag` is skipped via the `vps_each_layer_is_an_ols_flag = 1` inference, but the extension flag is unconditional), so a conforming decoder consumed our stop bit as the extension flag. The emitted VPS / SPS / PPS chain now parses externally; the hand-built VPS fixture was rebuilt for the spec-exact layout.

- round 387: §7.3.7 **dependent quantization + sign data hiding accepted by the CTU walker**. `CuToolFlags::rc_opts` carries `sh_dep_quant_used_flag` / `sh_sign_data_hiding_used_flag` into every regular `residual_coding()` read of the leaf-CU walker (intra single-TB, LFNST/MTS-aware intra, ISP subpartition, and inter luma / chroma paths), and the five §8.7.3 dequant sites take the eq. 1143 `bdShift` + 1 / eq. 1151 `(qP + 1)`-scaled levelScale arms from the slice flag (the eq. 1151 condition's `!transform_skip` guard was already inside `dequantize_tb_flat`). `begin_slice` no longer rejects dep-quant slices. A leaf-level test hand-encodes a minimal monochrome intra CU (`intra_luma_mpm_flag` → PLANAR → `tu_y_coded_flag` → §7.3.11.11 residual) with dep_quant off / on and pins the recovered `TransCoeffLevel` arrays — which differ, because the trellis leaves state 0 on odd-parity levels; the walker gate test drives full-picture decodes with both switches.

- round 387: §7.3.11.11 **dependent quantization + sign data hiding live in the residual reader/writer**, plus a `last_sig_coeff` coding fix. `RcOpts { dep_quant, sign_data_hiding }` threads the two §7.3.7 slice-level switches into new `decode_tb_coefficients_opts` / `encode_tb_coefficients_opts` entry points (the historical signatures delegate with both off). dep_quant runs the §7.4.12.11 eq. 198 `QStateTransTable` trellis — read as `[parity][state]`, the only reading under which all four states are reachable from `QState = 0` — through pass 1 (`AbsLevelPass1 & 1` advance) and pass 3 (`AbsLevel & 1` advance + the QState-dependent §9.3.3.12 eq. 1536 `ZeroPos`), feeds the §9.3.4.2.8 eqs. 1573 / 1574 sig_coeff_flag ctxInc terms (already in `ctx.rs`, now driven), and applies the `TransCoeffLevel = (2·AbsLevel − (QState > 1)) · (1 − 2·sign)` reconstruction re-walking each sub-block from `startQStateSb`. The writer inverts the magnitude map (`AbsLevel = (|t| + (QState > 1)) / 2`) by walking the same trellis in coding order and rejects parity-infeasible inputs. Sign data hiding tracks `firstSigScanPosSb` / `lastSigScanPosSb` across passes 1 / 3, suppresses the first-significant sign bin when the span exceeds 3, and recovers it from the absolute-level-sum parity (writer validates the caller arranged the parity). **Bug fix** exposed by the new dense-TB round-trips: the `last_sig_coeff_*_prefix` writer emitted the raw coordinate as a unary prefix instead of the §7.4.12.11 eqs. 199 / 200 *group index* (doubling-width groups past coordinate 3, remainder in the FL bypass suffix), mis-encoding every TB whose last significant coefficient had a coordinate ≥ 5; additionally both sides carried a §9.3.3.6-divergent TR terminating 0-bin when `prefix == cMax` (e.g. coordinate 3 in a 4×4). Both fixed; a single-coefficient sweep over every position of 9 TB shapes pins the fix, and dep-quant / SDH round-trips cover dense 16×16 pass-1-budget exhaustion, per-sub-block hidden signs, parity-infeasibility rejection, and the §7.3.7 mutual-exclusion.

## [0.0.8](https://github.com/OxideAV/oxideav-h266/compare/v0.0.7...v0.0.8) - 2026-07-03

### Other

- h266 README: LMCS live in decode reconstruction + encoder LMCS knob
- LMCS hardening — CABAC decode-path integration, Main10 lifted inverse map, §8.7.5.3 availT arm
- encoder-side LMCS — mapped-domain IDR coding + LMCS APS/PH/SH wire chain
- §8.5.6.7 eq. 997 CIIP inter-part forward mapping + §7.4.8 sh_lmcs/scaling-list PH-in-SH inference
- §8.7.5.3 luma-dependent chroma residual scaling on intra + inter chroma paths
- §8.7.5.2 forward luma mapping (predMapSamples) on the inter reconstruction paths
- accept LMCS slices + §8.8.2 picture inverse luma mapping in the loop-filter stack
- §8.5.3 DMVR bilateral-matching search rebuilt spec-exact
- h266 README: correct affine-BDOF note (spec-prohibited, not a follow-up)
- thread parsed bcw_idx into affine non-merge (AMVP) bi-pred reconstruction
- §8.5.1 DMVR multi-16x16-sub-block split reconstructed to pixels
- §8.5.1 DMVR reconstructed to pixels on single-sub-block bi-pred merge
- §8.5.3.1 DMVR minSad early-out + ph_dmvr_disabled plumbing
- test affine sub-block merge zero-MV pad reconstruction
- §8.5.5.6 fourth-corner temporal MV into constructed affine-merge cands
- §8.5.5.2 inherited affine-merge candidate carries neighbour bcwIdxN
- §8.5.5.3 SbTMVP (SbCol) sub-block-temporal merge to pixels
- §8.5.6.6.2 BCW (eq. 981) on the affine bi-pred path
- §8.5.5.2 affine sub-block merge reconstructed to pixels
- thread parsed bcw_idx into non-merge bi-pred reconstruction
- h266 README: r372 inter-prediction updates
- §8.7.4.6 transform-skip in joint Cb-Cr inter residual
- CU-level chroma QP offset in inter residual reconstruction
- §8.5.5.8 constructed affine CPMVP wired into affine-AMVP recon
- §8.7.4.6 transform-skip inter residual reconstruction
- README — round 369 SPS derivations + slice-header tail
- §7.4.3.4 ChromaQpTable derivation + clamped lookup helper
- §7.4.3.4 NumExtraPhBits/NumExtraShBits + fix PH ph_extra_bit over-read
- §7.4.3.22 Log2TransformRange from SPS range extension at all TB sites
- §7.4.10.6 capture PPS CU-chroma-QP-offset list + wire CuQpOffsetC?
- §8.7.1 chroma-QP slice-level offsets into reconstruction
- §7.3.7 slice-header range-extension tail (ts rice idx + reverse-last-sig)
- refresh reconstruct_leaf_cu_inter_affine_amvp doc for live inherited CPMVP
- §8.5.5.7 inherited affine CPMVP via per-CB affine CPMV store
- transform-skip residual coding on the intra chroma Cb/Cr paths
- §7.3.11.12 transform-skip residual coding wired to intra luma pixels
- §8.7.4.1 explicit-MTS parse-to-pixels fixture + README/CHANGELOG
- §8.4.5.2.7 wide-angle remap lifts non-square restriction on inverse LFNST
- §8.7.4.1 implicit + explicit MTS wired into intra luma reconstruction
- §8.7.4.1 inverse LFNST into intra reconstruction + parse-to-pixels fixture
- §7.3.11.5 lfnst_idx CABAC parse + gating wired into intra TU path
- §8.7.4.1-.3 inverse LFNST — matrices + set selection + corner fold
- §7.3.11.11 LFNST/MTS DC-only + zero-out gating flags from residual_coding()
- affine AMVP bi-pred parse-to-pixels test + README/CHANGELOG
- affine non-merge (AMVP) parse-to-pixels fuse (§8.5.5.5)
- §8.5.5.5 affine MVD cumulative fold (eqs. 660-663)
- §8.5.6.6.2 affine bi-prediction reconstruction to pixels
- §8.5.5.3 / §8.5.6 affine uni-pred reconstruction to pixels
- §7.4.12.11 / §8.7.2 joint Cb-Cr inter residual reconstruction
- README + CHANGELOG — non-merge AMVP reconstruction + SBT + multi-TB tiling now live
- §7.3.11.4 multi-TB tiling for inter CUs exceeding MaxTbSizeY
- §7.4.12.5 SBT geometry + §8.7.4.1 Table-40 inverse transform in the inter residual path
- wire §8.5.2.1 non-merge AMVP inter reconstruction to output pixels
- extract shared inter MC+residual tail into reconstruct_inter_with_chosen
- §D.4.1 picture timing (PT) SEI message (payloadType 1) parser
- subblock-merge inter CUs decode their residual (§7.3.11.10)
- inter residual reconstruction (§8.5.8 + §8.7.5.1)
- round 334: §D.3.1 buffering period SEI message (payloadType 0) typed parser
- round 329: §D.10.1 constrained RASL encoding indication SEI message (payloadType 207) typed parser
- round 325: §D.5.1 DU information SEI message (payloadType 130) typed parser
- round 321: §D.7.1 subpic_level_info SEI message (payloadType 203) typed parser
- round 317: §D.9.1 SEI prefix indication SEI message (payloadType 201) typed parser
- round 314: §D.8.1 SEI manifest SEI message (payloadType 200) typed parser
- refresh to current status, drop per-round changelog cruft
- round 305: §8.5.6.6.3 explicit weighted sample prediction + §7.4.7 chroma weight/offset (eq. 144) derivations
- round 299: §8.7.2 scaling and transformation process — codedCIdx + TuCResMode joint Cb-Cr residual derivation (eqs. 1129–1132)
- round 293: §8.7.4.6 inverse ACT (residual modification for colour-space conversion) — eqs. 1199–1205 YCgCo-R inverse
- round 290: sample-domain LMCS processes — §8.7.5.2 forward + §8.8.2.2/8.8.2.3 inverse luma mapping + §8.7.5.3 chroma residual scaling
- round 281: BitDepth-dependent §7.4.3.19 LMCS derivations (eqs. 93 / 95 – 98 / 100)
- round 278: §7.3.2.19 lmcs_data() typed parser + APS dispatch
- round 274: §7.3.2.9 sei_rbsp() multi-message walker + rbsp_trailing_bits() tail validation
- round 271: §7.3.6 sei_message() header parser (payloadType/payloadSize accumulation)
- round 264: §7.3.2.15 rbsp_slice_trailing_bits() reader-side validator
- round 259: §7.3.2.16 rbsp_trailing_bits() + §7.3.2.17 byte_alignment() typed reader-side validators
- round 255: §7.3.2.11 end_of_seq_rbsp() + §7.3.2.12 end_of_bitstream_rbsp() typed decoders
- round 253: §7.3.2.13 filler_data_rbsp() typed decoder
- round 250: §7.3.2.10 access_unit_delimiter_rbsp() typed decoder
- drop release-plz.toml — use release-plz defaults across the workspace
- round 245: §7.3.3.2 general_constraints_info() typed decoder
- round 242: §7.3.2.5 pps_subpic_id_mapping() typed decoder
- round 239: §7.3.2.22 sps_range_extension() typed decoder
- round 233: decomposed §7.3.10.10 mvd_coding() body parser
- round 230: reader-side affine + AMVR / affine + AMVR + BCW composite walkers for §7.3.10.5 non-merge inter pre-residual
- round 224: reader-side _with_amvr and _with_amvr_and_bcw composite walkers for §7.3.11.7 non-merge inter pre-residual + §7.3.10.10 AMVR + §7.3.10.5 BCW
- round 219: reader-side composite walker for §7.3.11.7 non-merge inter pre-residual
- round 213: encoder-side affine + AMVR / affine + AMVR + BCW composite dispatchers
- round 207: encoder-side §7.3.10.5 multi-CP-MV affine MVD dispatcher
- round 201: encoder-side §7.3.10.5 bcw_idx dispatcher (`bcw_idx_enc`) wired into composite walker
- round 195: encoder-side §7.3.10.10 amvr_flag + amvr_precision_idx dispatcher wired into non-merge inter walker
- round 193: §7.3.10.10 amvr_flag + amvr_precision_idx CABAC reader

### Other


- round 384: **LMCS hardening — full-CABAC decode-path integration test, Main10 lifted-sample inverse mapping, §8.7.5.3 availT arm**. New integration test drives `decode_picture_into` over a real zero-CABAC stream twice (LMCS off / on with a bound APS): the intra-only picture reconstructs bit-identically pre-filter (the §8.7.5.2 pass-through arm), and `apply_in_loop_filters` then matches the per-sample §8.8.2.2 fold exactly (deblock disabled to isolate the §8.8.1 step-1 pass). A BD-10 test pins the narrowed-plane convention — samples are lifted by `BitDepth − 8` before the 10-bit §8.8.2 fold and narrowed back (`OrgCW = 64` payload; narrowed 10 → 10-bit 40 → `InvScaleCoeff[0] = 2340` → 46 → narrowed 11). A third test covers the §8.7.5.3 `availT` gather (CU at `(0, 64)`: aligned corner has no left neighbour, so the top row `y = 63` feeds the eq. 1216 average; the mid-grey fallback would fold as identity and is ruled out).

- round 384: **encoder-side LMCS — the IDR pipeline codes in the mapped luma domain and ships a decodable LMCS chain**. `EncoderConfig::lmcs: Option<LmcsData>` opts the round-45+ IDR pipeline into §8.7.5.2 mapped-domain coding: the §7.4.3.19 derivation validates the payload up front, the source luma is forward-mapped (eq. 1213) before the residual-coding pass (chroma untouched, `ph_chroma_residual_scale_flag = 0`), and the reconstruction is inverse-mapped (§8.8.1 step 1 / §8.8.2.2) BEFORE the deblock / SAO / ALF chain so every filter design compares original-domain recon against the original source — mirroring the decoder's in-loop order. On the wire: `sps_lmcs_enabled_flag = 1`, a new `aps_enc::emit_lmcs_aps_rbsp` ships the §7.3.2.6 LMCS APS (id 0) with the §7.3.2.19 `lmcs_data()` payload (mirror of `parse_lmcs_data`, with range checks), the §7.3.2.8 PH LMCS chain (`ph_lmcs_enabled_flag` / `ph_lmcs_aps_id` / `ph_chroma_residual_scale_flag`) lands between the ALF chain and the RPL per the parser's field order, and the slice header carries `sh_lmcs_used_flag = 1` (§7.3.7, separate-PH arm). `LmcsData` is now `Copy` so `EncoderConfig` stays `Copy`. Tests: the emitted SPS / LMCS-APS / PH / SH all parse back with the exact payload and flags, and the LMCS reconstruction clears the 30 dB PSNR_Y floor within 6 dB of the LMCS-off baseline (proving the recon left the mapped domain).

- round 384: §8.5.6.7 eq. 997 **CIIP inter-part forward mapping** + §7.4.8 **`sh_lmcs_used_flag` / `sh_explicit_scaling_list_used_flag` PH-in-SH inference**. A CIIP CU's INTER prediction part is now forward-mapped (with the eq. 997 `Clip1`) BEFORE the eq. 998 weighted blend when the slice uses LMCS — the §8.7.5.2 `ciip_flag == 1` pass-through arm exists precisely because the mapping already happened inside the CIIP combine (the intra part passes through: its reference samples come from the mapped-domain reconstruction; `cIdx == 0` only, chroma blends unmapped). Previously the CIIP path skipped the mapping entirely. The stateful slice-header parser also gains the §7.4.8 absent-flag inferences: `sh_lmcs_used_flag` and `sh_explicit_scaling_list_used_flag` infer to `sh_picture_header_in_slice_header_flag ? ph_*_enabled_flag : 0` (previously always 0). Tests: a CIIP merge CU over a constant reference pins the blend to `(w·intra + (4 − w)·FwdMap(inter) + 2) >> 2` per-sample and rules out the unmapped blend; slice-header tests cover the PH-in-SH inferred-1 / inferred-0 arms and the transmitted-bit arm.

- round 384: §8.7.5.3 **luma-dependent chroma residual scaling live on the intra + inter chroma reconstruction paths**. `CtuWalker::set_lmcs` gains the `ph_chroma_residual_scale_flag` picture-header gate. A per-4x4-cell CU-origin grid (written alongside the intra grid as each leaf CU commits) resolves the `( xCuCb, yCuCb )` coding unit containing the `sizeY = Min( CtbSizeY, 64 )`-aligned luma corner (the current CU when the corner falls inside it); `lmcs_chroma_var_scale_for_cu` then runs the §8.7.5.3 ordered steps — §6.4.4-style `availL` / `availT`, the `recLuma[]` left-column / top-row gather over the mapped-domain reconstructed luma with the picture-bound clamps, the eq. 1216 rounded average (eq. 1217 mid-grey when neither side is available), the §8.8.2.3 `idxYInv` scan, and the eq. 1218 `ChromaScaleCoeff[ idxYInv ]` lookup. The eqs. 1219 / 1220 fold (`Clip3` residual clamp + `Sign·(( Abs·varScale + 2^10 ) >> 11)` scale) is applied to the residual array right before the reconstruction add on all four chroma residual sites: inter Cb / Cr (`add_inter_residual_plane*`), inter joint Cb-Cr (both §8.7.2-derived components), and the intra chroma TB path (`reconstruct_chroma_plane`). The `nCurrSw * nCurrSh <= 4` pass-through bullet gates at the CU chroma dims; an uncoded TB's all-zero residual matches the eq. 1221 arm. Tests: the eq. 1217 mid-grey path pinned exactly against the eq. 1220 fold on an inter Cb TB (`varScale = 1638` from `lmcsDeltaCrs = +4`, luma / Cr untouched), and a two-band payload proving the eq. 1216 left-column average is consulted (mid-grey would fold as identity).

- round 384: §8.7.5.2 **mapped-domain luma reconstruction (`predMapSamples`) live on every inter path**. When the slice uses LMCS, a MODE_INTER CU with `ciip_flag == 0` forward-maps its motion-compensated luma prediction in place through the eq. 1213 `idxY = pred >> Log2(OrgCW)` / `LmcsPivot + (ScaleCoeff·(pred − InputPivot) + 2^10) >> 11` fold (`lmcs_forward_map_luma_rect`), so the eq. 1214 residual add — and every later mapped-domain read (intra reference samples, the upcoming §8.7.5.3 `invAvgLuma` neighbourhood) — sees mapped values. Wired at the shared `add_inter_cu_residual` choke point (covering translational merge / skip, MMVD, AMVP, SbTMVP and affine sub-block merge — with the `ciip_flag == 1` pass-through arm, since a CIIP prediction already blends mapped-domain intra samples), plus the GPM blend tail and the affine non-merge (AMVP) entry point. Intra / BDPCM / ISP paths are untouched per the §8.7.5.2 pass-through list (`predMapSamples = predSamples`). New test drives a P-slice zero-MV merge CU over a gradient reference: stage 1 pins the reconstruction to the per-sample eq. 1213 fold, stage 2 runs the §8.8.1 in-loop inverse pass and pins the exact round-trip on every bin-`>= 1` sample.

- round 384: §8.8.1 step 1 / §8.8.2 **LMCS accepted by the CTU walker + picture inverse mapping live in the in-loop filter stack**. `CtuWalker::begin_slice` no longer rejects `sh_lmcs_used_flag`; a new `CtuWalker::set_lmcs` installs the `ph_lmcs_aps_id`-referenced `lmcs_data()` payload (running the §7.4.3.19 BitDepth-bound derivations against the active SPS, with every conformance band enforced at bind time) into a per-slice `LmcsBinding`. `apply_in_loop_filters*` now runs the §8.8.1 step-1 picture inverse mapping process for luma samples (§8.8.2.1) BEFORE deblocking whenever the slice used LMCS: every reconstructed (mapped-domain) luma sample goes through the §8.8.2.3 eq. 1224 piecewise-index scan + the §8.8.2.2 eqs. 1222 / 1223 `InvScaleCoeff` fold; the `sh_lmcs_used_flag == 0` arm keeps the pass an identity. `decode_picture_into` fails fast when the slice signals LMCS but no APS payload was bound (decoding would silently produce unmapped pixels). New tests: inverse-map pass against the per-sample fold over a full gradient plane (chroma untouched), bound-but-unused payload no-op, non-conforming payload rejected at bind time, and the decode-time missing-binding gate.

- round 381: §8.5.3 **DMVR bilateral-matching search rebuilt spec-exact (bilinear interpolation + sub-sampled SAD + parametric refinement)**. The `dmvr` module's refinement core no longer approximates the search with the 8-tap MC filter + a floating-point parabola. It now implements the §8.5.3 process literally: (1) §8.5.3.2.1 / §8.5.3.2.2 builds ONE `(sbWidth + 2·srRange) × (sbHeight + 2·srRange)` bilinear prediction array per list using the 2-tap Table-26 `fbL` luma filter (`bilinear_sample` / `bilinear_pred_array`, with the eqs. 624 – 639 BitDepth shifts + eqs. 633 / 634 edge clamping); (2) §8.5.3.3 SADs over shifted windows of those arrays (`sad_at_offset`) with the eq. 640 even-row sub-sampling (`2·y`) and the eq. 641 `sad −= sad >> 2` bias on the `(0, 0)` candidate; (3) §8.5.3.4 array-entry selection in the spec scan order (`dY` outer, `dX` inner, strict `<`); (4) §8.5.3.5 parametric refinement via the exact §8.5.3.5.2 integer-division pseudo-code (`delta_mv_component`: bit-by-bit division, `denom == 0 → 0`, `sadMinus == sadCenter → −8`, `sadPlus == sadCenter → +8`, bounded to `[−8, +8]`), gated on the §8.5.3.1 `|intOffX| != 2 && |intOffY| != 2` subPelFlag; (5) eqs. 618 / 619 `dMvL1 = −dMvL0`. The `(0, 0)` baseline is computed once and the §8.5.3.1 `minSad >= sbWidth*sbHeight` early-out skips the integer + parametric passes. `apply_dmvr` (BitDepth-8 `u8`-plane wrapper) and `DmvrRefineResult` keep their signatures, so the CTU wiring (single + multi-16×16-sub-block paths) is unchanged. The approximate `refine_mv_pair` / `DmvrPredictor` / `PlanePairPredictor` / `parabolic_half_pel` surface is replaced by `refine_mv_pair_bd` (bit-depth-parameterised). New unit tests pin the bilinear integer/half-pel samples, the §8.5.3.5.2 edge equalities + bounds, and the eqs. 618 / 619 L1-negation invariant; the integer-shift recovery + early-out + bi-pred-SSE tests carry over.

- round 378: §8.5.6.6.2 **parsed `bcw_idx` threaded into the affine non-merge (AMVP) bi-pred reconstruction**. `reconstruct_leaf_cu_inter_affine_amvp` gains a `bcw_idx` argument; its bi-pred branch now routes through `reconstruct_affine_inter_bi_bcw` (eq. 981 weighted blend for `bcwIdx ∈ 1..=4`, eq. 980 average for 0) instead of the hardcoded eq. 980 wrapper, and the affine CB record stored for later §8.5.5.2 inherited-affine-merge inheritance carries the weight (bi-pred CUs only; uni-pred stores 0). This closes the round-372 "the parsed affine-AMVP `bcw_idx` is not yet threaded into this decision" gap. Test `reconstruct_leaf_cu_inter_affine_amvp_bipred_bcw_weights` pins L0≡40 / L1≡200 → 120 for `bcw_idx==0` vs 240 for `bcw_idx==3` (w0=−2, w1=10) and asserts the stored record's `bcw_idx == 3`.

- round 378: §8.5.1 eqs. 452 – 459 **DMVR multi-16×16-sub-block split reconstructed to pixels**. A bi-pred merge CU wider or taller than 16 luma samples now splits into `numSbX = cbWidth >> 4` × `numSbY = cbHeight >> 4` 16×16 sub-blocks (`numSbX/numSbY == 1` for the ≤16 dimension); each sub-block is independently §8.5.3.1-refined from the CU's candidate MVs and runs its own §8.5.6 eq. 980 default-weighted bi-pred MC (luma + 4:2:0 chroma) at the sub-block origin, bypassing the shared CU-wide MC. The path is opt-in (`sps_dmvr_enabled_flag` + `!ph_dmvr_disabled_flag`, both default-off) so no existing default-path test changes. Test `reconstruct_leaf_cu_inter_merge_dmvr_multi_subblock_to_pixels` drives a 32×16 (numSbX = 2) B-slice merge CU with per-sub-block-distinct reference shifts and proves both 16×16 sub-blocks differ from the DMVR-off baseline. Follow-up: BDOF on the per-DMVR-sub-block grid (the multi-sub-block path runs the plain blend; BDOF + DMVR co-occur per spec).

- round 378: §8.5.1 / §8.5.3 **DMVR (decoder-side MV refinement) reconstructed to pixels on the single-sub-block bi-pred merge path**. `reconstruct_inter_with_chosen` now derives the §8.5.1 `dmvrFlag` (`sps_dmvr_enabled_flag`, `!ph_dmvr_disabled_flag`, general-merge bi-pred, symmetric STRP POC bracket, `!mmvd_merge_flag`, `!ciip_flag`, `bcwIdx == 0`, no weighted-pred, `cbW >= 8 && cbH >= 8 && cbW*cbH >= 128`) and, for the single-sub-block case (`cbW <= 16 && cbH <= 16`, i.e. `numSbX == numSbY == 1`), runs the §8.5.3.1 bilateral-matching search (`crate::dmvr::apply_dmvr`) to refine the per-list MVs before the §8.5.6 motion compensation (and the existing §8.5.6.5 BDOF, which then operates on the refined MVs). Per the §8.5.1 NOTE above eq. 460 the refined `refMvLX` drives MC while the **unrefined** `MvLX` is what feeds the spatial-MVP + deblocking processes, so the per-picture motion-field store keeps the pre-DMVR MVs. Test `reconstruct_leaf_cu_inter_merge_dmvr_refines_to_pixels` drives a B-slice merge CU with two ±2-shifted band-limited references through the live `reconstruct_leaf_cu` dispatch and proves DMVR-on pixels differ from the DMVR-off baseline while the motion-field store still holds the unrefined zero MV. Follow-ups: the §8.5.3.2.1 bilinear bilateral-matching interpolation (the search currently reuses the 8-tap MC as an approximation) and the separate `MvDmvrLX` field for temporal (collocated) derivation.

- round 378: §8.5.3.1 **DMVR `minSad >= sbWidth * sbHeight` early-out + `ph_dmvr_disabled_flag` plumbing**. `refine_mv_pair` now probes the `(0, 0)` baseline SAD first and, when it falls below `sbWidth * sbHeight`, returns the initial MVs with `dMvLX == 0` (the spec's "When minSad is greater than or equal to sbHeight * sbWidth" gate above eqs. 616 – 619) instead of always running the 5×5 integer search + parametric half-pel pass. The CTU decoder gains a `ph_dmvr_disabled` field (defaulting to DMVR-off) with `set_ph_dmvr_disabled`, mirroring the existing `ph_bdof_disabled` plumbing, so a picture-header bit can gate the §8.5.1 `dmvrFlag` derivation. Test `refine_mv_pair_early_out_when_baseline_sad_below_threshold` proves identical references with zero initial MVs (baseline SAD 0 < 256) leave both refined MVs unchanged.

- round 375: §8.5.5.6 **fourth-corner (temporal bottom-right) wired into the constructed affine-merge candidates**. The sub-block merge walker's `corner3` was hardcoded `UNAVAILABLE`, so only Const1 / Const5 / Const6 (the corner-3-independent candidates) could light up. `read_temporal_corner3` now derives the §8.5.5.6 fourth corner from the §8.5.2.11 collocated temporal MV per active list (`derive_amvp_col_candidate`, `refIdxLXCorner[3] = 0`, AMVR-rounded with the default 1/4-luma shift, L1 only OR-folded on B-slices), so the corner-3-dependent triples Const2 / Const3 / Const4 (§8.5.5.6, gated by `sps_6param_affine_enabled_flag`) now contribute to `build_subblock_merge_cand_list`. Behaviour is unchanged when no collocated picture is bound (corner3 stays unavailable).

- round 375: §8.5.5.2 eqs. 681 – 684 **inherited affine-merge candidate now carries the neighbour CB's `bcwIdxN`**. `AffineCbRecord` gains a `bcw_idx: u8` field stored by the affine sub-block merge path (the picked candidate's `bcw_idx`); `NeighbourAffineQuery` surfaces it, and `derive_inherited_affine_merge_side` copies it into the inherited `AffineMergeCandidate` when the neighbour is bi-pred (uni-pred neighbours have no meaningful weight index → 0). Combined with the round-375 BCW affine bi-pred wiring, a merge CU inheriting from a bi-pred affine neighbour that carried a `bcwIdx ∈ 1..=4` now applies the eq. 981 weighted blend. The affine-AMVP store still writes `0` (its parsed `bcw_idx` is not yet threaded into the decision). Test `affine_subblock_merge_inherits_neighbour_bcw_idx` stores a bi-pred affine neighbour with `bcw_idx == 3`, inherits it through the live merge dispatch, and pins L0≡40 / L1≡200 → 120 for `bcw_idx==0` vs 240 for `bcw_idx==3`.

- round 375: §8.5.5.3 **SbTMVP (`SbCol`) sub-block-temporal merge reconstructed to pixels**. The sub-block merge walker now builds the SbTMVP record (`build_sbtmvp_record`): the §8.5.5.3 first-bullet gate (`is_sbtmvp_available`), the §8.5.5.4 A1-neighbour `tempMv` derivation (`derive_temp_mv`, §8.5.2.14 rightShift=4/leftShift=0 rounding), the eqs. 711–718 centre / grid geometry, and the §8.5.5.4 CU-centre collocated read (eqs. 729–731 clip → §8.5.2.12 sbFlag=1 via `derive_collocated_mv_subblock_pub`) that seeds `ctrMvLX` / `ctrPredFlagLX`. When the §8.5.5.3 step-3 `availableFlagSbCol` (`record.is_sb_col_available()`) holds, the SbCol candidate occupies slot 0 of `build_subblock_merge_cand_list` and `reconstruct_leaf_cu_sbtmvp` fills the per-8×8-sub-block grid (`fill_subblock_motion`) and runs translational MC per sub-block — uni-pred (`predict_luma_block` + 4:2:0 chroma) or §8.5.6.6.2 eq. 980 default-weighted bi-pred — reading the collocated motion from `RefPicList[X][0]`. The §8.5.5.9 grid is broadcast into the motion field and the affine store is cleared (SbTMVP is translational at sub-block granularity). `no_backward_pred_flag` drives the §8.5.2.12 LY fallback. Test `reconstruct_leaf_cu_sbtmvp_to_pixels` binds a collocated picture with a uniform zero-MV inter motion field and proves the SbTMVP merge CU copies `RefPicList[0][0]` verbatim and stamps MODE_INTER cells into the motion field.

- round 375: §8.5.6.6.2 **BCW (eq. 981) wired onto the affine bi-pred path**. `reconstruct_affine_inter_bi` always formed the eq. 980 equal-weight average regardless of the candidate's `bcwIdx`. A new `reconstruct_affine_inter_bi_bcw` takes the `bcw_idx` and routes the luma + 4:2:0 chroma composite through `bi_blend_plane_region_bcw` — `Clip1((w0·p0 + w1·p1 + 4) >> 3)` with `w1 = BCW_W_LUT[bcw_idx]`, `w0 = 8 − w1` — when `bcw_idx ∈ 1..=4`, falling back to the eq. 980 average for `bcw_idx == 0` (so the old `reconstruct_affine_inter_bi` is now a `bcw_idx == 0` wrapper). The §8.5.5.2 affine sub-block merge bi-pred path threads the picked candidate's `bcw_idx` (constructed candidates propagate the corner's `BcwIdx` per §8.5.5.6) into the blend. Test `reconstruct_affine_inter_bi_bcw_applies_eq981_weights` pins L0≡40 / L1≡200 → 120 for `bcw_idx==0` vs 240 for `bcw_idx==3` (w0=−2, w1=10) across the luma block.

- round 375: §8.5.5.2 **affine sub-block MERGE reconstructed to pixels**. A merge CU with `general_merge_flag == 1` + `merge_subblock_flag == 1` previously fell through the regular-merge translational candidate; `reconstruct_leaf_cu_inter` now routes it to the new `reconstruct_leaf_cu_inter_subblock_merge`. That walker builds the §8.5.5.2 sub-block merge list — inherited A (A0→A1) / inherited B (B0→B1→B2) candidates derived per §8.5.5.5 from the per-CB affine CPMV store (`derive_inherited_affine_merge_side`, both lists, the eqs. 736–739 `isCTUboundary` bottom-row path), constructed Const1..6 per §8.5.5.6 from the regular per-list motion field at the four corner cascades (`read_constructed_merge_corner`), and the zero-MV pad — then `pick(merge_subblock_idx)` selects the entry and the picked candidate's per-list CPMVs drive `reconstruct_affine_inter_uni` / `reconstruct_affine_inter_bi`. The §8.5.5.9 per-sub-block MV grid is broadcast into the motion field (`write_affine_subblock_motion_field`) and the affine CB record is stored, so a later CU's §8.5.5.7 inherited scan recovers this merge block's CPMVs. The shared §8.5.8 inter-residual tail was factored out of `reconstruct_inter_with_chosen` into `add_inter_cu_residual` so both the translational and sub-block-merge paths layer residual identically. The §8.5.5.3 SbTMVP (`SbCol`) candidate surfaces `Unsupported` (follow-up). Test `reconstruct_leaf_cu_inter_affine_subblock_merge_inherited_to_pixels` stores an affine neighbour, then drives a merge CU through the live `reconstruct_leaf_cu` dispatch and proves its pixels equal an affine-AMVP CU at the same position with zero MVDs (both land on the inherited CPMVs) and differ from the zero-CPMV baseline, plus the affine CB record is stored.

- round 372: §8.5.6.6.2 **parsed `bcw_idx` threaded into the non-merge bi-pred reconstruction**. `NonMergeInterData` gains a `bcw_idx: u8` field (the §7.3.10.5 `bcw_idx[x0][y0]` the parser already reads via `read_bcw_idx_gated`); `reconstruct_leaf_cu_inter_amvp` now writes it onto the `chosen` `MvField` instead of hardcoding 0, so an explicit-bi non-merge CU with `bcw_idx ∈ 1..=4` takes the eq. 981 `BCW_W_LUT` weighted blend in the shared bi-pred tail rather than the eq. 980 equal-weight average. Test `reconstruct_leaf_cu_inter_amvp_bipred_bcw_weights` pins L0≡80 / L1≡200 → 140 for `bcw_idx==0` vs 230 for `bcw_idx==3` (w0=−2, w1=10).

- round 372: §8.7.2 + §8.7.4.6 **transform-skip honoured in the joint Cb-Cr inter residual path**. `add_inter_joint_cbcr_residual` previously hardcoded `transform_skip = false` / `CodedTransform::Transform`; it now takes the coded component's `transform_skip_flag` (Cb for `TuCResMode ∈ {1,2}`, Cr for mode 3) and, when set, dequantises with `transform_skip = true` + dispatches `CodedTransform::Skip` so the single coded chroma TB bypasses the inverse transform before the eq. 1130 – 1132 sign/shift split derives both planes. Test `reconstruct_leaf_cu_inter_joint_cbcr_transform_skip` proves a lone DC level lifts only chroma (0,0) of both planes with no DCT spreading (cSign = +1 → Cb == Cr).

- round 372: §7.4.10.6 + §8.7.1 **CU-level chroma QP offset (`CuQpOffsetCb` / `CuQpOffsetCr` / `CuQpOffsetCbCr`) wired into the inter residual chroma reconstruction**. `add_inter_residual_plane{,_tr}` previously hardcoded the §8.7.1 eq. 1147/1148 `CuQpOffsetC?` term to 0; the inter chroma path now indexes `pps_c?_qp_offset_list[cu_chroma_qp_offset_idx]` when `cu_chroma_qp_offset_flag == 1` (matching the intra path), and the §8.7.2 joint Cb-Cr path adds `pps_joint_cbcr_qp_offset_list[idx]` to its eq. 1149 joint QP. Luma / SBT / >64-tile calls pass 0 (no chroma offset). Test `reconstruct_leaf_cu_inter_chroma_qp_offset_changes_recon` proves a +10 offset shifts the inter Cb dequant scale, changing the reconstruction vs. the no-offset path.

- round 372: §8.5.5.8 **constructed affine CPMVP wired into the affine-AMVP reconstruction path**. `reconstruct_leaf_cu_inter_affine_amvp` previously passed `constructed_full = None` / empty `constructed_corners` into `build_affine_mvp_cand_list`, so step 6 (constructed candidate) and step 7 (single-corner fallback) of §8.5.5.7 never fired. New `CtuWalker::derive_constructed_affine_corners` runs the three per-corner cascades — TL = {B2 (xCb−1,yCb−1), B3 (xCb,yCb−1), A2 (xCb−1,yCb)}, TR = {B1 (xCb+cbW−1,yCb−1), B0 (xCb+cbW,yCb−1)}, BL = {A1 (xCb−1,yCb+cbH−1), A0 (xCb−1,yCb+cbH)} — reading the **regular per-sample motion field** (`MvLX[xNb][yNb]`, eqs. 841 – 846), so translational neighbours (absent from the affine CPMV store) now contribute. Each pick applies the §6.4.4 availability + `PredFlagLX==1 ∧ DiffPicOrderCnt==0` gate with the `Y=1−X` cross-list fallback, then AMVR-rounds (new pub `round_constructed_corner_amvr`). The assembled `availableConsFlagLX` candidate + the three corners feed `AffineMvpListInputs`. Test `affine_amvp_constructed_cpmvp_from_motion_field` proves a uniform translational neighbour yields a constructed candidate equal to the neighbour MV at every CP, differing from the zero-MV-pad baseline and matching a uniform-CPMV affine recon byte-for-byte.

- round 372: §7.3.11.5 + §8.7.4.6 **transform-skip inter residual reconstruction**. The inter `transform_unit()` residual path (`decode_inter_transform_unit` / `read_inter_chroma_residual`) now parses `transform_skip_flag[x0][y0][cIdx]` for luma, Cb and Cr on the §7.3.11.5 gate (`sps_transform_skip_enabled_flag && tbW ≤ MaxTsSize && tbH ≤ MaxTsSize && !cu_sbt_flag`; BDPCM/ISP gates never fire for inter) and dispatches `residual_ts_coding()` when the flag is 1 and `sh_ts_residual_coding_disabled_flag == 0`. The flags propagate onto `LeafCuInfo::{transform_skip_luma,transform_skip_cb,transform_skip_cr}` and into reconstruction: `add_inter_residual_plane{,_tr}` take a `transform_skip` argument and, per §8.7.4.6, bypass the separable inverse transform (`res[x][y] = d[x][y]`) using the dequant `transform_skip = true` (m = 16) path — exactly the intra TS convention. SBT and >64 multi-TB tiles pass `false` (the gate excludes both). Test `reconstruct_leaf_cu_inter_transform_skip_luma_no_spread` proves a lone DC level lifts only sample (0,0) with no DCT spreading, the defining TS contrast.

- round 369: §7.4.3.4 eqs. 54 – 57 **`ChromaQpTable` derivation + clamped lookup**. New `ChromaQpTable::build(qp_bd_offset) -> Vec<i32>` materialises the `ChromaQpTable[k]` mapping array for `k ∈ [−QpBdOffset, 63]` from the parsed `(sps_delta_qp_in_val_minus1, sps_delta_qp_diff_val)` pivot runs + `qp_table_start_minus26`: the qpInVal / qpOutVal pivot fold (`qpOut += delta_in_minus1 ^ delta_diff`), the eq. 57 below-anchor decrement, the per-pivot linear interpolation `(out_delta·m + sh) / denom`, and the above-last-pivot increment. `ChromaQpTable::map_qp(built, qp_i, qp_bd_offset)` does the §8.7.1 clamped lookup. Tests pin the single-zero-point table (`qpIn = [26, 27]` → identity below 26, plateau at 26 across {26, 27}, +1/step above) and a `(3, 1)` interpolation case. **Not yet wired into reconstruction**: the chroma dequant still uses the legacy `chroma_qp_identity` clamp, which diverges from the real `(0,0)` table at `k ≥ 27`; swapping it shifts chroma output, so it needs a fixture pass first (follow-up).

- round 369: §7.4.3.4 eq. 41 **`NumExtraPhBits` / `NumExtraShBits` derivation** + picture-header over-read fix. The SPS parser previously *skipped* the `sps_extra_ph_bit_present_flag[i]` / `sps_extra_sh_bit_present_flag[i]` bits without counting how many were 1; it now derives `num_extra_ph_bits` / `num_extra_sh_bits` (eq. 41) onto `SeqParameterSet`. The picture-header parser was consuming the `sps_num_extra_ph_bytes * 8` upper bound for the `ph_extra_bit[i]` loop — an over-read whenever any present-flag was 0; it now consumes exactly `NumExtraPhBits`. Test: `sps_derives_num_extra_ph_sh_bits_from_present_flags` asserts a 3-of-8 PH / 2-of-8 SH pattern derives counts 3 / 2 (and all-zero flags → 0 despite a signalled byte each).

- round 369: §7.4.3.22 eq. 106 **`Log2TransformRange` from the SPS range extension** threaded through every coded-TB reconstruction site. The dequant clip + inverse-transform intermediate clamp + inverse-LFNST `CoeffMin/Max` previously hardcoded `Log2TransformRange = 15` at all six reconstruction sites (intra luma, intra chroma, intra ISP subpartition, inter per-component, inter joint Cb-Cr, and the LFNST corner clip), silently ignoring `sps_extended_precision_flag`. New `CtuWalker::log2_transform_range()` returns the §7.4.3.22 `Max(15, Min(20, BitDepth + 6))` extended-precision range when the optional `sps_range_extension()` block sets the flag (only reachable at `BitDepth > 10`), else `15`. Also removes a stray `eprintln!("DBG …")` left in the inter joint Cb-Cr path. Test: `walker_log2_transform_range_honours_extended_precision` (no-block → 15; extended at BitDepth 12 → 18; flag-off-with-block → 15).

- round 369: §7.4.10.6 **PPS CU-chroma-QP-offset list** captured + wired into the §8.7.1 `CuQpOffsetCb` / `CuQpOffsetCr` term. The PPS parser previously *walked past* `pps_cb_qp_offset_list[]` / `pps_cr_qp_offset_list[]` / `pps_joint_cbcr_qp_offset_list[]` (only retaining the enable gate); they are now stored on `PicParameterSet` (and the list length bound tightened to the §7.4.3.5 `[0, 5]` range). New `ctu::cu_chroma_qp_offset(c_idx, flag, idx, cb_list, cr_list)` implements eqs. 193 / 194 (`pps_c?_qp_offset_list[cu_chroma_qp_offset_idx]` when `cu_chroma_qp_offset_flag == 1`, else 0), and the intra chroma reconstruction now feeds the per-CU `CuQpOffsetC?` term into `chroma_qp_offset_sum` instead of the previous hardcoded 0. Tests: a PPS parse test asserting the three lists are retained (`[4, -5]` / `[-2, 1]` / `[6, 0]`), and a `cu_chroma_qp_offset` unit test pinning the index / flag-clear / luma / out-of-range / empty-list cases. Follow-up: thread the per-CU idx into the inter residual call site (it does not currently carry `LeafCuInfo`).

- round 369: §8.7.1 **chroma-QP slice-level offsets** plumbed into reconstruction. The §8.7.1 eqs. 1147 / 1148 chroma-QP derivation now adds `sh_cb_qp_offset` / `sh_cr_qp_offset` (parsed but previously dropped) on top of the PPS offset across all three coded-chroma dequant sites: the intra per-component path, the inter per-component path (`add_inter_residual_plane`), and the inter joint Cb-Cr path (`add_inter_joint_cbcr_residual`, which now uses the eq. 1149 joint term `pps_joint_cbcr_qp_offset_value + sh_joint_cbcr_qp_offset`). New `ctu::chroma_qp_offset_sum(c_idx, …)` helper folds the per-component PPS + slice + CU offsets (Cb / Cr column selected by `c_idx`; CU-level `CuQpOffsetC?` stays 0 until the §7.4.10.6 chroma-offset list is plumbed). Test: `chroma_qp_offset_sum_threads_slice_level_offsets` pins the Cb / Cr column selection + additive fold. Follow-up: the §7.4.10.6 PPS `cu_chroma_qp_offset_list` values for the CU-level term.

- round 369: §7.3.7 **slice-header range-extension tail** — `sh_ts_residual_coding_rice_idx_minus1` (`u(3)`) and `sh_reverse_last_sig_coeff_flag` (`u(1)`) are now parsed when the optional `sps_range_extension()` block (§7.3.2.22) is present and sets their respective gates. The rice idx is read only when `!sh_ts_residual_coding_disabled_flag && sps_ts_residual_coding_rice_present_in_sh_flag` (else inferred 0, §7.4.8); the reverse-last-sig flag is read iff `sps_reverse_last_sig_coeff_enabled_flag` (else 0). Replaces the previous stale "SPS range-extension flags not yet parsed → treated as 0" stub, which over-inferred even when the SPS carried the block. Tests: a both-gates-set `u(3)`+`u(1)` consume path, and a TS-disabled branch asserting the rice idx is suppressed while the reverse-last-sig flag (its independent gate) is still read.

- round 364: §8.5.5.7 **inherited affine CPMVP** wired into the affine AMVP reconstruction via a new **per-CB affine CPMV store**. (1) `inter::AffineCbRecord` + `inter::AffineCpmvField` — a 4×4-luma-granularity grid (same geometry as `MotionField`) of `Option<AffineCbRecord>` mirroring the spec's per-position arrays the §8.5.5.7 scan reads: `CbPosX/Y[0][·]` (`xnb`/`ynb`), `CbWidth/Height[0][·]` (`nb_w`/`nb_h`), `MotionModelIdc[·]` (`model`), `MvCpLX` (`cpmvs_l0`/`cpmvs_l1`), `PredFlagLX[·]`, `RefIdxLX[·]`. (2) `CtuWalker` carries an `affine_cpmv_field`; `reconstruct_leaf_cu_inter_affine_amvp` (now `&mut self`) broadcasts the post-fold affine CB record across the blocks it covers via `store_affine_cb`, and the translational-inter (`reconstruct_leaf_cu` motion-field write) + intra (`write_intra_block`) paths clear (`None`) their covered cells so a later scan reads them as non-affine. (3) New walker helpers: `affine_neighbour_query` (samples the store, folds the eq. 60 parallel-merge suppression into `available`), `affine_is_ctu_boundary_above` (`(yNb + nNbH) % CtbSizeY == 0 && yNb + nNbH == yCb`, eqs. 734 / 736–739), and `derive_inherited_affine_side` (the first-available scan over A0/A1 and B0/B1/B2). The §8.5.5.7 A-scan (eqs. 819 / 820) and B-scan (eqs. 821 – 823) now feed real `inherited_a` / `inherited_b` candidates into `build_affine_mvp_cand_list` (via the existing `derive_inherited_affine_mvp_candidate` + the `DiffPicOrderCnt == 0` cross-list `AffineMvpRefContext` gate), so an affine CU with an affine neighbour selects the inherited predictor (eqs. 824 / 826 / 828 / 830 / 840) instead of the step-9 zero-MV pad. Test: a two-CB parse-to-pixels fixture decoding a first affine CB into the store, asserting the store record at the A1 position, then decoding a second adjacent affine CB whose `mvp_l0_flag == 0` predictor is the inherited candidate — output differs from the zero-MV-pad baseline and matches an independent inherited-CPMV recon. Follow-ups: the §8.5.5.8 constructed CPMVP candidate, the affine-merge path contributing to the store, BCW / BDOF on the affine path, and transform-skip inter residual (`residual_ts_coding`, §7.3.11.12).

- round 360 (cont.): **transform-skip on the intra chroma paths** — the §7.3.11.5 `transform_skip_flag[xC][yC][1]` / `[2]` parse gate (`sps_transform_skip_enabled_flag && !BdpcmFlag-chroma && wC/hC <= MaxTsSize && !cu_sbt_flag`) is now wired into the Cb / Cr residual decode, routing a TS chroma TB through `residual_ts_coding()`; `reconstruct_chroma_plane` bypasses the chroma inverse transform per-component when the plane's `transform_skip_flag` is set (§8.7.4.6). New `LeafCuInfo.transform_skip_cb` / `transform_skip_cr`. Test: an 8×8 CU `reconstruct_pipeline` parse-to-pixels test asserting the Cb TS reconstruction bypasses the transform vs. the DCT-II path.

- round 360: §7.3.11.12 **transform-skip residual coding** (`residual_ts_coding()`) wired end-to-end on the intra luma path. (1) `residual::decode_ts_tb_coefficients` implements the full §7.3.11.12 three-pass TS coefficient walker: per-sub-block `sb_coded_flag` (with the `inferSbCbf` last-sub-block inference), pass 1 (`sig_coeff_flag` + **context-coded** `coeff_sign_flag` + `abs_level_gtx_flag[n][0]` + `par_level_flag`), the greater-than-X pass (`numGtXFlags = 5`), and the bypass-`abs_remainder` / level-prediction tail — all budgeted against the shared `RemCcbs = ((1<<(log2W+log2H))*7)>>2` context-bin counter, with the BDPCM-off `Max(absLeft, absAbove)` level-prediction fold. (2) New §9.3.4.2.6/.7/.8/.9/.10 TS ctxInc derivations in `ctx.rs`: `csbf_ctx_ts` + `ctx_inc_sb_coded_flag_ts` (eqs. 1564/1565/1568, `4 + csbfCtx`), `loc_num_sig_and_sum_abs_pass1_ts` (causal left/above neighbourhood), `ctx_inc_sig_coeff_flag_ts` (`60 + locNumSig`), `ctx_inc_par_level_flag_ts` (`32`), `ctx_inc_abs_level_gtx_flag_ts` (eqs. 1576–1581, `64 + sig neighbours` / `67` BDPCM / `67 + j`), and the existing `ctx_inc_coeff_sign_flag_ts`. (3) §7.3.11.5 `transform_skip_flag[x0][y0][0]` parse gate wired into the intra-luma TU walker (`sps_transform_skip_enabled_flag && !BdpcmFlag && tbW/tbH <= MaxTsSize && ISP_NO_SPLIT && !cu_sbt_flag`), routing to `residual_ts_coding()` when set and `sh_ts_residual_coding_disabled_flag == 0`. (4) Reconstruction bypasses the inverse transform for a TS TB (§8.7.4.6 `res[x][y] = d[x][y]`) and `lfnstNotTsFlag` disables LFNST on a TS TB. New `CuToolFlags` fields `transform_skip_enabled` / `ts_residual_coding_rice_idx`; new `LeafCuInfo.transform_skip_luma`; new `ResidualCtxs.coeff_sign` (Table 126) context array. Tests: a full encode→decode TS round-trip on a 4×4 luma TB exercising the level-prediction fold, multi-sub-block / zero-stream TS decode, the 10 new TS ctxInc unit tests, and a `reconstruct_pipeline` parse-to-pixels test asserting TS reconstruction bypasses the transform vs. the DCT-II path. Follow-up: TS on the chroma residual paths + BDPCM-via-`residual_ts_coding`, and `transform_skip_flag` on the inter regular residual path.

- round 356: §8.7.4.1 explicit-MTS **parse-to-pixels fixture** — a `reconstruct_pipeline` test reconstructs a 4×4 intra luma TB with `mts_idx == 1` (DST-VII/DST-VII) vs `mts_idx == 0` (DCT-II/DCT-II) through the full `CtuWalker::reconstruct_leaf_cu` path and asserts (a) the reconstructed pixels differ and (b) the pixel delta equals the public-transform residual delta (prediction is identical), pinning the MTS kernel selection end-to-end.

- round 356: §8.4.5.2.7 **wide-angle remap** lifts the non-square restriction on the inverse-LFNST intra path — non-square intra TBs now reconstruct through the §8.7.4.1 inverse LFNST instead of surfacing `Error::Unsupported`. (1) `lfnst::wide_angle_remap_mode(predModeIntra, nW, nH)` implements §8.4.5.2.7: for `nW > nH` a mode in `2..((whRatio > 1) ? 8 + 2·whRatio : 8)` shifts `+65`; for `nH > nW` a mode in `(((whRatio > 1) ? 60 − 2·whRatio : 60)..=66]` shifts `−67` (`whRatio = |log2 nW − log2 nH|`); square blocks / out-of-range modes are unchanged. (2) `apply_inverse_lfnst` applies the remap internally (single-tree non-ISP luma path: `nW == nTbW`, `nH == nTbH`) so the remapped mode drives both the Table-41 `lfnstTrSetIdx` selection and the eqs. 1165/1166 transpose decision; `CtuWalker::reconstruct_leaf_cu` drops the `n_tb_w != n_tb_h` guard. (3) The post-LFNST separable inverse transform now honours the §8.7.4.1 eqs. 1169/1170 LFNST-active non-zero extent (`nonZeroW = nonZeroH = (nTbW == 4 || nTbH == 4) ? 4 : 8`) instead of the generic eqs. 1171/1172 16/32 ranges, which only apply when LFNST is off. Tests: square-identity, wide-block low-mode `+65` shift, tall-block high-mode `−67` shift, `whRatio == 1` default-bounds, a 4×16 non-square corner-population reconstruct, and a 16×4-vs-8×8 transpose-via-remap divergence. Follow-up: MTS / LFNST on the ISP subpartition + chroma residual paths.

- round 356: §8.7.4.1 **multiple transform selection (MTS)** wired into the intra luma reconstruction path — implicit **and** explicit MTS now drive the separable inverse transform instead of the hard-coded DCT-II/DCT-II. (1) `transform::implicit_mts_enabled_intra` implements the §8.7.4.1 `implicitMtsEnabled` derivation for the regular (non-ISP, non-SBT) single-tree intra branch (`sps_mts_enabled_flag == 1 && sps_explicit_mts_intra_enabled_flag == 0 && lfnst_idx == 0 && IntraMipFlag == 0`); `transform::intra_luma_tr_types` resolves `(trTypeHor, trTypeVer)` to the implicit-MTS DST-VII-for-4..16 kernels (eqs. 1167/1168) when that holds, else the explicit-MTS Table-39 pair keyed on `mts_idx` (0 = DCT-II/DCT-II, 1 = DST-VII/DST-VII, 2 = DCT-VIII/DST-VII, 3 = DST-VII/DCT-VIII, 4 = DCT-VIII/DCT-VIII), with `lfnst_idx != 0` forcing DCT-II. (2) `mts_idx` (§7.3.11.5) CABAC parse: `MtsIdx` `SyntaxCtx` with Table-98 init/shift (12 ctxIdx, 4 per initType), `ctx_inc_mts_idx` (ctxInc = binIdx per Table 132), TR(cMax=4) truncated-unary prefix decode wired into the intra `transform_unit()` path behind the full §7.3.11.5 gate (`lfnst_idx == 0`, non-TS, `Max(w,h) <= 32`, `ISP_NO_SPLIT`, `cu_sbt_flag == 0`, `MtsZeroOutSigCoeffFlag == 1 && MtsDcOnly == 0`, explicit-MTS enable for the CU's prediction mode); inferred 0 when absent. `LeafCuInfo` gains `mts_idx`; `CuToolFlags` gains `mts_enabled` / `explicit_mts_intra_enabled` / `explicit_mts_inter_enabled` (sourced from the already-parsed SPS tool flags). (3) `CtuWalker::reconstruct_leaf_cu` selects the kernels via `intra_luma_tr_types` and applies the eqs. 1171/1172 kernel-dependent non-zero ranges (16 for a DST-VII / DCT-VIII direction, 32 for DCT-II). Tests: four `intra_luma_tr_types` selection cases (implicit DST-VII substitution, master-flag-off fallthrough, MIP / LFNST blocking, explicit Table-39), and an `mts_idx` CABAC round-trip (idx 0..4) + five gate-closed inference cases (no master flag, lfnst on, oversize CB, MtsDcOnly). Follow-ups: the §8.4.5.2.7 wide-angle remap for non-square LFNST TBs, MTS on the ISP / inter / chroma residual paths, and LFNST scaling-matrix interaction.

- round 351: §8.7.4.1 – §8.7.4.3 **inverse LFNST** (low-frequency non-separable secondary transform) driven from `lfnst_idx` parse to pixels. Four pieces land. (1) `residual::decode_tb_coefficients_with_flags` now returns the §7.3.11.11 gating flags (`LfnstDcOnly`, `LfnstZeroOutSigCoeffFlag`, `MtsDcOnly`, `MtsZeroOutSigCoeffFlag`) accumulated during the coefficient sub-block walk; `TbResidualFlags::merge` folds them CU-scoped (logical AND). (2) `lfnst_matrices.rs` transcribes all 16 `lowFreqTransMatrix` tables from §8.7.4.3 (8 for `nTrS == 16`, 8 for `nTrS == 48` assembled from the three `Col` sub-blocks). `lfnst.rs` adds the Table-41 `lfnstTrSetIdx` selection, the §8.7.4.2 1-D non-separable multiply (eq. 1176), and `apply_inverse_lfnst` implementing §8.7.4.1 — gather `u[]` in 4×4 diagonal scan (eqs. 1162–1164), transform, scatter `v[]` into the `nLfnstSize` corner with the `predModeIntra <= 34` / `> 34` transpose (eqs. 1165/1166), zeroing the rest. (3) `lfnst_idx` (§7.3.11.5) CABAC parse: Table-97 init / Table-132 ctxInc (`ctx_inc_lfnst_idx` — bin 0 `treeType != SINGLE_TREE ? 1 : 0`, bin 1 = 2), TR(cMax=2) two-bin decode wired into the intra `transform_unit()` path behind the full §7.3.11.5 gate (intra, `sps_lfnst_enabled_flag`, `Min(w,h) >= 4`, `Max(w,h) <= MaxTbSizeY`, non-TS, MIP exception, `LfnstDcOnly == 0 && LfnstZeroOutSigCoeffFlag == 1`); inferred 0 when absent. (4) `CtuWalker::reconstruct_leaf_cu` applies the inverse LFNST between dequant and the separable inverse transform when `lfnst_idx > 0` (`ApplyLfnstFlag[0]`, eq. 179). Square-TB scope: non-square intra TBs surface `Error::Unsupported` until the §8.4.5.2.7 wide-angle remap feeding the set selection lands. Tests: residual-flag consistency + merge, Table-41 ranges, matrix dims + first-row spot-checks vs spec, 4×4 corner fold, transpose branch, the `lfnst_idx` CABAC round-trip (idx 0/1/2) + disabled / DC-only gate-closed inference, and a reconstruct-pipeline **parse-to-pixels fixture** asserting the lfnst-on vs lfnst-off pixel delta equals the public-pipeline residual delta. Follow-ups: the §8.4.5.2.7 wide-angle remap for non-square TBs, explicit-MTS `mts_idx` parse (the §7.3.11.11 `MtsDcOnly` / `MtsZeroOutSigCoeffFlag` flags are already threaded), and LFNST scaling-matrix (`sps_scaling_matrix_for_lfnst_disabled_flag`) interaction.

- round 347: §8.5.5.5 affine non-merge (AMVP) **parse-to-pixels fuse** — affine inter CUs now decode from parsed CPMV deltas end-to-end. Two pieces land: (1) `affine_amvp::cumulate_affine_mvd_cp` implements the §8.5.5.5 eqs. 660 – 663 differential per-CP MVD fold (`mvdCpLX[0] = MvdCpLX[0]`, `mvdCpLX[cpIdx] = MvdCpLX[cpIdx] + mvdCpLX[0]` for cpIdx ≥ 1 — every higher control point's parsed difference is relative to CP0's), the parser-to-CPMV bridge previously missing between the existing affine MVD parser (`read_non_merge_inter_pre_residual_affine`) and the existing eqs. 664 – 667 final fold (`derive_final_affine_cpmvs`). (2) `CtuWalker::reconstruct_leaf_cu_inter_affine_amvp` is the end-to-end fuse: it takes the parsed `NonMergeInterPreResidualAffineDecision` (per-CP `MvdCpLX` arrays) + the resolved `AmvrShift`, derives `numCpMv = MotionModelIdc + 1`, builds the §8.5.5.7 affine CPMVP candidate list per active list (`build_affine_mvp_cand_list` + `select_affine_mvp` eq. 840), cumulates the per-CP MVDs, folds predictor + cumulative MVD into the final CPMVs, and drives `reconstruct_affine_inter_uni` (uni) / `reconstruct_affine_inter_bi` (bi, §8.5.6.6.2 eq. 980 default-weighted average). This connects the previously-orphaned `derive_final_affine_cpmvs` / `build_affine_mvp_cand_list` (only exercised in unit tests) to the reconstruction path. The §8.5.5.7 inherited / constructed affine-neighbour candidates need a per-CB affine CPMV store not yet kept in the `MotionField`, so they currently resolve to `None` (the list falls through to the §8.5.5.7 step-8 temporal MV + step-9 zero-MV pad — exact for the common non-affine-neighbour case). Four new lib tests: the eqs. 660 – 663 cumulative fold (4-param + 6-param), a zero-MVD round-trip to the predictor CPMVs, a uni-pred parse-to-pixels test pinning the differential CP1 MVD fold against an independent folded-CPMV recon, and a bi-pred parse-to-pixels test. Follow-ups: threading the per-CB affine CPMV store (to enable inherited / constructed affine-neighbour CPMVPs), BCW / BDOF on the affine path, and transform-skip inter residual (`residual_ts_coding`, §7.3.11.12 — still `Error::Unsupported`; its TS-specific CABAC ctxInc helpers are already in place).

- round 344: §8.5.5.3 / §8.5.6 affine uni-prediction reconstruction to pixels — adds `CtuWalker::reconstruct_affine_inter_uni(cb_x, cb_y, cb_w, cb_h, &AffineCpmvs, &ReferencePicture, &mut PictureBuffer)`, the "affine MC to pixels" foundation both the affine-merge and affine-AMVP paths need. Luma runs through the existing `affine::predict_luma_block_affine_prof`, which derives the §8.5.5.9 per-4×4-sub-block MV grid (eqs. 872 – 875), runs the §8.5.6.3.2 affine 6-tap interpolation per sub-block, and applies §8.5.5.8 PROF when `cbProfFlagLX` holds (gated by the new `ph_prof_disabled` picture-header state + `set_ph_prof_disabled` setter). Chroma (4:2:0) implements §8.5.5.3 eqs. 876 – 879: each 4×4 chroma sub-block (covering a 2×2 luma-sub-block group) takes the average of the top-left and bottom-right luma sub-block MVs with the round-toward-zero halving (the new `round_half_toward_zero_div2` helper, eqs. 878 / 879), then runs the §8.5.6.3.4 4-tap chroma MC via `predict_chroma_block`. `reconstruct_affine_inter_bi` predicts each reference list's affine MC into a full-picture-sized scratch at the CU's picture-absolute offset (the §8.5.6.3 affine MC couples the destination position with the reference-read position, so a (0,0)-anchored scratch would read the wrong region) and forms the §8.5.6.6.2 eq. 980 default-weighted average `(a + b + 1) >> 1` over luma + chroma via the new `bi_avg_plane_region` helper. Three new lib tests: a degenerate all-equal-CPMV model reproduces a plain translational `predict_luma_block` (eqs. 872 – 875 collapse to one MV); a genuine 4-param gradient (`cp0 = (0,0)`, `cp1 = (4,0)` int-pel) produces a per-sub-block-varying prediction distinct from a flat copy; and bi-pred of two identical lists equals the single per-list `predict_luma_block_affine_prof(bipred = true)` prediction (averaging two identical predictions is the identity). Follow-up: the parser-side §7.3.11.7 affine-CPMV fuse (multi-CP `MvdLX` parse + §8.5.5.7 affine AMVP candidate list → final CPMVs) that feeds this reconstruction, and BCW / BDOF on the affine path.

- round 344: §7.4.12.11 / §8.7.2 joint Cb-Cr (JCCR) inter residual reconstruction — an inter CU whose `transform_unit()` sets `tu_joint_cbcr_residual_flag == 1` now decodes and reconstructs both chroma residuals from a single coded transform block instead of surfacing `Error::Unsupported`. (1) Syntax: `read_tu_joint_cbcr_residual_flag` (Table 119 init / shift, `ctxInc = 2·tu_cb_coded_flag + tu_cr_coded_flag − 1`) and `read_transform_skip_flag` (Table 118, `ctxInc = cIdx == 0 ? 0 : 1`) added to `residual.rs` with their `SyntaxCtx` init tables; the inter residual walker reads the joint flag when both chroma CBFs are set and derives `TuCResMode` via the new `derive_tu_c_res_mode` (§7.4.12.11). The `read_inter_chroma_residual` helper honours the §7.3.11.10 Cr-`residual_coding()` gate `!(tu_cb_coded_flag && tu_joint_cbcr_residual_flag)`, so the derived component's coefficients are correctly absent from the bitstream. (2) Reconstruction: `CtuWalker::add_inter_joint_cbcr_residual` dequantises the coded component once and invokes the existing §8.7.2 `scaling_and_transformation` orchestrator for both `cIdx = 1` (Cb) and `cIdx = 2` (Cr), applying eqs. 1130–1132 (`cSign = 1 − 2·ph_joint_cbcr_sign_flag`, surfaced through the new `set_ph_joint_cbcr_sign` picture-header setter) and forming `recSamples = Clip1(predSamples + resSamples)` over both chroma planes. `LeafCuInfo` gains `tu_joint_cbcr_residual_flag` / `tu_c_res_mode`. Two new lib tests pin the mode-2 path: `cSign = +1` gives identical Cb / Cr residuals, `cSign = −1` makes the Cr residual the negation of Cb relative to the neutral chroma prediction. Transform-skip inter residual (`residual_ts_coding`, §7.3.11.11) still surfaces `Error::Unsupported`; the `transform_skip_flag` reader is in place for that follow-up.

- round 341: §8.5.2.1 non-merge AMVP inter reconstruction + §7.4.12.5 SBT + §7.3.11.4 multi-TB tiling now drive P/B CUs to output pixels. (1) The CTU walker's inter dispatch routes `general_merge_flag == 0` CUs to the new `reconstruct_leaf_cu_inter_amvp`, which derives the §8.5.2.8-10 AMVP candidate list (spatial `[A, B]` scan + §8.5.2.9 step-2 AMVR round, the §8.5.2.11 temporal Col via `derive_amvp_col_candidate`, the step-3 Col gate, step-5 HMVP fill, step-6 zero-MV pad), selects `mvpListLX[mvp_lX_flag]` (§8.5.2.8 eq. 583), and folds the raw `MvdLX` with the per-CU `AmvrShift` (`mvLX = mvpLX + (mvdLX << AmvrShift)`) into a `MvField` that feeds the shared §8.5.6 / §8.5.8 MC + residual tail. A new `NonMergeInterData` carrier on `InterCuInfo` holds the §7.3.11.7 record (inter_pred_idc, ref_idx_lX, mvp_lX_flag, raw MvdLX, AmvrShift). The merge / skip path was refactored to share the same `reconstruct_inter_with_chosen` MC tail. (2) SBT (§7.4.12.5 / §8.7.4.1): `transform::sbt_num_fourths_tb0` (eqs. 177/178), `sbt_geometry` (residual-TU offset + size from cu_sbt_quad/horizontal/pos flags), and `sbt_tr_types` (Table 40 — DST-VII / DCT-VIII kernels); the luma inter residual add now dispatches on `cu_sbt_flag`, inverse-transforming the residual into ONLY the residual sub-region (with the eqs. 1171/1172 kernel-dependent non-zero ranges) while the other TU keeps the MC prediction. (3) Multi-TB tiling (§7.3.11.4): `transform::transform_tree_tiles` derives the ≤64×64 tile grid in the spec's transform_tree recursion order (halve the larger over-size dimension first); a CU > MaxTbSizeY tiles its luma residual per-tile instead of surfacing `Error::Unsupported`. Ten new lib tests: three AMVP reconstruction paths (spatial-predictor selection, mvd fold, zero-MV pad), four SBT (SbtNumFourthsTb0, residual-TU geometry, Table-40 kernels, end-to-end residual-only-in-res-TU), and three multi-TB (128×128 tile order, rect/small geometry, end-to-end 128×128 reconstruction). Follow-ups: multi-CP affine AMVP reconstruction, BCW on the AMVP path, the parser-side §7.3.11.7 / §7.3.11.5 fuse populating `NonMergeInterData` / `cu_sbt_*` / multi-TB per-tile coefficient arrays from the live CABAC walk.

- round 338: §D.4.1 / §D.4.2 picture timing (PT) SEI message (`payloadType == 1`) typed parser — adds `crate::picture_timing` exposing `parse_picture_timing(payload, &PtContext) -> PictureTiming`, completing the HRD-timing SEI family alongside the round-334 buffering period (BP, §D.3) and round-325 DU information (DUI, §D.5) messages; all three are specified directly in this Specification rather than deferred to Rec. ITU-T H.274. Like the DUI message the PT message has no self-describing lengths — every `u(v)` width and conditional branch is gated by the BP SEI message applicable to the AU, surfaced through the new `BufferingPeriod::pt_context(temporal_id) -> PtContext` accessor (which recovers `bp_num_cpb_removal_delay_deltas_minus1` from the parsed delta-value list length). The §D.4.1 walk covers the unconditional leading `pt_cpb_removal_delay_minus1[bp_max_sublayers_minus1]`, the `for(i = TemporalId; i < bp_max_sublayers_minus1)` sublayer loop (with `pt_sublayer_delays_present_flag`, the `bp_cpb_removal_delay_deltas_present_flag`-gated `pt_cpb_removal_delay_delta_enabled_flag`, the `Ceil(Log2(N))`-bit `pt_cpb_removal_delay_delta_idx` vs the explicit `pt_cpb_removal_delay_minus1[i]` branch + §D.4.2 inferences), `pt_dpb_output_delay`, the `bp_alt_cpb_params_present_flag`-gated `pt_cpb_alt_timing_info_present_flag` block (per-sublayer NAL + VCL alt-CPB delay/offset-delta pairs at `bp_cpb_initial_removal_delay_length_minus1 + 1` bits over `i = (bp_sublayer_initial_cpb_removal_delay_present_flag ? 0 : max)..=max`, `j = 0..=bp_cpb_cnt_minus1`, plus the per-sublayer cpb/dpb delay offsets), the `bp_du_hrd_params_present_flag && bp_du_dpb_params_in_pic_timing_sei_flag`-gated `pt_dpb_output_du_delay`, the `bp_du_cpb_params_in_pic_timing_sei_flag`-gated DU CPB block (`pt_num_decoding_units_minus1` `ue(v)`, the `> 0`-gated `pt_du_common_cpb_removal_delay_flag` + per-sublayer common increment loop, the per-DU `pt_num_nalus_in_du_minus1` + non-common per-sublayer `pt_du_cpb_removal_delay_increment_minus1` loop), the `bp_additional_concatenation_info_present_flag`-gated `pt_delay_for_concatenation_ensured_flag`, and the trailing `pt_display_elemental_periods_minus1` `u(8)`. The §D.2.1 `sei_payload()` trailing bits are verified and the §7.4.6 `payloadSize` cross-checked by requiring the reader to land exactly at the payload end, so a truncated, over-long, or mis-aligned body surfaces as a parse error; `PICTURE_TIMING_PAYLOAD_TYPE = 1` matches §D.2. Eleven new lib tests pin the dispatch value, the `Ceil(Log2)` length formula, a minimal single-sublayer message, the two-sublayer explicit-delay + delta-idx branches, the NAL alt-CPB block, the DU common-delay + per-DU loops, the concatenation tail, and the trailing-byte / truncated-body rejections, plus a `pt_context` field-mapping test.

- round 338: subblock-merge (SbTMVP / affine merge) inter CUs whose `cu_coded_flag == 1` now decode their MODE_INTER `transform_unit()` residual through the same `decode_inter_transform_unit` walk as the regular-merge path, instead of surfacing `Error::Unsupported`. The §7.3.11.10 transform-unit syntax does not depend on the merge variant (it keys on `treeType == SINGLE_TREE` + `MODE_INTER`), so the residual parse is shared; the parsed coefficients flow into the §8.5.8 / §8.7.5.1 reconstruction add. One new lib test (`merge_subblock_cu_coded_one_decodes_inter_residual`) round-trips a subblock-merge CU with `cu_coded_flag == 1`, both chroma CBFs 0 (luma CBF inferred 1), and a single luma DC coefficient back into `residual.luma_levels`.

- round 338: inter residual reconstruction (§8.5.8 + §8.7.5.1) — a non-skip merge / CIIP inter CU whose `cu_coded_flag == 1` now decodes its `transform_tree()` / `transform_unit()` residual and adds it to the motion-compensated prediction, instead of surfacing `Error::Unsupported`. Previously every inter CU was treated as residual-free (skip-only), so any P/B-slice CU carrying coded coefficients failed to decode. The new `LeafCuReader::decode_inter_transform_unit` walks the §7.3.11.10 transform-unit syntax with the **MODE_INTER** luma-CBF condition: the chroma CBFs (`tu_cb_coded_flag` then `tu_cr_coded_flag`) are read first, then `tu_y_coded_flag` is present **only** when `chromaAvailable && (tu_cb || tu_cr)` (the spec's `MODE_INTRA` term is false for inter) and is otherwise **inferred to 1** per §7.4.12.10 (`cu_coded_flag == 1`, no SBT, no ISP); `cu_qp_delta` / `cu_chroma_qp_offset_*` follow the same gates as the intra path, and the per-plane `residual_coding()` coefficient walk reuses `decode_tb_coefficients`. The live reconstruction adds the residual through the new `CtuWalker::add_inter_residual_plane`, which runs §8.7.3 flat-list dequant + the §8.7.4 inverse 2-D DCT-II (`mts_idx == 0` regular path) with `predMode == MODE_INTER` and forms `recSamples = Clip1(predSamples + resSamples)` in place over the motion-compensated luma + chroma planes; the deblock record now reflects the real per-CU CBFs so the §8.8.3 boundary-strength derivation sees coded inter transform blocks. Scope: single transform block per component (`cbWidth/cbHeight <= MaxTbSizeY`); SBT (`cu_sbt_flag`), multi-TB-per-CU tiling (§7.3.11.9 recursion), transform-skip, and joint Cb-Cr inter residual surface a precise `Error::Unsupported` rather than mis-parsing. One new lib test (`reconstruct_leaf_cu_inter_adds_luma_residual`) pins a P-slice merge CU against a constant reference: a single positive luma DC coefficient lifts the whole 16×16 transform block uniformly above the constant zero-MV prediction while the residual-free chroma stays at its predicted value.

- round 334: §D.3.1 / §D.3.2 buffering period (BP) SEI message (`payloadType == 0`) typed parser — adds `crate::buffering_period` exposing `parse_buffering_period(payload) -> BufferingPeriod`, the sixth `sei_payload()` Annex-D body decoded by this crate (after the round-314 SEI manifest, round-317 SEI prefix indication, round-321 subpicture level information, round-325 DU information, and round-329 constrained RASL encoding indication) and one of the few payload types specified directly in this Specification rather than deferred to Rec. ITU-T H.274 | ISO/IEC 23002-7. The BP message is the HRD-initialisation source whose §D.3.2 derivations gate and size the round-325 DU information and the picture timing SEI messages; `BufferingPeriod::dui_context(temporal_id)` surfaces exactly the `DuiContext` a companion DUI message needs. The §D.3.1 walk covers the NAL / VCL HRD presence flags, the three `bp_*_length_minus1` `u(5)` length fields, the `bp_du_hrd_params_present_flag`-gated DU length/flag block (with the §D.3.2 inferences — `bp_du_cpb_removal_delay_increment_length_minus1` / `bp_dpb_output_delay_du_length_minus1` default 23, the two `*_in_pic_timing_sei_flag`s default 0 — applied when absent), the concatenation flags + the `init_len`-bit `bp_max_initial_removal_delay_for_concatenation`, the `removal_delay_len`-bit `bp_cpb_removal_delay_delta_minus1`, `bp_max_sublayers_minus1` `u(3)`, the `> 0`-gated `bp_cpb_removal_delay_deltas_present_flag` + the `bp_num_cpb_removal_delay_deltas_minus1` (0..=15) `ue(v)` length-checked `bp_cpb_removal_delay_delta_val[i]` list, `bp_cpb_cnt_minus1` (0..=31) `ue(v)`, the `> 0`-gated `bp_sublayer_initial_cpb_removal_delay_present_flag` and the `for( i = present ? 0 : max; i <= max; i++ )` per-sublayer loop reading per-CPB-index `bp_{nal,vcl}_initial_cpb_removal_delay/offset[i][j]` plus the `bp_du_hrd_params_present_flag`-gated alt delay/offset pairs (all `bp_cpb_initial_removal_delay_length_minus1 + 1` bits), the `> 0`-gated `bp_sublayer_dpb_output_offsets_present_flag` + `bp_dpb_output_tid_offset[i]` `ue(v)` list (`i = 0 .. max − 1`), and the `bp_alt_cpb_params_present_flag` + gated `bp_use_alt_cpb_params_flag` tail. `BufferingPeriod` exposes every field as a typed struct; `SublayerInitialCpb { sublayer_idx, nal: Vec<InitialCpbRemovalEntry>, vcl: Vec<InitialCpbRemovalEntry> }` and `InitialCpbRemovalEntry { initial_cpb_removal_delay, initial_cpb_removal_offset, initial_alt_cpb_removal_delay: Option<u32>, initial_alt_cpb_removal_offset: Option<u32> }` carry the per-(i,j) entries. The §D.2.1 `sei_payload()` trailing bits (`sei_payload_bit_equal_to_one` then zero padding to a byte boundary) are verified and the §7.4.6 `payloadSize` cross-checked by requiring the bit reader to land exactly at the payload end, and the §D.3.2 range constraints on `bp_cpb_cnt_minus1` / `bp_num_cpb_removal_delay_deltas_minus1` are enforced, so a truncated, over-long, mis-aligned, or out-of-range body surfaces as a parse error instead of desynchronising the enclosing `sei_rbsp()` walk; the `BUFFERING_PERIOD_PAYLOAD_TYPE = 0` dispatch constant matches §D.2. Eleven new lib tests pin a minimal single-sublayer NAL-only message (with the du-absent inferences), a DU-HRD message exercising the alt delay/offset pairs + the `dui_context` surfacing, the `additional_concatenation_info` `u(v)` field, a three-sublayer NAL+VCL message with the delta list + the dpb-output-tid-offset list, the `sublayer_present == 0` top-sublayer-only loop, the alt-CPB use flag, the `bp_cpb_cnt_minus1 > 31` and `bp_num_cpb_removal_delay_deltas_minus1 > 15` range rejections, and the truncated-body / trailing-bytes rejections.

- round 329: §D.10.1 / §D.10.2 constrained RASL encoding indication (CREI) SEI message (`payloadType == 207`) typed parser — adds `crate::constrained_rasl_encoding_indication` exposing `parse_constrained_rasl_encoding_indication(payload) -> ConstrainedRaslEncodingIndication`, the fifth `sei_payload()` Annex-D body decoded by this crate (after the round-314 SEI manifest, round-317 SEI prefix indication, round-321 subpicture level information, and round-325 DU information) and, like the first three, one of the few payload types specified directly in this Specification rather than deferred to Rec. ITU-T H.274 | ISO/IEC 23002-7. Per §D.10.1 the CREI body carries *no syntax elements*: its semantics are conveyed purely by its presence. The marker type `ConstrainedRaslEncodingIndication` (a `Copy`/`Default` unit struct) records that a well-formed CREI message was present; its `constraints()` accessor (and the `CREI_CONSTRAINTS` const) surface the four §D.10.2 encoding constraints asserted for every RASL picture in the CVS, in spec order (`ph_dmvr_disabled_flag == 1`; `pps_ref_wraparound_enabled_flag == 0`; no B/P-slice CU has `cclm_mode_flag == 1`; no collocated reference picture precedes the associated CRA picture in decoding order), the open-GOP-switching constraint set described in §D.10.2 NOTE 1/NOTE 2. Because the body is empty the parser implements the §D.2.1 general SEI payload framing directly: it keys on the spec's `more_data_in_payload()` (FALSE iff byte-aligned at exactly `8 * payloadSize` bits) rather than on mere byte alignment, so the canonical empty `payloadSize == 0` body is accepted with no trailing bits, while a body that carries the `sei_payload_bit_equal_to_one` + `sei_payload_bit_equal_to_zero` padding run (canonical one-byte form `0x80`) is also accepted; a non-`1` one-bit, a non-`0` zero-padding bit, or leftover bytes beyond the framing surface as a parse error (§7.4.6) instead of desynchronising the enclosing `sei_rbsp()` walk. The AU-level §D.10.2 consistency / persistence checks (a CREI for the first picture of the CVSS AU; persistence to the end of the CVS) are a higher-level CVS-state concern outside this single-payload parser; the `CONSTRAINED_RASL_ENCODING_INDICATION_PAYLOAD_TYPE = 207` dispatch constant matches §D.2. Eight new lib tests pin the dispatch value, the empty-payload canonical body, the four §D.10.2 constraints surfaced in spec order, the canonical `0x80` padding-byte accept, the non-`1` one-bit / non-`0` pad-bit / extra-trailing-byte rejections, and the `Copy`/`Default` marker behaviour.

- round 325: §D.5.1 / §D.5.2 DU information SEI message (`payloadType == 130`) typed parser — adds `crate::decoding_unit_info` exposing `parse_decoding_unit_info(payload, &DuiContext) -> DecodingUnitInfo`, the fourth `sei_payload()` Annex-D body decoded by this crate (after the round-314 SEI manifest, round-317 SEI prefix indication, and round-321 subpicture level information) and, like them, one of the few payload types specified directly in this Specification rather than deferred to Rec. ITU-T H.274 | ISO/IEC 23002-7. Unlike those three the DUI body is *not* self-describing: several elements are gated by the applicable buffering-period (BP) SEI message and two are `u(v)` sized from it, so the parser takes a `DuiContext` carrying the §D.3.2 BP-derived values (`bp_max_sublayers_minus1`, `bp_du_cpb_params_in_pic_timing_sei_flag`, `bp_du_dpb_params_in_pic_timing_sei_flag`, `bp_du_cpb_removal_delay_increment_length_minus1`, `bp_dpb_output_delay_du_length_minus1`) plus the SEI NAL unit `TemporalId` (the lower bound of the per-sublayer loop per §D.5.2). The §D.5.1 walk covers `dui_decoding_unit_idx` `ue(v)`; the `!bp_du_cpb_params_in_pic_timing_sei_flag`-gated `for( i = TemporalId; i <= bp_max_sublayers_minus1; i++ )` loop reading `dui_sublayer_delays_present_flag[i]` `u(1)` only for `i < bp_max_sublayers_minus1` (the top sublayer's flag inferred `1` per the §D.5.2 inference, since the loop runs only when the CPB params are not in the PT SEI) and the gated `dui_du_cpb_removal_delay_increment[i]` `u(bp_du_cpb_removal_delay_increment_length_minus1 + 1)`; and the `!bp_du_dpb_params_in_pic_timing_sei_flag`-gated `dui_dpb_output_du_delay_present_flag` `u(1)` (inferred `0` when absent) plus the gated `dui_dpb_output_du_delay` `u(bp_dpb_output_delay_du_length_minus1 + 1)`. `DecodingUnitInfo { decoding_unit_idx, sublayer_delays: Vec<DuiSublayerDelay { sublayer_idx, sublayer_delays_present_flag, du_cpb_removal_delay_increment: Option<u32> }>, dpb_output_du_delay_present_flag, dpb_output_du_delay: Option<u32> }` exposes `sublayer_delay(i)`. The §D.2.1 `sei_payload()` trailing bits (`sei_payload_bit_equal_to_one` then zero padding to a byte boundary) are verified and the §7.4.6 `payloadSize` cross-checked by requiring the bit reader to land exactly at the payload end, so a truncated, over-long, or mis-aligned body surfaces as a parse error instead of desynchronising the enclosing `sei_rbsp()` walk; the `DECODING_UNIT_INFO_PAYLOAD_TYPE = 130` dispatch constant matches §D.2. Twelve new lib tests pin the single-sublayer inferred-top-flag path with and without the DPB-output delay, a three-sublayer chain with explicit lower-sublayer flags + the inferred top flag, a raised `TemporalId` shrinking the loop, the two BP-flag skip paths (CPB-params-in-PT drops the whole loop, DPB-params-in-PT drops the delay), variable `u(v)` widths (13-bit increment + 20-bit delay), the byte-aligned-body no-trailing-bits path, and the truncated-body / trailing-bytes / missing-stop-bit rejections.

- round 317: §D.9.1 / §D.9.2 SEI prefix indication SEI message (`payloadType == 201`) typed parser — adds `crate::sei_prefix_indication` exposing `parse_sei_prefix_indication(payload) -> SeiPrefixIndication`, the second `sei_payload()` Annex-D body decoded by this crate (after the round-314 SEI manifest) and, like it, one of the few payload types specified directly in this Specification rather than deferred to Rec. ITU-T H.274 | ISO/IEC 23002-7, so it is parseable from its own bytes with no buffering-period / HRD context. The §D.9.1 body is a `prefix_sei_payload_type` `u(16)` (the `payloadType` of the SEI messages the indications describe) and a `num_sei_prefix_indications_minus1` `u(8)` count, followed by that many+1 indications; each indication is a `num_bits_in_prefix_indication_minus1[i]` `u(16)` length and that many+1 `sei_prefix_data_bit[i][j]` `u(1)` bits — an opaque starting prefix of an SEI payload of `prefix_sei_payload_type` whose per-`payloadType` interpretation is the consumer's job — then `byte_alignment(...)` padding. `SeiPrefixIndication { payload_type: u16, indications: Vec<PrefixIndication> }` exposes `num_indications()`; `PrefixIndication` stores the data bits MSB-first packed into `ceil(num_bits / 8)` bytes with `num_bits()` / `packed_bits()` / `bit(j)` accessors. The §D.9.2 `byte_alignment_bit_equal_to_one` constraint is verified (each padding bit read and required to be `1`, not discarded), and the §7.4.6 `payloadSize` is cross-checked by requiring the bit reader to land exactly at the payload end after the announced indication count (each indication ends byte-aligned), so a truncated, over-long, or mis-aligned body surfaces as a parse error instead of desynchronising the enclosing `sei_rbsp()` walk; the `SEI_PREFIX_INDICATION_PAYLOAD_TYPE = 201` dispatch constant matches §D.2. Twelve new lib tests pin a single one-bit indication (with its 7 alignment-one pad bits), a full-byte indication needing no padding, a 12-bit indication spanning two bytes (low nibble = pad), a two-indication chain (each byte-aligned), a high-range `payload_type`, the `byte_alignment_bit_equal_to_one` non-`1` rejection, and the truncated-header / data-run-overrun / trailing-bytes / short-body rejections plus a `bit()` bounds check.

- round 314: §D.8.1 / §D.8.2 SEI manifest SEI message (`payloadType == 200`) typed parser — adds `crate::sei_manifest` exposing `parse_sei_manifest(payload) -> SeiManifest`, the first `sei_payload()` Annex-D body decoded by this crate (every prior round left each round-271 `SeiMessage`'s payload bytes uninterpreted). It is one of the few payload types specified directly in this Specification rather than deferred to Rec. ITU-T H.274 | ISO/IEC 23002-7, so it is parseable from its own bytes with no buffering-period / HRD context: the §D.8.1 body is a `manifest_num_sei_msg_types` `u(16)` count followed by that many `(manifest_sei_payload_type[i]` `u(16)`, `manifest_sei_description[i]` `u(8))` pairs. `SeiManifest { entries: Vec<ManifestEntry { payload_type: u16, description: ManifestDescription }> }` exposes `num_msg_types()` / `is_empty()` / `entry_for(payload_type)`; `ManifestDescription` maps the §D.8.2 Table D.2 byte to `NotExpected` (0) / `ExpectedNecessary` (1) / `ExpectedUnnecessary` (2) / `ExpectedUndetermined` (3) and preserves `4..=255` as `Reserved(raw)` per the "decoders shall also allow ... and shall ignore" rule (reserved values are *not* rejected), with `from_raw` / `raw` / `is_conforming` / `is_expected_present` accessors. Parse-time validation enforces the §D.8.2 "manifest_sei_payload_type values shall be pairwise distinct" constraint (duplicate rejected) and cross-checks the consumed length against the §7.4.6 `payloadSize` (`2 + 3 * manifest_num_sei_msg_types` exactly) so a truncated or over-long entry run surfaces as a parse error instead of desynchronising the enclosing `sei_rbsp()` walk; the `SEI_MANIFEST_PAYLOAD_TYPE = 200` dispatch constant matches §D.2.1. Ten new lib tests pin the empty-manifest 2-byte header, a single necessary entry (with `entry_for` hit/miss), a four-entry chain covering all four conforming descriptions, the reserved-value preserve-not-reject path, an exhaustive `0..=255` `from_raw`/`raw` round-trip, and the duplicate / truncated-header / truncated-entry-run / over-long-payload rejections.

- round 299: §8.7.2 "Scaling and transformation process" orchestrator — adds `transform::scaling_and_transformation(c_idx, tu_c_res_mode, ph_joint_cbcr_sign_flag, n_tb_w, n_tb_h, &d, coded, bit_depth, log2_transform_range) -> resSamples`, the §8.7.2 process that turns the §8.7.3 scaled transform coefficients of the *coded* component into the residual-sample array `resSamples` of the *requested* component `cIdx`; step 1 (the §8.7.3 scaling, which derives `qP` / `bdShift` / `levelScale`) is composed by the caller via `crate::dequant` with `cIdx` set to `derive_coded_c_idx(cIdx, TuCResMode)`, so this routine implements the genuinely new §8.7.2 logic — step 2 dispatches transform-skip (eq. 1129 `res = d` passthrough) vs the §8.7.4.1 separable inverse transform through the new `CodedTransform` descriptor (`Skip` | `Transform { non_zero_w, non_zero_h, tr_type_hor, tr_type_ver }`), and step 3 derives `resSamples` per the joint Cb-Cr rule `cSign = 1 − 2 * ph_joint_cbcr_sign_flag`: the coded component is `res` (eq. 1130), a `TuCResMode == 2` (`CbCrCoded`) derived sibling is `cSign * res` (eq. 1131, no shift), and any other derived chroma sibling is `(cSign * res) >> 1` (eq. 1132, §5 arithmetic right shift); also adds the `TuCResMode` enum (`None` / `CbCoded` / `CbCrCoded` / `CrCoded` ↔ raw 0..=3 with `from_raw` / `raw`) and `transform::derive_coded_c_idx(c_idx, tu_c_res_mode)` reproducing the §8.7.2 `codedCIdx` derivation verbatim (`cIdx == 0 || TuCResMode == 0 → cIdx`; modes 1/2 → Cb = 1; mode 3 → Cr = 2) so a derived chroma component reuses its coded sibling's scaled coefficients; the CTU-walker fuse that resolves `TuCResMode` / `ph_joint_cbcr_sign_flag` / per-TU `transform_skip_flag` from the live `transform_tree()` and invokes §8.7.3 once per coded component is the follow-up; nine new lib tests pin the `TuCResMode::from_raw` round-trip + out-of-range rejection, the full `codedCIdx` table (cIdx 0 self for every mode, mode-0 self, modes 1/2 → Cb, mode 3 → Cr), the eq. 1129/1130 transform-skip passthrough, the eq. 1132 `>> 1` derived-Cr halving (with the coded Cb returning `res`), the eq. 1131 `cSign * res` shared-residual derivation under `ph_joint_cbcr_sign_flag = true` (cSign = −1), the mode-3 Cr-coded / Cb-derived path, a transform-path equality against a direct `inverse_transform_2d` call (eq. 1130), a derived-chroma transform-path `>> 1`, and the bad-length rejection

- round 293: §8.7.4.6 residual modification process for blocks using colour space conversion (the inverse adaptive colour transform, ACT) — adds `transform::act_residual_modification(n_tb_w, n_tb_h, &mut r_y, &mut r_cb, &mut r_cr, bit_depth)`, the in-place per-sample fold invoked from the §8.4.5.1 general intra-block decode (and its inter counterpart) when `cu_act_enabled_flag[ xCb ][ yCb ] == 1`; because ACT requires a 4:4:4 single tree the three residual planes are co-sited `nTbW × nTbH` arrays converted from the residual colour space back to the reconstruction colour space; implements eqs. 1199–1201 (clip each plane independently to the §7.4.3.4 residual range `[ −2^(BitDepth+1), 2^(BitDepth+1) − 1 ]` *before* the transform) followed by the sequential in-place YCgCo-R inverse eqs. 1202–1205 (`tmp = rY − (rCb >> 1)`; `rY = tmp + rCb`; `rCb = tmp − (rCr >> 1)`; `rCr += rCb`, where eq. 1205 reads the *already-updated* `rCb` from eq. 1204), using §5 arithmetic right shift on the (already-clipped, possibly negative) operands; rejects mismatched plane lengths; the per-CU orchestration (the `cu_act_enabled_flag` gating, the three `controlPara == 1` per-component inverse-transform invocations that feed it, and the `controlPara == 2` reconstruction add-back) is the CTU-walker follow-up; six new lib tests pin a hand-derived single sample (eqs. 1202–1205), the eqs. 1199–1201 positive/negative clip-before-transform saturation at BitDepth 8, the §5 arithmetic-right-shift behaviour on a negative `rCb`, the algebraic invertibility of the four-step sequence over a sample set inside the clip window, and the mismatched-length rejection

- round 290: sample-domain LMCS processes (§8.7.5.2 / §8.8.2.2 / §8.8.2.3 / §8.7.5.3) — adds the per-sample folds that consume the round-281 `lmcs::LmcsDerived` arrays, as methods on `LmcsDerived`: `forward_map_luma_sample` (§8.7.5.2 eq. 1213 `idxY = predSample >> Log2(OrgCW)` then `LmcsPivot[idxY] + ((ScaleCoeff[idxY] * (predSample − InputPivot[idxY]) + (1 << 10)) >> 11)`, returned as the *unclamped* `predMapSamples` intermediate since eq. 1213 applies no `Clip1`) + `reconstruct_mapped_luma_sample` (§8.7.5.2 eq. 1214 `Clip1(predMapSample + resSample)`); `idx_y_inv` (§8.8.2.3 eq. 1224 piecewise-function-index identification — scans `lmcs_min_bin_idx ..= LmcsMaxBinIdx` for the first `LmcsPivot[idxYInv + 1]` strictly greater than the sample, then `Min(idxYInv, 15)`); `inverse_map_luma_sample` (§8.8.2.2 eqs. 1222 / 1223 `Clip1(InputPivot[idxYInv] + ((InvScaleCoeff[idxYInv] * (lumaSample − LmcsPivot[idxYInv]) + (1 << 10)) >> 11))`, the §8.8.2.1 in-loop pre-filter inverse pass); and the chroma-residual-scaling pair `chroma_var_scale` (§8.7.5.3 eq. 1218 `varScale = ChromaScaleCoeff[idxYInv]`) + `scale_chroma_residual_sample` (§8.7.5.3 eq. 1219 `Clip3(−(1 << BitDepth), (1 << BitDepth) − 1, res)` residual clamp followed by eq. 1220 `Clip1(predSample + Sign(res) * ((Abs(res) * varScale + (1 << 10)) >> 11))`); a private `clip1` helper implements eq. 3 `Clip3(0, (1 << BitDepth) − 1, ·)` against the derivation's bound `BitDepth`; the picture-level orchestration (§8.7.5.1 `sh_lmcs_used_flag` / `CuPredMode` / `ciip_flag` gating, the §8.7.5.3 step-1 `invAvgLuma` neighbour averaging needing §6.4.4 availability + the partial luma plane, and the §8.8.2.1 whole-picture inverse pass) is deferred to the CTU walker; eight new lib tests pin the forward-map identity-bin folds (eq. 1213 hand-worked at BitDepth 8), the eq. 1224 piecewise lookup across pivot boundaries + the `Min(·, 15)` overflow clamp, the forward∘inverse round-trip exactness over the 1:1 bins of a near-identity payload at BitDepth 8 (samples 16..=255) and a narrowed BitDepth-10 window, the inverse-map `Clip1` saturation, and the chroma fold's `Sign`/`Abs` symmetry + both the eq. 1219 residual `Clip3` and the eq. 1220 `Clip1` saturations

- round 281: BitDepth-dependent §7.4.3.19 LMCS derivations — adds `lmcs::LmcsDerived` + `lmcs::derive_lmcs(data, bit_depth)` (and the `LmcsData::derive` convenience method), the picture-level fuse that binds a round-278 parsed LMCS APS payload to an active SPS' `BitDepth` (eq. 38, 8..=16 per the §7.4.3.4 `sps_bitdepth_minus8` 0..=8 range); implements eq. 93 `OrgCW = (1 << BitDepth) / 16`, eq. 95 `lmcsCW[ i ] = OrgCW + lmcsDeltaCW[ i ]` with its two "set equal 0" arms outside the signalled window, eq. 97 `InputPivot[ i ] = i * OrgCW`, the eq. 98 loop (`LmcsPivot[ 0..=16 ]` prefix sums, `ScaleCoeff[ i ] = (lmcsCW * 2048 + (1 << (Log2(OrgCW) − 1))) >> Log2(OrgCW)`, `InvScaleCoeff[ i ] = OrgCW * 2048 / lmcsCW` with the `lmcsCW == 0` zero arm), and eq. 100 `ChromaScaleCoeff[ i ]` (the `1 << 11` zero-bin arm and the `OrgCW * 2048 / (lmcsCW + lmcsDeltaCrs)` divisor); the §7.4.3.19 conformance constraints that only become checkable once `BitDepth` is known are enforced at derivation time as typed errors — the eq. 95 `OrgCW >> 3 ..= (OrgCW << 3) − 1` per-bin band, the eq. 96 `Σ lmcsCW <= (1 << BitDepth) − 1` budget (which notably rejects the all-default full-window payload at every bit depth: 16 identity bins sum to `1 << BitDepth`, one codeword past the budget), the eq. 98 follow-on `LmcsPivot` bin-crossing clause (a pivot that is not a multiple of `1 << (BitDepth − 5)` must change its `>> (BitDepth − 5)` bucket across the bin), and the eq. 99 follow-on joint band on `lmcsCW[ i ] + lmcsDeltaCrs` (which also keeps the eq. 100 divisor strictly positive); the §8.7.4.2 / §8.7.4.3 forward / inverse luma mapping and the §8.7.5.3 chroma-residual scaling processes that consume these arrays remain the follow-up; twelve new lib tests pin the eq. 93 `OrgCW` value + identity `1 << 11` scale at every legal BitDepth, the BitDepth range rejection, a hand-worked full-window near-identity derivation at 8-bit (every array spot-checked: pivots, 1920 / 2184 bin-0 coefficients), the full-window-identity budget rejection across all bit depths, a narrowed-window 10-bit derivation exercising the zero-bin arms (ScaleCoeff 0 / InvScaleCoeff 0 / ChromaScaleCoeff 2048 / flat pivots), both lmcsCW band boundaries at 8-bit (2 and 127 accepted with hand-worked coefficients, 1 and 128 rejected) and the 16-bit upper boundary (32767 accepted at exactly `ScaleCoeff = 16384`, 32768 rejected), a constructed `LmcsPivot` bin-crossing violation + its conforming variant, the eq. 100 chroma fold under `lmcsDeltaCrs = −7` (4096 / 3640 hand-worked), both joint-band violations (floor − 1 and ceiling + 1), the zero-bin joint-band skip under a non-zero `lmcsDeltaCrs`, and a wire→parse→derive integration round-trip

- round 278: §7.3.2.19 / §7.4.3.19 `lmcs_data()` typed parser — adds `crate::lmcs` exposing `LmcsData` + `parse_lmcs_data(br, aps_chroma_present_flag)` and wires it into `aps::parse_aps` as `AdaptationParameterSet::lmcs_data` (Some iff `aps_params_type == LMCS_APS`), replacing the previously-opaque LMCS APS payload; the field walk covers `lmcs_min_bin_idx` / `lmcs_delta_max_bin_idx` / `lmcs_delta_cw_prec_minus1` (all `ue(v)`), the per-bin `lmcs_delta_abs_cw[ i ]` (`u(lmcs_delta_cw_prec_minus1 + 1)`) + conditional `lmcs_delta_sign_cw_flag[ i ]` loop over `i = lmcs_min_bin_idx ..= LmcsMaxBinIdx`, and the `aps_chroma_present_flag`-gated `lmcs_delta_abs_crs` (`u(3)`) / `lmcs_delta_sign_crs_flag` tail; parse-time validation enforces the §7.4.3.19 ranges (`lmcs_min_bin_idx` 0..=15, `lmcs_delta_max_bin_idx` 0..=15, `LmcsMaxBinIdx = 15 − lmcs_delta_max_bin_idx >= lmcs_min_bin_idx`, `lmcs_delta_cw_prec_minus1` 0..=14) and the not-present inferences (sign flags and `lmcs_delta_abs_crs` default 0; bins outside the signalled window keep the "set equal 0" defaults); the two pure-data sign folds are exposed as accessors — `lmcs_delta_cw(i)` per eq. 94 `( 1 − 2 * sign ) * abs` and `lmcs_delta_crs()` per eq. 99 — plus `lmcs_max_bin_idx()` and `delta_cw_bit_width()`; the BitDepth-dependent §7.4.3.19 derivations (eq. 93 `OrgCW`, eq. 95 `lmcsCW` + its `OrgCW >> 3 ..= (OrgCW << 3) − 1` band, eq. 96 codeword budget, eqs. 97/98 pivots + scale coefficients, the `LmcsPivot` bin-crossing clause, the `lmcsCW + lmcsDeltaCrs` joint band, eq. 100 `ChromaScaleCoeff`) and the §8.7 reshaping processes are deliberately deferred to the picture-level fuse that binds an LMCS APS to an active SPS; sixteen new lib tests pin the default full-window round-trip, a narrowed bin window with mixed signs, the single-bin `min == max` boundary, the 15-bit max-precision abs field, the chroma tail across both signs + the inferred-absent path with bit-position pinning, the four §7.4.3.19 range rejections (min > 15, delta_max > 15, `LmcsMaxBinIdx < lmcs_min_bin_idx`, prec_minus1 > 14) plus the `==` boundary accept, a truncated abs-cw run rejection, the sign-inferred-zero-when-abs-zero alignment guard, an exhaustive all-legal-(min, delta_max)-window round-trip sweep, and the APS-level dispatch pair (LMCS APS populates `lmcs_data`, ALF APS leaves it `None`)

- round 274: §7.3.2.9 / §7.4.3.9 `sei_rbsp()` walker — adds `crate::sei_rbsp` exposing `parse_sei_rbsp(rbsp) -> SeiRbsp<'_>`, the multi-message wrapper that drives the round-271 single-message `crate::sei_message::parse_sei_message` header parser through the §7.3.2.9 `do { sei_message() } while( more_rbsp_data() )` loop and validates the terminating `rbsp_trailing_bits()` byte; because every `sei_message()` begins byte-aligned and consumes a whole number of bytes, the reader is byte-aligned between messages, so §7.4.3.9's `more_rbsp_data()` (which locates the last `1` bit — the `rbsp_stop_one_bit` of `rbsp_trailing_bits()` — and returns TRUE while data precedes it) reduces on a byte-aligned SEI RBSP to "strictly more than the single `0x80` trailing byte remains"; the walker therefore consumes `sei_message()`s until one byte is left, restricting each message's view to everything before the final byte so a `payloadSize` that would swallow the `0x80` tail is rejected as an overrun rather than silently absorbed, then requires the lone remaining byte to be the canonical `0x80` `rbsp_trailing_bits()` encoding (a `1` stop bit + seven `0` pad bits per §7.3.2.16); returns `SeiRbsp { messages: Vec<SeiMessage> }` with each message's payload re-borrowed against the caller's buffer (full source lifetime, not the trimmed local view) and the per-type `sei_payload()` Annex-D interpretation still out of scope; rejects the empty RBSP, a non-`0x80` tail, a missing trailing byte, a `payloadSize` that overruns the bytes before the tail, and a truncated `payload_type_byte` / `payload_size_byte` run inside the loop (propagated from `parse_sei_message`); thirteen new lib tests pin the single-message empty / with-payload paths, the two-message and three-message chains (the `more_rbsp_data()` loop crossing message boundaries), the `0xFF`-extended type/size message inside the loop, the empty-RBSP / non-canonical-tail / missing-tail / trailing-swallowing-payloadSize / truncated-run rejections, the degenerate bare-`0x80` (zero-message) framing boundary, a payload-borrows-source-buffer pointer check, and an N-message (1..=8) chain round-trip

- round 271: §7.3.6 / §7.4.6 `sei_message()` header parser — adds `crate::sei_message` exposing `parse_sei_message(rbsp) -> SeiMessage<'_>`, the single-message header walker the future §7.3.2.9 `sei_rbsp()` `do { sei_message() } while( more_rbsp_data() )` loop will invoke; recovers `payloadType` and `payloadSize` from the two §7.3.6 `do/while` byte-accumulation loops (each sums every `payload_type_byte` / `payload_size_byte` while the byte is `0xFF`, terminating on the first non-`0xFF` byte) and borrows the `payloadSize` payload bytes that follow without interpreting them (the per-type `sei_payload()` body in Annex D is a later increment); the §7.4.6 "payloadSize … shall be equal to the number of RBSP bytes in the SEI message payload" constraint maps directly onto the post-emulation-removal byte slice this parser consumes, so the parser rejects a `payloadSize` larger than the bytes remaining after the size loop, a `payload_type_byte` / `payload_size_byte` run that runs off the end of the RBSP (truncation), an empty RBSP, and a type/size accumulation that overflows the `u32` range; returns `consumed_bytes` (the type-byte run + size-byte run + payload) so a caller can advance to the next `sei_message()` in the §7.3.2.9 loop; both loops are byte-granular and an SEI message begins byte-aligned within `sei_rbsp()`, so the parser operates directly on the RBSP byte slice (no `BitReader` required); twelve new lib tests pin the single-byte type/size empty-payload and with-payload paths, the `payload_type_byte` and `payload_size_byte` 0xFF-extension accumulation paths, both-loops-extend, the empty-RBSP / unterminated-type-run / unterminated-size-run / payload-exceeds-remaining rejections, the exact-remaining accept path, a `consumed_bytes`-driven two-message chain (the `sei_rbsp()` loop shape), and an exhaustive single-byte `0..=0xFE` type × `{0, 1, 2, 0xFE}` size round-trip

- round 264: §7.3.2.15 / §7.4.3.15 `rbsp_slice_trailing_bits()` reader-side validator — adds `rbsp_trailing::validate_rbsp_slice_trailing_bits(br) -> (u32, u32)`, the slice-layer wrapper invoked by §7.3.7.1 `slice_layer_rbsp()`; delegates the stop-bit + zero-pad block to the round-259 `validate_rbsp_trailing_bits` and then, while `more_rbsp_trailing_data()` is true (i.e. while bytes remain in the RBSP after byte alignment), consumes one or more 16-bit `rbsp_cabac_zero_word` values per §7.3.2.15; surfaces the §7.4.3.15 "is a byte-aligned sequence of two bytes equal to 0x0000" constraint by rejecting any non-`0x0000` 16-bit word and any partial (odd) trailing byte that cannot form a whole 16-bit word, rather than silently swallowing a framing bug; returns `(trailing_bits_consumed, num_cabac_zero_words)` so callers can pin the slice-RBSP tail position and surface cabac-zero-word counts in conformance reports; eight new lib tests pin the zero-cabac-zero-word baseline, the one / many cabac-zero-word accept paths, the non-`0x0000` word and partial-trailing-byte rejection paths, the inner-trailing-bits error propagation, the mid-byte starting-offset path, and a `BitWriter::rbsp_trailing_bits()` ↔ `validate_rbsp_slice_trailing_bits` round-trip across every starting bit offset `0..=7` × every cabac-zero-word count `0..=3`

- round 259: §7.3.2.16 / §7.4.3.16 `rbsp_trailing_bits()` and §7.3.2.17 / §7.4.3.17 `byte_alignment()` reader-side validators — adds `crate::rbsp_trailing` exposing `validate_rbsp_trailing_bits(br) -> u32` and `validate_byte_alignment(br) -> u32` that consume the stop-bit + zero-pad sequence from a `BitReader` and surface the §7.4.3.16 / §7.4.3.17 "shall be equal to 1 / shall be equal to 0" constraints as typed errors instead of silently tolerating framing bugs; both grammars are textually identical (one `1` bit followed by `0` bits to the next byte boundary) so the module is the reader-side dual of the encoder-side `BitWriter::rbsp_trailing_bits()` / `byte_alignment()` already in `crate::encoder`; validators return the total bits consumed (always in `1..=8`) so callers can pin the post-validate position; twelve new lib tests pin the byte-aligned full-pad case, the mid-byte stop-bit case across every starting offset `0..=7`, the stop-at-last-bit edge case, the empty-input rejection, the `rbsp_stop_one_bit == 0` / `rbsp_alignment_zero_bit == 1` rejection paths for both validators, and a cross-path round-trip against the encoder-side `BitWriter::rbsp_trailing_bits()` to confirm bit-identical wire shape

- round 255: §7.3.2.11 / §7.4.3.11 `end_of_seq_rbsp()` + §7.3.2.12 / §7.4.3.12 `end_of_bitstream_rbsp()` typed decoders — adds `crate::end_of_seq` exposing `parse_end_of_seq(rbsp) -> EndOfSeq` and `crate::end_of_bitstream` exposing `parse_end_of_bitstream(rbsp) -> EndOfBitstream`; both RBSPs are syntactically empty per §7.3.2.11 / §7.3.2.12 (zero-element syntax tables with no `rbsp_trailing_bits()` invocation at the tail, in contrast with §7.3.2.10 AUD / §7.3.2.13 filler) and the §7.4.3.11 / §7.4.3.12 semantics confirm "The syntax content of the SODB and RBSP for the EOS / EOB RBSP are empty"; the parsers therefore validate `rbsp.is_empty()` and reject any byte at all — including a stray `0x80` `rbsp_trailing_bits()` byte — as a framing bug; the marker structs are distinct types (`EndOfSeq` vs `EndOfBitstream`) so a downstream pipeline cannot accidentally fan the EOS-triggered IRAP/GDR-next-PU and CLVSS-first-picture-in-dependent-layer rules of §7.4.3.11 into the EOB no-further-NAL-units sentinel of §7.4.3.12; eleven new lib tests pin the empty-RBSP accept path, the `0x80` / arbitrary-single-byte / multi-byte rejection paths, the `Default + Copy + Eq` marker shape, and the EOS/EOB distinct-marker-type compile-time check
- round 253: §7.3.2.13 / §7.4.3.13 `filler_data_rbsp()` typed decoder — adds `crate::filler_data` exposing `parse_filler_data(rbsp)` returning a `FillerData { num_ff_bytes }` struct that records the count of `fd_ff_byte` bytes the §7.3.2.13 `while( next_bits(8) == 0xFF )` loop consumed (`u32`, may be zero when the loop never enters); validates that the final byte of the supplied RBSP is exactly `0x80` — the canonical byte-aligned encoding `rbsp_trailing_bits()` produces from a stop-bit-`1` + seven-zero-pad — and that every preceding body byte is `0xFF`; rejects empty RBSPs (the spec requires at least one trailing-bits byte), `0xFF`-only RBSPs with no trailing-bits byte, non-`0xFF` bytes in the body, and non-canonical trailing-bits bytes (e.g. `0x40` with the stop bit in the wrong position); this check is stricter than the §7.4.3.13 "no normative decoding process is specified" conformance baseline on purpose so upstream framing bugs surface as parse errors instead of being silently swallowed; nine new lib tests pin the empty-payload (`[0x80]`-only — `while` loop never entered), single / many / 1024-byte runs, the empty-RBSP / non-`0xFF`-body / non-canonical-trailing / FF-without-trailing rejections, and exhaustive 0..=32 round-trip counts
- round 250: §7.3.2.10 / §7.4.3.10 `access_unit_delimiter_rbsp()` typed decoder — adds `crate::aud` exposing `parse_access_unit_delimiter(rbsp)` returning an `AccessUnitDelimiter { aud_irap_or_gdr_flag, aud_pic_type }` struct; the 3-bit `aud_pic_type` field is classified into an `AudPicType` enum that maps the §7.4.3.10 Table 7 entries (`0 → IOnly`, `1 → PorI`, `2 → BPorI`) and preserves the reserved range (`3..=7`) as `Reserved(raw)` per the §7.4.3.10 "decoders shall ignore reserved values" handling rule; `AudPicType::{from_raw, as_raw, is_conforming}` round-trips the raw field while flagging conformance status separately so callers neither lose the original byte nor silently accept reserved values; eight new lib tests pin each conforming Table 7 entry, two reserved-range boundaries (`5` and `7`), the empty-RBSP rejection, and exhaustive `from_raw` ↔ `as_raw` round-trips across both ranges
- round 245: §7.3.3.2 / §7.4.4.2 `general_constraints_info()` typed decoder — replaces the prior length-only `br.skip()` cascade with a `GeneralConstraintsInfo` struct that surfaces every named GCI flag (3 general + 2 picture-format `_idc` + 10 NAL-unit-type + 6 partitioning + 4 CTU/block + 6 intra + 16 inter + 13 transform/quant/residual + 6 loop-filter = 66 baseline syntax elements) plus the V4 (01/2026) additional-bit block (`gci_num_additional_bits` + the six §7.4.4.2 conditional flags: `gci_all_rap_pictures_constraint_flag`, `gci_no_extended_precision_processing_constraint_flag`, `gci_no_ts_residual_coding_rice_constraint_flag`, `gci_no_rrc_rice_extension_constraint_flag`, `gci_no_persistent_rice_adaptation_constraint_flag`, `gci_no_reverse_last_sig_coeff_constraint_flag`); fixes a band-width drift where the NAL-unit-type-related band was previously advanced by 11 bits instead of the 10 bits the spec specifies (mixed_nalu / trail / stsa / rasl / radl / idr / cra / gdr / aps / idr_rpl); honours the §7.4.4.2 inference rule (`gci` carries default zeros when `gci_present_flag == 0`); preserves the §7.4.4.2 "decoders … shall ignore the values of the gci_reserved_bit[i] syntax elements when present" path by reading the named V4 flags and skipping the remaining `gci_num_additional_bits - 6` reserved bits; four new lib tests pin the V3 / V4 round-trips (all-zero, all-one and reserved-ignore) plus an explicit `gci_present_flag == 0` field-default check
- round 242: §7.3.2.5 / §7.4.3.5 `pps_subpic_id_mapping()` typed decoder — replaces the prior `Error::unsupported` short-circuit with a `PpsSubpicIdMapping` struct (`pps_num_subpics_minus1`, `pps_subpic_id_len_minus1`, `pps_subpic_id: Vec<u32>`) populated when `pps_subpic_id_mapping_present_flag == 1`; the `pps_no_pic_partition_flag` gate around `pps_num_subpics_minus1` honours the §7.4.3.5 inference rule (`0` when not signalled); each `pps_subpic_id[i]` walks the `u(pps_subpic_id_len_minus1 + 1)` field for `i` in `0..=pps_num_subpics_minus1`; bounds `pps_subpic_id_len_minus1 <= 15` per §7.4.3.5 (so the `u(v)` width fits 16 bits) and rejects out-of-range values at parse time; `PpsSubpicIdMapping::id_bit_width()` helper exposes the per-id field width derived from the length field; three new lib tests pin the `pps_no_pic_partition_flag == 1` inference path (single ID read, `pps_num_subpics_minus1` inferred 0), the `pps_no_pic_partition_flag == 0` path (explicit `pps_num_subpics_minus1` + N+1 IDs with `u(4)` width), and the length-bound rejection
- round 239: §7.3.2.22 / §7.4.3.22 `sps_range_extension()` typed decoder — replaces the prior `Error::unsupported` short-circuit with a five-flag `SpsRangeExtension` struct (`sps_extended_precision_flag`, `sps_ts_residual_coding_rice_present_in_sh_flag`, `sps_rrc_rice_extension_flag`, `sps_persistent_rice_adaptation_enabled_flag`, `sps_reverse_last_sig_coeff_enabled_flag`) populated when `sps_range_extension_flag == 1`; the `sps_transform_skip_enabled_flag`-gated conditional bin honours the §7.4.3.22 inference rule (`0` when not transmitted); enforces the §7.4.3.4 `BitDepth > 10` constraint at parse time (rejects `sps_range_extension_flag = 1` at 10-bit or below); exposes `SpsRangeExtension::log2_transform_range(bit_depth)` implementing §7.4.3.22 eq. 106 (`Max(15, Min(20, BitDepth + 6))` when ext-precision = 1; else `15`); four new lib tests pin all-zero round-trip, all-one round-trip with TS-gated bin emitted, TS-disabled inference of the conditional bin (bit-position alignment guard for the following three bins), and the 10-bit rejection
- round 233: decomposed §7.3.10.10 `mvd_coding()` body parser (`mvd_coding_enc::MvdCodingDecision` + `encode_mvd_coding_decomposed` + `LeafCuReader::read_mvd_coding_decomposed`) — public reader / encoder surface exposing the eight raw §7.3.10.10 syntax elements (`abs_mvd_greater0_flag` × 2, `abs_mvd_greater1_flag` × 2, `abs_mvd_minus2` × 2, `mvd_sign_flag` × 2) instead of the post-eq.-190 fold into a `MotionVector`; `MvdCodingDecision::from_motion_vector` / `to_motion_vector` round-trip the eq. 190 fold honouring the §7.4.10.10 inferred slots (greater1 == 0 collapses magnitude to 1; greater0 == 0 collapses everything to zero); the decomposed walker emits a bit-identical wire to the round-187 packed `encode_mvd_coding`-on-`MotionVector` walker across an exhaustive grid + the §9.3.3.6 EGk-cap boundary at `|lMvd| = 2^17 - 1`; cross-path tests pin the encoder and reader equivalences end-to-end so a trace-replay harness or bin-level rate-distortion scan can drive the per-bin layout directly
- round 230: reader-side affine composite walkers for §7.3.11.7 + §7.3.10.5 non-merge inter pre-residual with per-CP MVD support (`non_merge_inter_pre_residual_dec::read_non_merge_inter_pre_residual_affine` / `_with_amvr` / `_with_amvr_and_bcw`) — generalises the round 219 / 224 reader twins from the translational case (one `mvd_coding` per active list, `numCpMv == 1`) to the full §7.3.10.5 non-merge inter affine case (`numCpMv` `mvd_coding` invocations per active list, in `cpIdx = 0, 1, 2` order); mirrors the round-207 / round-213 encoder-side dispatchers bin-for-bin, returning `NonMergeInterPreResidualAffineDecision` plus the optional `(AmvrDecision, bcw_idx)` extensions, so end-to-end CU walks (encoder ↔ decoder) over the full §7.3.10.5 affine pre-residual + AMVR + BCW cascade now collapse to a single function call on each side across all three motion-model arms (translational, 4-param affine, 6-param affine)
- round 224: reader-side `_with_amvr` and `_with_amvr_and_bcw` composite walkers for §7.3.11.7 non-merge inter pre-residual + §7.3.10.10 AMVR + §7.3.10.5 BCW (`non_merge_inter_pre_residual_dec::read_non_merge_inter_pre_residual_with_amvr` / `_and_bcw`) — extend the round-219 reader twin to mirror the round-195 / round-201 encoder dispatchers across all 11 steps of §7.3.11.7 spec order; returns the `(decision, amvr)` pair / `(decision, amvr, bcw_idx)` triple the encoder originally consumed so end-to-end CU walks (encoder ↔ decoder) over the full pre-residual + AMVR + BCW cascade collapse to a single function call on each side
- round 219: reader-side composite walker for §7.3.11.7 non-merge inter pre-residual (`non_merge_inter_pre_residual_dec::read_non_merge_inter_pre_residual`) — mirrors the round-190 encoder-side dispatcher bin-for-bin, walking the per-element reader helpers in §7.3.11.7 spec order and applying the §7.4.12.7 inferences for every gate-closed branch; returns the same `NonMergeInterPreResidualDecision` the encoder consumes so end-to-end round-trips collapse to a single function call on each side
- round 213: encoder-side affine + AMVR / affine + AMVR + BCW composite dispatchers (`encode_non_merge_inter_pre_residual_affine_with_amvr` / `_and_bcw`) — folds the round-207 per-CP affine cascade with the round-195 §7.3.10.10 AMVR step and the round-201 §7.3.10.5 BCW step in §7.3.11.7 spec order; bit-identical to rounds 195 / 201 under `MotionModel::Translational`
- round 207: encoder-side §7.3.10.5 multi-CP-MV affine MVD dispatcher (`encode_non_merge_inter_pre_residual_affine`) — emits `numCpMv` `mvd_coding()` invocations per active list per §7.3.10.5 listing
- round 201: encoder-side §7.3.10.5 bcw_idx dispatcher (`bcw_idx_enc` module) wired into the non-merge inter pre-residual composite walker as step 11 (after AMVR)
- round 195: encoder-side §7.3.10.10 amvr_flag + amvr_precision_idx dispatcher (`amvr_enc` module) wired into the non-merge inter pre-residual composite walker

## [0.0.7](https://github.com/OxideAV/oxideav-h266/compare/v0.0.6...v0.0.7) - 2026-05-30

### Other

- round 190: encoder-side composite walker for §7.3.11.7 non-merge inter pre-residual
- round 187: encoder-side §7.3.10.10 mvd_coding() dispatcher + §9.3.3.6 limited-EGk abs_mvd_minus2
- round 183: encoder-side §7.3.11.7 non-merge inter MVP-side syntax dispatcher
- round 177: encoder-side §7.3.11.7 non-merge inter affine-syntax dispatcher
- round 164: §7.3.11.7 non-merge inter affine-syntax dispatcher + §8.5.5.2 eq. 160 fold
- round 159: §7.3.11.7 cu_affine_type_flag CABAC reader + Table 85 ctx bundle
- round 152: §7.3.11.7 inter_affine_flag CABAC reader + Table 84 ctx bundle
- round 149: per-CB MergeSubblockFlag/InterAffineFlag neighbour grid fuse
- round 146: §7.3.11.7 merge_data() wire-up of merge_subblock_flag/idx
- round 142: §7.4.3.4 eq. 85 MaxNumSubblockMergeCand derivation
- round 139: §7.3.11.7 merge_subblock_flag + merge_subblock_idx CABAC readers
- §8.5.5.3 CTU-walker fuse — per-sub-block motion fill
- fix §8.5.5.4 tempMv rounding to leftShift=0 (integer-luma units)
- §8.5.5.3/§8.5.5.4 SbTMVP record + availability gate (round 132)
- round-129 §7.3.10.5 bcw_idx gate evaluator + MvField fuse
- round 126 — §7.3.10.5 bcw_idx CABAC reader (Table 91 + Table 132)
- round 120: §8.5.5.7 affine AMVP candidate list (luma CPMV predictors)
- §8.5.2.11 live temporal Col AMVP candidate derivation
- §8.5.2.9 step-5 HMVP RPL-reference-match candidate fill
- §8.5.2.8/§8.5.2.9/§8.5.2.10 AMVP MVP candidate derivation
- §7.3.10.8 non-merge inter MVP-side syntax (inter_pred_idc / sym_mvd_flag / ref_idx_lX / mvp_lX_flag)
- §7.3.10.10 mvd_coding() decode syntax + §9.3.3.14 limited-EGk
- round 100 — §8.5.5.2 steps 3-6 neighbour / corner-selection cascade
- round 94 — §8.5.5.2 subblockMergeCandList insertion order + merge_subblock_idx pick
- round 91 — §8.5.5.5 inherited + §8.5.5.6 constructed affine merge candidates
- round 78 — §8.5.6.4 PROF (Prediction Refinement with Optical Flow)
- round 65 — affine sub-block MC scaffold per §8.5.5.9 + Tables 30 / 31 / 32
- round 64 — Decoder-side Motion Vector Refinement (DMVR) per §8.5.3.2.4 / §8.5.3.2.5
- round 63 (Goal A) — explicit weighted bi-prediction on B-slice encoder + decoder
- round 63 (Goal B) — chroma sub-pel motion compensation on P-slice + B-slice encoder + decoder
- round 62 — multi-reference DPB on P-slice and B-slice encoder + decoder
- round 61 — sub-pel ME on B-slice (½-pel + ¼-pel per L0/L1)
- round 60 — B-slice (bi-prediction) encoder + decoder scaffold
- round 59 — sub-pel motion compensation for P-slice encoder + decoder
- round 58 — inter-frame P-slice encoder + decoder scaffold
- round 57 — MTT TT picker RDO (opt-in, parallel to round 56 BT picker)

### Added

- Round 193 — **§7.3.10.10 `amvr_flag` / `amvr_precision_idx` CABAC
  reader** + Table 89 / Table 90 context bundles in `LeafCuCtxs` +
  outer-gate dispatcher `LeafCuReader::read_amvr_inter_gated` for the
  non-merge inter branch (the IBC branch shares
  `read_amvr_precision_idx` directly because §7.3.10.5 emits no
  `amvr_flag` there — the §7.4.12.7 inference assigns 1 to it). The
  `AmvrGate` struct bundles the §7.3.10.10 outer-gate inputs
  (`sps_amvr_enabled_flag`, `sps_affine_amvr_enabled_flag`, the
  already-decoded `inter_affine_flag`, and the per-arm MVD-non-zero
  reductions over `MvdL0` / `MvdL1` for the regular arm and
  `MvdCpL0` / `MvdCpL1` over the three control points for the affine
  arm); the cascade dispatcher returns
  `(amvr_flag, amvr_precision_idx, AmvrShift)` with the §7.4.11.6 /
  Table 16 shift already folded through
  `AmvrShift::for_inter` / `AmvrShift::for_affine` per
  `inter_affine_flag`. The two new `ContextModel` bundles
  (`amvr_flag`: 4 ctxIdx as 2 ctx slots × 2 non-I initTypes;
  `amvr_precision_idx`: 9 ctxIdx as 3 ctx slots × 3 initTypes
  including I for the IBC path) thread the matching Table 89 / Table
  90 init tables into the new readers. The bin-0 ctxInc for
  `amvr_precision_idx` corrected to match Table 132's verbatim
  `(MODE_IBC) ? 1 : (inter_affine_flag == 0 ? 0 : 2)` (regular → 0,
  IBC → 1, affine → 2); the prior mapping had IBC and affine swapped
  and was unreachable until this round wired up the reader. The bin-1
  ctxInc is the deterministic `1` per Table 132 (only the regular
  AMVR `cMax = 2` path reaches it; affine and IBC truncate at bin 0
  with `cMax = 1`). New `ctx_inc_amvr_precision_idx_bin1` and
  `amvr_precision_idx_c_max` helpers surface the per-bin and
  per-arm derivations for spec traceability. 16 new lib tests pin
  the per-bin round-trip across both AMVR arms × both non-I
  initTypes × every legal precision value × all three initTypes for
  IBC, plus the cascade dispatcher's four control flows (closed
  gate ⇒ inferred-default fallthrough, open + `amvr_flag = 1` regular
  / affine round-trips for the `AmvrShift` fold, and open +
  `amvr_flag = 0` ⇒ precision-idx-not-consumed). Pre-existing
  `apply_amvr_shift` and the round-40 `AmvrShift` Table 16 rows are
  consumed unchanged. Spec ref: ITU-T H.266 (V4, 01/2026) §7.3.10.10 /
  §7.3.11.7 / §7.4.11.6 / §7.4.12.7 / Table 16 / Table 89 / Table 90 /
  Table 132.

- Round 190 — **encoder-side composite walker for the §7.3.11.7
  non-merge inter CU pre-residual syntax.** New
  `non_merge_inter_pre_residual_enc` module composes round-177's
  `affine_syntax_enc`, round-183's `non_merge_mvp_syntax_enc`, and
  round-187's `mvd_coding_enc` into a single dispatcher
  `encode_non_merge_inter_pre_residual` that walks §7.3.11.7 in spec
  order: `inter_affine_flag` → `cu_affine_type_flag` →
  `inter_pred_idc` → `sym_mvd_flag` → `ref_idx_l0` → `ref_idx_l1` →
  `mvd_coding(L0)` → `mvd_coding(L1)` → `mvp_l0_flag` →
  `mvp_l1_flag`. The interleaved `mvd_coding` between `ref_idx_lX`
  and `mvp_lX_flag` matches the §7.3.11.7 listing (the round-183
  dispatcher collapses ref-idx then mvp and explicitly steps across
  `mvd_coding`, so this composite walks the per-element encoder
  helpers directly rather than re-using the MVP-side dispatcher). The
  new `NonMergeInterPreResidualDecision` bundles the round-177 affine
  decision, the round-183 MVP decision, and the per-list lMvd pair;
  its `new(...)` constructor clamps inactive-list MVDs to zero (and
  L1 MVD under `sym_mvd_flag == 1`, where §8.5.2.5 derives
  `MvdL1 = -MvdL0` and the wire carries nothing). The dispatcher
  applies the same §7.4.12.7 inference debug-asserts as the
  underlying round-177 / round-183 dispatchers so a release-mode
  caller can't silently drift from the round-trip-symmetric reader
  path. Scope is translational only (one `mvd_coding` per active
  list); multi-CP-MV affine MVD emission (`numCpMv > 1` ⇒ one
  `mvd_coding` per control point per list), `amvr_flag`, and
  `bcw_idx` remain follow-ups. 14 new lib tests pin the end-to-end
  round-trip across the §7.3.11.7 pre-residual cascade (P-slice
  zero / non-zero mvd round-trips on both non-I initTypes, B-slice
  PRED_L0 / PRED_L1 / PRED_BI round-trips, B-slice SMVD round-trip
  with both the inferred-`-MvdL0` and zero-clamp L1 variants, outer
  affine-gate-closed zero-bin round-trip, (cbW + cbH) == 12 single-
  bin inter_pred_idc form, `num_ref_idx_active == 1` ref_idx
  suppression, §7.4.10.10 positive `|lMvd|` bound, and the
  constructor's three clamp paths).

- Round 187 — **encoder-side mirror of the §7.3.10.10 `mvd_coding()`
  structure plus its §9.3.3.6 limited-EGk `abs_mvd_minus2`
  sub-binarisation.** New `mvd_coding_enc` module lifts the
  `#[cfg(test)]`-only `encode_mvd_coding` / `encode_abs_mvd_minus2`
  helpers in `leaf_cu.rs` (used since round 103 for conformance
  round-trips) into a public encoder surface bin-for-bin parallel to
  [`crate::leaf_cu::LeafCuReader::read_mvd_coding`]. The dispatcher
  walks §7.3.10.10 in spec order: (1) both `abs_mvd_greater0_flag`
  bins ctx-coded against Table 110 / Table 132 (slot `init_type`,
  deterministic `ctxInc = 0`); (2) per non-zero component an
  `abs_mvd_greater1_flag` bin ctx-coded against Table 111 / Table
  132; (3) per non-zero component, when greater1 is set, an
  `abs_mvd_minus2` bypass payload via [`encode_abs_mvd_minus2`]
  followed by an `mvd_sign_flag` bypass bin. The §9.3.3.6 limited-EGk
  sub-binarisation transcribes `k = 1`, `maxPreExtLen = 15`,
  `truncSuffixLen = 17`: the prefix walks `(2 << preExtLen) - 2`
  while `code_value > base`, emitting `1` bins; below the cap a
  terminating `0` closes the run and the suffix is `preExtLen + k`
  bits wide; at the cap the suffix is the fixed 17-bit escape field
  with no terminating `0`. A convenience `pub const fn
  max_mvd_magnitude() -> i32` returns `2^17 - 1`, the §7.4.10.10
  positive conformance bound (the corresponding negative bound is
  `-2^17 = -131_072`, the signed-18-bit floor; this asymmetry is
  baked into the encoder's `debug_assert` range check). Together
  with round-177's `affine_syntax_enc` (`inter_affine_flag` /
  `cu_affine_type_flag`) and round-183's `non_merge_mvp_syntax_enc`
  (`inter_pred_idc` / `sym_mvd_flag` / `ref_idx_lX` / `mvp_lX_flag`)
  this completes the public encoder + decoder symmetry for the
  entire §7.3.11.7 non-merge inter pre-residual syntax: an external
  encoder can now drive a CU's full `inter_pred_idc → sym_mvd_flag →
  ref_idx_lX → mvp_lX_flag → mvd_coding(L0) → mvd_coding(L1)`
  cascade entirely through public encoder helpers. CTU-walker /
  encoder-pipeline call-site that consumes this surface remains the
  next-step follow-up. Tests: 11 new lib cases — `max_mvd_magnitude`
  spec-bound assertion; zero-pair two-bin round-trip on both
  non-I initTypes; unit-magnitude (`|lMvd| == 1`) sign-only
  round-trip exhaustive over the 4-sign 2-initType 8-case truth
  table (verifying eq. 190's `abs_mvd_minus2 = -1` inference path);
  mixed zero / non-zero component round-trips; large-magnitude
  sweep (`(2, 2)` through `(131_071, -131_071)`) exercising the
  §9.3.3.6 prefix-growth path up to the §7.4.10.10 positive ceiling;
  signed-18-bit-floor `-131_072` round-trip locking the negative
  asymmetric bound (`abs_mvd_minus2 = 131_070` at the EGk cap with
  17-bit escape suffix `65_536`); eq. 190 derivation spot-check at
  `(±9, ∓9)`; isolated EGk codec sweep via synthetic
  `mvd_coding()` cascade covering the maxPreExtLen escape boundary
  with cross-check that the direct `encode_abs_mvd_minus2` path
  produces a strictly-smaller wire than its `mvd_coding()`
  envelope; both-components-negative round-trip sweep; sign-drift-
  at-cap-magnitude round-trip across both axes and initTypes; and a
  determinism pin verifying the zero-pair encoder is repeatable
  byte-for-byte across runs. Spec reference: ITU-T H.266 | ISO/IEC
  23090-3 (V4, 01/2026) §7.3.10.10 / §7.4.10.10 (eq. 190) /
  §9.3.3.6 / §9.3.4.2.2 / Tables 51 / 110 / 111 / 132. No
  third-party VVC encoder source consulted.

- Round 183 — **encoder-side mirror of the §7.3.11.7 non-merge
  inter MVP-side syntax.** New `non_merge_mvp_syntax_enc` module
  lifts the four `#[cfg(test)]`-only encoder helpers in
  `leaf_cu.rs` (`encode_inter_pred_idc`, `encode_sym_mvd_flag`,
  `encode_ref_idx_lx`, `encode_mvp_lx_flag`) into a public
  encoder surface bin-for-bin parallel to the matching reader-side
  readers (`LeafCuReader::read_inter_pred_idc` /
  `read_sym_mvd_flag` / `read_ref_idx_lx` / `read_mvp_lx_flag`).
  Table 131 covers the two-bin form for `cbWidth + cbHeight > 12`
  (`PRED_BI = 1`, `PRED_L0 = 00`, `PRED_L1 = 01`) with bin 0
  ctxInc per `ctx_inc_inter_pred_idc_bin0` and bin 1 per
  `ctx_inc_inter_pred_idc_bin1`, the one-bin form for sum == 12
  (`PRED_BI` suppressed). Table 86 covers `sym_mvd_flag` (slot
  `init_type - 1`, deterministic ctxInc 0). Table 127 covers
  `ref_idx_lX` TR `cMax = NumRefIdxActive[X] - 1` with bins 0/1
  ctx-coded (ctxInc 0/1) and bins 2.. bypass against slot block
  `(init_type - 1) * 2`. Table 132 covers `mvp_lX_flag` single
  ctx-coded FL `cMax = 1` bin against slot `init_type`. A
  dispatcher `encode_non_merge_mvp_syntax(enc, ctxs, gate,
  decision)` walks §7.3.11.7 in spec order
  (`inter_pred_idc` → `sym_mvd_flag` → per-list `ref_idx_lX` →
  per-list `mvp_lX_flag` for active lists). When a §7.4.12.7
  inference holds (the corresponding `NonMergeMvpSyntaxGate`
  predicate is closed) the dispatcher emits zero bins, matching
  the reader's skip behaviour. A convenience constructor
  `make_non_merge_mvp_syntax_decision(...)` clamps the L1 /
  sym-path fields to 0 on inactive paths so a decision struct can
  never disagree with the reader-side §7.4.12.7 inferences. The
  module is companion to round-177's `affine_syntax_enc`; together
  they form the complete public encoder surface for the
  §7.3.11.7 non-merge inter pre-MVD syntax. Tests: 10 new lib
  cases — P-slice inter_pred_idc-gate-closed zero-bin round-trip,
  B-slice two-bin form round-trips for all three PRED_L0 /
  PRED_L1 / PRED_BI directions, B-slice one-bin (sum-12) form
  round-trips for both PRED_L0 and PRED_L1, sym_mvd_signalled-only-
  under-PRED_BI-with-gate-open round-trip (verifying ref_idx_lX
  correctly skipped per §7.3.11.7), single-active-list
  (NumRefIdxActive == 1) ref_idx_lX zero-bin round-trip,
  truncated-unary sweep over 0..=3 covering ctx-coded bins 0/1 +
  bypass bin 2 + cMax-truncation, both `mvp_lX_flag` values
  round-trip, full B-slice bi-pred round-trip exercising the entire
  §7.3.11.7 MVP-side cascade end-to-end, decision-helper clamping
  truth table across all three direction modes, and per-element
  gate-predicate sanity check for P-slice + B-slice plus the (4,8)
  one-bin edge case. CTU-walker / encoder-pipeline call-site that
  consumes this surface remains the next-step follow-up. Spec
  reference: ITU-T H.266 | ISO/IEC 23090-3 (V4, 01/2026)
  §7.3.11.7 / §7.4.12.7 / §9.3.4.2.2 / Tables 51 / 86 / 127 /
  131 / 132. No third-party VVC encoder source consulted.

- Round 177 — **encoder-side mirror of the round-164 §7.3.11.7
  non-merge inter affine-syntax dispatcher.** New
  `affine_syntax_enc` module exposes the public CABAC encoder
  helpers for `inter_affine_flag` (Table 84 / §9.3.4.2.2 Table 133
  shared `condL`/`condA` row, ctx slot
  `(init_type - 1) * 3 + ctxInc`) and `cu_affine_type_flag` (Table
  85, deterministic `ctxInc = 0` per Table 133, ctx slot
  `init_type - 1`) plus a full dispatcher
  `encode_non_merge_inter_affine(enc, ctxs, gate, decision)` that
  mirrors `LeafCuReader::read_non_merge_inter_affine` bin-for-bin
  under the same §7.3.11.7 gating cascade. When the outer or inner
  gate is closed the dispatcher emits zero bins, matching the reader's
  §7.4.12.7 inference path; when both gates are open it emits the
  two bins in the spec's order so the wire layout round-trips
  bit-identically through the reader dispatcher. A convenience
  constructor `make_non_merge_inter_affine_decision(inter_affine_flag,
  cu_affine_type_flag)` folds `motion_model` through `derive_motion_model_idc`
  (§8.5.5.2 eq. 160) so callers can't accidentally drift the typed
  enum from the flag pair. The previously `#[cfg(test)]`-only
  encoder helpers in `leaf_cu.rs` remain for the round-152 / -159 /
  -164 reader-side tests; the new public module is the surface a
  real non-merge inter CU encoder will call from outside the crate.
  Tests: 13 new cases — `make_non_merge_inter_affine_decision`
  truth-table per eq. 160 (all four input pairs, including the
  defensive `(false, true)` mapping to `Translational`); outer-gate-
  closed-by-SPS and outer-gate-closed-by-block-size round-trips
  emitting zero bins; outer-gate-open with `inter_affine_flag = 0`
  round-trip (one bin, inner gate stays closed); inner-gate-closed-
  by-SPS one-bin round-trip recovering `MotionModel::Affine4Param`;
  both-gates-open round-trips for `Affine4Param` and `Affine6Param`;
  16-tuple `(left_msb, left_aff, above_msb, above_aff)` neighbour-
  state sweep verifying ctxInc threads through end-to-end; §6.4.4
  unavailable-neighbour masking round-trip across both initTypes
  and all reachable flag pairs; six-case `(gate, decision)` sweep
  across both non-I initTypes; exhaustive 64-case
  `ctx_inc_shared_merge_subblock_inter_affine == ctx_inc_inter_affine_flag`
  identity check (Table 133 shared row); zero-bin emission
  identical-stream pin when outer gate closed; exactly-one-bin
  emission identical-stream pin against direct
  `encode_inter_affine_flag` when inner gate closed. The CTU-walker
  call-site that actually consumes this encoder + the encoder-side
  population of the round-149 affine grid remain follow-ups for the
  broader non-merge inter CU walker.

- Round 164 — **§7.3.11.7 non-merge inter affine-syntax dispatcher +
  §8.5.5.2 eq. 160 fold.** Composes the round-152 `inter_affine_flag`
  reader and the round-159 `cu_affine_type_flag` reader into a single
  entry point that mirrors the spec's `coding_unit()` text on the
  non-merge inter branch, then folds the two decisions into a typed
  `MotionModel` via §8.5.5.2 eq. 160
  `MotionModelIdc = inter_affine_flag + cu_affine_type_flag`.

  The new pieces:
  * `leaf_cu::NonMergeInterAffineGate` — pure-data gate struct
    bundling the §7.3.11.7 gating conditions (`sps_affine_enabled`,
    `sps_6param_affine_enabled`, `cb_width`, `cb_height`) with the
    four neighbour bits the §9.3.4.2.2 / Table 133 ctxInc derivation
    reads. Exposes `outer_affine_gate_open()` (the
    `sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16`
    test) and `inner_6param_gate_open(inter_affine_flag)` (the
    `sps_6param_affine_enabled_flag && inter_affine_flag == 1` test)
    as testable predicates.
  * `leaf_cu::NonMergeInterAffineDecision` — output struct carrying
    the raw `inter_affine_flag` / `cu_affine_type_flag` bit values
    (with §7.4.12.7 inferences applied — any flag whose gate was
    closed comes back `false`) plus the typed `MotionModel` folded
    via eq. 160.
  * `LeafCuReader::read_non_merge_inter_affine(&gate)` — dispatcher
    that reads `inter_affine_flag` only when the outer gate opens,
    reads `cu_affine_type_flag` only when the inner 6-param gate
    opens against the just-decoded `inter_affine_flag`, and returns
    the decision struct. Pure-bitstream: no reconstruction-side
    state is touched and the per-CB grid write is left to the
    caller (the CTU walker, once it brings the non-merge inter
    path online).
  * `affine::MotionModel::from_idc(u8) -> Option<Self>` — inverse of
    `MotionModel::idc()`. Rejects values outside `{0, 1, 2}` per
    Table 15.
  * `affine::derive_motion_model_idc(inter_affine_flag,
    cu_affine_type_flag)` — pure function transcribing §8.5.5.2
    eq. 160 as a typed mapping.

  15 new lib tests pin:
  * the eq. 160 truth table for every
    `(inter_affine_flag, cu_affine_type_flag)` combination including
    the unreachable `(false, true)` corner the parser never produces;
  * `MotionModel::from_idc` round-trip + out-of-range rejection for
    bogus inputs (3, 4, 7, 17, 255);
  * the dispatcher's translational-on-outer-gate-closed paths via
    both the SPS trigger and the four block-size triggers
    (8x32 / 32x8 / 16x8 / 8x16);
  * the inferred 4-param branch when
    `sps_6param_affine_enabled == 0 && inter_affine_flag == 1`
    (the inner gate stays closed and `cu_affine_type_flag` is
    inferred 0);
  * the full 6-param path with both bins driven;
  * the round-trip-both-init-types matrix across all five reachable
    `(sps_6param, inter_affine, cu_affine_type)` tuples for both
    P-slice (initType 1) and B-slice (initType 2);
  * the neighbour-state ctxInc threading through the
    `inter_affine_flag` CABAC ctxInc derivation across the 0 / 1 / 2
    ctxInc levels (the
    `cond{L,A} = MergeSubblockFlag[N] || InterAffineFlag[N]`
    Table 133 row);
  * the §7.4.12.7 inferences against the decision struct
    (gate-closed → `false` / `Translational`);
  * the `outer_affine_gate_open` / `inner_6param_gate_open` gate-test
    helpers in isolation across the AND-decomposition matrix.

  Not yet:
  * **CTU-walker call-site.** The dispatcher is implemented and
    tested in isolation; the non-merge inter CU walker that calls
    it (and then writes `MotionModelIdc` / `inter_affine_flag` /
    `cu_affine_type_flag` into the round-149 affine grids) is the
    next bounded step.
  * **Encoder-side emission.** Round-152 / -159 added per-flag
    encoder mirrors used by tests; an end-to-end encoder dispatcher
    matching this reader (call when the non-merge inter encoder
    path lands) is a separate follow-up.

- Round 159 — **§7.3.11.7 `cu_affine_type_flag[x0][y0]` CABAC reader +
  Table 85 context bundle.** Follow-on to the round-152
  `inter_affine_flag` reader: the second of the two non-merge affine
  syntax elements that drive the §8.5.5.2 `MotionModelIdc` derivation.
  When `sps_6param_affine_enabled_flag == 1` and the parser has just
  decoded `inter_affine_flag == 1`, the §7.3.11.7 inter else-branch
  signals `cu_affine_type_flag` to pick between 4-parameter
  (`flag == 0` → `MotionModelIdc = 1`) and 6-parameter
  (`flag == 1` → `MotionModelIdc = 2`) affine motion via eq. 160
  `MotionModelIdc = inter_affine_flag + cu_affine_type_flag`.

  The new pieces:
  * `SyntaxCtx::CuAffineTypeFlag` — Table 85 (2 ctxIdx, one per non-I
    initType). `CU_AFFINE_TYPE_FLAG_INIT = [35, 35]`,
    `CU_AFFINE_TYPE_FLAG_SHIFT = [4, 4]` transcribed bit-exact from
    the spec. Per Table 51 the indexing rule is `init_type − 1`
    (initType 1 → ctxIdx 0, initType 2 → ctxIdx 1; never signalled in
    I slices nor in the merge branch).
  * `ctx_inc_cu_affine_type_flag()` — deterministic `0` per Table 132
    (the spec entry simply lists "0" — no §9.3.4.2.2 / Table 133
    neighbourhood derivation applies). Wrapped in a helper so the
    reader's call site is spec-traceable and a future Table 133
    amendment that introduces a non-trivial derivation is caught in
    one place.
  * `LeafCuCtxs::cu_affine_type_flag: Vec<ContextModel>` initialised
    from the new table.
  * `LeafCuReader::read_cu_affine_type_flag()` — FL `cMax = 1` single
    ctx-coded bin reader per Table 132, indexed as `init_type - 1`
    against the per-initType pair. Caller is responsible for the
    §7.3.11.7 gate `sps_6param_affine_enabled_flag &&
    inter_affine_flag == 1` (the outer
    `sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16`
    gate is already implicit because `inter_affine_flag` itself is
    gated by it); when the gate is closed §7.4.12.7 infers the flag
    to 0 and the reader must NOT be invoked.
  * No CTU-walker wire-up yet — this round adds the bin-level parser
    only. The live consumer is the same future non-merge affine
    inter CU walk that will also consume the round-152
    `inter_affine_flag`, and the two flags' product feeds eq. 160's
    `MotionModelIdc` write into the round-149 affine grids.
  * 8 new lib tests covering: Table 85 length + bit-exact
    `init` / `shift`, `ctx_inc_cu_affine_type_flag` deterministic `0`,
    encoder-mirror round-trip across both non-I initTypes for both
    flag values, per-initType slot addressability for every legal
    `(init_type)` pair, bundle isolation against the round-152
    `inter_affine_flag` Table 84 state machine (different `initValue`
    / `shiftIdx` rows; driving one bundle leaves the other unchanged),
    `pState` pin against Table 85's identical-row spec (initValue
    `35` / shiftIdx `4` for both ctxIdx), and an independent-stream
    coverage sweep that verifies the reader doesn't depend on a prior
    decision on a different bundle.
  * Test count: 1011 → 1019 (+8 lib tests).

- Round 152 — **§7.3.11.7 `inter_affine_flag[x0][y0]` CABAC reader +
  Table 84 context bundle.** Adds the syntax-element parser that the
  round-149 `inter_affine_grid` neighbour-state cells will eventually
  populate. The new pieces:
  * `SyntaxCtx::InterAffineFlag` — Table 84 (6 ctxIdx, 3 per non-I
    initType). `INTER_AFFINE_FLAG_INIT = [12, 13, 14, 19, 13, 6]`,
    `INTER_AFFINE_FLAG_SHIFT = [4, 0, 0, 4, 0, 0]` transcribed
    bit-exact from the spec.
  * `ctx_inc_inter_affine_flag(...)` — §9.3.4.2.2 / eq. 1551 with the
    Table 133 row whose `condL` / `condA` predicates are identical to
    `merge_subblock_flag` (the spec lists the two syntax elements
    side-by-side). The new helper delegates to
    `ctx_inc_merge_subblock_flag` so the two derivations cannot drift
    apart by accident; a 64-case exhaustive equality test pins this
    invariant.
  * `LeafCuCtxs::inter_affine_flag: Vec<ContextModel>` initialised from
    the new table.
  * `LeafCuReader::read_inter_affine_flag(...)` — FL `cMax = 1` single
    ctx-coded bin reader per Table 132, indexed as
    `(init_type - 1) * 3 + ctxInc` against the per-initType triplet.
    Caller is responsible for the §7.3.11.7 size + sps gate
    `sps_affine_enabled_flag && cbWidth >= 16 && cbHeight >= 16` AND
    the surrounding `general_merge_flag == 0` (the syntax element is
    only present on the non-merge inter branch); when any gate is
    closed §7.4.12.7 infers it to 0.
  * No CTU-walker wire-up yet — this round adds the bin-level parser
    only. The live consumer is the future non-merge affine inter CU
    walk, which will be the one-line drop-in that finally populates
    `inter_affine_grid` with non-default values.
  * 12 new lib tests covering: Table 84 length + bit-exact init/shift,
    `ctx_inc_inter_affine_flag` equality with `ctx_inc_merge_subblock_flag`
    over all 64 input combinations + sentinel values (0/1/2),
    encoder-mirror round-trip across both initTypes with each of the
    three ctxInc cases (no neighbours / one active / both active),
    unavailable-neighbour masking, per-ctx slot addressability for
    every legal `(init_type, ctxInc)` pair, and a bundle-isolation
    test confirming `inter_affine_flag` and `merge_subblock_flag` CABAC
    state machines are disjoint and initialise to different `pState`
    rows.

- Round 149 — **per-CB live `MergeSubblockFlag[x][y]` /
  `InterAffineFlag[x][y]` neighbour grid fuse into
  [`CtuWalker::compute_cu_neighbourhood`]** — the round-146 wire-up
  followup: the §9.3.4.2.2 / Table 133 `cond{L,A} =
  MergeSubblockFlag[{L,A}] || InterAffineFlag[{L,A}]` ctxInc input for
  `read_merge_subblock_flag` was passing the §7.4.12.7 default
  `(false, false)` for both neighbours. Round-149 adds two picture-wide
  4×4 grids (`subblock_merge_grid`, `inter_affine_grid`) sharing the
  existing round-28 §8.5.6.7 intra-grid geometry, four
  `CuNeighbourhood` fields (`left_merge_subblock`,
  `above_merge_subblock`, `left_inter_affine`, `above_inter_affine`),
  and a single-source-of-truth `commit_subblock_neighbour_state(cu,
  info)` helper invoked from both the syntax-only path
  (`decode_ctu_full`) and every CU-completion site in the
  reconstruction path (intra, ISP, regular-merge inter, GPM) so the
  next CU's neighbour query reads the live state. The non-merge
  affine inter walker is not yet parsed by the CTU walker, so the
  `inter_affine_grid` always reads back `false` (matching the
  §7.4.12.7 inference); the field is plumbed end-to-end so the
  eventual affine-inter walker has a one-line drop-in point. The
  `compute_cu_neighbourhood` query samples both grids at the same
  `(xCb − 1, yCb)` / `(xCb, yCb − 1)` 4×4 cells the cu_skip_flag /
  pred_mode ctxInc already use, then passes them straight through to
  the round-146 wire-up — which now feeds them into
  `read_merge_subblock_flag` instead of the hard-coded `(false,
  false)`. 7 new lib tests pin (a) both grids default to false +
  out-of-bounds returns false per §6.4.4 unavailability, (b)
  `write_subblock_merge_block` broadcasts across every 4×4 cell with
  surrounding cells unchanged, (c) `compute_cu_neighbourhood` reads
  the left-of-`(16, 0)` and above-of-`(0, 16)` cells correctly with
  picture-edge unavailability folded in, (d) the `inter_affine_grid`
  plumbs through the same neighbour positions, (e) a CU committed
  with `merge_subblock_flag = 1` flips the per-CB grid so a CU at
  `(16, 0)` reads `left_merge_subblock = true`, (f) an intra CU
  commit clears a stale pre-loaded `true` (the §7.4.12.7 inference
  for non-inter CUs), and (g) un-loaded neighbours read `(false,
  false)` so the pre-r149 stub-call path stays byte-identical on
  every existing fixture.

- Round 146 — **§7.3.11.7 `merge_data()` wire-up of the round-139
  `merge_subblock_flag` / `merge_subblock_idx` readers behind the
  round-142 §7.4.3.4 eq. 85 gate** — the leaf-CU inter path
  (`decode_inter`) now opens with the subblock-merge prologue exactly
  as written in §7.3.11.7 (V4, 01/2026):

  ```text
  if (MaxNumSubblockMergeCand > 0 && cbWidth >= 8 && cbHeight >= 8)
      merge_subblock_flag[x0][y0]
  if (merge_subblock_flag[x0][y0] == 1) {
      if (MaxNumSubblockMergeCand > 1) merge_subblock_idx[x0][y0]
  } else { /* regular / MMVD / CIIP / GPM */ }
  ```

  When the gate is closed (`MaxNumSubblockMergeCand == 0` OR a
  side is `< 8`) the §7.4.12.7 inference `merge_subblock_flag = 0`
  applies and the reader falls through to the regular-merge tree.
  When `merge_subblock_flag == 1` the spec's §7.4.12.7 inference
  `regular_merge_flag = general_merge_flag && !merge_subblock_flag`
  resolves to 0 — the regular / MMVD / CIIP / GPM sub-trees are
  bypassed entirely. The reader still walks the trailing
  `cu_coded_flag` for non-skip CUs (Unsupported when 1, matching the
  pre-r146 merge / CIIP paths).

  New `MergeData` fields: `merge_subblock_flag: bool` +
  `merge_subblock_idx: u32`. New `CuToolFlags` field
  `max_num_subblock_merge_cand: u32` populated by
  `CtuWalker::cu_tool_flags()` from
  `SeqParameterSet::max_num_subblock_merge_cand(ph_temporal_mvp_enabled_flag)`
  — the round-142 source-of-truth scalar — so the CU-side gate stays
  in lockstep with the SPS-side eq.-85 derivation. Per-CB neighbour
  state for the §9.3.4.2.2 / Table 133 ctxInc (`cond{L,A} =
  MergeSubblockFlag[{L,A}] || InterAffineFlag[{L,A}]`) is not yet
  tracked in `CuNeighbourhood`; the wire-up passes the §7.4.12.7
  default `(false, false)` for both neighbours, matching the
  pre-r146 stub-call pattern. 7 new lib tests pin (a) the
  gate-closed path with `cb_width == 4` (no bin consumed), (b) the
  gate-closed path with `MaxNumSubblockMergeCand == 0`, (c) the
  gate-open path with `merge_subblock_flag == 0` (fall-through), (d)
  the gate-open path with `merge_subblock_flag == 1` and
  `merge_subblock_idx == 0` decoding clean (regular / MMVD / CIIP /
  GPM all bypassed, CBFs all 0), (e) the same with
  `merge_subblock_idx == 3` on init_type 2 (cMax = 4 TR ctx-bin +
  bypass tail), (f) the `MaxNumSubblockMergeCand == 1`
  idx-suppression path (cMax = 0, no idx bin on the wire), (g) the
  `CuToolFlags::default()` `max_num_subblock_merge_cand == 0`
  invariant so pre-r146 intra-only tests never accidentally open
  the new gate. The encoder-side subblock-merge emission +
  per-CB live-neighbour grid for the Table 133 ctxInc + the
  cu_coded_flag=1 transform_tree() body for subblock-merge CUs
  remain follow-ups.

- Round 142 — **§7.4.3.4 eq. 85 `MaxNumSubblockMergeCand` derivation**
  — the SPS-side scalar that drives the round-139 `merge_subblock_idx`
  `cMax = MaxNumSubblockMergeCand − 1` truncated-Rice binarisation and
  the §7.3.11.7 size-gate `MaxNumSubblockMergeCand > 0` test. New
  `SeqParameterSet::max_num_subblock_merge_cand(ph_temporal_mvp_enabled_flag)`
  reproduces the eq.-85 derivation verbatim: when `sps_affine_enabled_flag
  == 1` it returns `5 − sps_five_minus_max_num_subblock_merge_cand` and
  ignores the PH input; otherwise it returns the boolean
  `sps_sbtmvp_enabled_flag && ph_temporal_mvp_enabled_flag` (`0` or
  `1`). Both branches clamp into the §7.4.3.4 trailing "0 to 5,
  inclusive" range. Sibling `SeqParameterSet::max_num_merge_cand()`
  exposes the §7.4.3.4 regular-merge derivation
  `6 − sps_six_minus_max_num_merge_cand` (clamped `[1, 6]`) as a public
  scalar so `MaxNumGpmMergeCand` derivation has one source of truth. 6
  new lib tests cover the affine-branch full range (both PH
  polarities), the out-of-range clamp, the non-affine branch truth
  table (sbtmvp & PH-only branch), an exhaustive sweep proving the
  result stays within `[0, 5]`, the `merge_subblock_idx`-driving
  values, and the full `MaxNumMergeCand` `1..=6` mapping plus clamp.
  The §7.3.11.7 `merge_data()` wire-up that calls the round-139
  `read_merge_subblock_flag` / `read_merge_subblock_idx` behind this
  gate + the encoder-side emission remain follow-ups.

- Round 139 — **§7.3.11.7 `merge_subblock_flag` + `merge_subblock_idx`
  CABAC readers** — the live-stream entry into the round-135 SbTMVP
  CTU-walker fuse. New `SyntaxCtx::MergeSubblockFlag` (Table 107: 6
  ctxIdx, 3 per non-I initType, initValue = `[48, 57, 44, 25, 58, 45]`,
  shiftIdx all 4) + `SyntaxCtx::MergeSubblockIdx` (Table 108: 2 ctxIdx,
  one per non-I initType, initValue = `[5, 4]`, shiftIdx all 0). New
  `ctx_inc_merge_subblock_flag(left_msb, left_aff, avail_l, above_msb,
  above_aff, avail_a)` implements §9.3.4.2.2 / eq. 1551 with the Table
  133 merge-side row `cond{L,A} = MergeSubblockFlag[{L,A}] ||
  InterAffineFlag[{L,A}]`, `ctxSetIdx = 0` — yielding `ctxInc ∈
  {0, 1, 2}` after the §6.4.4 availability mask. `ctx_inc_merge_subblock_idx`
  is fixed 0 (only bin 0 ctx-coded). `LeafCuReader::read_merge_subblock_flag`
  consumes one ctx-coded bin against the `(init_type − 1) * 3 + ctxInc`
  slot and returns the §7.3.11.7 flag value (FL `cMax = 1`).
  `LeafCuReader::read_merge_subblock_idx(max_num_subblock_merge_cand)`
  decodes the TR-binarised sub-block-merge-candidate index (`cMax =
  MaxNumSubblockMergeCand − 1`, `cRiceParam = 0`) — bin 0 ctx-coded
  against the Table 108 slot `init_type − 1` with `ctxInc = 0`, bins
  1.. bypass-coded; returns 0 without consuming bits when
  `max_num_subblock_merge_cand ≤ 1` (matching §7.4.12.7's "inferred to
  0" rule). The two new context arrays land on `LeafCuCtxs` and are
  populated by `init_with_init_type`. 16 new lib tests pin the
  Table-133 ctxInc truth table (no-neighbours / one-neighbour /
  both-neighbours / availability-masked), the Tables 107 + 108
  transcription bit-exact, the `read_merge_subblock_flag` round-trips
  on both non-I initTypes with neighbour-driven ctxInc selection, the
  `read_merge_subblock_idx` round-trips at `cMax = 1` and full
  `cMax = 4`, the `MaxNumSubblockMergeCand ≤ 1` suppression branch
  (sentinel-byte non-consumption check), and the value-0 exact-one-
  ctx-bin path. The non-merge inter CU walk fuse that calls these
  readers + populates the round-135 `SbColGrid` from the live ColPic
  + the encoder-side emission for both syntax elements remain
  follow-ups.

- Round 135 — **§8.5.5.3 SbTMVP CTU-walker fuse: per-sub-block motion
  fill.** Builds on the round-132 `SbTmvpRecord` + availability gate to
  land the §8.5.5.3 main-body loop. New `sbtmvp` surface:
  `ColBlockMotion` (the collocated picture's per-8×8-cell `CuPredMode`
  / `predFlagColLX` / `mvLXCol` / `refIdxLXCol` read-back),
  `ColMotionSampler` (the `(xColCb, yColCb) → ColBlockMotion`
  closure), `SbTmvpFuseInputs` (CU origin, `CtbLog2SizeY`, clip
  boundary, slice type, `NoBackwardPredFlag`, the POC operands for
  §8.5.2.12 scaling + the `poc_of_col_ref(listCol, refIdxCol)`
  resolver), `SbColMotion` (per-sub-block `mvLXSbCol` /
  `predFlagLXSbCol` / `refIdxLXSbCol = 0`), and `SbColGrid` (the
  row-major `numSbX × numSbY` fill with an `at(xSbIdx, ySbIdx)`
  accessor). `fill_subblock_motion(record, inputs, col_sampler)`
  iterates the grid: eqs. 720 / 721 sub-block centre → eqs. 722 – 724
  clip → 8×8 snap `(xColCb, yColCb) = ((xColSb >> 3) << 3, …)` →
  §8.5.2.12 (with `sbFlag = 1`) per-list collocated-MV read (the
  `predFlagColLX == 1` LX path, the `NoBackwardPredFlag &&
  predFlagColLY == 1` cross-list LY fallback, §8.5.2.15 integer-pel
  buffer compression, and the eqs. 598 – 605 POC scaling with the
  eq. 600 equal-distance passthrough) → eqs. 725 / 726 substitute the
  record's CU-centre default `ctrMvLX` / `ctrPredFlagLX` when both
  list reads report `predFlagLXSbCol == 0` (the intra / unavailable
  fallback). L1 reads are gated on `sh_slice_type == B`. 7 new lib
  tests pin the uniform-field fill, the all-intra centre fallback, a
  mixed inter/intra grid, the B-slice bi-pred both-lists fill, the
  P-slice L1-suppression (with L0 borrowing L1 via
  `NoBackwardPredFlag`), the eqs. 601 – 605 POC scaling, and the
  `tempMv` collocated-sample offset. The §7.4.6 `merge_subblock_flag`
  reader wire-up for live SbCol selection + the encoder-side SbCol
  emission remain follow-ups.

- Round 132 — **§8.5.5.3 / §8.5.5.4 SbTMVP record + availability gate**
  for the SbCol slot of the §8.5.5.2 sub-block merge candidate list.
  New `sbtmvp` module exposes: `SbTmvpAvailability` capturing the
  §8.5.5.3 first-bullet inputs (`sps_sbtmvp_enabled`,
  `ph_temporal_mvp_enabled`, `cb_width`, `cb_height`,
  `col_pic_present`); `is_sbtmvp_available(g)` implementing the
  first-bullet short-circuit (`true` iff `cbWidth >= 8 && cbHeight
  >= 8 && both flags == 1 && ColPic present`);
  `SbTmvpCenterLoc::derive(xcb, ycb, cb_w, cb_h, ctb_log2_size_y)`
  for §8.5.5.3 eqs. 711 – 714; `SbTmvpGrid::derive(cb_w, cb_h)` for
  eqs. 715 – 718 plus `subblock_centre` for eqs. 720 / 721;
  `derive_temp_mv(...)` for §8.5.5.4 (A1-neighbour `mvL{0,1}A1`
  fallback chain with the `DiffPicOrderCnt(ColPic,
  RefPicList[X][refIdxLXA1]) == 0` POC-match gate and the §8.5.2.14
  `rightShift = 4, leftShift = 0` rounding — `leftShift = 0` yields an
  integer-luma-sample `tempMv`, distinct from the AMVR symmetric-shift
  path);
  `PictureBoundary::{Picture, Subpic}` +
  `clip_col_subblock_location` / `clip_col_centre_location` for
  §8.5.5.3 eqs. 722 – 724 and §8.5.5.4 eqs. 729 – 731; and the
  `SbTmvpRecord` typed record (collocated picture POC, sub-block
  grid geometry, `refIdxLXSbCol = 0` per eq. 719, `tempMv`, the
  walker-populated `(ctrPredFlagLX, ctrMvLX)` slots + the
  `is_sb_col_available()` step-3 final-decision helper). 31 new lib
  tests pin the gate truth table (each close-condition + the
  all-open path + the exact 8×8 boundary), the centre-loc
  derivation, the grid geometry, the tempMv derivation across the
  A1-availability / per-list-match / slice-type / §8.5.2.14
  rounding axes, the Clip3 helpers across the picture / sub-picture
  branches and the CTB-upper / CTB-lower clamps, and the
  `SbTmvpRecord` defaults / `is_sb_col_available` truth table. The
  CTU walker fuse that populates the per-sub-block `mvLXSbCol` /
  `predFlagLXSbCol` arrays from the collocated picture's
  `CuPredMode` + per-4×4 motion field (the §8.5.2.12 collocated-MV
  derivation invoked per sub-block) and the wire-up of the §7.4.6
  `merge_subblock_flag` reader for live SbCol selection remain
  follow-ups.

- Round 129 — **§7.3.10.5 `bcw_idx` gate evaluator + `MvField` fuse**
  (the round-126 reader-side note's call-out). New
  `leaf_cu::BcwIdxGate` packs the spec's seven gate inputs
  (`sps_bcw_enabled, inter_pred_idc, luma_weight_l0/l1_flag,
  chroma_weight_l0/l1_flag, cb_width * cb_height, no_backward_pred_flag`)
  into one pure-data struct; `BcwIdxGate::is_open()` reproduces the
  §7.3.10.5 conditional verbatim (`sps_bcw_enabled_flag &&
  inter_pred_idc == PRED_BI && every per-list weighted-prediction
  flag == 0 && cbWidth * cbHeight >= 256`). New
  `LeafCuReader::read_bcw_idx_gated(gate)` invokes `read_bcw_idx`
  with the threaded `no_backward_pred_flag` when the gate opens and
  returns 0 without consuming any bins when closed (per §7.4.12.5
  "When `bcw_idx[x0][y0]` is not present, it is inferred to be equal
  to 0"). `LeafCuReader::read_bcw_idx_into(gate, &mut MvField)` adds
  the spec's `BcwIdx[x0][y0] = bcw_idx[x0][y0]` array-write step,
  clearing stale `MvField::bcw_idx` to 0 when the gate is closed (the
  CTU walker then broadcasts that value across every covered 4x4
  block, matching the existing per-block default in `crate::ctu` and
  `crate::affine_merge`). 9 new lib tests pin the gate truth table:
  open with all preconditions met, closes on `sps_bcw_enabled =
  false`, closes on uni-pred / `None` `inter_pred_idc`, closes on
  any single weighted-prediction flag set (all four
  individually-checked), the `>= 256` area threshold exhaustively
  swept (16x16, 8x32, 32x8 open; 8x16, 16x8, 8x8, 4x32 close), the
  closed-gate read leaves the bitstream pointer parked at a sentinel
  bypass bit, the open-gate read returns the decoded value, the
  `MvField` writer overwrites a stale value with the decoded one, the
  closed-gate `_into` path clears a stale value to 0 (the §7.4.12.5
  array-slot inference), and the `no_backward_pred_flag = true`
  path threads cMax = 4 through to a value-4 round-trip. The §7.3.10.5
  encoder-side emission for the round-58 / round-60 BCW-RDO winners
  (the matching helper plumbing the chosen `bcw_idx` back into the
  bitstream when the gate is open) and the CTU-walker drop-in that
  fills `BcwIdxGate` from live per-CB state (the round-29
  pred-weight-table walker output + the round-108 `inter_pred_idc` /
  `ref_idx_lX` parse) remain a follow-up.

- Round 126 — **§7.3.10.5 `bcw_idx` CABAC reader** (the last
  unparsed AMVP-side bin in the non-merge inter CU `coding_unit()`
  else-branch). `LeafCuReader::read_bcw_idx(no_backward_pred_flag)`
  decodes the §7.4.12.5 syntax element per Tables 91 / 131 / 132:
  TR binarisation with `cMax = NoBackwardPredFlag ? 4 : 2,
  cRiceParam = 0`; bin 0 is context-coded against the new
  `SyntaxCtx::BcwIdx` slot `init_type - 1` (initValue/shiftIdx
  `(4, 1)` for initType 1, `(5, 1)` for initType 2 — never
  signalled in I slices); bins 1.. are bypass-coded; truncation at
  `cMax - 1` ones (no terminating zero on the maximum-value path).
  The §7.3.10.5 caller is responsible for the gating conditional
  (`sps_bcw_enabled_flag && inter_pred_idc == PRED_BI &&
   luma_weight_lX_flag[refIdxLX] == 0 (X = 0, 1) &&
   chroma_weight_lX_flag[refIdxLX] == 0 (X = 0, 1) &&
   cbWidth * cbHeight >= 256`); when closed the value is inferred 0
  per §7.4.12.5 (matching the existing per-block default in
  `crate::ctu` / `crate::affine_merge`). The returned value flows
  into the round-29 `inter` `bcwWLut[k] = {4, 5, 3, 10, -2}` weight
  lookup once the CTU walker drops the per-CU read into the
  non-merge inter path. New `tables::{BCW_IDX_INIT,
  BCW_IDX_SHIFT}` and `ctx::ctx_inc_bcw_idx(bin_idx)` (Table 132
  fixed 0 for bin 0; debug-asserts no higher bin is asked) plus the
  `LeafCuCtxs::bcw_idx` 2-entry bundle. 6 new lib tests cover an
  encoder-mirror round-trip across all five legal values for both
  `cMax` cases on both non-I initTypes, prove `bcw_idx == 0` reads
  exactly one context bin (zero bypass tail) via a sentinel-byte
  check, and pin the Table 91 transcription + per-initType slot
  isolation. The CTU-walker fuse (the §7.3.10.5 gate evaluator
  populating `(sps_bcw_enabled, inter_pred_idc, luma_weight_*,
  chroma_weight_*, cb_w * cb_h)` and pushing the decoded value into
  `MvField::bcw_idx`) and the matching encoder-side emission for
  the round-58 `encode_p_slice` / `encode_b_slice` BCW-RDO winners
  remain a follow-up.

- Round 120 — **§8.5.5.7 affine AMVP — luma affine control-point
  motion-vector predictor candidate list**. New `affine_amvp` module
  drives the spec's 9-step process end-to-end on pure-data inputs
  (the CTU walker wires `NeighbourAffineQuery` from the live per-CB
  CPMV grid in a follow-up round):
  - `derive_inherited_affine_mvp_candidate(xCb, yCb, cb_w, cb_h, nb,
    ctx, amvr, num_cp_mv, is_ctu_boundary_above)` — the per-neighbour
    inherited CPMVP wrapper around the round-91
    `affine_merge::derive_inherited_affine_cpmvs`. Applies the
    §8.5.5.7 step-4 / step-5 gates: neighbour available + affine
    (`MotionModelIdc > 0`) + list X first then list Y = 1 − X with
    `DiffPicOrderCnt == 0`. Builds the `NeighbourCpmvSource::SameOrLeftCtu`
    or `::AboveCtuBoundary` variant from the neighbour record (the
    CTU-boundary path reconstructs the two bottom-row sub-block MVs from
    the neighbour's CPMVs using a local §8.5.5.9 driver, mirroring what
    the spec's `MvLX[x][y]` sub-block grid would carry). Every emitted
    CP component is AMVR-rounded (§8.5.2.14 with
    `rightShift = leftShift = AmvrShift`).
  - `derive_constructed_affine_mvp_candidate(top_left, top_right,
    bottom_left, num_cp_mv, amvr)` — the §8.5.5.8 inner derivation
    that emits `availableConsFlagLX = 1` plus the per-CP candidate when
    all `numCpMv` corners are available. Each corner is fed by
    `pick_constructed_corner(&[NeighbourAffineQuery], &ctx)` which walks
    the per-corner cascade (B2/B3/A2 for TL, B1/B0 for TR, A1/A0 for
    BL) and picks the first effectively-available neighbour with a
    POC-matching prediction on list X or Y. Unlike the §8.5.5.6
    *merge* constructed path, §8.5.5.8 reads the neighbour's
    sample-anchor MV directly (`MvLX[xNbTL][yNbTL]`) — translational
    neighbours contribute here.
  - `build_affine_mvp_cand_list(AffineMvpListInputs<'_>)` — §8.5.5.7
    steps 1 – 9 assembled in spec order: inherited A → inherited B
    → constructed full → standalone corners (`nbCpIdx = 2, 1, 0`,
    each replicating one corner's MV across every CP) → temporal MV
    (replicated across every CP) → zero-MV pad to exactly
    `MAX_AFFINE_MVP_CAND == 2` entries. No pruning step is specified
    by §8.5.5.7.
  - `select_affine_mvp(list, mvp_lx_flag)` — eq. 840
    `cpMvpLX[cpIdx] = cpMvpListLX[mvp_lX_flag][cpIdx]`.
  - `derive_final_affine_cpmvs(mvp, mvd_cp)` — eqs. 664 – 667 final
    MV folding with the modular 18-bit `(mvpCp + mvdCp) & (2^18 − 1)`
    wrap and the `>= 2^17 ? − 2^18 : ·` two's-complement unwrap, per
    CP. Produces an `AffineCpmvs` ready for the round-65 sub-block
    MV derivation.

  24 new lib tests covering: translational-neighbour rejection,
  unavailable-neighbour rejection, POC-mismatch rejection, 2-cp + 3-cp
  inherited emission, cross-list (`Y = 1 − X`) fallback,
  AMVR-rounding of components (rightShift = leftShift = AmvrShift), the
  §8.5.5.8 per-corner cascade (translational-neighbour acceptance,
  first-available pick, no-hit default), the §8.5.5.8 4-param vs
  6-param all-corners-required gate, full 6-param constructed
  emission, the 9-step list assembly (inherited-only, constructed
  after one inherited, step-7 single-corner order 2 → 1 → 0, step-8
  temporal replication, zero-pad), step-order dominance (inherited
  takes both slots even when constructed / temporal are available),
  `select_affine_mvp` indexing, `derive_final_affine_cpmvs` per-CP
  MVD folding + two's-complement wrap + 6-param, and the CTU-boundary
  inherited path. End-to-end round-trip test runs the full
  inherited → list → select → final-MV-fold chain. Module total 24
  tests; crate 909 (previously 885).

  The CTU-walker fuse (populating `NeighbourAffineQuery` from the live
  per-CB CPMV grid + the §6.4.4 neighbour-availability table) and
  wiring the §8.5.2.11 temporal MV resolver into the per-CU path
  remain follow-ups.

- Round 114 — **§8.5.2.9 step-5 AMVP history-based (HMVP)
  candidate fill** — the RPL-reference-match filter the round-111
  `build_mvp_cand_list` previously consumed pre-injected. New
  `amvp::derive_hmvp_mvp_candidates(table, ctx, AmvrShift,
  slots_remaining)`:
  - Walks `HmvpCandList[i − 1]` for `i = 1..Min(4, NumHmvpCand)` —
    i.e. `entries[0]`, `entries[1]`, … in **oldest-first** order
    (index 0 = oldest), capped at the first 4 entries. This is the
    *opposite* traversal from the §8.5.2.6 *merge* HMVP walk
    (`HmvpCandList[NumHmvpCand − hMvpIdx]`, newest-first, all
    `NumHmvpCand`), and carries no A1/B1 `sameMotion` prune.
  - For each consulted entry and for each RPL `LY` with `Y = X`
    first then `Y = 1 − X`, admits the entry's LY motion vector when
    that entry's `RefIdxLY` references the same reference picture as
    the current CU's `RefPicList[X][refIdxLX]` — established via POC
    equality (`DiffPicOrderCnt == 0`) against the same
    `AmvpRefContext` the spatial scan uses. Because the inner loop is
    over both lists (not the spatial scan's mutually-exclusive
    `If … Otherwise`), a bi-pred entry whose **both** lists reference
    the current picture contributes *twice*.
  - Each admitted MV is §8.5.2.14 AMVR-rounded; the walk halts at the
    caller's `slots_remaining` (= `MAX_MVP_CAND − numCurrMvpCand`),
    the step-5 `until numCurrMvpCand is equal to 2` cap.
  - New private `AmvpRefContext::hmvp_entry_mvs` helper yields the
    per-list matches in `X`-then-`(1 − X)` order.

  10 new lib tests: oldest-first ordering / RPL mismatch drop /
  opposite-list match / bi-pred-contributes-twice / Min(4,N) cap
  excludes the newest entry / slots_remaining cap / zero-slots /
  empty-table / AMVR rounding / end-to-end feed into
  `build_mvp_cand_list`. Module total 30 amvp tests; crate 876.

  Out of scope (next round): the live §8.5.2.11 temporal Col
  invocation behind the §8.5.2.9 step-3 gate, and the CTU-walker fuse
  that drives a complete non-merge inter `coding_unit()`
  reconstruction (wiring the slice's per-list `RefPicList` POC tables
  into the `AmvpRefContext` resolvers, plus the
  `ph_mvd_l1_zero_flag` / `sym_mvd_flag` / affine-AMVP / BCW
  cascade).

- Round 111 — **§8.5.2.8 / §8.5.2.9 / §8.5.2.10 AMVP luma
  motion-vector-prediction candidate-list derivation** — the decode-side
  process that consumes the round-108 `mvp_lX_flag` / `inter_pred_idc` /
  `ref_idx_lX` and the round-103 `mvd_coding()` `lMvd`. New `amvp`
  module:
  - `derive_spatial_mvp_candidates(xcb, ycb, cb_w, cb_h, mvf, ctx)` —
    §8.5.2.10 spatial scan. The A group walks `A0 = (xCb−1, yCb+cbH)` →
    `A1 = (A0, A0_y−1)`; the B group walks `B0 = (xCb+cbW, yCb−1)` →
    `B1 = (xCb+cbW−1, yCb−1)` → `B2 = (xCb−1, yCb−1)`. Each group picks
    the first effectively-available neighbour whose prediction — list X
    first (eqs. 588 / 590), then list `Y = 1 − X` (eqs. 589 / 591) —
    points at a reference picture with `DiffPicOrderCnt == 0` relative
    to the current CU's `RefPicList[X][refIdxLX]`. Unlike §8.5.2.3
    spatial *merge*, AMVP performs **no** POC scaling — a non-zero POC
    difference disqualifies the neighbour outright. POC matching is
    supplied via an `AmvpRefContext` (the current ref POC + two
    `refIdx → poc` resolver closures the CTU walker wires from its
    slice's `RefPicList`).
  - `round_mv_amvr(mv, AmvrShift)` — §8.5.2.14 eqs. 608 – 610 rounding
    with `rightShift = leftShift = AmvrShift` (signed-magnitude
    requantise; identity at shift 0).
  - `build_mvp_cand_list(spatial, col, hmvp)` — §8.5.2.9 steps 3 – 6:
    the step-3 Col gate (Col consulted only when *not* both A and B
    available with **different** MVs), the step-4 list construction
    (eq. 584 — A first, then B when `mvLXA != mvLXB`, then Col when
    `numCurrMvpCand < 2`), the step-5 HMVP fill (caller pre-filtered),
    and the step-6 zero-MV pad to exactly `MAX_MVP_CAND == 2`
    (eqs. 585 – 587).
  - `select_mvp(list, mvp_lx_flag)` — §8.5.2.8 step 2, eq. 583.
  - `derive_final_mv(mvp, raw_mvd, AmvrShift)` — §8.5.2.1 fold
    `mvLX = mvpLX + (mvd << AmvrShift)`, clipped to `[−2^17, 2^17 − 1]`.

  20 new lib tests: A0-first / A0→A1 fall-through / opposite-list
  (eq. 589) fallback / POC-never-matches unavailable / B0→B1→B2 scan /
  intra-neighbour-skipped; §8.5.2.14 rounding at shift 0 / 2 / 4;
  list assembly across both-distinct (Col suppressed) / both-equal (Col
  admitted) / only-A-then-Col / only-B-then-HMVP / all-zero-pad /
  single-spatial-zero-pad / HMVP-clipped-to-2; select-by-flag;
  final-MV fold + 18-bit clip; and an end-to-end spatial→round→list→
  select→fold flow.

  Out of scope (next round): the live §8.5.2.11 temporal Col invocation
  behind the §8.5.2.9 step-3 gate (the collocated derivation itself is
  shared with the merge path's existing §8.5.2.11/§8.5.2.12 code — only
  the AMVP-specific gate is new and lands here; Col is taken as an
  injected optional candidate for now), the §8.5.2.9 step-5 HMVP
  RPL-reference-match filter, and the CTU-walker fuse that drives a
  complete non-merge inter `coding_unit()` reconstruction (also needs
  the `ph_mvd_l1_zero_flag` / `RefIdxSymL{0,1}` cascade around
  `sym_mvd_flag` and the affine-AMVP / BCW branches).

- Round 108 — **§7.3.10.8 non-merge inter MVP-side syntax
  (`inter_pred_idc` / `sym_mvd_flag` / `ref_idx_lX` / `mvp_lX_flag`)** —
  the four AMVP-side CABAC reads that surround the round-103
  `mvd_coding()` in the MODE_INTER `coding_unit()` else-branch. Adds:
  - `LeafCuReader::read_inter_pred_idc(cb_width, cb_height)` — §9.3.3.9 /
    Table 131 binarisation. When `cbWidth + cbHeight > 12` the two-bin
    form gives `PRED_L0 = 00`, `PRED_L1 = 01`, `PRED_BI = 1`; when the
    sum equals 12 `PRED_BI` is suppressed and a single bin gives
    `PRED_L0 = 0` / `PRED_L1 = 1`. Bin 0's ctxInc is
    `7 − ((1 + Log2(cbWidth) + Log2(cbHeight)) >> 1)` (or 5 at sum 12),
    bin 1's ctxInc is fixed 5 (Table 132). Returns a new
    `leaf_cu::InterPredDir` enum (`PredL0` / `PredL1` / `PredBi`,
    `value()` ⇒ the §7.4.12.4 numeric syntax value).
  - `LeafCuReader::read_sym_mvd_flag()` — Table 132 FL `cMax = 1`,
    one ctx-coded bin (`ctxInc = 0`); §7.4.12.4 symmetric-MVD signalling.
  - `LeafCuReader::read_ref_idx_lx(num_ref_idx_active)` — Table 127 TR
    `cMax = NumRefIdxActive[X] − 1`, bin 0 ctxInc 0, bin 1 ctxInc 1,
    bins 2.. bypass (Table 132). `cMax == 0` (single ref) reads no bins.
  - `LeafCuReader::read_mvp_lx_flag()` — Table 132 FL `cMax = 1`, one
    ctx-coded bin (`ctxInc = 0`); the §8.5.2.8 AMVP candidate index.
  - `SyntaxCtx::{InterPredIdc, SymMvdFlag, RefIdxLx, MvpLxFlag}` + Table
    83 / 86 / 87 / 88 `initValue` / `shiftIdx` arrays, wired through
    `LeafCuCtxs` (`inter_pred_idc` / `sym_mvd_flag` / `ref_idx_lx` /
    `mvp_lx_flag` Vec fields) + `init_with_init_type`. Per Table 51 the
    per-initType slot blocks are `(init_type − 1) * 6` (inter_pred_idc),
    `init_type − 1` (sym_mvd_flag), `(init_type − 1) * 2` (ref_idx_lX),
    and `init_type` (mvp_lX_flag).
  - `ctx::{ctx_inc_inter_pred_idc_bin0, ctx_inc_inter_pred_idc_bin1,
    ctx_inc_sym_mvd_flag, ctx_inc_ref_idx_lx, ctx_inc_mvp_lx_flag}`
    per Table 132.

  9 new lib tests (encoder-mirror round-trips driving the same context
  bundle bin-for-bin): inter_pred_idc two-bin form (all three dirs) +
  single-bin form (sum == 12) + bin-0 ctxInc derivation across
  power-of-two sizes; sym_mvd_flag both init types; ref_idx_lX
  single-ref (no bins) + truncated-unary 0..3 across the ctx/bypass
  boundary + two-ref ctx-bin0-only; mvp_lX_flag all three init types.

  Out of scope (next round): fusing these reads into a complete
  non-merge inter `coding_unit()` walk — needs the §8.5.2.8 / §8.5.2.9
  AMVP MVP-candidate list derivation to consume `mvp_lX_flag`, the
  §7.4.11.6 AMVR shift applied to the round-103 `lMvd`, the
  `ph_mvd_l1_zero_flag` / `RefIdxSymL{0,1}` inference cascade around
  `sym_mvd_flag`, and `inter_affine_flag` / `cu_affine_type_flag` /
  `bcw_idx` / `amvr_flag` for the affine-AMVP and BCW branches.

- Round 103 — **§7.3.10.10 `mvd_coding()` decode syntax + §9.3.3.14
  limited-EGk binarisation** — the spec-conformant CABAC parser for one
  motion-vector-difference structure, the first concrete step against
  the "full mvd_coding" lacks-tail item. Adds:
  - `LeafCuReader::read_mvd_coding()` — decodes the §7.3.10.10 bin
    sequence (`abs_mvd_greater0_flag[0/1]` → `abs_mvd_greater1_flag` per
    non-zero component → `abs_mvd_minus2` + `mvd_sign_flag`) and returns
    the `lMvd[0..1]` pair (eq. 190 `lMvd = greater0 *
    (abs_mvd_minus2 + 2) * (1 − 2*sign)`, with `abs_mvd_minus2` inferred
    −1 when greater1 == 0) packed into a `MotionVector`. Exposed `pub`
    so the still-deferred non-merge inter / affine-AMVP CU paths can
    drive the shared CABAC engine through one structure.
  - `LeafCuReader::read_abs_mvd_minus2()` — the §9.3.3.14 / §9.3.3.6
    *limited* k-th order Exp-Golomb decode (`k = 1`, `maxPreExtLen = 15`,
    `truncSuffixLen = 17`), all bins bypass-coded; handles the escape
    boundary at the 15-bit prefix cap (17-bit truncated suffix).
  - `SyntaxCtx::{AbsMvdGreater0Flag, AbsMvdGreater1Flag}` + Table 110 /
    111 `initValue` / `shiftIdx` arrays (`{14, 44, 51}` / `{45, 43, 36}`,
    3 ctxIdx each, one per initType), wired through `LeafCuCtxs`
    (`abs_mvd_greater0_flag` / `abs_mvd_greater1_flag` Vec fields) and
    `init_with_init_type`.
  - `ctx::ctx_inc_abs_mvd_greater0_flag` / `ctx_inc_abs_mvd_greater1_flag`
    (both fixed 0 per Table 132; the per-initType slot selection follows
    Table 51).

  6 new lib tests: zero-both-components; unit-magnitude (greater1 == 0,
  no `abs_mvd_minus2` bin); mixed zero/non-zero per component; large
  magnitudes round-trip up to the spec's max `|lMvd| = 2^17` (encoder
  mirror drives the same context bundle bin-for-bin); eq. 190 sign
  derivation; and a direct §9.3.3.6 limited-EGk codec round-trip across
  the value range including the escape boundary.

  Out of scope (next round): wiring `read_mvd_coding()` into a full
  non-merge inter CU path (needs §8.5.2.8/§8.5.2.9 AMVP MVP-candidate
  derivation, `ref_idx_lX`, `mvp_lX_flag`, and the §7.4.11.6 AMVR shift
  applied to the parsed `lMvd`); the SbTMVP (§8.5.5.3 / §8.5.5.4) SbCol
  candidate; and the §8.5.5.7 affine-AMVP path (`mvd_coding` × numCpMv).

- Round 100 — **§8.5.5.2 steps 3 – 6 neighbour / corner-selection
  cascade** — the precursor round 94 (§8.5.5.2 steps 7 – 9 list
  assembly) and round 91 (§8.5.5.5 / §8.5.5.6 derivations) deferred.
  This cascade answers which neighbour CBs feed the inherited-A /
  inherited-B candidates and which of the seven A0/A1/A2/B0/B1/B2/B3
  corners are available for the constructed candidates. Adds to the
  `affine_merge` module:
  - `AffineNeighbourPositions` + `affine_neighbour_positions(xcb, ycb,
    cb_w, cb_h)` — §8.5.5.2 step 3 eqs. 674 – 680 sample-location
    derivation (`A0 = (xCb−1, yCb+cbH)`, `A1 = (xCb−1, yCb+cbH−1)`,
    `A2 = (xCb−1, yCb)`, `B0 = (xCb+cbW, yCb−1)`, `B1 = (xCb+cbW−1,
    yCb−1)`, `B2 = (xCb−1, yCb−1)`, `B3 = (xCb, yCb−1)`).
  - `NeighbourBlock` — per-position metadata the CTU walker supplies
    from its per-CB grids: the §6.4.4 `available` flag (queried with
    `checkPredModeY = TRUE`, `cIdx = 0`), `MotionModelIdc[xNbN][yNbN]`,
    `(CbPosX/Y[0][·])`, `CbWidth/Height[0][·]`, `PredFlagLX[xNbN][yNbN]`,
    and `BcwIdx[xNbN][yNbN]`.
  - `MotionModelOpt` — a thin `Default`-providing newtype over
    `MotionModel` (so `NeighbourBlock` can `#[derive(Default)]`); its
    `is_affine()` is the step-4 / step-5 `MotionModelIdc > 0` gate.
  - `NeighbourQuery` — the seven step-3 neighbour blocks bundled.
  - `select_inherited_a` (step 4: scan A0 → A1) + `select_inherited_b`
    (step 5: scan B0 → B1 → B2) — return the FIRST effectively-available
    affine neighbour, short-circuiting at the spec's
    `availableFlagN == FALSE` gate; each emits a `ChosenAffineNeighbour
    { available, slot, block }` carrying the originating
    `AffineNeighbourSlot` and the picked block (its `motionModelIdc` ⇒
    `numCpMv`, `cb_pos` ⇒ `(xNb, yNb)`, `cb_w/cb_h` ⇒ `nbW/nbH`, pred
    flags ⇒ eqs. 681 – 684, `bcw_idx` ⇒ `bcwIdxA`/`bcwIdxB`).
  - `parallel_merge_suppressed` / `effective_available` — the step-2 /
    step-4 / step-5 / step-6 "`xCb >> Log2ParMrgLevel == xNbN >>
    Log2ParMrgLevel && yCb >> Log2ParMrgLevel == yNbN >>
    Log2ParMrgLevel` ⇒ `availableN = FALSE`" suppression (eq. 60
    `Log2ParMrgLevel`), folded into a single per-position effective
    availability used by both the inherited scan and the corner flags.
  - `ConstructedCornerAvailability` + `constructed_corner_availability`
    (step 6) — the seven `availableA0/A1/A2/B0/B1/B2/B3` flags the
    §8.5.5.6 constructed derivation consumes. A2 / B3 are queried fresh
    here; the other five reuse the same `effective_available`
    evaluation the inherited scan saw. Corner availability does NOT
    gate on `MotionModelIdc` (a translational-but-available neighbour
    still contributes a corner MV, even though the affine-only
    inherited scan skips it).
  - `AffineNeighbourCascade` + `derive_affine_neighbour_cascade(xcb,
    ycb, cb_w, cb_h, nbrs, log2_par_mrg_level, sps_affine_enabled_flag)`
    — the steps 3 – 6 driver. `sps_affine_enabled_flag == 0`
    short-circuits to no inherited candidates + all corners
    unavailable (the spec's "When sps_affine_enabled_flag is equal to
    1, ..." gate on steps 4 / 5 / 6).

  This is the missing wiring between the round-91 derivations and the
  round-94 list assembly: the cascade's `inherited_a`/`inherited_b`
  blocks feed `derive_inherited_affine_cpmvs`, and its
  `corner_availability` flags feed
  `derive_constructed_affine_merge_candidates`.

  9 new lib tests: eqs. 674 – 680 position derivation; SPS-disable
  short-circuit; inherited-A picks A0-first then falls through to A1;
  inherited-A unavailable with no affine neighbour; inherited-B B0 →
  B1 → B2 scan order; parallel-merge-level same-cell suppression
  (`Log2ParMrgLevel == 6` suppresses, `== 2` does not); corner
  availability includes translational neighbours that the inherited
  scan skips; per-position corner-flag map; and an end-to-end test
  feeding a cascade-chosen inherited-A block's geometry straight into
  `derive_inherited_affine_cpmvs`.

  Out of scope (next round): the SbTMVP (§8.5.5.3 / §8.5.5.4) `SbCol`
  candidate (needs a per-CB collocated 8×8 motion buffer); the
  §8.5.5.7 affine AMVP candidate list (explicit `mvp_lx_flag` +
  per-CPMV `mvd_coding`); and the CTU-walker wire-up that populates
  `NeighbourQuery` from live per-CB grids and invokes the full
  §8.5.5.2 chain (cascade → inherited/constructed derivations → list
  assembly → `merge_subblock_idx` pick → sub-block MV grid).

- Round 94 — **§8.5.5.2 `subblockMergeCandList` insertion order +
  `merge_subblock_idx` pick** layered on top of the round-91 inherited
  + constructed derivation. Adds to the `affine_merge` module:
  - `MAX_SUBBLOCK_MERGE_CAND` const (== 5 per eq. 85 + the
    §7.4.3.4 "in the range of 0 to 5" bullet).
  - `SubblockMergeCandidateKind` enum tagging each slot with the
    spec's symbolic name (`SbCol`, `InheritedA`, `InheritedB`,
    `Const(K)` for K = 1..6, `Zero`).
  - `InheritedAffineCandidate` — `(available, AffineMergeCandidate)`
    pair matching the spec's `availableFlagA / availableFlagB`
    one-bit + the eqs. 681 – 684 fully-formed candidate record.
  - `SubblockMergeListInputs` — bundle of `MaxNumSubblockMergeCand`,
    `sh_slice_type == B` (eq. 690 / 691 zero-cand `L1` flip),
    `availableFlagSbCol`, the inherited-A + inherited-B records, and
    a borrowed `&ConstructedAffineCandidates`.
  - `SubblockMergeList { count, kinds, cands }` — the assembled list
    with parallel kind + payload arrays (length
    `MAX_SUBBLOCK_MERGE_CAND`); `count` is the visible-slot count
    after step-9 padding.
  - `build_subblock_merge_cand_list(inputs) -> SubblockMergeList` —
    §8.5.5.2 steps 7 – 9 verbatim: SbCol → InheritedA → InheritedB →
    Const1..Const6, each guarded by `availableFlagN && i <
    MaxNumSubblockMergeCand`, then zero-MV padding to
    `MaxNumSubblockMergeCand`.
  - `SubblockMergeList::pick(merge_subblock_idx)` — §8.5.5.2 step 10
    array-index lookup returning `(SubblockMergeCandidateKind,
    AffineMergeCandidate)`.
  - `zero_subblock_merge_candidate(slice_type_b)` — eqs. 686 – 695
    zero-cand record (uni-pred refIdxL1 = -1 on P-slice, bi-pred
    refIdxL1 = 0 on B-slice).

  **No pruning / equality pass.** §8.5.5.2 step 7 is a straight
  ordered append with no compare-against-existing branch; the spec
  is silent on dedup for the sub-block merge list (contrast with
  §8.5.2.4 regular-merge pairwise-average, which is a separate
  explicit index pick rather than a compare loop). This module
  therefore appends without dedup; any future spec amendment adding
  CPMV-equality pruning would slot into the same routine.

  12 new lib tests: `max_num_cand == 0` produces empty list;
  `max_num_cand == 3` with no real candidates emits three Zero
  slots; P-slice vs B-slice zero-cand layout (eqs. 690 / 691 flip);
  canonical SbCol → A → B → Const1 → Const2 (5-slot fill) order;
  SbCol-absent shift; A-absent / B-present case; `max_num_cand = 2`
  short-circuit drops B / Const1..6 / Zero; `max_num_cand` clamp to
  `MAX_SUBBLOCK_MERGE_CAND`; `pick` round-trips slot kind + payload
  in order; `pick` rejects out-of-range; end-to-end test fusing
  derived inherited + derived constructed records and confirming the
  `pick`ed payload flows straight into `affine::derive_subblock_mvs`.

  Out of scope (next round): the §8.5.5.2 step-6 corner-selection
  cascade (B2/B3/A2, B1/B0, A1/A0 driven by per-CB neighbour
  `MotionModelIdc` lookup); the SbTMVP (§8.5.5.3 / §8.5.5.4)
  candidate that fills `SbCol`; the affine AMVP (§8.5.5.7) path; the
  CTU-walker wire-up that loads per-CB CPMV storage + invokes this
  helper.

- Round 91 — **§8.5.5.5 inherited + §8.5.5.6 constructed affine merge
  candidate derivation** in the new `affine_merge` module. Feeds the
  round-65 sub-block MV machinery (`affine::derive_subblock_mvs`) and
  the round-78 PROF refinement (`affine::predict_luma_block_affine_prof`)
  with candidate CPMV records produced either from a single neighbour
  CB's CPMV state (the inherited path) or from per-corner triples
  combining up to four spatial+temporal neighbours (the constructed
  path):
  - `AffineCpRecord` — per-corner record carrying `(available,
    predFlagL0/L1, refIdxL0/L1, mvL0/L1, bcwIdx)`. Mirrors the spec's
    `cpMvLXCorner[k]` / `predFlagLXCorner[k]` /
    `refIdxLXCorner[k]` / `bcwIdxCorner[k]` arrays for
    `k ∈ {0, 1, 2, 3}` ↔ {top-left, top-right, bottom-left,
    temporal-BR}.
  - `AffineMergeCandidate` — per-candidate output carrying per-list
    `(predFlag, refIdx, AffineCpmvs)` + `MotionModelIdc` + `bcwIdx`.
  - `NeighbourCpmvSource::AboveCtuBoundary { mv_bottom_left,
    mv_bottom_right }` + `NeighbourCpmvSource::SameOrLeftCtu { cpmvs
    }` — the §8.5.5.5 `isCTUboundary` split. The CTU-boundary branch
    reads the neighbour's bottom-row sub-block MVs per eqs. 736 – 739
    and forces eqs. 746 / 747 4-parameter similarity even when the
    neighbour was 6-parameter; the regular branch reads the neighbour
    CB's stored CPMVs (`CpMvLX[xNb][yNb]`) per eqs. 740 – 743 and
    takes the eqs. 744 / 745 dHorY/dVerY branch only when
    `MotionModelIdc == 2`.
  - `derive_inherited_affine_cpmvs(geom, source, numCpMv)` — §8.5.5.5
    eqs. 748 – 753 inherited CPMV emission at `(xCb, yCb)`,
    `(xCb + cbWidth, yCb)`, and (for `numCpMv == 3`) `(xCb,
    yCb + cbHeight)`. §8.5.2.14 signed-magnitude round with
    `rightShift = 7`, eqs. 754 / 755 `Clip3(-2^17, 2^17 - 1, ·)`
    final clip.
  - `derive_constructed_affine_merge_candidates(cb_w, cb_h, corners,
    flags)` — §8.5.5.6 six-candidate construction. Const1..4 are the
    3-corner 6-parameter triples (gated by
    `sps_6param_affine_enabled_flag`); Const5 is the 4-parameter (CP0,
    CP1) pair from corners {0, 1}; Const6 is the 4-parameter pair from
    corners {0, 2} with the eq. 811 / 812 diagonal-projection top-
    right derivation. Per-list `(predFlag, refIdx)` gates fire
    independently for L0 + L1. bcwIdx inherits from corner 0
    (Const1/2/3/5/6) or corner 1 (Const4) when both lists materialise,
    else 0.
  - `ConstructedAffineCandidates::{available, cands, count}` —
    parallel `[bool; 6]` availability flags + `[AffineMergeCandidate;
    6]` payloads.

  22 new lib tests cover the §8.5.2.14 rounding edge cases, the
  `Clip3` saturation, every Const1..6 assembly path (`(CP0, CP1,
  CP2)` for Const1, `(CP0, CP1, CP3+CP0-CP1)` for Const2, `(CP0,
  CP3+CP0-CP2, CP2)` for Const3, `(CP1+CP2-CP3, CP1, CP2)` for
  Const4, `(CP0, CP1)` for Const5, the eq. 811 / 812 90° rotation
  for Const6), the "missing corner" / "refIdx mismatch" / "predFlag
  mismatch" short-circuits, bipred bcwIdx inheritance (corner 0 for
  Const1/3/5, corner 1 for Const4), `sps_6param` SPS-gate
  suppression, and the §8.5.5.5 inherited paths for translational-
  collapsed neighbour, 4-param shear neighbour (with the eq. 752 /
  753 third-CP emission via the similarity), and the CTU-boundary
  bullet. One integration test feeds a derived inherited CPMV record
  into `affine::derive_subblock_mvs` to confirm shape compatibility
  with the round-65 pipeline.

  Out of scope: the §8.5.5.2 driver that fuses inherited A / inherited
  B / SbTMVP / Const1..6 + zero-MV pad into `subblockMergeCandList`
  (needs per-CB CPMV storage wired into the CTU walker — a separate
  cross-module change); SbTMVP (§8.5.5.3 / §8.5.5.4) — the SbCol
  candidate (needs per-CB collocated 8×8 motion buffer); the §8.5.5.7
  affine AMVP candidate list (explicit `mvp_lx_flag` + per-CPMV
  `mvd_coding`) — same neighbour-availability rules but different
  output shape.

- Round 78 — **§8.5.6.4 PROF (Prediction Refinement with Optical Flow)**
  per-pixel refinement layered on top of the round-65 affine sub-block
  MC. Round 65 left PROF deferred ("requires gradient-based refinement
  out of scope until a later round"); round 78 wires the full
  §8.5.5.9 + §8.5.6.4 pipeline:
  - `affine::cb_prof_flag_lx(cb_w, cb_h, cpmvs, bipred,
    ph_prof_disabled_flag, rpr_constraints_active)` — the §8.5.5.9
    four-bullets disable gate. Returns `false` on any of
    `ph_prof_disabled_flag == 1`, translational-degenerate CPMVs,
    fallback mode triggered, or RPR active.
  - `affine::derive_prof_diff_mv_array(cb_w, cb_h, cpmvs)` — the
    §8.5.5.9 eqs. 880 – 887 per-pixel diffMvLX array. `sbWidth ×
    sbHeight` row-major entries with `posOffsetX = 6 * dHorX + 6 *
    dHorY`, `posOffsetY = 6 * dVerX + 6 * dVerY`, eqs. 885 / 886
    raw values, §8.5.2.14 signed-magnitude rounding with `rightShift
    = 8, leftShift = 0`, eq. 887 `Clip3(-31, 31)`.
  - `affine::predict_luma_subblock_affine_high_precision(dst_x,
    dst_y, sb_w, sb_h, src, mv, filter_set)` — the §8.5.6.4 input
    helper that produces a `(sbW + 2) × (sbH + 2)` `BitDepth + 6`
    precision predSamplesLXL halo'd block (the 1-sample halo on
    every side supplies the eqs. 955 / 956 gradient neighbours).
    Same separable filter as `predict_luma_subblock_affine` but
    leaves the per-sub-block `(v + 32) >> 6` clamp un-applied.
  - `affine::apply_prof_to_subblock(block, diff_mv, bit_depth)` —
    the §8.5.6.4 refinement. Implements eqs. 955 – 959 verbatim:
    `shift1 = 6`, `gradH[x][y] = (predL[x+2][y+1] >> 6) -
    (predL[x][y+1] >> 6)`, `gradV[x][y] = (predL[x+1][y+2] >> 6) -
    (predL[x+1][y] >> 6)`, `dI = gradH * diffMv[0] + gradV *
    diffMv[1]`, `dILimit = 1 << Max(13, BitDepth + 1)`,
    `sbSamples[x][y] = predL[x+1][y+1] + Clip3(-dILimit,
    dILimit - 1, dI)`.
  - `affine::predict_luma_block_affine_prof(...)` — full-CU driver
    composing `derive_subblock_mvs` + the new HP sub-block MC + the
    new PROF refinement + final 8-bit uni-pred clamp. Bit-identically
    short-circuits to `predict_luma_block_affine` when the
    cbProfFlagLX gate reports `false`.
  On the same round-65 horizontal-shear fixture the PROF-on driver
  reaches PSNR_Y = 53.97 dB vs the PROF-off baseline at 52.32 dB
  (+1.65 dB). Translational-degenerate CPMVs and
  `ph_prof_disabled_flag == 1` and `RprConstraintsActiveFlag == 1`
  paths all collapse to byte-identical replay of
  `predict_luma_block_affine` (the spec's "PROF disabled" branches).
  Coverage adds 11 unit tests + 4 integration tests in `tests/
  round78_prof.rs`; total crate-level tests rose from 775 to 803.
  Affine merge / AMVP candidate list construction, affine sub-block
  chroma MC (§8.5.5.9 eqs. 876 – 879 `mvAvgLX`), and the §8.8.3.4
  sub-block boundary deblock propagation remain deferred.

- Round 65 — **Affine sub-block motion compensation scaffold** per VVC
  §8.5.5.9 (eqs. 847 – 887) + Tables 30 / 31 / 32 (affine-mode luma
  1/16-pel interpolation filters). VVC supports 4-parameter and
  6-parameter affine motion in addition to translational motion;
  rounds 21 – 64 covered only the translational path. Round 65 lands
  the affine decoder primitives a future CTU walker will call once
  affine-flagged CUs come online. New `affine` module exposes:
  - `MotionModel` enum — `Translational` / `Affine4Param` /
    `Affine6Param`, the §7.4.10.5 Table 15 `MotionModelIdc` triple.
  - `AffineCpmvs` — control point MV record (2 CPMVs for
    4-parameter, 3 for 6-parameter); constructors `new_4param` /
    `new_6param`; `is_translational` degeneracy detector.
  - `derive_subblock_mvs(cb_w, cb_h, cpmvs, bipred)` — the §8.5.5.9
    sub-block MV array derivation. Implements eqs. 850 – 875: the
    `(mvScaleHor, mvScaleVer)` base, the four affine partials
    `(dHorX, dVerX, dHorY, dVerY)` with the 4-parameter similarity
    constraint `dHorY = -dVerX, dVerY = dHorX` (eqs. 856 / 857), per
    sub-block centre sampling at `(xPosCb, yPosCb) = (2 + 4*sbIdxX,
    2 + 4*sbIdxY)` (eqs. 870 / 871), §8.5.2.14 `>> 7` signed-
    magnitude rounding, and the eqs. 874 / 875 `Clip3(-2^17,
    2^17 - 1, ·)` final clip. Outputs a `SubblockMvGrid` with
    `numSbX = cbW >> 2` × `numSbY = cbH >> 2` per-4×4 MVs.
  - `fallback_mode_triggered(cb_w, cb_h, cpmvs, bipred)` — the
    §8.5.5.9 eqs. 858 – 867 `fallbackModeTriggered` threshold (bxWX4
    * bxHX4 ≤ 225 under bi-pred or per-axis 165 under uni-pred);
    when triggered the per-sub-block grid collapses to a single
    CU-centre MV per eqs. 868 / 869.
  - `AFFINE_LUMA_FILTER_SET_0` / `_1` / `_2` — Tables 30 / 31 / 32
    (the spec's affine-mode luma 1/16-pel interpolation filter
    families). All three coefficient sets sum to 64 per the
    §8.5.6.3 separable-filter normalisation; Set0's row 0 is the
    integer-pel sentinel, Set1 / Set2 row 0 are non-trivial spec
    filter rows used by §8.5.6.3.2's affine-mode integer-position
    path. `AffineLumaFilterSet::table()` returns the static
    coefficient table.
  - `predict_luma_subblock_affine(dst, dst_x, dst_y, sb_w, sb_h, src,
    mv, filter_set)` — separable 8-tap MC helper for one affine
    sub-block. Picture-edge clamping, `shift1 = 0` for BitDepth 8,
    `shift2 = 6`, §8.5.6.6.2 `(v + 32) >> 6 → u8` uni-pred clamp,
    matching the existing translational `inter::predict_luma_block`
    semantics but with caller-selected affine luma filter table.
    Integer-pel + Set0 fast path collapses to a memcpy.
  - `predict_luma_block_affine(dst, dst_x, dst_y, cb_w, cb_h, src,
    cpmvs, filter_set)` — full-CU driver. Walks the 4×4 sub-block
    grid from `derive_subblock_mvs` and dispatches each sub-block
    through `predict_luma_subblock_affine`. The future CTU walker
    will call this for affine inter CUs.
  - **Headline measurement (zoom fixture):** 6-parameter affine
    reconstructs a synthetically zoomed reference at PSNR_Y =
    **53.75 dB** on a 32×32 CU while the best 5×5 translational MV
    search caps at **42.88 dB** — a **+10.87 dB** improvement.
  - **Headline measurement (shear fixture):** 6-parameter affine
    reconstructs a horizontally sheared reference at PSNR_Y =
    **52.32 dB** while the best 7×7 translational MV search caps at
    **34.88 dB** — a **+17.44 dB** improvement.
  - 14 unit tests in `affine::tests` (filter-table normalisation,
    `MotionModel` ↔ `MotionModelIdc` mapping, identity-CPMV
    degeneracy on both 4 / 6-param paths, shear monotonicity in x and
    y, spec-exact centre-sampling values for a pure horizontal-shear
    4-parameter affine, sub-8×8 floor rejection, fallback threshold
    on a small CPMV delta, filter-set table dispatch, integer-pel
    Set0 copy, translational `predict_luma_block_affine` byte-
    identical to translational MC) + 3 integration tests in
    `tests/round65_affine_subblock.rs` (zoom fixture clears +3 dB
    delta, shear fixture clears +3 dB delta + 25 dB floor, identity
    CPMV byte-identical to translational at int-pel).
  - Deferred to later rounds: affine merge / AMVP candidate list
    construction (§8.5.5.6 / §8.5.5.7 / §8.5.5.8), affine sub-block
    chroma MC (eqs. 876 – 879 `mvAvgLX`), PROF (§8.5.5.10), and the
    affine flag propagation into the §8.8.3.4 sub-block boundary
    deblock.

- Round 64 — **Decoder-side Motion Vector Refinement (DMVR)** per VVC
  §8.5.3.2.4 / §8.5.3.2.5. New `dmvr` module exposes:
  - `dmvr_used_flag(...)` — the §8.5.3.2.4 step-1 gating bullet list
    (SPS/PH flags + merge + bi-pred + symmetric-POC bracketing + STRP
    refs + translational motion + non-subblock merge + no
    CIIP/BCW/WP + block size ≥ 8×8 with `cb_w*cb_h >= 128` + luma
    only).
  - `bilateral_matching_sad(predL0, predL1, w, h)` — the §8.5.3.2.5 BM
    cost (full-grid SAD).
  - `refine_mv_pair(mv_l0_init, mv_l1_init, w, h, predictor)` — 2-pass
    refinement: a 5×5 integer-pel search (`(δx,δy) ∈ {-2..2}²`) using
    the spec's opposite-direction pairing `(MV0 + δ, MV1 − δ)`,
    followed by a 3-point parabolic half-pel pass on each axis
    (clamped to ±½-pel ⇒ ±8 in 1/16-pel units; non-convex
    neighbourhoods skip the refinement).
  - `apply_dmvr(...)` — convenience driver that combines the above
    with a `PlanePairPredictor` adapter over the existing
    `crate::inter::predict_luma_block`.
  - On the symmetric-bipred regression fixture (3 luma planes where L0
    and L1 are shifted by ±1 sample around a hidden "truth" plane,
    integer-pel BM optimum at `δ = (-1, 0)`) DMVR converges to exactly
    that delta and the resulting bi-pred MC reaches PSNR_Y = ∞ dB
    (byte-exact reconstruction of truth), starting from a DMVR-off
    baseline of 52.39 dB on the same 16×16 CU — far past the +1.5 dB
    headline target.
  - 12 unit tests in `dmvr::tests` (gating bullets, BM SAD, parabolic
    estimator edge cases, refinement convergence on a synthetic
    shift, refined-vs-baseline SSE) + 5 integration tests in
    `tests/round64_dmvr.rs` (headline PSNR delta, search-range
    constant, three gate-off cases).

- Round 63 (Goal A) — explicit weighted bi-prediction on the B-slice
  encoder + decoder per VVC §8.5.6.5 eq. 994 + §7.4.7.7
  (`pred_weight_table()`). Rounds 60/61 carried only the §8.5.6.4
  default-average bi-pred form `(predL0 + predL1 + 1) >> 1`. Round 63
  (Goal A) lets the encoder estimate slice-level luma weights/offsets
  from the per-list mean luma offsets to the current source frame and
  emit them as a `pred_weight_table` in the slice header; per-CU it
  then probes BOTH the unweighted and weighted forms and picks the
  lower-SSE one, emitting a 1-bit `use_weighted_bi` selector after
  the BI MVD chain. The decoder mirrors this — reads the WP table
  from the slice header (when present) + reads the per-BI-CU
  selector and dispatches to `weighted_bi` (§8.5.6.5 eq. 994 in
  `((p0 * w0 + p1 * w1 + ((o0 + o1 + 1) << log2WD)) >> (log2WD + 1))`
  with 8-bit clip) or `average_bi` accordingly. New `BSliceHeader`
  field `pred_weight_table: Option<PredWeightTable>` (one luma
  record per list — chroma weighting deferred); new public
  `PredWeightTable` struct with `(log2_weight_denom_y, w_l0_y, w_l1_y,
  o_l0_y, o_l1_y)`. Wire format: 1-bit `wp_present_flag` after the
  existing slice-header tail, followed by `ue(log2_weight_denom_y) +
  se(delta_w_l0) + se(o_l0) + se(delta_w_l1) + se(o_l1)` per the
  spec's "delta from default" representation. Backwards-compatible
  with the round-60/61/62 wire bit-for-bit when `wp_present_flag = 0`
  (one extra zero bit per slice header).
  - On a fade fixture (3-frame B-slice with checker-tile content where
    L0 = curr - 20 and L1 = curr - 40 luma offset, so the unweighted
    average sits 30 luma below curr and any uni-pred sits 20-40 luma
    away) the encoder picks weighted-BI on every block, recovers the
    fade exactly, and reaches PSNR_Y = inf (perfect bit-for-bit
    reconstruction since the chosen prediction matches curr exactly
    and the residual is zero on every block). The headline target
    was ≥ 58 dB.
  - The encoder + decoder also gain a `search_range == 0` opt-out for
    sub-pel ME refinement (the round-59/61 8 + 8 fractional-pel probe
    around the integer-pel best). When a caller passes
    `search_range = 0` to `encode_b_slice` / `encode_p_slice`, the
    encoder now skips both the integer-pel full-search AND the
    sub-pel refinement (previously the sub-pel probe still ran). This
    isolates the new weighted-BI test from sub-pel filter ringing on
    sharp tile boundaries and makes `search_range = 0` mean exactly
    "no motion search, MV = MVP". The round-58/59/60/61/62
    regressions all use `search_range = 8` so this is a no-op for
    them.
  - 5 new unit tests in `encoder_inter::tests` (slice header round-
    trip with WP set, default-shape WP equals simple average across
    `log2_wd ∈ 0..=5`, constant-offset weighted-BI recovers target,
    estimator returns `None` when means match, estimator picks
    per-list mean offsets) + 3 new integration tests in
    `tests/round63_weighted_bipred.rs` (fade fixture clears 58 dB,
    no-fade fixture leaves WP off and remains compatible with
    round-60/61/62 wire, decoder byte-identical roundtrip on the
    weighted-BI path).

- Round 63 (Goal B) — chroma sub-pel motion compensation for the
  P-slice and B-slice encoder + decoder
  (`encoder_inter::encode_p_slice_multi_ref` /
  `encoder_inter::encode_b_slice_multi_ref` and the matching
  `decode_*` calls). Rounds 58/60/61 carried luma 8-tap sub-pel MC
  (§8.5.6.3.2 Table 27) but the chroma planes were passed through from
  L0[0] unchanged. Round 63 wires the §8.5.6.3.4 4-tap chroma
  interpolation filter (Table 28) so chroma half-pel + quarter-pel
  positions get spec-correct interpolation, reusing the luma 1/16-pel
  MV (predict_chroma_block applies the 4:2:0 mapping internally —
  chroma 1/32-pel offset is `mv & 31`, integer chroma offset is
  `mv >> 5`). New `encoder_inter::mc_predict_chroma_subpel` /
  `mc_predict_chroma_subpel_bi` helpers wrap the existing
  `crate::inter::predict_chroma_block` with the same `(cx, cy)`-folded
  source-position derivation that `mc_predict_subpel` uses for luma.
  The P-slice, B-slice {L0, L1, BI} dispatches now write
  motion-compensated Cb + Cr into `rec.cb` / `rec.cr` instead of the
  L0[0] pass-through; the decoder mirrors this so encoder + decoder
  chroma are byte-identical. Wire format unchanged (no new bins —
  chroma reuses the per-CU luma MVs already on the wire).
  - On a half-pel translation fixture (band-limited horizontal
    sinusoid in luma + chroma at different frequencies, 64×64 luma
    with 32×32 4:2:0 chroma) the P-slice path reaches PSNR_Cb =
    49.96 dB / PSNR_Cr = 50.39 dB while luma still hits the round-59
    half-pel ceiling at PSNR_Y = 51.57 dB. Both chroma channels clear
    the 45 dB headline target with ~5 dB of headroom. The B-slice
    path on the same fixture (with matched references so BI
    degenerates to uni-pred) hits the same chroma quality.
  - 4 new unit tests in `encoder_inter::tests` (zero-MV chroma MC is
    identity, integer-MV chroma MC translates the block exactly,
    half-pel chroma MC preserves a constant DC plane across all 32×32
    fractional positions, BI chroma helper averages per-list
    predictions per §8.5.6.4) + 5 new integration tests in
    `tests/round63_chroma_subpel.rs` (P-slice half-pel chroma ≥ 45 dB,
    P-slice chroma decoder byte-identical, B-slice half-pel chroma
    ≥ 45 dB, constant-chroma plane preserved through sub-pel,
    integer-pel chroma recovers perfectly).

- Round 62 — multi-reference DPB on the P-slice and B-slice
  encoder + decoder (`encoder_inter::encode_p_slice_multi_ref` /
  `encoder_inter::decode_p_slice_multi_ref` /
  `encoder_inter::encode_b_slice_multi_ref` /
  `encoder_inter::decode_b_slice_multi_ref`). Rounds 58/60/61 carried
  a SINGLE reference per list; round 62 extends each list to hold up
  to `MAX_REF_PICS = 4` pictures (matches the mainstream profile
  constraint in §A.4; the wire-side truncated-unary encoding scales
  to whatever active count the slice header advertises so the
  constant is the encoder/test ceiling, not a wire-format limit). The
  slice header now carries real `num_ref_idx_l0_active_minus1` and
  (for B) `num_ref_idx_l1_active_minus1` values (§7.4.4.2); per-CU
  `ref_idx_l0` / `ref_idx_l1` are emitted as truncated-unary
  (§9.3.3.7 / Table 132 — collapsed to bypass coding for the scaffold,
  matching the round-58/60 mvd "all bypass for the magnitude"
  pattern) with `cMax = num_active - 1`. Encoder ME now iterates every
  candidate reference in each list, runs the round-58 integer-pel SAD
  full search plus round-59 sub-pel refinement against each
  (§8.5.6.3.2 Table 27 8-tap luma filter), and picks the cheapest-SAD
  reference index per list before the existing Lagrangian RDO over
  `{L0, L1, BI}` runs for B-slices. Single-ref `encode_p_slice` /
  `encode_b_slice` / `decode_p_slice` / `decode_b_slice` are now thin
  wrappers over the multi-ref variants; the round-58/60 single-ref
  wire is bit-for-bit unchanged. `PreparedCu::InterPSlice.ref_idx`
  and `PreparedCu::InterBSlice.ref_idx_l{0,1}` now carry the actual
  selected index (previously always 0). Weighted bi-pred and
  chroma sub-pel MC remain deferred.
  - On a 3-frame P-slice fixture (I, P, current) where the current
    frame matches frame 0 better than frame 1, the encoder selects
    `ref_idx=1` (frame 0) on every block and reconstructs to
    PSNR_Y = 58.41 dB (vs. the L0[0]-only path at substantially
    worse PSNR). On a 4-frame B-slice fixture with 2 refs in each
    list (L0=[-2 px, -4 px], L1=[+2 px, +4 px], current = un-shifted)
    the multi-ref-aware RDO splits the translation between L0[0]
    and L1[0] for an exact BI average (PSNR_Y = inf). The round-58
    single-ref 4-px P-slice regression holds at 78.23 dB; a forced
    `ref_idx > 0` fixture (noisy L0[0], perfect L0[1]) round-trips
    byte-identically with PSNR_Y = inf. Multi-ref + sub-pel still
    reaches the round-59 quarter-pel ceiling at 52.39 dB.
  - 3 new unit tests in `encoder_inter::tests` (truncated-unary
    `ref_idx` round-trip across all sizes, single-active-list emits
    no bins, cap clamping) + 6 new integration tests in
    `tests/round62_multi_ref_dpb.rs` (3-frame P-slice prefers
    better ref ≥ 50 dB, 4-ref B-slice ≥ 50 dB, single-ref
    regression ≥ 78 dB, `ref_idx > 0` forced round-trip ≥ 70 dB,
    multi-ref sub-pel ≥ 48 dB, B-slice multi-ref byte-identical
    decoder roundtrip).

- Round 61 — sub-pel motion estimation on the B-slice
  (bi-prediction) encoder + decoder
  (`encoder_inter::encode_b_slice` / `encoder_inter::decode_b_slice`).
  Round 60 added the B-slice scaffold with integer-pel ME only. Round
  61 extends each per-list ME with the same two-stage refinement
  round 59 added to the P-slice path: after the integer-pel SAD full
  search, probe 8 half-pel neighbours through the §8.5.6.3.2 Table 27
  8-tap luma filter (`hpelIfIdx == 0`) via `predict_luma_block`, then
  8 quarter-pel neighbours around the best half-pel candidate. Both
  L0 and L1 lists are refined independently; the RDO over
  `{L0-only, L1-only, BI}` then runs with each list's MV at
  1/16-pel precision. Bi-pred reconstruction is still the §8.5.6.4
  simple average `pred = (predL0 + predL1 + 1) >> 1` (weighted
  bi-pred remains deferred). The decoder is unchanged on the wire
  side — `mc_predict_subpel` is the single per-list MC path and
  already handles sub-pel MVs. Multi-reference DPB (more than one
  picture per list), chroma sub-pel MC, and weighted bi-pred remain
  deferred.
  - On a half-pel B-slice translation fixture with matched
    references (`ref_l0 == ref_l1` so BI degenerates to uni-pred)
    PSNR_Y reaches 51.57 dB (matching the round-59 P-slice
    half-pel ceiling). On a ¼-pel B-slice translation fixture
    PSNR_Y reaches 52.39 dB. On a split-translation fixture
    (L0=+2 px / L1=-2 px with the current frame mid-way) the RDO
    picks BI and reconstructs the current frame essentially exactly
    (PSNR_Y = inf). The round-60 4-px integer-pel B-slice fixture
    still hits 78.23 dB (no regression).
  - 5 new integration tests in `tests/round61_bslice_subpel.rs`
    (half-pel B ≥ 50 dB, quarter-pel B ≥ 48 dB, BI-split-translation
    ≥ 50 dB with byte-identical decode roundtrip, integer-pel
    B-slice regression ≥ 70 dB, sub-pel B-slice decoder
    byte-identical).

- Round 60 — B-slice (bi-prediction) encoder + decoder scaffold
  (`encoder_inter::encode_b_slice` / `encoder_inter::decode_b_slice`).
  The B-slice path mirrors the round 58 / 59 P-slice path but threads
  TWO reference lists (L0 + L1, one picture per list in this round).
  For each 4×4 luma block the encoder runs integer-pel full-search
  SAD against both refs independently (§7.4.7.3 — MVP derivation
  runs per list), forms three candidate predictions (L0-only,
  L1-only, BI), and picks the cheapest via Lagrangian SSE + small
  per-mode bias. Bi-prediction reconstruction is the §8.5.6.4
  simple average `pred = (predL0 + predL1 + 1) >> 1` (weighted
  bi-pred is deferred). The slice header carries
  `num_ref_idx_l0_active_minus1` AND `num_ref_idx_l1_active_minus1`
  per §7.4.4 with `slice_type == B`. On the wire the per-CU
  `inter_pred_idc` per §7.4.7.2 is bypass-coded as `{bi_flag, list}`
  (PRED_L0, PRED_L1, PRED_BI); per-active-list MVDs reuse the
  round-58 EG1 `abs_zero_flag + magnitude + sign` shape. A custom
  `OXAV_VVC_BSLIC` magic-prefixed wire chunk wraps the slice-header
  bit prelude + CABAC payload; `decode_b_slice` is the matching
  in-crate decoder. On a 4-px translation fixture with both refs
  pointing at the same picture the B-slice degenerates to P-slice
  quality (PSNR_Y = 78.23 dB); on a split-translation fixture
  (L0=+2, L1=-2) the RDO picks the better uni-pred path and reaches
  54.15 dB matching the corresponding P-slice. `PreparedCu` gains
  the `InterBSlice` variant alongside `InterPSlice`.
  - Multi-reference DPB (more than one picture per list) is
    deferred; sub-pel ME on the B-slice path is deferred to round
    61 (integer-pel ME only here); chroma sub-pel MC and weighted
    bi-pred remain deferred.
  - 3 new unit tests in `encoder_inter::tests` (B-slice header
    round-trip, `inter_pred_idc` round-trip across all three
    enumerants, `average_bi` matches §8.5.6.4) + 5 new integration
    tests in `tests/round60_bslice_basic.rs` (same-refs degenerate
    to P-slice ≥ 35 dB, split-translation reaches at-least-P-slice
    PSNR, encoder/decoder byte-identical roundtrip, P-slice 78 dB
    regression holds, no-motion zero-residual roundtrip).

- Round 59 — sub-pel motion compensation for the P-slice
  encoder + decoder (`encoder_inter::encode_p_slice` /
  `encoder_inter::decode_p_slice`). The integer-pel SAD full search
  from round 58 is now followed by a two-stage refinement:
  8 half-pel offsets around the integer-pel best, then 8 quarter-pel
  offsets around the half-pel best. All sub-pel candidates are
  evaluated through the spec §8.5.6.3.2 Table 27 8-tap luma
  interpolation filter (`hpelIfIdx == 0`) via the existing
  `crate::inter::predict_luma_block`. The on-wire `MvdLX` magnitudes
  per §7.4.7.2 / §9.3.3.7 now carry 1/16-luma-sample units (¼-pel
  ⇒ |mvd|=4, half-pel ⇒ 8, full-pel ⇒ 16); the CABAC schema is
  unchanged (bypass `abs_zero_flag` + EG1 magnitude + sign). The
  decoder reproduces the encoder's reconstruction byte-for-byte
  even at fractional MVs. On the round-58 4-px integer-pel
  translation fixture, PSNR_Y holds at 78.23 dB (no regression);
  on a band-limited oversampled fixture, ½-pel reconstructs to
  51.6 dB and ¼-pel to 52.4 dB. AMVR, `hpelIfIdx` selection, the
  full 1/16-pel exhaustive search, and chroma sub-pel MC are
  deferred to later rounds (chroma stays pass-through from the
  reference per the round-58 scaffold).
  - 6 new tests in `encoder_inter::tests` (half-pel +
    quarter-pel PSNR floors, integer-pel regression, byte-identical
    decoder roundtrip at sub-pel MVs, sub-pel refinement returns
    integer optimum when SAD already 0, MVD round-trip sub-pel
    magnitudes).
  - 4 new integration tests in `tests/round59_subpel_basic.rs`
    (half-pel ≥ 30 dB, quarter-pel ≥ 30 dB, integer-pel
    regression ≥ 70 dB, sub-pel decoder byte-identical).

- Round 58 — inter-frame P-slice encoder + decoder scaffold
  ([`encoder_inter::encode_p_slice`] / [`encoder_inter::decode_p_slice`]).
  Single-reference DPB (one L0 picture), integer-pel full-search motion
  estimation (`±N` SAD on 4×4 luma blocks per VVC §7.4.10 minimum-PU
  size), spatial MVP picker (left → above → zero per §7.4.7.3),
  per-block CABAC bin emit covering `cu_skip_flag` (§7.4.10),
  `general_merge_flag` (§7.4.10), `inter_pred_idc` (PRED_L0,
  bypass), `ref_idx_l0` (single ref → 0), `mvd_coding(mvd_x, mvd_y)`
  (§7.4.7.2 / §9.3.3.7 — bypass `abs_zero_flag` + EG1 magnitude +
  `mvd_sign_flag`), `tu_y_coded_flag` (§7.4.10), and luma residual
  coefficients via the existing
  `crate::residual_enc::encode_tb_coefficients`. A custom
  `OXAV_VVC_PSLIC` magic-prefixed wire chunk encapsulates the
  slice-header bit prelude (`slice_type` / `slice_pic_order_cnt_lsb`
  per §7.4.4.2.2 / `num_ref_idx_l0_active_minus1` / `slice_qp_delta`)
  + the per-block CABAC payload; `decode_p_slice` is the matching
  in-crate decoder. Achieves PSNR_Y 78.23 dB on the 4-px horizontal
  translation fixture; encoder + decoder roundtrip is bit-identical.
  - Sub-pel / fractional MVs deferred to round 59.
  - Bi-pred and B-slice plumbing deferred (PRED_L0 only).
  - Multi-reference DPB deferred (one L0 picture only).
  - Wire format is in-crate (not Annex B NAL); the full
    `encode_idr_with_residuals_cfg` IDR pipeline does not yet thread
    multi-frame DPB plumbing.
  - 9 new tests in `encoder_inter::tests` + 4 integration tests in
    `tests/round58_pslice_basic.rs` (translation PSNR ≥ 35 dB,
    no-motion roundtrip, byte-identical encoder/decoder roundtrip,
    synthetic moving-square 2-frame fixture).

- Round 57 — MTT TT picker RDO (opt-in via `EncoderConfig::enable_mtt_tt_picker`),
  parallel to round 56's BT picker. For each 64×64 candidate CU the picker
  additionally evaluates `TT_VERT` (1:2:1 three-column 16×64 / 32×64 / 16×64
  split) and `TT_HORZ` (1:2:1 three-row 64×16 / 32×16 / 64×16 split) per VVC
  §7.3.10.4 / §7.4.10.4 and picks the lowest-cost option on
  `cost = SSE_Y + λ·bits` over the union `{leaf, BT_VERT, BT_HORZ,
  TT_VERT, TT_HORZ}` when both flags are on. The chosen sub-CUs route
  through the same `prepare_leaf_cu` / `emit_tu_with_cbf` /
  `accumulate_deblock_cus` / `record_cu_into_map` paths as BT-split
  sub-CUs (new `PreparedCu::TtSplit` variant; `tt_parent_dims` recovers
  the parent dim from any sub-CU's leaf dim × 4 along the split axis).
  The wire-side syntax emit reuses the existing round-55
  `crate::syntax_enc::encode_coding_tree_tt_split` helper, which emits
  `split_cu_flag = 1`, `split_qt_flag = 0`, `mtt_split_cu_vertical_flag`,
  `mtt_split_cu_binary_flag = 0`, then the three child sub-CUs.
  - Encoder-only change; decoder TT syntax was already parseable per
    round 55.
  - Default `enable_mtt_tt_picker = false` reproduces the round-56
    bitstream byte-for-byte.
  - On a 3-stripe vertical fixture with thin (16-col) outer stripes at
    QP 32, the TT picker drops leaf-only SSE from 2576 to 0 (perfect
    reconstruction, vs. PSNR_Y 56.17 dB baseline).
  - 6 new tests in `encoder_pipeline::tests`.

## [0.0.6](https://github.com/OxideAV/oxideav-h266/compare/v0.0.5...v0.0.6) - 2026-05-09

### Other

- round 56 — MTT BT picker RDO (opt-in) + multi-row CU neighbour tracking
- round 55: forced QT split for 128×128 CTBs + MTT BT/TT split syntax
- round 54: wire round-53 helpers into encoder pipeline + SAO merge-flag CABAC emit
- round 53: rustfmt fixup
- round 53: alf_luma_clip_idx joint coeff/clip RDO + chroma SAO merge (opt-in)
- round 52 — coding_tree() / coding_unit() syntax shells + per-CU cu_qp_delta emit
- round 51 — explicit tu_*_coded_flag CABAC emit + chroma APS / CC-ALF APS RDO trade-off
- round 50 — chroma SAO RDO + apply (Cb / Cr) + per-picture CABAC bin cost in the APS-vs-fixed RDO
- round 49 — chroma residual emit (forward DCT + flat quant + CABAC for Cb / Cr)
- round 48 — per-class luma ALF Wiener design + APS-vs-fixed picture-bits trade-off
- round 47 — encoder ALF luma APS design + APS-signalled-set RDO
- round 46 — ALF wired end-to-end through SPS, PH and per-CTU CABAC
- round 45 — ALF per-CTU CABAC syntax emit/decode + ALF APS RBSP emit
- round 44 — encoder primary chroma ALF on/off + alt-filter RDO
- round 43 — CC-ALF integration into the IDR encoder pipeline
- round 42 — encoder CC-ALF per-CTB filter-selection RDO
- round 41 — encoder ALF filter-set RDO over all 16 fixed filter sets
- round 40 — GPM (geometric partitioning) decoder + AMVR helpers + encoder ALF RDO
- drop stale REGISTRARS / with_all_features intra-doc links
- drop needless &src re-borrow at sao_decide_picture call
- drop dead `linkme` dep
- h266 r35: residual emit + SAO encoder + IDR pipeline (PSNR ≥ 30 dB)
- auto-register via oxideav_core::register! macro (linkme distributed slice)

### Added

- **Round 56 — MTT BT picker RDO (opt-in) + multi-row CU neighbour tracking for §9.3.4.2 ctxInc** — closes the two long-deferred encoder + decoder gaps from round 55: (a) the `encode_coding_tree_bt_split` syntax helper landed in r55 was unreachable from `encode_idr_with_residuals` (the picker stayed leaf-or-QT-only); (b) `TreeWalker.nbrs.left/above_avail` were hard-coded `false` regardless of CTU position, biasing every `split_cu_flag` / `split_qt_flag` / `mtt_split_*` ctxInc derivation. **#2 BT picker (opt-in via new `EncoderConfig::enable_mtt_bt_picker`)**: for every full 64×64 luma CU candidate the encoder now evaluates three options — `Leaf` (one 64×64 TB), `BT_VERT` (two 32×64 sub-CUs), `BT_HORZ` (two 64×32 sub-CUs) — and picks the lowest-cost option per `cost = SSE_Y + λ * bits` (`bits` includes the `split_cu_flag` / `split_qt_flag` / `mtt_split_*` syntax bins via a fresh `measure_cu_bits` pass plus the residual coefficient bins). The picker uses `prepare_luma_tb` / `prepare_chroma_tb` extended to take independent `n_tb_w` / `n_tb_h` (was square-only) so non-square TBs run through the existing `forward_dct_ii_2d` (already non-square-capable) + `quantize_tb_flat` (already non-square-capable when both dims are powers of two) pipeline. New `PreparedCu` enum (`Leaf` / `BtSplit { dir, cqt_depth, mtt_depth, sub_a, sub_b }`) replaces the per-CTU flat `Vec<PreparedLumaTb>` so the second-pass CABAC walk can recurse into BT splits via the new `emit_prepared_cu` helper which dispatches to `encode_coding_tree_bt_split` (round-55) for split CUs and `encode_coding_tree_leaf_iframe` for leaves. The picker's `region_sse_y` measures luma SSE inside the candidate region; restoring the chosen option's reconstruction (luma + Cb + Cr) is done from a snapshot taken before each trial. Default `enable_mtt_bt_picker = false` keeps the round-55 wire stream byte-for-byte. **#4 Multi-row CU neighbour tracking**: new `coding_tree::CuNeighbourMap` is a picture-wide grid of CU descriptors (`cb_w`, `cb_h`, `cqt_depth`) at 4-sample granularity. `TreeWalker::with_neighbour_map(map)` (and `with_neighbour_map_rebased(map, base_x, base_y)` for the per-CTU walker which operates in CTU-local coords) wires the map into the §9.3.4.2 ctxInc derivations: `ctx_inc_split_cu_flag` reads `(left_avail, above_avail, cb_height_left, cb_width_above)` from the map (was `(false, false, 0, 0)` round-55), `ctx_inc_split_qt_flag` reads `(cqt_depth_left, cqt_depth_above)`, and `ctx_inc_mtt_split_cu_vertical_flag` reads the same six fields. Each leaf CU's commit inserts its descriptor into the map so look-ups inside the same CTU see siblings emitted earlier in the walk; cross-CTU look-ups see the previous CTU's right-edge / bottom-edge CUs. The decoder side mirrors the encoder: `CtuWalker` carries a `CuNeighbourMap` populated as each CTU's `decode_ctu_partitions` runs through the rebased walker. Encoder pipeline mirrors via the same struct (named `CuStateMap` to keep encoder-only types out of the public `coding_tree` API surface) — `cu_map` is the read-only snapshot the current CTU sees, `cu_map_write` accumulates this CTU's writes, both committed at end-of-CTB so siblings inside the same CTB don't race the spec's neighbour-availability rules. New tests cover (a) `round56_default_config_matches_round55` — both flags off produces a byte-identical bitstream + reconstruction to `encode_idr_with_residuals`; (b) `round56_mtt_bt_picker_runs_and_clears_psnr_floor` — BT picker on a 64×64 gradient runs to completion + clears the round-55 30 dB luma floor; (c) `round56_mtt_bt_picker_improves_sse_on_horizontal_edge` — synthetic 128×128 frame with a horizontal edge at every 32-line midpoint sees the BT_HORZ split picked: SSE_Y goes from 1024 (leaf-only baseline) to 0 (BT picker on), PSNR_Y from 60.17 dB to ∞; (d) `round56_cu_state_map_round_trips_descriptor` — encoder map insert + lookup round-trips a 32×64 CU descriptor; (e) `round56_build_tree_neighbours_packs_descriptors` — picture-edge default + populated-neighbour cases pack the descriptor correctly; (f) `round56_neighbour_state_drives_split_cu_ctx_inc` — `ctx_inc_split_cu_flag` returns 6 for picture-edge defaults vs 8 when both neighbours are smaller, demonstrating the new ctxInc accuracy; (g) `round56_multi_ctb_neighbour_state_runs_to_completion` — 256×128 multi-CTB encoder pipeline run completes + clears 30 dB; (h) `cu_neighbour_map_round_trips_descriptor` — public `CuNeighbourMap::neighbour_state` packs the six-field tuple correctly; (i) `tree_walker_populates_neighbour_map_on_leaf` — `TreeWalker::with_neighbour_map` inserts each emitted leaf into the map; (j) `tree_walker_rebased_inserts_picture_absolute` — rebased variant adds `(base_x, base_y)` to inserts so per-CTU walkers populate the picture-absolute map correctly.
- **Round 55 — forced QT split for 128×128 CTBs + MTT BT/TT split syntax + ctxIdx tables 61 / 62 + §9.3.4.2.3 ctxInc** — closes the long-deferred §7.3.11.4 spec-shape gap from round 52: every 128×128 CTB on the wire now correctly emits `split_cu_flag = 1` + `split_qt_flag = 1` ahead of its four 64×64 sub-CU shells (round 52 silently elided this and treated each TB as a root CU, which violated the spec because `MaxTbSizeY = 64 < CtbSizeY = 128`). New `tables::SyntaxCtx::MttSplitCuVerticalFlag` (Table 61, 15 ctxIdx — 5 per initType per Table 51) + `MttSplitCuBinaryFlag` (Table 62, 12 ctxIdx — 4 per initType) wire the §9.3.2.2 init values into the existing `init_contexts` plumbing. New `ctx::ctx_inc_mtt_split_cu_vertical_flag` implements the §9.3.4.2.3 derivation (asymmetric BT/TT allowance → ctxInc 4 / 3, otherwise the eq. 1553 / 1554 dA / dL aspect-ratio compare against the L / A neighbours), and `ctx::ctx_inc_mtt_split_cu_binary_flag` implements the Table 132 closed form `2 * mtt_split_cu_vertical_flag + (mttDepth <= 1 ? 1 : 0)`. `coding_tree::TreeCtxs` gains `mtt_split_vertical` + `mtt_split_binary` arrays initialised from the new tables; the existing `TreeWalker` MTT split path now reads these bins through their proper contexts (was bypass — a round-49 placeholder). New `syntax_enc::encode_coding_tree_bt_split(enc, ctxs, cb_w, cb_h, nbrs, cqt_depth, mtt_depth, dir, body)` emits the four-flag preamble (`split_cu_flag = 1`, `split_qt_flag = 0`, `mtt_split_cu_vertical_flag` per `MttSplitDir`, `mtt_split_cu_binary_flag = 1`) followed by two equal-size sub-block closure invocations; `encode_coding_tree_tt_split` is the TT skeleton (same preamble but `binary_flag = 0` and three sub-blocks at the 1:2:1 ratio). Decoder duals: `decode_coding_tree_split_qt_flag`, `decode_coding_tree_mtt_split_vertical_flag`, `decode_coding_tree_mtt_split_binary_flag`. `encode_coding_quadtree_split` is now wired into `encode_idr_with_residuals` for every 128×128 CTB whose actual extent fully covers the 128×128 region (the picture-edge non-cover case keeps the round-52 single-leaf path); the body closure receives `(enc, ctxs)` so callers can recurse into `encode_coding_tree_leaf_iframe` per quadrant without the `TreeCtxs` borrow ping-pong. Round-55 encoder RDO picker stays leaf-or-no-split for the picture pipeline (TT picker is round-56+); the BT / TT syntax + parse helpers are unit-tested in isolation. Existing round-51 / round-52 CBF + cu_qp_delta round-trip tests updated to consume the forced QT split flag pair (`split_cu_flag = 1` + `split_qt_flag = 1`) ahead of each 128×128 CTB's four 64×64 leaf-CU shells. New tests cover (a) `ctx::tests::mtt_split_cu_vertical_flag_basic` — every branch of §9.3.4.2.3; (b) `ctx::tests::mtt_split_cu_binary_flag_basic` — Table 132 closed form for the four `(vertical_flag, mtt_depth)` combinations; (c) `tables::tests::mtt_split_context_table_lengths` — Table 61 / 62 transcription length sanity (15 / 12 entries); (d) `syntax_enc::tests::coding_tree_bt_split_vertical_round_trips` + `_horizontal_round_trips` — encoder writes the four-flag BT preamble + 2 sub-blocks, decoder reads each back through the matching helper; (e) `syntax_enc::tests::coding_tree_tt_split_vertical_round_trips` — TT skeleton round-trips with the 1:2:1 sub-block ratios; (f) `round55_forced_qt_128x128_reconstruction_psnr_matches_baseline` — 128×128 gradient at QP=26 reconstructs at PSNR_Y ≥ 30 dB (the round-52 baseline floor); (g) `round55_forced_qt_128x128_qp0_high_psnr` — QP=0 round-trip clears 40 dB on the same fixture, confirming the forced QT split adds no reconstruction divergence.
- **Round 54 — wire round-53 helpers into the encoder pipeline + SAO merge-flag CABAC emit pass** — `EncoderConfig` gains two opt-in flags: `enable_alf_clip_rdo` (runs `design_clip_rdo_for_luma_aps` after the per-class luma ALF design and packs the result through `build_per_class_luma_alf_aps_data_with_clip` so the wire APS carries `alf_luma_clip_flag = 1` + the per-tap `alf_luma_clip_idx[ filtIdx ][ j ]` block when at least one tap wins), and `enable_chroma_sao_merge` (runs `apply_chroma_sao_merge` after the per-CTB chroma SAO RDO and emits `sao_merge_*_flag` CABAC bins ahead of the per-CTB SAO syntax for every CTB the merge map flagged). Both default to `false` so the pipeline is wire-identical to round 53 unless callers opt in. New `encode_idr_with_residuals_cfg(src, qp, cfg)` + `encode_idr_with_qp_picker_cfg(src, slice_qp_y, cfg, picker)` expose the EncoderConfig path; the existing `encode_idr_with_residuals` / `encode_idr_with_qp_picker` thin-wrap through with default flags. New `sao_syntax::encode_sao_ctb(enc, ctxs, cfg, sao_pic, merge_map, rx, ry, left_avail, up_avail)` is the encoder mirror of `decode_sao_ctb` per §7.3.11.3 + §9.3.4.2.1 (Table 124 ctxIdx): it consumes the encoder-RDO-picked `SaoCtbParams` + `SaoMergeChoice` and walks the same syntax order the decoder reads — `sao_merge_left_flag` (ctx 0, when `rx > 0 && leftCtbAvailable`), `sao_merge_up_flag` (ctx 0, when `ry > 0 && !left && upCtbAvailable`), then the per-component `sao_type_idx_*` (bin 0 ctx 0, bin 1 bypass) → `sao_offset_abs[]` (TR bypass) → `sao_offset_sign_flag[]` (FL bypass for BO, inferred for EO) → `sao_band_position[]` (FL5 bypass for BO) / `sao_eo_class_*` (FL2 bypass for EO). `recover_raw_offsets` inverts eq. 153 to recover the raw `(abs, sign)` pair from the bit-depth-scaled `SaoOffsetVal[]` array. Encoder-side SPS now flips `sps_sao_enabled_flag = 1` only when `enable_chroma_sao_merge` is on; the matching PH `ph_sao_chroma_enabled_flag = 1` lands in the `AlfPhChain`. SH parser closes the long-deferred §7.4.8 inference: when `sps_sao_enabled_flag && pps_sao_info_in_ph_flag` the SH does not transmit `sh_sao_*_used_flag` and both values are inferred from the matching `ph_sao_*_enabled_flag` (the `PhState` carries the new `ph_sao_luma_enabled_flag` / `ph_sao_chroma_enabled_flag` fields). New tests cover (a) `round54_default_config_matches_round53` — both flags off produces a byte-identical bitstream + reconstruction to `encode_idr_with_residuals`; (b) `round54_alf_clip_rdo_runs_and_does_not_regress` — high-contrast vertical edge IDR runs through the clip RDO path + clears the round-50 30 dB luma floor; (c) `round54_chroma_sao_merge_runs_and_emits_extra_bits` — chroma noise IDR with the flag on produces a strictly-larger bitstream than the no-SAO baseline (SAO PH bits + per-CTB SAO syntax) + clears the round-50 chroma 57 dB floor; (d) `round54_chroma_sao_merge_fires_on_flat_chroma_row` — 4-CTB-wide flat chroma row exercises the merge-left RDO path; (e) `round54_both_flags_on_runs_to_completion` — both knobs on simultaneously runs to completion + clears 30 dB; (f) `round54_chroma_sao_merge_header_chain_round_trips` — full SPS → PPS → PH → SH parse chain with the new SAO inference. Plus 4 new `sao_syntax` tests covering the encoder/decoder round-trip for `NotApplied`, BO with non-trivial offsets, EO, and a 4-CTB merge-left row, and `recover_raw_offsets_inverts_eq_153_8bit`.
- **Round 53 — alf_luma_clip_idx[] joint coefficient/clip RDO + per-CTB chroma SAO merge-left / merge-above (both opt-in)** — closes the long-deferred (since round 49) per-tap luma ALF clipping gap and the chroma SAO merge-bit-cost gap from round 50, both as additive opt-in modules that don't disturb the existing encoder pipeline. New `alf_aps_design::design_clip_rdo_for_luma_aps(src, rec_pre_alf, coeff, ctb_log2_size_y, bit_depth, chroma_format_idc)` performs greedy per-tap descent over the picture-wide SSE_Y under the §8.8.5.2 / Table 8 clip semantics: starting from the round-48 per-class designed coefficients (which it does NOT redesign), the RDO tries clip indices `{1, 2, 3}` for every (filtIdx, j) tap (25 × 12 × 3 = 900 full-picture replays via the existing decoder `apply_alf` pipeline) and adopts whichever value strictly lowers SSE; subsequent taps see the accumulated improvements through the running APS. `build_per_class_luma_alf_aps_data_with_clip(designed)` packs the resulting `(coeff, clip_idx)` pairs into an `AlfApsData` whose `alf_luma_clip_flag` is true iff at least one tap picked non-zero — when all clips stay at zero the wire format is byte-identical to `build_per_class_luma_alf_aps_data` (round 48 emit path). Synthetic high-contrast fixture (4-pixel vertical stripes 16/240 + LCG noise + hand-crafted strong-low-pass row) measures baseline SSE_Y 15.57M vs with-clip 0.69M (ΔPSNR ≈ +13.5 dB; the linear filter would otherwise over-smooth the edges and the clip RDO bounds the (neighbour - curr) deltas). New `sao_enc::apply_chroma_sao_merge(src, rec_pre_sao, independent_sao_pic, bit_depth, ctb_log2_size_y)` mirrors the §8.8.4.1 merge-bit logic: for every chroma CTB, after the per-CTB-independent RDO has picked its (Cb, Cr) params, the routine compares (a) independent (~10-30 bits depending on type), (b) merge-left from rx-1 (1 merge-flag bit + neighbour SSE), (c) merge-above from ry-1 (2 merge-flag bits + neighbour SSE) under cost = SSE + λ × bits with λ = 8. Returns `(SaoPicture, SaoMergeMap)` — the new `sao::SaoMergeMap` records per-CTB `SaoMergeChoice ∈ {Independent, MergeLeft, MergeAbove}`. New tests cover (a) `clip_rdo_flat_picture_keeps_no_clip` — flat-grey input keeps `alf_luma_clip_flag = false`; (b) `clip_rdo_never_increases_sse` — high-contrast picture's RDO post_clip_sse_y ≤ baseline_sse_y; (c) `clip_rdo_aps_round_trips` — designed clip APS round-trips through `emit_alf_aps_rbsp` + `parse_aps`; (d) `clip_rdo_no_clip_falls_back_to_round48_emit` — empty designed struct emits byte-identical bytes to the round-48 emit path; (e) `clip_rdo_high_contrast_edges_psnr_delta_non_negative` — edge-stripe fixture documents the SSE delta in test stderr; (f) `chroma_sao_merge_flat_picture_fires_on_neighbours` — uniform 4-CTB-wide flat picture has merge fire on > 50% of CTBs; (g) `chroma_sao_merge_single_ctb_no_merge` — single-CTB picture has no neighbours so merge_count = 0; (h) `sao_merge_map_set_get_count` — `SaoMergeMap` round-trips set/get and counts merges. The encoder pipeline is left unchanged for round 53 — these modules are additive opt-in helpers callers can wire in front of `encode_idr_with_residuals` for callers that want the extra RDO without committing to the cost on every encode.
- **Round 52 — `coding_tree_unit()` / `coding_tree()` / `coding_quadtree()` / `coding_unit()` syntax shells + explicit `cu_qp_delta` emit when CBFs are non-zero** — closes the long-deferred §7.3.11 / §7.3.12 / §7.3.13 spec-shape gap (every CU is now wrapped in the `coding_tree() → coding_unit()` syntax envelope ahead of `transform_tree()`) and the constant-QP gap (round-51 hard-coded one QP across the picture; round-52 lets the encoder pipeline pick a per-CU QP and signal the §8.7.1 delta on the wire). New `syntax_enc` module exposes `encode_coding_tree_leaf_iframe(enc, ctxs, cb_w, cb_h, nbrs, body_emit)` which writes one `split_cu_flag = 0` ctx-coded bin (round-52 single-CU-per-CTB scope) ahead of a caller-provided `coding_unit()` body; `encode_coding_quadtree_split` is wired for future rounds (`split_cu_flag = 1` + `split_qt_flag = 1` + per-quadrant recursion); `decode_coding_tree_split_cu_flag` is the matching decoder helper. Encoder pipeline now flips `pps_cu_qp_delta_enabled_flag = 1`, emits the §7.3.2.8 PH gate `ph_cu_qp_delta_subdiv_intra_slice = ue(0)` (CTB-level QG granularity), wraps every prepared TB in the new shell, and emits `cu_qp_delta_abs` + `cu_qp_delta_sign_flag` (via existing `write_cu_qp_delta`) when the CU has any non-zero CBF AND `cu_qp_local != prev_qp_in_qg`. Per-quantisation-group state (`QpDeltaState`) tracks the §7.4.13.2 `IsCuQpDeltaCoded` reset (CTB-aligned QG) and the running `prev_qp_in_qg` baseline. New `encode_idr_with_qp_picker(src, slice_qp_y, qp_picker)` exposes per-CU QP control to callers; `encode_idr_with_residuals` is the constant-QP wrapper. CABAC context init for `tree_ctxs` / `residual_ctxs` / `alf_ctxs` is now bound to the slice QP (was hard-coded to 26). New tests: (a) `syntax_enc::tests::coding_tree_leaf_iframe_round_trips_split_cu_flag` — encoder writes `split_cu_flag = 0` + body, decoder reads back the same; (b) `syntax_enc::tests::coding_quadtree_split_round_trips_split_flags` — `split_cu_flag = 1` + `split_qt_flag = 1` round-trip with per-quadrant invocation; (c) `round52_cu_qp_delta_round_trips_per_cu` — picker assigns QP=22 to the flat-luma quadrants and QP=30 to the textured ones; the textured CU's `cu_qp_delta` decodes to 8 and the cumulative QP reaches 30; (d) `round52_constant_qp_path_round_trips_zero_delta` — `encode_idr_with_residuals` constant-QP path emits a zero-delta wire bin per CU with non-zero CBFs and the decoder reads `delta = 0`. Existing round-51 CBF round-trip tests updated to consume the per-CU `split_cu_flag` shell bin ahead of each TB's CBF triplet.
- **Round 51 — explicit `tu_*_coded_flag` CABAC emit + chroma APS / CC-ALF APS RDO trade-off** — closes the implicit-CBF gap deferred since round 47 and extends round 50's APS-vs-fixed bin-cost RDO to the chroma + CC-ALF APSes. The encoder pipeline's residual emit (`emit_tu_with_cbf`) now writes the §7.3.10 `transform_unit()` header in spec order: `tu_cb_coded_flag` → `tu_cr_coded_flag` → `tu_y_coded_flag` (real CABAC bins via `write_tu_*_coded_flag` / §9.3.4.2.5 + Table 127 ctxIdx) followed by the per-component residual blocks luma → Cb → Cr, gated by the matching CBF (round 50 was implicit-CBF: residual emit only when a non-zero level existed and the decoder side inferred CBF from coeff presence). The decoder side already read explicit CBFs through the round-46 leaf-CU walker so this is a pure encoder-side fix. Chroma + CC-ALF APS RDO trade-off mirrors the round-48 / 50 luma trade-off independently per APS: the chroma APS at id 0 carries the §8.8.5.4 primary-chroma filter bank shared by Cb + Cr (one ship/skip decision); CC-ALF Cb and CC-ALF Cr each pick independently against the §8.8.5.7 cross-component filter bank shared by both via APS id 1 (the APS NAL ships when either component picks). RD compare per APS: `sse_off + lambda * bin_cost_off` vs `sse_on + lambda * (8 * aps_byte_cost_share + bin_cost_on)`. Each candidate `AlfPicture` runs through `estimate_alf_picture_bin_cost` against an `AlfSyntaxConfig` whose `cb_enabled` / `cr_enabled` / `cc_cb_enabled` / `cc_cr_enabled` mirror the trial decision so the per-CTB `alf_ctb_flag[1/2]` + `alf_ctb_cc_*_idc[]` bins are folded in on the right side. The `AlfPhChain` struct (new public encoder API) propagates each per-component PH `ph_alf_*_enabled_flag` decision into `emit_picture_header_nal_with_alf_chain_full`, suppressing the §7.4.3.8 `ph_alf_aps_id_chroma` / `ph_alf_cc_*_aps_id` fields by their spec gates when the corresponding enable flag is 0. Wire NAL order: `[chroma APS], [CC APS], [luma APS], PH` (each gated by its trade-off). New tests: (a) `round51_cbf_round_trip_flat_source_emits_zero_cbfs` walks one CTU's CABAC stream after `decode_alf_picture` and decodes 4 TBs of explicit CBFs (Cb, Cr, luma per §7.3.10) — every CBF must be 0 on a flat-grey 128×128 source where all residuals quantise to zero; (b) `round51_cbf_round_trip_non_flat_source_emits_some_nonzero_cbfs` — high-contrast luma + chroma noise yields at least one TB with a non-zero CBF; (c) `round51_chroma_aps_rdo_ships_aps_on_chroma_noise` — pipeline runs end-to-end and every shipped APS round-trips on a high-frequency chroma checkerboard; (d) `round51_chroma_aps_rdo_skips_aps_on_flat_source` — flat-grey 128×128 source drops every APS NAL (chroma + CC + luma) and the PH carries `ph_alf_{cb,cr,cc_cb,cc_cr}_enabled_flag = 0`.
- **Round 50 — chroma SAO RDO + apply (Cb / Cr) + per-picture CABAC bin cost in the APS-vs-fixed RDO** — composes with the round-49 chroma residual emit (which is what gave the chroma planes real reconstructed samples to feed §8.8.4.2 SAO). The pipeline's `apply_sao` call now flips `chroma_used = true` and passes `sao_chroma = true` to `sao_decide_picture` (which already mirrors the per-CTU BO + EO RDO at the 4:2:0 half-resolution chroma grid). Measured PSNR delta vs the round-49 baseline at QP 26 on the existing structured-chroma 128×128 fixture: PSNR_Cb 57.16 → 59.20 dB (+2.04 dB), PSNR_Cr 56.65 → 57.74 dB (+1.09 dB). Round-50 also closes the rate-cost gap in the round-48 APS-vs-fixed picture-bits trade-off: the previous version compared `sse_with_aps + lambda * 8 * aps_byte_cost` against `sse_fixed_only`, missing the per-CTB CABAC bit deltas for the `alf_use_aps_flag` + `alf_luma_*_filter_idx` syntax elements. The two candidate `AlfPicture`s differ in which family of luma filter index they signal: `alf_luma_fixed_filter_idx` is a 4-bit TB bypass while `alf_luma_prev_filter_idx` (with `cMax = N - 1 = 0` when only one APS is referenced) is suppressed entirely, so the fixed-only branch pays ~5 bits per "luma_on" CTB versus ~1 bit in the with-APS branch. New `estimate_alf_picture_bin_cost(alf_pic, cfg, qp)` measures each candidate against a fresh `ArithEncoder` + freshly-init `AlfCtxs`, returning `8 * bytes_emitted` from the finished arithmetic stream — same accounting the wire stream uses. The trade-off now compares `sse_fixed_only + lambda * bits_fixed_only` against `sse_with_aps + lambda * (8 * aps_byte_cost + bits_with_aps)`, an apples-to-apples SSE + lambda * total_bits comparison. New tests cover (a) `round50_chroma_sao_does_not_regress_chroma_psnr` — Cb / Cr clear the round-50 SAO floor (≥ 58 / 57 dB) on the round-49 structured-chroma fixture, (b) `estimate_alf_bin_cost_disabled_is_zero` — disabled ALF emits at most a CABAC-flush footer (≤ 32 bits), (c) `estimate_alf_bin_cost_grows_with_luma_on_ctbs` — bin cost monotonically grows with the number of "luma_on" CTBs (verifies the helper exercises the per-CTB syntax emit, not always the flush footer).
- **Round 49 — chroma residual emit (forward DCT + flat quant + CABAC for Cb / Cr)** — closes the largest open encoder correctness gap from rounds 35 – 48: chroma planes were direct-copied from the source, which is wrong as soon as the source carries any subsampling / colour-space-conversion artefact the per-component reconstruction loop is supposed to replicate. New `prepare_chroma_tb` mirrors `prepare_luma_tb` for one chroma component (Cb or Cr) in 4:2:0: DC intra prediction at 128, residual = src − 128, `forward_dct_ii_2d`, `quantize_tb_flat`, `dequantize_tb_flat`, `inverse_transform_2d`, `(pred + dequant_residual).clamp(0, 255)` write back. The chroma TB tracks half luma resolution with a §8.7.4 `nTbS ≥ 4` floor (`n_tb_chroma = max(4, n_tb / 2)`). New `dequant::DequantParams::chroma_8bit(n_tb_w, n_tb_h, qp)` is the chroma analogue of `luma_8bit` (caller plumbs the §8.7.1 chroma `Qp′Cb` / `Qp′Cr` derived via `ctu::chroma_qp_identity`). `PreparedLumaTb` is extended with `n_tb_chroma`, `cb_levels`, `cr_levels` so the second-pass CABAC walk can emit them in §7.3.10 component order (luma → Cb → Cr) via the new `emit_chroma_tb_residuals` helper (`c_idx = 1` for Cb, `2` for Cr, implicit-CBF same convention as the luma emit). The first-pass loop now also feeds `tu_cb_coded` / `tu_cr_coded` into the per-CU deblock metadata (any non-zero quantised level → coded). New tests cover (a) `encode_idr_chroma_psnr_clears_30db_at_qp26` — Cb / Cr PSNR each clear 30 dB on a structured chroma gradient at QP 26, (b) `encode_idr_chroma_flat_grey_reconstructs_exactly` — flat-grey 128 chroma round-trips byte-identically (residual is identically zero, every level quantises to 0, dequant returns 0), (c) `prepare_chroma_tb_flat_block_yields_zero_levels` — flat-grey 4×4 input reconstructs to pred and produces an all-zero level array, (d) `prepare_chroma_tb_non_flat_block_yields_nonzero_level` — a 4×4 patch at value 200 vs pred 128 (residual 72) produces at least one non-zero quantised level at QP=26.
- **Round 48 — per-class ALF luma Wiener design + APS-vs-fixed-only picture-bits trade-off RDO** — `alf_aps_design::design_per_class_luma_alf_filters` extends the round-47 single-row Wiener pass to 25 independent §8.8.5.3 per-class regressions. For every interior luma pixel the design pass derives the same `(filtIdx, transposeIdx)` tuple the decoder runs at apply time (via the now-`pub(crate)` `alf::derive_luma_classification`), reorders the 12 raw tap features through the pixel's `transposeIdx` permutation into the spec's canonical coefficient slots, and accumulates the 12×12 outer-product matrix `R[c]` + 12-vector `r[c]` into the bin for `c = filtIdx`. Each class with `≥ 48` design pixels gets its own Gauss-Jordan solve; under-sampled classes inherit the picture-wide round-47 fallback. `build_per_class_luma_alf_aps_data` packs the 25 rows into an `AlfApsData`; the existing `aps_enc::emit_alf_aps_rbsp` row-deduplication step turns equal class rows into a single signalled filter so the wire format collapses to the round-47 single-row encoding when the 25 fits coincide. `encode_idr_with_residuals` now runs the luma RDO twice — once with `alf_decide_and_apply` (fixed-only) and once with `alf_decide_and_apply_with_aps` (APS + 16 fixed) — and ships the APS NAL only when (a) at least one CTB picks the APS slot and (b) the per-picture SSE_Y reduction beats the APS NAL byte cost converted at `lambda * 8` SSE per APS bit (`lambda = 0.85 * 2^((qp - 12) / 3)`). When the trade-off skips the APS the pipeline collapses to round-46 fixed-only behaviour: no luma APS NAL emitted, PH carries `ph_num_alf_aps_ids_luma = 0`, per-CTU walk uses `sh_num_alf_aps_ids_luma = 0`. `encoder::emit_nal_with_alf_aps_chain(EmittedNalKind::PictureHeader, num, first_id)` is a new public method that parameterises the §7.3.2.8 luma APS chain count + bound id; `encoder::emit_nal(EmittedNalKind::PictureHeader)` keeps round-47 behaviour (1 APS at id 2). New tests cover (a) `design_per_class` populates all 25 class rows even when most classes are under-sampled (fallback substitution), (b) `build_per_class_luma_alf_aps_data` packs the 25 rows correctly, (c) a designed per-class APS round-trips through `emit_alf_aps_rbsp` + `parse_aps`, (d) `lambda_for_qp` matches the documented curve at QP 0 / 26 / 51, (e) `total_sse_y` is zero on identical planes and one-pixel-units on off-by-one planes, (f) the encoder pipeline emits 2 APS NALs (chroma + CC-ALF) on flat-grey + correctly carries `ph_num_alf_aps_ids_luma = 0`, (g) the per-class luma APS round-trips cleanly when shipped on a high-contrast checkerboard.
- **Round 47 — encoder-side ALF luma APS design + APS-signalled-set RDO** — new `alf_aps_design` module owns the §8.8.5.2 Wiener-style coefficient design (12-tap diamond against eq. 1449 / 1450 with `alfShiftY = 7`), the 12×12 normal-equations solver (Gauss-Jordan + partial pivoting), and the lattice-quantisation helper that scales real coefficients to the §7.3.2.18 `alf_luma_coeff_abs` / `alf_luma_coeff_sign` integer representation. `build_luma_alf_aps_data` packs the resulting 12 coefficients into an `AlfApsData` with one signalled filter row (`alf_luma_num_filters_signalled_minus1 = 0`) shared across all 25 §8.8.5.3 classes, ready for `aps_enc::emit_alf_aps_rbsp`. New `alf_enc::alf_decide_and_apply_with_aps` extends the round-41 fixed-set RDO to a 17-trial search (16 fixed + 1 APS-signalled) so the per-CTB pick chooses the lower-SSE option among `{off, fixed 0, …, fixed 15, APS slot 0}` and the chosen `(luma_on, luma_filt_set_idx)` pair (with `luma_filt_set_idx = 16` mapping to the APS-signalled set per eq. 1439) is recorded in the returned `AlfPicture`. The IDR pipeline (`encode_idr_with_residuals`) now (a) designs the luma APS from the post-SAO recon, (b) emits a 3rd `PrefixApsNut` (id = 2) ahead of the picture header, (c) flips the §7.3.2.8 PH chain to `ph_num_alf_aps_ids_luma = 1` / `ph_alf_aps_id_luma[0] = 2`, (d) sets `sh_num_alf_aps_ids_luma = 1` in the per-CTU `AlfSyntaxConfig` so the `alf_use_aps_flag = 1` branch resolves end-to-end. New tests cover (a) flat-grey returns near-zero coefficients (singular regression → solver yields no fit), (b) `quantise_coeff` round + saturate semantics, (c) the linear solver returns identity / `None` for the diagonal / singular cases, (d) a designed APS round-trips through `emit_alf_aps_rbsp` + `parse_aps`, (e) noisy-recon fixture produces at least one non-zero quantised tap, (f) `alf_decide_and_apply_with_aps` never increases SSE_Y, (g) the recorded `AlfPicture` self-replays through `apply_alf` with the APS binding, and (h) the encoder pipeline emits 3 ALF APS NALs (ids 0 / 1 / 2) and the parsed PH carries the new luma-APS chain.
- **Round 46 — ALF wired end-to-end through SPS, PH and per-CTU CABAC** — `emit_sps` now flips `sps_alf_enabled_flag = 1` plus `sps_ccalf_enabled_flag = 1`; `emit_picture_header_body` writes the §7.3.2.8 PH-level ALF chain (`ph_alf_enabled_flag = 1`, `ph_num_alf_aps_ids_luma = 0`, `ph_alf_cb_enabled_flag = 1`, `ph_alf_cr_enabled_flag = 1`, `ph_alf_aps_id_chroma = 0`, `ph_alf_cc_cb_enabled_flag = 1`, `ph_alf_cc_cb_aps_id = 1`, `ph_alf_cc_cr_enabled_flag = 1`, `ph_alf_cc_cr_aps_id = 1`) so primary chroma ALF binds to APS id 0 and CC-ALF to APS id 1. `encode_idr_with_residuals` is split into a first-pass reconstruction (DCT + quant + dequant + IDCT, no CABAC) and a second-pass §7.3.11.2 single-stream walk that emits per-CTU ALF bins (`alf_ctb_flag[]` / `alf_use_aps_flag` / `alf_luma_*_idx` / `alf_ctb_filter_alt_idx[]` / `alf_ctb_cc_*_idc[]`) immediately followed by that CTU's residual bins, then `encode_terminate(0)` (or `(1)` on the last CTU) — replacing round-45's "ALF CABAC sub-block ahead of the residual block" scaffold. New `tests/alf_round_trip.rs::encoder_pipeline_ph_alf_chain_round_trip` verifies the SPS + PH chain parses back, and `encoder_pipeline_slice_alf_cabac_inlined_in_ctu_walk` decodes the inlined ALF bins from the IDR slice RBSP through `decode_alf_picture` to confirm the encoder's all-off RDO decision on a flat-grey source.
- **Round 43 — CC-ALF integration into the IDR encoder pipeline** — `encode_idr_with_residuals` now snapshots the pre-luma-ALF `recPictureL` (§8.8.5.7's required source for CC-ALF reads), runs the round-41 luma filter-set RDO, then chains `cc_alf_decide_and_apply` for both Cb and Cr against an in-memory CC-ALF APS produced by the new `build_cc_alf_aps` helper (one signalled vertical-edge filter per chroma component, taps 1 / 2 = `±4` per Fig. 53). The combined `(luma_filt_set_idx, cc_cb_idc, cc_cr_idc)` per-CTB record is now captured for the future bitstream-emit round. New tests cover (a) the synthesised APS satisfies §7.4.3.18 invariants (one row × `ALF_CC_NUM_COEFF` taps per component, both signal flags = 1), (b) the IDR pipeline never increases chroma SSE on a vertical-edge-luma + chroma-misaligned source (the per-CTB RDO inside `cc_alf_decide_and_apply` is monotone-improving), and (c) flat-grey content still reconstructs byte-exact for both chroma planes (eq. 1515 sums to zero on a flat luma plane).
- **Round 42 — encoder CC-ALF per-CTB filter-selection RDO** — new `alf_enc::cc_alf_decide_and_apply` mirrors the round-41 luma per-CTB SSE selection on the cross-component path. Given a bound CC-ALF APS (`AlfApsData::cc_cb_coeff` / `cc_cr_coeff`) plus the pre-luma-ALF `recPictureL` snapshot the §8.8.5.7 second pass requires, the helper picks for each CTB the lower-SSE option among `{idc = 0, 1, …, N}` where `N = cc_{cb,cr}_coeff.len()`, mutates the chosen chroma plane in place, and writes the chosen `cc_cb_idc` / `cc_cr_idc` into a caller-provided `AlfPicture`. Per-component (`CcAlfComponent::{Cb, Cr}`) so the encoder can chain a luma-RDO → Cb-CC-RDO → Cr-CC-RDO sequence on the same `AlfPicture`. Trial reconstructions reuse the decoder `apply_alf` pipeline (`luma_on = false` everywhere, `cb_enabled` or `cr_enabled` gated to the chosen component, CC binding only) so the RDO's commit semantics are byte-identical to a decoder replay of the recorded picture. New tests cover (a) flat-luma keeps chroma unchanged (every CC tap weight is multiplied by zero), (b) RDO never increases SSE on the chosen component, (c) the recorded `apply_pic` decoder-replays to byte-identical chroma samples, (d) the `Cr` pass leaves `Cb` untouched and vice versa, (e) empty-APS / monochrome early-outs, and (f) chained Cb + Cr passes compose without clobbering each other's idc records.
- **Round 41 — encoder ALF filter-set RDO** — `alf_enc::alf_decide_and_apply` now searches the full §7.4.3.18 fixed-filter family. Round 40 picked between `{off, fixed set 0}` per CTB; round 41 picks the lower-SSE_Y option among `{off, fixed set 0, …, fixed set 15}` independently per CTB (16 trial reconstructions of the post-deblock + post-SAO luma plane via the existing decoder `apply_alf` pipeline, then per-CTB min-SSE selection). The chosen `(luma_on, luma_filt_set_idx)` pair is recorded into the returned `AlfPicture` so the future bitstream-emit round can mirror the per-CTB CABAC syntax. New `NUM_FIXED_FILTER_SETS` const (= 16) anchors the loop bound to `ALF_CLASS_TO_FILT_MAP`'s row count. New tests assert (a) multi-set RDO never loses to the round-40 single-set-zero RDO, (b) at least one CTB picks ALF-on across a 256×128 picture with mixed-frequency injected distortion, and (c) the recorded `AlfPicture` decoder-replays to byte-identical luma samples (RDO-commit semantics match `apply_alf`).
- **Round 40 — GPM (Geometric Partitioning Mode) decoder** — §8.5.4 + §8.5.7. New `gpm` module transcribes Tables 36 + 37, derives `(angleIdx, distanceIdx)` from `merge_gpm_partition_idx`, runs the §8.5.4.2 `(m, n)` / `predListFlagN` derivation (eqs. 646 – 655), and applies the §8.5.7.2 per-pixel weighted-blend (eqs. 999 – 1016) at any `(cIdx, BitDepth)`. Leaf-CU parser reads `merge_gpm_partition_idx` (FL `cMax = 63`) / `merge_gpm_idx0` (TR `cMax = MaxNumGpmMergeCand − 1`) / `merge_gpm_idx1` (TR `cMax = MaxNumGpmMergeCand − 2`) on B-slices when the §7.3.11.7 GPM gate opens, and the CTU walker's `reconstruct_leaf_cu_gpm` runs two §8.5.6.3 MC passes followed by the §8.5.7.2 blend on luma + 4:2:0 chroma. End-to-end fixture: `decode_b_slice_gpm_fires_and_decodes` builds a 16×16 GPM CU with two contrasting references and verifies both pre-blend halves surface in the output luma plane.
- **Round 40 — AMVR (Adaptive Motion Vector Resolution) helper module** — §7.4.11.6 + Table 16. New `amvr` module transcribes the spec's `AmvrShift` table (regular / affine / IBC rows), exposes `apply_amvr_shift` (eqs. 161 – 176), and `ctx_inc_amvr_*` for the upcoming `mvd_coding()` parser. New `SyntaxCtx::AmvrFlag` (Table 89) / `SyntaxCtx::AmvrPrecisionIdx` (Table 90) variants with full init transcriptions wire the contexts into the existing `init_contexts` plumbing.
- **Round 40 — encoder ALF on/off RDO** — `alf_enc::alf_decide_and_apply`. Per-CTB SSE_Y compare between (a) the post-SAO `rec` and (b) the same `rec` filtered with §7.4.3.18 *fixed filter set 0* via the existing decoder `apply_alf` pipeline; commits the lower-SSE option per CTB. Wired into `encode_idr_with_residuals` so the encoder pipeline now finishes deblock → SAO → ALF before NAL emit. Fixed-filter-set ALF avoids the APS-bit-emission dependency, keeping the encoder side scoped to the round.
- **Residual CABAC encoder** (`residual_enc`): forward three-pass `encode_tb_coefficients` (sig/gt1/par/gt3/abs_remainder/sign flags per §7.3.10.11), exp-Golomb-k helper, `encode_last_sig_coeff_pos`; round-trips against `decode_tb_coefficients` for levels 1–5, negative levels, scattered positions, and chroma.
- **SAO encoder** (`sao_enc`): per-CTU mode selection (BO vs EO, all four EO directions) with distortion-only RDO; `sao_decide_picture` integrates into the IDR pipeline.
- **Encoder pipeline** (`encoder_pipeline`): `encode_idr_with_residuals` (DC intra + forward DCT-II + flat quant + CABAC emit + dequant + IDCT + deblock + SAO); `psnr_y` measurement helper.
- **Fixed forward DCT-II scaling**: corrected `forward_dct_ii_2d` final normalisation shift from the wrong `7+log2N` formula to the correct `2·log2N−2`, putting FDCT output in the same domain as `dequantize_tb_flat`; PSNR_Y ≥ 30 dB at QP=26 and ≥ 40 dB at QP=0 on a smooth-gradient 64×64 fixture.

## [0.0.5](https://github.com/OxideAV/oxideav-h266/compare/v0.0.4...v0.0.5) - 2026-05-04

### Other

- dedup BDOF u8 / u16 paths through shared kernel
- HBD picture-plane storage + Main10 / Main12 MC + reconstruction
- surface §8.5.6.3 BD+6 precision intermediate for BDOF
- wire BDOF refinement into leaf-CU bipred dispatch — §8.5.5.1 / §8.5.6.5
- BDOF (Bi-Directional Optical Flow) — §8.5.6.5
- pred_weight_table parser — §7.3.8 (PH-carried path)
- BCW (Bi-prediction with CU-level Weights) — §8.5.6.6.2 eq. 981
- MMVD asymmetric POC bi-pred — §8.5.2.7 eqs. 561 – 580
- replace never-match regex with semver_check = false
- migrate to centralized OxideAV/.github reusable workflows
- combined inter-intra prediction (CIIP) — §8.5.6.7 + Tables 92 / 102 / 106
- MMVD merge candidate — §8.5.2.7 (Tables 17 / 18 + 103 / 104 / 105)
- pairwise-average merge candidate — §8.5.2.4 + §8.5.2.2 step 8
- temporal merge candidate (Col) — §8.5.2.11 + §8.5.2.12
- HMVP multi-CU acceptance fixture — §8.5.2.6 + §8.5.2.16
- HMVP merge candidate insertion + table maintenance — §8.5.2.6 + §8.5.2.16
- B-slice merge + bi-pred MC — §8.5.2.2 step 9 + §8.5.6.6.2 eq. 980
- §8.5.6.3 fractional-pel MC — 8-tap luma + 4-tap chroma
- P-slice inter — cu_skip + regular merge + integer-pel MC
- ISP — Intra Sub-Partitions (§8.4.5.1)
- CCLM intra prediction (§8.4.5.2.14)
- round 19 — MIP intra mode (matrix-based intra prediction)
- round 18 — BDPCM intra mode (luma + chroma)
- round 17 — ALF fixed-filter family + CC-ALF apply
- adopt slim VideoFrame shape
- forward-side CABAC engine + forward DCT-II / flat quant
- implement §8.8.5.3 luma classification (filtIdx + transposeIdx)
- implement §8.8.5 adaptive loop filter (luma + chroma apply, ALF APS parser)
- long luma 5/7-tap, chroma strong, §7.3.11.3 SAO CABAC parser
- implement §8.8.4 sample adaptive offset (EO + BO) + size-2 DCT-II
- implement §8.8.3 in-loop deblocking filter (short-tap)
- wire chroma reconstruction (Cb / Cr) + DCT-II 64 (§8.7.4.2)
- implement reconstruct_leaf_cu — intra prediction + inverse transform pipeline (§8.4 / §8.7)
- pin release-plz to patch-only bumps

### Added

- **HBD picture-plane storage + Main10 / Main12 MC + reconstruction —
  round 33.** New [`crate::reconstruct::PicturePlane16`] /
  [`crate::reconstruct::PictureBuffer16`] mirror the legacy `u8`
  [`crate::reconstruct::PicturePlane`] / [`crate::reconstruct::PictureBuffer`]
  but store samples as `u16` and carry an explicit `bit_depth` field
  (8..=16). `PicturePlane16::filled` panics on out-of-range seeds,
  `set` returns `Err` on out-of-bounds writes or values exceeding the
  bit-depth max, and `to_picture_plane_u8` provides the canonical
  `>> (bit_depth - 8)` narrowing for downstream YUV420P sinks. New
  [`crate::reconstruct::reconstruct_tb_into_u16`] is the HBD twin of
  [`crate::reconstruct::reconstruct_tb_into`] — writes the eq. 1426
  `Clip1(pred + res)` value into a `u16` destination plane at the
  supplied `bit_depth` with no narrowing (the legacy `u8` overload
  truncates Main10 / Main12 by 2 / 4 bits). New
  [`crate::inter::predict_luma_block_high_precision_u16`] is the HBD
  twin of [`crate::inter::predict_luma_block_high_precision`]; it
  reads `u16` reference samples via two new HBD filter primitives
  (`luma_h_8tap_u16` / `luma_v_only_8tap_u16`) so the §8.5.6.3
  separable 8-tap luma filter sees the full Main10 / Main12 dynamic
  range rather than the 8-bit-truncated value the existing `&PicturePlane`
  reader exposes. New [`crate::bdof::bdof_refine_into_u16`] mirrors
  [`crate::bdof::bdof_refine_into`] for the HBD output path: same
  §8.5.6.5 algorithmics, but the eq. 977 `pbSamples` clamp lands in a
  `u16` plane at the requested `bit_depth`. The existing 8-bit code
  paths are byte-identical (no signature changes, no behaviour
  changes); the HBD variants are additive and tests cross-pin u8/u16
  parity at `bit_depth == 8`. New tests cover (a) `PicturePlane16`
  filled / set / get / clip-range invariants, (b) Main10 reconstruct
  preserving values > 255, (c) Main10 reconstruct clipping at 1023,
  (d) `to_picture_plane_u8` narrowing 1020 → 255, (e) end-to-end
  Main10 DC-impulse reconstruction (DC-predicted intra TB +
  dequantise + inverse DCT-II + reconstruct landing in a `u16` plane
  with values escaping the 8-bit ceiling), (f) HBD MC u8/u16 parity
  at BD = 8 across 5 sub-pel positions, (g) Main10 integer-pel HP
  lift = `1023 << 4 = 16368` (vs. the legacy 8-bit-truncated `255 <<
  6 = 16320`), (h) Main12 integer-pel HP lift = `4095 << 2 = 16380`,
  (i) BDOF u8/u16 parity at BD = 8 with a non-trivial motion-offset
  predictor pair, (j) Main10 BDOF identical-predictor round-trip
  preserving sample value 900, and (k) bit-depth-mismatch error
  surfacing for both HBD MC and HBD BDOF. The cascade is contained
  to the new HBD entry points; consumer code can opt into HBD by
  switching `PictureBuffer` → `PictureBuffer16` and the corresponding
  `_u16` MC / reconstruct calls without any 8-bit churn.
- **§8.5.6.3 high-precision intermediate surfaced for BDOF — round 32.**
  New [`crate::inter::predict_luma_block_high_precision`] is a
  drop-in parallel of [`crate::inter::predict_luma_block`] that
  returns the spec's `BitDepth + 6` precision i32 intermediate per
  the §8.5.6.3.2 separable filter (the value the §8.5.6.6.x
  composition stages take as input, *before* the per-list clip and
  right-shift). Output buffer is row-major `w × h` `Vec<i32>`. The
  `bit_depth` parameter selects the right shift1 — `Min(4, BD - 8)`
  — so the function works at every supported bit depth (the
  existing 8-bit path was hard-coded to BD = 8). Companion
  [`crate::bdof::build_extended_pred_high_precision`] lifts the
  intermediate into the spec's `(nCbW + 2) × (nCbH + 2)` extended
  layout via pure 1-sample edge replication (no scaling — the input
  already lives in BD + 6 precision). The BDOF dispatch site in
  `reconstruct_leaf_cu_inter` now flows the per-list MC through the
  HP pipeline, making §8.5.6.5 spec-byte-identical at every bit
  depth: BD = 8 keeps a 14-bit gradient pipeline, BD = 10 a 16-bit
  pipeline, BD = 12 an 18-bit pipeline. The round-30 8-bit lifter
  (`build_extended_pred_8bit`) is now `#[deprecated]` and retained
  only for back-compat with pre-round-32 callers; new code should
  use the HP path. New tests exercise (a) integer-pel HP / 8-bit-
  lifter parity (the integer lift `<< (14 - BD)` coincides with the
  8-bit `<< SHIFT1`, so both extended buffers are bit-identical),
  (b) subpel HP / 8-bit-lifter agreement within ≤ 1 LSB at BD = 8
  (the 8-bit lifter discards the sub-LSB precision the HP path
  keeps), (c) precision scaling for BD = 8 / 10 / 12 (`<< 6` /
  `<< 4` / `<< 2` integer-pel lift), (d) HP-path identical-
  predictors no-op (round-30 invariant preserved through the new
  pipeline), and (e) HP buffer length validation. The existing
  integration test
  `decode_b_slice_bdof_refinement_differs_from_bipred_average`
  continues to pass on the HP pipeline.
- **BDOF wiring into leaf-CU bipred dispatch — §8.5.5.1 / §8.5.6.5
  (round 31)** — the round-30 [`bdof`](src/bdof.rs) module is now
  reachable from [`crate::ctu::CtuWalker`]. The leaf-CU bipred branch
  in `reconstruct_leaf_cu_inter` derives `bdofUsedFlag` per the
  §8.5.5.1 bullet list (`ph_bdof_disabled_flag`,
  `sps_bdof_enabled_flag`, both `predFlagL{0,1}`, symmetric POC
  distance computed from `current_poc - poc(L0)` vs `poc(L1) - current_poc`,
  STRP classification of both refs, `MotionModelIdc == 0`, no
  sub-block / sym-MVD / CIIP / BCW / weighted-pred / RPR,
  `cbW * cbH >= 128`, `cIdx == 0`); when the gate is open the bipred
  composition runs the §8.5.6.5 refinement
  ([`bdof_refine_into`]) instead of the eq. 980 default-weighted
  average. The 8-bit per-list MC outputs are lifted into the spec's
  `(nCbW + 2) × (nCbH + 2)` extended layout via the round-30
  [`build_extended_pred_8bit`] bridge — surfacing the §8.5.6.3
  separable filter's `BitDepth + 6` precision intermediate is left
  as a follow-up that would make BDOF spec-byte-identical at all
  bit depths. New picture-header switch [`CtuWalker::set_ph_bdof_disabled`]
  exposes `ph_bdof_disabled_flag` to the slice driver; defaults to
  `true` (BDOF off) so existing tests keep their byte-for-byte
  baselines. New integration test
  `decode_b_slice_bdof_refinement_differs_from_bipred_average`
  builds a 16x8 single-CU B-slice with two short-term references at
  symmetric POC distance (poc 0 / current 1 / poc 2) and asymmetric
  per-list ramps (L1 = L0 with a 1-sample horizontal shift), then
  decodes the same payload twice (BDOF on vs BDOF off) and asserts
  (a) the BDOF-off luma plane equals the byte-exact eq. 980 average
  of the two ramps, (b) the BDOF-on luma plane differs from the
  BDOF-off luma plane (the §8.5.6.5 refinement is observable), and
  (c) the chroma planes are byte-identical between the two runs
  (BDOF only refines `cIdx == 0`).

- **Bi-Directional Optical Flow (BDOF) — §8.5.6.5 (round 30)** — new
  [`bdof`](src/bdof.rs) module implements the per-pixel optical-flow
  refinement layered on top of bi-pred motion compensation.
  [`bdof_refine_into`] is the bit-accurate algorithm: for each `4x4`
  sub-block it computes horizontal/vertical gradients on the two
  list predictors over a `6x6` window (eqs. 962–965), accumulates
  the five correlation sums `sGx2`/`sGy2`/`sGxGy`/`sGxdI`/`sGydI`
  (eqs. 969–973), solves the closed-form `(vx, vy)` refinement
  clipped to `±(2/16)` pel via `mvRefineThres = 1 << 4` (eqs. 974/
  975), and writes the eq. 977 `pbSamples = Clip3(0, (1 << BitDepth)
  − 1, (predL0 + offset4 + predL1 + bdofOffset) >> shift4)` output.
  Inputs are the spec's `(nCbW + 2) × (nCbH + 2)` extended high-
  precision per-list arrays; output writes `nCbW × nCbH` `u8`
  samples into a destination [`reconstruct::PicturePlane`] at
  `(dst_x, dst_y)`. [`bdof_used_flag`] mirrors the §8.5.5.1 bullet
  list one-to-one (`ph_bdof_disabled_flag`, both `predFlagL{0,1}`,
  symmetric POC distance, both refs are STRP, `MotionModelIdc == 0`,
  no `merge_subblock_flag`/`sym_mvd_flag`/`ciip_flag`, `bcwIdx == 0`,
  no luma/chroma weights, `cbWidth >= 8 && cbHeight >= 8 &&
  cbW * cbH >= 128`, no RPR-active flags, `cIdx == 0`).
  [`build_extended_pred_8bit`] convenience helper lifts an existing
  pre-clamped 8-bit per-list prediction into the extended-prediction
  layout (1-sample edge replication + `<< SHIFT1` precision lift) so
  the new module can be exercised against the round-22 fractional-pel
  MC output today; once the §8.5.6.3 separable filter is refactored
  to surface its `BitDepth + 6` precision intermediates, the helper
  becomes optional. 12 new unit tests cover the gating helper, the
  `floor_log2`/`sign` primitives, identical-input no-op behaviour
  (constant + horizontal ramp), non-trivial refinement on a 1-sample-
  shifted L0/L1 pair, edge-replication scaling in the 8-bit lifter,
  and malformed-input rejection. The wiring into the leaf-CU walker
  (replacing the existing default-bipred-average call when
  `bdofUsedFlag` is true) is a follow-up — for now [`bdof_refine_into`]
  is reachable through the public module API.

- **`pred_weight_table()` parsing — §7.3.8** — the picture header
  parser now walks the explicit weighted prediction table when
  `(pps_weighted_pred_flag || pps_weighted_bipred_flag) &&
  pps_wp_info_in_ph_flag` (the in-PH path); the round-28 baseline
  surfaced `Error::Unsupported` here. New top-level
  [`parse_pred_weight_table`](src/picture_header.rs) reads
  `luma_log2_weight_denom` (range-checked to 0..=7), the optional
  `delta_chroma_log2_weight_denom` (range-checked so
  `ChromaLog2WeightDenom ∈ 0..=7`), `num_l0_weights` (1..=15),
  per-i `luma_weight_l0_flag` / `chroma_weight_l0_flag` (skipped when
  `chroma_present == false`), the per-record
  `(delta_luma_weight_l0[i], luma_offset_l0[i])` (each in -128..=127),
  and the chroma quad
  `(delta_chroma_weight_l0[i][j], delta_chroma_offset_l0[i][j])`
  for `j ∈ {Cb, Cr}`. The L1 walk fires when
  `pps_weighted_bipred_flag && pps_wp_info_in_ph_flag &&
  num_ref_entries[1][RplsIdx[1]] > 0`; `num_ref_entries_l1` is
  threaded in from the PH-level RPL. New types
  [`PredWeightTable`](src/picture_header.rs) /
  [`PredWeightTableList`](src/picture_header.rs) /
  [`LumaWeight`](src/picture_header.rs) /
  [`ChromaWeight`](src/picture_header.rs) hold the parsed structure;
  [`derive_luma_weight`](src/picture_header.rs) /
  [`derive_luma_offset`](src/picture_header.rs) implement the §7.4.7
  inferences (`LumaWeightLN[i] = (1 << luma_log2_weight_denom) +
  delta_luma_weight_lN[i]` when the per-i flag is 1, else
  `2^luma_log2_weight_denom`; offset defaults to 0). The
  reconstruction pipeline does not yet apply the parsed weights
  (the §8.5.6.6.3 explicit weighted sample prediction process is a
  future round); this commit covers the parser-side gap so the PH
  now walks end-to-end on bitstreams that signal weighted prediction
  in the PH. The slice-header path (when
  `pps_wp_info_in_ph_flag == 0`) is left as a future increment —
  `parse_pred_weight_table` accepts the flag and pins
  `num_weights = 0` in that mode (slice-header callers will need to
  thread `NumRefIdxActive[N]` separately).
  Test count: 538 unit (was 530, +8 covering the minimal-L0 path,
  explicit luma weight derivation, two-record L0 + one-record L1,
  the L1-suppression-when-no-L1-refs gate, the chroma-skip path
  when `chroma_present == false`, the out-of-range
  `luma_log2_weight_denom > 7` rejection, the
  `num_l0_weights == 0` rejection, and the `num_l0_weights > 15`
  rejection).

- **BCW — Bi-prediction with CU-level Weights (§8.5.6.6.2 eq. 981)** —
  the bi-pred MC path now applies explicit weighted blending when the
  chosen merge candidate carries `bcw_idx > 0` and CIIP is off. New
  [`MvField::bcw_idx`](src/inter.rs) field carries the per-block
  `BcwIdx[x][y]` (the spec's `BcwIdx[xCb][yCb]` array, sampled at
  4x4 luma granularity), inherited automatically by spatial merge
  candidates via the existing motion-field broadcast (eqs. 496 / 501
  / 506). The temporal merge / pairwise-average / zero-MV pad / Col
  candidates pin `bcw_idx = 0` per the spec footnotes (eq. 478, eq.
  483 footnote, §8.5.2.5). New
  [`BCW_W_LUT`](src/inter.rs) ships the spec's
  `bcwWLut[k] = {4, 5, 3, 10, -2}` table; new
  [`bi_pred_avg_8bit_bcw`](src/inter.rs) /
  [`predict_luma_block_bipred_bcw`](src/inter.rs) /
  [`predict_chroma_block_bipred_bcw`](src/inter.rs) implement the
  `pbSamples = Clip1((w0*v0 + w1*v1 + 4) >> 3)` form of eq. 981 (the
  factor-of-64 cancellation of the spec's `(w0*v0*64 + w1*v1*64 +
  256) >> 9` is byte-exact for already-clamped 8-bit predL0 / predL1
  inputs). The CTU walker bi-pred apply path now selects between
  eq. 980 (`bcw_idx == 0` OR `ciip_flag == 1`) and eq. 981 per spec
  gating. The legacy `predict_luma_block_bipred` /
  `predict_chroma_block_bipred` are retained as the `bcw_idx == 0`
  fast-path inside the new BCW helpers. Test count: 530 unit (was
  518, +12 covering the bcw_idx ladder spot-checks at indices 0..=4
  with eq. 981 spec values, the negative-weight `(w0 = -2, w1 = 10)`
  and `(w0 = 10, w1 = -2)` branches, the `Clip1` upper-bound clamp at
  255, the lower-bound clamp at 0 on the negative-blend branch, the
  out-of-range bcw_idx error, the byte-equivalence pin against
  `predict_luma_block_bipred` for the `bcw_idx == 0` path, the
  default-MvField bcw_idx invariant, and the `BCW_W_LUT` value pin).

- **MMVD asymmetric POC bi-pred (§8.5.2.7 eqs. 561 – 580)** — extends
  the round-27 MMVD apply pass with the full §8.5.2.7 bi-pred branch
  ladder. Round-27 only handled the equal-POC-distance shortcut
  (eqs. 557 – 560) and conservatively folded `MmvdOffset` into the L1
  half regardless of POC layout; that lost bit-accuracy on any
  bi-pred MMVD CU with asymmetric short-term references. The new
  [`apply_mmvd_to_base_with_poc`](src/inter.rs) takes
  `(currPocDiffL0, currPocDiffL1, lt_l0, lt_l1)` and dispatches into
  three paths per spec: (1) equal POC distance OR LT-ref shortcut →
  `mMvdL1 = MmvdOffset` (eqs. 557 – 560), (2) opposite-sign POC
  distances → `mMvdL1 = -MmvdOffset` (eqs. 564 / 565), (3) asymmetric
  same-sign short-term refs → scale `MmvdOffset` by the §8.5.2.12
  `distScaleFactor` chain (eqs. 561 – 580 reusing eqs. 601 – 605:
  `td = clip(-128, 127, currPocDiffL0)`, `tx = (16384 + |td|>>1)/td`,
  `distScaleFactor = clip(-4096, 4095, (tb*tx + 32) >> 6)`,
  `mMvdL1[c] = clip(-2^17, 2^17 - 1, (distScaleFactor*MmvdOffset[c] +
  128 - (prod>=0)) >> 8)`). Uni-pred bases collapse to eqs. 581 / 582
  unchanged. The CTU walker MMVD apply site at
  [`reconstruct_leaf_cu_inter`](src/ctu.rs) now pulls per-list POCs
  from `RefPicListN[refIdxLN].poc` against `current_poc` and feeds
  them into the new helper; LT refs are conservatively passed as
  `false` (the LT-ref short-term distinction is not yet plumbed into
  the [`ReferencePicture`] type — the asymmetric branch fires only
  when both refs are short-term, which matches the round-27 fixture's
  layout exactly so that test stays byte-identical). The legacy
  POC-agnostic [`apply_mmvd_to_base`] is retained for the
  unit-test surface but is no longer wired into the pipeline. Test
  count: 518 unit (was 511, +7 covering equal-POC bi, opposite-sign
  bi, asymmetric scaled bi, LT-ref bypass, uni-pred-L0, uni-pred-L1,
  and the degenerate `currPocDiffL0 == 0` guard).

- **Combined Inter-Intra Prediction — CIIP (round-28, §8.5.6.7)** —
  the merge-data sub-tree now lights up the CIIP branch when
  `sps_ciip_enabled_flag == 1`. New `MergeData::ciip_flag` carries the
  parsed (or §7.4.12.7-inferred) syntax. `CuToolFlags` gains
  `ciip_enabled` + `gpm_enabled` so the leaf CU reader sees the SPS
  gates. The §7.3.11.7 `regular_merge_flag` parse is now wired
  end-to-end: when CIIP is enabled, `cu_skip_flag == 0`,
  `cbW * cbH ≥ 64`, and `cbW < 128, cbH < 128`, the bit is read from
  Table 102 (`(init_type − 1) * 2 + ctxInc` with
  `ctxInc = !cu_skip_flag` per Table 132); otherwise it stays inferred
  to 1. When `regular_merge_flag == 0`, the CIIP branch fires per
  §7.4.12.7 (GPM disambiguation deferred — the parse-gated
  ciip_flag bin lands in a future round). Round-28 wires Table 92
  (`cu_coded_flag`) and Table 106 (`ciip_flag`) ctx initialisation
  arrays as new `SyntaxCtx` variants `CuCodedFlag` / `CiipFlag` (Table
  92 `[6, 5, 12] / [4, 4, 4]`, Table 106 `[57, 57] / [1, 1]`); the
  cu_coded_flag read fires for non-skip merge CUs to gate the
  `transform_tree()` body — round-28 still surfaces Unsupported when
  the flag comes back 1, so the acceptance fixture pins
  `cu_coded_flag = 0` (no residual). The §8.5.6.7 weight ladder ships
  as [`ciip_intra_weight`](src/inter.rs) (`(both intra, both not
  intra, exactly one intra) → (3, 1, 2)`) and the eq. 998 combiner
  ships as [`combine_ciip_samples`](src/inter.rs) — both clamp into
  the bit-depth range. The CTU walker now maintains a per-picture
  4x4 intra-coded grid alongside the §7.4.4 motion field (every leaf
  CU writes its `MODE_INTRA / MODE_INTER` bit to the cells it
  covers); CIIP CUs sample the §8.5.6.7 A / B luma neighbours
  `(xCb − 1, yCb − 1 + cbHeight)` and `(xCb − 1 + cbWidth, yCb − 1)`
  off this grid to derive `w`. The reconstruction path computes
  planar `predSamplesIntra` from the partially-reconstructed picture
  buffer (out.luma neighbours + §8.4.5.2.8 substitution → mid-grey
  fallback at picture corners) **before** the regular-merge MC writes
  predSamplesInter into the CU rectangle, then folds the two via eq.
  998. Chroma is composed identically — the spec sets
  `IntraPredModeC = INTRA_PLANAR` for CIIP CUs and reuses the same
  weight `w` (per the eqs. 995 / 996 SubWidthC / SubHeightC scaling
  the chroma A / B neighbours land on the same luma-grid 4x4 cells).
  Acceptance fixture
  [`decode_p_slice_ciip_fires_and_decodes`](tests/reconstruct_pipeline.rs)
  synthesises a P-slice payload at the picture corner: 8x8 CU,
  `cu_skip = 0`, `general_merge = 1`, `regular_merge = 0` (parsed
  through Table 102), `ciip_flag` inferred to 1, `merge_idx = 0`,
  `cu_coded = 0`. With both §8.5.6.7 neighbours out-of-picture
  → `w = 1` → eq. 998 collapses to `(planar128 + 3 * inter + 2) >> 2`;
  the test pins the byte-exact reconstructed luma plus the
  unmodified motion-field MV (CIIP doesn't shift the chosen merge
  candidate). Test count: 511 unit (was 502, +9 covering the
  weight ladder, eq. 998 spot checks at all three weights, equal-
  predictor identity, the bit-depth clamp, and the
  `MergeData::default` CIIP-off invariant) + 24 integration (was 23,
  +1 CIIP acceptance).

- **Merge with Motion Vector Differences — MMVD (round-27, §8.5.2.7)** —
  the merge-data sub-tree now lights up the MMVD branch when
  `sps_mmvd_enabled_flag == 1`. New `MergeData` fields
  `mmvd_merge_flag` / `mmvd_cand_flag` / `mmvd_distance_idx` /
  `mmvd_direction_idx` carry the parsed syntax. Tables 17 + 18 ship as
  `MMVD_DISTANCE_TABLE` (`{1, 2, 4, 8, 16, 32, 64, 128}` in pre-`<<2`
  units → `{1/4, 1/2, 1, 2, 4, 8, 16, 32}` luma after eq. 188),
  `MMVD_DISTANCE_TABLE_FULLPEL` (`4×` the regular table, gated by the
  picture-header `ph_mmvd_fullpel_only_flag`), and `MMVD_SIGN_TABLE`
  (the four cardinal directions `+x / -x / +y / -y` per the spec).
  [`derive_mmvd_offset`](src/inter.rs) emits `MmvdOffset` as a
  `MotionVector` in 1/16-pel units (eqs. 188 / 189: `(MmvdDistance <<
  2) * MmvdSign`), and [`apply_mmvd_to_base`](src/inter.rs) folds the
  offset into a chosen base candidate's per-list MVs — the uni-pred
  case (eqs. 581 / 582) and the equal-POC-distance bi-pred shortcut
  (eqs. 557 – 560) are wired; asymmetric POC bi-pred (eqs. 561 – 580)
  rides alongside future BCW / DMVR work. Tables 103 / 104 / 105 ship
  as new `SyntaxCtx` variants `MmvdMergeFlag` / `MmvdCandFlag` /
  `MmvdDistanceIdx` with the spec initValue / shiftIdx pairs (Table 103
  `[26, 25] / [4, 4]`, Table 104 `[43, 43] / [10, 10]`, Table 105 `[60,
  59] / [0, 0]`). The leaf CU reader gains `read_mmvd_distance_idx`
  (TR `cMax = 7, cRiceParam = 0`: bin0 ctx-coded, bins 1..6 bypass)
  and `read_mmvd_direction_idx` (FL `cMax = 3`: 2 bypass bins MSB
  first); both ctxIdx selectors index by `init_type - 1` (P/B only,
  MMVD is never signalled in I slices). The §7.4.12.7 inference
  `merge_idx == mmvd_cand_flag` is folded into the parser so the
  reconstruction pipeline picks `mergeCandList[merge_idx]` uniformly.
  `CuToolFlags` gains `mmvd_enabled` + `ph_mmvd_fullpel_only`;
  `CtuWalker` gains [`set_ph_mmvd_fullpel_only`](src/ctu.rs) for
  plumbing the picture-header switch. The CTU walker invokes
  `derive_mmvd_offset` + `apply_mmvd_to_base` between merge-list
  selection and motion compensation when `mmvd_merge_flag == 1`, so
  the per-block motion field records the MMVD-corrected MV (not the
  base MV). Acceptance fixture
  [`decode_p_slice_mmvd_fires_and_decodes`](tests/reconstruct_pipeline.rs)
  synthesises a P-slice payload with `cu_skip = 1`, `mmvd_merge_flag =
  1`, `mmvd_cand_flag = 0`, `mmvd_distance_idx = 2` (1-luma offset),
  `mmvd_direction_idx = 0` (`+x`); the chosen base is the §8.5.2.2
  step 9 zero-MV pad, MMVD adds `(+16, 0)` 1/16-pel = `(+1, 0)` int-
  pel, and the test pins the byte-exact `ref[y][x + 1]` translated
  luma plane plus the broadcast `MotionField` carrying the corrected
  MV. Test count: 502 unit (was 492, +10 covering Table 17 fractional
  vs fullpel grids, all four Table 18 directions, eq. 188 `<< 2`
  scaling, the apply-to-base uni / bi-pred branches, and the
  `MergeData::default` MMVD-off invariant) + 23 integration (was 22,
  +1 MMVD acceptance).

- **Pairwise-average merge candidate (round-26, §8.5.2.4)** — the
  §8.5.2.2 step 8 invocation now lands in
  [`build_merge_cand_list`](src/inter.rs) /
  [`build_merge_cand_list_b`](src/inter.rs) between the §8.5.2.6 HMVP
  step and the §8.5.2.5 zero-MV pad. New
  `derive_pairwise_average_candidate` synthesises the avgCand from
  `mergeCandList[0]` and `mergeCandList[1]` per the spec's per-list
  four-way switch (both-active → average, only-p0 → copy p0, only-p1 →
  copy p1, neither → inactive on this list), with the §8.5.2.14
  `rightShift = 1, leftShift = 0` rounding implemented as a signed-
  magnitude divide-by-2-toward-zero in `round_mv_pairwise` (the spec
  rounding is **not** the same as Rust's arithmetic `>> 1` for
  negative sums: `(-1) >> 1 == -1` but `Sign(-1) * (Abs(-1) >> 1) ==
  0`). Trigger gates mirror §8.5.2.2 step 8 exactly:
  `numCurrMergeCand > 1 && numCurrMergeCand < MaxNumMergeCand` (the
  source-pair availability + room-left checks). For P-slices the
  spec's `numRefLists == 1` clause forces `refIdxL1avg = -1` and
  `predFlagL1avg = 0`, which the implementation enforces by skipping
  the L1 derivation. Acceptance fixture
  [`decode_p_slice_pairwise_average_fires_and_decodes`](tests/reconstruct_pipeline.rs)
  exercises a quad-split 16x16 P-slice where four 8x8 cu_skip CUs
  read the §8.5.2.11 Col candidate from a non-uniform reference
  motion field; CU3 (BR @(8,8)) builds a merge list whose pairwise-
  average lands at slot 5 with chosen MV `(-32, 0)` in 1/16-pel units
  (`(B1=(-16,0) + A1=(-48,0)) >> 1`), giving an integer-pel `(-2, 0)`
  translation that the test pins via byte-exact reconstruction of
  the BR quadrant against `mc_copy_block_int` (and via the post-
  decode motion-field assertion that CU3's broadcast MvField carries
  the avgCand MV — distinguishable from the Col / HMVP entries which
  would have surfaced as `(-64, 0)`). Test count: 492 unit (was 481,
  +11 covering the §8.5.2.14 signed-magnitude rounding edge cases,
  the four per-list switch arms, the `>1` and `<Max` gates, and the
  walk-order integration with both `build_merge_cand_list` /
  `build_merge_cand_list_b`) + 22 integration (was 21, +1 acceptance).

- **Temporal merge candidate (round-25, §8.5.2.11 / §8.5.2.12)** — the
  Col candidate now lands at §8.5.2.2 step 5 between the spatial walk
  and the §8.5.2.6 HMVP insertion. New
  [`derive_temporal_merge_candidate`](src/inter.rs) implements the
  bottom-right + centre-fallback collocated-position derivation of
  §8.5.2.11 (eqs. 592 – 597, with `(xColBr >> 3) << 3` 8x8 grid
  rounding and the same-CTB-row gate `yCb >> CtbLog2SizeY == yColBr >>
  CtbLog2SizeY`); intra / IBC / palette `colCb` short-circuit to
  `availableFlagLXCol = 0`. The §8.5.2.12 picked-MV scaling
  (eqs. 598 – 605) lands too: equal-distance / long-term-ref short-
  circuit at eq. 600 (just `Clip3(-2^17, 2^17 - 1, mvCol)`) and the
  general `tx = (16384 + |td|>>1)/td` /
  `distScaleFactor = clip(-4096, 4095, (tb*tx + 32) >> 6)` /
  `mvLXCol = clip(-2^17, 2^17 - 1, (distScaleFactor*mvCol + 128 -
  (prod>=0)) >> 8)` chain. The §8.5.2.15 temporal MV buffer compression
  is folded into the fetch as integer-pel rounding (`(mv >> 4) << 4`).
  [`build_merge_cand_list`] / [`build_merge_cand_list_b`] gain a
  leading `Option<MvField>` "Col" parameter that inserts the candidate
  at the spec-prescribed slot. New [`ReferencePicture`] field
  `motion_field: Option<MotionField>` carries the per-4x4 MV state of
  the collocated picture (`None` for intra-only references —
  derivation falls through to the `availableFlagCol = 0` branch).
  `CtuWalker` gains [`set_temporal_mvp`](src/ctu.rs) for plumbing
  `current_poc` / `ph_temporal_mvp_enabled_flag` /
  `sh_collocated_from_l0_flag` / `sh_collocated_ref_idx`, and a
  private `derive_col_candidate` that wraps the per-list invocation
  (uni-pred for P, fused L0+L1 for B) and feeds the result into the
  merge-list builder. Acceptance fixture
  [`decode_p_slice_temporal_merge_fires_and_decodes`](tests/reconstruct_pipeline.rs)
  decodes a 16x16 P-slice whose single CU has no spatial / no HMVP
  candidates; the chosen `mergeCandList[0]` is the Col MV scaled per
  POC distance, MC translates the reference picture by the scaled
  vector, and the test pins the byte-exact translated luma plane.
  Test count: 481 unit (was 472, +9 covering BR/centre fallback,
  CTB-row crossing, equal-distance + scaled-distance scaling, intra
  collocated rejection, no-MF short-circuit, walk-order spatial → Col
  → HMVP) + 21 integration (was 20, +1 acceptance).

- **HMVP multi-CU acceptance fixture (round-25)** — extends the
  round-24 HMVP wiring with an end-to-end black-box validator that
  drives multiple inter CUs through the merge-mode pull-in path.
  The new
  [`decode_p_slice_quad_split_exercises_hmvp_merge_pull_in`](tests/reconstruct_pipeline.rs)
  integration test synthesises a P-slice CABAC payload via
  [`cabac_enc::ArithEncoder`] for a 16x16 single-CTU picture
  quad-split into four 8x8 cu_skip + merge_idx = 0 leaf CUs
  (split_cu(1) → split_qt(1) at root, then four split_cu(0)
  followed by four (cu_skip(1), merge_idx(0)) pairs in z-order
  matching the decoder's parse-then-syntax bin sequence). After
  decode the test pins three round-24 invariants on the multi-CU
  path: (1) the picture matches the constant-64 reference frame
  byte-exactly (every chosen merge candidate resolves to the
  uni-pred zero-MV / refIdx 0 record across all four CUs, with
  `insert_hmvp_into_merge_list` invoked at least three times during
  the slice — once per CU2/CU3/CU4); (2)
  [`CtuWalker::hmvp_table`] post-decode contains 1..=`MAX_HMVP_CAND`
  entries with the `MvField` carrying `pred_flag_l0 = mode_inter =
  cu_skip_flag = true` / `pred_flag_l1 = false` / `ref_idx_l0 = 0`
  / `mv_l0 = ZERO` (the §8.5.2.16 dedup collapses all four
  identical pushes into a single retained entry); (3) every 4x4
  block of the per-picture motion field carries the chosen MvField,
  proving the broadcast in `reconstruct_leaf_cu_inter` ran for all
  four CUs. Brings the integration test count to 20 (was 19) on
  zero new lib-unit-test additions — the round-24 lib-unit suite
  already covered `insert_hmvp_into_merge_list` directly.

- **HMVP merge candidate insertion + table maintenance (round-24)** —
  the §8.5.2.6 history-based merging-candidate derivation and the
  §8.5.2.16 update process now land in `oxideav_h266::inter`. A new
  [`HmvpTable`](src/inter.rs) per-slice circular buffer of up to 5
  `MvField` records lives on the `CtuWalker` (reset to empty at
  `begin_slice` per the §7.3.11 `NumHmvpCand = 0` slice-start rule;
  for our single-tile fixture the CTU-column-tile-boundary reset
  collapses to the slice-start reset). The signatures of
  [`build_merge_cand_list`] and [`build_merge_cand_list_b`] gain a
  trailing `Option<&HmvpTable>` argument: when `Some`, §8.5.2.2 step
  7 now fires between the spatial walk and the zero-MV pad, invoking
  [`insert_hmvp_into_merge_list`] which walks the HMVP table newest-
  to-oldest (`HmvpCandList[NumHmvpCand − hMvpIdx]` with
  `hMvpIdx = 1..NumHmvpCand`), prunes duplicates against B1 / A1
  only for the two newest entries (`hMvpIdx ≤ 2`), and halts as soon
  as `numCurrMergeCand == MaxNumMergeCand − 1` (last slot reserved
  for the eventual zero-MV pad / pairwise / temporal candidate). The
  §8.5.2.16 update is wired into `CtuWalker::reconstruct_leaf_cu_inter`
  immediately after the per-CU motion-field broadcast: each just-
  decoded inter CU's MvField calls
  [`HmvpTable::update_with`](src/inter.rs), which removes any prior
  duplicate (by `mvf_matches`) and appends the new entry at the
  back, evicting the oldest (front) only when the buffer is at
  capacity *and* no duplicate was found. A new
  [`CtuWalker::hmvp_table`] read accessor exposes the table for
  test inspection. Verified by 12 new lib unit tests
  (`hmvp_table_new_is_empty_and_reset_clears`,
  `hmvp_update_appends_until_capacity`,
  `hmvp_update_evicts_oldest_when_full`,
  `hmvp_update_duplicate_promotes_to_newest`,
  `hmvp_update_duplicate_at_capacity_keeps_oldest`,
  `merge_list_inserts_hmvp_no_pruning_when_no_spatials`,
  `merge_list_hmvp_halts_one_short_of_max`,
  `merge_list_hmvp_prunes_against_b1_when_newest`,
  `merge_list_hmvp_does_not_prune_third_oldest_against_b1`,
  `merge_list_hmvp_skipped_when_spatials_already_max_minus_one`,
  `merge_list_b_inserts_hmvp_then_bipred_pad`,
  `merge_list_with_none_hmvp_is_spatial_only_pad_only`,
  `merge_list_empty_hmvp_skipped`) plus 1 new integration test
  (`decode_p_slice_populates_hmvp_table` — pins both the slice-start
  reset and the post-decode table contents after the all-skip
  P-slice fixture). Out of scope for this round (still surfaces
  `Error::Unsupported` upstream): the §8.5.2.4 pairwise-average
  candidate, the §8.5.2.11 temporal collocated merge candidate (the
  collocated-picture pointer plumbing via `sh_collocated_from_l0` /
  `sh_collocated_ref_idx` lives in r25+), MMVD, CIIP, GPM, subblock
  merge, AMVR, BCW (`bcwIdx != 0`), explicit weighted prediction
  (§8.5.6.6.3), BDOF (§8.5.6.5), DMVR, PROF (§8.5.6.4), dual-tree
  luma / chroma split, and the full inter residual decode
  (`cu_coded_flag` + `transform_tree()`).

- **B-slice merge / regular-merge subset (round-23)** — first bi-pred
  path lands. The CTU walker now accepts B-slices via `begin_slice`
  (the B-slice gate is dropped); a new `set_ref_pic_list_l1` mirror
  installs `RefPicList[1]` alongside the existing
  `set_ref_pic_list_l0`; the `MvField` per-4×4-block record carries
  `mv_l1` / `ref_idx_l1` / `pred_flag_l1` slots in addition to the
  L0 trio so subsequent CUs read both list halves during their merge
  derivation. The §8.5.2.2 step-9 zero-MV padding gains a B-slice
  variant ([`build_merge_cand_list_b`](src/inter.rs)) that emits
  bi-pred zero-MV candidates (`predFlagL0 == predFlagL1 == 1,
  refIdxL0 == refIdxL1 == 0`) per spec; the `mvf_matches` redundancy
  check now compares both list halves so two candidates that share
  L0 but differ on L1 are correctly *not* collapsed. The §8.5.6.6.2
  eq. 980 default-weighted bi-pred composition (BCW disabled,
  weighted-pred disabled) ships as `bi_pred_avg_8bit` —
  `(predL0 + predL1 + 1) >> 1` over per-list 8-bit prediction
  scratch planes, with [`predict_luma_block_bipred`] /
  [`predict_chroma_block_bipred`] driving the per-list §8.5.6.3
  invocations into matching scratch buffers and compositing into the
  final destination. `CtuWalker::reconstruct_leaf_cu_inter` now
  dispatches the L0-only / L1-only / bi-pred trichotomy from the
  chosen merge candidate's `pred_flag_lN` flags. Verified by 10 new
  lib unit tests in `inter::tests` (UNAVAILABLE shape, `mvf_matches`
  L1 distinction, `build_merge_cand_list_b` bi-pred padding,
  `bi_pred_avg_8bit` DC-preservation across all 256 sample values
  + spec-formula spot-checks + bounds rejection,
  `predict_luma_block_bipred` constant-ref invariant + per-list
  byte-equivalence pin against the trusted single-list helpers,
  same chroma 4-tap byte-equivalence pin) plus 2 new integration
  tests in `tests/reconstruct_pipeline.rs`
  (`decode_b_slice_all_skip_bipred_matches_average` synthesises a
  B-slice CABAC payload via [`cabac_enc::ArithEncoder`]
  (split_cu_flag(0) → cu_skip_flag(1) at init_type 2 →
  merge_idx-bin0(0)) and verifies the decoded picture is byte-exactly
  the §8.5.6.6.2 average of two distinct deterministic L0 / L1 ramps;
  `decode_b_slice_writes_bipred_motion_field` verifies the per-CU
  motion-field write-back propagates `pred_flag_l0 == pred_flag_l1
  == true` + `ref_idx_l0 == ref_idx_l1 == 0` onto every 4×4 block).
  Out of scope for this round (still surfaces `Error::Unsupported`
  upstream): the §8.5.2.6 HMVP table, the §8.5.2.4 pairwise-average
  candidate, the §8.5.2.11 temporal collocated candidate, MMVD,
  CIIP, GPM, subblock merge, AMVR, BCW (`bcwIdx != 0`), explicit
  weighted prediction (§8.5.6.6.3), BDOF (§8.5.6.5), DMVR, PROF
  (§8.5.6.4), dual-tree luma / chroma split, and the full inter
  residual decode (`cu_coded_flag` + `transform_tree()`).

- **§8.5.6.3 fractional-pel motion compensation (round-22)** — the
  P-slice MC pipeline now handles sub-pel MVs end to end.
  [`predict_luma_block`](src/inter.rs) and [`predict_chroma_block`]
  (src/inter.rs) replace the round-21 `mc_copy_block_int` dispatch
  inside `ctu::CtuWalker::reconstruct_leaf_cu_inter`. The §8.5.6.3.2
  8-tap separable luma filter (Table 27, `hpelIfIdx == 0` — 16
  fractional positions, coefficients sum to 64) and the §8.5.6.3.4
  4-tap separable chroma filter (Table 33 — 32 fractional positions)
  are wired through a horizontal-then-vertical pipeline per eqs.
  932 – 936 (luma) and 950 – 954 (chroma) with picture-edge
  `Clip3(0, picW - 1, ...)` clamping per eqs. 930 – 931 / 948 – 949.
  The §8.5.6.6.2 default uni-pred clamp (eq. 978: `Clip3(0, 255,
  (predL0 + 32) >> 6)` at BitDepth 8) closes the chain. Integer-pel
  `(xFrac, yFrac) == (0, 0)` collapses byte-identical to the
  round-21 `mc_copy_block_int` path so the all-skip P-slice fixture
  still passes. 13 new unit tests in `inter::tests` (Table 27 / 33
  row-sum normalisation invariants, zero-MV memcpy passthrough, full
  16 × 16 luma + 32 × 32 chroma DC-preservation grids, per-Table-27-
  row spec-formula pins for both xFrac-only and yFrac-only paths,
  the half-pel `hpelIfIdx == 0` row, picture-edge clamping under a
  sub-pel MV, sub-pel self-roundtrip with PSNR = +∞, integer-pel
  cross-check vs `mc_copy_block_int`, and a chroma vertical-only
  ramp). Out of scope for this round (still surface
  `Error::Unsupported` upstream): affine-mode filter tables 30 / 31
  / 32, scaled-reference tables 28 / 29 / 34 / 35, BCW (§8.5.6.6.2
  bcwIdx ≠ 0), explicit weighted prediction (§8.5.6.6.3), BDOF
  (§8.5.6.5), DMVR (§8.5.6.3.2 dmvrFlag clamp), PROF (§8.5.6.4),
  the §8.5.6.3.3 cbProfFlag / bdofFlag integer-fetching fast path,
  RPR (reference-picture resampling), wraparound MC, and the
  subpicture treated-as-pic clamping.

- **P-slice inter coding (round-21 subset)** — first inter path lands
  for the smallest viable scope: `cu_skip_flag` + `general_merge_flag`
  (inferred to 1 when skip) + `merge_data()` regular-merge subtree
  (`merge_idx`). New `inter` module hosts the `MotionVector` /
  `MvField` / `MotionField` per-4×4-block grid, `ReferencePicture`,
  `derive_spatial_merge_candidates` (§8.5.2.3 — B1 → A1 → B0 → A0 →
  B2 walk with the §6.4.4 availability + Log2ParMrgLevel suppression
  + the spec's redundancy checks), `build_merge_cand_list` (§8.5.2.2
  step 5 spatial-only assembly + step 9 zero-MV padding to
  `MaxNumMergeCand`), and `mc_copy_block_int` for §8.5.6 integer-pel
  motion compensation (luma + 4:2:0 chroma) with picture-edge clamping.
  CABAC tables for `cu_skip_flag` (Table 64), `general_merge_flag`
  (Table 82), `regular_merge_flag` (Table 102) and `merge_idx`
  (Table 109) are wired through the new `LeafCuCtxs::init_with_init_type`
  entry point with §9.3.2.2 / Table 51 init-type derivation
  (I → 0; P → 1/2 from `sh_cabac_init_flag`; B → 2/1). The CTU walker
  now accepts P-slices via `begin_slice` (B remains unsupported until
  the bi-pred path lands), drives `set_ref_pic_list_l0` from the
  caller, and `reconstruct_leaf_cu` dispatches into a new
  `reconstruct_leaf_cu_inter` that builds the spatial merge list,
  picks `mergeCandList[merge_idx]`, runs MC, and broadcasts the chosen
  `MvField` across every 4×4 block of the CU so subsequent CUs read
  it during their own merge derivation. 9 new lib unit tests
  (`inter::tests`) + 2 new integration tests
  (`decode_p_slice_all_skip_matches_reference` and
  `decode_p_slice_writes_motion_field`) — the all-skip end-to-end
  test synthesises a CABAC payload via
  [`cabac_enc::ArithEncoder`](src/cabac_enc.rs) (split_cu_flag(0) →
  cu_skip_flag(1) → merge_idx-bin0(0)) and verifies the decoded P
  picture is byte-identical to a hand-painted reference frame. Out
  of scope for this round (= still surfaces `Error::Unsupported`):
  non-merge inter CUs (mvd_coding), non-skip merge CUs (cu_coded_flag
  + residual), MMVD, CIIP, GPM, subblock merge, AMVR, BCW, fractional
  MVs, B-slices, the §8.5.2.6 HMVP table, the §8.5.2.4 pairwise
  average, and the §8.5.2.11 temporal collocated candidate.

- **ISP — Intra Sub-Partitions** — round-20 win. New `isp` module
  implements the §7.4.12.2 / §8.4.5.1 sub-partition derivation:
  `num_intra_subpartitions` covers Table 13 (NoSplit → 1, (4,8) /
  (8,4) → 2, else → 4) and `iter_isp_partitions` materialises the
  per-partition `nW`, `nH`, `nPbW = max(4, nW)`, `pbFactor`,
  `xPartIdx`, `yPartIdx`, `xPartPbIdx` from eqs. 251 – 260. The
  leaf-CU reader gains `decode_transform_unit_isp` which walks each
  subpartition's `transform_unit()` per §7.3.11.10: chroma CBFs are
  read only on the last partition, `tu_y_coded_flag` is read per
  partition with `InferTuCbfLuma` inferring 1 for the last partition
  when every prior CBF was 0. `LeafCuResidual` gains
  `luma_subparts: Vec<LeafCuLumaSubpart>` to carry the per-partition
  geometry + level array. `ctu::CtuWalker::reconstruct_leaf_cu`
  dispatches into `reconstruct_leaf_cu_isp_luma`, which walks the
  subpartitions in spec order and reconstructs each one — predicting
  off the partially-reconstructed plane so partition `i+1` reads
  freshly-written samples from partition `i`. The `pbFactor == 2`
  case (vertical splits with `nW ∈ {1, 2}`) caches the prediction
  window across the paired partitions per eq. 260. Chroma stays
  un-split (eqs. 251 – 254 only fire for `cIdx == 0`). 11 new tests
  (7 in `isp::tests`, 4 in `ctu::tests`) cover the partition
  geometry, ref-dimension derivation, CU walks for HOR/VER splits,
  the small-CU two-partition cases, the `pbFactor == 2` window-share
  path, and a CU with a non-zero residual landing only on the last
  subpartition.

- **CCLM — Cross-Component Linear Model intra prediction** — round-19
  win. `cclm::predict_cclm` runs the §8.4.5.2.14 pipeline end to end:
  the §6.4.4-style neighbour availability collapse (eqs. 359 – 362),
  the §8.4.5.2.14 numIs4N / pickPosN derivation (eq. 364), the
  down-sampled-luma kernels (eqs. 366 – 369; both
  `sps_chroma_vertical_collocated_flag` branches wired), the selected
  neighbour kernels (eqs. 370 – 377 with the `bCTUboundary` 3-tap
  fallback per eq. 373), the 4-point min-max regression (eqs. 386 –
  389), the `(a, b, k)` derivation including the `divSigTable[]` of
  eq. 400 (eqs. 390 – 403), and the eq. 404 `Clip1` predictor. The
  4:2:0 chroma surround is the supported configuration; 4:2:2 / 4:4:4
  branches are wired in the helper but not exercised yet. Wired into
  `ctu::CtuWalker::reconstruct_chroma_plane` so chroma TBs flagged
  with `IntraPredModeC ∈ {81, 82, 83}` reconstruct end to end through
  `INTRA_LT_CCLM` / `INTRA_L_CCLM` / `INTRA_T_CCLM` instead of being
  collapsed to PLANAR. Covered by 13 lib unit tests in `cclm.rs`
  (constant-neighbour identity, mid-grey fallback, mode validation,
  divSigTable spot-check, pickPos derivation x3, 10-bit fallback,
  `(a, b, k)` derivation diff-zero + spot-check, ramp recovery,
  LumaPlane edge clamping, T_CCLM extended-top neighbour) plus 2
  CTU-level smoke tests
  (`reconstruct_leaf_cu_cclm_lt_runs_pipeline` and
  `reconstruct_leaf_cu_cclm_t_picture_edge_writes_mid_grey`).

- **MIP — Matrix-based Intra Prediction** — round-19 win.
  `mip::predict_mip` runs the §8.4.5.2.2 pipeline end to end:
  §8.4.5.2.3 boundary downsampling (rectangular box filter), the
  matrix-vector product against the `mWeight` tables (§8.4.5.2.4), the
  `intra_mip_transposed_flag` block transpose, and §8.4.5.2.5
  upsampling (separable horizontal then vertical) for blocks larger
  than `predSize`. The 30 weight matrices (16 / 8 / 6 modes for
  `mipSizeId = 0 / 1 / 2`, all values in [0, 127]) come straight from
  ITU-T H.266 (V4, 01/2026) Tables 276..305 and live in `mip_tables`.
  Wired into `ctu::CtuWalker::reconstruct_leaf_cu` so leaf CUs flagged
  with `intra_mip_flag` reconstruct end to end instead of surfacing
  `Error::Unsupported`. Covered by 18 lib unit tests (size-id
  derivation, downsampling identity / box-filter, weight-table value
  range, spec-row spot-checks, constant-reference invariants for
  4×4 / 8×8 / 16×16 / 16×8 / 8×16 / 64×64, upsampling identity,
  transpose changes output, output-range clipping, error paths) plus
  2 CTU-level smoke tests
  (`reconstruct_leaf_cu_mip_runs_pipeline` and
  `reconstruct_leaf_cu_mip_transposed_runs_pipeline`).

- **ALF fixed-filter family + CC-ALF apply** — round-17 wins.
  `alf_fixed::ALF_FIX_FILT_COEFF` (64 × 12) and
  `ALF_CLASS_TO_FILT_MAP` (16 × 25) ship the §7.4.3.18 eqs. 90 / 91
  tables, transposed at transcription time so in-code indexing matches
  the spec's symbolic `[i][j]` / `[m][n]` convention. The §8.8.5.2
  `resolve_luma_filter_set` now resolves `AlfCtbFiltSetIdxY < 16` via
  the fixed-filter path (eqs. 1437 / 1438) — previously surfaced as
  "luma off". CC-ALF (§8.8.5.7) runs as a second `apply_alf` pass
  reading the pre-luma-ALF snapshot per eq. 1515; Table 47 yP1 / yP2
  vertical offsets and the eq. 1517 `SubHeightC == 1` row-suppression
  guard land alongside. `AlfApsBinding` gains `cc_cb_aps` / `cc_cr_aps`
  slots + `is_all_off` now considers `cc_*_idc` so CC-ALF-only CTBs
  trigger the apply pass.
- **Forward-side CABAC engine** (`cabac_enc::ArithEncoder`) — round-16
  primitive that mirrors the §9.3.4.3 decoder. `encode_decision` /
  `encode_bypass` / `encode_terminate` + `finish()` produce a byte
  stream that round-trips bit-identically through `cabac::ArithDecoder`,
  with shared `ContextModel` so the §9.3.4.3.2.2 dual-exponential
  probability state stays in lockstep. Validated by 11 self-tests
  including a 4096-bin pseudo-random stress and an integration test
  using the real `tables::SyntaxCtx` bundles.
- **Forward DCT-II + flat quantisation** (`transform_fwd`) — encoder
  duals of `transform::inverse_transform_2d` and
  `dequant::dequantize_tb_flat`. `forward_dct_ii_1d` /
  `forward_dct_ii_2d` apply the 64×64 trMatrix transposed (the
  matrix is orthogonal up to scale per §8.7.4.5);
  `quantize_tb_flat` is the integer dual of eq. 1155.
- §8.8.4 SAO (sample adaptive offset) — Edge Offset (4 classes per
  Table 11) and Band Offset modes per §8.8.4.2 eqs. 1424 – 1435 +
  Table 44. Per-CTB params consumed via the new `sao::SaoPicture` /
  `SaoCtbParams` types and `CtuWalker::set_sao_picture`. Wired into
  `CtuWalker::apply_in_loop_filters` after deblocking.
- DCT-II size-2 inverse transform — re-uses the 64×64 trMatrix entries
  at columns 0 / 32. Unblocks 2×2 / 2×4 / 4×2 chroma TBs (4×4 / 4×8 /
  8×4 luma CUs under 4:2:0); the chroma reconstruction path now runs
  dequant + IDCT for those sizes instead of the previous bypass.

## [0.0.4](https://github.com/OxideAV/oxideav-h266/compare/v0.0.3...v0.0.4) - 2026-04-25

### Other

- drop oxideav-codec/oxideav-container shims, import from oxideav-core

## [0.0.3](https://github.com/OxideAV/oxideav-h266/compare/v0.0.2...v0.0.3) - 2026-04-24

### Other

- spec-exact residual ctxInc + 3-pass walker + §8.7.3 dequant
- forward-bitstream encoder scaffold (VPS/SPS/PPS/PH/IDR)
- CBF reads + last-sig-coeff + sub-block residual walker
- leaf-CU syntax reader + MPM/chroma intra-mode derivation

## [0.0.2](https://github.com/OxideAV/oxideav-h266/compare/v0.0.1...v0.0.2) - 2026-04-24

### Other

- CTU walker scaffold (picture geometry, slice CABAC init, coding_tree dispatch)
- PPS partition block + slice_address derivation
- slice_header tail past deblocking (dep_quant, extension, byte_alignment)
- stateful picture_header_structure() tail parser
- parse header-level ref_pic_lists() block
- stateful slice header — §7.3.7 through sh_qp_delta / deblocking
- PPS tail — cabac/init + chroma QP + deblocking + info_in_ph flags
- RefPicList0 / RefPicList1 construction (§8.3.2)
- SPS subpicture block + HRD timing + VUI + sps_extension tail
- HRD timing parameter parsers (§7.3.5)
- ref_pic_list_struct() — ST / LT / ILRP entries (§7.3.10, §7.4.11)
- SPS tail — dpb_parameters + partition constraints + tool flags
- DCI + OPI RBSP parsers (§7.3.2.1, §7.3.2.2)
- residual decode + reconstruction helpers (§7.4.11.8, §8.7.5)
- angular intra (subset) + reference substitution (§8.4.5.2)
- coding-tree walker (§7.3.11.4) — I-slice subset
- diagonal scan + 4x4 sub-block partitioning (§7.4.11.9, §6.5.2)
- CABAC per-syntax-element initValue / shiftIdx tables
- add 2D inverse transform composition + intra DC / planar
- add ctx module for per-syntax-element CABAC ctxInc derivations
- land DCT-II tables + size 16/32 DST-VII/DCT-VIII kernels
- inverse DST-VII / DCT-VIII 4×4 and 8×8 kernels (§8.7.4)
- CABAC arithmetic decoding engine (§9.3)

- Foundation scaffold: NAL unit framing, RBSP extraction, Exp-Golomb bit
  reader, and the VPS/SPS/PPS/APS + picture/slice header parsers
  (§7.3.2). No CTU reconstruction yet.
