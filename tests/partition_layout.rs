//! Picture partitioning layouts (subpictures, tiles, rectangular
//! slices) against the limits the standard puts on them, and the cost
//! of a slice header on pictures with many of each
//! (OxideAV/oxideav-h266#13).
//!
//! * §6.3.1: subpictures and slices partition the picture, so neither
//!   can outnumber its CTUs, overlap, or leave a CTU out.
//! * §7.4.3.4 / §7.4.3.5 with Table A.2: both counts are at most
//!   `MaxSlicesPerAu` of the level the SPS states (level 15.5 has no
//!   limit).
//! * The §6.5.1 layout depends on the SPS and the PPS only: the stream
//!   decoder derives it once per pair, and a slice header costs its
//!   own syntax whatever the size of the layout.

#[path = "common/partition_streams.rs"]
mod partition_streams;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::{Duration, Instant};

use oxideav_h266::nal::NalUnitType;
use oxideav_h266::pps::parse_pps;
use oxideav_h266::slice_header::{PhState, parse_slice_header_stateful_with_scan};
use oxideav_h266::sps::parse_sps;
use oxideav_h266::stream::{DecodedPicture, StreamDecoder};
use oxideav_h266::tile_scan::TileScan;
use partition_streams::{
    Slices, Subpic, Subpics, ceil_log2, grid_layout, idr_slice_rbsp, nal, pps_rbsp, sps_rbsp,
    subpic_id_bits, tiny_picture_many_partitions, tiny_picture_stream,
};

// Level idc values of Table A.2 (majorNum * 16 + minorNum * 3).
const LEVEL_4_0: u8 = 64;
const LEVEL_6_0: u8 = 96;
const LEVEL_6_3: u8 = 105;
const LEVEL_15_5: u8 = 255;

/// Counts the bytes and calls of the current thread's allocations, so
/// a test can bound what a piece of work allocates without being
/// disturbed by the tests running beside it.
struct CountingAlloc;

thread_local! {
    static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
    static ALLOC_CALLS: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_BYTES.with(|c| c.set(c.get() + layout.size() as u64));
        ALLOC_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_BYTES.with(|c| c.set(c.get() + new_size as u64));
        ALLOC_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// `(bytes, calls)` allocated by this thread while `f` runs.
fn allocations_of<T>(f: impl FnOnce() -> T) -> (T, u64, u64) {
    let (b0, c0) = (ALLOC_BYTES.with(Cell::get), ALLOC_CALLS.with(Cell::get));
    let out = f();
    (
        out,
        ALLOC_BYTES.with(Cell::get) - b0,
        ALLOC_CALLS.with(Cell::get) - c0,
    )
}

fn no_sink() -> impl FnMut(DecodedPicture) {
    |_p| {}
}

/// Slice NALs (header + two bytes of data) of one picture over a
/// [`grid_layout`]: slice `i` is slice `i % w` of subpicture `i / w`.
fn grid_slice_nals(w: u32, h: u32) -> Vec<Vec<u8>> {
    (0..w * h)
        .map(|i| {
            nal(
                NalUnitType::IdrNLp,
                &idr_slice_rbsp(
                    i == 0,
                    0,
                    Some((i / w, subpic_id_bits(h))),
                    (i % w, ceil_log2(w)),
                    &[0x80, 0x00],
                ),
            )
        })
        .collect()
}

/// The stream of the report: 4096 whole-picture subpictures and 2048
/// slices on a picture of two CTUs. Its SPS is refused (more
/// subpictures than CTUs), every slice after it is refused for want of
/// a parameter set, and the whole stream costs next to nothing —
/// before, each slice header took milliseconds.
#[test]
fn reported_stream_is_refused_at_once() {
    let (sps, pps) = tiny_picture_many_partitions(4096, 2048);
    let e = parse_sps(&sps).unwrap_err().to_string();
    assert!(e.contains("does not fit a picture of 2x1 CTUs"), "{e}");
    let e = parse_pps(&pps).unwrap_err().to_string();
    assert!(e.contains("does not fit 2 tile columns"), "{e}");

    // 500 pictures = 1000 slice NALs. A caller that stops at the first
    // error and one that goes on with the next NAL both finish at
    // once.
    let stream = tiny_picture_stream(4096, 2048, 500);
    let t = Instant::now();
    let mut dec = StreamDecoder::new();
    assert!(dec.decode_annex_b(&stream, &mut no_sink()).is_err());
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    let mut refused = 0;
    for n in oxideav_h266::nal::iter_annex_b(&stream) {
        refused += dec.push_nal(n.raw, &mut sink).is_err() as u32;
    }
    assert_eq!(refused, 1002, "SPS, PPS and every slice are refused");
    let elapsed = t.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "1000 refused slice NALs took {elapsed:?}"
    );
}

/// The same layout scaled to what the counts alone allow (two
/// subpictures, two slices on two CTUs) is a legal stream; one more of
/// either is not.
#[test]
fn counts_are_bounded_by_the_ctus_of_the_picture() {
    // Two subpictures side by side, two one-tile slices.
    let halves = Subpics::Explicit(vec![
        Subpic {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        },
        Subpic {
            x: 1,
            y: 0,
            w: 1,
            h: 1,
        },
    ]);
    let sps = parse_sps(&sps_rbsp(64, 32, None, &halves)).unwrap();
    let pps = parse_pps(&pps_rbsp(64, 32, 1, 1, &Slices::PerTile)).unwrap();
    let scan = TileScan::derive(&sps, &pps).unwrap();
    assert_eq!(scan.num_slices_in_subpic, vec![1, 1]);

    // Whole-picture subpictures overlap.
    let (sps2, _) = tiny_picture_many_partitions(2, 2);
    let e = parse_sps(&sps2).unwrap_err().to_string();
    assert!(e.contains("overlaps subpicture 0"), "{e}");
    // Three subpictures on two CTUs.
    let (sps3, _) = tiny_picture_many_partitions(3, 2);
    let e = parse_sps(&sps3).unwrap_err().to_string();
    assert!(e.contains("does not fit a picture of 2x1 CTUs"), "{e}");
    // A subpicture layout with a hole: 4x1 CTUs, two subpictures of
    // one CTU each at x = 0 and x = 3 (the last one's width is
    // inferred to reach the right edge, so put the hole in between).
    let holed = Subpics::Explicit(vec![
        Subpic {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        },
        Subpic {
            x: 3,
            y: 0,
            w: 1,
            h: 1,
        },
    ]);
    let e = parse_sps(&sps_rbsp(128, 32, None, &holed))
        .unwrap_err()
        .to_string();
    assert!(e.contains("cover 2 of 4 CTUs"), "{e}");
    // Same-size subpictures whose count disagrees with the grid.
    let e = parse_sps(&sps_rbsp(
        128,
        32,
        None,
        &Subpics::SameSize {
            count: 3,
            w: 2,
            h: 1,
        },
    ))
    .unwrap_err()
    .to_string();
    assert!(e.contains("do not tile"), "{e}");

    // Slices revisiting tiles: four slices on four one-CTU tiles that
    // take tiles 0, 1, 0 and then the rest.
    let e = parse_pps(&pps_rbsp(
        128,
        32,
        1,
        1,
        &Slices::Deltas {
            count: 4,
            deltas: vec![1, -1],
        },
    ))
    .unwrap_err()
    .to_string();
    assert!(e.contains("slices overlap"), "{e}");
    // Five slices on four tiles of one CTU row.
    let e = parse_pps(&pps_rbsp(
        128,
        32,
        1,
        1,
        &Slices::Deltas {
            count: 5,
            deltas: vec![1],
        },
    ))
    .unwrap_err()
    .to_string();
    assert!(e.contains("does not fit 4 tile columns"), "{e}");
}

/// Large pictures really carry thousands of subpictures and slices
/// (level 15.5, or an SPS without a level): 4096 and 16384 one-CTU
/// slices in 64 and 128 subpictures, and 4096 one-CTU subpictures with
/// a slice each. Every slice header resolves to its own picture-level
/// slice index.
#[test]
fn large_layouts_are_accepted() {
    for (w, h, level) in [
        (64u32, 64u32, None),
        (64, 64, Some(LEVEL_15_5)),
        (128, 128, None),
    ] {
        let (sps, pps) = grid_layout(w, h, level);
        let sps = parse_sps(&sps).unwrap();
        let pps = parse_pps(&pps).unwrap();
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.ctb_addr_in_slice.len() as u32, w * h);
        assert_eq!(scan.num_slices_in_subpic, vec![w; h as usize]);
        let ph_state = PhState {
            nal_unit_type: NalUnitType::IdrNLp,
            ..Default::default()
        };
        for i in 0..w * h {
            let rbsp = idr_slice_rbsp(
                false,
                0,
                Some((i / w, subpic_id_bits(h))),
                (i % w, ceil_log2(w)),
                &[0x80, 0x00],
            );
            let sh =
                parse_slice_header_stateful_with_scan(&rbsp, &sps, &pps, &ph_state, &scan).unwrap();
            assert_eq!(sh.curr_subpic_idx, i / w);
            assert_eq!(sh.sh_slice_address, i % w);
            assert_eq!(sh.pic_level_slice_idx, i);
            assert_eq!(scan.ctb_addr_in_slice[i as usize], vec![i]);
        }
        // A subpicture ID or slice address past the layout is refused.
        let rbsp = idr_slice_rbsp(false, 0, Some((h, subpic_id_bits(h) + 1)), (0, 0), &[0x80]);
        let mut sps_wide = sps.clone();
        sps_wide.subpic_info.as_mut().unwrap().subpic_id_len_minus1 += 1;
        assert!(
            parse_slice_header_stateful_with_scan(&rbsp, &sps_wide, &pps, &ph_state, &scan)
                .is_err()
        );
    }

    // One subpicture and one slice per CTU.
    let (w, h) = (64u32, 64u32);
    let sps = parse_sps(&sps_rbsp(
        w * 32,
        h * 32,
        None,
        &Subpics::SameSize {
            count: w * h,
            w: 1,
            h: 1,
        },
    ))
    .unwrap();
    let pps = parse_pps(&pps_rbsp(w * 32, h * 32, 1, 1, &Slices::PerSubpic)).unwrap();
    let scan = TileScan::derive(&sps, &pps).unwrap();
    assert_eq!(scan.num_slices_in_subpic, vec![1; 4096]);
    for i in [0u32, 1, 63, 64, 2047, 4095] {
        assert_eq!(scan.subpic_idx_for_id(i), Some(i));
        assert_eq!(scan.pic_level_slice_idx(i, 0).unwrap(), i);
        assert_eq!(scan.ctb_addr_in_slice[i as usize], vec![i]);
    }
    assert_eq!(scan.subpic_idx_for_id(4096), None);
}

/// §7.4.3.4 / §7.4.3.5: `sps_num_subpics_minus1` and
/// `pps_num_slices_in_pic_minus1` are in `0..=MaxSlicesPerAu − 1` of
/// the level (Table A.2: 75 at level 4.0, 600 at 6.0, 1000 at 6.3,
/// none at 15.5).
#[test]
fn level_limits_bound_subpictures_and_slices() {
    // 16x16 CTUs: 16 subpictures, 256 slices.
    let activate = |level: Option<u8>| {
        let (sps, pps) = grid_layout(16, 16, level);
        let sps = parse_sps(&sps).unwrap();
        let pps = parse_pps(&pps).unwrap();
        TileScan::derive(&sps, &pps)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    let e = activate(Some(LEVEL_4_0)).unwrap_err();
    assert!(
        e.contains("256 slices in the picture exceed MaxSlicesPerAu (75)"),
        "{e}"
    );
    activate(Some(LEVEL_6_0)).unwrap();
    activate(Some(LEVEL_15_5)).unwrap();
    activate(None).unwrap();

    // 256 one-CTU subpictures.
    let subpics = Subpics::SameSize {
        count: 256,
        w: 1,
        h: 1,
    };
    let e = parse_sps(&sps_rbsp(512, 512, Some(LEVEL_4_0), &subpics))
        .unwrap_err()
        .to_string();
    assert!(e.contains("exceeds MaxSlicesPerAu (75)"), "{e}");
    parse_sps(&sps_rbsp(512, 512, Some(LEVEL_6_0), &subpics)).unwrap();
    // 1024 of them: past level 6.3, fine without a limit.
    let subpics = Subpics::SameSize {
        count: 1024,
        w: 1,
        h: 1,
    };
    let e = parse_sps(&sps_rbsp(1024, 1024, Some(LEVEL_6_3), &subpics))
        .unwrap_err()
        .to_string();
    assert!(e.contains("exceeds MaxSlicesPerAu (1000)"), "{e}");
    parse_sps(&sps_rbsp(1024, 1024, Some(LEVEL_15_5), &subpics)).unwrap();

    // Through the stream decoder the PPS is taken into the pool and
    // the pair is refused when a slice activates it.
    let (sps, pps) = grid_layout(16, 16, Some(LEVEL_4_0));
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps), &mut sink)
        .unwrap();
    dec.push_nal(&nal(NalUnitType::PpsNut, &pps), &mut sink)
        .unwrap();
    let first = &grid_slice_nals(16, 16)[0];
    for _ in 0..8 {
        let e = dec.push_nal(first, &mut sink).unwrap_err().to_string();
        assert!(e.contains("MaxSlicesPerAu (75)"), "{e}");
    }
}

/// What the stream decoder allocates for one slice NAL of a picture
/// that is already open, averaged over `probe` NALs.
fn bytes_per_slice_nal(w: u32, h: u32, probe: usize) -> (u64, u64) {
    let (sps, pps) = grid_layout(w, h, None);
    let nals = grid_slice_nals(w, h);
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps), &mut sink)
        .unwrap();
    dec.push_nal(&nal(NalUnitType::PpsNut, &pps), &mut sink)
        .unwrap();
    // The first slice opens the picture and derives the layout.
    dec.push_nal(&nals[0], &mut sink).unwrap();
    let ((), bytes, calls) = allocations_of(|| {
        for n in &nals[1..=probe] {
            dec.push_nal(n, &mut sink).unwrap();
        }
    });
    (bytes / probe as u64, calls / probe as u64)
}

/// A slice header costs its own syntax: the stream decoder allocates
/// the same for a slice NAL of a 16x16-CTU picture with 256 slices as
/// for one of a 128x128-CTU picture with 16384 slices, and little in
/// absolute terms. (Deriving the layout for every slice header, as
/// before, allocated the CTB lists of every slice each time: hundreds
/// of kilobytes per NAL on the large picture.)
#[test]
fn slice_header_cost_does_not_grow_with_the_layout() {
    let (small_bytes, small_calls) = bytes_per_slice_nal(16, 16, 200);
    let (large_bytes, large_calls) = bytes_per_slice_nal(128, 128, 200);
    println!(
        "per slice NAL: {small_bytes} B / {small_calls} allocations (256 slices), \
         {large_bytes} B / {large_calls} (16384 slices)"
    );
    assert!(
        small_bytes < 8 * 1024 && large_bytes < 8 * 1024,
        "bytes per slice NAL: {small_bytes} (256 slices), {large_bytes} (16384 slices)"
    );
    assert!(
        large_bytes <= small_bytes + 256 && large_calls <= small_calls + 2,
        "per slice NAL: {small_bytes} B / {small_calls} allocations with 256 slices, \
         {large_bytes} B / {large_calls} with 16384"
    );

    // Time, with a bound far above the measured cost (well under a
    // microsecond per NAL in a release build): 16384 slice NALs of the
    // large picture. Before, 2025 slices already cost 0.1 ms per NAL.
    let (sps, pps) = grid_layout(128, 128, None);
    let nals = grid_slice_nals(128, 128);
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps), &mut sink)
        .unwrap();
    dec.push_nal(&nal(NalUnitType::PpsNut, &pps), &mut sink)
        .unwrap();
    let t = Instant::now();
    for n in &nals {
        dec.push_nal(n, &mut sink).unwrap();
    }
    let elapsed = t.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "16384 slice NALs took {elapsed:?}"
    );
}

/// A PPS whose picture size does not fit its SPS is refused before the
/// layout is derived, and the refusal is remembered: every further
/// slice NAL that refers to the pair gets the same error for the price
/// of a table lookup, until a parameter set is replaced.
#[test]
fn a_refused_pair_is_not_derived_again() {
    // SPS: 512x512 without resolution change. PPS: 4096x4096, one
    // slice per CTU (16384 of them).
    let sps = sps_rbsp(512, 512, None, &Subpics::None);
    let (_, pps) = grid_layout(128, 128, None);
    let slice = nal(
        NalUnitType::IdrNLp,
        &idr_slice_rbsp(true, 0, None, (0, 14), &[0x80, 0x00]),
    );
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps), &mut sink)
        .unwrap();
    dec.push_nal(&nal(NalUnitType::PpsNut, &pps), &mut sink)
        .unwrap();
    let first = dec.push_nal(&slice, &mut sink).unwrap_err().to_string();
    assert!(first.contains("does not fit the SPS"), "{first}");
    let (errors, bytes, _) = allocations_of(|| {
        (0..1000)
            .map(|_| dec.push_nal(&slice, &mut sink).unwrap_err().to_string())
            .collect::<Vec<_>>()
    });
    assert!(errors.iter().all(|e| *e == first));
    assert!(
        bytes / 1000 < 4096,
        "a refused slice NAL allocates {} bytes",
        bytes / 1000
    );

    // A matching SPS replaces the old one: the pair is derived and the
    // same slice NAL is taken.
    let (sps_ok, _) = grid_layout(128, 128, None);
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps_ok), &mut sink)
        .unwrap();
    let with_subpic = nal(
        NalUnitType::IdrNLp,
        &idr_slice_rbsp(true, 0, Some((0, 7)), (0, 7), &[0x80, 0x00]),
    );
    dec.push_nal(&with_subpic, &mut sink).unwrap();
}

/// Streams repeat their parameter sets (at every random access point,
/// some before every picture). A parameter set that arrives again
/// unchanged leaves the derived layout in place; a changed one drops
/// it.
#[test]
fn resent_parameter_sets_keep_the_layout() {
    let (w, h) = (16u32, 16u32);
    let (sps, pps) = grid_layout(w, h, None);
    let first = &grid_slice_nals(w, h)[0];
    let mut dec = StreamDecoder::new();
    let mut sink = no_sink();
    let sps_nal = nal(NalUnitType::SpsNut, &sps);
    let pps_nal = nal(NalUnitType::PpsNut, &pps);
    dec.push_nal(&sps_nal, &mut sink).unwrap();
    dec.push_nal(&pps_nal, &mut sink).unwrap();
    // First activation: the layout is derived (a CTB list per slice,
    // so more allocations than the picture has slices).
    let (res, _, derive_calls) = allocations_of(|| dec.push_nal(first, &mut sink));
    res.unwrap();
    assert!(
        derive_calls > u64::from(w * h),
        "{derive_calls} allocations"
    );

    // The open picture (one slice of made-up data) ends when the next
    // parameter set arrives; whatever its decode reports is not the
    // point here.
    let _ = dec.push_nal(&sps_nal, &mut sink);
    dec.reset_pictures();
    dec.push_nal(&sps_nal, &mut sink).unwrap();
    dec.push_nal(&pps_nal, &mut sink).unwrap();
    let (res, _, calls) = allocations_of(|| dec.push_nal(first, &mut sink));
    res.unwrap();
    assert!(
        calls < 64,
        "{calls} allocations for a slice NAL after unchanged parameter sets"
    );

    // A different SPS (the same layout, now with a level) under the
    // same id: derived again.
    let _ = dec.push_nal(&sps_nal, &mut sink);
    dec.reset_pictures();
    let (sps_level, _) = grid_layout(w, h, Some(LEVEL_15_5));
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps_level), &mut sink)
        .unwrap();
    let (res, _, calls) = allocations_of(|| dec.push_nal(first, &mut sink));
    res.unwrap();
    assert!(
        calls > u64::from(w * h),
        "{calls} allocations after a changed SPS"
    );
    // And a different PPS (single slice per subpicture) likewise.
    let _ = dec.push_nal(&sps_nal, &mut sink);
    dec.reset_pictures();
    dec.push_nal(&nal(NalUnitType::SpsNut, &sps_level), &mut sink)
        .unwrap();
    let pps_rows = pps_rbsp(w * 32, h * 32, 1, 1, &Slices::PerSubpic);
    dec.push_nal(&nal(NalUnitType::PpsNut, &pps_rows), &mut sink)
        .unwrap();
    let row_slice = nal(
        NalUnitType::IdrNLp,
        &idr_slice_rbsp(true, 0, Some((0, subpic_id_bits(h))), (0, 0), &[0x80, 0x00]),
    );
    let (res, _, calls) = allocations_of(|| dec.push_nal(&row_slice, &mut sink));
    res.unwrap();
    assert!(
        calls > u64::from(h),
        "{calls} allocations after a changed PPS"
    );
}

/// With `H266_LAYOUT_SEED_DIR` set, writes the streams of this file as
/// Annex-B files (seeds for the `parse_annexb` / `registry_decode`
/// fuzz targets). Does nothing otherwise.
#[test]
fn write_layout_streams_when_asked() {
    let Some(dir) = std::env::var_os("H266_LAYOUT_SEED_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let stream = |sps: &[u8], pps: &[u8], slices: &[Vec<u8>]| {
        let mut out = Vec::new();
        for n in [nal(NalUnitType::SpsNut, sps), nal(NalUnitType::PpsNut, pps)]
            .iter()
            .chain(slices)
        {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(n);
        }
        out
    };
    std::fs::write(
        dir.join("tiny_many.266"),
        tiny_picture_stream(4096, 2048, 2),
    )
    .unwrap();
    std::fs::write(dir.join("tiny_two.266"), tiny_picture_stream(2, 2, 2)).unwrap();
    for (w, h) in [(2u32, 2u32), (4, 3), (16, 16)] {
        let (sps, pps) = grid_layout(w, h, None);
        std::fs::write(
            dir.join(format!("grid_{w}x{h}.266")),
            stream(&sps, &pps, &grid_slice_nals(w, h)),
        )
        .unwrap();
    }
    let (w, h) = (4u32, 4u32);
    let sps = sps_rbsp(
        w * 32,
        h * 32,
        Some(LEVEL_6_0),
        &Subpics::SameSize {
            count: w * h,
            w: 1,
            h: 1,
        },
    );
    let pps = pps_rbsp(w * 32, h * 32, 1, 1, &Slices::PerSubpic);
    let slices: Vec<Vec<u8>> = (0..w * h)
        .map(|i| {
            nal(
                NalUnitType::IdrNLp,
                &idr_slice_rbsp(i == 0, 0, Some((i, 4)), (0, 0), &[0x80, 0x00]),
            )
        })
        .collect();
    std::fs::write(dir.join("per_subpic_4x4.266"), stream(&sps, &pps, &slices)).unwrap();
}
