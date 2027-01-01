//! VVC inverse transform kernels (§8.7.4).
//!
//! Kernels landed:
//!
//! * DST-VII (`trType = 1`): sizes 4, 8, 16, 32 (§8.7.4.5 eqs. 1185–1191).
//! * DCT-VIII (`trType = 2`): sizes 4, 8, 16, 32 (eqs. 1192–1198).
//! * DCT-II (`trType = 0`): sizes 4, 8, 16, 32 (eqs. 1179–1184). The
//!   spec defines a single 64×64 base matrix via two 16-column
//!   sub-tables (`transMatrixCol0to15`, `transMatrixCol16to31`) plus
//!   two symmetry relations. We transcribe the two sub-tables verbatim
//!   and derive the remaining 32 rows via the symmetry rules at build
//!   time. The per-size inverse transform samples the full 64×64
//!   matrix at column stride `2^(6 − log2(N))` (eq. 1177).
//!
//! Size 64 (DCT-II) is not needed for intra decode of the fixtures we
//! target and is deferred.
//!
//! The exposed primitive is [`one_d_transform`], which implements
//! eq. 1178 (DST-VII / DCT-VIII) and eq. 1177 (DCT-II) from §8.7.4.4:
//!
//! ```text
//!   DCT-II :  y[i] = sum_{j=0}^{nonZeroS-1}
//!                      transMatrix[i][j * (64 >> log2(nTbS))] * x[j]
//!   DST-VII /
//!   DCT-VIII: y[i] = sum_{j=0}^{nonZeroS-1} transMatrix[i][j] * x[j]
//! ```
//!
//! Matrix entries are exactly as printed in the spec (§8.7.4.5) with
//! sign-extended 8-bit values fitting in `i16`. Inputs are coefficient
//! arrays in `i32` (they may carry up to 15-bit magnitudes after
//! de-quantisation, plus room for the accumulation headroom).
//!
//! **Publication erratum in the 2026-01 (V4) edition — every §8.7.4.5
//! table body is printed transposed.** The equations declare
//! `transMatrix[ m ][ n ]` with `m` the transformed-sample (spatial)
//! index that eq. 1177 / 1178 sum over per output `y[ i ]`, and `n`
//! the coefficient index; the printed bodies carry `n` as the printed
//! row and `m` as the printed column. This is visible in the
//! Recommendation's own text: eq. 1179 declares `transMatrixCol0to15
//! [ m ][ n ] with m = 0..15, n = 0..63`, yet the printed body is 64
//! rows of 16 entries, and the eq. 1183 / 1184 reflections index the
//! first axis with `47 − m` / `63 − m` (m up to 63) — only consistent
//! with the declared `[ m ][ n ]` layout, not the printed one. It is
//! the same print-transposition class r440 established for the
//! §8.7.4.3 LFNST `lowFreqTransMatrix` tables. The statics below stay
//! byte-for-byte as printed; every multiply indexes them transposed
//! (`printed[ n ][ m ]`), which the `dst_vii_*` orientation tests pin
//! (the first inverse-DST-VII basis is monotonically increasing —
//! true of every printed row 0, not of column 0) and the black-box
//! fixture matrix seals sample-exactly.
//!
//! Composition into the full 2D inverse transform (`clause 8.7.4.1`)
//! — including the mid-shift of 7 and final shift to
//! `(20 - BitDepth)` — lives alongside the CU/TU walker rather than in
//! this primitive.

use oxideav_core::{Error, Result};

/// Transform kernel identifier per §8.7.4.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TrType {
    DctII = 0,
    DstVII = 1,
    DctVIII = 2,
}

/// 4-point DST-VII matrix (eq. 1185).
#[rustfmt::skip]
pub const DST_VII_4: [[i16; 4]; 4] = [
    [ 29,  55,  74,  84],
    [ 74,  74,   0, -74],
    [ 84, -29, -74,  55],
    [ 55, -84,  74, -29],
];

/// 8-point DST-VII matrix (eq. 1186).
#[rustfmt::skip]
pub const DST_VII_8: [[i16; 8]; 8] = [
    [17,  32,  46,  60,  71,  78,  85,  86],
    [46,  78,  86,  71,  32, -17, -60, -85],
    [71,  85,  32, -46, -86, -60,  17,  78],
    [85,  46, -60, -78,  17,  86,  32, -71],
    [86, -17, -85,  32,  78, -46, -71,  60],
    [78, -71, -17,  85, -60, -32,  86, -46],
    [60, -86,  71, -17, -46,  85, -78,  32],
    [32, -60,  78, -86,  85, -71,  46, -17],
];

/// 4-point DCT-VIII matrix (eq. 1192).
#[rustfmt::skip]
pub const DCT_VIII_4: [[i16; 4]; 4] = [
    [84,  74,  55,  29],
    [74,   0, -74, -74],
    [55, -74, -29,  84],
    [29, -74,  84, -55],
];

/// 8-point DCT-VIII matrix (eq. 1193).
#[rustfmt::skip]
pub const DCT_VIII_8: [[i16; 8]; 8] = [
    [86,  85,  78,  71,  60,  46,  32,  17],
    [85,  60,  17, -32, -71, -86, -78, -46],
    [78,  17, -60, -86, -46,  32,  85,  71],
    [71, -32, -86, -17,  78,  60, -46, -85],
    [60, -71, -46,  78,  32, -85, -17,  86],
    [46, -86,  32,  60, -85,  17,  71, -78],
    [32, -78,  85, -46, -17,  71, -86,  60],
    [17, -46,  71, -85,  86, -78,  60, -32],
];

/// 16-point DST-VII matrix (eq. 1187).
#[rustfmt::skip]
pub const DST_VII_16: [[i16; 16]; 16] = [
    [   8,  17,  25,  33,  40,  48,  55,  62,  68,  73,  77,  81,  85,  87,  88,  88],
    [  25,  48,  68,  81,  88,  88,  81,  68,  48,  25,   0, -25, -48, -68, -81, -88],
    [  40,  73,  88,  85,  62,  25, -17, -55, -81, -88, -77, -48,  -8,  33,  68,  87],
    [  55,  87,  81,  40, -17, -68, -88, -73, -25,  33,  77,  88,  62,   8, -48, -85],
    [  68,  88,  48, -25, -81, -81, -25,  48,  88,  68,   0, -68, -88, -48,  25,  81],
    [  77,  77,   0, -77, -77,   0,  77,  77,   0, -77, -77,   0,  77,  77,   0, -77],
    [  85,  55, -48, -87,  -8,  81,  62, -40, -88, -17,  77,  68, -33, -88, -25,  73],
    [  88,  25, -81, -48,  68,  68, -48, -81,  25,  88,   0, -88, -25,  81,  48, -68],
    [  88,  -8, -88,  17,  87, -25, -85,  33,  81, -40, -77,  48,  73, -55, -68,  62],
    [  87, -40, -68,  73,  33, -88,   8,  85, -48, -62,  77,  25, -88,  17,  81, -55],
    [  81, -68, -25,  88, -48, -48,  88, -25, -68,  81,   0, -81,  68,  25, -88,  48],
    [  73, -85,  25,  55, -88,  48,  33, -87,  68,   8, -77,  81, -17, -62,  88, -40],
    [  62, -88,  68,  -8, -55,  88, -73,  17,  48, -87,  77, -25, -40,  85, -81,  33],
    [  48, -81,  88, -68,  25,  25, -68,  88, -81,  48,   0, -48,  81, -88,  68, -25],
    [  33, -62,  81, -88,  85, -68,  40,  -8, -25,  55, -77,  88, -87,  73, -48,  17],
    [  17, -33,  48, -62,  73, -81,  87, -88,  88, -85,  77, -68,  55, -40,  25,  -8],
];

/// 32-point DST-VII matrix columns 0..15 (eq. 1189).
#[rustfmt::skip]
pub const DST_VII_32_COL_0_15: [[i16; 16]; 16] = [
    [   4,   9,  13,  17,  21,  26,  30,  34,  38,  42,  46,  50,  53,  56,  60,  63],
    [  13,  26,  38,  50,  60,  68,  77,  82,  86,  89,  90,  88,  85,  80,  74,  66],
    [  21,  42,  60,  74,  84,  89,  89,  84,  74,  60,  42,  21,   0, -21, -42, -60],
    [  30,  56,  77,  87,  89,  80,  63,  38,   9, -21, -50, -72, -85, -90, -84, -68],
    [  38,  68,  86,  88,  74,  46,   9, -30, -63, -84, -90, -78, -53, -17,  21,  56],
    [  46,  78,  90,  77,  42,  -4, -50, -80, -90, -74, -38,   9,  53,  82,  89,  72],
    [  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53],
    [  60,  89,  74,  21, -42, -84, -84, -42,  21,  74,  89,  60,   0, -60, -89, -74],
    [  66,  90,  56, -13, -74, -87, -46,  26,  80,  84,  34, -38, -85, -78, -21,  50],
    [  72,  86,  34, -46, -89, -63,  13,  78,  82,  21, -56, -90, -53,  26,  84,  77],
    [  77,  80,   9, -72, -84, -17,  66,  86,  26, -60, -88, -34,  53,  90,  42, -46],
    [  80,  72, -17, -86, -60,  34,  90,  46, -50, -89, -30,  63,  85,  13, -74, -78],
    [  84,  60, -42, -89, -21,  74,  74, -21, -89, -42,  60,  84,   0, -84, -60,  42],
    [  86,  46, -63, -78,  21,  90,  26, -77, -66,  42,  87,   4, -85, -50,  60,  80],
    [  88,  30, -78, -56,  60,  77, -34, -87,   4,  89,  26, -80, -53,  63,  74, -38],
    [  90,  13, -87, -26,  84,  38, -78, -50,  72,  60, -63, -68,  53,  77, -42, -82],
];

/// The eq. 1191 sub-table, transcribed exactly as printed in the
/// 2026-01 (V4) edition. Like every §8.7.4.5 body it is printed
/// transposed (see the module-level erratum note): eq. 1190 declares
/// it as `transMatrix[ m ][ n ]` with `m = 16..31, n = 0..15` — the
/// transformed-sample positions 16..31 at coefficient columns 0..15 —
/// so the printed entry `[ r ][ c ]` carries `transMatrix[ 16 + c ]
/// [ r ]` and `apply_dst_vii_32` indexes it accordingly.
#[rustfmt::skip]
pub const DST_VII_32_COL_16_31: [[i16; 16]; 16] = [
    [  66,  68,  72,  74,  77,  78,  80,  82,  84,  85,  86,  87,  88,  89,  90,  90],
    [  56,  46,  34,  21,   9,  -4, -17, -30, -42, -53, -63, -72, -78, -84, -87, -90],
    [ -74, -84, -89, -89, -84, -74, -60, -42, -21,   0,  21,  42,  60,  74,  84,  89],
    [ -46, -17,  13,  42,  66,  82,  90,  86,  74,  53,  26,  -4, -34, -60, -78, -88],
    [  80,  90,  82,  60,  26, -13, -50, -77, -89, -85, -66, -34,   4,  42,  72,  87],
    [  34, -13, -56, -84, -88, -68, -30,  17,  60,  85,  87,  66,  26, -21, -63, -86],
    [ -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85],
    [ -21,  42,  84,  84,  42, -21, -74, -89, -60,   0,  60,  89,  74,  21, -42, -84],
    [  88,  72,   9, -60, -90, -63,   4,  68,  89,  53, -17, -77, -86, -42,  30,  82],
    [   9, -66, -88, -42,  38,  87,  68,  -4, -74, -85, -30,  50,  90,  60, -17, -80],
    [ -90, -50,  38,  89,  56, -30, -87, -63,  21,  85,  68, -13, -82, -74,   4,  78],
    [   4,  82,  68, -21, -87, -56,  38,  90,  42, -53, -88, -26,  66,  84,   9, -77],
    [  89,  21, -74, -74,  21,  89,  42, -60, -84,   0,  84,  60, -42, -89, -21,  74],
    [ -17, -90, -30,  74,  68, -38, -88,  -9,  84,  53, -56, -82,  13,  89,  34, -72],
    [ -86,   9,  90,  21, -82, -50,  66,  72, -42, -85,  13,  90,  17, -84, -46,  68],
    [  30,  86, -17, -89,   4,  90,   9, -88, -21,  85,  34, -80, -46,  74,  56, -66],
];

/// 16-point DCT-VIII matrix (eq. 1194).
#[rustfmt::skip]
pub const DCT_VIII_16: [[i16; 16]; 16] = [
    [  88,  88,  87,  85,  81,  77,  73,  68,  62,  55,  48,  40,  33,  25,  17,   8],
    [  88,  81,  68,  48,  25,   0, -25, -48, -68, -81, -88, -88, -81, -68, -48, -25],
    [  87,  68,  33,  -8, -48, -77, -88, -81, -55, -17,  25,  62,  85,  88,  73,  40],
    [  85,  48,  -8, -62, -88, -77, -33,  25,  73,  88,  68,  17, -40, -81, -87, -55],
    [  81,  25, -48, -88, -68,   0,  68,  88,  48, -25, -81, -81, -25,  48,  88,  68],
    [  77,   0, -77, -77,   0,  77,  77,   0, -77, -77,   0,  77,  77,   0, -77, -77],
    [  73, -25, -88, -33,  68,  77, -17, -88, -40,  62,  81,  -8, -87, -48,  55,  85],
    [  68, -48, -81,  25,  88,   0, -88, -25,  81,  48, -68, -68,  48,  81, -25, -88],
    [  62, -68, -55,  73,  48, -77, -40,  81,  33, -85, -25,  87,  17, -88,  -8,  88],
    [  55, -81, -17,  88, -25, -77,  62,  48, -85,  -8,  88, -33, -73,  68,  40, -87],
    [  48, -88,  25,  68, -81,   0,  81, -68, -25,  88, -48, -48,  88, -25, -68,  81],
    [  40, -88,  62,  17, -81,  77,  -8, -68,  87, -33, -48,  88, -55, -25,  85, -73],
    [  33, -81,  85, -40, -25,  77, -87,  48,  17, -73,  88, -55,  -8,  68, -88,  62],
    [  25, -68,  88, -81,  48,   0, -48,  81, -88,  68, -25, -25,  68, -88,  81, -48],
    [  17, -48,  73, -87,  88, -77,  55, -25,  -8,  40, -68,  85, -88,  81, -62,  33],
    [   8, -25,  40, -55,  68, -77,  85, -88,  88, -87,  81, -73,  62, -48,  33, -17],
];

/// 32-point DCT-VIII matrix columns 0..15 (eq. 1196).
#[rustfmt::skip]
pub const DCT_VIII_32_COL_0_15: [[i16; 16]; 16] = [
    [  90,  90,  89,  88,  87,  86,  85,  84,  82,  80,  78,  77,  74,  72,  68,  66],
    [  90,  87,  84,  78,  72,  63,  53,  42,  30,  17,   4,  -9, -21, -34, -46, -56],
    [  89,  84,  74,  60,  42,  21,   0, -21, -42, -60, -74, -84, -89, -89, -84, -74],
    [  88,  78,  60,  34,   4, -26, -53, -74, -86, -90, -82, -66, -42, -13,  17,  46],
    [  87,  72,  42,   4, -34, -66, -85, -89, -77, -50, -13,  26,  60,  82,  90,  80],
    [  86,  63,  21, -26, -66, -87, -85, -60, -17,  30,  68,  88,  84,  56,  13, -34],
    [  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85],
    [  84,  42, -21, -74, -89, -60,   0,  60,  89,  74,  21, -42, -84, -84, -42,  21],
    [  82,  30, -42, -86, -77, -17,  53,  89,  68,   4, -63, -90, -60,   9,  72,  88],
    [  80,  17, -60, -90, -50,  30,  85,  74,   4, -68, -87, -38,  42,  88,  66,  -9],
    [  78,   4, -74, -82, -13,  68,  85,  21, -63, -87, -30,  56,  89,  38, -50, -90],
    [  77,  -9, -84, -66,  26,  88,  53, -42, -90, -38,  56,  87,  21, -68, -82,  -4],
    [  74, -21, -89, -42,  60,  84,   0, -84, -60,  42,  89,  21, -74, -74,  21,  89],
    [  72, -34, -89, -13,  82,  56, -53, -84,   9,  88,  38, -68, -74,  30,  90,  17],
    [  68, -46, -84,  17,  90,  13, -85, -42,  72,  66, -50, -82,  21,  90,   9, -86],
    [  66, -56, -74,  46,  80, -34, -85,  21,  88,  -9, -90,  -4,  89,  17, -86, -30],
];

/// The eq. 1198 sub-table, transcribed exactly as printed in the
/// 2026-01 (V4) edition. Like every §8.7.4.5 body it is printed
/// transposed (see the module-level erratum note): eq. 1197 declares
/// it as `transMatrix[ m ][ n ]` with `m = 16..31, n = 0..15`, so the
/// printed entry `[ r ][ c ]` carries `transMatrix[ 16 + c ][ r ]`
/// and `apply_dct_viii_32` indexes it accordingly. (Because the
/// DCT-VIII kernel is symmetric in its two indices, this transposed
/// read happens to equal the "high-frequency rows" reading — the
/// DST-VII twin is where the two readings differ.)
#[rustfmt::skip]
pub const DCT_VIII_32_COL_16_31: [[i16; 16]; 16] = [
    [  63,  60,  56,  53,  50,  46,  42,  38,  34,  30,  26,  21,  17,  13,   9,   4],
    [ -66, -74, -80, -85, -88, -90, -89, -86, -82, -77, -68, -60, -50, -38, -26, -13],
    [ -60, -42, -21,   0,  21,  42,  60,  74,  84,  89,  89,  84,  74,  60,  42,  21],
    [  68,  84,  90,  85,  72,  50,  21,  -9, -38, -63, -80, -89, -87, -77, -56, -30],
    [  56,  21, -17, -53, -78, -90, -84, -63, -30,   9,  46,  74,  88,  86,  68,  38],
    [ -72, -89, -82, -53,  -9,  38,  74,  90,  80,  50,   4, -42, -77, -90, -78, -46],
    [ -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53],
    [  74,  89,  60,   0, -60, -89, -74, -21,  42,  84,  84,  42, -21, -74, -89, -60],
    [  50, -21, -78, -85, -38,  34,  84,  80,  26, -46, -87, -74, -13,  56,  90,  66],
    [ -77, -84, -26,  53,  90,  56, -21, -82, -78, -13,  63,  89,  46, -34, -86, -72],
    [ -46,  42,  90,  53, -34, -88, -60,  26,  86,  66, -17, -84, -72,   9,  80,  77],
    [  78,  74, -13, -85, -63,  30,  89,  50, -46, -90, -34,  60,  86,  17, -72, -80],
    [  42, -60, -84,   0,  84,  60, -42, -89, -21,  74,  74, -21, -89, -42,  60,  84],
    [ -80, -60,  50,  85,  -4, -87, -42,  66,  77, -26, -90, -21,  78,  63, -46, -86],
    [ -38,  74,  63, -53, -80,  26,  89,   4, -87, -34,  77,  60, -56, -78,  30,  88],
    [  82,  42, -77, -53,  68,  63, -60, -72,  50,  78, -38, -84,  26,  87, -13, -90],
];

/// DCT-II base 64x16 column block rows 0..63, columns 0..15 (eq. 1180).
#[rustfmt::skip]
pub const DCT_II_COL_0_15: [[i16; 16]; 64] = [
    [  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64],
    [  91,  90,  90,  90,  88,  87,  86,  84,  83,  81,  79,  77,  73,  71,  69,  65],
    [  90,  90,  88,  85,  82,  78,  73,  67,  61,  54,  46,  38,  31,  22,  13,   4],
    [  90,  88,  84,  79,  71,  62,  52,  41,  28,  15,   2, -11, -24, -37, -48, -59],
    [  90,  87,  80,  70,  57,  43,  25,   9,  -9, -25, -43, -57, -70, -80, -87, -90],
    [  90,  84,  73,  59,  41,  20,  -2, -24, -44, -62, -77, -86, -90, -90, -83, -71],
    [  90,  82,  67,  46,  22,  -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13],
    [  90,  79,  59,  33,   2, -28, -56, -77, -88, -90, -81, -62, -37,  -7,  24,  52],
    [  89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89],
    [  88,  71,  41,   2, -37, -69, -87, -90, -73, -44,  -7,  33,  65,  86,  90,  77],
    [  88,  67,  31, -13, -54, -82, -90, -78, -46,  -4,  38,  73,  90,  85,  61,  22],
    [  87,  62,  20, -28, -69, -90, -84, -56, -11,  37,  73,  90,  81,  48,   2, -44],
    [  87,  57,   9, -43, -80, -90, -70, -25,  25,  70,  90,  80,  43,  -9, -57, -87],
    [  86,  52,  -2, -56, -87, -84, -48,   7,  59,  88,  83,  44, -11, -62, -90, -81],
    [  85,  46, -13, -67, -90, -73, -22,  38,  82,  88,  54,  -4, -61, -90, -78, -31],
    [  84,  41, -24, -77, -90, -56,   7,  65,  91,  69,  11, -52, -88, -79, -28,  37],
    [  83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83],
    [  83,  28, -44, -88, -73, -11,  59,  91,  62,  -7, -71, -90, -48,  24,  81,  84],
    [  82,  22, -54, -90, -61,  13,  78,  85,  31, -46, -90, -67,   4,  73,  88,  38],
    [  81,  15, -62, -90, -44,  37,  88,  69,  -7, -77, -84, -24,  56,  91,  52, -28],
    [  80,   9, -70, -87, -25,  57,  90,  43, -43, -90, -57,  25,  87,  70,  -9, -80],
    [  79,   2, -77, -81,  -7,  73,  83,  11, -71, -84, -15,  69,  86,  20, -65, -87],
    [  78,  -4, -82, -73,  13,  85,  67, -22, -88, -61,  31,  90,  54, -38, -90, -46],
    [  77, -11, -86, -62,  33,  90,  44, -52, -90, -24,  69,  83,   2, -81, -71,  20],
    [  75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75],
    [  73, -24, -90, -37,  65,  81, -11, -88, -48,  56,  86,   2, -84, -59,  44,  90],
    [  73, -31, -90, -22,  78,  67, -38, -90, -13,  82,  61, -46, -88,  -4,  85,  54],
    [  71, -37, -90,  -7,  86,  48, -62, -79,  24,  91,  20, -81, -59,  52,  84, -11],
    [  70, -43, -87,   9,  90,  25, -80, -57,  57,  80, -25, -90,  -9,  87,  43, -70],
    [  69, -48, -83,  24,  90,   2, -90, -28,  81,  52, -65, -71,  44,  84, -20, -90],
    [  67, -54, -78,  38,  85, -22, -90,   4,  90,  13, -88, -31,  82,  46, -73, -61],
    [  65, -59, -71,  52,  77, -44, -81,  37,  84, -28, -87,  20,  90, -11, -90,   2],
    [  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64],
    [  62, -69, -56,  73,  48, -79, -41,  83,  33, -86, -24,  88,  15, -90,  -7,  91],
    [  61, -73, -46,  82,  31, -88, -13,  90,  -4, -90,  22,  85, -38, -78,  54,  67],
    [  59, -77, -37,  87,  11, -91,  15,  86, -41, -73,  62,  56, -79, -33,  88,   7],
    [  57, -80, -25,  90,  -9, -87,  43,  70, -70, -43,  87,   9, -90,  25,  80, -57],
    [  56, -83, -15,  90, -28, -77,  65,  44, -87,  -2,  88, -41, -69,  73,  33, -90],
    [  54, -85,  -4,  88, -46, -61,  82,  13, -90,  38,  67, -78, -22,  90, -31, -73],
    [  52, -87,   7,  83, -62, -41,  90, -20, -77,  71,  28, -91,  33,  69, -79, -15],
    [  50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50],
    [  48, -90,  28,  65, -84,   7,  79, -73, -15,  87, -59, -37,  91, -41, -56,  88],
    [  46, -90,  38,  54, -90,  31,  61, -88,  22,  67, -85,  13,  73, -82,   4,  78],
    [  44, -91,  48,  41, -90,  52,  37, -90,  56,  33, -90,  59,  28, -88,  62,  24],
    [  43, -90,  57,  25, -87,  70,   9, -80,  80,  -9, -70,  87, -25, -57,  90, -43],
    [  41, -90,  65,  11, -79,  83, -20, -59,  90, -48, -33,  87, -71,  -2,  73, -86],
    [  38, -88,  73,  -4, -67,  90, -46, -31,  85, -78,  13,  61, -90,  54,  22, -82],
    [  37, -86,  79, -20, -52,  90, -69,   2,  65, -90,  56,  15, -77,  87, -41, -33],
    [  36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36],
    [  33, -81,  87, -48, -15,  71, -90,  62,  -2, -59,  90, -73,  20,  44, -86,  83],
    [  31, -78,  90, -61,   4,  54, -88,  82, -38, -22,  73, -90,  67, -13, -46,  85],
    [  28, -73,  91, -71,  24,  33, -77,  90, -69,  20,  37, -79,  90, -65,  15,  41],
    [  25, -70,  90, -80,  43,   9, -57,  87, -87,  57,  -9, -43,  80, -90,  70, -25],
    [  24, -65,  88, -86,  59, -15, -33,  71, -90,  83, -52,   7,  41, -77,  91, -79],
    [  22, -61,  85, -90,  73, -38,  -4,  46, -78,  90, -82,  54, -13, -31,  67, -88],
    [  20, -56,  81, -91,  83, -59,  24,  15, -52,  79, -90,  84, -62,  28,  11, -48],
    [  18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18],
    [  15, -44,  69, -84,  91, -86,  71, -48,  20,  11, -41,  65, -83,  90, -87,  73],
    [  13, -38,  61, -78,  88, -90,  85, -73,  54, -31,   4,  22, -46,  67, -82,  90],
    [  11, -33,  52, -69,  81, -88,  91, -87,  79, -65,  48, -28,   7,  15, -37,  56],
    [   9, -25,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  25,  -9],
    [   7, -20,  33, -44,  56, -65,  73, -81,  86, -90,  91, -90,  87, -83,  77, -69],
    [   4, -13,  22, -31,  38, -46,  54, -61,  67, -73,  78, -82,  85, -88,  90, -90],
    [   2,  -7,  11, -15,  20, -24,  28, -33,  37, -41,  44, -48,  52, -56,  59, -62],
];

/// DCT-II base 64x16 column block rows 0..63, columns 16..31 (eq. 1182).
#[rustfmt::skip]
pub const DCT_II_COL_16_31: [[i16; 16]; 64] = [
    [  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64],
    [  62,  59,  56,  52,  48,  44,  41,  37,  33,  28,  24,  20,  15,  11,   7,   2],
    [  -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
    [ -69, -77, -83, -87, -90, -91, -90, -86, -81, -73, -65, -56, -44, -33, -20,  -7],
    [ -90, -87, -80, -70, -57, -43, -25,  -9,   9,  25,  43,  57,  70,  80,  87,  90],
    [ -56, -37, -15,   7,  28,  48,  65,  79,  87,  91,  88,  81,  69,  52,  33,  11],
    [  13,  38,  61,  78,  88,  90,  85,  73,  54,  31,   4, -22, -46, -67, -82, -90],
    [  73,  87,  90,  83,  65,  41,  11, -20, -48, -71, -86, -91, -84, -69, -44, -15],
    [  89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89],
    [  48,  11, -28, -62, -84, -90, -79, -52, -15,  24,  59,  83,  91,  81,  56,  20],
    [ -22, -61, -85, -90, -73, -38,   4,  46,  78,  90,  82,  54,  13, -31, -67, -88],
    [ -79, -91, -77, -41,   7,  52,  83,  90,  71,  33, -15, -59, -86, -88, -65, -24],
    [ -87, -57,  -9,  43,  80,  90,  70,  25, -25, -70, -90, -80, -43,   9,  57,  87],
    [ -41,  15,  65,  90,  79,  37, -20, -69, -90, -77, -33,  24,  71,  91,  73,  28],
    [  31,  78,  90,  61,   4, -54, -88, -82, -38,  22,  73,  90,  67,  13, -46, -85],
    [  83,  86,  44, -20, -73, -90, -59,   2,  62,  90,  71,  15, -48, -87, -81, -33],
    [  83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83],
    [  33, -41, -87, -77, -15,  56,  90,  65,  -2, -69, -90, -52,  20,  79,  86,  37],
    [ -38, -88, -73,  -4,  67,  90,  46, -31, -85, -78, -13,  61,  90,  54, -22, -82],
    [ -86, -73,  -2,  71,  87,  33, -48, -90, -59,  20,  83,  79,  11, -65, -90, -41],
    [ -80,  -9,  70,  87,  25, -57, -90, -43,  43,  90,  57, -25, -87, -70,   9,  80],
    [ -24,  62,  88,  28, -59, -90, -33,  56,  90,  37, -52, -90, -41,  48,  91,  44],
    [  46,  90,  38, -54, -90, -31,  61,  88,  22, -67, -85, -13,  73,  82,   4, -78],
    [  88,  56, -41, -91, -37,  59,  87,  15, -73, -79,   7,  84,  65, -28, -90, -48],
    [  75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75],
    [  15, -79, -69,  33,  91,  28, -71, -77,  20,  90,  41, -62, -83,   7,  87,  52],
    [ -54, -85,   4,  88,  46, -61, -82,  13,  90,  38, -67, -78,  22,  90,  31, -73],
    [ -90, -33,  73,  69, -41, -88,  -2,  87,  44, -65, -77,  28,  90,  15, -83, -56],
    [ -70,  43,  87,  -9, -90, -25,  80,  57, -57, -80,  25,  90,   9, -87, -43,  70],
    [  -7,  88,  33, -79, -56,  62,  73, -41, -86,  15,  91,  11, -87, -37,  77,  59],
    [  61,  73, -46, -82,  31,  88, -13, -90,  -4,  90,  22, -85, -38,  78,  54, -67],
    [  91,   7, -90, -15,  88,  24, -86, -33,  83,  41, -79, -48,  73,  56, -69, -62],
    [  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64],
    [  -2, -90,  11,  90, -20, -87,  28,  84, -37, -81,  44,  77, -52, -71,  59,  65],
    [ -67, -54,  78,  38, -85, -22,  90,   4, -90,  13,  88, -31, -82,  46,  73, -61],
    [ -90,  20,  84, -44, -71,  65,  52, -81, -28,  90,   2, -90,  24,  83, -48, -69],
    [ -57,  80,  25, -90,   9,  87, -43, -70,  70,  43, -87,  -9,  90, -25, -80,  57],
    [  11,  84, -52, -59,  81,  20, -91,  24,  79, -62, -48,  86,   7, -90,  37,  71],
    [  73,  31, -90,  22,  78, -67, -38,  90, -13, -82,  61,  46, -88,   4,  85, -54],
    [  90, -44, -59,  84,   2, -86,  56,  48, -88,  11,  81, -65, -37,  90, -24, -73],
    [  50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50],
    [ -20, -71,  81,   2, -83,  69,  24, -90,  52,  44, -90,  33,  62, -86,  11,  77],
    [ -78,  -4,  82, -73, -13,  85, -67, -22,  88, -61, -31,  90, -54, -38,  90, -46],
    [ -87,  65,  20, -86,  69,  15, -84,  71,  11, -83,  73,   7, -81,  77,   2, -79],
    [ -43,  90, -57, -25,  87, -70,  -9,  80, -80,   9,  70, -87,  25,  57, -90,  43],
    [  28,  52, -91,  56,  24, -84,  77,  -7, -69,  88, -37, -44,  90, -62, -15,  81],
    [  82, -22, -54,  90, -61, -13,  78, -85,  31,  46, -90,  67,   4, -73,  88, -38],
    [  84, -81,  24,  48, -90,  71,  -7, -62,  91, -59, -11,  73, -88,  44,  28, -83],
    [  36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36],
    [ -37, -28,  79, -88,  52,  11, -69,  91, -65,   7,  56, -90,  77, -24, -41,  84],
    [ -85,  46,  13, -67,  90, -73,  22,  38, -82,  88, -54,  -4,  61, -90,  78, -31],
    [ -81,  90, -62,  11,  44, -83,  88, -59,   7,  48, -84,  87, -56,   2,  52, -86],
    [ -25,  70, -90,  80, -43,  -9,  57, -87,  87, -57,   9,  43, -80,  90, -70,  25],
    [  44,   2, -48,  81, -90,  73, -37, -11,  56, -84,  90, -69,  28,  20, -62,  87],
    [  88, -67,  31,  13, -54,  82, -90,  78, -46,   4,  38, -73,  90, -85,  61, -22],
    [  77, -90,  86, -65,  33,   7, -44,  73, -90,  87, -69,  37,   2, -41,  71, -88],
    [  18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18],
    [ -52,  24,   7, -37,  62, -81,  90, -88,  77, -56,  28,   2, -33,  59, -79,  90],
    [ -90,  82, -67,  46, -22,  -4,  31, -54,  73, -85,  90, -88,  78, -61,  38, -13],
    [ -71,  83, -90,  90, -86,  77, -62,  44, -24,   2,  20, -41,  59, -73,  84, -90],
    [  -9,  25, -43,  57, -70,  80, -87,  90, -90,  87, -80,  70, -57,  43, -25,   9],
    [  59, -48,  37, -24,  11,   2, -15,  28, -41,  52, -62,  71, -79,  84, -88,  90],
    [  90, -90,  88, -85,  82, -78,  73, -67,  61, -54,  46, -38,  31, -22,  13,  -4],
    [  65, -69,  71, -73,  77, -79,  81, -83,  84, -86,  87, -88,  90, -90,  90, -91],
];

/// Full 64×64 DCT-II transMatrix entry at row `m`, column `n`
/// (§8.7.4.5 eqs. 1179 / 1181 / 1183 / 1184). `m,n ∈ 0..63`.
#[inline]
fn dct_ii_entry(m: usize, n: usize) -> i32 {
    debug_assert!(m < 64 && n < 64);
    match m {
        0..=15 => DCT_II_COL_0_15[n][m] as i32,
        16..=31 => DCT_II_COL_16_31[n][m - 16] as i32,
        32..=47 => {
            // Eq. 1183: transMatrix[m][n] = sign * transMatrixCol16to31[47 - m][n]
            // for m = 32..47. In our storage DCT_II_COL_16_31[n][p] where
            // p = spec's first index (0..15), p = 47 - m.
            let sign = if n & 1 == 1 { -1 } else { 1 };
            sign * DCT_II_COL_16_31[n][47 - m] as i32
        }
        48..=63 => {
            // Eq. 1184: sign ^ col0to15[63 - m][n].
            let sign = if n & 1 == 1 { -1 } else { 1 };
            sign * DCT_II_COL_0_15[n][63 - m] as i32
        }
        _ => unreachable!(),
    }
}

/// Apply the inverse DCT-II transform (eq. 1177) at size `n_tb_s` ∈
/// {4,8,16,32}. `non_zero_s` allows skipping tail-zero columns.
#[cfg(test)]
fn apply_dct_ii(n_tb_s: usize, non_zero_s: usize, x: &[i32]) -> Vec<i32> {
    // Column stride per eq. 1177: `j * (64 >> log2(N))`.
    let stride = 64usize >> log2_exact(n_tb_s);
    let mut y = vec![0i32; n_tb_s];
    for (i, y_i) in y.iter_mut().enumerate() {
        let mut acc: i64 = 0;
        for j in 0..non_zero_s {
            let col = j * stride;
            acc += dct_ii_entry(i, col) as i64 * x[j] as i64;
        }
        *y_i = acc as i32;
    }
    y
}

/// `log2(n)` for `n` a power of two in `{4, 8, 16, 32, 64}`.
#[cfg(test)]
#[inline]
fn log2_exact(n: usize) -> u32 {
    debug_assert!(n.is_power_of_two());
    n.trailing_zeros()
}

/// Apply one of the inverse transforms.
///
/// * `tr_type` — kernel selector.
/// * `n_tb_s` — transform size (4, 8, 16 or 32; 64 only for DCT-II once
///   landed, currently deferred).
/// * `non_zero_s` — horizontal size of non-zero coefficients; inputs
///   beyond this range are ignored by the sum.
/// * `x` — input coefficients (len ≥ `non_zero_s`).
///
/// Returns an owned `Vec<i32>` of length `n_tb_s`, storing `y[i]` per
/// eq. 1177 (DCT-II) or eq. 1178 (DST-VII / DCT-VIII).
pub fn one_d_transform(
    tr_type: TrType,
    n_tb_s: usize,
    non_zero_s: usize,
    x: &[i32],
) -> Result<Vec<i32>> {
    if non_zero_s > n_tb_s {
        return Err(Error::invalid(format!(
            "h266 transform: nonZeroS={non_zero_s} > nTbS={n_tb_s}"
        )));
    }
    if x.len() < non_zero_s {
        return Err(Error::invalid(format!(
            "h266 transform: input slice {} shorter than nonZeroS {non_zero_s}",
            x.len()
        )));
    }
    let mut y = vec![0i32; n_tb_s];
    one_d_transform_into(tr_type, n_tb_s, non_zero_s, x, &mut y)?;
    Ok(y)
}

/// r487 — one inverse-transform kernel flattened for the multiply:
/// `weights[ j * n + i ]` is the contribution of coefficient `j` to
/// output sample `i` (eq. 1177 / 1178), built once per (type, size)
/// from the §8.7.4.5 tables — the DCT-II column-stride sampling and
/// antisymmetry reflections, the printed-transposed DST-VII / DCT-VIII
/// tables and their 32-point split pairs all resolve here instead of
/// per multiplied term.
struct Kernel {
    n: usize,
    /// Coefficients beyond this index never contribute (the 32-point
    /// DST-VII / DCT-VIII kernels are limited to the low 16).
    max_non_zero: usize,
    constant_dc: bool,
    weights: Vec<i32>,
}

impl Kernel {
    fn build(n: usize, max_non_zero: usize, weight: impl Fn(usize, usize) -> i32) -> Self {
        let mut weights = vec![0i32; max_non_zero * n];
        for i in 0..n {
            for j in 0..max_non_zero {
                weights[j * n + i] = weight(i, j);
            }
        }
        Self {
            n,
            max_non_zero,
            constant_dc: weights[..n].iter().all(|&v| v == 64),
            weights,
        }
    }
}

/// The kernel of `(tr_type, n_tb_s)`, or `None` for a combination the
/// specification does not define.
fn kernel(tr_type: TrType, n_tb_s: usize) -> Option<&'static Kernel> {
    static KERNELS: std::sync::OnceLock<Vec<Kernel>> = std::sync::OnceLock::new();
    let kernels = KERNELS.get_or_init(|| {
        let mut k = Vec::with_capacity(14);
        // 0..=5 — DCT-II at 2, 4, 8, 16, 32, 64: the column-stride
        // sampling of the 64x64 trMatrix (eq. 1177).
        for log2 in 1..=6u32 {
            let n = 1usize << log2;
            let stride = 64usize >> log2;
            k.push(Kernel::build(n, n, |i, j| dct_ii_entry(i, j * stride)));
        }
        // 6..=9 — DST-VII at 4, 8, 16, 32; 10..=13 — DCT-VIII. The
        // printed entry `[ r ][ c ]` is `transMatrix[ c ][ r ]`
        // (coefficient index `r`, sample position `c`).
        k.push(Kernel::build(4, 4, |i, j| i32::from(DST_VII_4[j][i])));
        k.push(Kernel::build(8, 8, |i, j| i32::from(DST_VII_8[j][i])));
        k.push(Kernel::build(16, 16, |i, j| i32::from(DST_VII_16[j][i])));
        k.push(Kernel::build(32, 16, |i, j| {
            i32::from(if i < 16 {
                DST_VII_32_COL_0_15[j][i]
            } else {
                DST_VII_32_COL_16_31[j][i - 16]
            })
        }));
        k.push(Kernel::build(4, 4, |i, j| i32::from(DCT_VIII_4[j][i])));
        k.push(Kernel::build(8, 8, |i, j| i32::from(DCT_VIII_8[j][i])));
        k.push(Kernel::build(16, 16, |i, j| i32::from(DCT_VIII_16[j][i])));
        k.push(Kernel::build(32, 16, |i, j| {
            i32::from(if i < 16 {
                DCT_VIII_32_COL_0_15[j][i]
            } else {
                DCT_VIII_32_COL_16_31[j][i - 16]
            })
        }));
        k
    });
    if !n_tb_s.is_power_of_two() {
        return None;
    }
    let log2 = n_tb_s.trailing_zeros() as usize;
    let idx = match tr_type {
        TrType::DctII if (1..=6).contains(&log2) => log2 - 1,
        TrType::DstVII if (2..=5).contains(&log2) => 6 + log2 - 2,
        TrType::DctVIII if (2..=5).contains(&log2) => 10 + log2 - 2,
        _ => return None,
    };
    Some(&kernels[idx])
}

/// [`one_d_transform`] into a caller-provided buffer (`y.len() >=
/// n_tb_s`) — no allocation per column / row.
///
/// The sums are formed in wrapping 32-bit arithmetic. That is the
/// value eq. 1177 / 1178 assign: the exact sum fits 64 bits (at most
/// 64 terms of a 9-bit weight times a 32-bit input) and is stored into
/// a 32-bit variable, i.e. taken modulo 2^32 — which is what wrapping
/// multiplies and adds compute term by term.
pub(crate) fn one_d_transform_into(
    tr_type: TrType,
    n_tb_s: usize,
    non_zero_s: usize,
    x: &[i32],
    y: &mut [i32],
) -> Result<()> {
    if non_zero_s > n_tb_s {
        return Err(Error::invalid(format!(
            "h266 transform: nonZeroS={non_zero_s} > nTbS={n_tb_s}"
        )));
    }
    if x.len() < non_zero_s {
        return Err(Error::invalid(format!(
            "h266 transform: input slice {} shorter than nonZeroS {non_zero_s}",
            x.len()
        )));
    }
    let Some(k) = kernel(tr_type, n_tb_s) else {
        return Err(Error::unsupported(format!(
            "h266 transform: unsupported (trType={:?}, nTbS={n_tb_s})",
            tr_type
        )));
    };
    k.apply(&x[..non_zero_s], y);
    Ok(())
}

impl Kernel {
    // Both transforms resolve the kernel once per dimension. A DCT-II
    // with only its DC term has the same value at every position.
    #[inline]
    fn apply(&self, input: &[i32], out: &mut [i32]) {
        let n = self.n;
        let nz = input.len().min(self.max_non_zero);
        let out = &mut out[..n];
        if nz == 0 {
            out.fill(0);
        } else if nz == 1 && self.constant_dc {
            out.fill(input[0].wrapping_mul(64));
        } else {
            // Store all contributions of a coefficient together. Fixed
            // widths let LLVM vectorize across independent samples.
            let x = &input[..nz];
            match n {
                2 => self.accumulate::<2>(x, out),
                4 => self.accumulate::<4>(x, out),
                8 => self.accumulate::<8>(x, out),
                16 => self.accumulate::<16>(x, out),
                32 => self.accumulate::<32>(x, out),
                64 => self.accumulate::<64>(x, out),
                _ => unreachable!(),
            }
        }
    }
    #[inline]
    fn accumulate<const N: usize>(&self, x: &[i32], out: &mut [i32]) {
        let mut acc = [0i32; N];
        for (&v, row) in x.iter().zip(self.weights.as_chunks::<N>().0) {
            for (dst, &w) in acc.iter_mut().zip(row) {
                *dst = dst.wrapping_add(w.wrapping_mul(v));
            }
        }
        out.copy_from_slice(&acc);
    }
}

/// Eq. 1178 multiply over a §8.7.4.5 table kept byte-for-byte as
/// printed. Per the print-transposition erratum (module doc) the
/// printed entry `[ r ][ c ]` is the declared `transMatrix[ c ][ r ]`
/// — coefficient index `r`, transformed-sample position `c` — so the
/// output sample `y[ i ]` sums `matrix[ j ][ i ] · x[ j ]` over the
/// coefficients `j`.
#[cfg(test)]
fn apply_matrix<const N: usize>(matrix: &[[i16; N]; N], non_zero_s: usize, x: &[i32]) -> Vec<i32> {
    let mut y = vec![0i32; N];
    for (i, y_i) in y.iter_mut().enumerate() {
        let mut acc: i64 = 0;
        for (j, row) in matrix.iter().enumerate().take(non_zero_s) {
            acc += row[i] as i64 * x[j] as i64;
        }
        *y_i = acc as i32;
    }
    y
}

/// Table 39 — (trTypeHor, trTypeVer) from `mts_idx` (§8.7.4.1).
pub fn mts_idx_to_tr_types(mts_idx: u8) -> Option<(TrType, TrType)> {
    let map = |t: u8| match t {
        0 => Some(TrType::DctII),
        1 => Some(TrType::DstVII),
        2 => Some(TrType::DctVIII),
        _ => None,
    };
    match mts_idx {
        0 => Some((TrType::DctII, TrType::DctII)),
        1 => Some((map(1)?, map(1)?)),
        2 => Some((map(2)?, map(1)?)),
        3 => Some((map(1)?, map(2)?)),
        4 => Some((map(2)?, map(2)?)),
        _ => None,
    }
}

/// Implicit-MTS kernel selection (eqs. 1167 / 1168 of §8.7.4.1).
/// Returns `(trTypeHor, trTypeVer)` based purely on TB width / height.
/// Used when `implicitMtsEnabled == 1 && cu_sbt_flag == 0`.
pub fn implicit_mts_tr_types(n_tb_w: u32, n_tb_h: u32) -> (TrType, TrType) {
    let tr_h = if (4..=16).contains(&n_tb_w) {
        TrType::DstVII
    } else {
        TrType::DctII
    };
    let tr_v = if (4..=16).contains(&n_tb_h) {
        TrType::DstVII
    } else {
        TrType::DctII
    };
    (tr_h, tr_v)
}

/// §8.7.4.1 `implicitMtsEnabled` derivation for the regular (non-SBT)
/// single-tree intra luma residual path.
///
/// `implicitMtsEnabled` is 1 when `sps_mts_enabled_flag == 1` and at
/// least one of these holds:
/// * `IntraSubPartitionsSplitType != ISP_NO_SPLIT` (`isp_split`),
/// * `cu_sbt_flag == 1 && Max(nTbW, nTbH) <= 32` (`cu_sbt` path), or
/// * `sps_explicit_mts_intra_enabled_flag == 0` for a `MODE_INTRA` CU
///   with `lfnst_idx == 0` and `IntraMipFlag == 0`.
///
/// This helper covers the third (intra, non-SBT, non-ISP) condition,
/// which is the branch the intra luma reconstruction path reaches with a
/// single un-split TB. The caller passes the relevant flags directly.
#[allow(clippy::too_many_arguments)]
pub fn implicit_mts_enabled_intra(
    mts_enabled: bool,
    explicit_mts_intra_enabled: bool,
    lfnst_idx: u8,
    intra_mip_flag: bool,
) -> bool {
    mts_enabled && !explicit_mts_intra_enabled && lfnst_idx == 0 && !intra_mip_flag
}

/// §8.7.4.1 horizontal / vertical transform kernel selection for a
/// regular (non-ISP, non-SBT) single-tree intra **luma** TB.
///
/// Resolves to:
/// * implicit-MTS kernels (eqs. 1167 / 1168) when
///   [`implicit_mts_enabled_intra`] holds, or
/// * the explicit-MTS Table 39 pair keyed on `mts_idx` otherwise.
///
/// `lfnst_idx != 0` forces DCT-II/DCT-II: when the secondary transform
/// is active the primary transform is always DCT-II on the luma path
/// (the §8.7.4.1 "trTypeHor/trTypeVer set to 0" rule for the
/// `mts_idx == 0` Table 39 row, which is what `mts_idx` is inferred to
/// when LFNST is on).
pub fn intra_luma_tr_types(
    mts_enabled: bool,
    explicit_mts_intra_enabled: bool,
    mts_idx: u8,
    lfnst_idx: u8,
    intra_mip_flag: bool,
    n_tb_w: u32,
    n_tb_h: u32,
) -> (TrType, TrType) {
    if implicit_mts_enabled_intra(
        mts_enabled,
        explicit_mts_intra_enabled,
        lfnst_idx,
        intra_mip_flag,
    ) {
        implicit_mts_tr_types(n_tb_w, n_tb_h)
    } else {
        // Table 39 keyed on mts_idx (inferred 0 when not present, which
        // covers lfnst_idx != 0 and the no-explicit-MTS cases).
        mts_idx_to_tr_types(mts_idx).unwrap_or((TrType::DctII, TrType::DctII))
    }
}

/// One transform block of a multi-TB-per-CU tiling, as a sub-rectangle
/// (offset + size, in luma samples, relative to the CU top-left).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TbTile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// §7.3.11.4 `transform_tree()` implicit split — tile a `cb_w × cb_h`
/// coding block that exceeds `MaxTbSizeY` into transform blocks each
/// `≤ MaxTbSizeY` in both dimensions, in spec recursion (raster) order.
///
/// The spec recursion (the `IntraSubPartitionsSplitType == ISP_NO_SPLIT
/// && !cu_sbt_flag` branch) halves the larger over-size dimension first:
///
/// ```text
/// verSplitFirst = (tbWidth > MaxTbSizeY && tbWidth > tbHeight) ? 1 : 0
/// trafoWidth  = verSplitFirst ? tbWidth / 2  : tbWidth
/// trafoHeight = !verSplitFirst ? tbHeight / 2 : tbHeight
/// transform_tree(x0, y0, trafoWidth, trafoHeight, …)            // first
/// transform_tree(x0 + trafoWidth | y0 + trafoHeight, …)         // second
/// ```
///
/// Because `cb_w` / `cb_h` are powers of two and `MaxTbSizeY` is 64, the
/// recursion bottoms out at a uniform grid of `MaxTbSizeY`-sized tiles
/// (e.g. a 128×128 CU → four 64×64 tiles; a 128×64 CU → two 64×64 tiles
/// laid out left-to-right). The tiles are returned in the same order the
/// recursion visits them (first half before second half at every level
/// — for a square over-size CU this is top-left, bottom-left, top-right,
/// bottom-right because the vertical split is taken first).
pub fn transform_tree_tiles(cb_w: u32, cb_h: u32, max_tb_size_y: u32) -> Vec<TbTile> {
    let mut tiles = Vec::new();
    fn recurse(x0: u32, y0: u32, w: u32, h: u32, max: u32, out: &mut Vec<TbTile>) {
        if w > max || h > max {
            let ver_split_first = w > max && w > h;
            let trafo_w = if ver_split_first { w / 2 } else { w };
            let trafo_h = if !ver_split_first { h / 2 } else { h };
            recurse(x0, y0, trafo_w, trafo_h, max, out);
            if ver_split_first {
                recurse(x0 + trafo_w, y0, trafo_w, trafo_h, max, out);
            } else {
                recurse(x0, y0 + trafo_h, trafo_w, trafo_h, max, out);
            }
        } else {
            out.push(TbTile { x: x0, y: y0, w, h });
        }
    }
    recurse(0, 0, cb_w, cb_h, max_tb_size_y, &mut tiles);
    tiles
}

/// §7.4.12.5 eqs. 177 / 178 — `SbtNumFourthsTb0` (the size, in fourths
/// of the CU, of the *first* of the two SBT transform units).
///
/// ```text
/// sbtMinNumFourths = cu_sbt_quad_flag ? 1 : 2
/// SbtNumFourthsTb0 = cu_sbt_pos_flag ? (4 − sbtMinNumFourths) : sbtMinNumFourths
/// ```
pub fn sbt_num_fourths_tb0(cu_sbt_quad_flag: bool, cu_sbt_pos_flag: bool) -> u32 {
    let sbt_min_num_fourths = if cu_sbt_quad_flag { 1 } else { 2 };
    if cu_sbt_pos_flag {
        4 - sbt_min_num_fourths
    } else {
        sbt_min_num_fourths
    }
}

/// Geometry of a sub-block-transform (SBT) CU: which of the two
/// transform units carries the residual, and the residual TU's offset +
/// size inside the CU.
///
/// Per §7.4.12.5 the CU is split into two TUs (TU0 + TU1) along the
/// horizontal (`cu_sbt_horizontal_flag == 1`) or vertical axis. `TU0`
/// spans `SbtNumFourthsTb0 / 4` of the CU dimension; `TU1` spans the
/// remainder. `cu_sbt_pos_flag` selects which TU is the *residual* TU:
/// per the §7.4.12.5 `cu_sbt_pos_flag` semantics, when
/// `cu_sbt_pos_flag == 1` the **first** TU's coded flags are absent
/// (so the residual lives in TU1), and when `cu_sbt_pos_flag == 0` the
/// **second** TU's coded flags are absent (residual lives in TU0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbtGeometry {
    /// Residual TU x offset inside the CU (luma samples).
    pub res_x: u32,
    /// Residual TU y offset inside the CU (luma samples).
    pub res_y: u32,
    /// Residual TU width (luma samples).
    pub res_w: u32,
    /// Residual TU height (luma samples).
    pub res_h: u32,
}

/// Derive the [`SbtGeometry`] for a `cb_w × cb_h` SBT CU from the parsed
/// `cu_sbt_quad_flag` / `cu_sbt_horizontal_flag` / `cu_sbt_pos_flag`
/// (§7.3.11.5 + §7.4.12.5).
pub fn sbt_geometry(
    cb_w: u32,
    cb_h: u32,
    cu_sbt_quad_flag: bool,
    cu_sbt_horizontal_flag: bool,
    cu_sbt_pos_flag: bool,
) -> SbtGeometry {
    let fourths = sbt_num_fourths_tb0(cu_sbt_quad_flag, cu_sbt_pos_flag);
    if cu_sbt_horizontal_flag {
        // §7.3.11.10 split: TU0 = (x0, y0, cb_w, trafoHeight),
        // TU1 = (x0, y0 + trafoHeight, cb_w, cb_h − trafoHeight).
        let trafo_h = cb_h * fourths / 4;
        if cu_sbt_pos_flag {
            // Residual in TU1 (below the split).
            SbtGeometry {
                res_x: 0,
                res_y: trafo_h,
                res_w: cb_w,
                res_h: cb_h - trafo_h,
            }
        } else {
            // Residual in TU0 (above the split).
            SbtGeometry {
                res_x: 0,
                res_y: 0,
                res_w: cb_w,
                res_h: trafo_h,
            }
        }
    } else {
        let trafo_w = cb_w * fourths / 4;
        if cu_sbt_pos_flag {
            SbtGeometry {
                res_x: trafo_w,
                res_y: 0,
                res_w: cb_w - trafo_w,
                res_h: cb_h,
            }
        } else {
            SbtGeometry {
                res_x: 0,
                res_y: 0,
                res_w: trafo_w,
                res_h: cb_h,
            }
        }
    }
}

/// Table 40 — `(trTypeHor, trTypeVer)` for an SBT residual TU, selected
/// by `cu_sbt_horizontal_flag` and `cu_sbt_pos_flag` (§8.7.4.1, the
/// `implicitMtsEnabled == 1 && cu_sbt_flag == 1` branch).
///
/// ```text
/// cu_sbt_horizontal_flag  cu_sbt_pos_flag  trTypeHor  trTypeVer
///          0                    0              2 (DCT8)   1 (DST7)
///          0                    1              1 (DST7)   1 (DST7)
///          1                    0              1 (DST7)   2 (DCT8)
///          1                    1              1 (DST7)   1 (DST7)
/// ```
///
/// Per the §8.7.4.1 first bullet `trTypeHor = trTypeVer = 0` (DCT-II)
/// for chroma (`cIdx > 0`) and whenever `Max(nTbW, nTbH) > 32` (the
/// `implicitMtsEnabled` gate is false), so this table is consulted only
/// for the luma residual TU of an SBT CU with `Max(nTbW, nTbH) <= 32`.
pub fn sbt_tr_types(cu_sbt_horizontal_flag: bool, cu_sbt_pos_flag: bool) -> (TrType, TrType) {
    match (cu_sbt_horizontal_flag, cu_sbt_pos_flag) {
        (false, false) => (TrType::DctVIII, TrType::DstVII),
        (false, true) => (TrType::DstVII, TrType::DstVII),
        (true, false) => (TrType::DstVII, TrType::DctVIII),
        (true, true) => (TrType::DstVII, TrType::DstVII),
    }
}

/// `CoeffMin` per §7.4.11.9 at `Log2TransformRange = 15`.
pub const COEFF_MIN: i32 = -(1 << 15);
/// `CoeffMax` per §7.4.11.9 at `Log2TransformRange = 15`.
pub const COEFF_MAX: i32 = (1 << 15) - 1;

/// Apply the separable 2D inverse transform (§8.7.4.1) with the spec's
/// mid-shift of 7 (eq. 1173) and final bdShift (eqs. 1174 / 1175).
///
/// Inputs:
/// * `n_tb_w`, `n_tb_h` — powers of two from 1 to 64 for DCT-II.
///   DST-VII and DCT-VIII support 4 through 32. A length of 1
///   bypasses that dimension.
/// * `non_zero_w`, `non_zero_h` — non-zero coefficient ranges (eqs.
///   1171 / 1172; caller computes from `trType`).
/// * `tr_type_hor`, `tr_type_ver` — kernel selectors.
/// * `d` — row-major TB of scaled transform coefficients, length
///   `n_tb_w * n_tb_h`.
/// * `bit_depth` — bit depth from 8 through 16 (the spec's
///   `BitDepth` from §7.4.3.4).
/// * `log2_transform_range` — coefficient precision (15 to 20, default 15).
///
/// Output: row-major residual array of the same dimensions.
///
/// Handles the degenerate `nTbH == 1` / `nTbW == 1` cases per §8.7.4.1
/// steps 3 / 5.
pub fn inverse_transform_2d(
    n_tb_w: usize,
    n_tb_h: usize,
    non_zero_w: usize,
    non_zero_h: usize,
    tr_type_hor: TrType,
    tr_type_ver: TrType,
    d: &[i32],
    bit_depth: u32,
    log2_transform_range: u32,
) -> Result<Vec<i32>> {
    if !(1..=64).contains(&n_tb_w)
        || !(1..=64).contains(&n_tb_h)
        || non_zero_w > n_tb_w
        || non_zero_h > n_tb_h
        || d.len() != n_tb_w * n_tb_h
    {
        return Err(Error::invalid(format!(
            "h266 2D xfm: invalid {n_tb_w}x{n_tb_h} transform with a {non_zero_w}x{non_zero_h} nonzero region and {} coefficients",
            d.len()
        )));
    }
    if !(8..=16).contains(&bit_depth) || !(15..=20).contains(&log2_transform_range) {
        return Err(Error::invalid(
            "h266 2D xfm: invalid bit depth or transform range",
        ));
    }
    let resolve = |ty, n| {
        if n == 1 {
            Ok(None)
        } else {
            kernel(ty, n).map(Some).ok_or_else(|| {
                Error::unsupported(format!("h266 transform: unsupported {ty:?} size {n}"))
            })
        }
    };
    let vertical = resolve(tr_type_ver, n_tb_h)?;
    let horizontal = resolve(tr_type_hor, n_tb_w)?;
    let mut result = vec![0i32; d.len()];
    if non_zero_w == 0 || non_zero_h == 0 {
        return Ok(result);
    }
    let bound = 1i32 << log2_transform_range;
    let two_pass = vertical.is_some() && horizontal.is_some();
    let shift = log2_transform_range + (if two_pass { 5 } else { 6 }) - bit_depth;
    let round = 1i32 << (shift - 1);
    let finish = |v: i32| v.wrapping_add(round) >> shift;
    let clip = |v: i32| (v.wrapping_add(64) >> 7).clamp(-bound, bound - 1);
    let mut input = [0i32; 64];
    let mut output = [0i32; 64];

    // The output buffer holds the rounded vertical coefficients until
    // the horizontal pass overwrites each row. Only gather the coded
    // rectangle, then skip trailing zeros within each line.
    let mut active_width = 0;
    if let Some(k) = vertical {
        for x in 0..non_zero_w {
            let mut used = 0;
            for (y, v) in input[..non_zero_h].iter_mut().enumerate() {
                *v = d[y * n_tb_w + x];
                if *v != 0 {
                    used = y + 1;
                }
            }
            if used == 0 {
                continue;
            }
            k.apply(&input[..used], &mut output);
            if horizontal.is_none() {
                for (dst, &v) in result.iter_mut().zip(&output) {
                    *dst = finish(v);
                }
                return Ok(result);
            }
            active_width = x + 1;
            for (row, &v) in result.chunks_exact_mut(n_tb_w).zip(&output) {
                row[x] = clip(v);
            }
        }
    } else {
        result[..non_zero_w].copy_from_slice(&d[..non_zero_w]);
        active_width = non_zero_w;
    }
    if active_width == 0 {
        return Ok(result);
    }
    if let Some(k) = horizontal {
        for row in result.chunks_exact_mut(n_tb_w) {
            k.apply(&row[..active_width], &mut output);
            for (dst, &v) in row.iter_mut().zip(&output) {
                *dst = finish(v);
            }
        }
    } else if vertical.is_none() {
        result[0] = finish(d[0]);
    }
    Ok(result)
}

/// §8.7.4.6 — residual modification process for blocks using colour
/// space conversion (the inverse adaptive colour transform, ACT).
///
/// Invoked from the §8.4.5.1 general decoding process for intra blocks
/// (and the corresponding inter path) when
/// `cu_act_enabled_flag[ xCb ][ yCb ] == 1`. The three residual planes
/// `rY` / `rCb` / `rCr` — produced by the per-component inverse
/// transform at `controlPara == 1`, all `nTbW × nTbH` and (because ACT
/// requires a 4:4:4 single tree) co-sited — are converted in place from
/// the residual colour space back to the reconstruction colour space.
///
/// The transform is the reversible YCgCo-R inverse, applied per sample
/// after each plane is first clipped to the §7.4.3.4 residual range
/// `[ −2^(BitDepth+1), 2^(BitDepth+1) − 1 ]` (eqs. 1199–1201). Then,
/// per eqs. 1202–1205:
///
/// ```text
///   tmp      = rY  − ( rCb >> 1 )      (1202)
///   rY'      = tmp + rCb              (1203)
///   rCb'     = tmp − ( rCr >> 1 )     (1204)
///   rCr'     = rCr + rCb'             (1205)
/// ```
///
/// where eq. 1205's `rCr += rCb` reads the *already-updated* `rCb` from
/// eq. 1204 (the spec mutates the arrays in sequence). `>>` is the
/// arithmetic right shift of §5 applied to the (possibly negative,
/// already-clipped) residual operands.
///
/// Inputs:
/// * `n_tb_w`, `n_tb_h` — block dimensions; each plane is row-major of
///   length `n_tb_w * n_tb_h`.
/// * `r_y`, `r_cb`, `r_cr` — the three residual planes, modified in
///   place.
/// * `bit_depth` — the component `BitDepth` (§7.4.3.4). ACT requires
///   `BitDepthY == BitDepthC`, so a single value governs the clip.
pub fn act_residual_modification(
    n_tb_w: usize,
    n_tb_h: usize,
    r_y: &mut [i32],
    r_cb: &mut [i32],
    r_cr: &mut [i32],
    bit_depth: u32,
) -> Result<()> {
    let n = n_tb_w * n_tb_h;
    for (name, plane) in [("rY", &*r_y), ("rCb", &*r_cb), ("rCr", &*r_cr)] {
        if plane.len() != n {
            return Err(Error::invalid(format!(
                "h266 ACT: {name} length {} != {n_tb_w}x{n_tb_h}",
                plane.len()
            )));
        }
    }
    // §7.4.3.4 residual clip bound, eqs. 1199–1201.
    let lo = -(1i32 << (bit_depth + 1));
    let hi = (1i32 << (bit_depth + 1)) - 1;
    for i in 0..n {
        // Eqs. 1199–1201 — clip each plane independently first.
        let r_y_i = r_y[i].clamp(lo, hi);
        let r_cb_i = r_cb[i].clamp(lo, hi);
        let r_cr_i = r_cr[i].clamp(lo, hi);
        // Eqs. 1202–1205 — sequential in-place YCgCo-R inverse.
        let tmp = r_y_i - (r_cb_i >> 1); // 1202
        let new_y = tmp + r_cb_i; // 1203
        let new_cb = tmp - (r_cr_i >> 1); // 1204
        let new_cr = r_cr_i + new_cb; // 1205 (reads updated rCb)
        r_y[i] = new_y;
        r_cb[i] = new_cb;
        r_cr[i] = new_cr;
    }
    Ok(())
}

/// §8.7.2 `TuCResMode[ xTbY ][ yTbY ]` — the per-TU joint Cb-Cr
/// residual mode that selects which chroma component is coded and how
/// the other is derived from it (eqs. 1130–1132 / eqs. 1135–1140).
///
/// The four modes follow the §7.4.12.11 `tu_joint_cbcr_residual_flag`
/// + `transform_skip_flag` / cbf derivation (the value is the index of
/// the §7.3.11.x derivation, not a bitstream field directly):
///
/// * `None` (0) — no joint coding; Cb and Cr each carry their own
///   residual. The current component is coded independently.
/// * `CbCoded` (1) — Cb is the coded component; Cr is derived as
///   `(cSign * res) >> 1` (eq. 1132).
/// * `CbCrCoded` (2) — a single residual is shared; the coded
///   component is Cb and Cr is `cSign * res` (eq. 1131).
/// * `CrCoded` (3) — Cr is the coded component; Cb is derived as
///   `(cSign * res) >> 1` (eq. 1132).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TuCResMode {
    /// 0 — independent Cb / Cr residuals.
    None = 0,
    /// 1 — Cb coded, Cr derived (`>> 1`).
    CbCoded = 1,
    /// 2 — single shared residual, both derived (`cSign *`).
    CbCrCoded = 2,
    /// 3 — Cr coded, Cb derived (`>> 1`).
    CrCoded = 3,
}

impl TuCResMode {
    /// Map the raw §7.4.12.11 `TuCResMode` value (0..=3) onto the enum.
    pub fn from_raw(v: u8) -> Result<Self> {
        match v {
            0 => Ok(TuCResMode::None),
            1 => Ok(TuCResMode::CbCoded),
            2 => Ok(TuCResMode::CbCrCoded),
            3 => Ok(TuCResMode::CrCoded),
            other => Err(Error::invalid(format!(
                "h266 8.7.2: TuCResMode value {other} out of range 0..=3"
            ))),
        }
    }

    /// Raw 0..=3 value.
    #[inline]
    pub fn raw(self) -> u8 {
        self as u8
    }
}

/// §8.7.2 `codedCIdx` derivation — the colour component that actually
/// carries the coded residual for the current `(cIdx, TuCResMode)`
/// pair. The scaling process (§8.7.3) is invoked with `cIdx` set to
/// `codedCIdx`, so a derived chroma component reuses the scaled
/// coefficients of its coded sibling.
///
/// Spec text (§8.7.2):
/// * If `cIdx == 0` OR `TuCResMode == 0`, `codedCIdx = cIdx`.
/// * Otherwise if `TuCResMode == 1` or `2`, `codedCIdx = 1` (Cb).
/// * Otherwise (`TuCResMode == 3`), `codedCIdx = 2` (Cr).
pub fn derive_coded_c_idx(c_idx: u32, tu_c_res_mode: TuCResMode) -> u32 {
    if c_idx == 0 || tu_c_res_mode == TuCResMode::None {
        c_idx
    } else if matches!(tu_c_res_mode, TuCResMode::CbCoded | TuCResMode::CbCrCoded) {
        1
    } else {
        2
    }
}

/// The transform-domain choice for §8.7.2 step 2: either transform-skip
/// (`res[x][y] = d[x][y]`, eq. 1129) or the §8.7.4.1 separable inverse
/// transform.
#[derive(Clone, Copy, Debug)]
pub enum CodedTransform {
    /// `transform_skip_flag == 1` — the scaled coefficients are the
    /// residual directly (eq. 1129).
    Skip,
    /// `transform_skip_flag == 0` — invoke §8.7.4.1 with these kernel
    /// selectors and non-zero coefficient ranges.
    Transform {
        /// `non_zero_w` / `non_zero_h` (eqs. 1171 / 1172).
        non_zero_w: usize,
        non_zero_h: usize,
        /// Horizontal / vertical kernel selectors (Table 39 / implicit).
        tr_type_hor: TrType,
        tr_type_ver: TrType,
    },
}

/// §8.7.2 "Scaling and transformation process" — the orchestrator that
/// turns the §8.7.3 scaled transform coefficients of the **coded**
/// component into the `(nTbW)x(nTbH)` residual sample array
/// `resSamples` for the **requested** component `cIdx`, applying the
/// joint Cb-Cr (eqs. 1130–1132) residual derivation.
///
/// Composition: the caller first runs §8.7.3 (`crate::dequant`) with
/// `cIdx` set to `derive_coded_c_idx(cIdx, TuCResMode)` to obtain the
/// scaled coefficients `d`, then passes them here. Step 1 (scaling)
/// therefore happens outside this routine — this function implements
/// the new §8.7.2 logic: step 2 (transform-skip vs §8.7.4.1 dispatch,
/// eq. 1129) and step 3 (the JCCR `resSamples` derivation,
/// eqs. 1130–1132).
///
/// Inputs:
/// * `c_idx` — the requested colour component (0 = Y, 1 = Cb, 2 = Cr).
/// * `tu_c_res_mode` — `TuCResMode[ xTbY ][ yTbY ]`.
/// * `ph_joint_cbcr_sign_flag` — `ph_joint_cbcr_sign_flag`; `cSign =
///   1 − 2 * flag`.
/// * `n_tb_w` / `n_tb_h` — transform block dimensions.
/// * `d` — the §8.7.3 scaled transform coefficients of the **coded**
///   component, row-major length `n_tb_w * n_tb_h`.
/// * `coded` — the §8.7.2 step-2 transform choice (skip vs transform)
///   for the coded component.
/// * `bit_depth` — component `BitDepth` (only used on the transform
///   path, §8.7.4.1 step 6).
/// * `log2_transform_range` — `Log2TransformRange` (default 15).
///
/// Output: `resSamples[x][y]`, row-major `n_tb_w * n_tb_h`.
#[allow(clippy::too_many_arguments)]
pub fn scaling_and_transformation(
    c_idx: u32,
    tu_c_res_mode: TuCResMode,
    ph_joint_cbcr_sign_flag: bool,
    n_tb_w: usize,
    n_tb_h: usize,
    d: &[i32],
    coded: CodedTransform,
    bit_depth: u32,
    log2_transform_range: u32,
) -> Result<Vec<i32>> {
    let n = n_tb_w * n_tb_h;
    if d.len() != n {
        return Err(Error::invalid(format!(
            "h266 8.7.2: scaled-coeff length {} != {n_tb_w}x{n_tb_h}",
            d.len()
        )));
    }
    let coded_c_idx = derive_coded_c_idx(c_idx, tu_c_res_mode);
    // §8.7.2 — cSign = 1 − 2 * ph_joint_cbcr_sign_flag.

    // Step 2 — res of the coded component (eq. 1129 or §8.7.4.1).
    let res = match coded {
        CodedTransform::Skip => d.to_vec(),
        CodedTransform::Transform {
            non_zero_w,
            non_zero_h,
            tr_type_hor,
            tr_type_ver,
        } => inverse_transform_2d(
            n_tb_w,
            n_tb_h,
            non_zero_w,
            non_zero_h,
            tr_type_hor,
            tr_type_ver,
            d,
            bit_depth,
            log2_transform_range,
        )?,
    };

    // Step 3 — resSamples of the requested component (eqs. 1130–1132).
    if c_idx == coded_c_idx {
        // eq. 1130 — the coded component itself.
        Ok(res)
    } else {
        Ok(joint_partner(&res, tu_c_res_mode, ph_joint_cbcr_sign_flag))
    }
}

/// §8.7.2 eqs. 1131 and 1132 derive the uncoded chroma component
/// from a single inverse transform of the coded block.
fn joint_partner(coded: &[i32], mode: TuCResMode, negate: bool) -> Vec<i32> {
    let sign = if negate { -1 } else { 1 };
    let shift = u32::from(mode != TuCResMode::CbCrCoded);
    coded.iter().map(|&r| (sign * r) >> shift).collect()
}

/// Return both chroma planes in Cb, Cr order after a single inverse
/// transform. LMCS and colour conversion use the unmodified pair.
pub(crate) fn joint_chroma(
    coded: Vec<i32>,
    mode: TuCResMode,
    negate: bool,
) -> (Vec<i32>, Vec<i32>) {
    debug_assert_ne!(mode, TuCResMode::None);
    let other = joint_partner(&coded, mode, negate);
    if mode == TuCResMode::CrCoded {
        (other, coded)
    } else {
        (coded, other)
    }
}

/// Apply the 32-point DST-VII (§8.7.4.4 eq. 1178 with the §8.7.4.5
/// eqs. 1188 – 1191 matrix). Per the print-transposition erratum (see
/// the module doc), the eq. 1189 / eq. 1191 bodies hold the declared
/// `transMatrix[ m ][ n ]` (m = transformed-sample position, n =
/// coefficient) at printed position `[ n ][ m ]` / `[ n ][ m − 16 ]`,
/// so `y[ i ] = Σ_j printed[ j ][ i or i − 16 ] · x[ j ]`.
///
/// Only coefficient columns 0..15 exist on the wire: a 32-point
/// DST-VII / DCT-VIII TB is coefficient-limited to the low 16
/// frequencies (§7.3.11.5 `MtsZeroOutSigCoeffFlag` for explicit MTS,
/// the §7.3.11.11 `cu_sbt_flag` zero-out arm for SBT). We enforce
/// `nonZeroS ≤ 16` here.
#[cfg(test)]
fn apply_dst_vii_32(non_zero_s: usize, x: &[i32]) -> Vec<i32> {
    apply_split_32(&DST_VII_32_COL_0_15, &DST_VII_32_COL_16_31, non_zero_s, x)
}

/// 32-point DCT-VIII twin of [`apply_dst_vii_32`] (eqs. 1195 – 1198).
#[cfg(test)]
fn apply_dct_viii_32(non_zero_s: usize, x: &[i32]) -> Vec<i32> {
    apply_split_32(&DCT_VIII_32_COL_0_15, &DCT_VIII_32_COL_16_31, non_zero_s, x)
}

/// Shared 32-point matrix multiply over a printed-transposed split
/// table pair: `lo` carries transformed-sample positions 0..15, `hi`
/// positions 16..31, both with the coefficient index as the printed
/// row.
#[cfg(test)]
fn apply_split_32(
    lo: &[[i16; 16]; 16],
    hi: &[[i16; 16]; 16],
    non_zero_s: usize,
    x: &[i32],
) -> Vec<i32> {
    let non_zero_s = non_zero_s.min(16);
    let mut y = vec![0i32; 32];
    for (i, y_i) in y.iter_mut().enumerate() {
        let mut acc: i64 = 0;
        for j in 0..non_zero_s {
            let m = if i < 16 { lo[j][i] } else { hi[j][i - 16] };
            acc += m as i64 * x[j] as i64;
        }
        *y_i = acc as i32;
    }
    y
}

#[cfg(test)]
mod tests {

    /// r487 — the flattened kernels against the per-term reference
    /// multiplies they replaced: every (type, size, nonZeroS) on
    /// inputs that span the 16-bit coefficient range and beyond (the
    /// 32-bit wrap-around included).
    #[test]
    fn flattened_kernels_match_the_per_term_reference() {
        let mut state = 0x2545_f491u32;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for round in 0..40 {
            let wide = round % 4 == 3;
            let x: Vec<i32> = (0..64)
                .map(|_| {
                    let r = rnd() as i32;
                    if wide {
                        r
                    } else {
                        (r >> 16).clamp(-32768, 32767)
                    }
                })
                .collect();
            for &n in &[2usize, 4, 8, 16, 32, 64] {
                for nz in 0..=n {
                    let got = one_d_transform(TrType::DctII, n, nz, &x).unwrap();
                    // The reference accumulates in 64 bits and stores 32.
                    assert_eq!(got, apply_dct_ii(n, nz, &x), "DCT-II {n} nz {nz}");
                }
            }
            for nz in 0..=4 {
                assert_eq!(
                    one_d_transform(TrType::DstVII, 4, nz, &x).unwrap(),
                    apply_matrix(&DST_VII_4, nz, &x)
                );
                assert_eq!(
                    one_d_transform(TrType::DctVIII, 4, nz, &x).unwrap(),
                    apply_matrix(&DCT_VIII_4, nz, &x)
                );
            }
            for nz in 0..=8 {
                assert_eq!(
                    one_d_transform(TrType::DstVII, 8, nz, &x).unwrap(),
                    apply_matrix(&DST_VII_8, nz, &x)
                );
                assert_eq!(
                    one_d_transform(TrType::DctVIII, 8, nz, &x).unwrap(),
                    apply_matrix(&DCT_VIII_8, nz, &x)
                );
            }
            for nz in 0..=16 {
                assert_eq!(
                    one_d_transform(TrType::DstVII, 16, nz, &x).unwrap(),
                    apply_matrix(&DST_VII_16, nz, &x)
                );
                assert_eq!(
                    one_d_transform(TrType::DctVIII, 16, nz, &x).unwrap(),
                    apply_matrix(&DCT_VIII_16, nz, &x)
                );
            }
            for nz in 0..=32 {
                assert_eq!(
                    one_d_transform(TrType::DstVII, 32, nz, &x).unwrap(),
                    apply_dst_vii_32(nz, &x)
                );
                assert_eq!(
                    one_d_transform(TrType::DctVIII, 32, nz, &x).unwrap(),
                    apply_dct_viii_32(nz, &x)
                );
            }
        }
        assert!(one_d_transform(TrType::DstVII, 64, 1, &[1]).is_err());
        assert!(one_d_transform(TrType::DstVII, 2, 1, &[1]).is_err());
        assert!(one_d_transform(TrType::DctII, 12, 1, &[1]).is_err());
        assert!(one_d_transform(TrType::DctII, 128, 1, &[1]).is_err());
    }
    use super::*;

    #[test]
    fn extended_precision_preserves_large_intermediate_coefficients() {
        for dc in [131072, -131072] {
            let out = inverse_transform_2d(
                4,
                4,
                1,
                1,
                TrType::DctII,
                TrType::DctII,
                &{
                    let mut levels = [0; 16];
                    levels[0] = dc;
                    levels
                },
                12,
                18,
            )
            .unwrap();
            assert_eq!(out, vec![dc / 64; 16]);
        }
    }

    /// §7.3.11.4 — a 128×128 CU tiles into four 64×64 TBs. For a square
    /// over-size CU `verSplitFirst == 0` (`w > h` is false), so the
    /// recursion splits *horizontally* first: the top 128×64 row (then
    /// split vertically into TL, TR) precedes the bottom row (BL, BR).
    #[test]
    fn transform_tree_tiles_128x128_four_64_tiles() {
        let tiles = transform_tree_tiles(128, 128, 64);
        assert_eq!(tiles.len(), 4);
        assert_eq!(
            tiles[0],
            TbTile {
                x: 0,
                y: 0,
                w: 64,
                h: 64
            }
        );
        assert_eq!(
            tiles[1],
            TbTile {
                x: 64,
                y: 0,
                w: 64,
                h: 64
            }
        );
        assert_eq!(
            tiles[2],
            TbTile {
                x: 0,
                y: 64,
                w: 64,
                h: 64
            }
        );
        assert_eq!(
            tiles[3],
            TbTile {
                x: 64,
                y: 64,
                w: 64,
                h: 64
            }
        );
    }

    /// §7.3.11.4 — non-square + already-small cases.
    #[test]
    fn transform_tree_tiles_rect_and_small() {
        // 128×64 → two 64×64 laid left-to-right (vertical split first).
        let tiles = transform_tree_tiles(128, 64, 64);
        assert_eq!(tiles.len(), 2);
        assert_eq!(
            tiles[0],
            TbTile {
                x: 0,
                y: 0,
                w: 64,
                h: 64
            }
        );
        assert_eq!(
            tiles[1],
            TbTile {
                x: 64,
                y: 0,
                w: 64,
                h: 64
            }
        );
        // 64×128 → two 64×64 top-to-bottom (horizontal split).
        let tiles = transform_tree_tiles(64, 128, 64);
        assert_eq!(tiles.len(), 2);
        assert_eq!(
            tiles[0],
            TbTile {
                x: 0,
                y: 0,
                w: 64,
                h: 64
            }
        );
        assert_eq!(
            tiles[1],
            TbTile {
                x: 0,
                y: 64,
                w: 64,
                h: 64
            }
        );
        // ≤ MaxTbSizeY → a single tile spanning the whole CU.
        let tiles = transform_tree_tiles(32, 16, 64);
        assert_eq!(
            tiles,
            vec![TbTile {
                x: 0,
                y: 0,
                w: 32,
                h: 16
            }]
        );
    }

    /// §7.4.12.5 eqs. 177 / 178 — SbtNumFourthsTb0 over the four
    /// (cu_sbt_quad_flag, cu_sbt_pos_flag) combinations.
    #[test]
    fn sbt_num_fourths_tb0_matches_eqs_177_178() {
        // half-size (quad=0): pos=0 → 2, pos=1 → 2.
        assert_eq!(sbt_num_fourths_tb0(false, false), 2);
        assert_eq!(sbt_num_fourths_tb0(false, true), 2);
        // quarter-size (quad=1): pos=0 → 1, pos=1 → 3.
        assert_eq!(sbt_num_fourths_tb0(true, false), 1);
        assert_eq!(sbt_num_fourths_tb0(true, true), 3);
    }

    /// §7.4.12.5 / §7.3.11.10 — the residual TU occupies the sub-region
    /// selected by `cu_sbt_pos_flag` and the split axis.
    #[test]
    fn sbt_geometry_places_residual_tu() {
        // Vertical half-split (quad=0, horiz=0): trafoWidth = 32 * 2/4 =
        // 16. pos=0 → residual in TU0 (left half).
        let g = sbt_geometry(32, 16, false, false, false);
        assert_eq!((g.res_x, g.res_y, g.res_w, g.res_h), (0, 0, 16, 16));
        // pos=1 → residual in TU1 (right half).
        let g = sbt_geometry(32, 16, false, false, true);
        assert_eq!((g.res_x, g.res_y, g.res_w, g.res_h), (16, 0, 16, 16));
        // Horizontal quarter-split (quad=1, horiz=1): pos=0 →
        // trafoHeight = 16 * 1/4 = 4, residual in TU0 (top quarter).
        let g = sbt_geometry(32, 16, true, true, false);
        assert_eq!((g.res_x, g.res_y, g.res_w, g.res_h), (0, 0, 32, 4));
        // pos=1 → SbtNumFourthsTb0 = 3, trafoHeight = 12, residual in
        // TU1 (bottom 4 rows).
        let g = sbt_geometry(32, 16, true, true, true);
        assert_eq!((g.res_x, g.res_y, g.res_w, g.res_h), (0, 12, 32, 4));
    }

    /// Table 40 — SBT residual-TU transform kernels.
    #[test]
    fn sbt_tr_types_match_table_40() {
        assert_eq!(
            sbt_tr_types(false, false),
            (TrType::DctVIII, TrType::DstVII)
        );
        assert_eq!(sbt_tr_types(false, true), (TrType::DstVII, TrType::DstVII));
        assert_eq!(sbt_tr_types(true, false), (TrType::DstVII, TrType::DctVIII));
        assert_eq!(sbt_tr_types(true, true), (TrType::DstVII, TrType::DstVII));
    }

    /// A DC-only input (`x[0]` non-zero, others zero) through DST-VII
    /// extracts the first column of the matrix, scaled by `x[0]`.
    #[test]
    fn dst_vii_4_dc_input_returns_first_column() {
        let x = [100, 0, 0, 0];
        let y = one_d_transform(TrType::DstVII, 4, 1, &x).unwrap();
        // Printed row 0 (= declared transMatrix[ i ][ 0 ] per the
        // print-transposition erratum): the first inverse-DST-VII
        // basis rises monotonically.
        assert_eq!(y, vec![29 * 100, 55 * 100, 74 * 100, 84 * 100]);
    }

    /// Same for DCT-VIII 4×4 (symmetric kernel — printed row 0 and
    /// column 0 coincide).
    #[test]
    fn dct_viii_4_dc_input_returns_first_column() {
        let x = [50, 0, 0, 0];
        let y = one_d_transform(TrType::DctVIII, 4, 1, &x).unwrap();
        assert_eq!(y, vec![84 * 50, 74 * 50, 55 * 50, 29 * 50]);
    }

    /// Feeding an impulse in coefficient position k returns the k-th
    /// printed ROW of the matrix (the declared k-th coefficient
    /// column, per the §8.7.4.5 print-transposition erratum). Loop
    /// over all 8 positions of DST-VII 8.
    #[test]
    fn dst_vii_8_impulse_responses_match_columns() {
        for k in 0..8 {
            let mut x = [0i32; 8];
            x[k] = 1;
            let y = one_d_transform(TrType::DstVII, 8, 8, &x).unwrap();
            let expected: Vec<i32> = DST_VII_8[k].iter().map(|&v| v as i32).collect();
            assert_eq!(y, expected, "DST-VII-8 printed row {k} mismatch");
        }
    }

    /// Orientation pin for the print-transposition erratum: the first
    /// inverse basis of every DST-VII size (the response to a lone DC
    /// coefficient) is monotonically non-decreasing (the largest two
    /// integer-rounded samples may tie). This is true of every printed
    /// ROW 0 and false of every printed COLUMN 0 (which rises then
    /// falls past the kernel's half-period), so it discriminates the
    /// two readings from the Recommendation's own data.
    #[test]
    fn dst_vii_first_basis_is_monotone() {
        for n in [4usize, 8, 16, 32] {
            let mut x = vec![0i32; n];
            x[0] = 1000;
            let y = one_d_transform(TrType::DstVII, n, 1, &x).unwrap();
            for i in 1..n {
                assert!(y[i] >= y[i - 1], "DST-VII {n} first basis dips at {i}");
            }
            assert!(y[n - 1] > y[0], "DST-VII {n} first basis is flat");
        }
    }

    #[test]
    fn dst_vii_is_linear() {
        let a = [3, -7, 12, 5];
        let b = [-2, 1, 8, -4];
        let sum: Vec<i32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let ta = one_d_transform(TrType::DstVII, 4, 4, &a).unwrap();
        let tb = one_d_transform(TrType::DstVII, 4, 4, &b).unwrap();
        let tsum = one_d_transform(TrType::DstVII, 4, 4, &sum).unwrap();
        for i in 0..4 {
            assert_eq!(tsum[i], ta[i] + tb[i], "linearity fails at row {i}");
        }
    }

    #[test]
    fn non_zero_s_clips_input() {
        let x_full = [10, 20, 30, 40];
        let _y_full = one_d_transform(TrType::DstVII, 4, 4, &x_full).unwrap();
        let y_trunc = one_d_transform(TrType::DstVII, 4, 2, &x_full).unwrap();
        let expected: Vec<i32> = (0..4)
            .map(|i| (DST_VII_4[0][i] as i32 * 10) + (DST_VII_4[1][i] as i32 * 20))
            .collect();
        assert_eq!(y_trunc, expected);
    }

    #[test]
    fn non_zero_s_out_of_range_is_rejected() {
        let x = [1, 2, 3, 4, 5];
        assert!(one_d_transform(TrType::DstVII, 4, 5, &x).is_err());
    }

    /// DCT-II DC column: `transMatrix[m][0] = 64` for m = 0..15 per the
    /// top row of transMatrixCol0to15 (eq. 1180). That row is `{64, 64,
    /// ..., 64}` in the spec — i.e. the first element of each `m`-row
    /// of the logical matrix. In our storage that's
    /// `DCT_II_COL_0_15[0][m]` for m=0..15.
    #[test]
    fn dct_ii_dc_column_first_half_is_64() {
        for m in 0..16 {
            assert_eq!(dct_ii_entry(m, 0), 64, "m={m}");
        }
    }

    /// For size 4, stride=16. The 4×4 inverse-transform submatrix uses
    /// rows 0..3 and columns {0, 16, 32, 48}. Column 0 (applied to the
    /// DC coefficient) is `{64, 64, 64, 64}` for rows 0..3 — the spec's
    /// first-row entries of transMatrixCol0to15.
    #[test]
    fn dct_ii_size4_dc_col_is_64_64_64_64() {
        assert_eq!(dct_ii_entry(0, 0), 64);
        assert_eq!(dct_ii_entry(1, 0), 64);
        assert_eq!(dct_ii_entry(2, 0), 64);
        assert_eq!(dct_ii_entry(3, 0), 64);
    }

    /// The full 64×64 matrix should exhibit the symmetry from eqs.
    /// 1183 / 1184. Spot-check a few rows.
    #[test]
    fn dct_ii_symmetry() {
        // Eq. 1184: row 48 = (n & 1 ? -1 : 1) * transMatrixCol0to15[63 - 48][n]
        //                  = sign * DCT_II_COL_0_15[n][15]. Row n=0, col 15 = 64.
        assert_eq!(dct_ii_entry(48, 0), 64);
        // n=1, col 15 of DCT_II_COL_0_15[1] = 65 (last value in row 1).
        assert_eq!(dct_ii_entry(48, 1), -65);
        // Eq. 1183: row 32 = sign * transMatrixCol16to31[47 - 32][n]
        //                  = sign * DCT_II_COL_16_31[n][15].
        // At n=0: DCT_II_COL_16_31[0][15] = 64 → transMatrix[32][0] = +64.
        assert_eq!(dct_ii_entry(32, 0), 64);
        // At n=1: DCT_II_COL_16_31[1][15] = 2 → transMatrix[32][1] = -2.
        assert_eq!(dct_ii_entry(32, 1), -2);
        // At m=47, 47-m=0 → DCT_II_COL_16_31[n][0] (the DC column of the
        // second half). At n=0: value=64. At n=1: value=62.
        assert_eq!(dct_ii_entry(47, 0), 64);
        assert_eq!(dct_ii_entry(47, 1), -62);
        // At m=63, 63-m=0 → DCT_II_COL_0_15[n][0] (DC column of first half).
        // At n=0: 64. At n=1: -91. At n=2: 90.
        assert_eq!(dct_ii_entry(63, 0), 64);
        assert_eq!(dct_ii_entry(63, 1), -91);
        assert_eq!(dct_ii_entry(63, 2), 90);
    }

    /// DCT-II size-4 impulse: x = [1,0,0,0] feeds the DC coefficient,
    /// which maps to the first column of transMatrix — all 64s (see
    /// eq. 1180 top row).
    #[test]
    fn dct_ii_size4_dc_impulse() {
        let x = [1, 0, 0, 0];
        let y = one_d_transform(TrType::DctII, 4, 1, &x).unwrap();
        assert_eq!(y, vec![64, 64, 64, 64]);
    }

    /// DCT-II size-4 second-coefficient impulse: `x = [0, 1, 0, 0]`
    /// with stride=16 accesses `transMatrix[i][16]` for i=0..3. The
    /// spec's `transMatrixCol0to15[m][16] = DCT_II_COL_0_15[16][m]`
    /// which is PDF row 16 (starts with 83): `[83, 36, -36, -83]`.
    #[test]
    fn dct_ii_size4_ac_impulse() {
        let x = [0, 1, 0, 0];
        let y = one_d_transform(TrType::DctII, 4, 2, &x).unwrap();
        assert_eq!(y, vec![83, 36, -36, -83]);
    }

    /// DCT-II size-2: stride = 32. The two columns of trMatrix used are
    /// `dct_ii_entry(i, 0)` and `dct_ii_entry(i, 32)` for i ∈ {0, 1}.
    /// At column 0 the spec's first row of transMatrixCol0to15 is all
    /// `64`s. At column 32 the row 0 is `[64, -64, 64, ...]`. So:
    ///   y[0] = trMat[0][0] * x[0] + trMat[0][32] * x[1] = 64*x[0] + 64*x[1]
    ///   y[1] = trMat[1][0] * x[0] + trMat[1][32] * x[1] = 64*x[0] + (-64)*x[1]
    /// (Spec uses transMatrix[m][n] indexing, with n the input/coefficient
    /// index and m the output/spatial index.)
    #[test]
    fn dct_ii_size2_dc_impulse() {
        // x = [1, 0]: y = (64, 64) — broadcast DC.
        let x = [1, 0];
        let y = one_d_transform(TrType::DctII, 2, 1, &x).unwrap();
        assert_eq!(y, vec![64, 64]);
    }

    /// DCT-II size-2 AC impulse: x = [0, 1] picks the column at offset 32.
    /// Per the spec's column 32 = `[64, -64, ...]`, the size-2 output is
    /// `[64, -64]`.
    #[test]
    fn dct_ii_size2_ac_impulse() {
        let x = [0, 1];
        let y = one_d_transform(TrType::DctII, 2, 2, &x).unwrap();
        assert_eq!(y, vec![64, -64]);
    }

    /// 2D DCT-II at 2×2 round-trips through `inverse_transform_2d`. A
    /// single non-zero DC coefficient must produce a constant result
    /// vector of length 4 after both 1D passes and the bd-shift.
    /// At bit_depth=8, log2_transform_range=15: bd_shift = 5+15-8 = 12.
    /// Vertical pass: e[0][y] = 64*100 = 6400 broadcast.
    /// Step 2 mid-shift: g[y][0] = (6400 + 64) >> 7 = 50.
    /// Horizontal: r_row = [64*50, 64*50] = [3200, 3200].
    /// Step 6: (3200 + 2048) >> 12 = 1.
    #[test]
    fn inverse_2d_dct_ii_2x2_dc() {
        let mut d = vec![0i32; 4];
        d[0] = 100;
        let r = inverse_transform_2d(2, 2, 1, 1, TrType::DctII, TrType::DctII, &d, 8, 15).unwrap();
        // All four samples must be equal — the size-2 DC propagation
        // produces a flat 2x2 block.
        assert_eq!(r, vec![1, 1, 1, 1]);
    }

    /// 2D DCT-II at 2×4 (asymmetric) — exercises the size-2 vertical path
    /// against the existing size-4 horizontal path.
    #[test]
    fn inverse_2d_dct_ii_2x4_runs() {
        let d = vec![0i32; 8];
        let r = inverse_transform_2d(2, 4, 2, 4, TrType::DctII, TrType::DctII, &d, 8, 15).unwrap();
        // All-zero input → all-zero output.
        assert_eq!(r, vec![0i32; 8]);
    }

    /// 2D DCT-II at 4×2 — exercises the size-2 horizontal path against
    /// the existing size-4 vertical path.
    #[test]
    fn inverse_2d_dct_ii_4x2_runs() {
        let d = vec![0i32; 8];
        let r = inverse_transform_2d(4, 2, 4, 2, TrType::DctII, TrType::DctII, &d, 8, 15).unwrap();
        assert_eq!(r, vec![0i32; 8]);
    }

    /// DCT-II linearity.
    #[test]
    fn dct_ii_is_linear() {
        let a = [3, -7, 12, 5];
        let b = [-2, 1, 8, -4];
        let sum: Vec<i32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let ta = one_d_transform(TrType::DctII, 4, 4, &a).unwrap();
        let tb = one_d_transform(TrType::DctII, 4, 4, &b).unwrap();
        let tsum = one_d_transform(TrType::DctII, 4, 4, &sum).unwrap();
        for i in 0..4 {
            assert_eq!(tsum[i], ta[i] + tb[i]);
        }
    }

    /// DST-VII / DCT-VIII at size 16 / 32 now land.
    #[test]
    fn dst_vii_16_dc_impulse() {
        let mut x = [0i32; 16];
        x[0] = 1;
        let y = one_d_transform(TrType::DstVII, 16, 1, &x).unwrap();
        let expected: Vec<i32> = DST_VII_16[0].iter().map(|&v| v as i32).collect();
        assert_eq!(y, expected);
    }

    #[test]
    fn dct_viii_16_dc_impulse() {
        let mut x = [0i32; 16];
        x[0] = 1;
        let y = one_d_transform(TrType::DctVIII, 16, 1, &x).unwrap();
        let expected: Vec<i32> = DCT_VIII_16[0].iter().map(|&v| v as i32).collect();
        assert_eq!(y, expected);
    }

    /// Size 64 DCT-II is now wired through the full 64×64 trMatrix
    /// (§8.7.4.2 eq. 1184). A pure-zero input round-trips to the
    /// zero vector, and a DC impulse picks out the first column
    /// (constant `64` per the spec's normalisation).
    #[test]
    fn dct_ii_64_zero_input_is_zero() {
        let x = vec![0i32; 64];
        let y = one_d_transform(TrType::DctII, 64, 64, &x).unwrap();
        assert_eq!(y, vec![0i32; 64]);
    }

    /// Size 64 DCT-II DC impulse: column `n=0` of the trMatrix is the
    /// constant `64` per §8.7.4.5; a non-zero coefficient at index 0
    /// therefore broadcasts that constant across the output.
    #[test]
    fn dct_ii_64_dc_impulse_broadcasts_constant() {
        let mut x = vec![0i32; 64];
        x[0] = 100;
        let y = one_d_transform(TrType::DctII, 64, 64, &x).unwrap();
        assert!(y.iter().all(|&v| v == 64 * 100), "got {:?}", &y[..8]);
    }

    /// MTS table 39 lookup. Only index 0 maps (DCT-II, DCT-II); others
    /// pick DST-VII / DCT-VIII per the spec table.
    #[test]
    fn mts_idx_table_39() {
        assert_eq!(mts_idx_to_tr_types(0), Some((TrType::DctII, TrType::DctII)));
        assert_eq!(
            mts_idx_to_tr_types(1),
            Some((TrType::DstVII, TrType::DstVII))
        );
        assert_eq!(
            mts_idx_to_tr_types(2),
            Some((TrType::DctVIII, TrType::DstVII))
        );
        assert_eq!(
            mts_idx_to_tr_types(3),
            Some((TrType::DstVII, TrType::DctVIII))
        );
        assert_eq!(
            mts_idx_to_tr_types(4),
            Some((TrType::DctVIII, TrType::DctVIII))
        );
        assert_eq!(mts_idx_to_tr_types(5), None);
    }

    /// Implicit MTS picks DST-VII for dimensions in 4..=16 and DCT-II
    /// otherwise.
    #[test]
    fn implicit_mts_dimension_thresholds() {
        assert_eq!(
            implicit_mts_tr_types(4, 4),
            (TrType::DstVII, TrType::DstVII)
        );
        assert_eq!(
            implicit_mts_tr_types(16, 16),
            (TrType::DstVII, TrType::DstVII)
        );
        assert_eq!(
            implicit_mts_tr_types(32, 32),
            (TrType::DctII, TrType::DctII)
        );
        assert_eq!(
            implicit_mts_tr_types(16, 32),
            (TrType::DstVII, TrType::DctII)
        );
    }

    /// 2D inverse transform DC round-trip: a single DC coefficient in
    /// the top-left corner produces a constant residual (up to the
    /// mid-shift + bdShift rounding). Use DCT-II at N=4 where
    /// transMatrix[*][0] = 64 so the 1D transforms yield 64*k in every
    /// row/col, then the composition adds 64 / shift >> 7 and
    /// 1<<(bdShift-1) / bdShift shifts.
    #[test]
    fn inverse_2d_dct_ii_dc_impulse() {
        // d[0][0] = 100, rest zero. nTbW = nTbH = 4.
        let mut d = vec![0i32; 16];
        d[0] = 100;
        // bitDepth = 10, Log2TransformRange = 15.
        let res = inverse_transform_2d(
            4,
            4,
            1, // non_zero_w: only DC column has non-zero
            1, // non_zero_h: only DC row has non-zero
            TrType::DctII,
            TrType::DctII,
            &d,
            10,
            15,
        )
        .unwrap();
        // Manual derivation:
        //   Step 1: vertical DCT-II on column x=0 with y=0..0. nonZeroH=1, nTbH=4.
        //     e[x=0][y] = DCT_II[y][0] * d[0][0] = 64 * 100 = 6400 for y=0..3.
        //   Step 2: g[0][y] = ((6400 + 64) >> 7) = (6464 >> 7) = 50.
        //   Step 4: horizontal DCT-II on row y with g[0..0][y] (nonZeroW=1).
        //     r[x][y] = DCT_II[x][0] * g[0][y] = 64 * 50 = 3200 for x=0..3.
        //   Step 6: bdShift = 5 + 15 - 10 = 10; round = 512.
        //     res[x][y] = (3200 + 512) >> 10 = 3712 >> 10 = 3.
        for v in &res {
            assert_eq!(*v, 3);
        }
    }

    #[test]
    fn inverse_2d_matches_separate_passes() {
        use TrType::{DctII, DctVIII, DstVII};
        let mut seed = 123_u32;
        for (w, h, hor, ver) in [
            (1usize, 1usize, DctII, DctII),
            (1, 16, DctII, DstVII),
            (8, 1, DctVIII, DctII),
            (2, 4, DctII, DctII),
            (8, 32, DstVII, DctVIII),
            (32, 4, DctVIII, DctII),
            (16, 64, DctII, DctII),
            (64, 16, DctII, DstVII),
        ] {
            for (depth, range) in [(8, 15), (12, 18), (16, 20)] {
                for (nx, ny) in [(0, 0), (1, 1), (w, h), (w.div_ceil(2), h.div_ceil(2))] {
                    // Uncoded tails may still contain data from another block.
                    let mut d = vec![123; w * h];
                    for row in d.chunks_exact_mut(w).take(ny) {
                        for x in &mut row[..nx] {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            *x = if seed & 3 == 0 {
                                0
                            } else {
                                (seed as i32) >> (32 - range)
                            };
                        }
                    }
                    let mut reference = vec![0; w * h];
                    for x in 0..nx {
                        let col: Vec<_> = d.chunks_exact(w).take(ny).map(|row| row[x]).collect();
                        let v = if h == 1 {
                            col
                        } else {
                            one_d_transform(ver, h, ny, &col).unwrap()
                        };
                        let bound = 1 << range;
                        for (row, y) in reference.chunks_exact_mut(w).zip(v) {
                            row[x] = if w > 1 && h > 1 {
                                ((y + 64) >> 7).clamp(-bound, bound - 1)
                            } else {
                                y
                            };
                        }
                    }
                    if w > 1 {
                        for row in reference.chunks_exact_mut(w) {
                            row.copy_from_slice(&one_d_transform(hor, w, nx, row).unwrap());
                        }
                    }
                    let shift = range - depth + if w > 1 && h > 1 { 5 } else { 6 };
                    for x in &mut reference {
                        *x = (*x + (1 << (shift - 1))) >> shift;
                    }
                    assert_eq!(
                        inverse_transform_2d(w, h, nx, ny, hor, ver, &d, depth, range).unwrap(),
                        reference,
                        "{w}x{h} {nx}x{ny} {depth} bits"
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_2d_rejects_bad_input() {
        use TrType::{DctII, DstVII};
        assert!(inverse_transform_2d(usize::MAX, 2, 0, 0, DctII, DctII, &[], 8, 15).is_err());
        assert!(inverse_transform_2d(0, 1, 0, 0, DctII, DctII, &[], 8, 15).is_err());
        assert!(inverse_transform_2d(2, 2, 0, 0, DctII, DstVII, &[0; 4], 8, 15).is_err());
        assert!(inverse_transform_2d(2, 2, 2, 2, DctII, DctII, &[0; 4], 20, 15).is_err());
        assert!(inverse_transform_2d(2, 2, 2, 2, DctII, DctII, &[0; 4], 10, 32).is_err());
        let d = vec![0i32; 10]; // wrong size for 4x4
        assert!(
            inverse_transform_2d(4, 4, 4, 4, TrType::DctII, TrType::DctII, &d, 10, 15).is_err()
        );
    }

    /// §8.7.4.6 — the inverse ACT (eqs. 1202–1205) is the lossless
    /// reverse of the encoder-side forward transform.
    ///
    /// The forward direction inverts each spec step exactly (it is the
    /// algebraic inverse of eqs. 1202–1205):
    ///
    /// ```text
    ///   rCb_in = rCb_out + ( rCr_out − rCb_out >> ... )   // reversed
    /// ```
    ///
    /// Rather than re-derive symbolically, the test takes arbitrary
    /// ACT-domain residuals `(a, b, c)`, runs them through the inverse to
    /// get `(Y, Cb, Cr)`, then reverses the four assignments step-by-step
    /// — `rCr_orig = Cr − Cb`, `tmp = Cb + (rCr_orig >> 1)`,
    /// `rCb_orig = Cr_pre? …` — to recover `(a, b, c)` bit-exactly. The
    /// four-step inverse is itself invertible, so recovering the inputs
    /// confirms the implementation realises the documented sequence.
    ///
    /// All operands stay inside `[−2^(BitDepth+1), 2^(BitDepth+1)−1]` so
    /// the eqs. 1199–1201 clamps are no-ops.
    #[test]
    fn act_inverse_is_invertible() {
        let bit_depth = 10u32;
        let samples: [(i32, i32, i32); 5] = [
            (0, 0, 0),
            (100, -40, 73),
            (-300, 200, -150),
            (7, -7, 13),
            (-1, 1, -2),
        ];
        for &(a, b, c) in &samples {
            let mut r_y = vec![a];
            let mut r_cb = vec![b];
            let mut r_cr = vec![c];
            act_residual_modification(1, 1, &mut r_y, &mut r_cb, &mut r_cr, bit_depth).unwrap();
            let (yy, cb, cr) = (r_y[0], r_cb[0], r_cr[0]);
            // Reverse the spec steps:
            //   1205: rCr_orig = cr − cb
            //   1204: tmp      = cb + (rCr_orig >> 1)
            //   1203: rCb_orig = yy − tmp
            //   1202: rY_orig  = tmp + (rCb_orig >> 1)
            let rcr_orig = cr - cb;
            let tmp = cb + (rcr_orig >> 1);
            let rcb_orig = yy - tmp;
            let ry_orig = tmp + (rcb_orig >> 1);
            assert_eq!(
                (ry_orig, rcb_orig, rcr_orig),
                (a, b, c),
                "ACT inverse not invertible for ({a}, {b}, {c})"
            );
        }
    }

    /// Eqs. 1202–1205 worked by hand for a single sample.
    #[test]
    fn act_single_sample_matches_hand_derivation() {
        // rY=120, rCb=40, rCr=-30, all inside the BitDepth=8 clip
        // window [-512, 511].
        let mut r_y = vec![120];
        let mut r_cb = vec![40];
        let mut r_cr = vec![-30];
        act_residual_modification(1, 1, &mut r_y, &mut r_cb, &mut r_cr, 8).unwrap();
        // tmp = 120 - (40 >> 1) = 120 - 20 = 100      (1202)
        // rY  = 100 + 40 = 140                         (1203)
        // rCb = 100 - (-30 >> 1) = 100 - (-15) = 115   (1204)
        // rCr = -30 + 115 = 85                         (1205)
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (140, 115, 85));
    }

    /// Eqs. 1199–1201 clamp each plane to ±2^(BitDepth+1) BEFORE the
    /// transform. At BitDepth=8 the window is [-512, 511]; an input of
    /// 10_000 in rY clamps to 511 first.
    #[test]
    fn act_clips_residuals_before_transform() {
        let mut r_y = vec![10_000];
        let mut r_cb = vec![0];
        let mut r_cr = vec![0];
        act_residual_modification(1, 1, &mut r_y, &mut r_cb, &mut r_cr, 8).unwrap();
        // rY clamps to 511, rCb=rCr=0:
        //   tmp = 511 - 0 = 511; rY = 511; rCb = 511; rCr = 511.
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (511, 511, 511));

        // Negative overflow clamps to -512.
        let mut r_y = vec![-99_999];
        let mut r_cb = vec![0];
        let mut r_cr = vec![0];
        act_residual_modification(1, 1, &mut r_y, &mut r_cb, &mut r_cr, 8).unwrap();
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (-512, -512, -512));
    }

    /// Right shift is arithmetic on negative operands (eqs. 1202 / 1204).
    #[test]
    fn act_uses_arithmetic_right_shift() {
        // rCb = -3 → (-3 >> 1) = -2 (floor), not -1.
        let mut r_y = vec![0];
        let mut r_cb = vec![-3];
        let mut r_cr = vec![0];
        act_residual_modification(1, 1, &mut r_y, &mut r_cb, &mut r_cr, 10).unwrap();
        // tmp = 0 - (-3 >> 1) = 0 - (-2) = 2; rY = 2 + (-3) = -1;
        // rCb = 2 - (0 >> 1) = 2; rCr = 0 + 2 = 2.
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (-1, 2, 2));
    }

    #[test]
    fn act_rejects_mismatched_plane_lengths() {
        let mut r_y = vec![0; 16];
        let mut r_cb = vec![0; 16];
        let mut r_cr = vec![0; 8]; // wrong
        assert!(act_residual_modification(4, 4, &mut r_y, &mut r_cb, &mut r_cr, 10).is_err());
    }

    // ---- §8.7.2 scaling and transformation process ----

    #[test]
    fn tu_c_res_mode_from_raw_round_trip() {
        for v in 0u8..=3 {
            assert_eq!(TuCResMode::from_raw(v).unwrap().raw(), v);
        }
        assert!(TuCResMode::from_raw(4).is_err());
    }

    #[test]
    fn coded_c_idx_matches_spec_table() {
        // cIdx == 0 → always self regardless of mode.
        for m in [
            TuCResMode::None,
            TuCResMode::CbCoded,
            TuCResMode::CbCrCoded,
            TuCResMode::CrCoded,
        ] {
            assert_eq!(derive_coded_c_idx(0, m), 0);
        }
        // TuCResMode == 0 → self.
        assert_eq!(derive_coded_c_idx(1, TuCResMode::None), 1);
        assert_eq!(derive_coded_c_idx(2, TuCResMode::None), 2);
        // Modes 1 / 2 → Cb is coded.
        assert_eq!(derive_coded_c_idx(1, TuCResMode::CbCoded), 1);
        assert_eq!(derive_coded_c_idx(2, TuCResMode::CbCoded), 1);
        assert_eq!(derive_coded_c_idx(1, TuCResMode::CbCrCoded), 1);
        assert_eq!(derive_coded_c_idx(2, TuCResMode::CbCrCoded), 1);
        // Mode 3 → Cr is coded.
        assert_eq!(derive_coded_c_idx(1, TuCResMode::CrCoded), 2);
        assert_eq!(derive_coded_c_idx(2, TuCResMode::CrCoded), 2);
    }

    #[test]
    fn joint_pair_matches_individual_chroma_transforms() {
        let d: Vec<_> = (-8..8).map(|i| i * 217).collect();
        for mode in [
            TuCResMode::CbCoded,
            TuCResMode::CbCrCoded,
            TuCResMode::CrCoded,
        ] {
            for negate in [false, true] {
                for coded in [
                    CodedTransform::Skip,
                    CodedTransform::Transform {
                        non_zero_w: 4,
                        non_zero_h: 4,
                        tr_type_hor: TrType::DctII,
                        tr_type_ver: TrType::DctII,
                    },
                ] {
                    let transform = |idx| {
                        scaling_and_transformation(idx, mode, negate, 4, 4, &d, coded, 10, 15)
                            .unwrap()
                    };
                    let result = joint_chroma(transform(derive_coded_c_idx(1, mode)), mode, negate);
                    assert_eq!(result, (transform(1), transform(2)));
                }
            }
        }
    }

    #[test]
    fn scaling_xfm_transform_skip_passthrough_eq_1129_1130() {
        // cIdx == codedCIdx with transform-skip: res == d, resSamples == res.
        let d = vec![1, -2, 3, -4];
        let out = scaling_and_transformation(
            0,
            TuCResMode::None,
            false,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        assert_eq!(out, d);
    }

    #[test]
    fn scaling_xfm_derived_cr_is_halved_eq_1132() {
        // Mode 1 (Cb coded). Request Cr (cIdx 2 != codedCIdx 1).
        // resSamples = (cSign * res) >> 1, cSign = +1 (flag false).
        let d = vec![10, -7, 4, -5];
        let cr = scaling_and_transformation(
            2,
            TuCResMode::CbCoded,
            false,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        // (1 * res) >> 1 (arithmetic).
        let expect: Vec<i32> = d.iter().map(|&r| r >> 1).collect();
        assert_eq!(cr, expect);
        // The coded component (Cb) returns res directly (eq. 1130).
        let cb = scaling_and_transformation(
            1,
            TuCResMode::CbCoded,
            false,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        assert_eq!(cb, d);
    }

    #[test]
    fn scaling_xfm_shared_residual_csign_eq_1131() {
        // Mode 2 (CbCrCoded). Cb coded; Cr derived with cSign, no shift.
        // ph_joint_cbcr_sign_flag = true → cSign = -1.
        let d = vec![6, -3, 8, -1];
        let cr = scaling_and_transformation(
            2,
            TuCResMode::CbCrCoded,
            true,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        let expect: Vec<i32> = d.iter().map(|&r| -r).collect();
        assert_eq!(cr, expect);
        // Cb (the coded component) is unmodified res (eq. 1130).
        let cb = scaling_and_transformation(
            1,
            TuCResMode::CbCrCoded,
            true,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        assert_eq!(cb, d);
    }

    #[test]
    fn scaling_xfm_mode3_cr_coded_cb_derived() {
        // Mode 3 (CrCoded). Cr coded; request Cb → (cSign*res)>>1.
        let d = vec![9, -8, 5, -3];
        let cb = scaling_and_transformation(
            1,
            TuCResMode::CrCoded,
            false,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        let expect: Vec<i32> = d.iter().map(|&r| r >> 1).collect();
        assert_eq!(cb, expect);
        // Cr is the coded component.
        let cr = scaling_and_transformation(
            2,
            TuCResMode::CrCoded,
            false,
            2,
            2,
            &d,
            CodedTransform::Skip,
            10,
            15,
        )
        .unwrap();
        assert_eq!(cr, d);
    }

    #[test]
    fn scaling_xfm_transform_path_matches_inverse_transform_2d() {
        // cIdx == codedCIdx, transform path: must equal a direct
        // inverse_transform_2d call (eq. 1130 passthrough of step 2).
        let d = vec![64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let direct =
            inverse_transform_2d(4, 4, 4, 4, TrType::DctII, TrType::DctII, &d, 8, 15).unwrap();
        let via = scaling_and_transformation(
            0,
            TuCResMode::None,
            false,
            4,
            4,
            &d,
            CodedTransform::Transform {
                non_zero_w: 4,
                non_zero_h: 4,
                tr_type_hor: TrType::DctII,
                tr_type_ver: TrType::DctII,
            },
            8,
            15,
        )
        .unwrap();
        assert_eq!(via, direct);
    }

    #[test]
    fn scaling_xfm_derived_chroma_uses_transform_path() {
        // Mode 1, request Cr, transform path: resSamples = transform(d) >> 1.
        let d = vec![128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let res =
            inverse_transform_2d(4, 4, 4, 4, TrType::DctII, TrType::DctII, &d, 8, 15).unwrap();
        let expect: Vec<i32> = res.iter().map(|&r| r >> 1).collect();
        let cr = scaling_and_transformation(
            2,
            TuCResMode::CbCoded,
            false,
            4,
            4,
            &d,
            CodedTransform::Transform {
                non_zero_w: 4,
                non_zero_h: 4,
                tr_type_hor: TrType::DctII,
                tr_type_ver: TrType::DctII,
            },
            8,
            15,
        )
        .unwrap();
        assert_eq!(cr, expect);
    }

    #[test]
    fn scaling_xfm_rejects_bad_length() {
        let d = vec![0; 8];
        assert!(
            scaling_and_transformation(
                0,
                TuCResMode::None,
                false,
                4,
                4,
                &d,
                CodedTransform::Skip,
                8,
                15,
            )
            .is_err()
        );
    }

    #[test]
    fn intra_luma_implicit_mts_substitutes_dst_vii_for_small_tbs() {
        // sps_mts_enabled && !explicit_intra && lfnst==0 && !MIP =>
        // implicit MTS: DST-VII for 4..16, DCT-II otherwise (eqs.
        // 1167 / 1168).
        let t = |w, h| intra_luma_tr_types(true, false, 0, 0, false, w, h);
        assert_eq!(t(4, 4), (TrType::DstVII, TrType::DstVII));
        assert_eq!(t(16, 16), (TrType::DstVII, TrType::DstVII));
        assert_eq!(t(8, 32), (TrType::DstVII, TrType::DctII));
        assert_eq!(t(32, 32), (TrType::DctII, TrType::DctII));
    }

    #[test]
    fn intra_luma_implicit_mts_disabled_without_master_flag() {
        // sps_mts_enabled == 0 -> implicitMtsEnabled == 0; the Table 39
        // mts_idx==0 row (DCT-II/DCT-II) applies.
        let t = intra_luma_tr_types(false, false, 0, 0, false, 4, 4);
        assert_eq!(t, (TrType::DctII, TrType::DctII));
    }

    #[test]
    fn intra_luma_mip_or_lfnst_blocks_implicit_mts() {
        // MIP -> implicitMtsEnabled == 0 -> Table 39 mts_idx==0.
        assert_eq!(
            intra_luma_tr_types(true, false, 0, 0, /*mip=*/ true, 4, 4),
            (TrType::DctII, TrType::DctII)
        );
        // lfnst_idx != 0 -> implicitMtsEnabled == 0 -> DCT-II/DCT-II.
        assert_eq!(
            intra_luma_tr_types(true, false, 0, /*lfnst=*/ 1, false, 4, 4),
            (TrType::DctII, TrType::DctII)
        );
    }

    #[test]
    fn intra_luma_explicit_mts_uses_table_39() {
        // explicit_mts_intra == 1 -> implicitMtsEnabled == 0 -> Table 39
        // keyed on mts_idx (DCT-II=0, DST-VII=1, DCT-VIII=2).
        let t = |idx| intra_luma_tr_types(true, true, idx, 0, false, 8, 8);
        assert_eq!(t(0), (TrType::DctII, TrType::DctII));
        assert_eq!(t(1), (TrType::DstVII, TrType::DstVII));
        assert_eq!(t(2), (TrType::DctVIII, TrType::DstVII));
        assert_eq!(t(3), (TrType::DstVII, TrType::DctVIII));
        assert_eq!(t(4), (TrType::DctVIII, TrType::DctVIII));
    }

    /// The printed 32-point DST-VII sub-tables (eqs. 1189 + 1191) are
    /// two blocks of ONE kernel: every printed entry `[ r ][ c ]`
    /// carries the kernel value for the folded index product
    /// `(2r + 1)·(c + 1) mod 130` (columns 16..31 continue at
    /// `c + 17`), and the 512 printed entries agree on a single
    /// 33-entry value table covering every index 0..32. This pins the
    /// two blocks as the halves eq. 1188 / eq. 1190 declare — split
    /// along the SECOND printed axis — so the only reading that fills
    /// the declared `m = 0..31` range is the transposed one the
    /// module-level erratum note describes.
    #[test]
    fn dst_vii_32_printed_blocks_are_one_kernel() {
        // Fold a kernel index product into (sign, canonical index).
        let fold = |p: i64| -> (i64, usize) {
            let p = p.rem_euclid(130);
            let (s, p) = if p > 65 { (-1, 130 - p) } else { (1, p) };
            (s, p.min(65 - p) as usize)
        };
        let mut lut = [None::<i64>; 33];
        for r in 0..16i64 {
            for c in 0..32i64 {
                let printed = if c < 16 {
                    DST_VII_32_COL_0_15[r as usize][c as usize]
                } else {
                    DST_VII_32_COL_16_31[r as usize][(c - 16) as usize]
                } as i64;
                let (s, i) = fold((2 * r + 1) * (c + 1));
                let v = s * printed;
                assert_eq!(*lut[i].get_or_insert(v), v, "value table at {i}");
            }
        }
        assert!(lut.iter().all(|v| v.is_some()), "kernel value table gap");
    }

    /// DCT-VIII twin (folded index product `(2r + 1)·(2c + 1) mod
    /// 260`, eqs. 1196 + 1198). The symmetric kernel additionally
    /// makes the eq. 1198 block's transposed read equal its printed
    /// high-frequency read — asserted so the DST-VII/DCT-VIII
    /// asymmetry stays documented.
    #[test]
    fn dct_viii_32_printed_blocks_are_one_kernel() {
        let fold = |p: i64| -> (i64, usize) {
            let p = p.rem_euclid(260);
            let p = if p > 130 { 260 - p } else { p };
            if p > 65 {
                (-1, (130 - p) as usize)
            } else {
                (1, p as usize)
            }
        };
        let mut lut = [None::<i64>; 66];
        for r in 0..16i64 {
            for c in 0..32i64 {
                let printed = if c < 16 {
                    DCT_VIII_32_COL_0_15[r as usize][c as usize]
                } else {
                    DCT_VIII_32_COL_16_31[r as usize][(c - 16) as usize]
                } as i64;
                let (s, i) = fold((2 * r + 1) * (2 * c + 1));
                let v = s * printed;
                assert_eq!(*lut[i].get_or_insert(v), v, "value table at {i}");
            }
        }
        // Symmetry: printed[r][c] of the eq. 1198 block equals the
        // kernel at the swapped indices, i.e. the transposed read
        // coincides with the high-frequency-rows read.
        for r in 0..16 {
            for c in 0..16 {
                let (s, i) = fold((2 * (c as i64 + 16) + 1) * (2 * r as i64 + 1));
                assert_eq!(
                    s * lut[i].unwrap(),
                    DCT_VIII_32_COL_16_31[r][c] as i64,
                    "symmetry {r},{c}"
                );
            }
        }
    }

    /// The 16 inverse basis vectors of each 32-point MTS kernel under
    /// the transposed (erratum-corrected) reading — basis j sampled as
    /// `printed[ j ][ i ]` over Col0to15 ∥ Col16to31 — are
    /// near-orthonormal (tuned-integer kernels: norms within ~1%,
    /// cross-correlations below ~0.3% of the norm). The literal
    /// untransposed reading assembles length-32 spatial slices of only
    /// 16 frequencies and fails this by two orders of magnitude.
    #[test]
    fn mts_32_point_matrices_near_orthogonal() {
        for (lo, hi) in [
            (&DST_VII_32_COL_0_15, &DST_VII_32_COL_16_31),
            (&DCT_VIII_32_COL_0_15, &DCT_VIII_32_COL_16_31),
        ] {
            let basis = |j: usize| -> Vec<i64> {
                (0..32)
                    .map(|i| (if i < 16 { lo[j][i] } else { hi[j][i - 16] }) as i64)
                    .collect()
            };
            for a in 0..16 {
                let ba = basis(a);
                let norm: i64 = ba.iter().map(|v| v * v).sum();
                assert!((130_000 - norm).abs() < 1_500, "basis {a} norm {norm}");
                for b in a + 1..16 {
                    let bb = basis(b);
                    let dot: i64 = ba.iter().zip(&bb).map(|(x, y)| x * y).sum();
                    assert!(dot.abs() < 400, "bases {a},{b} dot {dot}");
                }
            }
        }
    }
}
