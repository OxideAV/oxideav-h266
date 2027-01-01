//! Reference picture resampling for temporal and inter-layer motion compensation.
//! Keep scaling on the slice, so two pictures sharing a DPB entry can
//! read it at different scales without changing the reference picture.

use super::{CHROMA_FILTER, MotionVector, PictureBuffer, PicturePlane, luma_filter_row};
use crate::affine::{AffineCpmvs, AffineLumaFilterSet, derive_subblock_mvs};
use oxideav_core::{Error, Result};
use std::sync::Arc;

const ONE: i64 = 1 << 14;

const fn mirror<const W: usize, const M: usize, const N: usize>(
    first: [[i32; W]; M],
) -> [[i32; W]; N] {
    assert!(N == 2 * (M - 1));
    let mut rows = [[0; W]; N];
    let mut p = 0;
    while p < N {
        let mut i = 0;
        while i < W {
            rows[p][i] = if p < M {
                first[p][i]
            } else {
                first[N - p][W - 1 - i]
            };
            i += 1;
        }
        p += 1;
    }
    rows
}

// Table 28. Phases after the midpoint use reversed taps.
const LUMA_3_2: [[i32; 8]; 16] = mirror([
    [-1, -5, 17, 42, 17, -5, -1, 0],
    [0, -5, 15, 41, 19, -5, -1, 0],
    [0, -5, 13, 40, 21, -4, -1, 0],
    [0, -5, 11, 39, 24, -4, -2, 1],
    [0, -5, 9, 38, 26, -3, -2, 1],
    [0, -5, 7, 38, 28, -2, -3, 1],
    [1, -5, 5, 36, 30, -1, -3, 1],
    [1, -4, 3, 35, 32, 0, -4, 1],
    [1, -4, 2, 33, 33, 2, -4, 1],
]);
// Table 29. Phases after the midpoint use reversed taps.
const LUMA_2: [[i32; 8]; 16] = mirror([
    [-4, 2, 20, 28, 20, 2, -4, 0],
    [-4, 0, 19, 29, 21, 5, -4, -2],
    [-4, -1, 18, 29, 22, 6, -4, -2],
    [-4, -1, 16, 29, 23, 7, -4, -2],
    [-4, -1, 16, 28, 24, 7, -4, -2],
    [-4, -1, 14, 28, 25, 8, -4, -2],
    [-3, -3, 14, 27, 26, 9, -3, -3],
    [-3, -1, 12, 28, 25, 10, -4, -3],
    [-3, -3, 11, 27, 27, 11, -3, -3],
]);
// Table 34. Phases after the midpoint use reversed taps.
const CHROMA_3_2: [[i32; 4]; 32] = mirror([
    [12, 40, 12, 0],
    [11, 40, 13, 0],
    [10, 40, 15, -1],
    [9, 40, 16, -1],
    [8, 40, 17, -1],
    [8, 39, 18, -1],
    [7, 39, 19, -1],
    [6, 38, 21, -1],
    [5, 38, 22, -1],
    [4, 38, 23, -1],
    [4, 37, 24, -1],
    [3, 36, 25, 0],
    [3, 35, 26, 0],
    [2, 34, 28, 0],
    [2, 33, 29, 0],
    [1, 33, 30, 0],
    [1, 31, 31, 1],
]);
// Table 35. Phases after the midpoint use reversed taps.
const CHROMA_2: [[i32; 4]; 32] = mirror([
    [17, 30, 17, 0],
    [17, 30, 18, -1],
    [16, 30, 18, 0],
    [16, 30, 18, 0],
    [15, 30, 18, 1],
    [14, 30, 18, 2],
    [13, 29, 19, 3],
    [13, 29, 19, 3],
    [12, 29, 20, 3],
    [11, 28, 21, 4],
    [10, 28, 22, 4],
    [10, 27, 22, 5],
    [9, 27, 23, 5],
    [9, 26, 24, 5],
    [8, 26, 24, 6],
    [7, 26, 25, 6],
    [7, 25, 25, 7],
]);

#[derive(Clone, Copy, Debug)]
struct Axis {
    ratio: i64,
    current: i64,
    reference: i64,
    sub: i64,
    collocated: bool,
}

impl Axis {
    // Window offsets are in chroma units, including for luma prediction.
    fn new(
        curr: [i64; 6],
        reference: [i64; 6],
        dir: usize,
        sub: i64,
        collocated: bool,
    ) -> Result<Self> {
        let left = 2 + dir * 2;
        let span = |g: [i64; 6]| g[dir] - sub * (g[left] + g[left + 1]);
        let (a, b) = (span(curr), span(reference));
        if a <= 0 || b <= 0 || b > 2 * a || a > 8 * b {
            return Err(Error::invalid(
                "h266 RPR: invalid scaling window dimensions",
            ));
        }
        Ok(Self {
            ratio: ((b << 14) + (a >> 1)) / a,
            current: curr[left],
            reference: reference[left],
            sub,
            collocated,
        })
    }

    // H.266 8.5.6.3.1. The origin is rounded with sign symmetry once per
    // (sub)block. The separately rounded step is in 1/1024 samples.
    fn positions(self, start: u32, mv: i32, chroma: bool) -> (i64, i64) {
        let factor = if chroma { 1 } else { self.sub };
        let bits = if chroma { 5 } else { 4 };
        let adjustment = if chroma && !self.collocated {
            8 * (self.ratio - ONE)
        } else {
            0
        };
        let raw = (((i64::from(start) - factor * self.current) << bits) + i64::from(mv))
            * self.ratio
            + adjustment;
        let origin = raw.signum() * ((raw.abs() + (1 << (bits + 3))) >> (bits + 4));
        (
            origin + ((factor * self.reference) << 10) + (1 << (9 - bits)),
            (self.ratio + 8) >> 4,
        )
    }

    fn family(self) -> usize {
        if self.ratio > 28672 {
            2
        } else if self.ratio > 20480 {
            1
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Scale([Axis; 2]);

#[derive(Default, Debug)]
pub(crate) struct Sampling(Vec<(Arc<PictureBuffer>, Scale)>);

#[derive(Clone, Copy)]
enum Filter {
    Luma(bool),
    Affine,
    Chroma,
}

#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
    sampling: &'a Sampling,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    filter: Filter,
}

impl Sampling {
    pub(crate) fn add(
        &mut self,
        frame: &Arc<PictureBuffer>,
        curr: [i64; 6],
        reference: [i64; 6],
        sps: &crate::sps::SeqParameterSet,
    ) -> Result<()> {
        if curr == reference || self.0.iter().any(|(f, _)| Arc::ptr_eq(frame, f)) {
            return Ok(());
        }
        if !sps.sps_ref_pic_resampling_enabled_flag {
            return Err(Error::invalid(
                "h266 RPR: resolution changed without SPS resampling support",
            ));
        }
        let flags = &sps.tool_flags;
        let (sw, sh) = crate::reconstruct::chroma_subsampling(sps.sps_chroma_format_idc as u32);
        // Both flags are inferred true outside 4:2:0.
        let inferred = sps.sps_chroma_format_idc != 1;
        let x = Axis::new(
            curr,
            reference,
            0,
            sw as i64,
            inferred || flags.chroma_horizontal_collocated_flag,
        )?;
        let y = Axis::new(
            curr,
            reference,
            1,
            sh as i64,
            inferred || flags.chroma_vertical_collocated_flag,
        )?;
        self.0.push((frame.clone(), Scale([x, y])));
        Ok(())
    }

    pub(crate) fn scaled(&self, frame: &Arc<PictureBuffer>) -> bool {
        self.0.iter().any(|(f, _)| Arc::ptr_eq(f, frame))
    }

    fn scale(&self, plane: &PicturePlane) -> Option<Scale> {
        self.0.iter().find_map(|(f, s)| {
            (std::ptr::eq(&f.luma, plane)
                || std::ptr::eq(&f.cb, plane)
                || std::ptr::eq(&f.cr, plane))
            .then_some(*s)
        })
    }

    pub(crate) fn luma(&self, x: u32, y: u32, w: u32, h: u32, hpel: bool) -> Block<'_> {
        Block {
            sampling: self,
            x,
            y,
            w,
            h,
            filter: Filter::Luma(hpel),
        }
    }
    pub(crate) fn chroma(&self, x: u32, y: u32, w: u32, h: u32) -> Block<'_> {
        Block {
            sampling: self,
            x,
            y,
            w,
            h,
            filter: Filter::Chroma,
        }
    }
}

impl Block<'_> {
    pub(crate) fn hp(self, src: &PicturePlane, mv: MotionVector) -> Result<Vec<i32>> {
        if let Some(scale) = self.sampling.scale(src) {
            return self.resample(src, mv, scale);
        }
        match self.filter {
            Filter::Chroma => super::predict_chroma_block_high_precision(
                self.x,
                self.y,
                self.w,
                self.h,
                src,
                mv,
                src.bit_depth,
            ),
            Filter::Luma(hpel) => super::predict_luma_block_high_precision_hpel(
                self.x,
                self.y,
                self.w,
                self.h,
                src,
                mv,
                src.bit_depth,
                hpel,
            ),
            Filter::Affine => unreachable!(),
        }
    }

    pub(crate) fn uni(
        self,
        dst: &mut PicturePlane,
        src: &PicturePlane,
        mv: MotionVector,
    ) -> Result<()> {
        if let Some(scale) = self.sampling.scale(src) {
            return self.write(dst, &self.resample(src, mv, scale)?);
        }
        match self.filter {
            Filter::Chroma => {
                super::predict_chroma_block(dst, self.x, self.y, self.w, self.h, src, mv)
            }
            Filter::Luma(hpel) => {
                super::predict_luma_block_hpel(dst, self.x, self.y, self.w, self.h, src, mv, hpel)
            }
            Filter::Affine => unreachable!(),
        }
    }

    pub(crate) fn bi(
        self,
        dst: &mut PicturePlane,
        a: &PicturePlane,
        mv_a: MotionVector,
        b: &PicturePlane,
        mv_b: MotionVector,
        bcw: u8,
    ) -> Result<()> {
        if bcw as usize >= super::BCW_W_LUT.len() {
            return Err(Error::invalid(
                "h266 MC: invalid bi-prediction weight index",
            ));
        }
        self.check_destination(dst)?;
        let l0 = self.hp(a, mv_a)?;
        let l1 = self.hp(b, mv_b)?;
        super::blend_bi_hp_into(
            dst,
            self.x,
            self.y,
            self.w,
            self.h,
            &l0,
            &l1,
            bcw,
            dst.bit_depth,
        );
        Ok(())
    }

    pub(crate) fn affine_hp(
        self,
        src: &PicturePlane,
        cp: &AffineCpmvs,
        bipred: bool,
        prof_disabled: bool,
    ) -> Result<Vec<i32>> {
        let Some(scale) = self.sampling.scale(src) else {
            return crate::affine::predict_luma_block_affine_prof_hp(
                self.x,
                self.y,
                self.w,
                self.h,
                src,
                cp,
                AffineLumaFilterSet::Set0,
                bipred,
                prof_disabled,
                false,
            );
        };
        // A scaled reference disables PROF on this list only. The
        // subblock origins restart the fixed-point interpolation step.
        let grid = derive_subblock_mvs(self.w, self.h, cp, bipred)?;
        let (w, h) = (self.w / grid.num_sb_x, self.h / grid.num_sb_y);
        let mut out = vec![0; (self.w * self.h) as usize];
        for gy in 0..grid.num_sb_y {
            for gx in 0..grid.num_sb_x {
                let block = Block {
                    x: self.x + gx * w,
                    y: self.y + gy * h,
                    w,
                    h,
                    filter: if w == 4 && h == 4 {
                        Filter::Affine
                    } else {
                        Filter::Luma(false)
                    },
                    ..self
                };
                let hp = block.resample(src, grid.mv_at(gx, gy), scale)?;
                for (row, samples) in hp.chunks_exact(w as usize).enumerate() {
                    let i = (gy * h * self.w + gx * w) as usize + row * self.w as usize;
                    out[i..i + w as usize].copy_from_slice(samples);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn affine_uni(
        self,
        dst: &mut PicturePlane,
        src: &PicturePlane,
        cp: &AffineCpmvs,
        bipred: bool,
        prof_disabled: bool,
    ) -> Result<()> {
        if self.sampling.scale(src).is_some() {
            self.write(dst, &self.affine_hp(src, cp, bipred, prof_disabled)?)
        } else {
            crate::affine::predict_luma_block_affine_prof(
                dst,
                self.x,
                self.y,
                self.w,
                self.h,
                src,
                cp,
                AffineLumaFilterSet::Set0,
                bipred,
                prof_disabled,
                false,
            )
        }
    }

    fn check_destination(self, dst: &PicturePlane) -> Result<()> {
        if self.x as usize + self.w as usize > dst.width
            || self.y as usize + self.h as usize > dst.height
        {
            return Err(Error::invalid("h266 MC: prediction exceeds destination"));
        }
        Ok(())
    }

    fn write(self, dst: &mut PicturePlane, hp: &[i32]) -> Result<()> {
        self.check_destination(dst)?;
        let shift = (14 - dst.bit_depth as i32).max(2);
        let max = (1 << dst.bit_depth) - 1;
        for (y, row) in hp.chunks_exact(self.w as usize).enumerate() {
            let start = (self.y as usize + y) * dst.stride + self.x as usize;
            for (d, &v) in dst.samples[start..].iter_mut().zip(row) {
                *d = ((v + (1 << (shift - 1))) >> shift).clamp(0, max) as u16;
            }
        }
        Ok(())
    }

    fn resample(self, src: &PicturePlane, mv: MotionVector, scale: Scale) -> Result<Vec<i32>> {
        if self.w == 0
            || self.h == 0
            || src.width == 0
            || src.height == 0
            || !(8..=16).contains(&src.bit_depth)
        {
            return Err(Error::invalid(
                "h266 RPR: missing or unsupported reference plane",
            ));
        }
        Ok(match self.filter {
            Filter::Chroma => {
                let [x, y] = scale.0;
                let mv = MotionVector {
                    x: (mv.x * 2) / x.sub as i32,
                    y: (mv.y * 2) / y.sub as i32,
                };
                self.filter::<4>(src, mv, scale, true, |axis, p| match axis.family() {
                    0 => &CHROMA_FILTER[p],
                    1 => &CHROMA_3_2[p],
                    _ => &CHROMA_2[p],
                })
            }
            Filter::Affine => self.filter::<8>(src, mv, scale, false, |axis, p| {
                let set = match axis.family() {
                    0 => AffineLumaFilterSet::Set0,
                    1 => AffineLumaFilterSet::Set1,
                    _ => AffineLumaFilterSet::Set2,
                };
                &set.table()[p]
            }),
            Filter::Luma(hpel) => {
                self.filter::<8>(src, mv, scale, false, |axis, p| match axis.family() {
                    0 => luma_filter_row(p, hpel && axis.ratio == ONE),
                    1 => &LUMA_3_2[p],
                    _ => &LUMA_2[p],
                })
            }
        })
    }

    // Use a horizontal row cache with a sliding vertical window. This
    // also covers exact integer positions, where a downsampling filter
    // still needs all its taps. Clamp at the reference picture edges.
    fn filter<const N: usize>(
        self,
        src: &PicturePlane,
        mv: MotionVector,
        Scale([ax, ay]): Scale,
        chroma: bool,
        coeff: impl Fn(Axis, usize) -> &'static [i32; N],
    ) -> Vec<i32> {
        let bits = if chroma { 5 } else { 4 };
        let coords = |axis: Axis, start, delta, count: u32| {
            let (origin, step) = axis.positions(start, delta, chroma);
            (0..count).map(move |i| {
                let pos = (origin + i64::from(i) * step) >> (10 - bits);
                (
                    (pos >> bits) - (N as i64 / 2 - 1),
                    (pos & ((1 << bits) - 1)) as usize,
                )
            })
        };
        let cols: Vec<_> = coords(ax, self.x, mv.x, self.w)
            .map(|(x, p)| {
                let indices: [usize; N] =
                    std::array::from_fn(|k| (x + k as i64).clamp(0, src.width as i64 - 1) as usize);
                (indices, coeff(ax, p))
            })
            .collect();
        let w = self.w as usize;
        let shift = (src.bit_depth - 8).min(4);
        let mut rows = vec![0; N * w];
        let mut tags = [usize::MAX; N];
        let mut hp = vec![0; w * self.h as usize];
        for ((y, p), out) in coords(ay, self.y, mv.y, self.h).zip(hp.chunks_exact_mut(w)) {
            for (k, &cy) in coeff(ay, p).iter().enumerate() {
                if cy == 0 {
                    continue;
                }
                let sy = (y + k as i64).clamp(0, src.height as i64 - 1) as usize;
                let slot = sy % N;
                let row = &mut rows[slot * w..][..w];
                if tags[slot] != sy {
                    let input = &src.samples[sy * src.stride..][..src.width];
                    for (dest, (indices, cx)) in row.iter_mut().zip(&cols) {
                        let mut sum = 0;
                        for tap in 0..N {
                            sum += input[indices[tap]] as i32 * cx[tap];
                        }
                        *dest = sum >> shift;
                    }
                    tags[slot] = sy;
                }
                for (v, &s) in out.iter_mut().zip(row.iter()) {
                    *v += s * cy;
                }
            }
            for v in out {
                *v >>= 6;
            }
        }
        hp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(ratio: i64) -> Axis {
        Axis {
            ratio,
            current: 0,
            reference: 0,
            sub: 2,
            collocated: true,
        }
    }

    #[test]
    fn scaling_windows_define_the_ratio_and_both_extremes() {
        let current = [128, 48, 2, 2, 0, 0];
        let scale = |size| Axis::new(current, [size, 48, 0, 0, 0, 0], 0, 2, true);
        assert_eq!(scale(15).unwrap().ratio, ONE / 8);
        assert_eq!(scale(240).unwrap().ratio, 2 * ONE);
        assert!(scale(14).is_err());
        assert!(scale(241).is_err());
        assert!(scale(0).is_err());
        let aligned = scale(120).unwrap();
        assert_eq!(aligned.positions(4, 0, false), (32, 1024));
        assert_eq!(aligned.positions(2, 0, true), (16, 1024));
        assert_eq!(aligned.positions(4, -1, false), (-32, 1024));
        let centred = Axis {
            collocated: false,
            ..axis(2 * ONE)
        };
        assert_eq!(centred.positions(0, 0, true), (272, 2048));
    }

    #[test]
    fn high_precision_filters_preserve_constants_at_clamped_edges() {
        let sampling = Sampling::default();
        let mv = MotionVector { x: -241, y: 27 };
        for depth in [8, 10, 12, 16] {
            let src = PicturePlane::filled_bd(8, 8, 123, depth);
            let expected = 123 << (14i32 - depth as i32).max(2);
            for ratio in [ONE / 8, ONE / 2, ONE, 20480, 20481, 28672, 28673, 2 * ONE] {
                let scale = Scale([axis(ratio), axis(2 * ONE)]);
                for filter in [Filter::Luma(true), Filter::Affine, Filter::Chroma] {
                    let block = Block {
                        sampling: &sampling,
                        x: 0,
                        y: 3,
                        w: 8,
                        h: 8,
                        filter,
                    };
                    assert_eq!(block.resample(&src, mv, scale).unwrap(), vec![expected; 64]);
                }
            }
        }
    }

    #[test]
    fn downsampling_filters_integer_positions_before_rounding() {
        let mut frame = PictureBuffer::yuv420_filled_bd(16, 16, 0, 10);
        frame.luma.samples[4 * 16 + 4] = 256;
        let frame = Arc::new(frame);
        let zero = MotionVector { x: 0, y: 0 };
        let sampling = Sampling(vec![(frame.clone(), Scale([axis(2 * ONE), axis(ONE)]))]);
        let block = sampling.luma(2, 4, 1, 1, false);
        let mut dst = PicturePlane::filled_bd(8, 16, 0, 10);
        block.uni(&mut dst, &frame.luma, zero).unwrap();
        assert_eq!(dst.samples[4 * 8 + 2], 4 * LUMA_2[0][3] as u16);
        let same_size = PicturePlane::filled_bd(8, 16, 80, 10);
        block
            .bi(&mut dst, &frame.luma, zero, &same_size, zero, 0)
            .unwrap();
        assert_eq!(dst.samples[4 * 8 + 2], 40 + 2 * LUMA_2[0][3] as u16);
        assert!(
            sampling
                .luma(8, 4, 1, 1, false)
                .uni(&mut dst, &frame.luma, zero)
                .is_err()
        );
    }
}
