//! Single-tree 4:4:4 adaptive colour transform (§8.7.4.6).
//! The signed residuals must be converted together, before adding
//! predictions or clipping any one component to the sample range.

use super::*;
use crate::transform::{TuCResMode, act_residual_modification};

struct ActTu<'a> {
    w: usize,
    h: usize,
    levels: [&'a [i32]; 3],
    skip: [bool; 3],
    joint: TuCResMode,
}

impl<'a> ActTu<'a> {
    fn single(info: &LeafCuInfo, residual: &'a LeafCuResidual, w: u32, h: u32) -> Result<Self> {
        Ok(Self {
            w: w as usize,
            h: h as usize,
            levels: [
                &residual.luma_levels,
                &residual.cb_levels,
                &residual.cr_levels,
            ],
            skip: [
                info.transform_skip_luma,
                info.transform_skip_cb,
                info.transform_skip_cr,
            ],
            joint: TuCResMode::from_raw(info.tu_c_res_mode)?,
        })
    }
}

impl CtuWalker<'_, '_> {
    /// §8.7.3 uses the joint QP table only for mode 2. The other
    /// two joint modes use the QP of their coded component.
    fn act_chroma_qp(&self, info: &LeafCuInfo, c: u32, joint: TuCResMode) -> i32 {
        let qp_y = self.cabac.slice_qp_y.0 + info.cu_qp_delta_val;
        let (table, offset) = if joint == TuCResMode::CbCrCoded {
            let cu_offset = if info.cu_chroma_qp_offset_flag {
                self.pps
                    .pps_joint_cbcr_qp_offset_list
                    .get(info.cu_chroma_qp_offset_idx as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            (
                2,
                self.pps.pps_joint_cbcr_qp_offset_value
                    + self.sh.sh_joint_cbcr_qp_offset
                    + cu_offset,
            )
        } else {
            let cu_offset = cu_chroma_qp_offset(
                c,
                info.cu_chroma_qp_offset_flag,
                info.cu_chroma_qp_offset_idx,
                &self.pps.pps_cb_qp_offset_list,
                &self.pps.pps_cr_qp_offset_list,
            );
            (
                c as usize - 1,
                chroma_qp_offset_sum(
                    c,
                    self.pps.pps_cb_qp_offset,
                    self.pps.pps_cr_qp_offset,
                    self.sh.sh_cb_qp_offset,
                    self.sh.sh_cr_qp_offset,
                    cu_offset,
                ),
            )
        };
        chroma_qp_mapped(self.sps, table, qp_y, offset)
    }

    /// Intra luma comes from the ordinary LFNST / MTS / BDPCM path.
    /// All other coded ACT blocks use DCT-II, SBT or transform skip.
    fn act_plane(
        &self,
        info: &LeafCuInfo,
        tu: &ActTu<'_>,
        c: usize,
        bit_depth: u32,
    ) -> Result<Vec<i32>> {
        if tu.levels[c].is_empty() {
            return Ok(vec![0; tu.w * tu.h]);
        }
        let qp = if c == 0 {
            self.cabac.slice_qp_y.0 + info.cu_qp_delta_val
        } else {
            self.act_chroma_qp(info, c as u32, tu.joint)
        };
        let params = DequantParams {
            bit_depth,
            log2_transform_range: self.log2_transform_range(),
            n_tb_w: tu.w as u32,
            n_tb_h: tu.h as u32,
            qp: qp + 6 * self.sps.sps_bitdepth_minus8 as i32,
            qp_prime_ts_min: 4 + 6 * self.sps.tool_flags.min_qp_prime_ts as i32,
            dep_quant: self.sh.sh_dep_quant_used_flag,
            transform_skip: tu.skip[c],
            bdpcm: false,
            bdpcm_dir: false,
        };
        let pred_mode = if matches!(info.pred_mode, CuPredMode::Intra) {
            PredModeKind::Intra
        } else {
            PredModeKind::InterOrIbc
        };
        let d = self.dequantize_tb(tu.levels[c], &params, pred_mode, c as u32, false, true)?;
        if tu.skip[c] {
            return Ok(d);
        }
        let (hor, ver) = if c == 0
            && info.cu_sbt_flag
            && self.sps.tool_flags.mts_enabled_flag
            && tu.w.max(tu.h) <= 32
        {
            crate::transform::sbt_tr_types(info.cu_sbt_horizontal_flag, info.cu_sbt_pos_flag)
        } else {
            (TrType::DctII, TrType::DctII)
        };
        let extent = |n: usize, tr| n.min(if tr == TrType::DctII { 32 } else { 16 });
        inverse_transform_2d(
            tu.w,
            tu.h,
            extent(tu.w, hor),
            extent(tu.h, ver),
            hor,
            ver,
            &d,
            bit_depth,
            params.log2_transform_range,
        )
    }

    fn convert_act(
        &self,
        info: &LeafCuInfo,
        tu: &ActTu<'_>,
        y: &mut [i32],
        bit_depth: u32,
    ) -> Result<[Vec<i32>; 2]> {
        let (mut cb, mut cr) = match tu.joint {
            TuCResMode::None => (
                self.act_plane(info, tu, 1, bit_depth)?,
                self.act_plane(info, tu, 2, bit_depth)?,
            ),
            mode => {
                let cr_coded = mode == TuCResMode::CrCoded;
                let coded = self.act_plane(info, tu, if cr_coded { 2 } else { 1 }, bit_depth)?;
                let other = crate::transform::joint_partner(&coded, mode, self.ph_joint_cbcr_sign);
                if cr_coded {
                    (other, coded)
                } else {
                    (coded, other)
                }
            }
        };
        act_residual_modification(tu.w, tu.h, y, &mut cb, &mut cr, bit_depth)?;
        Ok([cb, cr])
    }

    pub(super) fn intra_act(
        &self,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        y: &mut [i32],
        bit_depth: u32,
    ) -> Result<[Vec<i32>; 2]> {
        let tu = ActTu::single(info, residual, info.cb_width, info.cb_height)?;
        self.convert_act(info, &tu, y, bit_depth)
    }

    pub(super) fn add_inter_act(
        &self,
        cu: &CtuCu,
        info: &LeafCuInfo,
        residual: &LeafCuResidual,
        bit_depth: u32,
        out: &mut PictureBuffer,
    ) -> Result<()> {
        let scale = self.lmcs_chroma_var_scale_for_cu(cu, out);
        let mut apply = |x: u32, y: u32, tu: ActTu<'_>| -> Result<()> {
            let mut luma = self.act_plane(info, &tu, 0, bit_depth)?;
            let [mut cb, mut cr] = self.convert_act(info, &tu, &mut luma, bit_depth)?;
            if let Some(vs) = scale
                && tu.w * tu.h > 4
            {
                lmcs_scale_chroma_residuals(&mut cb, vs, bit_depth);
                lmcs_scale_chroma_residuals(&mut cr, vs, bit_depth);
            }
            for (plane, samples) in [(&mut out.luma, luma), (&mut out.cb, cb), (&mut out.cr, cr)] {
                add_plane(
                    plane,
                    (cu.cu.x + x) as usize,
                    (cu.cu.y + y) as usize,
                    tu.w,
                    tu.h,
                    &samples,
                    bit_depth,
                )?;
            }
            Ok(())
        };
        if !residual.inter_tus.is_empty() {
            for t in &residual.inter_tus {
                apply(
                    t.x,
                    t.y,
                    ActTu {
                        w: t.w as usize,
                        h: t.h as usize,
                        levels: [&t.luma_levels, &t.cb_levels, &t.cr_levels],
                        skip: [
                            t.transform_skip_luma,
                            t.transform_skip_cb,
                            t.transform_skip_cr,
                        ],
                        joint: TuCResMode::from_raw(t.tu_c_res_mode)?,
                    },
                )?;
            }
            Ok(())
        } else if info.cu_sbt_flag {
            let g = crate::transform::sbt_geometry(
                cu.cu.w,
                cu.cu.h,
                info.cu_sbt_quad_flag,
                info.cu_sbt_horizontal_flag,
                info.cu_sbt_pos_flag,
            );
            apply(
                g.res_x,
                g.res_y,
                ActTu::single(info, residual, g.res_w, g.res_h)?,
            )
        } else {
            apply(0, 0, ActTu::single(info, residual, cu.cu.w, cu.cu.h)?)
        }
    }
}
