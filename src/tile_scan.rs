//! §6.5.1 CTB raster / tile scanning derivations.
//!
//! [`TileScan::derive`] computes, from a parsed SPS + PPS pair, the
//! §6.5.1 tile geometry and slice → CTB maps the slice-data walkers
//! and the §7.4.8 `NumEntryPoints` derivation consume:
//!
//! * `TileColBdVal[]` / `TileRowBdVal[]` (eqs. 16 / 17),
//! * `CtbToTileColBd[]` / `ctbToTileColIdx[]` and the row mirrors
//!   (eqs. 18 / 19),
//! * `CtbAddrInSlice[i][j]` + `NumCtusInSlice[i]` for rectangular
//!   slice layouts (`AddCtbsToSlice`, eq. 22) — the
//!   single-slice-per-subpic arms (with and without SPS subpicture
//!   info, eq. 20) and the explicit rectangular-slice arm (eq. 21,
//!   replayed from the per-slice geometry the PPS parser derived),
//! * the §7.4.8 eq. 141 `NumEntryPoints` count (tile transitions +
//!   the WPP per-CTU-row arm under
//!   `sps_entropy_coding_sync_enabled_flag`).
//!
//! For raster-scan slice layouts (`pps_rect_slice_flag == 0`) the CTB
//! list of a slice is a slice-header-time derivation —
//! [`TileScan::raster_slice_ctbs`] takes the parsed
//! `sh_slice_address` (a tile index) + `sh_num_tiles_in_slice_minus1`.
//!
//! Spec reference: ITU-T H.266 | ISO/IEC 23090-3 (V4, 01/2026).

use crate::pps::PicParameterSet;
use crate::sps::SeqParameterSet;
use oxideav_core::{Error, Result};

/// Derived §6.5.1 tile / slice scan state for one SPS + PPS pair.
#[derive(Clone, Debug)]
pub struct TileScan {
    /// `PicWidthInCtbsY` / `PicHeightInCtbsY`.
    pub pic_width_in_ctbs: u32,
    pub pic_height_in_ctbs: u32,
    /// `NumTileColumns` / `NumTileRows`.
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    /// `ColWidthVal[i]` / `RowHeightVal[j]` in CTBs.
    pub col_width_val: Vec<u32>,
    pub row_height_val: Vec<u32>,
    /// eqs. 16 / 17 — tile boundary positions (len = columns/rows + 1).
    pub tile_col_bd_val: Vec<u32>,
    pub tile_row_bd_val: Vec<u32>,
    /// eq. 18 — per `ctbAddrX` (len = PicWidthInCtbsY + 1): the left
    /// tile-column boundary and tile-column index.
    pub ctb_to_tile_col_bd: Vec<u32>,
    pub ctb_to_tile_col_idx: Vec<u32>,
    /// eq. 19 — the row mirrors (len = PicHeightInCtbsY + 1).
    pub ctb_to_tile_row_bd: Vec<u32>,
    pub ctb_to_tile_row_idx: Vec<u32>,
    /// `CtbAddrInSlice[i][j]` (picture raster-scan CTB addresses, in
    /// slice decoding order) for rectangular slice layouts. Empty for
    /// raster-scan layouts (derive per slice header via
    /// [`Self::raster_slice_ctbs`]).
    pub ctb_addr_in_slice: Vec<Vec<u32>>,
    /// True iff the PPS uses rectangular slices (or has no partition
    /// block at all — the single-slice degenerate case).
    pub rect_slices: bool,
    /// eq. 23 — `NumSlicesInSubpic[i]` (length = number of subpictures;
    /// `[num_slices]` when the SPS carries no subpicture info).
    pub num_slices_in_subpic: Vec<u32>,
    /// eq. 23 — `SubpicLevelSliceIdx[j]` per picture-level slice index.
    pub subpic_level_slice_idx: Vec<u32>,
    /// eq. 23 — `SubpicIdxForSlice[j]` per picture-level slice index.
    pub subpic_idx_for_slice: Vec<u32>,
    /// Picture-level slice index per picture-raster CTB address, for
    /// rectangular slice layouts (empty for raster-scan layouts). The
    /// slices partition the picture (§6.3.1), so every CTB has exactly
    /// one.
    pub ctb_to_slice_idx: Vec<u32>,
    /// Picture-level slice indices grouped by subpicture, each group
    /// in increasing order: subpicture `i` owns
    /// `subpic_slices[subpic_slice_start[i]..subpic_slice_start[i + 1]]`,
    /// and entry `k` of the group is the slice whose
    /// `SubpicLevelSliceIdx` is `k`.
    subpic_slice_start: Vec<u32>,
    subpic_slices: Vec<u32>,
    /// §7.4.3.5 eq. 75 — `( SubpicIdVal[ i ], i )` sorted by value
    /// (empty when the SPS carries no subpicture info).
    subpic_id_to_idx: Vec<(u32, u32)>,
}

/// Marks a CTB no slice has claimed yet in the coverage map.
const NO_SLICE: u32 = u32::MAX;

impl TileScan {
    /// Run the §6.5.1 derivations for a parsed SPS + PPS pair.
    pub fn derive(sps: &SeqParameterSet, pps: &PicParameterSet) -> Result<Self> {
        let ctb_log2 = sps.sps_log2_ctu_size_minus5 as u32 + 5;
        let ctb_size = 1u32 << ctb_log2;
        let pic_w_ctbs = pps.pps_pic_width_in_luma_samples.div_ceil(ctb_size);
        let pic_h_ctbs = pps.pps_pic_height_in_luma_samples.div_ceil(ctb_size);

        // Tile geometry: from the PPS partition block; a PPS with
        // `pps_no_pic_partition_flag` is a single tile covering the
        // picture (§7.4.3.5).
        let (col_width_val, row_height_val) = match &pps.partition {
            Some(p) => (p.col_width_ctbs.clone(), p.row_height_ctbs.clone()),
            None => (vec![pic_w_ctbs], vec![pic_h_ctbs]),
        };
        let num_tile_columns = col_width_val.len() as u32;
        let num_tile_rows = row_height_val.len() as u32;
        if col_width_val.iter().sum::<u32>() != pic_w_ctbs
            || row_height_val.iter().sum::<u32>() != pic_h_ctbs
        {
            return Err(Error::invalid(
                "h266 tile scan: tile geometry does not cover the picture",
            ));
        }

        // eqs. 16 / 17.
        let mut tile_col_bd_val = Vec::with_capacity(num_tile_columns as usize + 1);
        tile_col_bd_val.push(0u32);
        for w in &col_width_val {
            tile_col_bd_val.push(tile_col_bd_val.last().unwrap() + w);
        }
        let mut tile_row_bd_val = Vec::with_capacity(num_tile_rows as usize + 1);
        tile_row_bd_val.push(0u32);
        for h in &row_height_val {
            tile_row_bd_val.push(tile_row_bd_val.last().unwrap() + h);
        }

        // eqs. 18 / 19.
        let mut ctb_to_tile_col_bd = Vec::with_capacity(pic_w_ctbs as usize + 1);
        let mut ctb_to_tile_col_idx = Vec::with_capacity(pic_w_ctbs as usize + 1);
        let mut tile_x = 0usize;
        for ctb_addr_x in 0..=pic_w_ctbs {
            if ctb_addr_x == tile_col_bd_val[tile_x + 1] {
                tile_x += 1;
            }
            ctb_to_tile_col_bd.push(tile_col_bd_val[tile_x]);
            ctb_to_tile_col_idx.push(tile_x as u32);
        }
        let mut ctb_to_tile_row_bd = Vec::with_capacity(pic_h_ctbs as usize + 1);
        let mut ctb_to_tile_row_idx = Vec::with_capacity(pic_h_ctbs as usize + 1);
        let mut tile_y = 0usize;
        for ctb_addr_y in 0..=pic_h_ctbs {
            if ctb_addr_y == tile_row_bd_val[tile_y + 1] {
                tile_y += 1;
            }
            ctb_to_tile_row_bd.push(tile_row_bd_val[tile_y]);
            ctb_to_tile_row_idx.push(tile_y as u32);
        }

        let mut scan = TileScan {
            pic_width_in_ctbs: pic_w_ctbs,
            pic_height_in_ctbs: pic_h_ctbs,
            num_tile_columns,
            num_tile_rows,
            col_width_val,
            row_height_val,
            tile_col_bd_val,
            tile_row_bd_val,
            ctb_to_tile_col_bd,
            ctb_to_tile_col_idx,
            ctb_to_tile_row_bd,
            ctb_to_tile_row_idx,
            ctb_addr_in_slice: Vec::new(),
            rect_slices: pps.pps_rect_slice_flag || pps.partition.is_none(),
            num_slices_in_subpic: Vec::new(),
            subpic_level_slice_idx: Vec::new(),
            subpic_idx_for_slice: Vec::new(),
            ctb_to_slice_idx: Vec::new(),
            subpic_slice_start: Vec::new(),
            subpic_slices: Vec::new(),
            subpic_id_to_idx: Vec::new(),
        };
        let pic_size_in_ctbs = pic_w_ctbs as usize * pic_h_ctbs as usize;

        // §6.3.1 — the subpictures partition the picture: the CTB →
        // subpicture map both checks that and turns eq. 23 into one
        // lookup per slice.
        let subpic_of_ctb: Option<Vec<u32>> = match sps.subpic_info.as_ref() {
            Some(info) if scan.rect_slices => Some(crate::sps::subpic_ctb_map(
                &info.subpics,
                pic_w_ctbs,
                pic_h_ctbs,
            )?),
            _ => None,
        };

        // §7.4.3.5: pps_num_slices_in_pic_minus1 is in
        // 0..=MaxSlicesPerAu − 1 (Table A.2) — checked when the SPS
        // states a level that has such a limit.
        if let (Some(part), Some(ptl)) = (&pps.partition, &sps.profile_tier_level) {
            if let Some(max) = crate::ptl::max_slices_per_au(ptl.general_level_idc) {
                if scan.rect_slices
                    && !pps.pps_single_slice_per_subpic_flag
                    && part.num_slices_in_pic > max
                {
                    return Err(Error::invalid(format!(
                        "h266 tile scan: {} slices in the picture exceed MaxSlicesPerAu ({max}) \
                         of the signalled level",
                        part.num_slices_in_pic
                    )));
                }
            }
        }

        // CtbAddrInSlice — rectangular layouts only.
        if scan.rect_slices {
            scan.ctb_to_slice_idx = vec![NO_SLICE; pic_size_in_ctbs];
            scan.derive_rect_slices(sps, pps)?;
            // §6.3.1 — the slices partition the picture. Overlaps were
            // refused as they appeared; a CTB left out shows here.
            let covered: usize = scan.ctb_addr_in_slice.iter().map(Vec::len).sum();
            if covered != pic_size_in_ctbs {
                return Err(Error::invalid(format!(
                    "h266 tile scan: the slices cover {covered} of {pic_size_in_ctbs} CTUs"
                )));
            }
        }

        // eq. 23 — NumSlicesInSubpic[] / SubpicLevelSliceIdx[] /
        // SubpicIdxForSlice[] from the first CTB of every rectangular
        // slice against the SPS subpicture rectangles. Raster-scan
        // layouts have no picture-level slice index (§3.103) — the
        // lists collapse to the single-subpic shape.
        let n_slices = scan.ctb_addr_in_slice.len().max(1);
        match (sps.subpic_info.as_ref(), subpic_of_ctb) {
            (Some(info), Some(subpic_of_ctb)) => {
                let n_subpics = info.subpics.len();
                scan.num_slices_in_subpic = vec![0; n_subpics];
                scan.subpic_level_slice_idx = vec![0; n_slices];
                scan.subpic_idx_for_slice = vec![0; n_slices];
                for j in 0..scan.ctb_addr_in_slice.len() {
                    let first = *scan.ctb_addr_in_slice[j].first().ok_or_else(|| {
                        Error::invalid("h266 tile scan: empty CtbAddrInSlice entry")
                    })?;
                    let i = subpic_of_ctb[first as usize] as usize;
                    scan.subpic_idx_for_slice[j] = i as u32;
                    scan.subpic_level_slice_idx[j] = scan.num_slices_in_subpic[i];
                    scan.num_slices_in_subpic[i] += 1;
                }
            }
            _ => {
                scan.num_slices_in_subpic = vec![n_slices as u32];
                scan.subpic_level_slice_idx = (0..n_slices as u32).collect();
                scan.subpic_idx_for_slice = vec![0; n_slices];
            }
        }

        // Slices grouped by subpicture (a counting sort over eq. 23),
        // so `( CurrSubpicIdx, sh_slice_address )` resolves in one
        // step.
        let mut start = Vec::with_capacity(scan.num_slices_in_subpic.len() + 1);
        let mut acc = 0u32;
        start.push(0);
        for n in &scan.num_slices_in_subpic {
            acc += n;
            start.push(acc);
        }
        let mut grouped = vec![0u32; n_slices];
        for j in 0..n_slices {
            let i = scan.subpic_idx_for_slice[j] as usize;
            grouped[(start[i] + scan.subpic_level_slice_idx[j]) as usize] = j as u32;
        }
        scan.subpic_slice_start = start;
        scan.subpic_slices = grouped;

        // §7.4.3.5 eq. 75 — SubpicIdVal[ i ]: the PPS mapping when
        // present, else the SPS one, else the index itself.
        if let Some(info) = sps.subpic_info.as_ref() {
            let n = info.num_subpics_minus1 as usize + 1;
            let explicit: Option<&[u32]> = if info.subpic_id_mapping_explicitly_signalled_flag {
                Some(if pps.pps_subpic_id_mapping_present_flag {
                    pps.subpic_id_mapping
                        .as_ref()
                        .map(|m| m.pps_subpic_id.as_slice())
                        .unwrap_or(&[])
                } else {
                    info.subpic_ids.as_slice()
                })
            } else {
                None
            };
            let mut ids: Vec<(u32, u32)> = match explicit {
                Some(vals) => vals
                    .iter()
                    .take(n)
                    .enumerate()
                    .map(|(i, v)| (*v, i as u32))
                    .collect(),
                None => (0..n as u32).map(|i| (i, i)).collect(),
            };
            ids.sort_unstable();
            scan.subpic_id_to_idx = ids;
        }
        Ok(scan)
    }

    /// `CurrSubpicIdx` for a `sh_subpic_id` (§7.4.8: the index `i`
    /// with `SubpicIdVal[ i ]` equal to it; the lowest such index
    /// should a stream repeat a value). `None` when no subpicture has
    /// that ID.
    pub fn subpic_idx_for_id(&self, sh_subpic_id: u32) -> Option<u32> {
        let at = self
            .subpic_id_to_idx
            .partition_point(|(id, _)| *id < sh_subpic_id);
        match self.subpic_id_to_idx.get(at) {
            Some((id, idx)) if *id == sh_subpic_id => Some(*idx),
            _ => None,
        }
    }

    /// Map a `(CurrSubpicIdx, sh_slice_address)` pair to the
    /// picture-level slice index (§7.4.8: for rectangular layouts the
    /// slice address is the subpicture-level slice index).
    pub fn pic_level_slice_idx(&self, curr_subpic_idx: u32, sh_slice_address: u32) -> Result<u32> {
        let i = curr_subpic_idx as usize;
        if let (Some(&from), Some(&to)) = (
            self.subpic_slice_start.get(i),
            self.subpic_slice_start.get(i + 1),
        ) {
            if sh_slice_address < to - from {
                return Ok(self.subpic_slices[(from + sh_slice_address) as usize]);
            }
        }
        Err(Error::invalid(format!(
            "h266 tile scan: no slice with subpic idx {curr_subpic_idx} / address {sh_slice_address}"
        )))
    }

    /// `AddCtbsToSlice` (eq. 22): append the CTB rectangle
    /// `[start_x, stop_x) × [start_y, stop_y)` (CTB units) to slice
    /// `slice_idx` in raster order. A CTB another slice (or this one)
    /// already holds is refused — the slices partition the picture
    /// (§6.3.1) — which also bounds the summed list lengths by the
    /// picture's CTB count.
    fn add_ctbs_to_slice(
        &mut self,
        slice_idx: usize,
        sx: u32,
        ex: u32,
        sy: u32,
        ey: u32,
    ) -> Result<()> {
        if ex > self.pic_width_in_ctbs || ey > self.pic_height_in_ctbs {
            return Err(Error::invalid(
                "h266 tile scan: slice rectangle outside the picture",
            ));
        }
        let list = &mut self.ctb_addr_in_slice[slice_idx];
        list.reserve((ex.saturating_sub(sx) as usize) * (ey.saturating_sub(sy) as usize));
        for ctb_y in sy..ey {
            for ctb_x in sx..ex {
                let addr = ctb_y * self.pic_width_in_ctbs + ctb_x;
                let slot = &mut self.ctb_to_slice_idx[addr as usize];
                if *slot != NO_SLICE {
                    return Err(Error::invalid(format!(
                        "h266 tile scan: slice {slice_idx} overlaps slice {} at CTU {addr}",
                        *slot
                    )));
                }
                *slot = slice_idx as u32;
                list.push(addr);
            }
        }
        Ok(())
    }

    /// Size `ctb_addr_in_slice` for `n` slices — never more than the
    /// picture has CTBs (§6.3.1: a slice holds at least one).
    fn start_slices(&mut self, n: usize) -> Result<()> {
        if n == 0 || n > self.ctb_to_slice_idx.len() {
            return Err(Error::invalid(format!(
                "h266 tile scan: {n} slices on a picture of {} CTUs",
                self.ctb_to_slice_idx.len()
            )));
        }
        self.ctb_addr_in_slice = vec![Vec::new(); n];
        Ok(())
    }

    fn derive_rect_slices(&mut self, sps: &SeqParameterSet, pps: &PicParameterSet) -> Result<()> {
        let Some(part) = &pps.partition else {
            // No partition block: one slice = one tile = the picture.
            self.start_slices(1)?;
            self.add_ctbs_to_slice(0, 0, self.pic_width_in_ctbs, 0, self.pic_height_in_ctbs)?;
            return Ok(());
        };
        if pps.pps_single_slice_per_subpic_flag {
            if !sps.sps_subpic_info_present_flag {
                // One slice covering the whole picture, CTBs in TILE
                // scan order (the spec's j/i tile loops).
                self.start_slices(1)?;
                for j in 0..self.num_tile_rows as usize {
                    for i in 0..self.num_tile_columns as usize {
                        let (sx, ex) = (self.tile_col_bd_val[i], self.tile_col_bd_val[i + 1]);
                        let (sy, ey) = (self.tile_row_bd_val[j], self.tile_row_bd_val[j + 1]);
                        self.add_ctbs_to_slice(0, sx, ex, sy, ey)?;
                    }
                }
                return Ok(());
            }
            // One slice per subpicture (eq. 20 + the AddCtbsToSlice
            // arms). Requires the SPS subpicture layout.
            let info = sps.subpic_info.as_ref().ok_or_else(|| {
                Error::invalid("h266 tile scan: sps_subpic_info_present_flag without subpic info")
            })?;
            self.start_slices(info.subpics.len())?;
            for (i, sp) in info.subpics.iter().enumerate() {
                let left_x = sp.ctu_top_left_x;
                let right_x = left_x + sp.width_minus1;
                let top_y = sp.ctu_top_left_y;
                let bottom_y = top_y + sp.height_minus1;
                // §7.4.3.4: every subpicture lies inside the picture
                // (its CTB rectangle is in SPS units — a PPS picture
                // smaller than the SPS maximum, or a hostile layout,
                // would index past the tile maps; found by the r477
                // fuzzer).
                if right_x >= self.pic_width_in_ctbs || bottom_y >= self.pic_height_in_ctbs {
                    return Err(Error::invalid(format!(
                        "h266 tile scan: subpicture {i} ({left_x}..={right_x}, {top_y}..={bottom_y}) \
                         lies outside the {}x{} CTB picture",
                        self.pic_width_in_ctbs, self.pic_height_in_ctbs
                    )));
                }
                let width_in_tiles = self.ctb_to_tile_col_idx[right_x as usize] + 1
                    - self.ctb_to_tile_col_idx[left_x as usize];
                let height_in_tiles = self.ctb_to_tile_row_idx[bottom_y as usize] + 1
                    - self.ctb_to_tile_row_idx[top_y as usize];
                let top_tile_row = self.ctb_to_tile_row_idx[top_y as usize] as usize;
                let less_than_one_tile = height_in_tiles == 1
                    && sp.height_minus1 + 1 < self.row_height_val[top_tile_row];
                if less_than_one_tile {
                    // CTU rows inside one tile.
                    self.add_ctbs_to_slice(
                        i,
                        left_x,
                        left_x + sp.width_minus1 + 1,
                        top_y,
                        top_y + sp.height_minus1 + 1,
                    )?;
                } else {
                    let tile_x = self.ctb_to_tile_col_idx[left_x as usize] as usize;
                    let tile_y = top_tile_row;
                    for j in 0..height_in_tiles as usize {
                        for k in 0..width_in_tiles as usize {
                            let (sx, ex) = (
                                self.tile_col_bd_val[tile_x + k],
                                self.tile_col_bd_val[tile_x + k + 1],
                            );
                            let (sy, ey) = (
                                self.tile_row_bd_val[tile_y + j],
                                self.tile_row_bd_val[tile_y + j + 1],
                            );
                            self.add_ctbs_to_slice(i, sx, ex, sy, ey)?;
                        }
                    }
                }
            }
            return Ok(());
        }
        // Explicit rectangular slices — replay eq. 21 from the
        // per-slice geometry the PPS parser derived (top-left tile,
        // width/height in tiles, and for single-tile sub-slices the
        // CTU-row height + row offset inside the tile).
        let n = part.num_slices_in_pic as usize;
        if part.slice_top_left_tile_idx.len() != n
            || part.slice_width_in_tiles.len() != n
            || part.slice_height_in_tiles.len() != n
            || part.slice_height_in_ctus.len() != n
            || part.slice_ctb_row_offset_in_tile.len() != n
        {
            return Err(Error::invalid(
                "h266 tile scan: PPS per-slice geometry arrays inconsistent",
            ));
        }
        self.start_slices(n)?;
        for i in 0..n {
            let tile_idx = part.slice_top_left_tile_idx[i];
            let tile_x = (tile_idx % self.num_tile_columns) as usize;
            let tile_y = (tile_idx / self.num_tile_columns) as usize;
            let w_tiles = part.slice_width_in_tiles[i] as usize;
            let h_tiles = part.slice_height_in_tiles[i] as usize;
            if tile_x + w_tiles > self.num_tile_columns as usize
                || tile_y + h_tiles > self.num_tile_rows as usize
            {
                return Err(Error::invalid(
                    "h266 tile scan: slice tile rectangle out of range",
                ));
            }
            let sub_tile = w_tiles == 1
                && h_tiles == 1
                && part.slice_height_in_ctus[i] < self.row_height_val[tile_y];
            if sub_tile {
                let sy = self.tile_row_bd_val[tile_y] + part.slice_ctb_row_offset_in_tile[i];
                let ey = sy + part.slice_height_in_ctus[i];
                if ey > self.tile_row_bd_val[tile_y + 1] {
                    return Err(Error::invalid(
                        "h266 tile scan: sub-tile slice overflows its tile",
                    ));
                }
                self.add_ctbs_to_slice(
                    i,
                    self.tile_col_bd_val[tile_x],
                    self.tile_col_bd_val[tile_x + 1],
                    sy,
                    ey,
                )?;
            } else {
                for j in 0..h_tiles {
                    for k in 0..w_tiles {
                        let (sx, ex) = (
                            self.tile_col_bd_val[tile_x + k],
                            self.tile_col_bd_val[tile_x + k + 1],
                        );
                        let (sy, ey) = (
                            self.tile_row_bd_val[tile_y + j],
                            self.tile_row_bd_val[tile_y + j + 1],
                        );
                        self.add_ctbs_to_slice(i, sx, ex, sy, ey)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Raster-scan slice layout (`pps_rect_slice_flag == 0`): the CTB
    /// list of the slice starting at tile `first_tile_idx` and
    /// covering `num_tiles` complete tiles in tile scan order
    /// (`sh_slice_address` / `sh_num_tiles_in_slice_minus1 + 1`).
    pub fn raster_slice_ctbs(&self, first_tile_idx: u32, num_tiles: u32) -> Result<Vec<u32>> {
        let total = self.num_tile_columns * self.num_tile_rows;
        if first_tile_idx + num_tiles > total {
            return Err(Error::invalid(format!(
                "h266 tile scan: raster slice tiles {first_tile_idx}+{num_tiles} exceed {total}"
            )));
        }
        let mut ctbs = Vec::new();
        for t in first_tile_idx..first_tile_idx + num_tiles {
            let tx = (t % self.num_tile_columns) as usize;
            let ty = (t / self.num_tile_columns) as usize;
            for ctb_y in self.tile_row_bd_val[ty]..self.tile_row_bd_val[ty + 1] {
                for ctb_x in self.tile_col_bd_val[tx]..self.tile_col_bd_val[tx + 1] {
                    ctbs.push(ctb_y * self.pic_width_in_ctbs + ctb_x);
                }
            }
        }
        Ok(ctbs)
    }

    /// §7.4.8 eq. 141 — `NumEntryPoints` for a slice whose CTBs (in
    /// decoding order, picture raster addresses) are `slice_ctbs`.
    /// Counts tile transitions plus, with
    /// `sps_entropy_coding_sync_enabled_flag`, every CTU-row change.
    /// The caller applies the `sps_entry_point_offsets_present_flag`
    /// gate.
    pub fn num_entry_points(&self, slice_ctbs: &[u32], entropy_sync: bool) -> u32 {
        let mut n = 0u32;
        for i in 1..slice_ctbs.len() {
            let x = (slice_ctbs[i] % self.pic_width_in_ctbs) as usize;
            let y = (slice_ctbs[i] / self.pic_width_in_ctbs) as usize;
            let px = (slice_ctbs[i - 1] % self.pic_width_in_ctbs) as usize;
            let py = (slice_ctbs[i - 1] / self.pic_width_in_ctbs) as usize;
            if self.ctb_to_tile_row_bd[y] != self.ctb_to_tile_row_bd[py]
                || self.ctb_to_tile_col_bd[x] != self.ctb_to_tile_col_bd[px]
                || (y != py && entropy_sync)
            {
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic 2-column x 2-row tile grid on an 8x4-CTB picture
    /// (columns 5 + 3 CTBs, rows 3 + 1): eqs. 16 – 19 anchors.
    fn two_by_two(pps: &mut PicParameterSet) {
        use crate::pps::PicPartition;
        pps.pps_no_pic_partition_flag = false;
        pps.pps_rect_slice_flag = true;
        pps.pps_single_slice_per_subpic_flag = true;
        pps.partition = Some(PicPartition {
            log2_ctu_size_minus5: 2,
            explicit_col_widths: vec![5],
            explicit_row_heights: vec![3],
            col_width_ctbs: vec![5, 3],
            row_height_ctbs: vec![3, 1],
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
    }

    fn sps_pps_8x4_ctbs() -> (SeqParameterSet, PicParameterSet) {
        // 128-CTB picture 1024x512 = 8x4 CTBs.
        let sps = crate::sps::test_minimal_sps(2, 1024, 512);
        let mut pps = crate::pps::test_minimal_pps(1024, 512);
        two_by_two(&mut pps);
        (sps, pps)
    }

    #[test]
    fn tile_boundary_maps_match_eqs_16_to_19() {
        let (sps, pps) = sps_pps_8x4_ctbs();
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.pic_width_in_ctbs, 8);
        assert_eq!(scan.pic_height_in_ctbs, 4);
        assert_eq!(scan.tile_col_bd_val, vec![0, 5, 8]);
        assert_eq!(scan.tile_row_bd_val, vec![0, 3, 4]);
        // eq. 18: ctbAddrX 0..4 → bd 0 idx 0; 5..7 → bd 5 idx 1; the
        // one-past sentinel entry (8) advances to the closing
        // boundary (the spec's literal loop increments tileX there).
        assert_eq!(scan.ctb_to_tile_col_bd, vec![0, 0, 0, 0, 0, 5, 5, 5, 8]);
        assert_eq!(scan.ctb_to_tile_col_idx, vec![0, 0, 0, 0, 0, 1, 1, 1, 2]);
        assert_eq!(scan.ctb_to_tile_row_bd, vec![0, 0, 0, 3, 4]);
        assert_eq!(scan.ctb_to_tile_row_idx, vec![0, 0, 0, 1, 2]);
    }

    /// Single slice per (absent) subpic: the slice's CTBs come in TILE
    /// scan order, not picture raster order.
    #[test]
    fn single_slice_ctbs_follow_tile_scan_order() {
        let (sps, pps) = sps_pps_8x4_ctbs();
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.ctb_addr_in_slice.len(), 1);
        let ctbs = &scan.ctb_addr_in_slice[0];
        assert_eq!(ctbs.len(), 32);
        // Tile (0,0) is 5x3: rows 0..3, columns 0..5 first.
        assert_eq!(&ctbs[0..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&ctbs[5..10], &[8, 9, 10, 11, 12]);
        // After 15 CTBs the scan enters tile (1,0) at column 5.
        assert_eq!(ctbs[15], 5);
        // Every CTB appears exactly once.
        let mut seen = ctbs.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..32).collect::<Vec<u32>>());
    }

    /// eq. 141 — tiles only: entry points at every tile transition
    /// (4 tiles → 3 entry points); with WPP every CTU-row change
    /// inside a tile adds one more.
    #[test]
    fn num_entry_points_counts_tile_and_wpp_transitions() {
        let (sps, pps) = sps_pps_8x4_ctbs();
        let scan = TileScan::derive(&sps, &pps).unwrap();
        let ctbs = scan.ctb_addr_in_slice[0].clone();
        assert_eq!(scan.num_entry_points(&ctbs, false), 3);
        // WPP: tile (0,0) has 3 rows (2 extra), tile (1,0) 3 rows (2
        // extra), bottom tiles 1 row each → 3 + 4 = 7.
        assert_eq!(scan.num_entry_points(&ctbs, true), 7);
    }

    /// eq. 20 — single-slice-per-subpic with SPS subpicture info: two
    /// side-by-side subpictures (5 + 3 CTB columns matching the tile
    /// columns) each become one slice covering their tile column
    /// (whole tiles, so the eq. 20 tiles-in-subpic loops run); a third
    /// derivation with a subpicture shorter than its tile row takes
    /// the `subpicHeightLessThanOneTileFlag` CTU-row arm.
    #[test]
    fn single_slice_per_subpic_arms() {
        use crate::sps::{SubpicEntry, SubpicInfo};
        let (mut sps, pps) = sps_pps_8x4_ctbs();
        sps.sps_subpic_info_present_flag = true;
        sps.subpic_info = Some(SubpicInfo {
            num_subpics_minus1: 1,
            subpics: vec![
                SubpicEntry {
                    ctu_top_left_x: 0,
                    ctu_top_left_y: 0,
                    width_minus1: 4,
                    height_minus1: 3,
                    ..Default::default()
                },
                SubpicEntry {
                    ctu_top_left_x: 5,
                    ctu_top_left_y: 0,
                    width_minus1: 2,
                    height_minus1: 3,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.ctb_addr_in_slice.len(), 2);
        // Subpic 0: tile column 0 (5 wide), both tile rows = 20 CTBs,
        // in tile order (tile (0,0) then tile (0,1)).
        assert_eq!(scan.ctb_addr_in_slice[0].len(), 20);
        assert_eq!(scan.ctb_addr_in_slice[0][0], 0);
        // Subpic 1: tile column 1 (3 wide) = 12 CTBs starting at x=5.
        assert_eq!(scan.ctb_addr_in_slice[1].len(), 12);
        assert_eq!(scan.ctb_addr_in_slice[1][0], 5);
        // Together they cover the picture exactly once.
        let mut all: Vec<u32> = scan.ctb_addr_in_slice.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..32).collect::<Vec<u32>>());

        // Sub-tile-height subpictures: the 3-row top-left tile split
        // into a 2-row and a 1-row subpicture → the CTU-row arm
        // (rows 0..2 and row 2, columns 0..5); the other two cover the
        // bottom-left tile and the right tile column.
        let (mut sps2, pps2) = sps_pps_8x4_ctbs();
        sps2.sps_subpic_info_present_flag = true;
        let rect = |x: u32, y: u32, w: u32, h: u32| SubpicEntry {
            ctu_top_left_x: x,
            ctu_top_left_y: y,
            width_minus1: w - 1,
            height_minus1: h - 1,
            ..Default::default()
        };
        sps2.subpic_info = Some(SubpicInfo {
            num_subpics_minus1: 3,
            subpics: vec![
                rect(0, 0, 5, 2),
                rect(0, 2, 5, 1),
                rect(0, 3, 5, 1),
                rect(5, 0, 3, 4),
            ],
            ..Default::default()
        });
        let scan2 = TileScan::derive(&sps2, &pps2).unwrap();
        assert_eq!(scan2.ctb_addr_in_slice[0].len(), 10);
        assert_eq!(&scan2.ctb_addr_in_slice[0][..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&scan2.ctb_addr_in_slice[0][5..], &[8, 9, 10, 11, 12]);
        assert_eq!(scan2.ctb_addr_in_slice[1], vec![16, 17, 18, 19, 20]);
        assert_eq!(scan2.ctb_addr_in_slice[2], vec![24, 25, 26, 27, 28]);
        assert_eq!(scan2.ctb_addr_in_slice[3].len(), 12);
        // eq. 23 and its inverse: one slice per subpicture.
        assert_eq!(scan2.num_slices_in_subpic, vec![1, 1, 1, 1]);
        assert_eq!(scan2.subpic_idx_for_slice, vec![0, 1, 2, 3]);
        for i in 0..4 {
            assert_eq!(scan2.pic_level_slice_idx(i, 0).unwrap(), i);
            assert!(scan2.pic_level_slice_idx(i, 1).is_err());
            assert_eq!(scan2.subpic_idx_for_id(i), Some(i));
        }
        assert_eq!(scan2.subpic_idx_for_id(4), None);
        assert!(scan2.pic_level_slice_idx(4, 0).is_err());
    }

    /// §6.3.1 — subpictures and slices partition the picture. A layout
    /// with a gap, an overlap, or a rectangle outside the picture is
    /// refused, each with its own message.
    #[test]
    fn layouts_that_do_not_partition_the_picture_are_refused() {
        use crate::sps::{SubpicEntry, SubpicInfo};
        let rect = |x: u32, y: u32, w: u32, h: u32| SubpicEntry {
            ctu_top_left_x: x,
            ctu_top_left_y: y,
            width_minus1: w - 1,
            height_minus1: h - 1,
            ..Default::default()
        };
        let derive_with = |subpics: Vec<SubpicEntry>| {
            let (mut sps, pps) = sps_pps_8x4_ctbs();
            sps.sps_subpic_info_present_flag = true;
            sps.subpic_info = Some(SubpicInfo {
                num_subpics_minus1: subpics.len() as u32 - 1,
                subpics,
                ..Default::default()
            });
            TileScan::derive(&sps, &pps)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        let gap = derive_with(vec![rect(0, 0, 5, 4)]).unwrap_err();
        assert!(gap.contains("cover 20 of 32"), "{gap}");
        let overlap = derive_with(vec![rect(0, 0, 8, 4), rect(5, 0, 3, 4)]).unwrap_err();
        assert!(overlap.contains("overlaps subpicture 0"), "{overlap}");
        let outside = derive_with(vec![rect(0, 0, 5, 4), rect(5, 0, 4, 4)]).unwrap_err();
        assert!(outside.contains("outside"), "{outside}");
        // Thousands of whole-picture subpictures: refused on the count
        // alone, before any rectangle is looked at.
        let many = derive_with(vec![rect(0, 0, 8, 4); 4096]).unwrap_err();
        assert!(many.contains("4096 subpictures"), "{many}");

        // Explicit slices: two slices on the same tile, and a slice
        // list that leaves a tile out.
        let slices = |top_left: Vec<u32>| {
            let (sps, mut pps) = sps_pps_8x4_ctbs();
            pps.pps_single_slice_per_subpic_flag = false;
            let p = pps.partition.as_mut().unwrap();
            let n = top_left.len();
            p.num_slices_in_pic = n as u32;
            p.slice_height_in_ctus = top_left.iter().map(|t| [3, 3, 1, 1][*t as usize]).collect();
            p.slice_top_left_tile_idx = top_left;
            p.slice_width_in_tiles = vec![1; n];
            p.slice_height_in_tiles = vec![1; n];
            p.slice_ctb_row_offset_in_tile = vec![0; n];
            TileScan::derive(&sps, &pps)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        assert!(slices(vec![0, 1, 2, 3]).is_ok());
        let twice = slices(vec![0, 1, 0, 3]).unwrap_err();
        assert!(twice.contains("slice 2 overlaps slice 0"), "{twice}");
        let short = slices(vec![0, 1, 2]).unwrap_err();
        assert!(short.contains("cover 29 of 32"), "{short}");
        let absurd = slices(vec![0; 33]).unwrap_err();
        assert!(absurd.contains("33 slices"), "{absurd}");
    }

    /// eq. 23 through the CTB → subpicture map: two subpictures (the
    /// tile columns) over four one-tile slices give each subpicture
    /// two slices, and `( CurrSubpicIdx, sh_slice_address )` resolves
    /// to the picture-level index; the Table A.2 slice limit of the
    /// SPS level applies to the pair.
    #[test]
    fn slices_group_by_subpicture_and_respect_the_level() {
        use crate::sps::{SubpicEntry, SubpicInfo};
        let (mut sps, mut pps) = sps_pps_8x4_ctbs();
        sps.sps_subpic_info_present_flag = true;
        sps.subpic_info = Some(SubpicInfo {
            num_subpics_minus1: 1,
            subpics: vec![
                SubpicEntry {
                    width_minus1: 4,
                    height_minus1: 3,
                    ..Default::default()
                },
                SubpicEntry {
                    ctu_top_left_x: 5,
                    width_minus1: 2,
                    height_minus1: 3,
                    ..Default::default()
                },
            ],
            subpic_id_mapping_explicitly_signalled_flag: true,
            subpic_id_mapping_present_flag: true,
            subpic_ids: vec![40, 7],
            ..Default::default()
        });
        pps.pps_single_slice_per_subpic_flag = false;
        {
            let p = pps.partition.as_mut().unwrap();
            p.num_slices_in_pic = 4;
            // Tile order 0, 2 (left column) then 1, 3 (right column).
            p.slice_top_left_tile_idx = vec![0, 2, 1, 3];
            p.slice_width_in_tiles = vec![1; 4];
            p.slice_height_in_tiles = vec![1; 4];
            p.slice_height_in_ctus = vec![3, 1, 3, 1];
            p.slice_ctb_row_offset_in_tile = vec![0; 4];
        }
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.num_slices_in_subpic, vec![2, 2]);
        assert_eq!(scan.subpic_idx_for_slice, vec![0, 0, 1, 1]);
        assert_eq!(scan.subpic_level_slice_idx, vec![0, 1, 0, 1]);
        assert_eq!(scan.pic_level_slice_idx(0, 1).unwrap(), 1);
        assert_eq!(scan.pic_level_slice_idx(1, 0).unwrap(), 2);
        assert_eq!(scan.pic_level_slice_idx(1, 1).unwrap(), 3);
        assert!(scan.pic_level_slice_idx(1, 2).is_err());
        assert_eq!(scan.subpic_idx_for_id(40), Some(0));
        assert_eq!(scan.subpic_idx_for_id(7), Some(1));
        assert_eq!(scan.subpic_idx_for_id(0), None);
        assert_eq!(scan.ctb_to_slice_idx[0], 0);
        assert_eq!(scan.ctb_to_slice_idx[24], 1);
        assert_eq!(scan.ctb_to_slice_idx[5], 2);
        assert_eq!(scan.ctb_to_slice_idx[31], 3);

        // Level 1.0 allows 16 slices per AU, so four pass …
        let mut ptl = crate::ptl::ProfileTierLevel::default();
        ptl.general_level_idc = 16;
        sps.profile_tier_level = Some(ptl.clone());
        assert!(TileScan::derive(&sps, &pps).is_ok());
        // … and a hand-made limit check: 17 would not (the parser
        // could not even produce them on four tiles, so the count is
        // forced here).
        pps.partition.as_mut().unwrap().num_slices_in_pic = 17;
        let e = TileScan::derive(&sps, &pps).unwrap_err().to_string();
        assert!(e.contains("MaxSlicesPerAu (16)"), "{e}");
        // Level 15.5 has no limit: the same count then fails only on
        // the inconsistent geometry arrays.
        ptl.general_level_idc = 255;
        sps.profile_tier_level = Some(ptl);
        let e = TileScan::derive(&sps, &pps).unwrap_err().to_string();
        assert!(e.contains("geometry arrays inconsistent"), "{e}");
    }

    /// Explicit rectangular slices from PPS-derived geometry: a 2x2
    /// tile grid split into a 2x1-tile top slice, one whole-tile
    /// slice, and a bottom-right tile subdivided into two CTU-row
    /// slices — CtbAddrInSlice must cover the picture once with the
    /// eq. 21/22 rectangles.
    #[test]
    fn explicit_rect_slices_cover_picture() {
        let (sps, mut pps) = sps_pps_8x4_ctbs();
        pps.pps_single_slice_per_subpic_flag = false;
        {
            let p = pps.partition.as_mut().unwrap();
            p.num_slices_in_pic = 4;
            p.slice_top_left_tile_idx = vec![0, 2, 3, 3];
            p.slice_width_in_tiles = vec![2, 1, 1, 1];
            p.slice_height_in_tiles = vec![1, 1, 1, 1];
            // Slice 0: both top tiles (3 CTU rows); slice 1: tile
            // (0,1) whole (1 row); slices 2/3: tile (1,1)... its row
            // is only 1 CTB tall, so use whole-tile heights instead:
            // make slice 2 cover the whole tile and slice 3 empty is
            // illegal — instead subdivide the TOP-RIGHT tile: swap
            // layout: slice 1 = tile 1 (3 rows) split 1+2 handled as
            // slices 1/2, slice 3 = bottom row (2 tiles wide).
            p.slice_top_left_tile_idx = vec![0, 1, 1, 2];
            p.slice_width_in_tiles = vec![1, 1, 1, 2];
            p.slice_height_in_tiles = vec![1, 1, 1, 1];
            p.slice_height_in_ctus = vec![3, 1, 2, 1];
            p.slice_ctb_row_offset_in_tile = vec![0, 0, 1, 0];
        }
        let scan = TileScan::derive(&sps, &pps).unwrap();
        assert_eq!(scan.ctb_addr_in_slice.len(), 4);
        // Slice 0: whole tile (0,0) = 5x3 = 15 CTBs.
        assert_eq!(scan.ctb_addr_in_slice[0].len(), 15);
        // Slice 1: first CTU row of tile (1,0) = 3 CTBs at x 5..8.
        assert_eq!(scan.ctb_addr_in_slice[1], vec![5, 6, 7]);
        // Slice 2: remaining 2 CTU rows of tile (1,0).
        assert_eq!(scan.ctb_addr_in_slice[2], vec![13, 14, 15, 21, 22, 23]);
        // Slice 3: the bottom tile row across both tiles (tile order).
        assert_eq!(scan.ctb_addr_in_slice[3].len(), 8);
        assert_eq!(scan.ctb_addr_in_slice[3][0], 24);
        let mut all: Vec<u32> = scan.ctb_addr_in_slice.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..32).collect::<Vec<u32>>());
    }

    /// Raster-scan slice helper: two tiles starting at tile 1 cover
    /// tile (1,0) then tile (0,1) in tile-index order.
    #[test]
    fn raster_slice_ctbs_walks_tiles_in_index_order() {
        let (sps, mut pps) = sps_pps_8x4_ctbs();
        pps.pps_rect_slice_flag = false;
        let scan = TileScan::derive(&sps, &pps).unwrap();
        let ctbs = scan.raster_slice_ctbs(1, 2).unwrap();
        // Tile 1 = (1,0): 3 rows x 3 cols = 9 CTBs, first is (5,0).
        assert_eq!(ctbs.len(), 9 + 5);
        assert_eq!(ctbs[0], 5);
        // Tile 2 = (0,1): 1 row x 5 cols, first is (0,3) = 24.
        assert_eq!(ctbs[9], 24);
        assert!(scan.raster_slice_ctbs(3, 2).is_err());
    }
}
