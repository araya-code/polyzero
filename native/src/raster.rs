//! The bucket loop of render/raster.py rasterise() (and the spike's rasterise_many): per (row, triangle) the bounding
//! window, the three edge functions, the depth, the quantised packed key and the per-pixel min. float32 throughout,
//! in torch's op order: the output key buffer must equal the torch one byte for byte.

/// Fill `buffer` (rows * res * res int64, pre-filled with i64::MAX by the caller) with the min packed key per pixel.
/// px/py/pz: (rows, n, 3) float32 C-contiguous; counts[row] = real triangles in that row (the rest is padding);
/// zlow/zspan: per row (already clamped like torch); eps: render.edge_eps as f32; levels_m1: (2^(62-id_bits) - 1) as
/// f32. Returns 0.
///
/// # Safety
/// All pointers must be valid for the sizes above.
#[no_mangle]
pub unsafe extern "C" fn pz_raster_keys(
    rows: i64,
    n: i64,
    px: *const f32,
    py: *const f32,
    pz: *const f32,
    counts: *const i64,
    zlow: *const f32,
    zspan: *const f32,
    res: i64,
    eps: f32,
    id_bits: i64,
    levels_m1: f32,
    buffer: *mut i64,
) -> i64 {
    let rows = rows as usize;
    let n = n as usize;
    let res_u = res as usize;
    let pixels = res_u * res_u;
    let px = std::slice::from_raw_parts(px, rows * n * 3);
    let py = std::slice::from_raw_parts(py, rows * n * 3);
    let pz = std::slice::from_raw_parts(pz, rows * n * 3);
    let counts = std::slice::from_raw_parts(counts, rows);
    let zlow = std::slice::from_raw_parts(zlow, rows);
    let zspan = std::slice::from_raw_parts(zspan, rows);
    let buffer = std::slice::from_raw_parts_mut(buffer, rows * pixels);
    let resm1 = (res - 1) as f32;
    for r in 0..rows {
        let base = r * pixels;
        for t in 0..(counts[r] as usize) {
            let o = (r * n + t) * 3;
            let (xa, xb, xc) = (px[o], px[o + 1], px[o + 2]);
            let (ya, yb, yc) = (py[o], py[o + 1], py[o + 2]);
            let (za, zb, zc) = (pz[o], pz[o + 1], pz[o + 2]);
            // x0 = (amin - 0.5).floor().clamp(min=0); x1 = (amax - 0.5).ceil().clamp(max=res-1)
            let x0 = max0((min3(xa, xb, xc) - 0.5).floor());
            let x1 = minv((max3(xa, xb, xc) - 0.5).ceil(), resm1);
            let y0 = max0((min3(ya, yb, yc) - 0.5).floor());
            let y1 = minv((max3(ya, yb, yc) - 0.5).ceil(), resm1);
            let size = fmax(x1 - x0, y1 - y0) + 1.0;
            let area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya);
            // drawn = (size > 0) & (x1 >= x0) & (y1 >= y0) & (area.abs() >= eps); NaN compares false like torch
            if !(size > 0.0 && x1 >= x0 && y1 >= y0 && area.abs() >= eps) {
                continue;
            }
            let sign: f32 = if area > 0.0 { 1.0 } else { -1.0 };
            let ix0 = x0 as i64;
            let iy0 = y0 as i64;
            let ix1 = x1 as i64; // integral values (floor / ceil / clamp)
            let iy1 = y1 as i64;
            let (d12x, d12y) = (xc - xb, yc - yb); // edge(1, 2): (x2 - x1), (y2 - y1)
            let (d20x, d20y) = (xa - xc, ya - yc); // edge(2, 0)
            let (d01x, d01y) = (xb - xa, yb - ya); // edge(0, 1)
            for gy in iy0..=iy1 {
                let cy = gy as f32 + 0.5;
                for gx in ix0..=ix1 {
                    let cx = gx as f32 + 0.5;
                    let w0 = d12x * (cy - yb) - d12y * (cx - xb);
                    let w1 = d20x * (cy - yc) - d20y * (cx - xc);
                    let w2 = d01x * (cy - ya) - d01y * (cx - xa);
                    if !(w0 * sign >= 0.0 && w1 * sign >= 0.0 && w2 * sign >= 0.0) {
                        continue;
                    }
                    let depth = (w0 * za + w1 * zb + w2 * zc) / area;
                    let q = clamp01((depth - zlow[r]) / zspan[r]) * levels_m1;
                    let key = ((q as i64) << id_bits) | (t as i64);
                    let at = base + (gy as usize) * res_u + gx as usize;
                    if key < buffer[at] {
                        buffer[at] = key;
                    }
                }
            }
        }
    }
    0
}

// torch.amin / amax over 3 values (no NaN in a projected soup)
#[inline]
fn min3(a: f32, b: f32, c: f32) -> f32 {
    let m = if b < a { b } else { a };
    if c < m { c } else { m }
}
#[inline]
fn max3(a: f32, b: f32, c: f32) -> f32 {
    let m = if b > a { b } else { a };
    if c > m { c } else { m }
}
#[inline]
fn max0(v: f32) -> f32 {
    if v < 0.0 { 0.0 } else { v } // torch clamp(min=0)
}
#[inline]
fn minv(v: f32, hi: f32) -> f32 {
    if v > hi { hi } else { v } // torch clamp(max=hi)
}
#[inline]
fn fmax(a: f32, b: f32) -> f32 {
    if a >= b { a } else { b } // torch.maximum (no NaN here)
}
#[inline]
fn clamp01(v: f32) -> f32 {
    if v < 0.0 { 0.0 } else if v > 1.0 { 1.0 } else { v } // torch clamp(0, 1); NaN stays NaN -> cast 0... see tests
}
