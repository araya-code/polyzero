//! kernel/width_fit.py op_wmax (inset / extrude-inset / bevel w_max, D52 O1), op by op. The planarity scan follows
//! the vectorised path (_planar_batch: elementwise products and sums, no BLAS), so it is exact, not banded.

use crate::kernel::{
    add, bevel_prep, cross, div, dot, inset_prep, newell, scale, sel_edges, sel_faces, sub, BevelRec, Cfg, InsetRec, KErr,
    Mesh, EPS, P,
};
use std::collections::{HashMap, HashSet};

pub const REL_MARGIN: f64 = 1e-6;

/// Python min(list) (first of the smallest; NaN-first stays) or None for an empty list
fn py_min(xs: &[f64]) -> Option<f64> {
    let mut it = xs.iter();
    let mut m = *it.next()?;
    for &x in it {
        if x < m {
            m = x;
        }
    }
    Some(m)
}

fn edge_limits(old: &[P], dirs: &[P], out: &mut Vec<f64>) {
    let n = old.len();
    for i in 0..n {
        let j = (i + n - 1) % n;
        let e = sub(old[i], old[j]);
        let s = dot(e, sub(dirs[i], dirs[j]));
        let base = dot(e, e) - EPS;
        if base <= 0.0 {
            out.push(0.0);
        } else if s < 0.0 {
            out.push(base / -s);
        }
    }
}

fn quad_first_root(a0: f64, a1: f64, a2: f64) -> f64 {
    if a0 <= 0.0 {
        return 0.0;
    }
    if a2.abs() * a0 <= 1e-12 * a1 * a1 || a2 == 0.0 {
        return if a1 < 0.0 { -a0 / a1 } else { f64::INFINITY };
    }
    let disc = a1 * a1 - 4.0 * a2 * a0;
    if disc < 0.0 {
        return f64::INFINITY;
    }
    let q = -(a1 + disc.sqrt().copysign(a1)) / 2.0;
    let r1 = if a2 != 0.0 { q / a2 } else { f64::INFINITY };
    let r2 = if q != 0.0 { a0 / q } else { f64::INFINITY };
    let roots: Vec<f64> = [r1, r2].into_iter().filter(|&x| x > 0.0).collect();
    py_min(&roots).unwrap_or(f64::INFINITY)
}

/// (w_max or None, info): info = [closed, planar_faces, planar_bisect, planar_unbounded (-1 = absent)]
#[allow(dead_code)] // info / code mirror op_wmax's info dict; the ABI returns w only
pub struct WRes {
    pub w: Option<f64>,
    pub info: [i64; 4],
    pub code: Option<&'static str>, // "empty" -> {"empty": 1}; else {"raise": code}
}

fn inset_wmax(prep: &[InsetRec]) -> WRes {
    let mut limits = Vec::new();
    for rec in prep {
        match rec {
            InsetRec::Raise(e) => return WRes { w: None, info: [0, 0, 0, -1], code: Some(e.code) },
            InsetRec::Face { points, normal, corners, .. } => {
                let n = points.len();
                let dirs: Vec<P> = corners.iter().map(|(mm, den)| div(*mm, *den)).collect();
                edge_limits(points, &dirs, &mut limits);
                let a0 = dot(newell(points), *normal) - EPS;
                let mut s1 = [0.0f64; 3];
                let mut s2 = [0.0f64; 3];
                for k in 0..n {
                    let k1 = (k + 1) % n;
                    let t1 = add(cross(points[k], dirs[k1]), cross(dirs[k], points[k1]));
                    let t2 = cross(dirs[k], dirs[k1]);
                    if k == 0 {
                        s1 = t1;
                        s2 = t2;
                    } else {
                        s1 = add(s1, t1);
                        s2 = add(s2, t2);
                    }
                }
                limits.push(quad_first_root(a0, dot(s1, *normal), dot(s2, *normal)));
            }
        }
    }
    let w = py_min(&limits).unwrap_or(f64::INFINITY);
    WRes { w: Some(w * (1.0 - REL_MARGIN)), info: [limits.len() as i64, 0, 0, -1], code: None }
}

/// _planar_batch for one width: every loop has length >= EPS and max |dev| <= tol (NaN fails)
fn planar_all(loops: &[(Vec<P>, Vec<P>)], x: f64, tol: f64) -> bool {
    let mut pts: Vec<P> = Vec::with_capacity(16);
    for (old, dd) in loops {
        let n = old.len();
        pts.clear();
        for k in 0..n {
            pts.push(add(old[k], scale(x, dd[k])));
        }
        let normal = newell(&pts);
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let safe = if length >= EPS { length } else { 1.0 };
        let mut mean = pts[0];
        for p in &pts[1..] {
            mean = add(mean, *p);
        }
        mean = div(mean, n as f64);
        let u = div(normal, safe);
        let mut dev = f64::NEG_INFINITY;
        let mut nan = false;
        for p in &pts {
            let d = dot(sub(*p, mean), u).abs();
            nan |= d.is_nan();
            if d > dev {
                dev = d;
            }
        }
        if !(length >= EPS) || nan || !(dev <= tol) {
            return false;
        }
    }
    true
}

fn bevel_wmax(mesh: &Mesh, prep: &[BevelRec], tol: f64, w_top: Option<f64>, samples: &[f64]) -> WRes {
    const STEPS: usize = 48;
    const GRID: usize = 64;
    let mut limits = Vec::new();
    let mut dirs: HashMap<(usize, i64), P> = HashMap::new();
    let mut bent: HashSet<usize> = HashSet::new();
    let mut v = 0i64;
    for rec in prep {
        let (d, faces) = match rec {
            BevelRec::Raise(e) => return WRes { w: None, info: [0, 0, 0, -1], code: Some(e.code) },
            BevelRec::Vertex(vv, _) => {
                v = *vv;
                continue;
            }
            BevelRec::Corner(mm, den, faces) => (div(*mm, *den), faces),
            BevelRec::One(u, sine, half, faces) => {
                limits.push(half * sine);
                (div(*u, *sine), faces)
            }
            BevelRec::Many(u, sine, checks, faces) => {
                let d = div(*u, *sine);
                for (direction, half) in checks {
                    let s = dot(d, *direction);
                    if s > 0.0 {
                        limits.push(half / s);
                    }
                }
                bent.extend(faces.iter().copied());
                (d, faces)
            }
        };
        for &f in faces {
            dirs.insert((f, v), d);
        }
    }
    let mut loops: Vec<(Vec<P>, Vec<P>)> = Vec::new();
    for (i, face) in mesh.f.iter().enumerate() {
        if !face.iter().any(|&x| dirs.contains_key(&(i, x))) {
            continue;
        }
        let old: Vec<P> = face.iter().map(|&x| mesh.v[x as usize]).collect();
        let dd: Vec<P> = face.iter().map(|&x| *dirs.get(&(i, x)).unwrap_or(&[0.0; 3])).collect();
        edge_limits(&old, &dd, &mut limits);
        if bent.contains(&i) && face.len() > 3 {
            loops.push((old, dd));
        }
    }
    let w = py_min(&limits).unwrap_or(f64::INFINITY) * (1.0 - REL_MARGIN);
    let mut info = [limits.len() as i64, loops.len() as i64, 0, -1];
    if loops.is_empty() {
        return WRes { w: Some(w), info, code: None };
    }
    let top = match w_top {
        Some(t) => {
            if t < w {
                t
            } else {
                w
            }
        }
        None => w,
    };
    if !top.is_finite() {
        info[3] = loops.len() as i64;
        return WRes { w: Some(w), info, code: None };
    }
    // sorted({top * k / grid} | {x in samples if 0 < x <= top}); set = exact-value dedup
    let mut points: Vec<f64> = (1..=GRID).map(|k| top * k as f64 / GRID as f64).collect();
    points.extend(samples.iter().copied().filter(|&x| 0.0 < x && x <= top));
    points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    points.dedup_by(|a, b| a == b);
    let first = points.iter().position(|&x| !planar_all(&loops, x, tol)).unwrap_or(points.len());
    if first < points.len() {
        info[2] = 1;
        let (mut low, mut high) = (if first > 0 { points[first - 1] } else { 0.0 }, points[first]);
        for _ in 0..STEPS {
            let mid = (low + high) / 2.0;
            if planar_all(&loops, mid, tol) {
                low = mid;
            } else {
                high = mid;
            }
        }
        return WRes { w: Some(low), info, code: None };
    }
    WRes { w: Some(if top == w { w } else { top }), info, code: None }
}

/// op_wmax: kind 0 = inset / extrude-inset (faces selector), 1 = bevel (edges selector)
pub fn op_wmax(mesh: &Mesh, kind: i64, sel: i64, sel_arg: i64, cfg: &Cfg, w_top: Option<f64>, samples: &[f64]) -> WRes {
    let sel_err = |e: KErr| WRes {
        w: None,
        info: [0, 0, 0, -1],
        code: Some(if e.code == "empty_selection" { "empty" } else { e.code }),
    };
    if kind == 1 {
        let chosen = match sel_edges(mesh, sel, sel_arg, cfg.cos, cfg.weld) {
            Ok(c) => c,
            Err(e) => return sel_err(e),
        };
        let prep = bevel_prep(mesh, &chosen);
        bevel_wmax(mesh, &prep, cfg.tol, w_top, samples)
    } else {
        let chosen = match sel_faces(mesh, sel, cfg.cos) {
            Ok(c) => c,
            Err(e) => return sel_err(e),
        };
        inset_wmax(&inset_prep(mesh, &chosen))
    }
}

