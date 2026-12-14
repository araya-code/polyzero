//! kernel/mesh.py Mesh.finalize + Mesh.has_coincident_faces, decided by the scalar reference (is_flat_and_convex,
//! fan, corner_angles, newell) op by op in f64. numpy's BLAS calls (norm, dot, @) are plain sums here: decisions are
//! held equal by the two-tier check (D52 9(iv)); vertex values are copied, never recomputed.

use std::collections::{HashMap, HashSet};

const EPS: f64 = 1e-12;
const DEG: f64 = 180.0 / std::f64::consts::PI;

type P = [f64; 3];

#[inline]
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// newell: sum over k of cross(p_k, p_{k+1}), accumulated in order (numpy .sum(axis=0) of (n, 3))
fn newell(pts: &[P]) -> P {
    let n = pts.len();
    let mut s = cross(pts[0], pts[1 % n]);
    for k in 1..n {
        let c = cross(pts[k], pts[(k + 1) % n]);
        s = [s[0] + c[0], s[1] + c[1], s[2] + c[2]];
    }
    s
}

/// corner_angles: interior angle in degrees per corner (reflex when c @ normal < -EPS)
fn corner_angles(pts: &[P], normal: P, out: &mut Vec<f64>) {
    let n = pts.len();
    out.clear();
    for k in 0..n {
        let a = sub(pts[(k + 1) % n], pts[k]);
        let b = sub(pts[(k + n - 1) % n], pts[k]);
        let c = cross(a, b);
        let cn = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        let ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let ang = cn.atan2(ab) * DEG;
        out.push(if dot(c, normal) < -EPS { 360.0 - ang } else { ang });
    }
}

fn flat_and_convex(pts: &[P], tol: f64, buf: &mut Vec<f64>) -> bool {
    let nrm = newell(pts);
    let length = dot(nrm, nrm).sqrt();
    if length < EPS {
        return false;
    }
    let normal = [nrm[0] / length, nrm[1] / length, nrm[2] / length];
    if pts.len() == 3 {
        return true;
    }
    let k = pts.len() as f64;
    let mut mean = pts[0];
    for p in &pts[1..] {
        mean = [mean[0] + p[0], mean[1] + p[1], mean[2] + p[2]];
    }
    mean = [mean[0] / k, mean[1] / k, mean[2] / k];
    let mut dev: f64 = 0.0;
    for p in pts {
        let d = dot(sub(*p, mean), normal).abs();
        if d > dev || d.is_nan() {
            dev = d;
        }
    }
    if dev > tol {
        return false;
    }
    corner_angles(pts, normal, buf);
    let mut top = buf[0]; // Python max(): first item, replaced only when a later one compares greater
    for &a in buf[1..].iter() {
        if a > top {
            top = a;
        }
    }
    top < 180.0 - 1e-6
}

/// fan: the apex giving the largest minimum angle (ties to the lowest apex); None = concave_face
fn fan(pts: &[P], buf: &mut Vec<f64>) -> Option<usize> {
    let n = pts.len();
    let normal = newell(pts);
    let mut best: Option<usize> = None;
    let mut best_score = -1.0f64;
    for apex in 0..n {
        let mut score = 360.0f64;
        for i in 1..(n - 1) {
            let tri = [pts[apex], pts[(apex + i) % n], pts[(apex + i + 1) % n]];
            if dot(newell(&tri), normal) <= EPS {
                score = -1.0;
                break;
            }
            corner_angles(&tri, normal, buf);
            let mut m = buf[0];
            for &a in &buf[1..] {
                if a < m {
                    m = a;
                }
            }
            if m < score {
                score = m;
            }
        }
        if score > best_score + 1e-9 {
            best = Some(apex);
            best_score = score;
        }
    }
    best
}

/// Status: >= 0 ok (= number of output faces); -1 degenerate; -2 concave_face; -3 output capacity too small.
/// counts_out = [faces, idx, used, seams_kept, coincident (0/1)].
///
/// # Safety
/// Pointers valid for: verts nv*3, offs nf+1, idx offs[nf], seams ns*2; out_offs cap_faces+1, out_idx cap_idx,
/// out_used nv, out_seams ns*2, counts_out 5.
#[no_mangle]
pub unsafe extern "C" fn pz_finalize(
    nv: i64,
    verts: *const f64,
    nf: i64,
    offs: *const i64,
    idx: *const i64,
    ns: i64,
    seams: *const i64,
    tol: f64,
    weld: f64,
    cap_faces: i64,
    cap_idx: i64,
    out_offs: *mut i64,
    out_idx: *mut i64,
    out_used: *mut i64,
    out_seams: *mut i64,
    counts_out: *mut i64,
) -> i64 {
    let nv = nv as usize;
    let nf = nf as usize;
    let verts = std::slice::from_raw_parts(verts, nv * 3);
    let offs = std::slice::from_raw_parts(offs, nf + 1);
    let idx = std::slice::from_raw_parts(idx, offs[nf] as usize);
    let seams = std::slice::from_raw_parts(seams, (ns as usize) * 2);
    let out_offs = std::slice::from_raw_parts_mut(out_offs, cap_faces as usize + 1);
    let out_idx = std::slice::from_raw_parts_mut(out_idx, cap_idx as usize);
    let out_used = std::slice::from_raw_parts_mut(out_used, nv);
    let out_seams = std::slice::from_raw_parts_mut(out_seams, (ns as usize) * 2);
    let counts = std::slice::from_raw_parts_mut(counts_out, 5);
    let vert = |i: i64| -> P {
        let o = (i as usize) * 3;
        [verts[o], verts[o + 1], verts[o + 2]]
    };

    let mut faces: Vec<i64> = Vec::with_capacity(idx.len() * 2);
    let mut starts: Vec<usize> = Vec::with_capacity(nf * 2);
    let mut pts: Vec<P> = Vec::with_capacity(16);
    let mut buf: Vec<f64> = Vec::with_capacity(16);
    for f in 0..nf {
        let face = &idx[offs[f] as usize..offs[f + 1] as usize];
        let k = face.len();
        let mut repeats = k < 3;
        for a in 0..k {
            for b in (a + 1)..k {
                if face[a] == face[b] {
                    repeats = true;
                }
            }
        }
        if repeats {
            return -1;
        }
        pts.clear();
        for &i in face {
            pts.push(vert(i));
        }
        if k == 3 || flat_and_convex(&pts, tol, &mut buf) {
            starts.push(faces.len());
            faces.extend_from_slice(face);
        } else {
            match fan(&pts, &mut buf) {
                None => return -2,
                Some(apex) => {
                    for i in 1..(k - 1) {
                        starts.push(faces.len());
                        faces.push(face[apex]);
                        faces.push(face[(apex + i) % k]);
                        faces.push(face[(apex + i + 1) % k]);
                    }
                }
            }
        }
    }
    if starts.len() > cap_faces as usize || faces.len() > cap_idx as usize {
        return -3;
    }
    // used = sorted set of referenced vertices; new index by rank
    let mut new_of = vec![-1i64; nv];
    for &i in &faces {
        new_of[i as usize] = 0;
    }
    let mut used = 0usize;
    for (old, slot) in new_of.iter_mut().enumerate() {
        if *slot == 0 {
            *slot = used as i64;
            out_used[used] = old as i64;
            used += 1;
        }
    }
    for (j, &s) in starts.iter().enumerate() {
        out_offs[j] = s as i64;
    }
    out_offs[starts.len()] = faces.len() as i64;
    for (j, &i) in faces.iter().enumerate() {
        out_idx[j] = new_of[i as usize];
    }
    // seams: remapped, kept only if both ends are used and the edge exists in the output
    let mut edges: HashSet<(i64, i64)> = HashSet::with_capacity(faces.len());
    for j in 0..starts.len() {
        let a0 = starts[j];
        let a1 = if j + 1 < starts.len() { starts[j + 1] } else { faces.len() };
        let face = &out_idx[a0..a1];
        let k = face.len();
        for t in 0..k {
            let (a, b) = (face[t], face[(t + 1) % k]);
            edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    let mut kept: Vec<(i64, i64)> = Vec::new();
    let mut seen: HashSet<(i64, i64)> = HashSet::new();
    for s in 0..(ns as usize) {
        let (a, b) = (seams[2 * s], seams[2 * s + 1]);
        let (na, nb) = (new_of[a as usize], new_of[b as usize]);
        if na < 0 || nb < 0 {
            continue;
        }
        let e = if na < nb { (na, nb) } else { (nb, na) };
        if edges.contains(&e) && seen.insert(e) {
            kept.push(e);
        }
    }
    for (s, e) in kept.iter().enumerate() {
        out_seams[2 * s] = e.0;
        out_seams[2 * s + 1] = e.1;
    }
    // has_coincident_faces on the output mesh: weld-grid keys (round half to even), sorted per face
    let mut keys: HashMap<Vec<[i64; 3]>, ()> = HashMap::with_capacity(starts.len());
    let mut coincident = 0;
    for j in 0..starts.len() {
        let a0 = starts[j];
        let a1 = if j + 1 < starts.len() { starts[j + 1] } else { faces.len() };
        let mut key: Vec<[i64; 3]> = faces[a0..a1]
            .iter()
            .map(|&i| {
                let p = vert(i);
                [
                    (p[0] / weld).round_ties_even() as i64,
                    (p[1] / weld).round_ties_even() as i64,
                    (p[2] / weld).round_ties_even() as i64,
                ]
            })
            .collect();
        key.sort_unstable();
        if keys.insert(key, ()).is_some() {
            coincident = 1;
        }
    }
    counts[0] = starts.len() as i64;
    counts[1] = faces.len() as i64;
    counts[2] = used as i64;
    counts[3] = kept.len() as i64;
    counts[4] = coincident;
    starts.len() as i64
}
