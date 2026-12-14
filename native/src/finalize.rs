//! kernel/mesh.py Mesh.finalize + Mesh.has_coincident_faces, decided by the scalar reference (is_flat_and_convex,
//! fan, corner_angles, newell) op by op in f64. numpy's norm / dot / sum / mean round like the sequential sums here;
//! its two `@` (BLAS dgemv) decisions are exact outside kernel::BLAS_BAND and a fallback inside it. Vertex values
//! are copied, never recomputed.

use crate::kernel::{cross, dot, edge, fallback, kerr, newell, sub, KRes, Mesh, BLAS_BAND, EPS, P};
use std::collections::HashSet;

const DEG: f64 = 180.0 / std::f64::consts::PI;

/// corner_angles: interior angle in degrees per corner (reflex when c @ normal < -EPS)
fn corner_angles(pts: &[P], normal: P, out: &mut Vec<f64>) -> KRes<()> {
    let n = pts.len();
    out.clear();
    for k in 0..n {
        let a = sub(pts[(k + 1) % n], pts[k]);
        let b = sub(pts[(k + n - 1) % n], pts[k]);
        let c = cross(a, b);
        let cn = dot(c, c).sqrt();
        let ang = cn.atan2(dot(a, b)) * DEG;
        let x = dot(c, normal);
        let mag = (c[0] * normal[0]).abs() + (c[1] * normal[1]).abs() + (c[2] * normal[2]).abs();
        if (x + EPS).abs() <= BLAS_BAND * mag {
            return Err(fallback("reflex band"));
        }
        out.push(if x < -EPS { 360.0 - ang } else { ang });
    }
    Ok(())
}

fn flat_and_convex(pts: &[P], tol: f64, buf: &mut Vec<f64>) -> KRes<bool> {
    let nrm = newell(pts);
    let length = dot(nrm, nrm).sqrt();
    if length < EPS {
        return Ok(false);
    }
    let normal = [nrm[0] / length, nrm[1] / length, nrm[2] / length];
    if pts.len() == 3 {
        return Ok(true);
    }
    let k = pts.len() as f64;
    let mut mean = pts[0];
    for p in &pts[1..] {
        mean = [mean[0] + p[0], mean[1] + p[1], mean[2] + p[2]];
    }
    mean = [mean[0] / k, mean[1] / k, mean[2] / k];
    let mut dev: f64 = 0.0;
    for p in pts {
        let r = sub(*p, mean);
        let d = dot(r, normal).abs();
        let mag = (r[0] * normal[0]).abs() + (r[1] * normal[1]).abs() + (r[2] * normal[2]).abs();
        if (d - tol).abs() <= BLAS_BAND * mag {
            return Err(fallback("flat band"));
        }
        if d > dev || d.is_nan() {
            dev = d;
        }
    }
    if dev > tol {
        return Ok(false);
    }
    corner_angles(pts, normal, buf)?;
    let mut top = buf[0]; // Python max(): first item, replaced only when a later one compares greater
    for &a in buf[1..].iter() {
        if a > top {
            top = a;
        }
    }
    Ok(top < 180.0 - 1e-6)
}

/// fan: the apex giving the largest minimum angle (ties to the lowest apex); None = concave_face
fn fan(pts: &[P], buf: &mut Vec<f64>) -> KRes<Option<usize>> {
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
            corner_angles(&tri, normal, buf)?;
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
    Ok(best)
}

/// Mesh.finalize(tol) then has_coincident_faces(weld) -> KernelError("coincident_faces"), like build._local.
pub fn finalize_mesh(m: &Mesh, tol: f64, weld: f64) -> KRes<Mesh> {
    let nv = m.v.len();
    let mut faces: Vec<Vec<i64>> = Vec::with_capacity(m.f.len() * 2);
    let mut pts: Vec<P> = Vec::with_capacity(16);
    let mut buf: Vec<f64> = Vec::with_capacity(16);
    for face in &m.f {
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
            return Err(kerr("degenerate", "face repeats a vertex"));
        }
        if face.iter().any(|&i| i < 0 || i as usize >= nv) {
            return Err(fallback("vertex index"));
        }
        pts.clear();
        for &i in face {
            pts.push(m.v[i as usize]);
        }
        if k == 3 || flat_and_convex(&pts, tol, &mut buf)? {
            faces.push(face.clone());
        } else {
            match fan(&pts, &mut buf)? {
                None => return Err(kerr("concave_face", "")),
                Some(apex) => {
                    for i in 1..(k - 1) {
                        faces.push(vec![face[apex], face[(apex + i) % k], face[(apex + i + 1) % k]]);
                    }
                }
            }
        }
    }
    // used = sorted set of referenced vertices; new index by rank
    let mut new_of = vec![-1i64; nv];
    for f in &faces {
        for &i in f {
            new_of[i as usize] = 0;
        }
    }
    let mut verts = Vec::with_capacity(nv);
    for (old, slot) in new_of.iter_mut().enumerate() {
        if *slot == 0 {
            *slot = verts.len() as i64;
            verts.push(m.v[old]);
        }
    }
    for f in faces.iter_mut() {
        for i in f.iter_mut() {
            *i = new_of[*i as usize];
        }
    }
    let mut edges: HashSet<(i64, i64)> = HashSet::with_capacity(faces.len() * 3);
    for f in &faces {
        let k = f.len();
        for t in 0..k {
            edges.insert(edge(f[t], f[(t + 1) % k]));
        }
    }
    let mut seams = std::collections::BTreeSet::new();
    for &(a, b) in m.seams.iter() {
        if a < 0 || b < 0 || a as usize >= nv || b as usize >= nv {
            continue; // `a in new` is False for an index that is not a vertex
        }
        let (na, nb) = (new_of[a as usize], new_of[b as usize]);
        if na < 0 || nb < 0 {
            continue;
        }
        let e = edge(na, nb);
        if edges.contains(&e) {
            seams.insert(e);
        }
    }
    // has_coincident_faces: weld-grid keys (np.round = half to even), sorted per face
    let mut keys: HashSet<Vec<[i64; 3]>> = HashSet::with_capacity(faces.len());
    for f in &faces {
        let mut key: Vec<[i64; 3]> = f
            .iter()
            .map(|&i| {
                let p = verts[i as usize];
                [
                    (p[0] / weld).round_ties_even() as i64,
                    (p[1] / weld).round_ties_even() as i64,
                    (p[2] / weld).round_ties_even() as i64,
                ]
            })
            .collect();
        key.sort_unstable();
        if !keys.insert(key) {
            return Err(kerr("coincident_faces", ""));
        }
    }
    Ok(Mesh { v: verts, f: faces, seams })
}
