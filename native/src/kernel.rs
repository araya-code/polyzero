//! The search-side port of kernel/ops.py + selectors.py + build._apply/_clamped (+ mesh.finalize and the coincident
//! check, fused): loopcut, inset, bevel, taper (extrude, xform, mirror, array, prims stay in Python). Every float op
//! mirrors the numpy reference in order: numpy's norm / dot / .sum(axis=0) / mean round exactly like the plain
//! sequential sums used here, and numpy's arccos / sin / arctan2 call the same glibc as Rust (checked on this stack).
//! The one BLAS matrix product on this path (bevel's bent-face planarity, `@`) is a decision only: two-tier.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

pub const EPS: f64 = 1e-12;
pub type P = [f64; 3];

#[derive(Debug, Clone)]
pub struct KErr {
    pub code: &'static str,
    pub detail: String,
}

pub fn kerr(code: &'static str, detail: &str) -> KErr {
    KErr { code, detail: detail.to_string() }
}

pub type KRes<T> = Result<T, KErr>;

/// Not a kernel error: native cannot decide this op exactly (a BLAS-rounded decision inside its guard band, a
/// too-wide width the D22 clamp would bisect, or a state the Python path would crash on). The caller re-runs the
/// op in Python, which stays the reference, and counts it.
pub fn fallback(why: &str) -> KErr {
    KErr { code: "fallback", detail: why.to_string() }
}

/// numpy's `@` (BLAS dgemv) may round a 3-term dot differently from the sequential sum (any order, FMA or not:
/// |error| <= ~3.3e-16 x sum|terms|; ours adds as much again). A threshold decision is exact only outside this band.
pub const BLAS_BAND: f64 = 1e-15;

#[derive(Clone, Debug)]
pub struct Mesh {
    pub v: Vec<P>,
    pub f: Vec<Vec<i64>>,
    pub seams: BTreeSet<(i64, i64)>,
}

#[inline]
pub fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(s: f64, a: P) -> P {
    [s * a[0], s * a[1], s * a[2]]
}
#[inline]
pub fn div(a: P, s: f64) -> P {
    [a[0] / s, a[1] / s, a[2] / s]
}
#[inline]
pub fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn norm(a: P) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn edge(a: i64, b: i64) -> (i64, i64) {
    if a < b { (a, b) } else { (b, a) }
}

/// newell: sum_k cross(p_k, p_{k+1}), sequential (numpy .sum(axis=0))
pub fn newell(pts: &[P]) -> P {
    let n = pts.len();
    let mut s = cross(pts[0], pts[1 % n]);
    for k in 1..n {
        s = add(s, cross(pts[k], pts[(k + 1) % n]));
    }
    s
}

pub fn unit(v: P) -> KRes<P> {
    let length = norm(v);
    if length < EPS {
        return Err(kerr("degenerate", "zero-length direction"));
    }
    Ok(div(v, length))
}

impl Mesh {
    pub fn points(&self, face: &[i64]) -> Vec<P> {
        face.iter().map(|&i| self.v[i as usize]).collect()
    }
    pub fn normal(&self, i: usize) -> KRes<P> {
        unit(newell(&self.points(&self.f[i])))
    }
    /// edge -> faces in face order (Python dict: first face first); BTreeMap = sorted keys
    pub fn edge_faces(&self) -> BTreeMap<(i64, i64), Vec<usize>> {
        let mut out: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (i, face) in self.f.iter().enumerate() {
            let n = face.len();
            for k in 0..n {
                out.entry(edge(face[k], face[(k + 1) % n])).or_default().push(i);
            }
        }
        out
    }
}

// ---------------------------------------------------------------- selectors

pub fn facing(mesh: &Mesh, dir: usize, cos: f64) -> KRes<Vec<usize>> {
    // DIRECTIONS: top (2, 1), bottom (2, -1), side_+x (0, 1), side_-x (0, -1), side_+y (1, 1), side_-y (1, -1)
    let (axis, sign) = [(2usize, 1.0f64), (2, -1.0), (0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)][dir];
    let mut out = Vec::new();
    for i in 0..mesh.f.len() {
        if sign * mesh.normal(i)?[axis] >= cos {
            out.push(i);
        }
    }
    Ok(out)
}

const FACE_SEL: [&str; 8] = ["all", "side", "top", "bottom", "side_+x", "side_-x", "side_+y", "side_-y"];

/// selectors.faces: sel 0 all, 1 side, 2.. a DIRECTIONS entry (2 top, 3 bottom, 4 +x, 5 -x, 6 +y, 7 -y)
pub fn sel_faces(mesh: &Mesh, sel: i64, cos: f64) -> KRes<Vec<usize>> {
    let out = match sel {
        0 => (0..mesh.f.len()).collect(),
        1 => {
            let top = facing(mesh, 0, cos)?;
            let bottom = facing(mesh, 1, cos)?;
            let caps: HashSet<usize> = top.into_iter().chain(bottom).collect();
            (0..mesh.f.len()).filter(|i| !caps.contains(i)).collect()
        }
        s => facing(mesh, (s - 2) as usize, cos)?,
    };
    if out.is_empty() {
        return Err(kerr("empty_selection", FACE_SEL[sel as usize]));
    }
    Ok(out)
}

/// selectors.edges: sel 0 all, 1 top_ring, 2 bottom_ring, 3 ring_<arg>
pub fn sel_edges(mesh: &Mesh, sel: i64, arg: i64, cos: f64, weld: f64) -> KRes<BTreeSet<(i64, i64)>> {
    let by_edge = mesh.edge_faces();
    let out: BTreeSet<(i64, i64)> = match sel {
        0 => by_edge.keys().copied().collect(),
        1 | 2 => {
            let region: HashSet<usize> = sel_faces(mesh, if sel == 1 { 2 } else { 3 }, cos)?.into_iter().collect();
            by_edge
                .iter()
                .filter(|(_, fs)| fs.iter().filter(|f| region.contains(f)).count() == 1)
                .map(|(e, _)| *e)
                .collect()
        }
        _ => {
            // _levels: vertices sorted by (z, i); a new level when z - previous > gap
            let n = mesh.v.len();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| mesh.v[a][2].partial_cmp(&mesh.v[b][2]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let mut level = vec![0i64; n];
            let mut lv = -1i64;
            let mut prev: Option<f64> = None;
            for &i in &order {
                let z = mesh.v[i][2];
                if prev.is_none() || z - prev.unwrap() > weld {
                    lv += 1;
                }
                prev = Some(z);
                level[i] = lv;
            }
            by_edge
                .keys()
                .filter(|(a, b)| level[*a as usize] == arg && arg == level[*b as usize])
                .copied()
                .collect()
        }
    };
    if out.is_empty() {
        let name = match sel {
            0 => "all".to_string(),
            1 => "top_ring".to_string(),
            2 => "bottom_ring".to_string(),
            _ => format!("ring_{}", arg),
        };
        return Err(KErr { code: "empty_selection", detail: name });
    }
    Ok(out)
}

// ---------------------------------------------------------------- loopcut

/// ops._bisect -> (mesh, d, cut)
pub fn bisect(mesh: &Mesh, axis: usize, value: f64, weld: f64) -> (Mesh, Vec<f64>, usize) {
    let mut verts = mesh.v.clone();
    let mut d: Vec<f64> = mesh.v.iter().map(|v| v[axis] - value).collect();
    for x in d.iter_mut() {
        if x.abs() <= weld {
            *x = 0.0;
        }
    }
    let mut new: HashMap<(i64, i64), i64> = HashMap::new();
    let mut seams = mesh.seams.clone();
    for (&(a, b), _) in mesh.edge_faces().iter() {
        let (da, db) = (d[a as usize], d[b as usize]);
        if da * db < 0.0 {
            let t = da / (da - db);
            let id = verts.len() as i64;
            new.insert((a, b), id);
            let va = mesh.v[a as usize];
            let vb = mesh.v[b as usize];
            verts.push(add(va, scale(t, sub(vb, va))));
            d.push(0.0);
            if seams.remove(&(a, b)) {
                seams.insert(edge(a, id));
                seams.insert(edge(id, b));
            }
        }
    }
    let mut faces = Vec::with_capacity(mesh.f.len() + 8);
    let mut cut = 0;
    for face in &mesh.f {
        let n = face.len();
        let mut lp = Vec::with_capacity(n + 2);
        for k in 0..n {
            let (a, b) = (face[k], face[(k + 1) % n]);
            lp.push(a);
            if let Some(&m) = new.get(&edge(a, b)) {
                lp.push(m);
            }
        }
        let neg = lp.iter().any(|&i| d[i as usize] < 0.0);
        let pos = lp.iter().any(|&i| d[i as usize] > 0.0);
        if neg && pos {
            faces.push(lp.iter().copied().filter(|&i| d[i as usize] <= 0.0).collect());
            faces.push(lp.iter().copied().filter(|&i| d[i as usize] >= 0.0).collect());
            cut += 1;
        } else {
            faces.push(lp);
        }
    }
    (Mesh { v: verts, f: faces, seams }, d, cut)
}

pub fn loopcut(mesh: &Mesh, axis: usize, position: f64, weld: f64) -> KRes<Mesh> {
    let (mut low, mut high) = (mesh.v[0][axis], mesh.v[0][axis]);
    for p in &mesh.v[1..] {
        // numpy min / max (no NaN in a built mesh)
        if p[axis] < low {
            low = p[axis];
        }
        if p[axis] > high {
            high = p[axis];
        }
    }
    let (out, _, cut) = bisect(mesh, axis, low + position * (high - low), weld);
    if cut == 0 {
        return Err(kerr("no_cut", "")); // detail ("<axis> <position>") is added by the Python wrapper
    }
    Ok(out)
}

// ---------------------------------------------------------------- taper

pub fn taper(mesh: &Mesh, a: usize, factor: f64) -> KRes<Mesh> {
    let mut low = mesh.v[0];
    let mut high = mesh.v[0];
    for p in &mesh.v[1..] {
        for c in 0..3 {
            if p[c] < low[c] {
                low[c] = p[c];
            }
            if p[c] > high[c] {
                high[c] = p[c];
            }
        }
    }
    if high[a] - low[a] < EPS {
        return Err(kerr("flat", ["x", "y", "z"][a]));
    }
    let mut out = mesh.clone();
    for (j, p) in mesh.v.iter().enumerate() {
        let s = 1.0 + (factor - 1.0) * (p[a] - low[a]) / (high[a] - low[a]);
        for b in 0..3 {
            if b != a {
                let centre = (low[b] + high[b]) / 2.0;
                out.v[j][b] = centre + (p[b] - centre) * s;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- inset

pub enum InsetRec {
    Raise(KErr),
    Face { i: usize, face: Vec<i64>, points: Vec<P>, normal: P, corners: Vec<(P, f64)> },
}

pub fn inset_prep(mesh: &Mesh, selected: &[usize]) -> Vec<InsetRec> {
    let mut out = Vec::with_capacity(selected.len());
    for &i in selected {
        let r = (|| -> KRes<InsetRec> {
            let face = mesh.f[i].clone();
            let points = mesh.points(&face);
            let normal = mesh.normal(i)?;
            let n = face.len();
            let mut corners = Vec::with_capacity(n);
            for k in 0..n {
                let (point, before, after) = (points[k], points[(k + n - 1) % n], points[(k + 1) % n]);
                let m1 = cross(normal, unit(sub(point, before))?);
                let m2 = cross(normal, unit(sub(after, point))?);
                let den = 1.0 + dot(m1, m2);
                if den < 1e-6 {
                    return Err(kerr("degenerate", "corner folds back"));
                }
                corners.push((add(m1, m2), den));
            }
            Ok(InsetRec::Face { i, face, points, normal, corners })
        })();
        match r {
            Ok(rec) => out.push(rec),
            Err(e) => {
                out.push(InsetRec::Raise(e));
                return out;
            }
        }
    }
    out
}

fn check_not_inverted(old: &[P], new: &[P], code: &'static str) -> KRes<()> {
    let n = old.len();
    for i in 0..n {
        let j = (i + n - 1) % n;
        if dot(sub(old[i], old[j]), sub(new[i], new[j])) <= EPS {
            return Err(kerr(code, ""));
        }
    }
    Ok(())
}

/// ops.inset -> (mesh, inner faces)
pub fn inset(mesh: &Mesh, width: f64, prep: &[InsetRec]) -> KRes<(Mesh, Vec<usize>)> {
    let mut verts = mesh.v.clone();
    let mut faces = mesh.f.clone();
    let mut inner = Vec::new();
    for rec in prep {
        match rec {
            InsetRec::Raise(e) => return Err(e.clone()),
            InsetRec::Face { i, face, points, normal, corners } => {
                let n = face.len();
                let moved: Vec<P> =
                    corners.iter().enumerate().map(|(k, (mm, den))| add(points[k], div(scale(width, *mm), *den))).collect();
                check_not_inverted(points, &moved, "inset_too_wide")?;
                if dot(newell(&moved), *normal) <= EPS {
                    return Err(kerr("inset_too_wide", ""));
                }
                let base = verts.len() as i64;
                verts.extend_from_slice(&moved);
                faces[*i] = (0..n as i64).map(|k| base + k).collect();
                inner.push(*i);
                for k in 0..n {
                    let k1 = (k + 1) % n;
                    faces.push(vec![face[k], face[k1], base + k1 as i64, base + k as i64]);
                }
            }
        }
    }
    Ok((Mesh { v: verts, f: faces, seams: mesh.seams.clone() }, inner))
}

// ---------------------------------------------------------------- bevel

/// (face, previous vertex, next vertex)
type Corner = (usize, i64, i64);

pub fn around(mesh: &Mesh) -> KRes<Vec<(i64, Vec<Corner>)>> {
    // corners[v][next] = (face, prev, next); Python dict: insertion order of v, later faces overwrite
    let mut order: Vec<i64> = Vec::new();
    let mut corners: HashMap<i64, BTreeMap<i64, Corner>> = HashMap::new();
    for (i, face) in mesh.f.iter().enumerate() {
        let n = face.len();
        for k in 0..n {
            let v = face[k];
            let e = corners.entry(v).or_insert_with(|| {
                order.push(v);
                BTreeMap::new()
            });
            e.insert(face[(k + 1) % n], (i, face[(k + n - 1) % n], face[(k + 1) % n]));
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for v in order {
        let by_next = &corners[&v];
        let mut ring: Vec<Corner> = vec![*by_next.values().next().unwrap()]; // by_next[min(by_next)]
        while ring.len() < by_next.len() {
            let following = by_next.get(&ring[ring.len() - 1].1);
            match following {
                Some(f) if !ring.contains(f) => ring.push(*f),
                _ => return Err(kerr("non_manifold", "faces around a vertex do not form a fan")),
            }
        }
        out.push((v, ring));
    }
    out.sort_by_key(|x| x.0); // bevel_prep iterates sorted(around.items())
    Ok(out)
}

pub enum BevelRec {
    Raise(KErr),
    Vertex(i64, P),
    Corner(P, f64, Vec<usize>),
    One(P, f64, f64, Vec<usize>),
    Many(P, f64, Vec<(P, f64)>, Vec<usize>),
}

fn clip_acos(x: f64) -> f64 {
    // np.arccos(np.clip(x, -1, 1))
    let c = if x < -1.0 { -1.0 } else if x > 1.0 { 1.0 } else { x };
    c.acos()
}

pub fn bevel_prep(mesh: &Mesh, selected: &BTreeSet<(i64, i64)>) -> Vec<BevelRec> {
    let mut out = Vec::new();
    let ar = match around(mesh) {
        Ok(a) => a,
        Err(e) => return vec![BevelRec::Raise(e)],
    };
    for (v, ring) in ar.iter() {
        let v = *v;
        let cuts: Vec<usize> =
            ring.iter().enumerate().filter(|(_, c)| selected.contains(&edge(v, c.1))).map(|(k, _)| k).collect();
        if cuts.is_empty() {
            continue;
        }
        if cuts.len() == 1 {
            out.push(BevelRec::Raise(kerr("bevel_open_end", "")));
            return out;
        }
        let n = ring.len();
        let p = mesh.v[v as usize];
        out.push(BevelRec::Vertex(v, p));
        for k in 0..cuts.len() {
            let cut = cuts[k];
            let start = (cuts[(k + cuts.len() - 1) % cuts.len()] + 1) % n;
            let len = (cut + n - start) % n + 1;
            let run: Vec<Corner> = (0..len).map(|j| ring[(start + j) % n]).collect();
            let (a, b) = (run[0].2, run[run.len() - 1].1);
            let inside: Vec<i64> = run[..run.len() - 1].iter().map(|c| c.1).collect();
            let faces: Vec<usize> = run.iter().map(|c| c.0).collect();
            let rec = (|| -> KRes<BevelRec> {
                let va = mesh.v[a as usize];
                let vb = mesh.v[b as usize];
                if inside.is_empty() {
                    let normal = mesh.normal(run[0].0)?;
                    let m1 = cross(normal, unit(sub(p, vb))?);
                    let m2 = cross(normal, unit(sub(va, p))?);
                    let den = 1.0 + dot(m1, m2);
                    if den < 1e-6 {
                        return Err(kerr("degenerate", "corner folds back"));
                    }
                    Ok(BevelRec::Corner(add(m1, m2), den, faces.clone()))
                } else if inside.len() == 1 {
                    let along = sub(mesh.v[inside[0] as usize], p);
                    let u = unit(along)?;
                    let a0 = clip_acos(dot(u, unit(sub(va, p))?));
                    let a1 = clip_acos(dot(u, unit(sub(vb, p))?));
                    let sine = ((a0 + a1) / 2.0).sin();
                    if sine < 1e-6 {
                        return Err(kerr("bevel_too_wide", ""));
                    }
                    Ok(BevelRec::One(u, sine, 0.5 * norm(along), faces.clone()))
                } else {
                    let mut units = Vec::with_capacity(inside.len());
                    for &x in &inside {
                        units.push(unit(sub(mesh.v[x as usize], p))?);
                    }
                    let mut total = units[0];
                    for d in &units[1..] {
                        total = add(total, *d);
                    }
                    if norm(total) < 1e-6 {
                        return Err(kerr("bevel_complex_corner", "edges cancel out"));
                    }
                    let u = div(total, norm(total));
                    let mut lo = dot(u, units[0]);
                    for d in &units[1..] {
                        let x = dot(u, *d);
                        if x < lo {
                            lo = x;
                        }
                    }
                    if lo <= 0.1 {
                        return Err(kerr("bevel_complex_corner", "edges spread too wide"));
                    }
                    let a0 = clip_acos(dot(u, unit(sub(va, p))?));
                    let a1 = clip_acos(dot(u, unit(sub(vb, p))?));
                    let sine = ((a0 + a1) / 2.0).sin();
                    if sine < 1e-6 {
                        return Err(kerr("bevel_too_wide", ""));
                    }
                    let checks =
                        inside.iter().zip(units.iter()).map(|(&x, d)| (*d, 0.5 * norm(sub(mesh.v[x as usize], p)))).collect();
                    Ok(BevelRec::Many(u, sine, checks, faces.clone()))
                }
            })();
            match rec {
                Ok(r) => out.push(r),
                Err(e) => {
                    out.push(BevelRec::Raise(e));
                    return out;
                }
            }
        }
    }
    out
}

pub fn bevel(mesh: &Mesh, selected: &BTreeSet<(i64, i64)>, width: f64, segments: i64, tol: f64, prep: &[BevelRec]) -> KRes<Mesh> {
    let mut verts = mesh.v.clone();
    let mut bent: HashSet<usize> = HashSet::new();
    let mut corner: HashMap<(usize, i64), i64> = HashMap::new();
    let mut sectors: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut middle: HashMap<(i64, i64, i64), i64> = HashMap::new();
    let (mut v, mut p) = (0i64, [0.0f64; 3]);
    for rec in prep {
        let (position, faces) = match rec {
            BevelRec::Raise(e) => return Err(e.clone()),
            BevelRec::Vertex(vv, pp) => {
                v = *vv;
                p = *pp;
                sectors.insert(v, Vec::new());
                continue;
            }
            BevelRec::Corner(mm, den, faces) => (add(p, div(scale(width, *mm), *den)), faces),
            BevelRec::One(u, sine, half, faces) => {
                if width / sine >= *half {
                    return Err(kerr("bevel_too_wide", ""));
                }
                (add(p, scale(width / sine, *u)), faces)
            }
            BevelRec::Many(u, sine, checks, faces) => {
                let position = add(p, scale(width / sine, *u));
                if checks.iter().any(|(d, half)| dot(sub(position, p), *d) >= *half) {
                    return Err(kerr("bevel_too_wide", ""));
                }
                bent.extend(faces.iter().copied());
                (position, faces)
            }
        };
        let new = verts.len() as i64;
        verts.push(position);
        match sectors.get_mut(&v) {
            Some(s) => s.push(new),
            None => return Err(fallback("bevel sector")),
        }
        for &face in faces {
            corner.insert((face, v), new);
        }
    }
    let mut faces: Vec<Vec<i64>> = Vec::with_capacity(mesh.f.len() * 2);
    for (i, face) in mesh.f.iter().enumerate() {
        let moved: Vec<i64> = face.iter().map(|&x| *corner.get(&(i, x)).unwrap_or(&x)).collect();
        let new_points: Vec<P> = moved.iter().map(|&k| verts[k as usize]).collect();
        check_not_inverted(&mesh.points(face), &new_points, "bevel_too_wide")?;
        if bent.contains(&i) && moved.len() > 3 {
            // two-tier: numpy does `(new_points - mean) @ (normal / length)` with BLAS dgemv
            let nrm = newell(&new_points);
            let length = norm(nrm);
            let bad = if length < EPS {
                true
            } else {
                let k = new_points.len() as f64;
                let mut mean = new_points[0];
                for q in &new_points[1..] {
                    mean = add(mean, *q);
                }
                mean = div(mean, k);
                let un = div(nrm, length);
                let mut dev = f64::NEG_INFINITY;
                let mut nan = false;
                for q in &new_points {
                    let r = sub(*q, mean);
                    let x = dot(r, un).abs();
                    let mag = (r[0] * un[0]).abs() + (r[1] * un[1]).abs() + (r[2] * un[2]).abs();
                    if (x - tol).abs() <= BLAS_BAND * mag {
                        return Err(fallback("planar band"));
                    }
                    nan |= x.is_nan();
                    if x > dev {
                        dev = x;
                    }
                }
                !nan && dev > tol
            };
            if bad {
                return Err(kerr("bevel_complex_corner", "face would bend"));
            }
        }
        faces.push(moved);
    }
    let mut mid = |verts: &mut Vec<P>, v: i64, a: i64, b: i64| -> i64 {
        let key = (v, a.min(b), a.max(b));
        if let Some(&m) = middle.get(&key) {
            return m;
        }
        let q = add(add(scale(0.25, verts[a as usize]), scale(0.5, mesh.v[v as usize])), scale(0.25, verts[b as usize]));
        let id = verts.len() as i64;
        verts.push(q);
        middle.insert(key, id);
        id
    };
    let mut owner: HashMap<(i64, i64), usize> = HashMap::new();
    for (i, f) in mesh.f.iter().enumerate() {
        let n = f.len();
        for k in 0..n {
            owner.insert((f[k], f[(k + 1) % n]), i);
        }
    }
    for &(u, v) in selected.iter() {
        let (f, g) = match (owner.get(&(u, v)), owner.get(&(v, u))) {
            (Some(&f), Some(&g)) => (f, g),
            _ => return Err(fallback("bevel owner")),
        };
        let (fu, fv, gu, gv) = match (corner.get(&(f, u)), corner.get(&(f, v)), corner.get(&(g, u)), corner.get(&(g, v))) {
            (Some(&a), Some(&b), Some(&c), Some(&d)) => (a, b, c, d),
            _ => return Err(fallback("bevel corner")),
        };
        if segments == 1 {
            faces.push(vec![fv, fu, gu, gv]);
        } else {
            let mu = mid(&mut verts, u, fu, gu);
            let mv = mid(&mut verts, v, fv, gv);
            faces.push(vec![fv, fu, mu, mv]);
            faces.push(vec![mv, mu, gu, gv]);
        }
    }
    for (&v, ids) in sectors.iter() {
        if ids.len() < 3 {
            continue;
        }
        if segments == 1 {
            faces.push(ids.clone());
        } else {
            let mut lp = Vec::with_capacity(ids.len() * 2);
            for k in 0..ids.len() {
                let a = ids[k];
                lp.push(a);
                let m = mid(&mut verts, v, a, ids[(k + 1) % ids.len()]);
                lp.push(m);
            }
            // sum(verts[k] for k in loop) / len(loop): Python sum starts at 0 (0 + x = x exactly)
            let mut s = add([0.0; 3], verts[lp[0] as usize]); // 0 + -0.0 = +0.0, like Python's sum
            for &k in &lp[1..] {
                s = add(s, verts[k as usize]);
            }
            let centre = verts.len() as i64;
            verts.push(div(s, lp.len() as f64));
            let n = lp.len();
            for k in 0..n {
                faces.push(vec![centre, lp[k], lp[(k + 1) % n]]);
            }
        }
    }
    let by_edge = mesh.edge_faces();
    let mut seams = BTreeSet::new();
    for &(a, b) in mesh.seams.iter() {
        if !selected.contains(&(a, b)) {
            let f = match by_edge.get(&(a, b)) {
                Some(fs) => fs[0],
                None => return Err(fallback("bevel seam")),
            };
            seams.insert(edge(*corner.get(&(f, a)).unwrap_or(&a), *corner.get(&(f, b)).unwrap_or(&b)));
        }
    }
    Ok(Mesh { v: verts, f: faces, seams })
}


// ---------------------------------------------------------------- extrude

/// LAPACK dgelsd (ILP64, Fortran ABI, no hidden string arguments): numpy's own, from the OpenBLAS it ships, set by
/// the Python loader (pz_set_gelsd). np.linalg.lstsq = workspace query + this call; same lib, same protocol, same
/// bytes (60,000 random cases). Unset -> extrude falls back to Python.
type Gelsd = unsafe extern "C" fn(
    *const i64, *const i64, *const i64, *mut f64, *const i64, *mut f64, *const i64, *mut f64, *const f64,
    *mut i64, *mut f64, *const i64, *mut i64, *mut i64,
);
pub static GELSD: AtomicUsize = AtomicUsize::new(0);

/// np.linalg.lstsq(matrix, b, rcond)[0] for an (m, 3) matrix given row by row
fn lstsq3(rows: &[P], b: f64, rcond: f64) -> KRes<P> {
    let addr = GELSD.load(Ordering::Relaxed);
    if addr == 0 {
        return Err(fallback("no lapack"));
    }
    let f: Gelsd = unsafe { std::mem::transmute::<usize, Gelsd>(addr) };
    let m = rows.len() as i64;
    let n = 3i64;
    let nrhs = 1i64;
    let lda = m.max(1);
    let ldb = m.max(n).max(1);
    let mut a = vec![0.0f64; (m * n) as usize]; // Fortran order
    for (i, r) in rows.iter().enumerate() {
        for j in 0..3 {
            a[j * m as usize + i] = r[j];
        }
    }
    let mut bb = vec![0.0f64; ldb as usize];
    for i in 0..m as usize {
        bb[i] = b;
    }
    let mut s = vec![0.0f64; m.min(n).max(1) as usize];
    let mut rank = 0i64;
    let mut info = 0i64;
    let mut wq = 0.0f64;
    let mut iq = 0i64;
    let query = -1i64;
    // the query does not touch a / b; numpy passes its own buffers, so do we
    unsafe {
        f(&m, &n, &nrhs, a.as_mut_ptr(), &lda, bb.as_mut_ptr(), &ldb, s.as_mut_ptr(), &rcond, &mut rank, &mut wq, &query, &mut iq, &mut info);
    }
    if info != 0 {
        return Err(fallback("gelsd query"));
    }
    let lwork = wq as i64; // numpy: (fortran_int)work_size_query
    let mut work = vec![0.0f64; lwork.max(1) as usize];
    let mut iwork = vec![0i64; iq.max(1) as usize];
    unsafe {
        f(&m, &n, &nrhs, a.as_mut_ptr(), &lda, bb.as_mut_ptr(), &ldb, s.as_mut_ptr(), &rcond, &mut rank, work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &mut info);
    }
    if info != 0 {
        return Err(fallback("gelsd did not converge")); // numpy raises LinAlgError: Python reproduces it
    }
    Ok([bb[0], bb[1], bb[2]])
}

/// ops._regions: edge-connected groups, each sorted, in order of their first face in `selected`
fn regions(mesh: &Mesh, selected: &[usize]) -> Vec<Vec<usize>> {
    let chosen: HashSet<usize> = selected.iter().copied().collect();
    let mut neighbours: HashMap<usize, BTreeSet<usize>> = selected.iter().map(|&i| (i, BTreeSet::new())).collect();
    for (_, fs) in mesh.edge_faces().iter() {
        for &a in fs {
            for &b in fs {
                if a != b && chosen.contains(&a) && chosen.contains(&b) {
                    neighbours.get_mut(&a).unwrap().insert(b);
                }
            }
        }
    }
    let mut seen: HashSet<usize> = HashSet::new();
    let mut out = Vec::new();
    for &start in selected {
        if seen.contains(&start) {
            continue;
        }
        let mut group = Vec::new();
        let mut todo = vec![start];
        seen.insert(start);
        while let Some(i) = todo.pop() {
            group.push(i);
            for &j in neighbours[&i].iter() {
                if seen.insert(j) {
                    todo.push(j);
                }
            }
        }
        group.sort_unstable();
        out.push(group);
    }
    out
}

pub fn extrude(mesh: &Mesh, selected: &[usize], distance: f64, region: bool, cfg: &Cfg) -> KRes<Mesh> {
    let mut verts = mesh.v.clone();
    let mut faces = mesh.f.clone();
    let mut owner: HashMap<(i64, i64), usize> = HashMap::new();
    for (i, f) in mesh.f.iter().enumerate() {
        let n = f.len();
        for k in 0..n {
            owner.insert((f[k], f[(k + 1) % n]), i);
        }
    }
    let groups = if region { regions(mesh, selected) } else { selected.iter().map(|&i| vec![i]).collect() };
    for group in &groups {
        let mut normals: BTreeMap<i64, Vec<P>> = BTreeMap::new(); // iterated sorted, like `for v in sorted(normals)`
        for &i in group {
            let n = mesh.normal(i)?;
            for &v in &mesh.f[i] {
                normals.entry(v).or_default().push(n);
            }
        }
        let mut new: HashMap<i64, i64> = HashMap::new();
        for (&v, matrix) in normals.iter() {
            let d = lstsq3(matrix, distance, 1e-6)?;
            // np.abs(matrix @ d - distance).max() > max_res * |distance|: `@` is BLAS dgemv -> guard band
            let thr = cfg.max_res * distance.abs();
            let mut worst = f64::NEG_INFINITY;
            let mut nan = false;
            for r in matrix {
                let x = (dot(*r, d) - distance).abs();
                let mag = (r[0] * d[0]).abs() + (r[1] * d[1]).abs() + (r[2] * d[2]).abs();
                if (x - thr).abs() <= BLAS_BAND * mag {
                    return Err(fallback("residual band"));
                }
                nan |= x.is_nan();
                if x > worst {
                    worst = x;
                }
            }
            if !nan && worst > thr {
                return Err(kerr("opposed_normals", ""));
            }
            if norm(d) > cfg.max_miter * distance.abs() {
                return Err(kerr("miter_limit", ""));
            }
            new.insert(v, verts.len() as i64);
            verts.push(add(mesh.v[v as usize], d));
        }
        let mut directed: HashSet<(i64, i64)> = HashSet::new();
        for &i in group {
            let f = &mesh.f[i];
            let n = f.len();
            for k in 0..n {
                directed.insert((f[k], f[(k + 1) % n]));
            }
        }
        let mut starts: Vec<i64> = directed.iter().filter(|(a, b)| !directed.contains(&(*b, *a))).map(|(a, _)| *a).collect();
        let count = starts.len();
        starts.sort_unstable();
        starts.dedup();
        if starts.len() != count {
            return Err(kerr("pinched_region", "region touches itself at a corner"));
        }
        let ingroup: HashSet<usize> = group.iter().copied().collect();
        for &i in group {
            faces[i] = mesh.f[i].iter().map(|v| new[v]).collect();
        }
        for &i in group {
            let f = &mesh.f[i];
            let n = f.len();
            for k in 0..n {
                let (a, b) = (f[k], f[(k + 1) % n]);
                if directed.contains(&(b, a)) {
                    continue;
                }
                let wall = vec![a, b, new[&b], new[&a]];
                if let Some(&outside) = owner.get(&(b, a)) {
                    if !ingroup.contains(&outside) {
                        let points: Vec<P> = wall.iter().map(|&k| verts[k as usize]).collect();
                        let w = unit(newell(&points))?;
                        if dot(w, mesh.normal(outside)?) < -0.999 {
                            return Err(kerr("fold", "wall lies back on the neighbouring face"));
                        }
                    }
                }
                faces.push(wall);
            }
        }
    }
    if distance < 0.0 && verts.len() > mesh.v.len() {
        let mut low = mesh.v[0];
        let mut high = mesh.v[0];
        for p in &mesh.v[1..] {
            for c in 0..3 {
                if p[c] < low[c] {
                    low[c] = p[c];
                }
                if p[c] > high[c] {
                    high[c] = p[c];
                }
            }
        }
        let slack = cfg.weld;
        for q in &verts[mesh.v.len()..] {
            for c in 0..3 {
                if q[c] < low[c] - slack || q[c] > high[c] + slack {
                    return Err(kerr("pierce", "recess leaves the part's bounding box"));
                }
            }
        }
    }
    Ok(Mesh { v: verts, f: faces, seams: mesh.seams.clone() })
}

// ---------------------------------------------------------------- build._clamped / _apply

pub struct Cfg {
    pub weld: f64,
    pub tol: f64,
    pub cos: f64,
    pub max_res: f64,
    pub max_miter: f64,
}

fn too_wide(code: &str) -> bool {
    code == "inset_too_wide" || code == "bevel_too_wide"
}

/// build._clamped, native side: only the asked width. Too wide -> fallback (the D22 bisection stays Python; under
/// the O1 mask it never runs, and the fallback count must be 0 there).
pub fn clamped<T>(width: f64, run: &dyn Fn(f64) -> KRes<T>) -> KRes<T> {
    match run(width) {
        Err(e) if too_wide(e.code) => Err(fallback("too wide")),
        x => x,
    }
}

/// One op, packed: kind 1 loopcut(axis, a = position) · 2 inset(sel, a = width) · 3 bevel(sel, sel_arg, a = width,
/// segments) · 4 taper(axis, a = factor) · 5 extrude(sel, a = distance, region, inset)
pub struct OpArgs {
    pub kind: i64,
    pub axis: i64,
    pub sel: i64,
    pub sel_arg: i64,
    pub a: f64,
    pub segments: i64,
    pub region: bool,
    pub inset: f64,
}

/// build.apply without finalize -> (mesh, empty-selection no-op?)
pub fn apply(mesh: &Mesh, op: &OpArgs, cfg: &Cfg) -> KRes<(Mesh, bool)> {
    let r = (|| -> KRes<Mesh> {
        match op.kind {
            1 => loopcut(mesh, op.axis as usize, op.a, cfg.weld),
            4 => taper(mesh, op.axis as usize, op.a),
            2 => {
                let chosen = sel_faces(mesh, op.sel, cfg.cos)?;
                let prep = inset_prep(mesh, &chosen);
                clamped(op.a, &|w| inset(mesh, w, &prep).map(|x| x.0))
            }
            3 => {
                let chosen = sel_edges(mesh, op.sel, op.sel_arg, cfg.cos, cfg.weld)?;
                let prep = bevel_prep(mesh, &chosen);
                clamped(op.a, &|w| bevel(mesh, &chosen, w, op.segments, cfg.tol, &prep))
            }
            5 => {
                let chosen = sel_faces(mesh, op.sel, cfg.cos)?;
                if op.inset > 0.0 {
                    let prep = inset_prep(mesh, &chosen);
                    let (m2, inner) = clamped(op.inset, &|w| inset(mesh, w, &prep))?;
                    extrude(&m2, &inner, op.a, op.region, cfg)
                } else {
                    extrude(mesh, &chosen, op.a, op.region, cfg)
                }
            }
            _ => Err(fallback("kind")),
        }
    })();
    match r {
        Err(e) if e.code == "empty_selection" && (op.kind == 2 || op.kind == 3 || op.kind == 5) => Ok((mesh.clone(), true)),
        Err(e) => Err(e),
        Ok(m) => Ok((m, false)),
    }
}
