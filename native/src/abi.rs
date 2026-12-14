//! C ABI for polyzero/native.py (ctypes). Meshes live behind opaque handles, so a parent's mesh is converted once
//! and shared by every child op. Every call returns a status; no panic is reachable from valid input (the loader
//! checks dtype / shape / contiguity; indices are range-checked here).
//!
//! status: 0 ok · 1 kernel error (msg = "code\tdetail") · 2 fallback (msg = why; Python re-runs the op) ·
//!         3 ok, and the op was an empty-selection no-op (build.apply's D22(a) repair) · -1 bad input

use crate::finalize::finalize_mesh;
use crate::kernel::{apply, Cfg, KErr, Mesh, OpArgs, GELSD, P};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

/// Bumped on any change of a signature or of the status / packing contract.
pub const ABI_VERSION: i64 = 1;

#[no_mangle]
pub extern "C" fn pz_abi_version() -> i64 {
    ABI_VERSION
}

/// FNV-1a 64 of src/*.rs (sorted by name, "name\0bytes\0" each), computed by build.rs. The loader recomputes it from
/// the checkout and refuses a library built from other sources.
#[no_mangle]
pub extern "C" fn pz_src_hash() -> u64 {
    env!("PZ_SRC_HASH").parse::<u64>().unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn pz_set_gelsd(addr: usize) {
    GELSD.store(addr, Ordering::Relaxed);
}

unsafe fn write_msg(e: &KErr, msg: *mut u8, cap: i64) {
    if msg.is_null() || cap <= 0 {
        return;
    }
    let text = if e.code == "fallback" { e.detail.clone() } else { format!("{}\t{}", e.code, e.detail) };
    let bytes = text.as_bytes();
    let n = bytes.len().min(cap as usize - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), msg, n);
    *msg.add(n) = 0;
}

fn status_of(e: &KErr) -> i64 {
    if e.code == "fallback" { 2 } else { 1 }
}

/// A new handle from CSR arrays (verts nv*3, offs nf+1, idx offs[nf], seams ns*2). Null on bad input.
///
/// # Safety
/// The pointers must be valid for the sizes above.
#[no_mangle]
pub unsafe extern "C" fn pz_mesh_new(
    nv: i64,
    verts: *const f64,
    nf: i64,
    offs: *const i64,
    idx: *const i64,
    ns: i64,
    seams: *const i64,
) -> *mut Mesh {
    if nv < 0 || nf < 0 || ns < 0 {
        return std::ptr::null_mut();
    }
    let (nv, nf, ns) = (nv as usize, nf as usize, ns as usize);
    let vs = std::slice::from_raw_parts(verts, nv * 3);
    let offs = std::slice::from_raw_parts(offs, nf + 1);
    if offs[0] != 0 || offs.windows(2).any(|w| w[1] < w[0]) {
        return std::ptr::null_mut();
    }
    let idx = std::slice::from_raw_parts(idx, offs[nf] as usize);
    if offs.windows(2).any(|w| w[1] - w[0] < 3) || idx.iter().any(|&i| i < 0 || i as usize >= nv) {
        return std::ptr::null_mut();
    }
    let ss = std::slice::from_raw_parts(seams, ns * 2);
    let v: Vec<P> = (0..nv).map(|i| [vs[3 * i], vs[3 * i + 1], vs[3 * i + 2]]).collect();
    let f: Vec<Vec<i64>> = (0..nf).map(|j| idx[offs[j] as usize..offs[j + 1] as usize].to_vec()).collect();
    let seams: BTreeSet<(i64, i64)> = (0..ns).map(|s| (ss[2 * s], ss[2 * s + 1])).collect();
    Box::into_raw(Box::new(Mesh { v, f, seams }))
}

/// A new handle with h's faces and seams and new vertices (same count). Null on bad input.
///
/// # Safety
/// h is a live handle; verts is valid for nv*3.
#[no_mangle]
pub unsafe extern "C" fn pz_mesh_with_verts(h: *const Mesh, nv: i64, verts: *const f64) -> *mut Mesh {
    if h.is_null() || nv < 0 || (*h).v.len() != nv as usize {
        return std::ptr::null_mut();
    }
    let vs = std::slice::from_raw_parts(verts, nv as usize * 3);
    let v: Vec<P> = (0..nv as usize).map(|i| [vs[3 * i], vs[3 * i + 1], vs[3 * i + 2]]).collect();
    Box::into_raw(Box::new(Mesh { v, f: (*h).f.clone(), seams: (*h).seams.clone() }))
}

/// # Safety
/// h is a handle from this library, freed once.
#[no_mangle]
pub unsafe extern "C" fn pz_mesh_free(h: *mut Mesh) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// sizes = [nv, nf, total face indices, ns]
///
/// # Safety
/// h is a live handle; sizes is valid for 4.
#[no_mangle]
pub unsafe extern "C" fn pz_mesh_sizes(h: *const Mesh, sizes: *mut i64) {
    let m = &*h;
    let s = std::slice::from_raw_parts_mut(sizes, 4);
    s[0] = m.v.len() as i64;
    s[1] = m.f.len() as i64;
    s[2] = m.f.iter().map(|f| f.len() as i64).sum();
    s[3] = m.seams.len() as i64;
}

/// Copy a handle out (sizes from pz_mesh_sizes): verts nv*3, offs nf+1, idx, seams ns*2 (sorted).
///
/// # Safety
/// h is a live handle; the buffers are valid for the sizes pz_mesh_sizes gave.
#[no_mangle]
pub unsafe extern "C" fn pz_mesh_export(h: *const Mesh, verts: *mut f64, offs: *mut i64, idx: *mut i64, seams: *mut i64) {
    let m = &*h;
    let vs = std::slice::from_raw_parts_mut(verts, m.v.len() * 3);
    for (i, p) in m.v.iter().enumerate() {
        vs[3 * i] = p[0];
        vs[3 * i + 1] = p[1];
        vs[3 * i + 2] = p[2];
    }
    let total: usize = m.f.iter().map(|f| f.len()).sum();
    let os = std::slice::from_raw_parts_mut(offs, m.f.len() + 1);
    let is = std::slice::from_raw_parts_mut(idx, total);
    let mut o = 0usize;
    for (j, f) in m.f.iter().enumerate() {
        os[j] = o as i64;
        is[o..o + f.len()].copy_from_slice(f);
        o += f.len();
    }
    os[m.f.len()] = o as i64;
    let ss = std::slice::from_raw_parts_mut(seams, m.seams.len() * 2);
    for (s, e) in m.seams.iter().enumerate() {
        ss[2 * s] = e.0;
        ss[2 * s + 1] = e.1;
    }
}

/// cfg = [weld, planar_tol, selector_cos, extrude_max_residual, extrude_max_miter]
unsafe fn cfg_of(c: *const f64) -> Cfg {
    let c = std::slice::from_raw_parts(c, 5);
    Cfg { weld: c[0], tol: c[1], cos: c[2], max_res: c[3], max_miter: c[4] }
}

/// build._local's step for one op: build.apply + Mesh.finalize + the coincident check. *out = the new handle when
/// the status is 0 or 3. op = [kind, axis, sel, sel_arg, a, segments, region, inset] (see kernel::OpArgs).
///
/// # Safety
/// h is a live handle; op valid for 8, cfg for 5, out for 1, msg for cap bytes.
#[no_mangle]
pub unsafe extern "C" fn pz_apply(h: *const Mesh, op: *const f64, cfg: *const f64, out: *mut *mut Mesh, msg: *mut u8, cap: i64) -> i64 {
    if h.is_null() || op.is_null() || cfg.is_null() || out.is_null() {
        return -1;
    }
    let o = std::slice::from_raw_parts(op, 8);
    let args = OpArgs {
        kind: o[0] as i64,
        axis: o[1] as i64,
        sel: o[2] as i64,
        sel_arg: o[3] as i64,
        a: o[4],
        segments: o[5] as i64,
        region: o[6] != 0.0,
        inset: o[7],
    };
    if !(0..3).contains(&args.axis) || !(0..8).contains(&args.sel) || !(1..=5).contains(&args.kind) {
        return -1;
    }
    let c = cfg_of(cfg);
    let mesh = &*h;
    if mesh.v.is_empty() {
        return 2;
    }
    let r = apply(mesh, &args, &c).and_then(|(m, noop)| finalize_mesh(&m, c.tol, c.weld).map(|f| (f, noop)));
    match r {
        Ok((m, noop)) => {
            *out = Box::into_raw(Box::new(m));
            if noop { 3 } else { 0 }
        }
        Err(e) => {
            write_msg(&e, msg, cap);
            status_of(&e)
        }
    }
}

/// Mesh.finalize + the coincident check on a handle (for ops that stay Python: prim, xform, mirror, array).
///
/// # Safety
/// As pz_apply.
#[no_mangle]
pub unsafe extern "C" fn pz_finalize_h(h: *const Mesh, cfg: *const f64, out: *mut *mut Mesh, msg: *mut u8, cap: i64) -> i64 {
    if h.is_null() || cfg.is_null() || out.is_null() {
        return -1;
    }
    let c = cfg_of(cfg);
    match finalize_mesh(&*h, c.tol, c.weld) {
        Ok(m) => {
            *out = Box::into_raw(Box::new(m));
            0
        }
        Err(e) => {
            write_msg(&e, msg, cap);
            status_of(&e)
        }
    }
}

/// op_wmax on a mesh handle (D52 O1 mask): kind 0 = inset / extrude-inset (faces selector), 1 = bevel (edges).
/// w_top NaN = None. Writes w (status 0) or nothing (status 4 = w_max None: empty selection or a raise).
#[no_mangle]
pub unsafe extern "C" fn pz_wmax(
    h: *const Mesh, kind: i64, sel: i64, sel_arg: i64, cfg: *const f64, w_top: f64, samples: *const f64, ns: i64,
    out_w: *mut f64,
) -> i64 {
    if h.is_null() || cfg.is_null() || out_w.is_null() || ns < 0 || (ns > 0 && samples.is_null()) {
        return -1;
    }
    if !(kind == 0 && (0..8).contains(&sel)) && !(kind == 1 && (0..4).contains(&sel)) {
        return -1;
    }
    let c = cfg_of(cfg);
    let s: &[f64] = if ns > 0 { std::slice::from_raw_parts(samples, ns as usize) } else { &[] };
    let top = if w_top.is_nan() { None } else { Some(w_top) };
    let r = crate::wmax::op_wmax(&*h, kind, sel, sel_arg, &c, top, s);
    match r.w {
        Some(w) => {
            *out_w = w;
            0
        }
        None => 4,
    }
}
