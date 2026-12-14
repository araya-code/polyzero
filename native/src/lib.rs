//! PolyZero D52 O2 prototype: search-only native hot path. C ABI, loaded with ctypes (polyzero/native.py).
//! Every function mirrors a Python reference op by op (same IEEE operations in the same order, no FMA, no
//! fast-math); the Python path stays the reference and the fallback (D52 9(i), 9(ii)).

mod finalize;
mod raster;

pub use finalize::*;
pub use raster::*;
