//! Exact float64 helpers for the generator report's hidden-geometry check (D56).
//! Keep each 3-term reduction in NumPy's order, with separately rounded multiplies and adds.

type Point = [f64; 3];

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Point, s: f64) -> Point {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: Point, b: Point) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Fill the NumPy winding expression's three point-relative vertices, their lengths and b × c.
/// NumPy still computes all einsums, atan2 and the final reduction on the original array shapes.
///
/// # Safety
/// Input pointers have lengths m and n in Point and [Point;3]. The output pointers respectively
/// address four disjoint arrays of m*n Points and three disjoint arrays of m*n doubles.
#[no_mangle]
pub unsafe extern "C" fn pz_hidden_winding_vectors(
    m: usize,
    n: usize,
    points: *const Point,
    triangles: *const [Point; 3],
    vectors: *const *mut Point,
    lengths: *const *mut f64,
) {
    let points = std::slice::from_raw_parts(points, m);
    let triangles = std::slice::from_raw_parts(triangles, n);
    let v = std::slice::from_raw_parts(vectors, 4);
    let len = std::slice::from_raw_parts(lengths, 3);
    for (i, &p) in points.iter().enumerate() {
        for (j, &[x, y, z]) in triangles.iter().enumerate() {
            let k = i * n + j;
            let a = sub(x, p);
            let b = sub(y, p);
            let c = sub(z, p);
            *v[0].add(k) = a;
            *v[1].add(k) = b;
            *v[2].add(k) = c;
            *v[3].add(k) = cross(b, c);
            *len[0].add(k) = dot(a, a).sqrt();
            *len[1].add(k) = dot(b, b).sqrt();
            *len[2].add(k) = dot(c, c).sqrt();
        }
    }
}

struct Segment {
    a: Point,
    delta: Point,
    length_sq: f64,
}

impl Segment {
    fn new(a: Point, b: Point) -> Self {
        let delta = sub(b, a);
        Self { a, delta, length_sq: dot(delta, delta).max(1e-30) }
    }

    fn inside(&self, foot: Point, normal: Point) -> bool {
        dot(cross(self.delta, sub(foot, self.a)), normal) >= 0.0
    }

    fn distance_sq(&self, p: Point) -> f64 {
        let t = (dot(sub(p, self.a), self.delta) / self.length_sq).clamp(0.0, 1.0);
        let offset = sub(p, add(self.a, scale(self.delta, t)));
        dot(offset, offset)
    }
}

struct Triangle {
    edges: [Segment; 3],
    normal: Point,
    normal_sq: f64,
    normal_len: f64,
}

impl Triangle {
    fn new([a, b, c]: [Point; 3]) -> Self {
        let edges = [Segment::new(a, b), Segment::new(b, c), Segment::new(c, a)];
        let normal = cross(edges[0].delta, sub(c, a));
        let normal_sq = dot(normal, normal).max(1e-30);
        Self { edges, normal, normal_sq, normal_len: normal_sq.sqrt() }
    }

    fn distance(&self, p: Point) -> (f64, bool) {
        let numerator = dot(sub(p, self.edges[0].a), self.normal);
        let offset = scale(self.normal, numerator).map(|x| x / self.normal_sq);
        let foot = sub(p, offset);
        if self.edges.iter().all(|edge| edge.inside(foot, self.normal)) {
            ((numerator / self.normal_len).abs(), true)
        } else {
            // Distances are finite and nonnegative, and sqrt is monotone. One sqrt gives the same minimum.
            let [a, b, c] = self.edges.each_ref().map(|edge| edge.distance_sq(p));
            (a.min(b).min(c).sqrt(), false)
        }
    }
}

/// Compute the reference distances and over-face flags. Caller bounds the finite inputs to avoid overflow.
///
/// # Safety
/// Input pointers have lengths m and n in Point and [Point;3]. Each output has m*n entries.
#[no_mangle]
pub unsafe extern "C" fn pz_hidden_distances(
    m: usize,
    n: usize,
    points: *const Point,
    triangles: *const [Point; 3],
    distances: *mut f64,
    inside: *mut u8,
) {
    let points = std::slice::from_raw_parts(points, m);
    let triangles = std::slice::from_raw_parts(triangles, n);
    let triangles: Vec<_> = triangles.iter().copied().map(Triangle::new).collect();
    for (i, &p) in points.iter().enumerate() {
        for (j, tri) in triangles.iter().enumerate() {
            let (distance, over) = tri.distance(p);
            let k = i * n + j;
            *distances.add(k) = distance;
            *inside.add(k) = u8::from(over);
        }
    }
}
