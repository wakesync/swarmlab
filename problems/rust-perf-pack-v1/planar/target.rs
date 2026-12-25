// Deinterleave four channels: concatenate words at indices congruent to 0,1,2,3 modulo four, preserving channel order.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let q = a.len().div_ceil(4);
    let mut w = Vec::with_capacity(q);
    let mut x = Vec::with_capacity(q);
    let mut y = Vec::with_capacity(q);
    let mut z = Vec::with_capacity(q);
    let c = a.chunks_exact(4);
    let r = c.remainder();
    for c in c {
        w.push(c[0]);
        x.push(c[1]);
        y.push(c[2]);
        z.push(c[3]);
    }
    if !r.is_empty() {
        w.push(r[0]);
    }
    if r.len() > 1 {
        x.push(r[1]);
    }
    if r.len() > 2 {
        y.push(r[2]);
    }
    [w, x, y, z].concat()
}
