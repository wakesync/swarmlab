// Return all unsigned 32-bit keys in ascending order, retaining duplicates.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut hist = [[0usize; 256]; 4];
    for &x in a {
        for k in 0..4 {
            hist[k][x.to_le_bytes()[k] as usize] += 1;
        }
    }
    let mut v = a.to_vec();
    let mut t = vec![0; v.len()];
    for (k, h) in hist.iter_mut().enumerate() {
        let mut pos = 0;
        for p in h.iter_mut() {
            let n = *p;
            *p = pos;
            pos += n;
        }
        for &x in &v {
            let p = &mut h[x.to_le_bytes()[k] as usize];
            t[*p] = x;
            *p += 1;
        }
        core::mem::swap(&mut v, &mut t);
    }
    v
}
