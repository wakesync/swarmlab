// Each header gives payload length in low four bits. Emit wrapping payload sum per complete record, skip incomplete tail.
const MASKS: [[u32; 16]; 16] = {
    let mut m = [[0; 16]; 16];
    let mut n = 0;
    while n < 16 {
        let mut i = 0;
        while i < n {
            m[n][i] = u32::MAX;
            i += 1;
        }
        n += 1;
    }
    m
};
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() / 8);
    let mut r = a;
    while let Some((&h, t)) = r.split_first() {
        let n = (h & 15) as usize;
        if t.len() < n {
            break;
        }
        let sum = if t.len() >= 16 {
            let mask = &MASKS[n];
            let mut acc = [0u32; 4];
            for j in 0..4 {
                for k in 0..4 {
                    let i = 4 * j + k;
                    acc[k] = acc[k].wrapping_add(t[i] & mask[i]);
                }
            }
            acc.into_iter().fold(0, u32::wrapping_add)
        } else {
            t[..n].iter().copied().fold(0, u32::wrapping_add)
        };
        out.push(sum);
        r = &t[n..];
    }
    out
}
