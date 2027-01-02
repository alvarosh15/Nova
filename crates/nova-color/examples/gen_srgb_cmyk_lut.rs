//! Generates `crates/nova-color/src/srgb_to_cmyk_lut.bin`: the precomputed 17x17x17 inverse
//! FOGRA39 Neugebauer LUT (`u16` little-endian `[c, m, y, k]` in `0..=65535`).
//!
//! Run from the workspace root:
//! `cargo run --release -p nova-color --example gen_srgb_cmyk_lut`

#![forbid(unsafe_code)]

use nova_color::cmyk_to_srgb;
use std::fs;
use std::path::Path;

const N: usize = 17;

fn fit_fogra39_cmyk(target: [f64; 3]) -> [u16; 4] {
    if target[0] >= 1.0 - 1e-9 && target[1] >= 1.0 - 1e-9 && target[2] >= 1.0 - 1e-9 {
        return [0; 4];
    }
    if target[0] <= 1e-9 && target[1] <= 1e-9 && target[2] <= 1e-9 {
        return [u16::MAX; 4];
    }
    let c0 = 1.0 - target[0];
    let m0 = 1.0 - target[1];
    let y0 = 1.0 - target[2];
    let k0 = c0.min(m0).min(y0);
    let mut best = [
        (c0 - k0 * 0.5).clamp(0.0, 1.0),
        (m0 - k0 * 0.5).clamp(0.0, 1.0),
        (y0 - k0 * 0.5).clamp(0.0, 1.0),
        k0.clamp(0.0, 1.0),
    ];
    let err = |x: [f64; 4]| -> f64 {
        let got = cmyk_to_srgb(x[0], x[1], x[2], x[3]);
        let dr = got[0] - target[0];
        let dg = got[1] - target[1];
        let db = got[2] - target[2];
        dr * dr + dg * dg + db * db
    };
    let mut best_err = err(best);
    let mut step = 0.25;
    for _ in 0..10 {
        for _ in 0..2 {
            for ch in 0..4 {
                let mut cand_up = best;
                cand_up[ch] = (cand_up[ch] + step).min(1.0);
                let e_up = err(cand_up);
                if e_up < best_err {
                    best = cand_up;
                    best_err = e_up;
                    continue;
                }
                let mut cand_dn = best;
                cand_dn[ch] = (cand_dn[ch] - step).max(0.0);
                let e_dn = err(cand_dn);
                if e_dn < best_err {
                    best = cand_dn;
                    best_err = e_dn;
                }
            }
        }
        step *= 0.5;
        if best_err < 1e-10 {
            break;
        }
    }
    best.map(|v| (v.clamp(0.0, 1.0) * f64::from(u16::MAX)).round() as u16)
}

fn main() {
    let mut bytes = Vec::with_capacity(N * N * N * 4 * 2);
    for ri in 0..N {
        let r = ri as f64 / (N - 1) as f64;
        for gi in 0..N {
            let g = gi as f64 / (N - 1) as f64;
            for bi in 0..N {
                let b = bi as f64 / (N - 1) as f64;
                for v in fit_fogra39_cmyk([r, g, b]) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    let out = Path::new("crates/nova-color/src/srgb_to_cmyk_lut.bin");
    fs::write(out, &bytes).expect("write srgb_to_cmyk_lut.bin");
    println!("Wrote {} bytes to {}", bytes.len(), out.display());
}
