use panelcoint_core::diagnostics::{normalized, rolling_df};
use std::{hint::black_box, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let data = std::fs::read("target/rows.bin").unwrap();
    let x: Vec<_> = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    let t: usize = args[1].parse().unwrap();
    let w: usize = args[2].parse().unwrap();
    let iters: usize = args[3].parse().unwrap();
    let mut out = vec![0.; if w == 0 { 2 } else { x.len() / t * (t - w + 1) }];
    for i in 0..12 {
        let now = Instant::now();
        for _ in 0..iters {
            let input = black_box(x.as_slice());
            if w == 0 {
                let d = normalized(input, t).unwrap();
                out.copy_from_slice(&[d.cd, d.lm]);
            } else {
                rolling_df(input, t, w, &mut out).unwrap();
            }
            black_box(&out);
        }
        let ns = now.elapsed().as_nanos() as f64 / iters as f64;
        if i >= 3 {
            println!("{ns}");
        }
    }
    let bytes: Vec<_> = out.iter().flat_map(|v| v.to_ne_bytes()).collect();
    std::fs::write("target/output.bin", bytes).unwrap();
}
