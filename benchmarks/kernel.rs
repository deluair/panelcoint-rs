use panelcoint_core::diagnostics::normalized;
use std::{hint::black_box, time::Instant};
fn main() {
    let data = std::fs::read("target/rows.bin").unwrap();
    let x: Vec<_> = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    for i in 0..12 {
        let now = Instant::now();
        let mut d = None;
        for _ in 0..100 {
            d = Some(black_box(normalized(black_box(&x), 64).unwrap()))
        }
        let ns = now.elapsed().as_nanos() as f64 / 100.;
        let d = d.unwrap();
        if i >= 3 {
            println!("{} {:.17} {:.17}", ns, d.cd, d.lm)
        }
    }
}
