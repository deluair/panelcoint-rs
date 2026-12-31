//! Panel time series. Each unit occupies contiguous, equally spaced dates.
use nalgebra::{DMatrix as M, DVector as V};
use rayon::prelude::*;
pub mod cointegration;
pub mod diagnostics;
pub mod ecm;
pub mod input;
pub mod longrun;
pub mod roots;
pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Debug)]
pub struct Unit {
    pub start: i32,
    pub y: Vec<f64>,
    pub x: Vec<Vec<f64>>,
}
#[derive(Debug, Clone)]
pub struct Panel(Vec<Unit>);
impl Panel {
    pub fn new(units: Vec<Unit>) -> Result<Self> {
        if units.len() < 2 {
            return Err("need at least two units");
        }
        for u in &units {
            if u.y.len() < 8
                || u.x.len() != units[0].x.len()
                || u.x.iter().any(|x| x.len() != u.y.len())
                || u.y
                    .iter()
                    .chain(u.x.iter().flatten())
                    .any(|v| !v.is_finite())
                || u.start as i64 + u.y.len() as i64 > i32::MAX as i64
            {
                return Err("invalid dimensions, date range or nonfinite data");
            }
        }
        Ok(Self(units))
    }
    pub fn units(&self) -> &[Unit] {
        &self.0
    }
    fn common(&self) -> Result<Self> {
        let a = self.0.iter().map(|u| u.start).max().unwrap();
        let b = self.0.iter().map(Unit::end).min().unwrap();
        if b as i64 - (a as i64) < 8 {
            return Err("insufficient common dates");
        }
        Self::new(
            self.0
                .iter()
                .map(|u| {
                    let cut = |x: &Vec<f64>| {
                        x[u.start.abs_diff(a) as usize..u.start.abs_diff(b) as usize].to_vec()
                    };
                    Unit {
                        start: a,
                        y: cut(&u.y),
                        x: u.x.iter().map(cut).collect(),
                    }
                })
                .collect(),
        )
    }
    fn check(&self, p: usize, k: usize) -> Result<()> {
        if self.0[0].x.len() < k || self.0.iter().any(|u| p >= u.y.len() - 3) {
            return Err("missing regressors or excessive lag/bandwidth");
        }
        Ok(())
    }
}
impl Unit {
    fn end(&self) -> i32 {
        (self.start as i64 + self.y.len() as i64) as i32
    }
    fn design(&self) -> M<f64> {
        M::from_fn(self.y.len(), self.x.len(), |i, j| self.x[j][i])
    }
}
fn diff(x: &[f64]) -> Vec<f64> {
    x.windows(2).map(|w| w[1] - w[0]).collect()
}
fn center(mut x: M<f64>) -> M<f64> {
    for mut c in x.column_iter_mut() {
        let origin = c[0];
        c.add_scalar_mut(-origin);
        let m = c.mean();
        c.add_scalar_mut(-m);
    }
    x
}
fn delta(x: &M<f64>) -> M<f64> {
    x.rows(1, x.nrows() - 1) - x.rows(0, x.nrows() - 1)
}
fn join(x: &M<f64>, y: &M<f64>) -> M<f64> {
    M::from_fn(x.nrows(), x.ncols() + y.ncols(), |i, j| {
        if j < x.ncols() {
            x[(i, j)]
        } else {
            y[(i, j - x.ncols())]
        }
    })
}
fn col(x: &[f64]) -> M<f64> {
    M::from_column_slice(x.len(), 1, x)
}
fn pos(x: f64) -> Result<f64> {
    if x.is_finite() && x > 0. {
        Ok(x)
    } else {
        Err("degenerate variance or denominator")
    }
}
struct Fit {
    b: V<f64>,
    e: V<f64>,
    s2: f64,
    cov: M<f64>,
}
fn fit(y: &[f64], x: &M<f64>) -> Result<Fit> {
    let (n, k) = x.shape();
    if n <= k || k == 0 || n != y.len() {
        return Err("insufficient regression observations");
    }
    // Scale first so that rank decisions do not depend on units of measurement.
    let mut design = x.clone();
    let mut scales = V::zeros(k);
    for (j, mut c) in design.column_iter_mut().enumerate() {
        scales[j] = pos(c.amax())?;
        c /= scales[j];
    }
    let (q, r, pivots) = design.col_piv_qr().unpack();
    for j in 0..k {
        if r[(j, j)].abs() <= 1e-12 * r[(0, 0)].abs() {
            return Err("rank deficient design");
        }
    }
    let mut ri = r
        .solve_upper_triangular(&M::identity(k, k))
        .ok_or("singular regression")?;
    pivots.inv_permute_rows(&mut ri);
    for (mut row, scale) in ri.row_iter_mut().zip(scales.iter()) {
        row /= *scale;
    }
    let y = V::from_column_slice(y);
    let b = &ri * (q.transpose() * &y);
    let scale = y.norm();
    let e = y - x * &b;
    let rss = e.norm_squared();
    if rss.sqrt() <= scale * (n as f64) * f64::EPSILON {
        return Err("no residual variation above rounding error");
    }
    let s2 = pos(rss / (n - k) as f64)?;
    let cov = &ri * ri.transpose() * s2;
    if !cov.iter().chain(b.iter()).all(|v| v.is_finite()) || cov.diagonal().min() <= 0. {
        return Err("nonfinite or underflowed regression");
    }
    Ok(Fit { b, e, s2, cov })
}
fn hac(z: &M<f64>, bw: usize) -> (M<f64>, M<f64>) {
    let n = z.nrows();
    let g = z.transpose() * z / n as f64;
    let mut d = g.clone();
    for j in 1..=bw.min(n - 1) {
        d += z.rows(j, n - j).transpose()
            * z.rows(0, n - j)
            * ((1. - j as f64 / (bw + 1) as f64) / n as f64)
    }
    (&d + d.transpose() - g, d)
}
fn lrv(x: &[f64], bw: usize) -> Result<f64> {
    if bw >= x.len() {
        return Err("bandwidth exceeds sample");
    }
    let mut sum = diagnostics::dot(x, x);
    for j in 1..=bw {
        let weight = 1. - j as f64 / (bw + 1) as f64;
        sum += 2. * weight * diagnostics::dot(&x[j..], &x[..x.len() - j]);
    }
    pos(sum / x.len() as f64)
}
struct Random(u64);
impl Random {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn walk(&mut self, n: usize) -> Vec<f64> {
        let mut y = 0.;
        (0..n)
            .map(|_| {
                y += (-2. * self.draw().ln()).sqrt() * (std::f64::consts::TAU * self.draw()).cos();
                y
            })
            .collect()
    }
}
fn fisher(p: impl Iterator<Item = f64>) -> f64 {
    -2. * p.map(f64::ln).sum::<f64>()
}
