//! Westerlund error-correction tests and joint null resampling.
use super::*;
#[derive(Clone, Copy, Debug)]
pub struct Ecm {
    pub lags: usize,
    pub leads: usize,
    pub bandwidth: usize,
}
#[derive(Clone, Copy, Debug)]
pub enum Bootstrap {
    Block(usize),
    Sieve(usize),
}
#[derive(Debug)]
pub struct Westerlund {
    pub g_tau: f64,
    pub g_alpha: f64,
    pub p_tau: f64,
    pub p_alpha: f64,
}
impl Westerlund {
    pub fn values(&self) -> [f64; 4] {
        [self.g_tau, self.g_alpha, self.p_tau, self.p_alpha]
    }
}
pub fn test(panel: &Panel, settings: Ecm) -> Result<Westerlund> {
    let Ecm {
        lags: p,
        leads: q,
        bandwidth: bw,
    } = settings;
    panel.check(p.max(q).max(bw), 1)?;
    let n = panel.0.len() as f64;
    let (mut gt, mut ga, mut h, mut g, mut s, mut time) = (0., 0., 0., 0., 0., 0.);
    for u in &panel.0 {
        let k = u.x.len();
        let t = u.y.len();
        let d = diff(&u.y);
        let dx = delta(&u.design());
        let first = 2 + k + p;
        let cols = first + k * (1 + p + q);
        if t <= 1 + p + q + cols.max(bw) {
            return Err("insufficient ECM observations");
        }
        let rows = t - 1 - p - q;
        let x = M::from_fn(rows, cols, |i, j| {
            let r = i + p;
            match j {
                0 => u.y[r],
                1 => 1.,
                j if j < 2 + k => u.x[j - 2][r],
                j if j < first => d[r + 1 + k - j],
                _ => dx[(i + (j - first) / k, (j - first) % k)],
            }
        });
        let y = &d[p..p + rows];
        let a = fit(y, &x)?;
        let shock = &a.e + x.columns(first, cols - first) * a.b.rows(first, cols - first);
        let scale = (lrv(center(col(shock.as_slice())).as_slice(), bw)?
            / lrv(center(col(y)).as_slice(), bw)?)
        .sqrt();
        let xx = a.s2 / a.cov[(0, 0)];
        gt += a.tau();
        ga += t as f64 * a.b[0] / scale;
        h += xx;
        g += xx * a.b[0] / scale;
        s += a.s2 / (scale * scale);
        time += t as f64;
    }
    let alpha = g / pos(h)?;
    let result = Westerlund {
        g_tau: gt / n,
        g_alpha: ga / n,
        p_tau: alpha * (h * n / pos(s)?).sqrt(),
        p_alpha: alpha * time / n,
    };
    if !result.values().iter().all(|v| v.is_finite()) {
        return Err("nonfinite ECM statistic");
    }
    Ok(result)
}
struct Generator {
    innov: M<f64>,
    ar: M<f64>,
    initial: M<f64>,
}
impl Generator {
    fn new(u: &Unit, p: usize) -> Result<Self> {
        let d = center(delta(&join(&col(&u.y), &u.design())));
        let (t, k) = d.shape();
        if p >= t || p * k >= t - p {
            return Err("sieve order exceeds sample");
        }
        let mut ar = M::zeros(p * k, k);
        let mut innov = d.rows(p, t - p).into_owned();
        if p > 0 {
            let x = M::from_fn(t - p, k * p, |i, j| d[(i + p - 1 - j / k, j % k)]);
            for j in 0..k {
                let a = fit(innov.column(j).as_slice(), &x)?;
                ar.set_column(j, &a.b);
                innov.set_column(j, &a.e)
            }
            // First block row is [A1 ... Ap]. Lower blocks shift lagged changes.
            let mut companion = M::zeros(p * k, p * k);
            companion.rows_mut(0, k).copy_from(&ar.transpose());
            for i in k..p * k {
                companion[(i, i - k)] = 1.;
            }
            let schur = nalgebra::linalg::Schur::try_new(companion, f64::EPSILON, 10000)
                .ok_or("sieve stability check did not converge")?;
            if schur
                .complex_eigenvalues()
                .iter()
                .any(|v| !v.norm().is_finite() || v.norm() >= 1.)
            {
                return Err("nonstationary sieve VAR in differences");
            }
        }
        Ok(Self {
            innov: center(innov),
            ar,
            initial: d.rows(0, p).into_owned(),
        })
    }
    fn sample(&self, indices: &[usize], u: &mut Unit, d: &mut M<f64>) -> Result<()> {
        let p = self.initial.nrows();
        let k = self.innov.ncols();
        if p > 0 {
            d.rows_mut(0, p).copy_from(&self.initial);
            for (i, &r) in indices.iter().enumerate() {
                for j in 0..k {
                    let mut v = self.innov[(r, j)];
                    for l in 0..self.ar.nrows() {
                        v += self.ar[(l, j)] * d[(i + p - 1 - l / k, l % k)]
                    }
                    d[(i + p, j)] = v
                }
            }
        }
        for (j, series) in std::iter::once(&mut u.y).chain(&mut u.x).enumerate() {
            series[0] = 0.;
            for i in 0..series.len() - 1 {
                let change = if p == 0 {
                    self.innov[(indices[i], j)]
                } else {
                    d[(i, j)]
                };
                series[i + 1] = series[i] + change;
                if !series[i + 1].is_finite() {
                    return Err("nonfinite bootstrap series");
                }
            }
        }
        Ok(())
    }
}
/// The returned array contains lower-tail probabilities in values() order.
pub fn bootstrap(
    panel: &Panel,
    settings: Ecm,
    method: Bootstrap,
    draws: usize,
    seed: u64,
) -> Result<(Westerlund, [f64; 4])> {
    let panel = panel.common()?;
    let observed = test(&panel, settings)?;
    let target = observed.values();
    let (block, p) = match method {
        Bootstrap::Block(b) => (b, 0),
        Bootstrap::Sieve(r) => (1, r),
    };
    if draws == 0 || block == 0 || block >= panel.0[0].y.len() - 1 {
        return Err("invalid draws or block length");
    }
    let generators = panel
        .0
        .iter()
        .map(|u| Generator::new(u, p))
        .collect::<Result<Vec<_>>>()?;
    let t = generators[0].innov.nrows();
    let counts = (0..draws)
        .into_par_iter()
        .map_init(
            || {
                let cols = if p == 0 {
                    0
                } else {
                    generators[0].innov.ncols()
                };
                (vec![0; t], panel.clone(), M::zeros(t + p, cols))
            },
            |(indices, sample, scratch), i| -> Result<[usize; 4]> {
                let mut rng = Random(seed.wrapping_add(i as u64));
                for run in indices.chunks_mut(block) {
                    let start = (rng.draw() * t as f64) as usize;
                    for (j, index) in run.iter_mut().enumerate() {
                        *index = (start + j) % t;
                    }
                }
                for (generator, unit) in generators.iter().zip(&mut sample.0) {
                    generator.sample(indices, unit, scratch)?;
                }
                let v = test(sample, settings)?.values();
                Ok(std::array::from_fn(|j| usize::from(v[j] <= target[j])))
            },
        )
        .try_reduce(|| [0; 4], |a, b| Ok(std::array::from_fn(|i| a[i] + b[i])))?;
    Ok((
        observed,
        counts.map(|v| (v as f64 + 1.) / (draws as f64 + 1.)),
    ))
}
