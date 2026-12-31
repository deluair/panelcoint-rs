//! Intercept-only tests, fixed or data-selected lag orders and Bartlett bandwidths.
use super::*;
#[derive(Debug)]
pub struct Roots {
    pub llc: f64,
    pub llc_raw: f64,
    pub ips: f64,
    pub t_bar: f64,
    pub breitung: f64,
    pub fisher_adf: f64,
    pub fisher_pp: f64,
    pub hadri: f64,
    pub adf: Vec<f64>,
    pub pp: Vec<f64>,
}
pub(crate) fn adf(y: &[f64], p: usize, constant: bool) -> Result<Fit> {
    adf_fit(y, &diff(y), p, constant)
}

fn adf_fit(y: &[f64], d: &[f64], p: usize, constant: bool) -> Result<Fit> {
    if p >= d.len() || d.len() - p <= 1 + p + constant as usize {
        return Err("insufficient ADF observations");
    }
    let origin = if constant { y[p] } else { 0. };
    let x = M::from_fn(d.len() - p, 1 + p + constant as usize, |i, j| match j {
        0 => y[i + p] - origin,
        j if j <= p => d[i + p - j],
        _ => 1.,
    });
    fit(&d[p..], &x)
}

#[derive(Debug, Copy, Clone)]
pub enum Criterion {
    Aic,
    Bic,
}

#[derive(Debug)]
pub struct LagSelection {
    pub lag: usize,
    /// Gaussian criterion on the common comparison sample.
    pub criterion: f64,
    /// Intercept ADF t statistic after refitting the selected regression.
    pub adf: f64,
    pub observations: usize,
}

// Keep columns nested. One Householder QR supplies all residual sums of
// squares as trailing sums of (Q' Δy)^2, without subtracting fitted sums.
fn choose(y: &[f64], d: &[f64], max: usize, rule: Criterion) -> Result<(usize, f64)> {
    if max >= d.len() || d.len() - max <= max + 2 {
        return Err("insufficient observations at maximum ADF lag");
    }
    let n = d.len() - max;
    let mut x = M::from_fn(n, max + 2, |i, j| match j {
        0 => 1.,
        1 => y[i + max] - y[max],
        _ => d[i + max + 1 - j],
    });
    for mut col in x.column_iter_mut() {
        let scale = pos(col.norm())?;
        col /= scale;
    }
    let qr = x.qr();
    if qr.r().diagonal().iter().any(|v| v.abs() <= 1e-12) {
        return Err("rank deficient ADF lag search");
    }
    let mut response = V::from_column_slice(&d[max..]);
    qr.q_tr_mul(&mut response);
    let mut rss = pos(response.rows(max + 2, n - max - 2).norm_squared())?;
    let count = n as f64;
    let penalty = match rule {
        Criterion::Aic => 2.,
        Criterion::Bic => count.ln(),
    };
    let mut best = (0, f64::INFINITY);
    for lag in (0..=max).rev() {
        let ic = count * (1. + std::f64::consts::TAU.ln() + pos(rss / count)?.ln())
            + penalty * (lag + 2) as f64;
        if ic <= best.1 {
            best = (lag, ic);
        }
        rss += response[lag + 1].powi(2);
    }
    Ok(best)
}

/// Select a separate lag for each unit over 0..=max using a common
/// within-unit time window. Refit using all available selected-lag dates.
pub fn select_adf(panel: &Panel, max: usize, rule: Criterion) -> Result<Vec<LagSelection>> {
    panel.check(max, 0)?;
    panel
        .units()
        .iter()
        .map(|u| {
            let d = diff(&u.y);
            let (lag, criterion) = choose(&u.y, &d, max, rule)?;
            Ok(LagSelection {
                lag,
                criterion,
                adf: adf_fit(&u.y, &d, lag, true)?.tau(),
                observations: d.len() - lag,
            })
        })
        .collect()
}

impl Fit {
    pub(crate) fn tau(&self) -> f64 {
        self.b[0] / self.cov[(0, 0)].sqrt()
    }
}
fn pp_stat(df: &Fit, bw: usize) -> Result<f64> {
    let t = df.e.len() as f64;
    let g = df.e.norm_squared() / t;
    let w = lrv(df.e.as_slice(), bw)?;
    let pp = (g / w).sqrt() * df.tau() - 0.5 * (w - g) * t * (df.cov[(0, 0)] / (df.s2 * w)).sqrt();
    if !pp.is_finite() {
        return Err("nonfinite PP statistic");
    }
    Ok(pp)
}

struct Calibration {
    adf: Vec<f64>,
    pp: Vec<f64>,
    mean: f64,
    variance: f64,
}

fn tail(sorted: &[f64], value: f64) -> f64 {
    (1. + sorted.partition_point(|x| *x <= value) as f64) / (1. + sorted.len() as f64)
}

fn calibrate(
    t: usize,
    max: usize,
    rule: Option<Criterion>,
    bw: usize,
    draws: usize,
    seed: u64,
) -> Result<Calibration> {
    let samples = (0..draws)
        .into_par_iter()
        .map(|i| {
            let y = Random(seed.wrapping_add(i as u64)).walk(t);
            let d = diff(&y);
            let lag = match rule {
                Some(c) => choose(&y, &d, max, c)?.0,
                None => max,
            };
            let df = adf_fit(&y, &d, 0, true)?;
            let tau = if lag == 0 {
                df.tau()
            } else {
                adf_fit(&y, &d, lag, true)?.tau()
            };
            Ok((tau, pp_stat(&df, bw)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut adf, mut pp): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
    let mean = adf.iter().sum::<f64>() / draws as f64;
    let variance = pos(adf.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (draws - 1) as f64)?;
    adf.sort_unstable_by(f64::total_cmp);
    pp.sort_unstable_by(f64::total_cmp);
    Ok(Calibration {
        adf,
        pp,
        mean,
        variance,
    })
}
// Levin, Lin & Chu (2002), Table 2, individual intercepts.
fn llc_moments(t: f64) -> (f64, f64) {
    let table = [
        (25, -0.554, 0.919),
        (30, -0.546, 0.889),
        (35, -0.541, 0.867),
        (40, -0.537, 0.850),
        (45, -0.533, 0.837),
        (50, -0.531, 0.826),
        (60, -0.527, 0.810),
        (70, -0.524, 0.798),
        (80, -0.521, 0.789),
        (90, -0.520, 0.782),
        (100, -0.518, 0.776),
        (250, -0.509, 0.742),
    ];
    // The final row is the infinite-T limit. Interpolate in 1/T above 250.
    if t > 250. {
        let (_, mu, sd) = table[table.len() - 1];
        let f = 250. / t;
        return (-0.500 + f * (mu + 0.500), 0.707 + f * (sd - 0.707));
    }
    let t = t.max(25.);
    let i = table.partition_point(|row| (row.0 as f64) < t).max(1);
    let (a, m, s) = table[i - 1];
    let (b, u, v) = table[i];
    let f = (t - a as f64) / (b - a) as f64;
    (m + f * (u - m), s + f * (v - s))
}
/// Gaussian null calibration is shared across units of the same length.
pub fn first(pan: &Panel, p: usize, bw: usize, draws: usize, seed: u64) -> Result<Roots> {
    Ok(first_impl(pan, p, None, bw, draws, seed)?.0)
}

/// Repeat the order search in each Gaussian draw for IPS and Fisher ADF.
pub fn first_auto(
    pan: &Panel,
    max: usize,
    rule: Criterion,
    bw: usize,
    draws: usize,
    seed: u64,
) -> Result<(Roots, Vec<LagSelection>)> {
    first_impl(pan, max, Some(rule), bw, draws, seed)
}

fn first_impl(
    pan: &Panel,
    max: usize,
    rule: Option<Criterion>,
    bw: usize,
    draws: usize,
    seed: u64,
) -> Result<(Roots, Vec<LagSelection>)> {
    pan.check(max.max(bw), 0)?;
    let mut selected = vec![];
    if draws < 2 {
        return Err("need multiple null draws");
    }
    let mut cache = std::collections::BTreeMap::new();
    let n = pan.0.len() as f64;
    let (mut xx, mut xy, mut yy, mut obs, mut ratios) = (0., 0., 0., 0., 0.);
    let (mut ips, mut iv, mut bx, mut bv, mut lm) = (0., 0., 0., 0., 0.);
    let (mut ts, mut pp, mut pa, mut pb) = (vec![], vec![], vec![], vec![]);
    for u in &pan.0 {
        let y = &u.y;
        let t = y.len();
        let d = diff(y);
        let (p, ic) = match rule {
            Some(c) => choose(y, &d, max, c)?,
            None => (max, 0.),
        };
        let a = adf_fit(y, &d, p, true)?;
        let tau = a.tau();
        if rule.is_some() {
            selected.push(LagSelection {
                lag: p,
                criterion: ic,
                adf: tau,
                observations: d.len() - p,
            });
        }
        let unit_pp = if p == 0 {
            pp_stat(&a, bw)?
        } else {
            pp_stat(&adf_fit(y, &d, 0, true)?, bw)?
        };
        let null = match cache.entry(t) {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(calibrate(t, max, rule, bw, draws, seed)?)
            }
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
        };
        ips += tau - null.mean;
        iv += null.variance;
        // LLC (2002), eqs. 3-8. Normalize by RSS / T_i, not the
        // degrees-of-freedom adjusted ADF covariance scale.
        let effective = (t - p - 1) as f64;
        let innovation = pos(a.e.norm_squared() / effective)?;
        ratios += (lrv(center(col(&d)).as_slice(), bw)? / innovation).sqrt();
        let precision = a.s2 / pos(a.cov[(0, 0)])? / innovation;
        xx += precision;
        xy += a.b[0] * precision;
        yy += effective + a.b[0].powi(2) * precision;
        obs += effective;
        ts.push(tau);
        pp.push(unit_pp);
        pa.push(tail(&null.adf, tau));
        pb.push(tail(&null.pp, unit_pp));
        // Forward orthogonal deviations after AR filtering.
        let mut z = d[p..].to_vec();
        if p > 0 {
            let x = M::from_fn(z.len(), p, |i, j| d[i + p - 1 - j]);
            z = fit(&z, &x)?.e.as_slice().to_vec()
        }
        let scale = pos(z.iter().map(|x| x * x).sum::<f64>() / z.len() as f64)?;
        let mut level = 0.;
        let mut future = z.iter().sum::<f64>();
        for (i, &v) in z[..z.len() - 1].iter().enumerate() {
            future -= v;
            let r = (z.len() - 1 - i) as f64;
            bx += level * (v - future / r) * (r / (r + 1.)).sqrt() / scale;
            bv += level * level / scale;
            level += v
        }
        let e = center(col(y));
        let mut sum = 0.;
        let ss = e
            .iter()
            .map(|v| {
                sum += v;
                sum * sum
            })
            .sum::<f64>();
        lm += ss / (t as f64).powi(2) / lrv(e.as_slice(), bw)?;
    }
    let s2 = pos((yy - xy * xy / xx) / obs)?;
    let (mean, sd) = llc_moments(obs / n);
    let bias = obs * (ratios / n) * mean;
    Ok((
        Roots {
            llc_raw: xy / (xx * s2).sqrt(),
            llc: (xy - bias) / pos(xx * s2)?.sqrt() / sd,
            ips: ips / pos(iv)?.sqrt(),
            t_bar: ts.iter().sum::<f64>() / n,
            breitung: bx / pos(bv)?.sqrt(),
            hadri: (lm - n / 6.) / (n / 45.).sqrt(),
            fisher_adf: fisher(pa.into_iter()),
            fisher_pp: fisher(pb.into_iter()),
            adf: ts,
            pp,
        },
        selected,
    ))
}
#[derive(Debug)]
pub struct Cips {
    pub cips: f64,
    pub cadf: Vec<f64>,
}
pub fn cips(panel: &Panel, p: usize) -> Result<Cips> {
    let a = panel.common()?;
    a.check(p, 0)?;
    let n = a.0.len();
    let t = a.0[0].y.len();
    if t - p - 1 <= 4 + 2 * p {
        return Err("insufficient CADF observations");
    }
    let avg: Vec<_> = (0..t)
        .map(|i| a.0.iter().map(|u| u.y[i]).sum::<f64>() / n as f64)
        .collect();
    let da = diff(&avg);
    let mut cadf = vec![];
    for u in &a.0 {
        let d = diff(&u.y);
        let x = M::from_fn(t - p - 1, 4 + 2 * p, |i, j| match j {
            0 => u.y[i + p] - u.y[p],
            1 => 1.,
            2 => avg[i + p] - avg[p],
            j if j <= 3 + p => da[i + p + 3 - j],
            _ => d[i + 2 * p + 3 - j],
        });
        cadf.push(fit(&d[p..], &x)?.tau())
    }
    Ok(Cips {
        cips: cadf.iter().sum::<f64>() / n as f64,
        cadf,
    })
}
#[derive(Debug)]
pub struct Panic {
    pub factors: M<f64>,
    pub idiosyncratic: M<f64>,
    pub factor_adf: Vec<f64>,
    pub individual_adf: Vec<f64>,
    pub fisher: f64,
    pub standardized: f64,
}
pub fn panic_test(panel: &Panel, p: usize, r: usize, draws: usize, seed: u64) -> Result<Panic> {
    let a = panel.common()?;
    a.check(p, 0)?;
    let n = a.0.len();
    let t = a.0[0].y.len();
    if r == 0 || r >= n.min(t - 1) || draws < 2 || t - p - 1 <= p + 2 {
        return Err("invalid factor count, lag or draws");
    }
    let z = delta(&M::from_fn(t, n, |i, j| a.0[j].y[i]));
    if !z.iter().all(|v| v.is_finite()) {
        return Err("nonfinite PANIC differences");
    }
    let sv = z
        .clone()
        .try_svd(true, false, f64::EPSILON, 10_000)
        .ok_or("PANIC SVD failed to converge")?;
    if sv.singular_values[r] <= 1e-12 * sv.singular_values[0] {
        return Err("factor rank");
    }
    let f = sv.u.unwrap().columns(0, r).into_owned() * ((t - 1) as f64).sqrt();
    let e = &z - &f * (f.transpose() * &z) / (t - 1) as f64;
    if e.column_iter()
        .zip(z.column_iter())
        .any(|(error, raw)| error.norm() <= 1e-12 * raw.norm())
    {
        return Err("factor span exhausts a unit's variation");
    }
    let integrate = |x: M<f64>| {
        let mut y = M::zeros(t, x.ncols());
        for j in 0..x.ncols() {
            for i in 1..t {
                y[(i, j)] = y[(i - 1, j)] + x[(i - 1, j)]
            }
        }
        y
    };
    let factors = integrate(f);
    let idiosyncratic = integrate(e);
    let test = |x: &M<f64>, c| {
        x.column_iter()
            .map(|v| Ok(adf(v.as_slice(), p, c)?.tau()))
            .collect::<Result<Vec<_>>>()
    };
    let factor_adf = test(&factors, true)?;
    let individual_adf = test(&idiosyncratic, false)?;
    let mut null = (0..draws)
        .into_par_iter()
        .map(|i| {
            let mut w = Random(seed.wrapping_add(i as u64)).walk(t);
            let a = w[0];
            for v in &mut w {
                *v -= a
            }
            Ok(adf(&w, p, false)?.tau())
        })
        .collect::<Result<Vec<_>>>()?;
    null.sort_unstable_by(f64::total_cmp);
    let fisher = fisher(individual_adf.iter().map(|v| tail(&null, *v)));
    Ok(Panic {
        factors,
        idiosyncratic,
        factor_adf,
        individual_adf,
        fisher,
        standardized: (fisher - 2. * n as f64) / (2. * (n as f64).sqrt()),
    })
}

impl Panic {
    /// Bai-Ng corrected common-trend statistics. Entry m-1 tests m trends.
    /// Start with the last entry and descend only after rejection.
    pub fn mq_corrected(&self, bandwidth: usize) -> Result<Vec<f64>> {
        let t = self.factors.nrows();
        if t < 4 || bandwidth >= t - 2 {
            return Err("invalid common trend bandwidth");
        }
        let levels = center(self.factors.rows(1, t - 1).into_owned());
        let rotation = levels
            .clone()
            .try_svd(false, true, f64::EPSILON, 10_000)
            .ok_or("common trend SVD failed to converge")?
            .v_t
            .unwrap()
            .transpose();
        let projected = levels * rotation;
        (1..=projected.ncols())
            .map(|m| {
                let n = t - 2;
                let lag = projected.view((0, 0), (n, m)).into_owned();
                let now = projected.view((1, 0), (n, m));
                let mut errors = M::zeros(n, m);
                for j in 0..m {
                    let y = now.column(j);
                    errors.set_column(j, &fit(y.as_slice(), &lag)?.e);
                }
                let cross = now.transpose() * &lag;
                let correction =
                    hac(&errors, bandwidth).0 * n as f64 - errors.transpose() * &errors;
                let h = (cross.transpose() + cross - correction) * 0.5;
                let l = (lag.transpose() * lag)
                    .cholesky()
                    .ok_or("singular common factors")?
                    .l();
                let li = l.try_inverse().ok_or("singular common trend projection")?;
                let eig = (&li * h * li.transpose()).symmetric_eigen().eigenvalues;
                Ok(t as f64 * (eig.min() - 1.))
            })
            .collect()
    }
}
