//! Fixed-effects cointegrating regressions.
use super::*;
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Fmols,
    Dols { leads: usize, lags: usize },
}
#[derive(Clone, Copy, Debug)]
pub enum Pool {
    Pooled,
    Weighted,
    GroupMean,
}
/// Covariances conditional on the fitted transformations and weights.
/// Clusters and independent bootstrap draws are whole units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Covariance {
    LongRun,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
    Hac,
    Bootstrap { draws: usize, seed: u64 },
}
#[derive(Debug)]
pub struct Estimate {
    pub beta: V<f64>,
    pub se: V<f64>,
    pub covariance: M<f64>,
    pub individual: Vec<V<f64>>,
}
pub(crate) fn inv(x: &M<f64>) -> Result<M<f64>> {
    // Equilibrate before checking the pivots, so the test is invariant to units.
    let scale = x.diagonal().map(|v| v.sqrt());
    if scale.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("invalid information matrix diagonal");
    }
    let rescale =
        |a: &M<f64>| M::from_fn(x.nrows(), x.ncols(), |i, j| a[(i, j)] / scale[i] / scale[j]);
    let factor = rescale(x)
        .cholesky()
        .ok_or("non-positive definite information matrix")?;
    if factor
        .l_dirty()
        .diagonal()
        .iter()
        .any(|v| !v.is_finite() || v * v <= f64::EPSILON * x.ncols() as f64)
    {
        return Err("numerically singular information matrix");
    }
    Ok(rescale(&factor.inverse()))
}
pub(crate) fn conditional(w: &M<f64>) -> Result<(M<f64>, f64)> {
    let k = w.ncols() - 1;
    let c = w.view((0, 1), (1, k)) * inv(&w.view((1, 1), (k, k)).into_owned())?;
    let s = pos(w[(0, 0)] - (&c * w.view((1, 0), (k, 1)))[(0, 0)])?;
    Ok((c, s))
}

struct Rows {
    x: M<f64>,
    y: V<f64>,
    bias: V<f64>,
    controls: Option<M<f64>>,
}
struct Equation {
    info: M<f64>,
    rhs: V<f64>,
    n: usize,
    nuisance: usize,
    rows: Option<Rows>,
    weight: f64,
    inverse: M<f64>,
}
fn transform(u: &Unit, method: Method, bw: usize) -> Result<(Rows, f64)> {
    let x = u.design();
    let dx = delta(&x);
    let k = x.ncols();
    let t = x.nrows();
    match method {
        Method::Fmols => {
            if t <= k + 2 {
                return Err("insufficient FMOLS observations");
            }
            let e = fit(center(col(&u.y)).as_slice(), &center(x.clone()))?.e;
            let z = join(&col(&e.as_slice()[1..]), &center(dx.clone()));
            let (w, d) = hac(&z, bw);
            let (c, s) = conditional(&w)?;
            let a = d.view((0, 1), (1, k)) - &c * d.view((1, 1), (k, k));
            let y = center(col(&u.y[1..]) - dx * c.transpose());
            Ok((
                Rows {
                    x: center(x.rows(1, t - 1).into_owned()),
                    y: y.column(0).into_owned(),
                    bias: a.row(0).transpose(),
                    controls: None,
                },
                s,
            ))
        }
        Method::Dols { leads, lags } => {
            if leads >= t || lags >= t || leads + lags + 1 >= t {
                return Err("invalid DOLS window");
            }
            let n = t - 1 - leads - lags;
            let m = k * (1 + lags + leads);
            if n <= m + k + 1 {
                return Err("insufficient DOLS observations");
            }
            if bw >= n {
                return Err("DOLS bandwidth exceeds sample");
            }
            let z = center(M::from_fn(n, m, |i, j| dx[(i + j / k, j % k)]));
            let mut y = center(col(&u.y[1 + lags..t - leads]));
            let mut h = center(x.rows(1 + lags, n).into_owned());
            let all = fit(y.as_slice(), &join(&h, &z))?;
            // One thin basis projects the response and all level regressors.
            let q = z.col_piv_qr().q();
            h -= &q * (q.transpose() * &h);
            y -= &q * (q.transpose() * &y);
            Ok((
                Rows {
                    x: h,
                    y: y.column(0).into_owned(),
                    bias: V::zeros(k),
                    controls: Some(q),
                },
                lrv(all.e.as_slice(), bw)?,
            ))
        }
    }
}

/// Long-run standard errors assume independent units.
pub fn estimate(panel: &Panel, method: Method, pool: Pool, bw: usize) -> Result<Estimate> {
    estimate_with(panel, method, pool, bw, Covariance::LongRun)
}

/// HC and HAC use observation scores, CRV and the bootstrap use unit scores.
/// Group-mean clustering targets dispersion across the unit slopes.
pub fn estimate_with(
    panel: &Panel,
    method: Method,
    pool: Pool,
    bw: usize,
    covariance: Covariance,
) -> Result<Estimate> {
    use Covariance::*;
    panel.check(bw, 1)?;
    let k = panel.0[0].x.len();
    let group = matches!(pool, Pool::GroupMean);
    let mut info = M::zeros(k, k);
    let mut meat = M::zeros(k, k);
    let mut score = V::zeros(k);
    let mut individual = Vec::with_capacity(panel.0.len());
    let mut equations = Vec::new();
    for u in &panel.0 {
        let (rows, s) = transform(u, method, bw)?;
        let n = rows.x.nrows();
        let h = rows.x.transpose() * &rows.x;
        let g = rows.x.transpose() * &rows.y - &rows.bias * n as f64;
        let inverse = inv(&h)?;
        let b = &inverse * &g;
        let weight = if matches!(pool, Pool::Weighted) {
            pos(1. / s)?
        } else {
            1.
        };
        let (info_i, rhs) = if group {
            meat += &inverse * s;
            (M::identity(k, k), b.clone())
        } else {
            meat += &h * (s * weight * weight);
            (h * weight, g * weight)
        };
        individual.push(b);
        info += &info_i;
        score += &rhs;
        if covariance != LongRun {
            equations.push(Equation {
                info: info_i,
                rhs,
                n,
                weight,
                inverse,
                nuisance: 1 + rows.controls.as_ref().map_or(0, M::ncols),
                rows: matches!(covariance, Hc0 | Hc1 | Hc2 | Hc3 | Hac).then_some(rows),
            });
        }
    }
    let bread = inv(&info)?;
    let beta = &bread * score;
    let cov = match covariance {
        LongRun => &bread * meat * &bread,
        Bootstrap { draws, seed } => pairs(&equations, draws, seed)?,
        Crv1 | Crv2 | Crv3 => clustered(&equations, &beta, &bread, group, covariance)?,
        Hc0 | Hc1 | Hc2 | Hc3 | Hac => sandwich(&equations, &beta, &bread, group, bw, covariance)?,
    };
    let covariance = (&cov + cov.transpose()) * 0.5;
    let se = covariance.diagonal().map(f64::sqrt);
    if !beta
        .iter()
        .chain(se.iter())
        .chain(covariance.iter())
        .chain(individual.iter().flatten())
        .all(|x| x.is_finite())
    {
        return Err("nonfinite estimate");
    }
    Ok(Estimate {
        beta,
        se,
        covariance,
        individual,
    })
}

fn df_correction(eq: &[Equation], k: usize, clustered: bool) -> f64 {
    let n: usize = eq.iter().map(|e| e.n).sum();
    let parameters = k + eq.iter().map(|e| e.nuisance).sum::<usize>();
    (n - usize::from(clustered)) as f64 / (n - parameters) as f64
}

fn sandwich(
    eq: &[Equation],
    beta: &V<f64>,
    bread: &M<f64>,
    group: bool,
    bw: usize,
    kind: Covariance,
) -> Result<M<f64>> {
    use Covariance::*;
    let k = beta.len();
    let mut cov = M::zeros(k, k);
    for e in eq {
        let rows = e.rows.as_ref().unwrap();
        let b = if group { &e.rhs } else { beta };
        let residual = &rows.y - &rows.x * b;
        let mut scores = M::from_fn(e.n, k, |i, j| rows.x[(i, j)] * residual[i] - rows.bias[j]);
        let sensitivity = if group { &e.inverse } else { bread };
        if matches!(kind, Hc2 | Hc3) {
            let projected = &rows.x * sensitivity;
            for i in 0..e.n {
                let leverage = 1. / e.n as f64
                    + rows
                        .controls
                        .as_ref()
                        .map_or(0., |q| q.row(i).norm_squared())
                    + e.weight * projected.row(i).dot(&rows.x.row(i));
                let d = pos(1. - leverage)?;
                scores
                    .row_mut(i)
                    .unscale_mut(if kind == Hc2 { d.sqrt() } else { d });
            }
        }
        let mut unit = if kind == Hac {
            hac(&scores, bw).0 * e.n as f64
        } else {
            scores.transpose() * scores
        };
        if group {
            unit = sensitivity * unit * sensitivity;
            if kind == Hc1 {
                unit *= df_correction(std::slice::from_ref(e), k, false);
            }
        }
        cov += unit * (e.weight * e.weight);
    }
    if kind == Hc1 && !group {
        cov *= df_correction(eq, k, false);
    }
    Ok(bread * cov * bread)
}

fn clustered(
    eq: &[Equation],
    beta: &V<f64>,
    bread: &M<f64>,
    group: bool,
    kind: Covariance,
) -> Result<M<f64>> {
    let g = eq.len() as f64;
    let k = beta.len();
    let l = bread
        .clone()
        .cholesky()
        .ok_or("singular cluster bread")?
        .l();
    let mut sum = M::zeros(k, k);
    for e in eq {
        let mut score = l.transpose() * (&e.rhs - &e.info * beta);
        if kind != Covariance::Crv1 {
            // L L' = bread. Apply CR2/CR3 in slope space without a T x T hat matrix.
            let leverage = l.transpose() * &e.info * &l;
            let eig = leverage.symmetric_eigen();
            let mut z = eig.eigenvectors.transpose() * score;
            for (x, &lambda) in z.iter_mut().zip(eig.eigenvalues.iter()) {
                let d = pos(1. - lambda)?;
                *x /= if kind == Covariance::Crv2 {
                    d.sqrt()
                } else {
                    d
                };
            }
            score = eig.eigenvectors * z;
        }
        sum += &score * score.transpose();
    }
    let scale = match kind {
        Covariance::Crv1 => {
            g / (g - 1.)
                * if group {
                    1.
                } else {
                    df_correction(eq, k, true)
                }
        }
        Covariance::Crv3 => (g - 1.) / g,
        _ => 1.,
    };
    Ok(&l * sum * l.transpose() * scale)
}

fn pairs(eq: &[Equation], draws: usize, seed: u64) -> Result<M<f64>> {
    if draws < 2 {
        return Err("bootstrap covariance needs at least two draws");
    }
    let k = eq[0].rhs.len();
    let mut rng = Random(seed);
    let mut mean = V::zeros(k);
    let mut sum = M::zeros(k, k);
    let mut info = M::zeros(k, k);
    let mut rhs = V::zeros(k);
    for draw in 1..=draws {
        info.fill(0.);
        rhs.fill(0.);
        for _ in 0..eq.len() {
            let unit = &eq[(rng.draw() * eq.len() as f64) as usize];
            info += &unit.info;
            rhs += &unit.rhs;
        }
        let b = inv(&info)? * &rhs;
        let d = &b - &mean;
        mean += &d / draw as f64;
        sum += d * (b - &mean).transpose();
    }
    Ok(sum / (draws - 1) as f64)
}
