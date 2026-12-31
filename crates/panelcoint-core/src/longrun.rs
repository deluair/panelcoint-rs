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
#[derive(Debug)]
pub struct Estimate {
    pub beta: V<f64>,
    pub se: V<f64>,
    pub covariance: M<f64>,
    pub individual: Vec<V<f64>>,
}
pub(crate) fn inv(x: &M<f64>) -> Result<M<f64>> {
    x.clone()
        .cholesky()
        .map(|l| l.inverse())
        .ok_or("non-positive definite information matrix")
}
pub(crate) fn conditional(w: &M<f64>) -> Result<(M<f64>, f64)> {
    let k = w.ncols() - 1;
    let c = w.view((0, 1), (1, k)) * inv(&w.view((1, 1), (k, k)).into_owned())?;
    let s = pos(w[(0, 0)] - (&c * w.view((1, 0), (k, 1)))[(0, 0)])?;
    Ok((c, s))
}
fn equations(u: &Unit, method: Method, bw: usize) -> Result<(M<f64>, V<f64>, f64)> {
    let x = u.design();
    let dx = delta(&x);
    let k = x.ncols();
    let t = x.nrows();
    match method {
        Method::Fmols => {
            let e = fit(center(col(&u.y)).as_slice(), &center(x.clone()))?.e;
            let z = join(&col(&e.as_slice()[1..]), &center(dx.clone()));
            let (w, d) = hac(&z, bw);
            let (c, s) = conditional(&w)?;
            let a = d.view((0, 1), (1, k)) - &c * d.view((1, 1), (k, k));
            let y = center(col(&u.y[1..]) - dx * c.transpose());
            let h = center(x.rows(1, t - 1).into_owned());
            Ok((
                h.transpose() * &h,
                h.transpose() * y.column(0) - a.row(0).transpose() * (t - 1) as f64,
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
            let z = center(M::from_fn(n, m, |i, j| dx[(i + j / k, j % k)]));
            let y = center(col(&u.y[1 + lags..t - leads]));
            let mut h = center(x.rows(1 + lags, n).into_owned());
            let all = fit(y.as_slice(), &join(&h, &z))?;
            for j in 0..k {
                let e = fit(h.column(j).as_slice(), &z)?.e;
                h.set_column(j, &e)
            }
            if bw >= n {
                return Err("DOLS bandwidth exceeds sample");
            }
            Ok((
                h.transpose() * &h,
                h.transpose() * y.column(0),
                lrv(all.e.as_slice(), bw)?,
            ))
        }
    }
}
/// Long-run standard errors assume independent units.
pub fn estimate(panel: &Panel, method: Method, pool: Pool, bw: usize) -> Result<Estimate> {
    panel.check(bw, 1)?;
    let k = panel.0[0].x.len();
    let n = panel.0.len() as f64;
    let mut info = M::zeros(k, k);
    let mut meat = M::zeros(k, k);
    let mut score = V::zeros(k);
    let mut individual = vec![];
    for u in &panel.0 {
        let (h, g, s) = equations(u, method, bw)?;
        let a = inv(&h)?;
        let b = &a * &g;
        match pool {
            Pool::GroupMean => {
                score += &b / n;
                meat += a * (s / (n * n))
            }
            _ => {
                let w = if matches!(pool, Pool::Weighted) {
                    1. / s
                } else {
                    1.
                };
                info += &h * w;
                score += g * w;
                meat += h * (s * w * w)
            }
        }
        individual.push(b)
    }
    let bread = if matches!(pool, Pool::GroupMean) {
        M::identity(k, k)
    } else {
        inv(&info)?
    };
    let covariance = &bread * meat * &bread;
    let beta = bread * score;
    let se = covariance.diagonal().map(f64::sqrt);
    if !beta.iter().chain(se.iter()).all(|x| x.is_finite()) {
        return Err("nonfinite estimate");
    }
    Ok(Estimate {
        beta,
        se,
        covariance,
        individual,
    })
}
