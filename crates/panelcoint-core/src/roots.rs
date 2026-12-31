//! Intercept-only tests, fixed lag orders and Bartlett bandwidths.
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
    if p >= y.len() - 1 {
        return Err("ADF lag too large");
    }
    let d = diff(y);
    let x = M::from_fn(d.len() - p, 1 + p + constant as usize, |i, j| match j {
        0 => y[i + p],
        j if j <= p => d[i + p - j],
        _ => 1.,
    });
    fit(&d[p..], &x)
}
impl Fit {
    pub(crate) fn tau(&self) -> f64 {
        self.b[0] / self.cov[(0, 0)].sqrt()
    }
}
struct Score {
    adf: f64,
    pp: f64,
    xy: f64,
    xx: f64,
    yy: f64,
    ratio: f64,
}
fn score(y: &[f64], p: usize, bw: usize) -> Result<Score> {
    let a = adf(y, p, true)?;
    let df = adf(y, 0, true)?;
    let t = (y.len() - 1) as f64;
    let g = df.e.norm_squared() / t;
    let w = lrv(df.e.as_slice(), bw)?;
    let pp = (g / w).sqrt() * df.tau() - 0.5 * (w - g) * t * (df.cov[(0, 0)] / (df.s2 * w)).sqrt();
    let xx = 1. / a.cov[(0, 0)];
    let xy = a.b[0] * xx;
    let yy = a.e.norm_squared() / a.s2 + a.b[0] * xy;
    let ratio = (lrv(center(col(&diff(y))).as_slice(), bw)? / a.s2).sqrt();
    Ok(Score {
        adf: a.tau(),
        pp,
        xx,
        xy,
        yy,
        ratio,
    })
}
fn moments(it: impl Iterator<Item = f64>, n: f64) -> (f64, f64) {
    let (a, b) = it.fold((0., 0.), |(a, b), x| (a + x, b + x * x));
    (a / n, (b - a * a / n) / (n - 1.))
}
// Levin, Lin & Chu (2002), Table 2, individual intercepts.
fn llc_moments(t: usize) -> (f64, f64) {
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
        (500, -0.500, 0.707),
    ];
    let t = t.clamp(25, 500);
    let i = table.partition_point(|row| row.0 < t).max(1);
    let (a, m, s) = table[i - 1];
    let (b, u, v) = table[i];
    let f = (t - a) as f64 / (b - a) as f64;
    (m + f * (u - m), s + f * (v - s))
}
/// Gaussian null calibration is shared across units of the same length.
pub fn first(pan: &Panel, p: usize, bw: usize, draws: usize, seed: u64) -> Result<Roots> {
    pan.check(p.max(bw), 0)?;
    if draws < 2 {
        return Err("need multiple null draws");
    }
    let mut cache = std::collections::BTreeMap::new();
    let n = pan.0.len() as f64;
    let (mut xx, mut xy, mut yy, mut obs, mut bias, mut variance) = (0., 0., 0., 0., 0., 0.);
    let (mut ips, mut iv, mut bx, mut bv, mut lm) = (0., 0., 0., 0., 0.);
    let (mut ts, mut pp, mut pa, mut pb) = (vec![], vec![], vec![], vec![]);
    for u in &pan.0 {
        let y = &u.y;
        let t = y.len();
        let a = score(y, p, bw)?;
        let null = match cache.entry(t) {
            std::collections::btree_map::Entry::Vacant(e) => e.insert(
                (0..draws)
                    .into_par_iter()
                    .map(|i| score(&Random(seed.wrapping_add(i as u64)).walk(t), p, bw))
                    .collect::<Result<Vec<_>>>()?,
            ),
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
        };
        let m = draws as f64;
        let (mu, var) = moments(null.iter().map(|s| s.adf), m);
        ips += a.adf - mu;
        iv += var;
        let (mean, sd) = llc_moments(t);
        let effective = (t - p - 1) as f64;
        bias += effective * a.ratio * mean;
        variance += effective * sd * sd;
        xx += a.xx;
        xy += a.xy;
        yy += a.yy;
        obs += (t - p - 1) as f64;
        ts.push(a.adf);
        pp.push(a.pp);
        pa.push((1. + null.iter().filter(|s| s.adf <= a.adf).count() as f64) / (m + 1.));
        pb.push((1. + null.iter().filter(|s| s.pp <= a.pp).count() as f64) / (m + 1.));
        // Forward orthogonal deviations after AR filtering.
        let d = diff(y);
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
    Ok(Roots {
        llc_raw: xy / (xx * s2).sqrt(),
        llc: (xy - bias) / pos(xx * s2 * variance / obs)?.sqrt(),
        ips: ips / pos(iv)?.sqrt(),
        t_bar: ts.iter().sum::<f64>() / n,
        breitung: bx / pos(bv)?.sqrt(),
        hadri: (lm - n / 6.) / (n / 45.).sqrt(),
        fisher_adf: fisher(pa.into_iter()),
        fisher_pp: fisher(pb.into_iter()),
        adf: ts,
        pp,
    })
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
    let avg: Vec<_> = (0..t)
        .map(|i| a.0.iter().map(|u| u.y[i]).sum::<f64>() / n as f64)
        .collect();
    let da = diff(&avg);
    let mut cadf = vec![];
    for u in &a.0 {
        let d = diff(&u.y);
        let x = M::from_fn(t - p - 1, 4 + 2 * p, |i, j| match j {
            0 => u.y[i + p],
            1 => 1.,
            2 => avg[i + p],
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
    if r == 0 || r >= n.min(t - 1) || draws < 2 {
        return Err("invalid factor count or draws");
    }
    let z = delta(&M::from_fn(t, n, |i, j| a.0[j].y[i]));
    let sv = z.clone().svd(true, false);
    if sv.singular_values[r - 1] <= 1e-12 * sv.singular_values[0] {
        return Err("factor rank");
    }
    let f = sv.u.unwrap().columns(0, r).into_owned() * ((t - 1) as f64).sqrt();
    let e = &z - &f * (f.transpose() * &z) / (t - 1) as f64;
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
    let null = (0..draws)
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
    let fisher = fisher(
        individual_adf
            .iter()
            .map(|v| (1. + null.iter().filter(|x| *x <= v).count() as f64) / (draws as f64 + 1.)),
    );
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
        let rotation = levels.clone().svd(false, true).v_t.unwrap().transpose();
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
