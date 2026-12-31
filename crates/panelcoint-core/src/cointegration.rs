use super::*;
use longrun::{conditional, inv};
#[derive(Debug)]
pub struct Pedroni {
    pub panel_v: f64,
    pub panel_rho: f64,
    pub panel_pp: f64,
    pub panel_adf: f64,
    pub group_rho: f64,
    pub group_pp: f64,
    pub group_adf: f64,
}
/// Raw scaled statistics, before table-based null centering.
pub fn pedroni(panel: &Panel, p: usize, bw: usize) -> Result<Pedroni> {
    panel.check(p.max(bw), 1)?;
    let n = panel.0.len() as f64;
    let (mut a, mut b, mut s, mut aa, mut ab, mut av, mut gr, mut gp, mut ga) =
        (0., 0., 0., 0., 0., 0., 0., 0., 0.);
    for u in &panel.0 {
        let x = u.design();
        let e = fit(center(col(&u.y)).as_slice(), &center(x.clone()))?.e;
        let innov = fit(center(col(&diff(&u.y))).as_slice(), &center(delta(&x)))?.e;
        let w = 1. / lrv(innov.as_slice(), bw)?;
        let df = roots::adf(e.as_slice(), 0, false)?;
        let ad = roots::adf(e.as_slice(), p, false)?;
        let t = df.e.len() as f64;
        let omega = lrv(df.e.as_slice(), bw)?;
        let lambda = (omega - df.e.norm_squared() / t) / 2.;
        let h = df.s2 / df.cov[(0, 0)];
        let g = h * df.b[0] - t * lambda;
        a += w * h / (t * t);
        b += w * g / t;
        s += w * omega;
        let ta = ad.e.len() as f64;
        let ha = ad.s2 / ad.cov[(0, 0)];
        aa += w * ha / (ta * ta);
        ab += w * ha * ad.b[0] / ta;
        av += w * ad.e.norm_squared() / ta;
        gr += t * g / h;
        gp += g / (omega * h).sqrt();
        ga += ad.tau()
    }
    Ok(Pedroni {
        panel_v: n.powf(1.5) / pos(a)?,
        panel_rho: n.sqrt() * b / a,
        panel_pp: b / pos(a * s / n)?.sqrt(),
        panel_adf: ab / pos(aa * av / n)?.sqrt(),
        group_rho: gr / n.sqrt(),
        group_pp: gp / n.sqrt(),
        group_adf: ga / n.sqrt(),
    })
}
#[derive(Debug)]
pub struct Kao {
    pub df: f64,
    pub modified_df: f64,
    pub unadjusted_df: f64,
    pub unadjusted_modified_df: f64,
    pub adf: f64,
}
pub fn kao(panel: &Panel, p: usize, bw: usize) -> Result<Kao> {
    panel.check(p.max(bw), 1)?;
    let n = panel.0.len() as f64;
    let k = panel.0[0].x.len();
    let mut xx = M::zeros(k, k);
    let mut xy = V::zeros(k);
    let mut short = M::zeros(k + 1, k + 1);
    let mut long = short.clone();
    let mut data = vec![];
    for u in &panel.0 {
        let x = center(u.design());
        let y = center(col(&u.y));
        xx += x.transpose() * &x;
        xy += x.transpose() * y.column(0);
        let z = center(delta(&join(&y, &x)));
        short += z.transpose() * &z / z.nrows() as f64;
        long += hac(&z, bw).0;
        data.push((y, x))
    }
    let beta = inv(&xx)? * xy;
    let r = conditional(&short)?.1 / conditional(&long)?.1;
    let res: Vec<_> = data
        .into_iter()
        .map(|(y, x)| y.column(0) - x * &beta)
        .collect();
    let pooled = |lag: usize| {
        let mut y = vec![];
        let mut x = vec![];
        for e in &res {
            let d = diff(e.as_slice());
            for i in lag..d.len() {
                y.push(d[i]);
                x.push(e[i]);
                for j in 1..=lag {
                    x.push(d[i - j])
                }
            }
        }
        fit(&y, &M::from_row_slice(y.len(), 1 + lag, &x))
    };
    let df = pooled(0)?;
    let a = pooled(p)?;
    let adjust = |t: f64| (t + (1.5 * n * r).sqrt()) / (0.5 / r + 0.3 * r).sqrt();
    let z = df.b[0] * df.e.len() as f64 / n.sqrt();
    Ok(Kao {
        df: adjust(df.tau()),
        modified_df: (z + 3. * n.sqrt() * r) / (3. + 7.2 * r * r).sqrt(),
        unadjusted_df: 1.25f64.sqrt() * df.tau() + (15. * n / 8.).sqrt(),
        unadjusted_modified_df: (z + 3. * n.sqrt()) / 10.2f64.sqrt(),
        adf: adjust(a.tau()),
    })
}
#[derive(Debug)]
pub struct Johansen {
    pub trace: Vec<f64>,
    pub max_eigen: Vec<f64>,
    pub fisher_trace: f64,
    pub fisher_max: f64,
}
fn johansen(z: &M<f64>, p: usize) -> Result<(f64, f64)> {
    let d = delta(z);
    let n = d.nrows() - p;
    let k = z.ncols();
    if n <= k * (2 + p) + 1 {
        return Err("insufficient VECM observations");
    }
    let x = M::from_fn(n, 1 + k * p, |i, j| {
        if j == 0 {
            1.
        } else {
            d[(i + p - 1 - (j - 1) / k, (j - 1) % k)]
        }
    });
    let residual = |m: &M<f64>| {
        let mut r = M::zeros(n, k);
        for j in 0..k {
            let c = m.column(j);
            let y = c.rows(p, n);
            r.set_column(j, &fit(y.as_slice(), &x)?.e)
        }
        Ok(r)
    };
    let a = residual(&d)?;
    let b = residual(z)?;
    let basis = |x: M<f64>| {
        let (q, r) = x.qr().unpack();
        if r.diagonal().iter().any(|v| v.abs() < 1e-12 * r.norm()) {
            return Err("singular VECM");
        }
        Ok(q)
    };
    let s = (basis(a)?.transpose() * basis(b)?)
        .svd(false, false)
        .singular_values;
    let mut trace = 0.;
    let mut max: f64 = 0.;
    for &v in s.iter() {
        let h = -(n as f64) * pos(1. - v * v)?.ln();
        trace += h;
        max = max.max(h)
    }
    Ok((trace, max))
}
/// Rank-zero null, unrestricted intercept. p counts lagged differences.
pub fn fisher_johansen(panel: &Panel, p: usize, draws: usize, seed: u64) -> Result<Johansen> {
    panel.check(p, 1)?;
    if draws < 2 {
        return Err("insufficient null draws");
    }
    let mut cache = std::collections::BTreeMap::new();
    let (mut trace, mut max_eigen, mut pt, mut pm) = (vec![], vec![], vec![], vec![]);
    for u in &panel.0 {
        let z = join(&col(&u.y), &u.design());
        let (t, k) = z.shape();
        let (a, b) = johansen(&z, p)?;
        let null = match cache.entry(t) {
            std::collections::btree_map::Entry::Vacant(e) => e.insert(
                (0..draws)
                    .into_par_iter()
                    .map(|i| {
                        let mut rng = Random(seed.wrapping_add(i as u64));
                        let v: Vec<_> = (0..k).flat_map(|_| rng.walk(t)).collect();
                        johansen(&M::from_column_slice(t, k, &v), p)
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
        };
        trace.push(a);
        max_eigen.push(b);
        pt.push((1. + null.iter().filter(|s| s.0 >= a).count() as f64) / (draws as f64 + 1.));
        pm.push((1. + null.iter().filter(|s| s.1 >= b).count() as f64) / (draws as f64 + 1.))
    }
    Ok(Johansen {
        trace,
        max_eigen,
        fisher_trace: fisher(pt.into_iter()),
        fisher_max: fisher(pm.into_iter()),
    })
}

impl Pedroni {
    /// Within v, rho, PP, ADF, then between rho, PP, ADF.
    pub fn values(&self) -> [f64; 7] {
        [
            self.panel_v,
            self.panel_rho,
            self.panel_pp,
            self.panel_adf,
            self.group_rho,
            self.group_pp,
            self.group_adf,
        ]
    }
}
/// Monte Carlo tails under independent Gaussian random walks of observed sizes.
/// v is right-tailed. All remaining statistics are left-tailed.
pub fn pedroni_null(
    panel: &Panel,
    p: usize,
    bw: usize,
    draws: usize,
    seed: u64,
) -> Result<(Pedroni, [f64; 7])> {
    if draws < 2 {
        return Err("insufficient null draws");
    }
    let observed = pedroni(panel, p, bw)?;
    let target = observed.values();
    let counts = (0..draws)
        .into_par_iter()
        .map(|i| -> Result<[usize; 7]> {
            let mut rng = Random(seed.wrapping_add(i as u64));
            let units = panel
                .units()
                .iter()
                .map(|u| Unit {
                    start: u.start,
                    y: rng.walk(u.y.len()),
                    x: u.x.iter().map(|_| rng.walk(u.y.len())).collect(),
                })
                .collect();
            let v = pedroni(&Panel::new(units)?, p, bw)?.values();
            Ok(std::array::from_fn(|j| {
                usize::from(if j == 0 {
                    v[j] >= target[j]
                } else {
                    v[j] <= target[j]
                })
            }))
        })
        .try_reduce(|| [0; 7], |a, b| Ok(std::array::from_fn(|i| a[i] + b[i])))?;
    Ok((
        observed,
        counts.map(|v| (v as f64 + 1.) / (draws as f64 + 1.)),
    ))
}
