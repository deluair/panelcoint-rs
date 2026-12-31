use super::*;
use longrun::conditional;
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
        let augmented;
        let ad = if p == 0 {
            &df
        } else {
            augmented = roots::adf(e.as_slice(), p, false)?;
            &augmented
        };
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
    let result = Pedroni {
        panel_v: n.powf(1.5) / pos(a)?,
        panel_rho: n.sqrt() * b / a,
        panel_pp: b / pos(a * s / n)?.sqrt(),
        panel_adf: ab / pos(aa * av / n)?.sqrt(),
        group_rho: gr / n.sqrt(),
        group_pp: gp / n.sqrt(),
        group_adf: ga / n.sqrt(),
    };
    if !result.values().iter().all(|v| v.is_finite()) {
        return Err("nonfinite Pedroni statistic");
    }
    Ok(result)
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
    let total = panel.0.iter().map(|u| u.y.len()).sum::<usize>();
    let mut x = M::zeros(total, k);
    let mut y = V::zeros(total);
    let mut short = M::zeros(k + 1, k + 1);
    let mut long = short.clone();
    let mut offset = 0;
    for u in &panel.0 {
        let t = u.y.len();
        let within = center(join(&col(&u.y), &u.design()));
        x.rows_mut(offset, t).copy_from(&within.columns(1, k));
        y.rows_mut(offset, t).copy_from(&within.column(0));
        offset += t;
        let z = center(delta(&within));
        short += z.transpose() * &z / z.nrows() as f64;
        long += hac(&z, bw).0;
    }
    let residuals = fit(y.as_slice(), &x)?.e;
    let r = pos(conditional(&short)?.1 / conditional(&long)?.1)?;
    let pooled = |lag: usize| {
        let rows = total - (lag + 1) * panel.0.len();
        if rows <= lag + 1 {
            return Err("insufficient pooled ADF observations");
        }
        let mut y = V::zeros(rows);
        let mut x = M::zeros(rows, lag + 1);
        let (mut input, mut output) = (0, 0);
        for u in &panel.0 {
            let t = u.y.len();
            let e = residuals.rows(input, t);
            let d = diff(e.as_slice());
            let count = d.len() - lag;
            y.rows_mut(output, count).copy_from_slice(&d[lag..]);
            x.column_mut(0)
                .rows_mut(output, count)
                .copy_from(&e.rows(lag, count));
            for j in 1..=lag {
                x.column_mut(j)
                    .rows_mut(output, count)
                    .copy_from_slice(&d[lag - j..d.len() - j]);
            }
            input += t;
            output += count;
        }
        fit(y.as_slice(), &x)
    };
    let df = pooled(0)?;
    let augmented;
    let a = if p == 0 {
        &df
    } else {
        augmented = pooled(p)?;
        &augmented
    };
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
// Equilibrate before testing rank so a change of measurement units is harmless.
fn scale_columns(x: &mut M<f64>) -> Result<()> {
    for mut c in x.column_iter_mut() {
        let norm = pos(c.norm())?;
        c /= norm;
    }
    Ok(())
}

fn johansen(z: &M<f64>, p: usize) -> Result<V<f64>> {
    let d = delta(z);
    let n = d.nrows() - p;
    let k = z.ncols();
    let controls = 1 + k * p;
    if n <= controls + 2 * k {
        return Err("insufficient VECM observations");
    }
    let mut x = M::from_fn(n, controls, |i, j| {
        if j == 0 {
            1.
        } else {
            d[(i + p - 1 - (j - 1) / k, (j - 1) % k)]
        }
    });
    scale_columns(&mut x)?;
    let qr = x.col_piv_qr();
    if qr.r().diagonal().iter().any(|v| v.abs() <= 1e-12) {
        return Err("rank deficient VECM controls");
    }
    // The trailing rows of Q' times each response span the residual space.
    let basis = |m: &M<f64>| -> Result<M<f64>> {
        let mut r = m.rows(p, n).into_owned();
        for mut c in r.column_iter_mut() {
            let origin = c[0];
            c.add_scalar_mut(-origin);
        }
        scale_columns(&mut r)?;
        qr.q_tr_mul(&mut r);
        let (q, r, _) = r
            .rows(controls, n - controls)
            .into_owned()
            .col_piv_qr()
            .unpack();
        if r.diagonal()
            .iter()
            .any(|v| !v.is_finite() || v.abs() <= 1e-12)
        {
            return Err("rank deficient VECM residuals");
        }
        Ok(q)
    };
    let mut contributions = (basis(&d)?.transpose() * basis(z)?)
        .try_svd(false, false, f64::EPSILON, 1000)
        .ok_or("VECM SVD did not converge")?
        .singular_values;
    for v in contributions.iter_mut() {
        if !v.is_finite() || 1. - *v * *v <= f64::EPSILON * n as f64 {
            return Err("singular VECM canonical correlation");
        }
        *v = -(n as f64) * (-*v * *v).ln_1p();
    }
    Ok(contributions)
}

fn rank_statistics(scores: &V<f64>, rank: usize) -> (f64, f64) {
    (scores.as_slice()[rank..].iter().sum(), scores[rank])
}

fn rank_null(
    t: usize,
    k: usize,
    p: usize,
    rank: usize,
    draws: usize,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let samples = (0..draws)
        .into_par_iter()
        .map(|i| {
            let mut rng = Random(seed.wrapping_add(i as u64));
            let mut z = M::zeros(t, k);
            for (j, mut column) in z.column_iter_mut().enumerate() {
                let mut level = 0.;
                for value in column.iter_mut() {
                    let shock =
                        (-2. * rng.draw().ln()).sqrt() * (std::f64::consts::TAU * rng.draw()).cos();
                    level += shock;
                    *value = if j < rank { shock } else { level };
                }
            }
            Ok(rank_statistics(&johansen(&z, p)?, rank))
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut trace, mut maximum): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
    trace.sort_unstable_by(f64::total_cmp);
    maximum.sort_unstable_by(f64::total_cmp);
    Ok((trace, maximum))
}

fn combine_ranks(
    panel: &Panel,
    p: usize,
    draws: usize,
    seed: u64,
    count: usize,
) -> Result<Vec<Johansen>> {
    panel.check(p, 1)?;
    if draws < 2 {
        return Err("insufficient null draws");
    }
    let observed = panel
        .0
        .iter()
        .map(|u| {
            let z = join(&col(&u.y), &u.design());
            Ok((z.nrows(), johansen(&z, p)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let upper = |null: &[f64], value: f64| {
        let hits = draws - null.partition_point(|&v| v < value);
        (1. + hits as f64) / (draws as f64 + 1.)
    };
    let mut results = Vec::with_capacity(count);
    for rank in 0..count {
        let mut cache = std::collections::BTreeMap::new();
        let (mut trace, mut max_eigen, mut pt, mut pm) = (vec![], vec![], vec![], vec![]);
        for &(t, ref scores) in &observed {
            let (a, b) = rank_statistics(scores, rank);
            let null = match cache.entry(t) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(rank_null(t, scores.len(), p, rank, draws, seed)?)
                }
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            };
            trace.push(a);
            max_eigen.push(b);
            pt.push(upper(&null.0, a));
            pm.push(upper(&null.1, b));
        }
        results.push(Johansen {
            trace,
            max_eigen,
            fisher_trace: fisher(pt.into_iter()),
            fisher_max: fisher(pm.into_iter()),
        });
    }
    Ok(results)
}

/// Rank-zero null, unrestricted intercept. p counts lagged differences.
pub fn fisher_johansen(panel: &Panel, p: usize, draws: usize, seed: u64) -> Result<Johansen> {
    Ok(combine_ranks(panel, p, draws, seed, 1)?.remove(0))
}

/// Index r tests rank r using k-r independent Gaussian walks and r iid Gaussian
/// levels for calibration. This is a reference null, not a fitted VECM bootstrap.
pub fn johansen_ranks(panel: &Panel, p: usize, draws: usize, seed: u64) -> Result<Vec<Johansen>> {
    combine_ranks(panel, p, draws, seed, 1 + panel.0[0].x.len())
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
