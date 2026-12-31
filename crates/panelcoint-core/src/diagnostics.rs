use super::*;
#[derive(Debug, Clone, Copy)]
pub struct Dependence {
    pub cd: f64,
    pub lm: f64,
    pub pairs: usize,
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.; 8];
    let n = a.len() / 8 * 8;
    for (x, y) in a[..n]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(b[..n].as_chunks::<8>().0.iter())
    {
        for k in 0..8 {
            s[k] += x[k] * y[k]
        }
    }
    s.iter().sum::<f64>() + a[n..].iter().zip(&b[n..]).map(|(x, y)| x * y).sum::<f64>()
}
#[derive(Default)]
struct Sum {
    value: f64,
    error: f64,
}
impl Sum {
    fn add(&mut self, term: f64) {
        let corrected = term - self.error;
        let total = self.value + corrected;
        self.error = (total - self.value) - corrected;
        self.value = total;
    }
}

/// Unit-major, centered rows of unit Euclidean norm. No allocations.
pub fn normalized(rows: &[f64], t: usize) -> Result<Dependence> {
    if t < 3 || rows.len() / t < 2 || !rows.len().is_multiple_of(t) {
        return Err("invalid shape");
    }
    let mut cd = Sum::default();
    let mut lm = Sum::default();
    let mut pairs = 0;
    for (i, x) in rows.chunks_exact(t).enumerate() {
        for y in rows[..i * t].chunks_exact(t) {
            let r = dot(x, y);
            cd.add(r);
            lm.add(r * r);
            pairs += 1
        }
    }
    if !cd.value.is_finite() || !lm.value.is_finite() {
        return Err("nonfinite dependence statistic");
    }
    Ok(Dependence {
        cd: cd.value * (t as f64 / pairs as f64).sqrt(),
        lm: lm.value * t as f64,
        pairs,
    })
}
fn standardize(row: &mut [f64]) -> Result<()> {
    let origin = row[0];
    let offset = row.iter().map(|v| v - origin).sum::<f64>() / row.len() as f64;
    for v in row.iter_mut() {
        *v = (*v - origin) - offset;
    }
    let norm = pos(dot(row, row))?.sqrt();
    for v in row {
        *v /= norm;
    }
    Ok(())
}

/// Pairwise overlap with means estimated on the intersection.
pub fn dependence(p: &Panel) -> Result<Dependence> {
    let first = &p.0[0];
    let t = first.y.len();
    if p.0.iter().all(|u| u.start == first.start && u.y.len() == t) {
        let mut rows = Vec::with_capacity(t * p.0.len());
        for u in &p.0 {
            let i = rows.len();
            rows.extend_from_slice(&u.y);
            standardize(&mut rows[i..])?;
        }
        return normalized(&rows, t);
    }
    let mut cd = Sum::default();
    let mut lm = Sum::default();
    let mut pairs = 0;
    for (i, u) in p.0.iter().enumerate() {
        for v in &p.0[..i] {
            let a = u.start.max(v.start);
            let b = u.end().min(v.end());
            if b as i64 - (a as i64) < 3 {
                continue;
            }
            let x = &u.y[u.start.abs_diff(a) as usize..u.start.abs_diff(b) as usize];
            let y = &v.y[v.start.abs_diff(a) as usize..v.start.abs_diff(b) as usize];
            let mx = x.iter().map(|v| v - x[0]).sum::<f64>() / x.len() as f64;
            let my = y.iter().map(|v| v - y[0]).sum::<f64>() / y.len() as f64;
            let (mut xx, mut yy, mut xy) = (0., 0., 0.);
            for (&u, &v) in x.iter().zip(y) {
                let dx = (u - x[0]) - mx;
                let dy = (v - y[0]) - my;
                xx += dx * dx;
                yy += dy * dy;
                xy += dx * dy
            }
            let r = xy / pos(xx.sqrt() * yy.sqrt())?;
            cd.add(r * (x.len() as f64).sqrt());
            lm.add(r * r * x.len() as f64);
            pairs += 1
        }
    }
    Ok(Dependence {
        cd: cd.value / pos(pairs as f64)?.sqrt(),
        lm: lm.value,
        pairs,
    })
}
#[derive(Debug)]
pub struct Homogeneity {
    pub swamy: f64,
    pub delta: f64,
    pub adjusted: f64,
}
pub fn homogeneity(p: &Panel) -> Result<Homogeneity> {
    p.check(0, 1)?;
    let k = p.0[0].x.len();
    let n = p.0.len() as f64;
    let total = p.0.iter().map(|u| u.y.len()).sum();
    let mut design = M::zeros(total, k);
    let mut response = V::zeros(total);
    let mut offset = 0;
    let mut data = Vec::with_capacity(p.0.len());
    for u in &p.0 {
        let t = u.y.len();
        if t <= k + 1 {
            return Err("insufficient observations for slope dispersion");
        }
        let x = center(u.design());
        let y = center(col(&u.y));
        let b = fit(y.as_slice(), &x)?.b;
        design.rows_mut(offset, t).copy_from(&x);
        response.rows_mut(offset, t).copy_from(&y);
        data.push((x, b));
        offset += t;
    }
    let residual = fit(response.as_slice(), &design)?.e;
    // Restricted FE residual scales determine the weighted FE center.
    let mut scales = Vec::with_capacity(data.len());
    offset = 0;
    for (x, _) in &data {
        let t = x.nrows();
        let v = pos(residual.rows(offset, t).norm_squared() / (t - 1) as f64)?;
        design.rows_mut(offset, t).unscale_mut(v.sqrt());
        response.rows_mut(offset, t).unscale_mut(v.sqrt());
        scales.push(v);
        offset += t;
    }
    let weighted = fit(response.as_slice(), &design)?.b;
    let mut s = 0.;
    let mut var = 0.;
    for ((x, b), v) in data.into_iter().zip(scales) {
        let t = x.nrows() as f64;
        let h = k as f64;
        s += (&x * (b - &weighted)).norm_squared() / v;
        var += 2. * h * (t - 1. - h) / (t + 1.)
    }
    let d = s - n * k as f64;
    Ok(Homogeneity {
        swamy: s,
        delta: d / (2. * n * k as f64).sqrt(),
        adjusted: d / pos(var)?.sqrt(),
    })
}

/// Rolling intercept-only ADF(0) t statistics. Input and output are unit-major.
/// Each window includes the initial level. Rebase periodically to limit drift.
pub fn rolling_df(rows: &[f64], t: usize, window: usize, output: &mut [f64]) -> Result<()> {
    if window < 4 || t < window || rows.is_empty() || !rows.len().is_multiple_of(t) {
        return Err("invalid rolling DF dimensions");
    }
    let count = t - window + 1;
    if output.len() != rows.len() / t * count {
        return Err("invalid rolling DF output size");
    }
    // Keep short panels serial. Each task writes independent whole units.
    let units = rows.len() / t;
    if units == 1 || rows.len() < 200_000 {
        return rolling_chunk(rows, t, window, output);
    }
    rows.par_chunks(t)
        .zip(output.par_chunks_mut(count))
        .try_for_each(|(part, out)| rolling_chunk(part, t, window, out))
}

fn rolling_chunk(rows: &[f64], t: usize, window: usize, output: &mut [f64]) -> Result<()> {
    let count = t - window + 1;
    let n = window - 1;
    let inv = 1.0 / n as f64;
    let df = (n - 2) as f64;
    for (series, out) in rows.chunks_exact(t).zip(output.chunks_exact_mut(count)) {
        for (block, chunk) in out.chunks_mut(1024).enumerate() {
            let x = &series[block * 1024..];
            let base = x[0];
            let (mut sum, mut ss, mut cross) = (0., 0., 0.);
            for pair in x[..window].windows(2) {
                let a = pair[0] - base;
                sum += a;
                ss += a * a;
                cross += a * (pair[1] - base);
            }
            // Lagged and current windows differ only at their endpoints.
            for (i, value) in chunk.iter_mut().enumerate() {
                let a = x[i] - base;
                let b = x[i + n] - base;
                let next = sum + (b - a);
                let sq = ss + (b * b - a * a);
                let xx = ss - sum * sum * inv;
                let yy = sq - next * next * inv;
                let xy = cross - sum * next * inv;
                let det = xx * yy - xy * xy;
                if xx <= ss * 1e-12 || det <= xx * yy * 1e-12 {
                    return Err("degenerate rolling regression");
                }
                *value = (xy - xx) * (df / det).sqrt();
                if i + window < x.len() {
                    cross += b * (x[i + window] - base) - a * (x[i + 1] - base);
                }
                sum = next;
                ss = sq;
            }
        }
    }
    if !output.iter().all(|v| v.is_finite()) {
        return Err("nonfinite rolling regression");
    }
    Ok(())
}
