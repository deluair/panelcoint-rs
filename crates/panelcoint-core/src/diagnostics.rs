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
/// Unit-major, centered rows of unit Euclidean norm. No allocations.
pub fn normalized(rows: &[f64], t: usize) -> Result<Dependence> {
    if t < 3 || rows.len() / t < 2 || !rows.len().is_multiple_of(t) {
        return Err("invalid shape");
    }
    let mut cd = 0.;
    let mut lm = 0.;
    let mut pairs = 0;
    for (i, x) in rows.chunks_exact(t).enumerate() {
        for y in rows[..i * t].chunks_exact(t) {
            let r = dot(x, y);
            cd += r;
            lm += r * r;
            pairs += 1
        }
    }
    Ok(Dependence {
        cd: cd * (t as f64 / pairs as f64).sqrt(),
        lm: lm * t as f64,
        pairs,
    })
}
/// Pairwise overlap with means estimated on the intersection.
pub fn dependence(p: &Panel) -> Result<Dependence> {
    let mut cd = 0.;
    let mut lm = 0.;
    let mut pairs = 0;
    for (i, u) in p.0.iter().enumerate() {
        for v in &p.0[..i] {
            let a = u.start.max(v.start);
            let b = u.end().min(v.end());
            if b as i64 - (a as i64) < 3 {
                continue;
            }
            let x = &u.y[(a - u.start) as usize..(b - u.start) as usize];
            let y = &v.y[(a - v.start) as usize..(b - v.start) as usize];
            let mx = x.iter().sum::<f64>() / x.len() as f64;
            let my = y.iter().sum::<f64>() / y.len() as f64;
            let (mut xx, mut yy, mut xy) = (0., 0., 0.);
            for (&u, &v) in x.iter().zip(y) {
                let dx = u - mx;
                let dy = v - my;
                xx += dx * dx;
                yy += dy * dy;
                xy += dx * dy
            }
            let r = xy / pos(xx.sqrt() * yy.sqrt())?;
            cd += r * ((b - a) as f64).sqrt();
            lm += r * r * (b - a) as f64;
            pairs += 1
        }
    }
    Ok(Dependence {
        cd: cd / pos(pairs as f64)?.sqrt(),
        lm,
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
    let mut xx = M::zeros(k, k);
    let mut xy = V::zeros(k);
    let mut data = vec![];
    for u in &p.0 {
        let x = center(u.design());
        let y = center(col(&u.y));
        let b = fit(y.as_slice(), &x)?.b;
        xx += x.transpose() * &x;
        xy += x.transpose() * y.column(0);
        data.push((x, y, b))
    }
    let fe = xx.lu().solve(&xy).ok_or("singular FE")?;
    // Restricted FE residual scales determine the weighted FE center.
    let mut info = M::zeros(k, k);
    let mut rhs = V::zeros(k);
    let mut scales = Vec::with_capacity(data.len());
    for (x, y, _) in &data {
        let v = pos((y - x * &fe).norm_squared() / (x.nrows() - 1) as f64)?;
        info += x.transpose() * x / v;
        rhs += x.transpose() * y.column(0) / v;
        scales.push(v)
    }
    let weighted = info.lu().solve(&rhs).ok_or("singular weighted FE")?;
    let mut s = 0.;
    let mut var = 0.;
    for ((x, _, b), v) in data.into_iter().zip(scales) {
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
