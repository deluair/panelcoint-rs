use panelcoint_core::{
    cointegration::*, diagnostics::*, ecm::*, longrun::*, roots::*, Panel, Unit,
};
fn series(code: &str) -> Vec<f64> {
    include_str!("../../../benchmarks/gdp.csv")
        .lines()
        .filter(|line| line.starts_with(code))
        .map(|line| {
            line.rsplit(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
                .ln()
        })
        .collect()
}
fn panel() -> Panel {
    Panel::new(
        [
            ("CAN", "USA"),
            ("AUS", "CHN"),
            ("FRA", "GBR"),
            ("BRA", "ARG"),
        ]
        .into_iter()
        .map(|(y, x)| Unit {
            start: 1960,
            y: series(y),
            x: vec![series(x)],
        })
        .collect(),
    )
    .unwrap()
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-8 * (1. + y.abs()), "{x} vs {y}")
}
#[test]
fn overlap_and_fast_path() {
    let p = panel();
    let mut z = vec![];
    for u in p.units() {
        let m = u.y.iter().sum::<f64>() / 65.;
        let s = u.y.iter().map(|x| (x - m).powi(2)).sum::<f64>().sqrt();
        z.extend(u.y.iter().map(|x| (x - m) / s))
    }
    let d = dependence(&p).unwrap();
    let a = normalized(&z, 65).unwrap();
    close(a.cd, d.cd);
    close(a.lm, d.lm);
    assert_eq!(d.pairs, 6);
    let mut u = p.units().to_vec();
    u[0].start = 1900;
    u[1].start = 1800;
    assert_eq!(dependence(&Panel::new(u).unwrap()).unwrap().pairs, 3)
}
#[test]
fn reject_invalid_inputs() {
    let p = panel();
    let mut v = p.units().to_vec();
    v[0].y[0] = f64::NAN;
    assert!(Panel::new(v).is_err());
    assert!(cips(&p, usize::MAX).is_err());
    assert!(panic_test(&p, 1, 4, 10, 0).is_err());
    assert!(estimate(
        &p,
        Method::Dols {
            lags: 40,
            leads: 40
        },
        Pool::Pooled,
        1
    )
    .is_err());
    let mut u = p.units().to_vec();
    for v in &mut u {
        v.x.push(v.x[0].clone())
    }
    assert!(pedroni(&Panel::new(u).unwrap(), 1, 2).is_err());
}
#[test]
fn factor_orthogonality() {
    let p = panel();
    let a = panic_test(&p, 1, 2, 99, 42).unwrap();
    for f in a.factors.column_iter() {
        for e in a.idiosyncratic.column_iter() {
            close(
                f.as_slice()
                    .windows(2)
                    .zip(e.as_slice().windows(2))
                    .map(|(x, y)| (x[1] - x[0]) * (y[1] - y[0]))
                    .sum(),
                0.,
            )
        }
    }
    assert!(a.standardized.is_finite())
}
#[test]
fn unbalanced() {
    let mut u = panel().units().to_vec();
    u[1].start += 5;
    u[1].y.drain(..5);
    u[1].x[0].drain(..5);
    let p = Panel::new(u).unwrap();
    let r = first(&p, 2, 3, 99, 9).unwrap();
    assert!([
        r.llc,
        r.ips,
        r.breitung,
        r.fisher_adf,
        r.fisher_pp,
        r.hadri,
        cips(&p, 2).unwrap().cips,
        homogeneity(&p).unwrap().adjusted,
        kao(&p, 1, 3).unwrap().adf,
        pedroni(&p, 1, 3).unwrap().panel_pp,
        fisher_johansen(&p, 1, 49, 3).unwrap().fisher_trace
    ]
    .iter()
    .all(|v| v.is_finite()));
}
#[test]
fn group_mean_and_scale() {
    let p = panel();
    for method in [Method::Fmols, Method::Dols { leads: 2, lags: 1 }] {
        for pool in [Pool::Pooled, Pool::Weighted, Pool::GroupMean] {
            let v = estimate(&p, method, pool, 3).unwrap();
            assert!(v.se[0] > 0.);
            if matches!(pool, Pool::GroupMean) {
                close(
                    v.beta[0],
                    v.individual.iter().map(|b| b[0]).sum::<f64>() / 4.,
                )
            }
            let mut u = p.units().to_vec();
            for a in &mut u {
                for x in &mut a.x[0] {
                    *x = 3. * *x + 9.
                }
            }
            let w = estimate(&Panel::new(u).unwrap(), method, pool, 3).unwrap();
            close(v.beta[0], w.beta[0] * 3.);
            close(v.se[0], w.se[0] * 3.)
        }
    }
}
#[test]
fn parallel_reproducibility() {
    let p = panel();
    let cfg = Ecm {
        lags: 1,
        leads: 1,
        bandwidth: 3,
    };
    for method in [Bootstrap::Block(4), Bootstrap::Sieve(2)] {
        let run = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| bootstrap(&p, cfg, method, 39, 7).unwrap().1)
        };
        let a = run(1);
        assert_eq!(a, run(3));
        assert!(a.iter().all(|&x| x > 0. && x <= 1.))
    }
}
#[test]
fn multiple_regressors_and_common_trends() {
    let mut u = panel().units().to_vec();
    for v in &mut u {
        v.x.push(series("CHE"))
    }
    let p = Panel::new(u).unwrap();
    let trends = panic_test(&p, 1, 2, 39, 7)
        .unwrap()
        .mq_corrected(3)
        .unwrap();
    close(trends[1], -16.212081682133867);
    for method in [Method::Fmols, Method::Dols { leads: 1, lags: 1 }] {
        let a = estimate(&p, method, Pool::Weighted, 3).unwrap();
        assert_eq!(a.beta.len(), 2);
        close(a.covariance[(1, 0)], a.covariance[(0, 1)]);
    }
    let (_, prob) = pedroni_null(&p, 1, 3, 39, 20).unwrap();
    assert!(prob.iter().all(|v| *v > 0. && *v <= 1.));
}
