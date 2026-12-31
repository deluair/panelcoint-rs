use panelcoint_core::{
    cointegration as co, diagnostics as diag, ecm,
    input::{load, Missing},
    longrun::{estimate_with, Covariance, Method, Pool},
    roots,
};
use std::{
    error::Error,
    io::{self, Write},
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = Vec::new();
    let mut wide = false;
    let mut missing = Missing::Reject;
    let mut cov = None;
    for arg in std::env::args() {
        match arg.as_str() {
            "--wide" => wide = true,
            "--missing=trim" => missing = Missing::Trim,
            "--missing=longest" => missing = Missing::Longest,
            s if s.starts_with("--cov=") => cov = Some(s[6..].to_owned()),
            _ => args.push(arg),
        }
    }
    let usage="panelcoint <cd|slope|rolling-df|adf-aic|adf-bic|roots|roots-aic|roots-bic|cips|panic|pedroni|kao|johansen|ranks|ecm|block|sieve|fmols|dols> FILE [lags=1 or rolling window=252] [bandwidth=3] [draws=999] [leads=0] [factors/block length/sieve order=1] [seed=42] [--wide] [--missing=trim|longest] [--cov=longrun|hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac|bootstrap]";
    if args.get(1).is_some_and(|a| a == "--help") {
        println!("{usage}");
        return Ok(());
    }
    if args.len() < 3 || args.len() > 9 {
        return Err(usage.into());
    }
    if cov.is_some() && !matches!(args[1].as_str(), "fmols" | "dols") {
        return Err("--cov requires fmols or dols".into());
    }
    let loaded = load(&args[2], wide, missing)?;
    if loaded.discarded > 0 {
        eprintln!(
            "Discarded {} input rows across unit spans",
            loaded.discarded
        );
    }
    let a = loaded.panel;
    let number = |i: usize, d: usize| args.get(i).map_or(Ok(d), |x| x.parse::<usize>());
    let p = number(3, if args[1] == "rolling-df" { 252 } else { 1 })?;
    let bw = number(4, 3)?;
    let b = number(5, 999)?;
    let q = number(6, 0)?;
    let r = number(7, 1)?;
    let seed = number(8, 42)? as u64;
    let cfg = ecm::Ecm {
        lags: p,
        leads: q,
        bandwidth: bw,
    };
    match args[1].as_str() {
        "cd" => println!("{:?}", diag::dependence(&a)?),
        "slope" => println!("{:?}", diag::homogeneity(&a)?),
        "rolling-df" => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            if p < 4 || a.units().iter().any(|u| p > u.y.len()) {
                return Err("rolling window outside unit span".into());
            }
            let t = a.units()[0].y.len();
            let balanced = a.units().iter().all(|u| u.y.len() == t);
            let mut stats = vec![];
            if balanced {
                let values: Vec<_> = a.units().iter().flat_map(|u| u.y.iter().copied()).collect();
                stats.resize(a.units().len() * (t - p + 1), 0.);
                diag::rolling_df(&values, t, p, &mut stats)?;
            }
            writeln!(out, "unit,window_end,adf")?;
            for (j, (id, u)) in loaded.names.iter().zip(a.units()).enumerate() {
                let n = u.y.len() - p + 1;
                let unit = if balanced {
                    &stats[j * n..(j + 1) * n]
                } else {
                    stats.resize(n, 0.);
                    diag::rolling_df(&u.y, u.y.len(), p, &mut stats)?;
                    &stats[..]
                };
                let name = id.replace('"', "\"\"");
                for (i, v) in unit.iter().enumerate() {
                    let index = u.start as i64 + (i + p - 1) as i64;
                    if wide {
                        let date = loaded.sessions[index as usize].replace('"', "\"\"");
                        writeln!(out, "\"{name}\",\"{date}\",{v}")?;
                    } else {
                        writeln!(out, "\"{name}\",{index},{v}")?;
                    }
                }
            }
            out.flush()?;
        }
        m @ ("adf-aic" | "adf-bic" | "roots-aic" | "roots-bic") => {
            let rule = if m.ends_with("aic") {
                roots::Criterion::Aic
            } else {
                roots::Criterion::Bic
            };
            let selections = if m.starts_with("roots") {
                let (result, chosen) = roots::first_auto(&a, p, rule, bw, b, seed)?;
                println!("{result:?}");
                chosen
            } else {
                roots::select_adf(&a, p, rule)?
            };
            for (id, v) in loaded.names.iter().zip(selections) {
                println!("{id:?} {v:?}");
            }
        }
        "roots" => println!("{:?}", roots::first(&a, p, bw, b, seed)?),
        "cips" => println!("{:?}", roots::cips(&a, p)?),
        "panic" => {
            let v = roots::panic_test(&a, p, r, b, seed)?;
            if r > 1 {
                println!("MQc {:?}", v.mq_corrected(bw)?)
            }
            println!(
                "factor_adf {:?} individual_adf {:?} fisher {} standardized {}",
                v.factor_adf, v.individual_adf, v.fisher, v.standardized
            )
        }
        "pedroni" => println!("{:?}", co::pedroni_null(&a, p, bw, b, seed)?),
        "kao" => println!("{:?}", co::kao(&a, p, bw)?),
        "johansen" => println!("{:?}", co::fisher_johansen(&a, p, b, seed)?),
        "ranks" => {
            for (rank, v) in co::johansen_ranks(&a, p, b, seed)?.into_iter().enumerate() {
                println!("rank {rank} {v:?}");
            }
        }
        "ecm" => println!("{:?}", ecm::test(&a, cfg)?),
        m @ ("block" | "sieve") => {
            let scheme = if m == "block" {
                ecm::Bootstrap::Block(r)
            } else {
                ecm::Bootstrap::Sieve(r)
            };
            let (v, prob) = ecm::bootstrap(&a, cfg, scheme, b, seed)?;
            println!("{v:?} p = {prob:?}")
        }
        m @ ("fmols" | "dols") => {
            let method = if m == "fmols" {
                Method::Fmols
            } else {
                Method::Dols { leads: q, lags: p }
            };
            let covariance = match cov.as_deref().unwrap_or("longrun") {
                "longrun" => Covariance::LongRun,
                "hc0" => Covariance::Hc0,
                "hc1" => Covariance::Hc1,
                "hc2" => Covariance::Hc2,
                "hc3" => Covariance::Hc3,
                "crv1" => Covariance::Crv1,
                "crv2" => Covariance::Crv2,
                "crv3" => Covariance::Crv3,
                "hac" => Covariance::Hac,
                "bootstrap" => Covariance::Bootstrap { draws: b, seed },
                _ => return Err("unknown covariance estimator".into()),
            };
            for pool in [Pool::Pooled, Pool::Weighted, Pool::GroupMean] {
                let v = estimate_with(&a, method, pool, bw, covariance)?;
                println!(
                    "{pool:?} beta {:?} se {:?}",
                    v.beta.as_slice(),
                    v.se.as_slice()
                )
            }
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
