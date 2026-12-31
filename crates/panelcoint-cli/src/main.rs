use panelcoint_core::{
    cointegration as co, diagnostics as diag, ecm,
    longrun::{estimate, Method, Pool},
    roots, Panel, Unit,
};
use std::{collections::BTreeMap, error::Error};
fn load(path: &str) -> Result<Panel, Box<dyn Error>> {
    let input = std::fs::read_to_string(path)?;
    let mut lines = input.lines();
    let header = lines.next().ok_or("missing header")?;
    let cols = header.split(',').count();
    if cols < 3 {
        return Err("expected unit,time,y[,x...]".into());
    }
    let mut units = BTreeMap::<&str, Unit>::new();
    for (i, line) in lines.enumerate() {
        let fields: Vec<_> = line.split(',').map(str::trim).collect();
        if fields.len() != cols || fields[0].is_empty() {
            return Err(format!("bad row {}", i + 2).into());
        }
        let time = fields[1].parse::<i32>()?;
        let u = units.entry(fields[0]).or_insert_with(|| Unit {
            start: time,
            y: vec![],
            x: vec![vec![]; cols - 3],
        });
        if time as i64 != u.start as i64 + u.y.len() as i64 {
            return Err(format!("dates must be consecutive at row {}", i + 2).into());
        }
        u.y.push(fields[2].parse()?);
        for (x, s) in u.x.iter_mut().zip(&fields[3..]) {
            x.push(s.parse()?)
        }
    }
    Ok(Panel::new(units.into_values().collect())?)
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    let usage="panelcoint <cd|slope|roots|cips|panic|pedroni|kao|johansen|ecm|block|sieve|fmols|dols> file.csv [lags=1] [bandwidth=3] [draws=999] [leads=0] [factors/block length/sieve order=1] [seed=42]";
    if args.get(1).is_some_and(|a| a == "--help") {
        println!("{usage}");
        return Ok(());
    }
    if args.len() < 3 || args.len() > 9 {
        return Err(usage.into());
    }
    let a = load(&args[2])?;
    let number = |i: usize, d: usize| args.get(i).map_or(Ok(d), |x| x.parse::<usize>());
    let p = number(3, 1)?;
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
            for pool in [Pool::Pooled, Pool::Weighted, Pool::GroupMean] {
                let v = estimate(&a, method, pool, bw)?;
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
