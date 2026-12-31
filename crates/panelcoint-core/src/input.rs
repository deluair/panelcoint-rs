//! Read long panels or wide, date-indexed series without bridging missing dates.
use super::{Panel, Unit};
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs::File,
    io::Read,
    path::Path,
};

type ReadResult<T> = Result<T, Box<dyn Error>>;
type Rows = BTreeMap<String, BTreeMap<i32, Option<Vec<f64>>>>;

#[derive(Clone, Copy, PartialEq)]
pub enum Missing {
    Reject,
    Trim,
    Longest,
}

pub struct Loaded {
    pub panel: Panel,
    pub names: Vec<String>,
    pub regressors: Vec<String>,
    pub discarded: usize,
    pub sessions: Vec<String>,
}

fn number(field: &str) -> ReadResult<Option<f64>> {
    let s = field.trim();
    if s.is_empty()
        || s == "."
        || ["na", "n/a", "null", "nan"]
            .iter()
            .any(|m| s.eq_ignore_ascii_case(m))
    {
        return Ok(None);
    }
    let x: f64 = s.parse()?;
    if !x.is_finite() {
        return Err("infinite value".into());
    }
    Ok(Some(x))
}

fn insert(rows: &mut Rows, id: &str, time: &str, values: &[&str]) -> ReadResult<()> {
    let id = id.trim();
    if id.is_empty() {
        return Err("empty unit".into());
    }
    let time = time.trim().parse::<i32>()?;
    let unit = rows.entry(id.to_owned()).or_default();
    let mut v = Vec::with_capacity(values.len());
    for &field in values {
        if let Some(x) = number(field)? {
            v.push(x);
        }
    }
    if unit
        .insert(time, (v.len() == values.len()).then_some(v))
        .is_some()
    {
        return Err(format!("duplicate observation {id} at {time}").into());
    }
    Ok(())
}

fn scalar(v: &Value) -> ReadResult<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Null => Ok(String::new()),
        _ => Err("expected a string, number or null".into()),
    }
}

fn json(file: impl Read, rows: &mut Rows) -> ReadResult<Vec<String>> {
    let records: Vec<BTreeMap<String, Value>> = serde_json::from_reader(file)?;
    let first = records.first().ok_or("empty JSON panel")?;
    let mut keys = vec!["unit".to_owned(), "time".to_owned(), "y".to_owned()];
    keys.extend(
        first
            .keys()
            .filter(|k| !matches!(k.as_str(), "unit" | "time" | "y"))
            .cloned(),
    );
    for (i, record) in records.iter().enumerate() {
        if record.len() != keys.len() || keys.iter().any(|key| !record.contains_key(key)) {
            return Err(
                format!("invalid unit,time,y or regressor keys in record {}", i + 1).into(),
            );
        }
        let fields = keys
            .iter()
            .map(|k| scalar(&record[k]))
            .collect::<ReadResult<Vec<_>>>()?;
        insert(
            rows,
            &fields[0],
            &fields[1],
            &fields[2..].iter().map(String::as_str).collect::<Vec<_>>(),
        )
        .map_err(|e| format!("record {}: {e}", i + 1))?;
    }
    Ok(keys.split_off(3))
}

fn span(
    id: &str,
    count: usize,
    dates: impl Iterator<Item = (i32, bool)>,
    missing: Missing,
) -> ReadResult<(i32, usize)> {
    let mut run = 0;
    let mut best = 0;
    let mut end = 0;
    let mut last = None;
    let mut complete = 0;
    for (t, valid) in dates {
        if last != t.checked_sub(1) || !valid {
            run = 0;
        }
        last = Some(t);
        if valid {
            complete += 1;
            run += 1;
            if run > best {
                best = run;
                end = t;
            }
        }
    }
    if (missing == Missing::Reject && best != count)
        || (missing == Missing::Trim && best != complete)
    {
        return Err(format!("missing values or date gaps in {id}").into());
    }
    if best < 8 {
        return Err(format!("fewer than eight consecutive complete observations in {id}").into());
    }
    Ok(((i64::from(end) + 1 - best as i64) as i32, best))
}

fn wide_csv(
    mut reader: csv::Reader<Box<dyn Read>>,
    columns: &[&str],
    missing: Missing,
) -> ReadResult<Loaded> {
    let mut sessions = Vec::<String>::new();
    let mut series: Vec<_> = columns[1..].iter().map(|&id| (id, Vec::new())).collect();
    for (i, record) in reader.records().enumerate() {
        let rec = record?;
        if i >= i32::MAX as usize
            || rec[0].is_empty()
            || sessions.last().is_some_and(|prev| &rec[0] <= prev.as_str())
        {
            return Err(format!("invalid session label or order at row {}", i + 2).into());
        }
        sessions.push(rec[0].to_owned());
        for ((id, values), field) in series.iter_mut().zip(rec.iter().skip(1)) {
            let value = number(field).map_err(|e| format!("{id} at {}: {e}", &rec[0]))?;
            values.push(value.unwrap_or(f64::NAN));
        }
    }
    series.sort_unstable_by_key(|(id, _)| *id);
    let mut discarded = 0;
    let mut names = Vec::new();
    let mut units = Vec::new();
    for (id, mut y) in series {
        let (start, best) = span(
            id,
            y.len(),
            y.iter().enumerate().map(|(i, v)| (i as i32, v.is_finite())),
            missing,
        )?;
        discarded += y.len() - best;
        y.copy_within(start as usize..start as usize + best, 0);
        y.truncate(best);
        names.push(id.to_owned());
        units.push(Unit {
            start,
            y,
            x: vec![],
        });
    }
    Ok(Loaded {
        panel: Panel::new(units)?,
        names,
        regressors: vec![],
        discarded,
        sessions,
    })
}

/// Long CSV columns are positional. JSON is an array of objects with unit,time,y
/// and optional named regressors. Wide CSV uses sorted session labels as an index.
pub fn load(path: impl AsRef<Path>, wide: bool, missing: Missing) -> ReadResult<Loaded> {
    let path = path.as_ref();
    let mut file: Box<dyn Read> = Box::new(File::open(path)?);
    let name = path.to_string_lossy().to_ascii_lowercase();
    let name = if let Some(name) = name.strip_suffix(".gz") {
        file = Box::new(MultiGzDecoder::new(file));
        name
    } else {
        &name
    };
    let mut rows = Rows::new();
    let regressors = if name.ends_with(".json") {
        if wide {
            return Err("wide mode requires CSV".into());
        }
        json(file, &mut rows)?
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(file);
        let header = reader.headers()?.clone();
        let columns: Vec<_> = header.iter().collect();
        if columns.len() < 3
            || columns.contains(&"")
            || columns.iter().collect::<BTreeSet<_>>().len() != columns.len()
        {
            return Err("expected at least three distinct, named columns".into());
        }
        if wide {
            return wide_csv(reader, &columns, missing);
        }
        for (i, record) in reader.records().enumerate() {
            let rec = record?;
            insert(
                &mut rows,
                &rec[0],
                &rec[1],
                &rec.iter().skip(2).collect::<Vec<_>>(),
            )
            .map_err(|e| format!("row {}: {e}", i + 2))?;
        }
        columns[3..].iter().map(|s| s.to_string()).collect()
    };
    let mut units = Vec::new();
    let mut names = Vec::new();
    let mut discarded = 0;
    for (id, data) in rows {
        let (start, best) = span(
            &id,
            data.len(),
            data.iter().map(|(&t, v)| (t, v.is_some())),
            missing,
        )?;
        let end = (i64::from(start) + best as i64 - 1) as i32;
        discarded += data.len() - best;

        let mut u = Unit {
            start,
            y: Vec::with_capacity(best),
            x: vec![vec![]; regressors.len()],
        };
        for v in data.range(start..=end).filter_map(|(_, v)| v.as_ref()) {
            u.y.push(v[0]);
            for (x, &value) in u.x.iter_mut().zip(&v[1..]) {
                x.push(value);
            }
        }
        units.push(u);
        names.push(id);
    }
    Ok(Loaded {
        panel: Panel::new(units)?,
        names,
        regressors,
        discarded,
        sessions: vec![],
    })
}
