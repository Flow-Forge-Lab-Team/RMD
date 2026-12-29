use rusqlite::{Connection, OpenFlags, params_from_iter};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    error::Error,
    io::{self, BufRead},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn cosine(q: &[f64], v: &[f64]) -> f64 {
    let (mut sum, mut correction, mut same) = (0.0_f64, 0.0, true);
    for (&a, &b) in q.iter().zip(v) {
        let x = a * b;
        same &= a == b;
        let next = sum + x;
        correction += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    let dot = sum + correction;
    if same {
        1.0
    } else if dot.abs() <= 4.0 * f64::EPSILON {
        0.0
    } else {
        dot.clamp(-1.0, 1.0)
    }
}

#[derive(Clone, Copy, Default)]
struct Pick {
    row: usize,
    priority: [f64; 3],
}

impl Pick {
    fn beats(self, other: Self) -> bool {
        self.priority > other.priority || (self.priority == other.priority && self.row < other.row)
    }
}

fn overlap(text: &[u8], terms: &[&[u8]]) -> u64 {
    let mut hits = 0;
    for word in text
        .split(|c| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        if let Some(k) = terms.iter().position(|t| word.eq_ignore_ascii_case(t)) {
            hits |= 1 << k;
        }
    }
    hits
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    collection: String,
    text: String,
    recency: bool,
    space: Option<String>,
    vector: Option<Vec<f64>>,
    eligible_ids: Option<Vec<String>>,
}

#[derive(Clone, Serialize)]
struct Hit {
    collection: String,
    source_id: String,
    revision: i64,
    text: String,
    timestamp: f64,
    #[serde(skip)]
    mask: u64,
}

#[derive(Clone)]
struct Choice {
    rank: Pick,
    hit: Hit,
}

fn offer(pool: &mut Vec<Choice>, rank: Pick, text: &str, hit: impl Fn() -> Hit) {
    if pool.len() == 5 && !rank.beats(pool[4].rank) {
        return;
    }
    if let Some(i) = pool.iter().position(|v| v.hit.text == text) {
        if !rank.beats(pool[i].rank) {
            return;
        }
        pool.remove(i);
    }
    if pool.len() == 5 {
        pool.pop();
    }
    let pos = pool.partition_point(|v| v.rank.beats(rank));
    pool.insert(pos, Choice { rank, hit: hit() });
}

fn unit(values: &[f64]) -> Result<Vec<f64>> {
    let max = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if max == 0.0 || !values.iter().all(|x| x.is_finite()) {
        return Err("invalid vector".into());
    }
    let mut q: Vec<_> = values.iter().map(|x| x / max).collect();
    let mut sum = 0.0;
    let mut error = 0.0;
    for &x in &q {
        let term = x * x;
        let next = sum + term;
        error += ((sum - next) + term) + x.mul_add(x, -term);
        sum = next;
    }
    let norm = (sum + error).sqrt();
    for v in &mut q {
        *v /= norm
    }
    Ok(q)
}

fn band(score: f64) -> f64 {
    let scaled = score * 100.0;
    if scaled.fract() == 0.5 {
        let rem = score.mul_add(100.0, -scaled);
        if rem > 0.0 {
            return scaled.ceil();
        }
        if rem < 0.0 {
            return scaled.floor();
        }
    }
    scaled.round_ties_even()
}

fn search(db: &Connection, q: &Query) -> Result<Option<Vec<Hit>>> {
    if q.collection.trim().is_empty() || q.space.is_some() != q.vector.is_some() {
        return Err("invalid query".into());
    }
    let query = q.text.to_ascii_lowercase();
    if !query
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c.is_ascii_whitespace())
    {
        return Err("expected simple ASCII terms".into());
    }
    let mut terms: Vec<_> = query.split_ascii_whitespace().map(str::as_bytes).collect();
    terms.sort_unstable();
    terms.dedup();
    if terms.len() > 64 {
        return Err("too many terms".into());
    }
    let mut numeric = 0u64;
    for (i, t) in terms.iter().enumerate() {
        if t.iter().any(u8::is_ascii_digit) {
            numeric |= 1 << i
        }
    }
    let allowed = q
        .eligible_ids
        .as_ref()
        .map(|ids| ids.iter().map(String::as_str).collect::<HashSet<_>>());
    if allowed.as_ref().is_some_and(HashSet::is_empty) {
        return Ok(Some(vec![]));
    }
    let normalized = q
        .vector
        .as_deref()
        .map(unit)
        .transpose()?
        .unwrap_or_default();
    let mut vector = vec![0.0; normalized.len()];
    let mut params = Vec::new();
    let expr = if let Some(space) = &q.space {
        params.push(space.as_str());
        "CASE WHEN space = ? THEN vector END"
    } else {
        "NULL"
    };
    params.push(&q.collection);
    let mut clause = String::from("status = 'active' ORDER BY revision");
    if let Some(ids) = &allowed
        && ids.len() <= 512
    {
        clause = format!(
            "+status = 'active' AND source_id IN ({}) ORDER BY +revision",
            vec!["?"; ids.len()].join(",")
        );
        params.extend(ids.iter().copied());
    }
    let source = format!("FROM rmd_passages WHERE collection = ? AND {clause}");
    let sql = format!("SELECT source_id,revision,text,timestamp,{expr} {source}");
    let mut statement = db.prepare_cached(&sql)?;
    let mut rows = statement.query(params_from_iter(params.iter()))?;
    let mut semantic = Vec::with_capacity(5);
    let mut lexical = Vec::with_capacity(5);
    let mut best: Vec<Option<Choice>> = vec![None; terms.len()];
    let mut pos = 0;
    while let Some(row) = rows.next()? {
        let id = row.get_ref(0)?.as_str()?;
        if allowed.as_ref().is_some_and(|s| !s.contains(id)) {
            continue;
        }
        let rev = row.get::<_, i64>(1)?;
        let text = row.get_ref(2)?.as_str()?;
        let ts = row.get::<_, f64>(3)?;
        if !text.is_ascii() {
            return Ok(None);
        }
        if !ts.is_finite() {
            return Err("invalid passage".into());
        }
        let sim = if let Some(blob) = row.get_ref(4)?.as_blob_or_null()? {
            if blob.len() != 8 * vector.len() {
                return Ok(None);
            }
            for (x, bytes) in vector.iter_mut().zip(blob.as_chunks::<8>().0) {
                *x = f64::from_le_bytes(*bytes);
            }
            cosine(&normalized, &vector)
        } else {
            0.0
        };
        let mask = overlap(text.as_bytes(), &terms);
        let hit = || Hit {
            collection: q.collection.clone(),
            source_id: id.into(),
            revision: rev,
            text: text.into(),
            timestamp: ts,
            mask,
        };
        let time = if q.recency { ts } else { 0.0 };
        if sim > 0.0 {
            let key = if q.recency { band(sim) } else { 0.0 };
            offer(
                &mut semantic,
                Pick {
                    row: pos,
                    priority: [key, time, sim],
                },
                text,
                hit,
            );
        }
        if mask != 0 {
            let rank = Pick {
                row: pos,
                priority: [
                    (mask & numeric).count_ones() as f64,
                    mask.count_ones() as f64,
                    time,
                ],
            };
            offer(&mut lexical, rank, text, hit);
            let mut bits = mask;
            while bits != 0 {
                let slot = &mut best[bits.trailing_zeros() as usize];
                if slot.as_ref().is_none_or(|v| rank.beats(v.rank)) {
                    *slot = Some(Choice { rank, hit: hit() })
                }
                bits &= bits - 1;
            }
        }
        pos += 1;
    }
    let mut chosen: Vec<_> = semantic.into_iter().map(|c| c.hit).collect();
    if chosen.len() < 5 {
        for entry in lexical {
            if !chosen.iter().any(|v| v.text == entry.hit.text) {
                chosen.push(entry.hit)
            }
            if chosen.len() == 5 {
                break;
            }
        }
        return Ok(Some(chosen));
    }
    let present = chosen.iter().fold(0, |a, h| a | h.mask);
    let found = best.iter().flatten().fold(0, |a, c| a | c.hit.mask);
    let missing = found & !present;
    if missing == 0 {
        return Ok(Some(chosen));
    }
    let mut important = numeric;
    if found & !numeric != 0 {
        let mut counts = [0usize; 64];
        let mut size = 0;
        let mut tally = |text: &str| {
            size += 1;
            let mut bits = overlap(text.as_bytes(), &terms);
            while bits != 0 {
                counts[bits.trailing_zeros() as usize] += 1;
                bits &= bits - 1;
            }
        };
        if let Some(ids) = allowed {
            let mut stmt = db.prepare_cached(&format!("SELECT source_id,text {source}"))?;
            let mut rows = stmt.query(params_from_iter(
                params.iter().skip(q.space.is_some() as usize),
            ))?;
            let mut seen = HashSet::new();
            while let Some(row) = rows.next()? {
                if ids.contains(row.get_ref(0)?.as_str()?) {
                    let text = row.get_ref(1)?.as_str()?;
                    if seen.insert(text.to_owned()) {
                        tally(text)
                    }
                }
            }
        } else {
            let mut stmt = db.prepare_cached(
                "SELECT DISTINCT text FROM rmd_passages WHERE collection = ? AND status = 'active'",
            )?;
            let mut rows = stmt.query([&q.collection])?;
            while let Some(row) = rows.next()? {
                tally(row.get_ref(0)?.as_str()?)
            }
        }
        for (i, &count) in counts.iter().enumerate().take(terms.len()) {
            if count <= 5.max(size / 100) {
                important |= 1 << i
            }
        }
    }
    let extra = best
        .into_iter()
        .flatten()
        .filter(|c| c.hit.mask & important & missing != 0)
        .reduce(|a, b| if a.rank.beats(b.rank) { a } else { b });
    if let Some(extra) = extra {
        for i in (0..chosen.len()).rev() {
            let retained = chosen
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .fold(extra.hit.mask, |a, (_, h)| a | h.mask);
            if (important & present & !retained) == 0 {
                chosen.remove(i);
                chosen.push(extra.hit);
                break;
            }
        }
    }
    Ok(Some(chosen))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("usage: rmd-search INDEX")?;
    if args.next().is_some() {
        return Err("usage: rmd-search INDEX".into());
    }
    if path == "--help" {
        println!(
            "Usage: rmd-search INDEX | --backend\nRead one JSON query per line and write one JSON result per line."
        );
        return Ok(());
    }
    if path == "--backend" {
        println!("rust");
        return Ok(());
    }
    let mut db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let version: i64 = db.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version != 2 {
        return Err("expected an RMD version 2 index".into());
    }
    for line in io::stdin().lock().lines() {
        let q: Query = serde_json::from_str(&line?)?;
        let tx = db.transaction()?;
        let hits = search(&tx, &q)?;
        tx.commit()?;
        println!("{}", serde_json::to_string(&hits)?);
    }
    Ok(())
}
