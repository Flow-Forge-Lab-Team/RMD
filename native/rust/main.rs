use rusqlite::{Connection, OpenFlags, params_from_iter};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    error::Error,
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const JSON_EACH_LIMIT: usize = 16384;
const SMALL_SCOPE_LIMIT: usize = 2048;

fn is_sep(b: u8) -> bool {
    matches!(b, b'.' | b'/' | b'-')
}

fn is_ref_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn valid_ascii_reference(bytes: &[u8]) -> bool {
    if bytes.is_empty() || !is_ref_word(bytes[0]) || !is_ref_word(*bytes.last().unwrap()) {
        return false;
    }
    let mut prev_sep = false;
    for &b in bytes {
        if is_ref_word(b) {
            prev_sep = false;
        } else if is_sep(b) && !prev_sep {
            prev_sep = true;
        } else {
            return false;
        }
    }
    true
}

fn has_reference(text: &str, reference: &str) -> bool {
    let bytes = text.as_bytes();
    let rlen = reference.len();
    let mut start = 0;
    while let Some(offset) = text[start..].find(reference) {
        let i = start + offset;
        let j = i + rlen;
        let start_bad = i > 0
            && (is_ref_word(bytes[i - 1])
                || (i >= 2 && is_sep(bytes[i - 1]) && is_ref_word(bytes[i - 2])));
        let end_bad = j < bytes.len()
            && (is_ref_word(bytes[j])
                || (j + 1 < bytes.len() && is_sep(bytes[j]) && is_ref_word(bytes[j + 1])));
        if !start_bad && !end_bad {
            return true;
        }
        start = i + 1;
    }
    false
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

#[inline(always)]
fn dot2_step(s: &mut f64, c: &mut f64, a: f64, b: f64) {
    let p = a * b;
    let ep = a.mul_add(b, -p);
    let (next, es) = two_sum(*s, p);
    *s = next;
    *c += es + ep;
}

fn cosine(q: &[f64], qblob: &[u8], blob: &[u8]) -> f64 {
    if blob == qblob {
        return 1.0;
    }
    let chunks = blob.as_chunks::<8>().0;
    let (mut s0, mut c0) = (0.0_f64, 0.0_f64);
    let (mut s1, mut c1) = (0.0_f64, 0.0_f64);
    let (mut s2, mut c2) = (0.0_f64, 0.0_f64);
    let (mut s3, mut c3) = (0.0_f64, 0.0_f64);
    let (q_chunks, q_rem) = q.as_chunks::<4>();
    let (b_chunks, b_rem) = chunks.as_chunks::<4>();
    for (qc, bc) in q_chunks.iter().zip(b_chunks) {
        dot2_step(&mut s0, &mut c0, qc[0], f64::from_le_bytes(bc[0]));
        dot2_step(&mut s1, &mut c1, qc[1], f64::from_le_bytes(bc[1]));
        dot2_step(&mut s2, &mut c2, qc[2], f64::from_le_bytes(bc[2]));
        dot2_step(&mut s3, &mut c3, qc[3], f64::from_le_bytes(bc[3]));
    }
    for (&a, &b) in q_rem.iter().zip(b_rem) {
        dot2_step(&mut s0, &mut c0, a, f64::from_le_bytes(b));
    }
    let (s01, e01) = two_sum(s0, s1);
    let (s23, e23) = two_sum(s2, s3);
    let (sum, e0123) = two_sum(s01, s23);
    let dot = sum + (c0 + c1 + c2 + c3 + e01 + e23 + e0123);
    if dot.abs() <= 4.0 * f64::EPSILON {
        0.0
    } else {
        dot.clamp(-1.0, 1.0)
    }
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

#[derive(Clone, Copy, Default)]
struct Pick {
    row: i64,
    priority: [f64; 6],
}

impl Pick {
    fn beats(self, other: Self) -> bool {
        self.priority > other.priority || (self.priority == other.priority && self.row < other.row)
    }
}

struct ParsedQuery<'a> {
    raw_words: Vec<&'a [u8]>,
    simple_segs: Vec<(usize, &'a [u8])>,
    compounds: Vec<(usize, &'a [u8], bool)>,
    code_parts: Vec<&'a [u8]>,
    code_compounds: Vec<(usize, u64)>,
    term_count: usize,
    numeric: u64,
}

impl<'a> ParsedQuery<'a> {
    fn add_term(terms: &mut Vec<&'a [u8]>, word: &'a [u8]) -> Option<usize> {
        if let Some(idx) = terms.iter().position(|&t| t == word) {
            return Some(idx);
        }
        let idx = terms.len();
        if idx >= 64 {
            return None;
        }
        terms.push(word);
        Some(idx)
    }

    fn parse(query_lower: &'a str) -> Option<Self> {
        let bytes = query_lower.as_bytes();
        let mut raw_words: Vec<&'a [u8]> = Vec::new();
        let mut terms: Vec<&'a [u8]> = Vec::new();
        let mut simple_segs: Vec<(usize, &'a [u8])> = Vec::new();
        let mut compounds: Vec<(usize, &'a [u8], bool)> = Vec::new();
        let mut code_parts: Vec<&'a [u8]> = Vec::new();
        let mut code_compounds: Vec<(usize, u64)> = Vec::new();
        let mut numeric = 0u64;
        let mut i = 0;
        while i < bytes.len() {
            if !bytes[i].is_ascii_alphanumeric() {
                i += 1;
                continue;
            }
            let tok_start = i;
            let mut segs: Vec<&'a [u8]> = Vec::new();
            loop {
                let s = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                segs.push(&bytes[s..i]);
                if i + 1 < bytes.len() && is_sep(bytes[i]) && bytes[i + 1].is_ascii_alphanumeric() {
                    i += 1;
                } else {
                    break;
                }
            }
            let token = &bytes[tok_start..i];
            if raw_words.contains(&token) {
                continue;
            }
            if raw_words.len() >= 64 {
                return None;
            }
            raw_words.push(token);
            let has_sep = segs.len() > 1;
            let has_digit = token.iter().any(u8::is_ascii_digit);
            if has_sep && has_digit {
                let k = Self::add_term(&mut terms, token)?;
                numeric |= 1u64 << k;
                if !compounds.iter().any(|&(idx, _, _)| idx == k) {
                    let mut mask = 0u64;
                    for &seg in &segs {
                        let p = if let Some(idx) = code_parts.iter().position(|&x| x == seg) {
                            idx
                        } else {
                            let idx = code_parts.len();
                            if idx >= 64 {
                                return None;
                            }
                            code_parts.push(seg);
                            idx
                        };
                        mask |= 1u64 << p;
                    }
                    compounds.push((k, token, true));
                    code_compounds.push((k, mask));
                }
            } else if has_sep {
                let k = Self::add_term(&mut terms, token)?;
                if !compounds.iter().any(|&(idx, _, _)| idx == k) {
                    compounds.push((k, token, false));
                }
                for &seg in &segs {
                    let sk = Self::add_term(&mut terms, seg)?;
                    if !simple_segs.iter().any(|&(idx, _)| idx == sk) {
                        simple_segs.push((sk, seg));
                    }
                }
            } else {
                let k = Self::add_term(&mut terms, token)?;
                if has_digit {
                    numeric |= 1u64 << k;
                }
                if !simple_segs.iter().any(|&(idx, _)| idx == k) {
                    simple_segs.push((k, token));
                }
            }
        }
        Some(Self {
            raw_words,
            simple_segs,
            compounds,
            code_parts,
            code_compounds,
            term_count: terms.len(),
            numeric,
        })
    }

    fn match_text(&self, text: &[u8], check_coverage: bool) -> (u64, u64, u64) {
        let mut req_mask = 0u64;
        let mut exact_mask = 0u64;
        let mut overlap = 0u64;
        let mut seen_parts = 0u64;
        let mut i = 0;
        while i < text.len() {
            if !text[i].is_ascii_alphanumeric() {
                i += 1;
                continue;
            }
            let tok_start = i;
            let mut multi = false;
            loop {
                let s = i;
                while i < text.len() && text[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let seg = &text[s..i];
                for &(k, t) in &self.simple_segs {
                    if seg.eq_ignore_ascii_case(t) {
                        overlap |= 1u64 << k;
                        break;
                    }
                }
                if !self.code_parts.is_empty()
                    && let Some(p) = self
                        .code_parts
                        .iter()
                        .position(|t| seg.eq_ignore_ascii_case(t))
                {
                    seen_parts |= 1u64 << p;
                }
                if i + 1 < text.len() && is_sep(text[i]) && text[i + 1].is_ascii_alphanumeric() {
                    multi = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let tok = &text[tok_start..i];
            if check_coverage
                && let Some(r) = self
                    .raw_words
                    .iter()
                    .position(|t| tok.eq_ignore_ascii_case(t))
            {
                req_mask |= 1u64 << r;
            }
            if multi && !self.compounds.is_empty() {
                for &(k, t, is_code) in &self.compounds {
                    if tok.eq_ignore_ascii_case(t) {
                        overlap |= 1u64 << k;
                        if is_code {
                            exact_mask |= 1u64 << k;
                        }
                        break;
                    }
                }
            }
        }
        for &(k, need) in &self.code_compounds {
            if seen_parts & need == need {
                overlap |= 1u64 << k;
            }
        }
        (req_mask, exact_mask, overlap)
    }

    fn fts_query(&self, collection: &str) -> String {
        let mut col = String::with_capacity(1 + collection.len() * 2);
        col.push('c');
        for b in collection.as_bytes() {
            let _ = write!(col, "{b:02x}");
        }
        let mut clauses = Vec::with_capacity(self.simple_segs.len() + self.code_compounds.len());
        for &(_, seg) in &self.simple_segs {
            let s = std::str::from_utf8(seg).unwrap();
            clauses.push(format!("\"{s}\""));
        }
        for &(_, tok, is_code) in &self.compounds {
            if is_code {
                let s = std::str::from_utf8(tok).unwrap();
                let parts: Vec<String> = s
                    .split(['.', '/', '-'])
                    .map(|p| format!("\"{p}\""))
                    .collect();
                clauses.push(format!("({})", parts.join(" AND ")));
            }
        }
        format!("col:{col} AND ({})", clauses.join(" OR "))
    }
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
    #[serde(default)]
    min_similarity: f64,
    #[serde(default)]
    required_reference: Option<String>,
    #[serde(default)]
    min_lexical_coverage: f64,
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
    #[serde(skip)]
    exact_mask: u64,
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
        dot2_step(&mut sum, &mut error, x, x);
    }
    let h = (sum + error).sqrt();
    let p = h * h;
    let norm = h + (((sum - p) - h.mul_add(h, -p)) + error) / (2.0 * h);
    for v in &mut q {
        *v = *v / norm + 0.0;
    }
    Ok(q)
}

fn search(db: &Connection, q: &Query) -> Result<Option<Vec<Hit>>> {
    if q.collection.trim().is_empty() || q.space.is_some() != q.vector.is_some() {
        return Err("invalid query".into());
    }
    if !(0.0..=1.0).contains(&q.min_similarity) || !(0.0..=1.0).contains(&q.min_lexical_coverage) {
        return Err("invalid threshold".into());
    }
    if !q.text.is_ascii() {
        return Ok(None);
    }
    let req_ref = q.required_reference.as_deref();
    if let Some(reference) = req_ref {
        if !reference.is_ascii() {
            return Ok(None);
        }
        if !valid_ascii_reference(reference.as_bytes()) {
            return Err("invalid reference".into());
        }
    }
    let query_lower = q.text.to_ascii_lowercase();
    let Some(pq) = ParsedQuery::parse(&query_lower) else {
        return Ok(None);
    };
    let check_coverage = q.min_lexical_coverage > 0.0
        && !pq.raw_words.is_empty()
        && !req_ref.is_some_and(|r| has_reference(&q.text, r));
    let allowed = q
        .eligible_ids
        .as_ref()
        .map(|ids| ids.iter().map(String::as_str).collect::<HashSet<_>>());
    if allowed.as_ref().is_some_and(HashSet::is_empty) {
        return Ok(Some(vec![]));
    }
    if q.vector.is_none() && pq.term_count == 0 {
        return Ok(Some(vec![]));
    }
    let normalized = q
        .vector
        .as_deref()
        .map(unit)
        .transpose()?
        .unwrap_or_default();
    let qblob: Vec<u8> = normalized.iter().flat_map(|x| x.to_le_bytes()).collect();
    let indexed = allowed.as_ref().is_some_and(|s| s.len() <= JSON_EACH_LIMIT);
    let ids_json = if indexed {
        Some(serde_json::to_string(
            &allowed.as_ref().unwrap().iter().copied().collect::<Vec<_>>(),
        )?)
    } else {
        None
    };
    let use_fts = q.vector.is_none()
        && pq.term_count > 0
        && allowed.as_ref().is_none_or(|s| s.len() > SMALL_SCOPE_LIMIT);
    let fts_q = if use_fts {
        Some(pq.fts_query(&q.collection))
    } else {
        None
    };
    let ref_clause = if req_ref.is_some() {
        " AND instr(p.text, ?) > 0"
    } else {
        ""
    };

    let mut params: Vec<&str> = Vec::new();
    let sql = if use_fts {
        params.push(fts_q.as_deref().unwrap());
        params.push(&q.collection);
        if let Some(r) = req_ref {
            params.push(r);
        }
        format!(
            "SELECT p.source_id,p.revision,p.text,p.timestamp,NULL \
             FROM rmd_fts f JOIN rmd_passages p ON p.revision = f.rowid \
             WHERE rmd_fts MATCH ? AND p.collection = ? AND p.status = 'active'{ref_clause}"
        )
    } else {
        let expr = if let Some(space) = &q.space {
            params.push(space.as_str());
            "CASE WHEN p.space = ? THEN p.vector END"
        } else {
            "NULL"
        };
        params.push(&q.collection);
        let scope_clause = if indexed {
            params.push(ids_json.as_deref().unwrap());
            "+p.status = 'active' AND p.source_id IN (SELECT value FROM json_each(?))"
        } else {
            "p.status = 'active'"
        };
        if let Some(r) = req_ref {
            params.push(r);
        }
        format!(
            "SELECT p.source_id,p.revision,p.text,p.timestamp,{expr} \
             FROM rmd_passages p WHERE p.collection = ? AND {scope_clause}{ref_clause}"
        )
    };

    let filter_in_rust = allowed.is_some() && (use_fts || !indexed);
    let mut statement = db.prepare_cached(&sql)?;
    let mut rows = statement.query(params_from_iter(params.iter()))?;
    let mut codes: Vec<Choice> = Vec::with_capacity(5);
    let mut semantic: Vec<Choice> = Vec::with_capacity(5);
    let mut lexical: Vec<Choice> = Vec::with_capacity(5);
    let mut best: Vec<Option<Choice>> = vec![None; pq.term_count];

    while let Some(row) = rows.next()? {
        let id = row.get_ref(0)?.as_str()?;
        if filter_in_rust && !allowed.as_ref().unwrap().contains(id) {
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
        if let Some(r) = req_ref
            && !has_reference(text, r)
        {
            continue;
        }
        let sim = if let Some(blob) = row.get_ref(4)?.as_blob_or_null()? {
            if blob.len() != qblob.len() {
                return Ok(None);
            }
            cosine(&normalized, &qblob, blob)
        } else {
            0.0
        };
        let (req_mask, exact_mask, mask) = if pq.term_count == 0 {
            (0, 0, 0)
        } else {
            pq.match_text(text.as_bytes(), check_coverage)
        };
        let exact_codes = exact_mask.count_ones() as f64;
        let num_ov = (mask & pq.numeric).count_ones() as f64;
        let ov_len = mask.count_ones() as f64;
        let time_val = if q.recency { ts } else { 0.0 };
        let hit = || Hit {
            collection: q.collection.clone(),
            source_id: id.into(),
            revision: rev,
            text: text.into(),
            timestamp: ts,
            mask,
            exact_mask,
        };
        if sim > 0.0 && sim >= q.min_similarity {
            let sim_band = if q.recency { band(sim) } else { sim };
            offer(
                &mut semantic,
                Pick {
                    row: rev,
                    priority: [sim_band, num_ov, exact_codes, ov_len, time_val, sim],
                },
                text,
                hit,
            );
        }
        if mask != 0
            && (!check_coverage
                || (req_mask.count_ones() as f64) / (pq.raw_words.len() as f64)
                    >= q.min_lexical_coverage)
        {
            let sim_pos = sim.max(0.0);
            let sim_key = if q.recency { band(sim_pos) } else { sim_pos };
            let rank = Pick {
                row: rev,
                priority: [num_ov, exact_codes, ov_len, sim_key, time_val, 0.0],
            };
            offer(&mut lexical, rank, text, hit);
            if exact_codes > 0.0 {
                let code_rank = Pick {
                    row: rev,
                    priority: [num_ov, exact_codes, ov_len, time_val, sim_key, 0.0],
                };
                offer(&mut codes, code_rank, text, hit);
            }
            let mut bits = mask;
            while bits != 0 {
                let slot = &mut best[bits.trailing_zeros() as usize];
                if slot.as_ref().is_none_or(|v| rank.beats(v.rank)) {
                    *slot = Some(Choice { rank, hit: hit() });
                }
                bits &= bits - 1;
            }
        }
    }

    let mut chosen: Vec<Hit> = Vec::with_capacity(5);
    for pool in [codes, semantic, lexical] {
        if chosen.len() == 5 {
            break;
        }
        for entry in pool {
            if chosen.len() == 5 {
                break;
            }
            if !chosen.iter().any(|v| v.text == entry.hit.text) {
                chosen.push(entry.hit);
            }
        }
    }
    let found = best.iter().flatten().fold(0, |a, c| a | c.hit.mask);
    if chosen.len() < 5 || found == 0 {
        return Ok(Some(chosen));
    }
    let present = chosen.iter().fold(0, |a, h| a | h.mask);
    let present_exact = chosen.iter().fold(0, |a, h| a | h.exact_mask);
    let missing = found & !present;
    if missing == 0 {
        return Ok(Some(chosen));
    }
    let mut important = pq.numeric;
    if (found | present) & !pq.numeric != 0 {
        let mut counts = [0usize; 64];
        let mut size = 0;
        let (select_cols, scope_sql) = if indexed {
            (
                "DISTINCT p.text",
                "+p.status = 'active' AND p.source_id IN (SELECT value FROM json_each(?))",
            )
        } else if allowed.is_none() {
            ("DISTINCT p.text", "p.status = 'active'")
        } else {
            ("p.source_id, p.text", "p.status = 'active'")
        };
        let mut dparams: Vec<&str> = vec![&q.collection];
        if indexed {
            dparams.push(ids_json.as_deref().unwrap());
        }
        if let Some(r) = req_ref {
            dparams.push(r);
        }
        let mut stmt = db.prepare_cached(&format!(
            "SELECT {select_cols} FROM rmd_passages p WHERE p.collection = ? AND {scope_sql}{ref_clause}"
        ))?;
        let mut rows = stmt.query(params_from_iter(dparams.iter()))?;
        let mut seen = HashSet::new();
        while let Some(row) = rows.next()? {
            let text = if indexed {
                row.get_ref(0)?.as_str()?
            } else if let Some(ids) = allowed.as_ref() {
                if !ids.contains(row.get_ref(0)?.as_str()?) {
                    continue;
                }
                let t = row.get_ref(1)?.as_str()?;
                if !seen.insert(t.to_owned()) {
                    continue;
                }
                t
            } else {
                row.get_ref(0)?.as_str()?
            };
            if !text.is_ascii() {
                return Ok(None);
            }
            if let Some(r) = req_ref
                && !has_reference(text, r)
            {
                continue;
            }
            size += 1;
            let (_, _, mut bits) = pq.match_text(text.as_bytes(), false);
            while bits != 0 {
                counts[bits.trailing_zeros() as usize] += 1;
                bits &= bits - 1;
            }
        }
        for (i, &count) in counts.iter().enumerate().take(pq.term_count) {
            if count <= 5.max(size / 100) {
                important |= 1u64 << i;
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
            let (retained, retained_exact) = chosen
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .fold((extra.hit.mask, extra.hit.exact_mask), |(m, e), (_, h)| {
                    (m | h.mask, e | h.exact_mask)
                });
            if (important & present & !retained) == 0 && (present_exact & !retained_exact) == 0 {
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
    let encoding: String = db.query_row("PRAGMA encoding", [], |row| row.get(0))?;
    if encoding != "UTF-8" {
        return Err("RMD requires a UTF-8 SQLite database".into());
    }
    let version: i64 = db.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version != 3 {
        return Err("expected an RMD version 3 index; rebuild rmd-search if upgrading".into());
    }
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in io::stdin().lock().lines() {
        let q: Query = serde_json::from_str(&line?)?;
        let tx = db.transaction()?;
        let hits = search(&tx, &q)?;
        tx.commit()?;
        serde_json::to_writer(&mut out, &hits)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}
