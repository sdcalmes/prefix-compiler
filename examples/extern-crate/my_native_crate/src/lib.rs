//! Sample zero-dependency native Rust crate called directly from `.plang` via
//! Tier 3 AOT `--cargo` / `extern crate` + `extern fn` declarations.

use std::collections::{BTreeMap, HashMap};

/// Numeric float marshaling: compute Euclidean hypotenuse.
pub fn hypotenuse(a: f64, b: f64) -> f64 {
    a.hypot(b)
}

/// Bytes marshaling: XOR every byte with a single-byte key.
pub fn xor_bytes(data: &[u8], key: i64) -> Vec<u8> {
    let k = (key & 0xff) as u8;
    data.iter().map(|b| b ^ k).collect()
}

/// Typed list<int> marshaling: compute dot product of two integer slices.
pub fn dot_product(xs: &[i64], ys: &[i64]) -> i64 {
    xs.iter().zip(ys.iter()).map(|(a, b)| a * b).sum()
}

/// Typed dict<int> marshaling: scale every value in a map by a factor.
pub fn scale_scores(mut scores: HashMap<String, i64>, factor: i64) -> HashMap<String, i64> {
    for v in scores.values_mut() {
        *v *= factor;
    }
    scores
}

/// Fallible Result<BTreeMap<String, String>, String> -> `.plang` `rec?` marshaling.
pub fn parse_kv_line(line: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for pair in line.split(';') {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let Some((k, v)) = pair.split_once('=') else {
            return Err(format!("malformed key=value segment: `{pair}`"));
        };
        out.insert(k.trim().to_string(), v.trim().to_string());
    }
    if out.is_empty() {
        return Err("empty input".to_string());
    }
    Ok(out)
}
