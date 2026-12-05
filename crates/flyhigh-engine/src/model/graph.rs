//! Helpers over the operation graph (`graph.json`): operand names, read counts, the pair / mid boundary.

use serde_json::{Map, Value};
use std::collections::HashMap;

/// The operand names under `key` of an op. A graph that passed [`validate`] has only strings there.
pub fn names(op: &Value, key: &str) -> Vec<String> {
    op[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

const FILM_WEIGHTS: [&str; 4] = ["film.film.0.weight", "film.film.0.bias", "film.film.2.weight", "film.film.2.bias"];
const UPSAMPLE_WEIGHTS: [&str; 2] = ["up.w.weight", "up.w.bias"];

/// What the builder reads of an op: the fewest operands, weights and the attributes it unwraps.
struct OpShape {
    ins: usize,
    outs: usize,
    weights: usize,
    integers: &'static [&'static str],
    numbers: &'static [&'static str],
}

const fn shape(ins: usize, outs: usize, weights: usize) -> OpShape {
    OpShape { ins, outs, weights, integers: &[], numbers: &[] }
}

fn op_shape(name: &str) -> Option<OpShape> {
    let one = shape(1, 1, 0);
    Some(match name {
        "repeat" => shape(0, 0, 0),
        "film_mlp" => shape(0, 1, 0),
        "copy" | "neg" | "luma" | "luma_grad" | "mul_t" | "affine_out" | "zeros_like" | "concat" | "interpolate" => one,
        "conv" => shape(1, 1, 3),
        "conv2d" => shape(1, 1, 2),
        "avgpool" => OpShape { integers: &["k"], ..one },
        "slice" => OpShape { integers: &["a", "b"], ..one },
        "zeros" => OpShape { integers: &["ch"], ..one },
        "scale" => OpShape { numbers: &["factor"], ..one },
        "clamp" => OpShape { numbers: &["lo", "hi"], ..one },
        "warp" | "add" | "mul" | "film_modulate" | "convex_upsample" => shape(2, 1, 0),
        "sad_volume" => OpShape { integers: &["radius"], ..shape(2, 1, 0) },
        "render_pix" => shape(5, 1, 0),
        "blend_weights" => shape(1, 2, 0),
        _ => return None,
    })
}

/// Checks what the builder takes for granted, so that a model that loads builds without a panic.
pub(crate) fn validate(ops: &[Value], tensors: &Map<String, Value>) -> anyhow::Result<()> {
    for (i, op) in ops.iter().enumerate() {
        let name = op["op"].as_str().ok_or_else(|| anyhow::anyhow!("graph.json: op {i} has no name"))?;
        for key in ["in", "out", "w"] {
            if let Some(list) = op.get(key) {
                let list = list.as_array().ok_or_else(|| anyhow::anyhow!("graph.json: {name}.{key} is not a list"))?;
                anyhow::ensure!(list.iter().all(Value::is_string), "graph.json: {name}.{key} has a non-string entry");
            }
        }
        let weights = names(op, "w");
        for w in &weights {
            anyhow::ensure!(tensors.contains_key(w), "graph.json: {name} reads tensor {w}, which the manifest lacks");
        }
        let need =
            op_shape(name).ok_or_else(|| anyhow::anyhow!("graph.json: op {i} is {name}, which this engine lacks"))?;
        for (key, have, least) in [
            ("in", names(op, "in").len(), need.ins),
            ("out", names(op, "out").len(), need.outs),
            ("w", weights.len(), need.weights),
        ] {
            anyhow::ensure!(have >= least, "graph.json: {name}.{key} has {have} entries, the op reads {least}");
        }
        for key in need.integers {
            anyhow::ensure!(op[*key].is_u64(), "graph.json: {name}.{key} is not an unsigned integer");
        }
        for key in need.numbers {
            anyhow::ensure!(op[*key].is_number(), "graph.json: {name}.{key} is not a number");
        }
        match name {
            "repeat" => {
                let body = op["body"].as_array().ok_or_else(|| anyhow::anyhow!("graph.json: repeat without a body"))?;
                validate(body, tensors)?;
            }
            "interpolate" if op["size"].as_str() != Some("HW") => {
                anyhow::ensure!(op["scale"].is_number(), "graph.json: interpolate has neither a size nor a scale");
            }
            "conv" | "conv2d" => {
                let dims = tensors[&weights[0]]["shape"].as_array().map_or(0, Vec::len);
                anyhow::ensure!(dims >= 2, "graph.json: {name} weight {} has {dims} dimensions", weights[0]);
            }
            "film_mlp" | "convex_upsample" => {
                let fixed: &[&str] = if name == "film_mlp" { &FILM_WEIGHTS } else { &UPSAMPLE_WEIGHTS };
                for w in fixed {
                    anyhow::ensure!(
                        tensors.contains_key(*w),
                        "graph.json: {name} needs tensor {w}, which the manifest lacks"
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// reads per tensor name, repeat bodies counted once
pub(crate) fn count_uses(ops: &[Value], uses: &mut HashMap<String, usize>) {
    for op in ops {
        for n in names(op, "in") {
            *uses.entry(n).or_insert(0) += 1;
        }
        if op["op"].as_str() == Some("repeat") {
            if let Some(b) = op["body"].as_array() {
                count_uses(b, uses);
            }
        }
    }
}
// reads per name over the unrolled plan (repeat bodies K times): buffer liveness
pub(crate) fn count_uses_unrolled(ops: &[Value], k: u32, uses: &mut HashMap<String, usize>) {
    for op in ops {
        for n in names(op, "in") {
            *uses.entry(n).or_insert(0) += 1;
        }
        if op["op"].as_str() == Some("repeat") {
            if let Some(b) = op["body"].as_array() {
                for _ in 0..repeat_times(op, k) {
                    count_uses_unrolled(b, k, uses);
                }
            }
        }
    }
}
/// How often a repeat op runs its body: its own number, or the session's K where the graph says "K".
pub fn repeat_times(op: &Value, k: u32) -> u32 {
    op["times"].as_u64().map_or(k, |n| n as u32)
}

fn renamed(op: &Value, suffix: &str) -> Value {
    let mut op = op.clone();
    if suffix.is_empty() {
        return op;
    }
    for key in ["in", "out", "carry"] {
        if let Some(list) = op.get_mut(key).and_then(Value::as_array_mut) {
            for v in list {
                if let Some(n) = v.as_str() {
                    *v = Value::String(format!("{n}{suffix}"));
                }
            }
        }
    }
    if let Some(body) = op.get_mut("body").and_then(Value::as_array_mut) {
        for b in body {
            *b = renamed(b, suffix);
        }
    }
    op
}

/// The cascade form of a graph: the pair stage runs whole at the coarsest of `levels` pyramid levels (each half the
/// size of the one before), then at every finer level the encoders run again and the fine block (the graph's repeat
/// body) continues from the flow, visibility and hidden state of the level below, upsampled: `fine_iters[i]` times
/// at the i-th level above the coarsest (the last entry repeats).
/// The coarse level keeps the motion range of a low internal size; the fine levels give the flow the precision of the
/// frame's own resolution, which a low internal size alone lacks (0.4 px of error at 1080p from a 480-line grid).
/// The mid stage is unchanged and reads the finest level under the graph's own names. `None` when the graph has no
/// repeat with carried tensors before its mid stage.
pub fn cascade(ops: &[Value], levels: u32, fine_iters: &[u32]) -> Option<Vec<Value>> {
    use std::collections::HashSet;
    let ms = mid_start(ops);
    let rep = ops[..ms].iter().position(|o| o["op"] == "repeat")?;
    let carry = names(&ops[rep], "carry");
    if levels < 2 || carry.is_empty() || fine_iters.is_empty() {
        return None;
    }
    let produced_before: HashSet<String> = ops[..rep].iter().flat_map(|o| names(o, "out")).collect();
    // the closure of `seed` over the ops before the repeat, stopping at carried tensors and graph inputs
    let closure = |seed: &[String]| -> Vec<bool> {
        let mut need: HashSet<String> =
            seed.iter().filter(|n| produced_before.contains(*n) && !carry.contains(*n)).cloned().collect();
        let mut keep = vec![false; rep];
        for i in (0..rep).rev() {
            if names(&ops[i], "out").iter().any(|o| need.contains(o)) {
                keep[i] = true;
                need.extend(names(&ops[i], "in").into_iter().filter(|n| !carry.contains(n)));
            }
        }
        keep
    };
    let mut reads = HashMap::new();
    count_uses(ops[rep]["body"].as_array()?, &mut reads);
    let body_reads: Vec<String> = reads.into_keys().collect();
    // the finest level also feeds every op after the repeat whose result is read at all
    let mut used = HashMap::new();
    count_uses(ops, &mut used);
    let mut tail_reads = body_reads.clone();
    for o in &ops[rep + 1..] {
        if o["op"] == "render_pix" || names(o, "out").iter().any(|n| used.contains_key(n)) {
            tail_reads.extend(names(o, "in"));
        }
    }
    let sfx = |l: u32| if l == 0 { String::new() } else { format!("#{l}") };
    let up = |src: String, dst: String| serde_json::json!({"op": "interpolate", "in": [src], "out": [dst], "scale": 2, "mode": "bilinear", "align_corners": false});
    let mut out = Vec::new();
    for l in 1..levels {
        for img in ["A", "B"] {
            out.push(serde_json::json!({"op": "interpolate", "in": [format!("{img}{}", sfx(l - 1))], "out": [format!("{img}{}", sfx(l))],
                "scale": 0.5, "mode": "bilinear", "align_corners": false, "antialias": true}));
        }
    }
    let top = levels - 1;
    out.extend(ops[..=rep].iter().map(|o| renamed(o, &sfx(top))));
    for l in (0..top).rev() {
        let keep = closure(if l == 0 { &tail_reads } else { &body_reads });
        out.extend(ops[..rep].iter().zip(&keep).filter(|(_, k)| **k).map(|(o, _)| renamed(o, &sfx(l))));
        for n in &carry {
            let (below, here) = (format!("{n}{}", sfx(l + 1)), format!("{n}{}", sfx(l)));
            if n == "flow" {
                // flow is in pixels of its own level: twice the grid, twice the value
                out.push(up(below, format!("{here}:up")));
                out.push(
                    serde_json::json!({"op": "scale", "in": [format!("{here}:up")], "out": [here], "factor": 2.0}),
                );
            } else {
                out.push(up(below, here));
            }
        }
        let mut r = renamed(&ops[rep], &sfx(l));
        let step = (top - 1 - l) as usize;
        r["times"] = Value::from(fine_iters[step.min(fine_iters.len() - 1)].max(1));
        out.push(r);
    }
    out.extend(ops[rep + 1..].iter().cloned());
    Some(out)
}

/// What the pair stage computes from frame A alone, and where the same thing was computed from frame B.
#[derive(Default)]
pub(crate) struct FrameCarry {
    /// outputs of the ops that read nothing but frame A and have a twin on frame B
    pub skip: std::collections::HashSet<String>,
    /// (tensor of frame A, its twin of frame B) for every such tensor that anything else reads
    pub pairs: Vec<(String, String)>,
}

/// Frame B of one pair is frame A of the next, so what the encoder made of it can be taken over. Twins
/// are found by structure (the same ops and attributes down to the frame), not by name.
pub(crate) fn frame_carry<'a>(pair: &[Value], rest: impl Iterator<Item = &'a Value>) -> FrameCarry {
    use std::collections::HashSet;
    fn all_outs(ops: &[Value], f: &mut dyn FnMut(String)) {
        for o in ops {
            names(o, "out").into_iter().for_each(&mut *f);
            if let Some(b) = o["body"].as_array() {
                all_outs(b, f);
            }
        }
    }
    fn readers(ops: &[Value], f: &mut dyn FnMut(&Value, String)) {
        for o in ops {
            names(o, "in").into_iter().for_each(|n| f(o, n));
            if let Some(b) = o["body"].as_array() {
                readers(b, f);
            }
        }
    }
    const A: u8 = 1;
    const B: u8 = 2;
    let mut side: HashMap<String, u8> = HashMap::from([("A".into(), A), ("B".into(), B)]);
    let mut sig: HashMap<String, String> = HashMap::from([("A".into(), "F".into()), ("B".into(), "F".into())]);
    for op in pair {
        if op["op"] == "repeat" {
            all_outs(std::slice::from_ref(op), &mut |n| {
                side.insert(n, A | B);
            });
            continue;
        }
        let ins = names(op, "in");
        let from =
            if ins.is_empty() { A | B } else { ins.iter().fold(0, |m, n| m | side.get(n).copied().unwrap_or(A | B)) };
        let mut attrs = op.clone();
        if let Some(m) = attrs.as_object_mut() {
            m.remove("in");
            m.remove("out");
        }
        let chain: Vec<&str> = ins.iter().map(|n| sig.get(n).map_or("?", String::as_str)).collect();
        let s = format!("{attrs}({})", chain.join(","));
        for (i, out) in names(op, "out").into_iter().enumerate() {
            side.insert(out.clone(), from);
            sig.insert(out, format!("{s}#{i}"));
        }
    }
    let twin_of: HashMap<&str, &str> =
        side.iter().filter(|(_, s)| **s == B).map(|(n, _)| (sig[n].as_str(), n.as_str())).collect();
    let twin = |n: &str| (side.get(n) == Some(&A)).then(|| twin_of.get(sig[n].as_str()).copied()).flatten();
    let own = |op: &Value| {
        let outs = names(op, "out");
        op["op"] != "repeat" && !outs.is_empty() && outs.iter().all(|o| twin(o).is_some())
    };
    let skip: HashSet<String> = pair.iter().filter(|o| own(o)).flat_map(|o| names(o, "out")).collect();
    let mut read_elsewhere: Vec<String> = vec!["A".into()];
    let mut note = |op: &Value, n: String| {
        if (n == "A" || skip.contains(&n)) && !own(op) && !read_elsewhere.contains(&n) {
            read_elsewhere.push(n);
        }
    };
    readers(pair, &mut note);
    for op in rest {
        readers(std::slice::from_ref(op), &mut note);
    }
    let pairs = read_elsewhere.into_iter().filter_map(|n| twin(&n).map(|t| (n.clone(), t.to_string()))).collect();
    FrameCarry { skip, pairs }
}

pub fn mid_start(ops: &[Value]) -> usize {
    ops.iter()
        .position(|o| o["op"] == "mul_t" || o["op"] == "film_mlp" || names(o, "in").iter().any(|n| n == "t"))
        .unwrap_or(ops.len())
}
