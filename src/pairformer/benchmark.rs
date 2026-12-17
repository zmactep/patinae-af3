//! Pairformer measurements invoked by `cargo xtask bench` through the library test harness.
//! prepare ARCHIVE NEW_WEIGHT_DIR
//! [--tune] run WEIGHT_DIR N INPUT_DIR NEW_OUTPUT_DIR
//! [--tune] check|bench|resident|profile WEIGHT_DIR N INPUT_DIR
//! INPUT_DIR contains pair.f32, single.f32, pairMask.f32, seqMask.f32 (little endian).
use super::{AttentionShape, LAYERS, Pairformer, check_tokens};
use crate::{gpu::Gpu, weights::prepare};
use serde_json::{Value, json};
use std::{env, fs, io, path::Path, time::Instant};

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn read_f32(path: &Path, len: usize) -> io::Result<Vec<f32>> {
    use std::io::Read;
    let mut f = fs::File::open(path)?;
    if f.metadata()?.len() != 4 * len as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("size mismatch: {}", path.display()),
        ));
    }
    let mut v = vec![0f32; len];
    f.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}
struct Inputs {
    pair: Vec<f32>,
    single: Vec<f32>,
    pm: Vec<f32>,
    sm: Vec<f32>,
}
impl Inputs {
    fn load(root: &Path, n: usize) -> io::Result<Self> {
        Ok(Self {
            pair: read_f32(&root.join("pair.f32"), n * n * 128)?,
            single: read_f32(&root.join("single.f32"), n * 384)?,
            pm: read_f32(&root.join("pairMask.f32"), n * n)?,
            sm: read_f32(&root.join("seqMask.f32"), n)?,
        })
    }
    fn write(&self, stack: &Pairformer<'_>) {
        stack
            .state
            .upload(stack.gpu, &self.pair, &self.single, &self.pm, &self.sm);
    }
}
#[derive(Default)]
struct Errors {
    diff: f64,
    norm: f64,
    max: f64,
}
impl Errors {
    fn relative(&self) -> f64 {
        assert!(self.norm > 0.0);
        (self.diff / self.norm).sqrt()
    }
    fn merge(&mut self, other: &Self) {
        self.norm += other.norm;
        self.diff += other.diff;
        self.max = self.max.max(other.max);
    }
}
fn compare(got: &[f32], reference: &[f32], mask: &[f32]) -> Value {
    assert_eq!(got.len(), reference.len());
    let c = got.len() / mask.len();
    assert_eq!(c * mask.len(), got.len());
    let (mut full, mut active) = (Errors::default(), Errors::default());
    for ((row, truth), &m) in got.chunks_exact(c).zip(reference.chunks_exact(c)).zip(mask) {
        let mut local = Errors::default();
        for (&v, &r) in row.iter().zip(truth) {
            assert!(v.is_finite() && r.is_finite());
            let d = f64::from(v) - f64::from(r);
            local.diff += d * d;
            local.norm += f64::from(r).powi(2);
            local.max = local.max.max(d.abs());
        }
        full.merge(&local);
        if m != 0.0 {
            active.merge(&local);
        }
    }
    json!({"rel":full.relative(),"active":active.relative(),"maxAbs":full.max,"activeMax":active.max})
}
type Output = [Vec<f32>; 2];
fn check(
    stack: &Pairformer<'_>,
    input: &Inputs,
    root: &Path,
    uninterrupted: &Output,
) -> io::Result<Value> {
    input.write(stack);
    let mut rows = Vec::new();
    let cpu = root.join("cpu-1.pair").is_file();
    for layer in 1..=LAYERS {
        stack.enqueue(layer - 1..layer);
        let out = stack.state.read(stack.gpu);
        let mut row = json!({"layer":layer});
        for target in ["gpu", "cpu"] {
            if target == "cpu" && !cpu {
                continue;
            }
            for (i, key) in ["pair", "single"].iter().enumerate() {
                let reference =
                    read_f32(&root.join(format!("{target}-{layer}.{key}")), out[i].len())?;
                let mask = if i == 0 { &input.pm } else { &input.sm };
                row[target][key] = compare(&out[i], &reference, mask);
            }
        }
        if layer == LAYERS {
            assert_eq_output(&out, uninterrupted);
        }
        rows.push(row);
    }
    Ok(json!(rows))
}
fn assert_eq_output(a: &Output, b: &Output) {
    for i in 0..2 {
        assert_eq!(a[i].len(), b[i].len());
        assert!(
            bytemuck::cast_slice::<f32, u8>(&a[i]) == bytemuck::cast_slice::<f32, u8>(&b[i]),
            "output {i} changed across runs"
        );
    }
}
#[test]
#[ignore = "requires benchmark inputs from cargo xtask bench"]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = serde_json::from_str(&env::var("AF3_BENCH_ARGS")?)?;
    if args.len() == 3 && matches!(args[0].as_str(), "prepare" | "prepare-reference") {
        prepare(
            Path::new(&args[1]),
            Path::new(&args[2]),
            args[0] == "prepare-reference",
        )?;
        return Ok(());
    }
    let tune = args.first().is_some_and(|s| s == "--tune");
    let args = &args[usize::from(tune)..];
    if !(args.len() == 5 && args[0] == "run"
        || args.len() == 4
            && matches!(args[0].as_str(), "bench" | "resident" | "check" | "profile"))
    {
        return Err("prepare ARCHIVE NEW_WEIGHT_DIR | [--tune] run WEIGHT_DIR N INPUT_DIR NEW_OUTPUT_DIR | [--tune] check/bench/resident/profile WEIGHT_DIR N INPUT_DIR".into());
    }
    let mode = &args[0];
    let n = args[2].parse::<u32>()?;
    let root = Path::new(&args[3]);
    let start = Instant::now();
    let gpu = if mode == "profile" {
        Gpu::for_profiling()?
    } else {
        Gpu::new()?
    };
    check_tokens(&gpu.device.limits(), n, 1)?;
    let setup_gpu = elapsed(start);
    let x = Inputs::load(root, n as usize)?;
    let start = Instant::now();
    let (shape, tuning) = if tune {
        AttentionShape::tune(&gpu, n)?
    } else {
        (AttentionShape::default(), Value::Null)
    };
    let stack = Pairformer::with_attention(&gpu, Path::new(&args[1]), n, shape)?;
    let setup = setup_gpu + elapsed(start);
    x.write(&stack);
    stack.enqueue(0..LAYERS);
    let first = stack.state.read(stack.gpu);
    let first_ms = setup_gpu + elapsed(start);
    assert!(first.iter().flatten().all(|v| v.is_finite()));
    let mut result = json!({"n":n,"backend":format!("{:?}",gpu.backend),"device":gpu.name,"firstMs":first_ms,"setupMs":setup,"layers":LAYERS,
 "dispatches":stack.dispatch_count(),"weights":stack.weights_bytes(),"workspace":stack.workspace_bytes(),"buffers":stack.workspace_bytes()+stack.weights_bytes()});
    if tune {
        result["tuning"] = tuning;
    }
    if matches!(mode.as_str(), "bench" | "resident")
        || (mode == "profile" && root.join(format!("gpu-{LAYERS}.pair")).is_file())
    {
        for (i, name) in ["pair", "single"].iter().enumerate() {
            let truth = read_f32(&root.join(format!("gpu-{LAYERS}.{name}")), first[i].len())?;
            result["drift"][name] = compare(&first[i], &truth, if i == 0 { &x.pm } else { &x.sm });
        }
    }
    match mode.as_str() {
        "run" => {
            let out = Path::new(&args[4]);
            fs::create_dir(out)?;
            for (name, data) in ["pair", "single"].iter().zip(&first) {
                fs::write(out.join(format!("{name}.f32")), bytemuck::cast_slice(data))?;
            }
        }
        "check" => result["trace"] = check(&stack, &x, root, &first)?,
        "profile" => {
            for (name, split) in [("normal", false), ("split", true)] {
                let t = Instant::now();
                x.write(&stack);
                let mut trace = stack.profile(split)?;
                let outputs = stack.state.read(stack.gpu);
                trace["elapsed"] = json!(elapsed(t));
                assert_eq_output(&outputs, &first);
                eprintln!(
                    "{name} GPU sum {} ms, span {} ms, wall {} ms",
                    trace["sumMs"], trace["spanMs"], trace["elapsed"]
                );
                result[name] = trace;
            }
        }
        "bench" | "resident" => {
            let resident = mode == "resident";
            let mut times = Vec::new();
            let rounds = env::var("AF3_PAIRED_ROUNDS")
                .ok()
                .map(|n| n.parse::<i32>())
                .transpose()?;
            for j in rounds.map_or(-2..8, |n| 0..n) {
                if rounds.is_some() {
                    println!("ready");
                    io::Write::flush(&mut io::stdout())?;
                    if io::stdin().read_line(&mut String::new())? == 0 {
                        return Err("benchmark controller disconnected".into());
                    }
                }
                let t = Instant::now();
                x.write(&stack);
                let t = if resident {
                    gpu.finish_upload();
                    Instant::now()
                } else {
                    t
                };
                stack.enqueue(0..LAYERS);
                let compute = if resident {
                    gpu.wait();
                    Some(elapsed(t))
                } else {
                    None
                };
                let outputs = stack.state.read(stack.gpu);
                let ms = compute.unwrap_or_else(|| elapsed(t));
                assert_eq_output(&outputs, &first);
                if j >= 0 {
                    times.push(ms);
                }
            }
            result["times"] = json!(times);
        }
        _ => unreachable!(),
    }
    println!("{result}");
    Ok(())
}
#[test]
fn active_error_excludes_masked_entries() {
    let r = compare(&[1., 2., 300., 400.], &[1., 2., 3., 4.], &[1., 1., 0., 0.]);
    assert_eq!(r["active"], 0.0);
    assert_eq!(r["maxAbs"], 396.0);
    assert!(r["rel"].as_f64().unwrap() > 1.);
}
