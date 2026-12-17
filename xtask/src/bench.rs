//! Run the plugin's own test harness so benchmarks share its Rust and WGSL code.
use super::{Result, artifact, cargo, private_dir, root};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const HARNESS: [&str; 5] = [
    "pairformer::benchmark::run",
    "--exact",
    "--ignored",
    "--nocapture",
    "--quiet",
];

fn harness() -> Result<PathBuf> {
    let event = artifact(cargo("test").arg("--no-run"))?;
    event["executable"]
        .as_str()
        .map(PathBuf::from)
        .ok_or_else(|| "Missing benchmark harness".into())
}

fn native(exe: &Path, args: &[String]) -> Result<()> {
    let output = Command::new(exe)
        .args(HARNESS)
        .env("AF3_BENCH_ARGS", serde_json::to_string(args)?)
        .env_remove("AF3_PAIRED_ROUNDS")
        .stderr(Stdio::inherit())
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    if !output.status.success() || !stdout.contains("1 passed") {
        return Err(format!("AF3 benchmark failed ({})\n{stdout}", output.status).into());
    }
    if !matches!(args[0].as_str(), "prepare" | "prepare-reference") {
        let result = stdout
            .lines()
            .find(|line| line.starts_with('{'))
            .ok_or("Missing benchmark result")?;
        println!("{result}");
    }
    Ok(())
}

pub(super) fn native_benchmark(args: &[String]) -> Result<()> {
    native(&harness()?, args)
}

fn prepare(exe: &Path, command: &str, archive: &str, directory: &str) -> Result<PathBuf> {
    let work = std::path::absolute(directory)?;
    private_dir()
        .create(&work)
        .map_err(|e| format!("Cannot create new directory {}: {e}", work.display()))?;
    let weights = work.join("weights").display().to_string();
    native(exe, &[command.into(), archive.into(), weights])?;
    Ok(work)
}

pub(super) fn demo(archive: &str, directory: &str) -> Result<()> {
    let exe = harness()?;
    let work = prepare(&exe, "prepare", archive, directory)?;
    native(
        &exe,
        &[
            "run".into(),
            work.join("weights").display().to_string(),
            "32".into(),
            root().join("bench/fixtures/input32").display().to_string(),
            work.join("result").display().to_string(),
        ],
    )
}

pub(super) fn compare(archive: &str, directory: &str, mode: &[String]) -> Result<()> {
    let exe = harness()?;
    let work = prepare(&exe, "prepare-reference", archive, directory)?;
    let status = Command::new("node")
        .arg(root().join("bench/compare.mjs"))
        .arg(work)
        .args(mode)
        .env("AF3_HARNESS", serde_json::to_string(&(exe, HARNESS))?)
        .status()
        .map_err(|e| format!("Cannot start Node.js for the optional WebGPU comparison: {e}"))?;
    if !status.success() {
        return Err(format!("Reference comparison failed ({status})").into());
    }
    Ok(())
}
