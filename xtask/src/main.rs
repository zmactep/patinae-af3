//! Development tasks. This crate is separate from the plugin's dependency graph.
mod bench;
mod dist;

use serde_json::Value;
use std::{
    env, fs,
    path::Path,
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "cargo xtask dist [--patinae PATH]
cargo xtask package [--patinae PATH]
cargo xtask demo ARCHIVE NEW_DIR
cargo xtask compare ARCHIVE NEW_DIR [profile]
cargo xtask bench prepare ARCHIVE NEW_WEIGHT_DIR
cargo xtask bench [--tune] run WEIGHT_DIR N INPUT_DIR NEW_OUTPUT_DIR
cargo xtask bench [--tune] check|bench|resident|profile WEIGHT_DIR N INPUT_DIR";

fn main() -> std::process::ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return Ok(());
    }
    let task = args[0].as_str();
    let args = &args[1..];
    match (task, args) {
        ("dist" | "package", _) => dist::build(task, args),
        ("bench", [_, ..]) => bench::native_benchmark(args),
        ("demo", [archive, dir]) => bench::demo(archive, dir),
        ("compare", [archive, dir, mode @ ..]) if mode.is_empty() || mode == ["profile"] => {
            bench::compare(archive, dir, mode)
        }
        _ => Err(USAGE.into()),
    }
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

fn cargo(subcommand: &str) -> Command {
    let mut command = Command::new(env!("CARGO"));
    command.current_dir(root()).args([
        subcommand,
        "--locked",
        "--release",
        "--lib",
        "--message-format=json-render-diagnostics",
    ]);
    command
}

// Cargo reports the final paths even for cached builds and custom target directories.
fn artifact(command: &mut Command) -> Result<Value> {
    let output = command.stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("Plugin build failed ({})", output.status).into());
    }
    for line in output
        .stdout
        .split(|&byte| byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let event: Value = serde_json::from_slice(line)?;
        if event["reason"] == "compiler-artifact" && event["target"]["name"] == "patinae_af3_plugin"
        {
            return Ok(event);
        }
    }
    Err("Cargo did not report the AF3 plugin artifact".into())
}

fn private_dir() -> fs::DirBuilder {
    let mut dir = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        dir.mode(0o700);
    }
    dir
}
