//! Stage the local plugin or package a portable build with no local weight path.
use super::{Result, USAGE, artifact, cargo, private_dir, root};
use std::{
    env::consts::{ARCH, DLL_EXTENSION, OS},
    fs::{self, File},
    io,
    path::Path,
};
use tempfile::NamedTempFile;
use zip::{ZipWriter, write::SimpleFileOptions};

pub(super) fn build(task: &str, args: &[String]) -> Result<()> {
    let dist = root().join("dist");
    let home = dist.join("af3");
    let mut command = cargo("build");
    match args {
        [] => {}
        [option, repo] if option == "--patinae" => {
            let repo = std::path::absolute(repo)?;
            if !repo.is_dir() {
                return Err(format!("Missing Patinae checkout at {}", repo.display()).into());
            }
            // Only redirect this Cargo invocation. The SDK revision stays pinned.
            command
                .env("CARGO_NET_GIT_FETCH_WITH_CLI", "true")
                .env("GIT_CONFIG_COUNT", "1")
                .env(
                    "GIT_CONFIG_KEY_0",
                    format!("url.{}.insteadOf", repo.display()),
                )
                .env("GIT_CONFIG_VALUE_0", "https://github.com/zmactep/patinae");
        }
        _ => return Err(USAGE.into()),
    }
    if task == "dist" {
        command.env("PATINAE_AF3_BUILD_HOME", &home);
    } else {
        command.env_remove("PATINAE_AF3_BUILD_HOME");
    }
    let event = artifact(&mut command)?;
    let library = event["filenames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str())
        .map(Path::new)
        .find(|path| path.extension().is_some_and(|ext| ext == DLL_EXTENSION))
        .ok_or("Cargo did not produce a native library for this platform")?;
    let name = library
        .file_name()
        .unwrap()
        .to_str()
        .ok_or("Invalid library name")?;
    fs::create_dir_all(&dist)?;
    let mut file = NamedTempFile::new_in(&dist)?;
    let output = if task == "dist" {
        private_dir().recursive(true).create(home.join("weights"))?;
        fs::copy(library, file.path())?;
        dist.join(name)
    } else {
        package(&mut file, library, name)?;
        let platform = match OS {
            "macos" => "darwin",
            "windows" => "win32",
            other => other,
        };
        let arch = match (OS, ARCH) {
            ("macos" | "windows", "aarch64") => "arm64",
            ("windows", "x86_64") => "AMD64",
            (_, other) => other,
        };
        dist.join(format!("patinae-af3-{platform}-{arch}.zip"))
    };
    file.persist(&output)?;
    println!("{}", output.display());
    Ok(())
}

// Never enumerate dist/. It may contain private model weights.
fn package(file: &mut NamedTempFile, library: &Path, name: &str) -> Result<()> {
    let mut archive = ZipWriter::new(file);
    let options = SimpleFileOptions::default();
    archive.add_directory("af3/", options)?;
    archive.add_directory("af3/weights/", options)?;
    archive.start_file(name, options)?;
    io::copy(&mut File::open(library)?, &mut archive)?;
    archive.finish()?;
    Ok(())
}

#[test]
fn package_includes_only_library_and_empty_weight_directory() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let library = dir.path().join("plugin.so");
    fs::write(&library, b"plugin")?;
    fs::create_dir_all(dir.path().join("af3/weights"))?;
    fs::write(dir.path().join("af3/weights/af3-int5.tar.gz"), b"private")?;
    let mut output = NamedTempFile::new_in(dir.path())?;
    package(&mut output, &library, "plugin.so")?;
    let mut archive = zip::ZipArchive::new(output.reopen()?)?;
    assert_eq!(
        archive
            .file_names()
            .collect::<zip::result::ZipResult<Vec<_>>>()?,
        ["af3/", "af3/weights/", "plugin.so"]
    );
    assert_eq!(io::read_to_string(archive.by_name("plugin.so")?)?, "plugin");
    Ok(())
}
