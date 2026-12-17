//! Verify the AF3 INT5 archive and provide access to its shards.
//! layout.json contains names, shapes, offsets and SHA-256 digests, no parameters.
//! Layout revision ddae41fa46a03f3b8d3ab0131b59ff7dbb1915aa.

mod parameters;
mod upload;

pub(crate) use parameters::Parameters;
#[cfg(test)]
pub(crate) use upload::BLOCK_BYTES;
pub(crate) use upload::{Part, Upload, load, unpack_kernel};

use crate::task::Progress;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Layout {
    tensors: BTreeMap<String, Tensor>,
    shard_digests: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Tensor {
    file: String,
    shape: Vec<usize>,
    dtype: String,
    byte_offset: u64,
    scale_offset: Option<u64>,
    zero_offset: Option<u64>,
    block: Option<usize>,
}

const LAYOUT: &str = include_str!("../assets/tensors/layout.json");

fn full_layout() -> Layout {
    serde_json::from_str(LAYOUT).unwrap()
}

const TRUNK_PREFIX: &str = "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer/";

#[cfg(test)]
fn pairformer_layout() -> Layout {
    let mut layout = full_layout();
    layout
        .tensors
        .retain(|name, _| name.starts_with(TRUNK_PREFIX));
    layout
        .shard_digests
        .retain(|name, _| layout.tensors.values().any(|t| t.file == *name));
    layout
}

/// The JS reference opens the full manifest. The native demo needs only the trunk.
#[cfg(test)]
pub fn prepare(source: &Path, destination: &Path, reference: bool) -> io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    let archive = if source.is_file() {
        source.to_owned()
    } else {
        let nested = source.join("weights");
        Store::archive(if nested.is_dir() { &nested } else { source })?
            .ok_or_else(|| io::Error::other("Supply an AF3 INT5 archive"))?
    };
    let mut dir = fs::DirBuilder::new();
    #[cfg(unix)]
    dir.mode(0o700);
    dir.create(destination)?;
    let layout = if reference {
        full_layout()
    } else {
        pairformer_layout()
    };
    extract(
        &archive,
        layout.shard_digests,
        &Progress::default(),
        |name, bytes| {
            let mut options = File::options();
            #[cfg(unix)]
            options.mode(0o600);
            options
                .create_new(true)
                .write(true)
                .open(destination.join(name))?
                .write_all(bytes)
        },
    )?;
    if reference {
        let mut manifest: serde_json::Value = serde_json::from_str(LAYOUT)?;
        manifest["model"] = serde_json::json!({"name":"alphafold3","recycles":0});
        fs::write(
            destination.join("manifest.json"),
            serde_json::to_vec(&manifest)?,
        )?;
    }
    Ok(())
}

/// Keep verified handles for both the trunk and diffusion. The host can exit
/// without running destructors, so extracted shards must have no persistent path.
pub(crate) struct Store {
    layout: Layout,
    files: BTreeMap<String, File>,
}

impl Store {
    const ARCHIVE: &str = "af3-int5.tar.gz";
    const FIRST_SHARD: &str = "weights-00.int5.bin";

    // Older bundles use a distributor prefix. Prefer the explicit name and
    // never select one of several prefixed archives by directory order.
    fn archive(directory: &Path) -> io::Result<Option<PathBuf>> {
        let preferred = directory.join(Self::ARCHIVE);
        if preferred.is_file() {
            return Ok(Some(preferred));
        }
        if !directory.is_dir() {
            return Ok(None);
        }
        let mut archive = None;
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_string_lossy()
                .ends_with("-af3-int5.tar.gz")
                && entry.path().is_file()
            {
                if archive.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Multiple AF3 archives found. Rename the desired one to af3-int5.tar.gz.",
                    ));
                }
                archive = Some(entry.path());
            }
        }
        Ok(archive)
    }

    pub fn present(directory: &Path) -> bool {
        // Let open() report ambiguous bundles instead of skipping this directory.
        directory.join(Self::FIRST_SHARD).is_file()
            || match Self::archive(directory) {
                Ok(archive) => archive.is_some(),
                Err(error) => error.kind() == io::ErrorKind::InvalidInput,
            }
    }

    pub fn open(directory: &Path, progress: &Progress) -> io::Result<Self> {
        let mut layout = full_layout();
        let mut files = BTreeMap::new();
        if let Some(archive) = Self::archive(directory)? {
            extract(
                &archive,
                std::mem::take(&mut layout.shard_digests),
                progress,
                |name, bytes| {
                    let mut file = tempfile::tempfile()?;
                    file.write_all(bytes)?;
                    files.insert(name, file);
                    Ok(())
                },
            )?;
        } else {
            if !directory.join(Self::FIRST_SHARD).is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "Provide af3-int5.tar.gz or the complete INT5 shards in {}",
                        directory.display()
                    ),
                ));
            }
            for (name, digest) in &layout.shard_digests {
                progress.check()?;
                let path = directory.join(name);
                let mut hash = Sha256::new();
                let mut file = File::open(&path)
                    .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
                io::copy(&mut file, &mut hash)?;
                if format!("{:x}", hash.finalize()) != *digest {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Invalid AF3 shard {}", path.display()),
                    ));
                }
                files.insert(name.clone(), file);
            }
        }
        Ok(Self { layout, files })
    }
}

fn extract(
    archive: &Path,
    mut expected: BTreeMap<String, String>,
    progress: &Progress,
    mut store: impl FnMut(String, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let gz = flate2::read::GzDecoder::new(io::BufReader::new(File::open(archive)?));
    let mut tar = tar::Archive::new(gz);
    for entry in tar.entries()? {
        progress.check()?;
        let entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?;
        let Some((name, hash)) = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|n| expected.remove_entry(n))
        else {
            continue;
        };
        let mut bytes = Vec::new();
        entry.take(64 * 1024 * 1024).read_to_end(&mut bytes)?;
        if format!("{:x}", Sha256::digest(&bytes)) != hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad shard: {name}"),
            ));
        }
        store(name, &bytes)?;
    }
    if !expected.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing AF3 INT5 shards",
        ));
    }
    Ok(())
}

impl Store {
    #[cfg(test)]
    pub fn pairformer(dir: &Path) -> io::Result<Self> {
        let layout = pairformer_layout();
        let mut files = BTreeMap::new();
        for name in layout.shard_digests.keys() {
            files.insert(name.clone(), File::open(dir.join(name))?);
        }
        Ok(Self { layout, files })
    }
    fn read(
        &self,
        t: &Tensor,
        layer: usize,
        base: u64,
        len: usize,
        buf: &mut Vec<u8>,
    ) -> io::Result<()> {
        let start = buf.len();
        buf.resize(start + len, 0);
        let mut file = &self.files[&t.file];
        file.seek(SeekFrom::Start(base + (layer * len) as u64))?;
        file.read_exact(&mut buf[start..])
    }
}

#[test]
fn archive_selection_accepts_prefixes_and_prefers_the_explicit_name() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("unrelated.tar.gz"), []).unwrap();
    assert!(!Store::present(root));
    let old = root.join("vendor-af3-int5.tar.gz");
    fs::write(&old, []).unwrap();
    assert!(Store::present(root));
    assert_eq!(Store::archive(root).unwrap(), Some(old));
    fs::write(root.join("other-af3-int5.tar.gz"), []).unwrap();
    assert!(Store::present(root));
    assert_eq!(
        Store::archive(root).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    let preferred = root.join("af3-int5.tar.gz");
    fs::write(&preferred, []).unwrap();
    assert_eq!(Store::archive(root).unwrap(), Some(preferred));
}

#[test]
fn incomplete_or_invalid_local_weights_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let missing = Store::open(dir.path(), &Progress::default()).err().unwrap();
    assert_eq!(missing.kind(), io::ErrorKind::NotFound);
    fs::write(dir.path().join("weights-00.int5.bin"), b"broken").unwrap();
    let corrupt = Store::open(dir.path(), &Progress::default()).err().unwrap();
    assert_eq!(corrupt.kind(), io::ErrorKind::InvalidData);
}
