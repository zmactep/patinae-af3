//! Unpaired protein alignments. Keep sequence-space rows until the assembly
//! has assigned tokens (one residue may span several tokens).
mod mmseqs;

use super::chemistry::PROTEIN;
use crate::task::{CHAIN_IDS, Event, MsaSource, Progress, Request};
use std::{
    fs,
    io::{self, Read},
    sync::Arc,
};

const GAP: u8 = 21;
// Width of one MSA activation in the embedding and attention shaders.
pub(super) const CHANNELS: u32 = 64;
const MAX_ROWS: usize = 16384;
const ROWS_PER_PASS: usize = 1024;
const MAX_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Cell {
    code: u8,
    deletion: u8,
}

const PAD: Cell = Cell {
    code: GAP,
    deletion: 0,
};

#[derive(Default)]
pub(super) struct Alignment {
    query: String,
    // Profile statistics include the query once, before cropping or padding.
    sums: Vec<[u32; 32]>,
    records: u32,
    // Files can supply the query itself. Until all sequences are known, keep
    // both the raw prefix and the offsets of hits that survive query removal.
    rows: Vec<Cell>,
    non_query: Vec<usize>,
}

impl Alignment {
    fn from_file(path: &str, capacity: usize, progress: &Progress) -> io::Result<Self> {
        let metadata = fs::metadata(path)?;
        if !metadata.is_file() {
            return Err(io::Error::other("Expected an A3M file"));
        }
        let mut data = Vec::new();
        fs::File::open(path)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut data)?;
        if data.len() as u64 > MAX_BYTES {
            return Err(io::Error::other("A3M file exceeds 64 MiB"));
        }
        let mut a = Self::default();
        a.append(&data, capacity, progress)?;
        Ok(a)
    }

    // Each database in a ColabFold response starts with the same query.
    fn append(&mut self, data: &[u8], capacity: usize, progress: &Progress) -> io::Result<()> {
        // A raw MMseqs2 database can have a trailing NUL. More than one
        // record block, or a ColabFold complex, is not a single-chain file.
        let data = data.trim_ascii();
        let data = data.strip_suffix(&[0]).unwrap_or(data);
        if data.contains(&0) {
            return Err(io::Error::other("Expected one A3M query per protein"));
        }
        let mut lines = data
            .split(|&b| b == b'\n')
            .map(<[u8]>::trim_ascii)
            .filter(|s| !s.is_empty())
            .peekable();
        while let Some(comment) = lines.next_if(|line| line.starts_with(b"#")) {
            let mut fields = comment[1..].split(|&b| b == b'\t');
            if let (Some(lengths), Some(copies)) = (fields.next(), fields.next())
                && lengths.first().is_some_and(u8::is_ascii_digit)
                && (lengths.contains(&b',') || copies != b"1")
            {
                return Err(io::Error::other(
                    "Use a separate A3M for each protein in a complex",
                ));
            }
        }
        let mut record = 0;
        let mut sequence = Vec::new();
        let mut row = Vec::new();
        while let Some(header) = lines.next() {
            progress.check()?;
            record += 1;
            let bad = |msg: &str| io::Error::other(format!("A3M record {record}: {msg}"));
            if !header.starts_with(b">") || header.len() == 1 {
                return Err(bad("expected a FASTA header"));
            }
            sequence.clear();
            while let Some(line) = lines.next_if(|s| !s.starts_with(b">")) {
                sequence.extend_from_slice(line);
            }
            if sequence.is_empty() {
                return Err(bad("empty sequence"));
            }
            if record == 1 {
                if sequence.len() > capacity {
                    return Err(bad("query exceeds the available token count"));
                }
                if !sequence.iter().all(|&b| PROTEIN.contains_key(&(b as char))) {
                    return Err(bad("expected an ungapped protein query"));
                }
                if !self.query.is_empty() {
                    if self.query.as_bytes() != sequence {
                        return Err(bad("database queries differ"));
                    }
                    continue;
                }
                self.query = String::from_utf8(sequence.clone()).map_err(io::Error::other)?;
                self.sums.resize(sequence.len(), [0; 32]);
            }
            row.clear();
            let mut insertion = 0;
            for &b in &sequence {
                let code = match b {
                    b'a'..=b'z' => {
                        insertion += 1;
                        continue;
                    }
                    b'.' => continue, // padding in an insertion column
                    b'-' => GAP,
                    b'X' | b'J' | b'O' => 20,
                    b'B' => 3,
                    b'Z' => 6,
                    b'U' => 4,
                    _ => {
                        PROTEIN
                            .get(&(b as char))
                            .ok_or_else(|| bad("invalid residue"))?
                            .aatype as u8
                    }
                };
                let Some(column) = self.sums.get_mut(row.len()) else {
                    return Err(bad("more columns than the query"));
                };
                column[code as usize] += 1;
                column[31] += insertion;
                row.push(Cell {
                    code,
                    deletion: insertion.min(127) as u8,
                });
                insertion = 0;
            }
            if row.len() != self.query.len() {
                return Err(bad("fewer columns than the query"));
            }
            self.push_row(&row);
        }
        if record == 0 {
            return Err(io::Error::other("Empty A3M"));
        }
        Ok(())
    }

    fn push_row(&mut self, row: &[Cell]) {
        self.records += 1;
        // The paired query occupies one slot in either layout. Keep counting
        // the profile after both sets of rows have reached the crop limit.
        if self.non_query.len() == MAX_ROWS - 1 {
            return;
        }
        let is_hit = !self.rows.is_empty()
            && row
                .iter()
                .zip(&self.rows)
                .any(|(cell, query)| cell.code != query.code);
        if is_hit {
            self.non_query.push(self.rows.len());
        }
        if is_hit || self.records < MAX_ROWS as u32 {
            self.rows.extend_from_slice(row);
        }
    }

    // Distinct proteins share a single query row. Monomers and repeated
    // chains also keep the unpaired query and any subsequent repeats.
    fn hits(&self, query_rows: usize) -> impl ExactSizeIterator<Item = &[Cell]> {
        let width = self.query.len();
        let count = if query_rows == 1 {
            self.non_query.len()
        } else {
            (self.rows.len() / width - 1).min(MAX_ROWS - query_rows)
        };
        (0..count).map(move |i| {
            let start = if query_rows == 1 {
                self.non_query[i]
            } else {
                (i + 1) * width
            };
            &self.rows[start..start + width]
        })
    }

    fn check_query(&self, sequence: &str) -> io::Result<()> {
        if self.query != sequence {
            return Err(io::Error::other(
                "A3M query does not match the protein sequence",
            ));
        }
        Ok(())
    }
}

pub(super) type Chains = Vec<Option<Arc<Alignment>>>;

fn chain_error(chain: char, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("MSA for chain {chain}: {e}"))
}

// Validate local inputs and resolve inferred queries before any network access.
pub(super) fn files(
    request: &mut Request,
    capacity: usize,
    progress: &Progress,
) -> io::Result<Chains> {
    let mut chains = Vec::new();
    let mut remaining = capacity;
    for entity in request.entities.iter_mut().filter(|e| e.kind.polymer()) {
        let chain = CHAIN_IDS[chains.len()] as char;
        let mut alignment = None;
        if let Some(MsaSource::A3m(path)) = &entity.msa {
            progress.report(Event::Msa {
                chain,
                stage: "Reading A3M".into(),
            })?;
            let a = Alignment::from_file(path, remaining, progress)
                .map_err(|e| chain_error(chain, e))?;
            if entity.value.is_empty() {
                entity.value.clone_from(&a.query);
            } else {
                a.check_query(&entity.value)
                    .map_err(|e| chain_error(chain, e))?;
            }
            alignment = Some(Arc::new(a));
        }
        remaining = remaining.saturating_sub(entity.value.len());
        chains.push(alignment);
    }
    Ok(chains)
}

pub(super) fn servers(
    request: &Request,
    chains: &mut Chains,
    progress: &Progress,
) -> io::Result<()> {
    let mut cache = std::collections::HashMap::new();
    for (i, entity) in request
        .entities
        .iter()
        .filter(|e| e.kind.polymer())
        .enumerate()
    {
        let Some(MsaSource::Mmseqs(server)) = &entity.msa else {
            continue;
        };
        let chain = CHAIN_IDS[i] as char;
        let key = (server.trim_end_matches('/'), entity.value.as_str());
        if let Some(a) = cache.get(&key) {
            chains[i] = Some(Arc::clone(a));
            continue;
        }
        let a = mmseqs::fetch(key.0, key.1, chain, progress).map_err(|e| chain_error(chain, e))?;
        let a = Arc::new(a);
        cache.insert(key, Arc::clone(&a));
        chains[i] = Some(a);
    }
    Ok(())
}

// The per-chain profile and the dense stack follow the same AF3 convention
// as the query-only path (colabfold-js 259d6341, featurise/msa-features.js).
pub(super) struct Msa {
    pub profile: Vec<[f32; 32]>,
    cells: Vec<Cell>,
}

impl Msa {
    pub fn new(codes: &[u32], ids: &[Vec<u32>; 5], query_rows: usize, chains: Chains) -> Self {
        let n = codes.len();
        let depth = query_rows
            + chains
                .iter()
                .flatten()
                .map(|a| a.hits(query_rows).len())
                .max()
                .unwrap_or(0);
        let mut cells = vec![PAD; depth * n];
        let mut profile = vec![[0.; 32]; n];
        for (t, &code) in codes.iter().enumerate() {
            let chain = ids[2][t] as usize - 1;
            let residue = ids[0][t] as usize - 1;
            let query = if code == 20 { GAP } else { code as u8 };
            cells[t].code = query;
            // Nucleic acids have just their own row in the unpaired block.
            if query_rows == 2 || (code >= 22 && depth > 1) {
                cells[n + t].code = query;
            }
            if let Some(Some(a)) = chains.get(chain) {
                profile[t] = a.sums[residue].map(|v| v as f32 / a.records as f32);
                for (i, row) in a.hits(query_rows).enumerate() {
                    cells[(i + query_rows) * n + t] = row[residue];
                }
            } else {
                profile[t][query as usize] = 1.;
            }
        }
        Self { profile, cells }
    }

    pub fn depth(&self, limits: &wgpu::Limits) -> u32 {
        let bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let n = self.profile.len();
        (self.cells.len() / n)
            .min(ROWS_PER_PASS)
            .min(bytes as usize / (n * CHANNELS as usize * size_of::<f32>())) as u32
    }

    pub fn draw(&self, depth: u32, seed: u32, pass: u32) -> (Vec<u32>, Vec<f32>) {
        let n = self.profile.len();
        let mut rows: Vec<_> = (0..self.cells.len() / n).collect();
        let count = depth as usize;
        if count < rows.len() {
            // A fresh reproducible sample without replacement on every recycle.
            let mut random = super::Normal(seed.wrapping_add(pass.wrapping_mul(0x9e3779b9)));
            for i in 0..count {
                let j = i + (random.uniform() * (rows.len() - i) as f64) as usize;
                rows.swap(i, j);
            }
            rows.truncate(count);
            rows.sort_unstable();
        }
        let mut codes = Vec::with_capacity(n * count);
        let mut deletions = Vec::with_capacity(n * count);
        for row in rows {
            for cell in &self.cells[row * n..(row + 1) * n] {
                codes.push(u32::from(cell.code));
                deletions.push(f32::from(cell.deletion));
            }
        }
        (codes, deletions)
    }
}

#[test]
fn file_query_deletions_and_profile_reach_model_features() {
    use crate::{
        model::{assembly::Assembly, features::Features},
        task::{Entity, Kind},
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    fs::write(
        file.path(),
        b"#4\t1\r\n>query\r\nAC\r\nDE\r\n>hit\nAab.-BZ\n\0",
    )
    .unwrap();
    let mut protein = Entity::new(Kind::Protein, "");
    protein.msa = Some(MsaSource::A3m(file.path().display().to_string()));
    let mut request = Request {
        entities: vec![protein],
        ..Default::default()
    };
    request.validate().unwrap();
    let progress = Progress::default();
    let chains = files(&mut request, 16, &progress).unwrap();
    assert_eq!(request.entities[0].value, "ACDE");
    let assembly = Assembly::build(&request, 16).unwrap();
    let f = Features::from_assembly(assembly, 42, chains);
    let depth = f.msa.depth(&wgpu::Limits::default());
    assert_eq!(depth, 3);
    let (codes, deletions) = f.msa.draw(depth, 42, 0);
    assert_eq!(codes, [0, 4, 3, 6, 0, 4, 3, 6, 0, 21, 3, 6]);
    assert_eq!(deletions[9], 2.);
    let target = f.target(&[0.; 4 * 384]);
    let c = &target[447..894];
    assert_eq!((c[4], c[31 + 4], c[31 + 21], c[62]), (1., 0.5, 0.5, 1.));
    request.entities[0].value = "ACDF".into();
    assert!(
        files(&mut request, 16, &progress)
            .err()
            .unwrap()
            .to_string()
            .contains("chain A")
    );
}

#[test]
fn unpaired_rows_follow_modified_residues_and_keep_chain_profiles_separate() {
    use crate::model::{assembly::Assembly, features::Features};
    let mut request = Request {
        entities: crate::task::Entity::parse_list(
            "protein=AS protein=CD dna=TG modification=A2:SEP",
        )
        .unwrap(),
        ..Default::default()
    };
    request.validate().unwrap();
    let alignment = |data: &[u8]| {
        let mut a = Alignment::default();
        a.append(data, 32, &Progress::default()).unwrap();
        Some(Arc::new(a))
    };
    let chains = vec![
        alignment(b">q\nAS\n>repeat\nAS\n>1\nAqT\n>2\nA-\n"),
        alignment(b">q\nCD\n>1\nCE\n"),
        None,
    ];
    let f = Features::from_assembly(Assembly::build(&request, 64).unwrap(), 7, chains);
    let n = f.codes.len();
    assert_eq!(f.msa.depth(&wgpu::Limits::default()), 3);
    let (codes, deletions) = f.msa.draw(3, 7, 0);
    for t in 1..n - 4 {
        assert_eq!(
            (codes[n + t], deletions[n + t], codes[2 * n + t]),
            (16, 1., 21)
        );
        assert_eq!(f.msa.profile[t][15], 0.5);
    }
    assert_eq!(&codes[2 * n - 4..2 * n], &[4, 6, 29, 27]);
    assert_eq!(&codes[3 * n - 4..], &[21; 4]);
    assert_eq!(f.msa.profile[n - 3][6], 0.5);
    assert_eq!(f.msa.profile[n - 2][29], 1.);
}

#[test]
fn repeats_do_not_displace_late_hits_in_a_heteromer() {
    use crate::model::{assembly::Assembly, features::Features};
    use crate::task::{Entity, Kind};

    let file = tempfile::NamedTempFile::new().unwrap();
    let data = format!(">q\nAC\n{}>late\nAD\n", ">repeat\nAC\n".repeat(MAX_ROWS));
    fs::write(file.path(), data).unwrap();
    let mut protein = Entity::new(Kind::Protein, "");
    protein.msa = Some(MsaSource::A3m(file.path().display().to_string()));
    let mut request = Request {
        entities: vec![protein, Entity::new(Kind::Protein, "GG")],
        ..Default::default()
    };
    request.validate().unwrap();
    let chains = files(&mut request, 16, &Progress::default()).unwrap();
    let f = Features::from_assembly(Assembly::build(&request, 16).unwrap(), 42, chains);
    assert_eq!(f.msa.depth(&wgpu::Limits::default()), 2);
    assert_eq!(&f.msa.draw(2, 42, 0).0[4..], &[0, 3, 21, 21]);
    assert_eq!(f.msa.profile[1][3], 1. / (MAX_ROWS + 2) as f32);
}

#[test]
fn invalid_alignments_fail_instead_of_falling_back_to_the_query() {
    for data in [
        "",
        "ACDE",
        "#2,2\t1,1\n>101\nACDE",
        "#4\t2\n>101\nACDE",
        ">101\nACDE\n\0>102\nGGGG\n\0",
        ">q\nAC-E",
        ">q\nACdE",
        ">q\nACDE\n>hit\nACD",
        ">q\nACDE\n>x\nACDE*",
        ">q\nACDE\n>x\nACDEF",
        ">q\nACDE\n>x\n",
    ] {
        assert!(
            Alignment::default()
                .append(data.as_bytes(), 8, &Progress::default())
                .is_err(),
            "{data}"
        );
    }
}

#[test]
fn depth_and_reproducible_draws_respect_device_limits() {
    let msa = Msa {
        profile: vec![[0.; 32]; 4],
        cells: (0..4096)
            .map(|i| Cell {
                code: (i % 21) as u8,
                deletion: (i % 127) as u8,
            })
            .collect(),
    };
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 4 * 64 * 4 * 16,
        ..Default::default()
    };
    let depth = msa.depth(&limits);
    assert_eq!(depth, 16);
    assert_eq!(msa.draw(depth, 12, 0), msa.draw(depth, 12, 0));
    assert_ne!(msa.draw(depth, 12, 0), msa.draw(depth, 12, 1));
}
