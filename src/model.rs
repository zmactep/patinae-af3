//! Single-sample complex inference on one portable wgpu device.
//! See the third-party notice in plugin/command.rs for the adapted FP32 kernels.
#[macro_use]
mod execution;
mod assembly;
mod atom;
mod chemistry;
mod confidence;
mod diffusion;
mod features;
mod msa;
mod trunk;

use crate::{
    gpu::Gpu,
    pairformer,
    task::{CHAIN_IDS, Event, Progress, Request},
    weights::{self, Parameters},
};
use features::{DENSE, Features};
use serde::{Deserialize, Serialize};
use std::{io, path::Path};

struct Normal(u32);
impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as f64 + 1.) / 4294967297.
    }

    fn next(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    fn vector(&mut self) -> [f64; 3] {
        std::array::from_fn(|_| self.next())
    }
}

#[derive(Serialize, Deserialize)]
pub enum Polymer {
    Protein,
    Nucleic,
}

#[derive(Serialize, Deserialize)]
pub struct PredictedAtom {
    pub name: String,
    pub element: u8,
    pub charge: i8,
    pub residue: String,
    pub number: i32,
    pub chain: char,
    pub hetero: bool,
    pub polymer: Option<Polymer>,
    pub xyz: [f32; 3],
    pub plddt: f32,
}

#[derive(Serialize, Deserialize)]
pub struct Prediction {
    pub atoms: Vec<PredictedAtom>,
    pub bonds: Vec<(usize, usize, u8)>,
    pub plddt: f64,
    pub ptm: f64,
}

fn prediction(features: Features, xyz: &[f32], scores: &[f32], ptm: f64) -> io::Result<Prediction> {
    let mut total = 0.;
    let n = features.codes.len();
    let mut atoms = Vec::with_capacity(features.atoms.len());
    for a in features.atoms {
        let token = a.slot / DENSE;
        let chain = features.ids[2 * n + token];
        let (residue, hetero) = &features.residues[token];
        let xyz = std::array::from_fn(|i| xyz[a.slot * 3 + i]);
        let plddt = scores[a.slot];
        if !xyz.iter().all(|v| v.is_finite()) || !plddt.is_finite() || !ptm.is_finite() {
            return Err(io::Error::other("Non-finite AF3 output"));
        }
        total += f64::from(plddt);
        atoms.push(PredictedAtom {
            name: a.name,
            element: a.element as u8,
            charge: i8::try_from(a.charge).map_err(io::Error::other)?,
            residue: residue.clone(),
            number: features.ids[token] as i32,
            chain: CHAIN_IDS[chain as usize - 1] as char,
            hetero: *hetero,
            polymer: match features.codes[token] {
                0..=19 => Some(Polymer::Protein),
                22..=30 => Some(Polymer::Nucleic),
                _ => None,
            },
            xyz,
            plddt,
        });
    }
    let mut bonds = features.polymer_bonds;
    bonds.extend(features.bonds);
    Ok(Prediction {
        plddt: total / atoms.len() as f64,
        atoms,
        bonds,
        ptm,
    })
}

pub fn predict(
    directory: &Path,
    mut request: Request,
    progress: &Progress,
) -> io::Result<Prediction> {
    request.validate().map_err(io::Error::other)?;
    progress.check()?;
    let gpu = Gpu::new()?;
    let limits = gpu.device.limits();
    let capacity = pairformer::token_capacity(&limits, 2);
    let mut alignments = msa::files(&mut request, capacity as usize, progress)?;
    let minimum: usize = request
        .entities
        .iter()
        .filter(|e| e.kind.polymer())
        .map(|e| e.value.len())
        .sum();
    if minimum > capacity as usize {
        return Err(io::Error::other(format!(
            "Requested {minimum} residues. This GPU supports 4–{capacity} tokens with the current FP32 layout."
        )));
    }
    let input = assembly::Assembly::build(&request, capacity).map_err(io::Error::other)?;
    let n = input.tokens as u32;
    pairformer::check_tokens(&limits, n, 2)?;
    progress.report(Event::Device {
        name: format!("{} · {:?}", gpu.name, gpu.backend),
    })?;
    msa::servers(&request, &mut alignments, progress)?;
    progress.report(Event::Weights)?;
    let store = weights::Store::open(directory, progress)?;
    progress.check()?;
    let f = Features::from_assembly(input, request.seed, alignments);
    let model = execution::Model::new(
        &gpu,
        Parameters::open(store)?,
        n,
        f.atoms.len() as u32,
        f.msa.depth(&limits),
    );
    progress.check()?;
    let target = atom::target(&model, &f);
    let state = trunk::trunk(
        &model,
        &f,
        &target,
        request.recycles,
        request.seed,
        progress,
    )?;
    let xyz = diffusion::sample(
        &model,
        &f,
        &state,
        &target,
        request.steps,
        request.seed,
        progress,
    )?;
    progress.report(Event::Confidence)?;
    let (plddt, ptm) = confidence::scores(&model, &f, state, &target, &xyz);
    progress.check()?;
    prediction(f, &xyz, &plddt, ptm)
}

#[test]
fn prediction_uses_dense_atom_indices_and_chain_numbers() {
    let f = Features::new("AA:GG", 42);
    let mut scores = vec![0.; f.mask.len()];
    scores[2 * DENSE] = 93.25;
    let xyz = vec![0.; scores.len() * 3];
    let out = prediction(f, &xyz, &scores, 0.5).unwrap();
    let a = out.atoms.iter().find(|a| a.chain == 'B').unwrap();
    assert_eq!(
        (a.name.as_str(), a.residue.as_str(), a.number),
        ("N", "GLY", 1)
    );
    assert_eq!(a.plddt, 93.25);
}

#[test]
#[ignore = "requires a wgpu adapter and the user's AF3 INT5 bundle in dist/af3/weights"]
fn gpu_heteromer_matches_reference() {
    // Reference 259d6341, query only. This catches changes to MSA pairing,
    // the sampling schedule, recycling and per-atom confidence indexing.
    let request = Request {
        entities: crate::task::Entity::parse_list("ACDEFGHIKLMNPQRSTVWY:MWDDET").unwrap(),
        steps: 12,
        recycles: 1,
        seed: 7,
    };
    let out = predict(Path::new("dist/af3/weights"), request, &Progress::default()).unwrap();
    let atoms = out.atoms;
    assert_eq!(atoms.len(), 223);
    let a = &atoms[169];
    assert_eq!(
        (a.name.as_str(), a.residue.as_str(), a.chain, a.number),
        ("CA", "MET", 'B', 1)
    );
    let values = a.xyz;
    for (got, expected) in values.into_iter().zip([1.741, -2.839, -3.084]) {
        assert!((got - expected).abs() < 0.02, "{got} vs {expected}");
    }
    assert!((out.plddt - 63.70352).abs() < 0.05);
    assert!((out.ptm - 0.163598).abs() < 0.001);
}

#[test]
#[ignore = "requires a wgpu adapter and the user's AF3 INT5 bundle in dist/af3/weights"]
fn gpu_recycle_crosses_partial_pair_pages() {
    // The first length with four pages also crosses the conditioning window.
    // Use the FP32 output from before buffer sharing at both ends of a recycled chain.
    let request = Request {
        entities: crate::task::Entity::parse_list(&"ACDEFGHIKLMNPQRSTVWY".repeat(13)[..257])
            .unwrap(),
        steps: 2,
        recycles: 1,
        seed: 42,
    };
    let out = predict(Path::new("dist/af3/weights"), request, &Progress::default()).unwrap();
    let atoms = out.atoms;
    assert_eq!(atoms.len(), 2139);
    for (atom, expected) in [
        (0, [-21.688, 3.897, -29.306]),
        (2138, [23.324, -8.299, 33.415]),
    ] {
        for (got, want) in atoms[atom].xyz.into_iter().zip(expected) {
            assert!((got - want).abs() < 0.02, "atom {atom}: {got} vs {want}");
        }
    }
    assert!((out.plddt - 28.35107).abs() < 0.05);
    assert!((out.ptm - 0.181428).abs() < 0.001);
}

#[test]
#[ignore = "requires a wgpu adapter and the user's AF3 INT5 bundle in dist/af3/weights"]
fn gpu_modified_complex_matches_reference() {
    let request = Request {
        entities: crate::task::Entity::parse_list(
            "protein=AKSK dna=ACGT rna=ACGU modification=A3:SEP crosslink=DSSO:A2-A4",
        )
        .unwrap(),
        steps: 5,
        recycles: 0,
        seed: 42,
    };
    let out = predict(Path::new("dist/af3/weights"), request, &Progress::default()).unwrap();
    assert_eq!(out.atoms.len(), 213);
    for (got, want) in out.atoms[0].xyz.into_iter().zip([1.824, 2.847, -3.238]) {
        assert!((got - want).abs() < 0.02);
    }
    assert!((out.plddt - 90.01414).abs() < 0.05);
    assert!((out.ptm - 0.421146).abs() < 0.001);
}

#[test]
#[ignore = "requires a wgpu adapter and the user's AF3 INT5 bundle in dist/af3/weights"]
fn gpu_deep_a3m_uses_rows_beyond_the_pair_workspace() {
    // Same query and column profiles. Only the co-occurrences in the last
    // rows change, well beyond what fits in the short chain's pair buffers.
    use crate::task::{Entity, Kind, MsaSource};
    let run = |tail: &str| {
        let file = tempfile::NamedTempFile::new().unwrap();
        let data = format!(
            ">q\nACDE\n{}{}",
            ">same\nGGGE\n".repeat(32),
            tail.repeat(32)
        );
        std::fs::write(file.path(), data).unwrap();
        let mut protein = Entity::new(Kind::Protein, "");
        protein.msa = Some(MsaSource::A3m(file.path().display().to_string()));
        let request = Request {
            entities: vec![protein],
            steps: 3,
            ..Default::default()
        };
        predict(Path::new("dist/af3/weights"), request, &Progress::default()).unwrap()
    };
    let a = run(">x\nACGG\n>y\nGGDE\n");
    let b = run(">x\nAGDG\n>y\nGCGE\n");
    assert_eq!(a.atoms.len(), b.atoms.len());
    assert!(
        (a.plddt - b.plddt).abs() > 0.001,
        "{} vs {}",
        a.plddt,
        b.plddt
    );
}
