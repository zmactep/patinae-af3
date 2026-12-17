//! Validated prediction input and communication between the UI and compute thread.
use serde::{Deserialize, Serialize};
use std::{
    io,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

/// Chain identifiers in the order used by the panel and the exported PDB.
pub const CHAIN_IDS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Protein,
    Dna,
    Rna,
    Smiles,
    Modification,
    Crosslink,
}

impl Kind {
    pub const POLYMERS: [Self; 3] = [Self::Protein, Self::Dna, Self::Rna];
    pub const OTHER: [Self; 3] = [Self::Smiles, Self::Modification, Self::Crosslink];

    pub fn label(self) -> &'static str {
        match self {
            Self::Protein => "Protein",
            Self::Dna => "DNA",
            Self::Rna => "RNA",
            Self::Smiles => "SMILES",
            Self::Modification => "Modification",
            Self::Crosslink => "Crosslink",
        }
    }

    pub fn polymer(self) -> bool {
        Self::POLYMERS.contains(&self)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Entity {
    pub kind: Kind,
    pub value: String,
}

impl Entity {
    pub fn new(kind: Kind, value: &str) -> Self {
        Self {
            kind,
            value: value.to_owned(),
        }
    }

    pub fn parse_list(input: &str) -> Result<Vec<Self>, String> {
        if !input.contains('=') {
            return Ok(input
                .split(':')
                .map(|chain| Self::new(Kind::Protein, chain))
                .collect());
        }
        input
            .split_whitespace()
            .map(|field| {
                let (tag, value) = field
                    .split_once('=')
                    .ok_or("Expected type=value for each entity")?;
                Self::from_field(tag, value)
            })
            .collect()
    }

    pub fn from_field(tag: &str, value: &str) -> Result<Self, String> {
        // Panel input can include REPL metacharacters, e.g. '#' in a SMILES.
        if tag == "smiles_hex" {
            let bytes = value.as_bytes();
            if !value.is_ascii() || !bytes.len().is_multiple_of(2) {
                return Err("Invalid encoded SMILES".into());
            }
            let bytes = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "Invalid encoded SMILES")?;
            return Ok(Self {
                kind: Kind::Smiles,
                value: String::from_utf8(bytes).map_err(|_| "Invalid encoded SMILES")?,
            });
        }
        let kind = Kind::POLYMERS
            .into_iter()
            .chain(Kind::OTHER)
            .find(|k| tag.eq_ignore_ascii_case(k.label()))
            .ok_or_else(|| format!("Unknown AF3 entity type '{tag}'"))?;
        Ok(Self::new(kind, value))
    }
}

#[derive(Serialize, Deserialize)]
pub struct Request {
    pub entities: Vec<Entity>,
    pub steps: u32,
    pub recycles: u32,
    pub seed: u32,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            entities: Vec::new(),
            steps: Self::MAX_STEPS,
            recycles: 0,
            seed: 42,
        }
    }
}

impl Request {
    pub const MAX_STEPS: u32 = 200;
    pub const MAX_RECYCLES: u32 = 10;
    pub fn validate(&mut self) -> Result<(), String> {
        if !(1..=Self::MAX_STEPS).contains(&self.steps) {
            return Err("Diffusion steps must be 1–200".into());
        }
        if self.recycles > Self::MAX_RECYCLES {
            return Err("Recycles must be 0–10".into());
        }
        // Only polymers, ligands and reacted bridges consume a chain ID.
        let chains = self
            .entities
            .iter()
            .filter(|e| e.kind != Kind::Modification)
            .count();
        if chains > CHAIN_IDS.len() {
            return Err("Expected at most 62 chains".into());
        }
        let mut residues = 0;
        let mut polymer = 0;
        for entity in &mut self.entities {
            let text = entity.value.trim();
            let kind = entity.kind;
            entity.value = if kind.polymer() {
                let letter = char::from(CHAIN_IDS[polymer]);
                polymer += 1;
                let seq = text
                    .split_whitespace()
                    .collect::<String>()
                    .to_ascii_uppercase();
                let alphabet: &[u8] = match kind {
                    Kind::Dna => b"ACGTN",
                    Kind::Rna => b"ACGUN",
                    _ => b"ACDEFGHIKLMNPQRSTVWY",
                };
                if seq.is_empty() || !seq.bytes().all(|c| alphabet.contains(&c)) {
                    return Err(format!(
                        "Invalid {} sequence in chain {letter}.",
                        kind.label()
                    ));
                }
                residues += seq.len();
                seq
            } else if kind == Kind::Smiles {
                if text.is_empty() || !text.bytes().all(|c| c.is_ascii_graphic()) {
                    return Err("Enter a single SMILES string without spaces".into());
                }
                text.to_owned()
            } else {
                if text.contains('?') {
                    return Err(
                        "Target chain removed. Replace ? with a chain ID or remove the annotation."
                            .into(),
                    );
                }
                let field = if kind == Kind::Modification && !text.contains(':') {
                    text.split_whitespace().collect::<Vec<_>>().join(":")
                } else {
                    text.split_whitespace().collect()
                };
                if field.is_empty()
                    || !field
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"-:()".contains(&c))
                {
                    return Err(format!("Invalid {} input", kind.label()));
                }
                field
            };
        }
        if self.entities.iter().all(|e| e.kind.polymer()) && residues < 4 {
            return Err("Expected at least 4 tokens".into());
        }
        if polymer == 0 && !self.entities.iter().any(|e| e.kind == Kind::Smiles) {
            return Err("Enter a polymer or a SMILES ligand".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum Event {
    Weights,
    Device { name: String },
    Trunk { pass: u32 },
    Pairformer { pass: u32 },
    Diffusion { step: u32, steps: u32 },
    Confidence,
}

/// Only the newest event matters when the host polls more slowly than inference.
#[derive(Default)]
pub struct Progress {
    cancelled: AtomicBool,
    latest: Mutex<Option<Event>>,
}

impl Progress {
    pub fn cancel(&self) -> bool {
        !self.cancelled.swap(true, Ordering::Relaxed)
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn check(&self) -> io::Result<()> {
        if self.cancelled() {
            return Err(io::Error::other("Prediction cancelled"));
        }
        Ok(())
    }

    pub fn report(&self, event: Event) -> io::Result<()> {
        self.check()?;
        *self.latest.lock().unwrap() = Some(event);
        Ok(())
    }

    pub fn take(&self) -> Option<Event> {
        self.latest.lock().unwrap().take()
    }
}

#[test]
fn keep_latest_progress_and_latch_cancellation() {
    let progress = Progress::default();
    progress.report(Event::Weights).unwrap();
    progress.report(Event::Trunk { pass: 2 }).unwrap();
    assert!(matches!(progress.take(), Some(Event::Trunk { pass: 2 })));
    assert!(progress.take().is_none());
    assert!(progress.cancel());
    assert!(!progress.cancel());
    assert!(progress.report(Event::Confidence).is_err());
    assert!(progress.take().is_none());
}
