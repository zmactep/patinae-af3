//! Resolve named residues before expanding them into AF3 tokens. In the
//! model a modified residue has many tokens but still one reference space.
use super::chemistry::{CATALOG, Component, NUCLEIC, PROTEIN, smiles};
use crate::task::{CHAIN_IDS, Entity, Kind, Request};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const NAMES: [&str; 31] = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG",
    "DC", "DT", "DN",
];

pub(super) struct Residue {
    pub name: String,
    pub code: u32,
    pub component: Component,
    pub atomized: bool,
    pub beta: usize,
}

impl Residue {
    fn polymer(
        kind: Kind,
        letter: char,
        terminal: bool,
        modification: Option<&str>,
    ) -> Result<Self, String> {
        let table = match kind {
            Kind::Dna => &NUCLEIC.dna,
            Kind::Rna => &NUCLEIC.rna,
            _ => &PROTEIN,
        };
        let reference = table
            .get(&letter)
            .ok_or_else(|| format!("Missing {} reference for {letter}", kind.label()))?;
        let code = reference.aatype;
        let name = if code == 30 && kind == Kind::Rna {
            "N"
        } else {
            NAMES[code as usize]
        };
        if let Some(key) = modification {
            let entry = CATALOG
                .modifications
                .get(key)
                .ok_or_else(|| format!("Unknown modification {key} in offline CCD table"))?;
            if entry.parent != name && !(key == "PCA" && name == "GLU") {
                return Err(format!(
                    "{key} needs {} but the target is {name}",
                    entry.parent
                ));
            }
            return Ok(Self {
                name: key.into(),
                code,
                component: entry.residue(terminal),
                atomized: true,
                beta: 0,
            });
        }
        let atoms = if terminal {
            &reference.terminal
        } else {
            &reference.internal
        };
        let beta = match kind {
            Kind::Protein if letter == 'G' => "CA",
            Kind::Protein => "CB",
            _ if matches!(letter, 'A' | 'G') => "C4",
            _ => "C2",
        };
        let beta = atoms.iter().find(|a| a.1 == beta).unwrap_or(&atoms[0]).0;
        Ok(Self {
            name: name.into(),
            code,
            component: Component {
                atoms: atoms.clone(),
                bonds: vec![],
            },
            atomized: false,
            beta,
        })
    }

    fn atom(&self, name: &str) -> Result<usize, String> {
        self.component
            .atoms
            .iter()
            .position(|a| a.1 == name)
            .ok_or_else(|| format!("Missing atom {name} in {}", self.name))
    }
}

pub(super) struct Chain {
    pub residues: Vec<Residue>,
    pub entity: u32,
    pub copy: u32,
    pub first_atom: usize,
}
#[derive(Default)]
pub(super) struct Assembly {
    pub chains: Vec<Chain>,
    pub tokens: usize,
    pub atoms: usize,
    pub polymer_bonds: Vec<(usize, usize, u8)>,
    pub links: Vec<(usize, usize, u8)>,
    pub query_rows: usize,
}

type Position = (usize, usize);

fn position(input: &str, polymers: &[&Entity]) -> Result<Position, String> {
    let bad = || format!("Unknown residue {input}. Use a chain letter and a 1-based position.");
    let (&letter, number) = input.as_bytes().split_first().ok_or_else(bad)?;
    let chain = CHAIN_IDS
        .iter()
        .position(|&id| id == letter)
        .ok_or_else(bad)?;
    let index = std::str::from_utf8(number)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(bad)?;
    if index >= polymers.get(chain).ok_or_else(bad)?.value.len() {
        return Err(bad());
    }
    Ok((chain, index))
}

impl Assembly {
    // Patinae needs the full topology, including the edges implicit in AF3's
    // residue tokens. Never infer these from noisy predicted coordinates.
    fn connect_polymer(&mut self, kind: Kind, residues: &[Residue]) -> Result<(), String> {
        let (start, end) = if kind == Kind::Protein {
            ("N", "C")
        } else {
            ("P", "O3'")
        };
        let mut offset = self.atoms;
        let mut previous = None;
        for residue in residues {
            if let Some(from) = previous {
                self.polymer_bonds
                    .push((from, offset + residue.atom(start)?, 1));
            }
            previous = Some(offset + residue.atom(end)?);
            if !residue.atomized {
                // N retains just the sugar-phosphate backbone, including O2' in RNA.
                let key = if residue.code == 30 {
                    "A"
                } else {
                    &residue.name
                };
                for (a, b, order) in &CATALOG.standard[key] {
                    // Terminal and internal residues have different leaving atoms.
                    if let (Ok(i), Ok(j)) = (residue.atom(a), residue.atom(b)) {
                        self.polymer_bonds.push((offset + i, offset + j, *order));
                    }
                }
            }
            offset += residue.component.atoms.len();
        }
        Ok(())
    }

    pub fn build(request: &Request, max_tokens: u32) -> Result<Self, String> {
        let rows = &request.entities;
        let polymers: Vec<_> = rows.iter().filter(|e| e.kind.polymer()).collect();
        let mut mods = BTreeMap::new();
        for row in rows.iter().filter(|e| e.kind == Kind::Modification) {
            let (at, code) = row
                .value
                .split_once(':')
                .ok_or("Enter a modification as A3 SEP")?;
            let key = position(at, &polymers)?;
            if mods.insert(key, code.to_ascii_uppercase()).is_some() {
                return Err(format!("Duplicate modification at {at}"));
            }
        }
        let proteins: BTreeSet<_> = polymers
            .iter()
            .filter(|p| p.kind == Kind::Protein)
            .map(|p| p.value.as_str())
            .collect();
        let mut out = Self {
            query_rows: if polymers.is_empty() || proteins.len() > 1 {
                1
            } else {
                2
            },
            ..Self::default()
        };
        let mut copies = BTreeMap::new();
        let mut push =
            |out: &mut Self, key: String, residues: Vec<Residue>| -> Result<(), String> {
                let next = copies.len() as u32 + 1;
                let (entity, copy) = copies.entry(key).or_insert((next, 0));
                *copy += 1;
                let first_atom = out.atoms;
                for r in &residues {
                    out.tokens += if r.atomized {
                        r.component.atoms.len()
                    } else {
                        1
                    };
                    out.atoms += r.component.atoms.len();
                }
                if out.tokens > max_tokens as usize {
                    return Err(format!(
                        "Input needs at least {} tokens. GPU limit is {max_tokens} tokens.",
                        out.tokens
                    ));
                }
                out.chains.push(Chain {
                    residues,
                    entity: *entity,
                    copy: *copy,
                    first_atom,
                });
                Ok(())
            };
        // ID order is polymers, input ligands, then bridges.
        for (c, p) in polymers.iter().enumerate() {
            let mut residues = Vec::new();
            let mut key = p.kind.label().to_string();
            for (i, letter) in p.value.chars().enumerate() {
                let terminal = if p.kind == Kind::Protein {
                    i + 1 == p.value.len()
                } else {
                    i == 0
                };
                let code = mods.get(&(c, i)).map(String::as_str);
                let r = Residue::polymer(p.kind, letter, terminal, code)
                    .map_err(|why| format!("{}{}: {why}", char::from(CHAIN_IDS[c]), i + 1))?;
                key.push('/');
                key.push_str(&r.name);
                residues.push(r);
            }
            out.connect_polymer(p.kind, &residues)?;
            push(&mut out, key, residues)?;
        }
        let ligand = |name: String, component| {
            vec![Residue {
                name,
                code: 20,
                component,
                atomized: true,
                beta: 0,
            }]
        };
        for row in rows.iter().filter(|e| e.kind == Kind::Smiles) {
            let component = smiles(&row.value, request.seed)?;
            push(
                &mut out,
                format!("smiles/{}", row.value),
                ligand("LIG".into(), component),
            )?;
        }
        let mut linked = BTreeSet::new();
        for row in rows.iter().filter(|e| e.kind == Kind::Crosslink) {
            let usage = "Enter a crosslink as DSSO: A2 - B1";
            let (name, ends) = row.value.split_once(':').ok_or(usage)?;
            let (start, end) = ends.split_once('-').ok_or(usage)?;
            let name = name.to_ascii_uppercase();
            let key = CATALOG.aliases.get(&name).unwrap_or(&name);
            let xl = CATALOG
                .linkers
                .get(key)
                .ok_or_else(|| format!("Unknown crosslinker {name}"))?;
            for (k, site) in [start, end].into_iter().enumerate() {
                let (chain, r) = position(site, &polymers)?;
                if polymers[chain].kind != Kind::Protein {
                    return Err(format!("{site} must be a protein residue"));
                }
                if !linked.insert((chain, r)) {
                    return Err(format!("Repeated crosslink site {site}"));
                }
                let c = &out.chains[chain];
                let residue = &c.residues[r];
                let target = match xl.ends[k].as_str() {
                    "nhs" => CATALOG
                        .nhs
                        .get(&residue.name)
                        .map(String::as_str)
                        .or((r == 0).then_some("N")),
                    "diazirine" => CATALOG.diazirine.get(&residue.name).map(String::as_str),
                    _ => None,
                }
                .ok_or_else(|| format!("{site} ({}) cannot attach to {name}", residue.name))?;
                let from = c.first_atom
                    + c.residues[..r]
                        .iter()
                        .map(|one| one.component.atoms.len())
                        .sum::<usize>()
                    + residue.atom(target)?;
                let to = out.atoms
                    + xl.component
                        .atoms
                        .iter()
                        .position(|a| a.1 == xl.attach[k])
                        .ok_or("Unknown bridge atom")?;
                out.links.push((from, to, 1));
            }
            // PDB residue identifiers have three columns.
            let pdb = if key.len() <= 3 {
                key.clone()
            } else {
                "XLK".into()
            };
            push(
                &mut out,
                format!("xl/{key}"),
                ligand(pdb, xl.component.clone()),
            )?;
        }
        Ok(out)
    }
}

#[cfg(test)]
fn assemble(text: &str, capacity: u32) -> Result<Assembly, String> {
    let mut request = Request {
        entities: Entity::parse_list(text)?,
        ..Default::default()
    };
    request.validate()?;
    Assembly::build(&request, capacity)
}

#[test]
fn validate_positions_parents_link_sites_and_expanded_capacity() {
    for (input, message) in [
        ("protein=AKSK modification=A0:SEP", "Unknown residue"),
        ("protein=AKSK modification=B3:SEP", "Unknown residue"),
        ("protein=AKSK modification=A3:BAD", "Unknown modification"),
        ("protein=AKSK modification=A2:SEP", "needs SER"),
        (
            "protein=AKSK modification=A3:SEP modification=A3:SEP",
            "Duplicate",
        ),
        ("protein=AKSK crosslink=DSSO:A2-A2", "Repeated"),
        ("protein=AKAK crosslink=DSSO:A2-A3", "cannot attach"),
        (
            "protein=AKAK dna=ACGT crosslink=DSSO:A2-B1",
            "protein residue",
        ),
        ("protein=AKAK crosslink=BAD:A2-A4", "Unknown crosslinker"),
        ("protein=AKSK modification=A3:SEP", "13 tokens"),
    ] {
        let Err(error) = assemble(input, 12) else {
            panic!("accepted {input}")
        };
        assert!(error.contains(message), "{input}: {error}");
    }
}

#[test]
fn all_catalog_entries_resolve_internal_terminal_and_attachment_atoms() {
    for (code, entry) in &CATALOG.modifications {
        let (kind, table) = match entry.parent.len() {
            1 => ("rna", &NUCLEIC.rna),
            2 => ("dna", &NUCLEIC.dna),
            _ => ("protein", &*PROTEIN),
        };
        let (letter, _) = table
            .iter()
            .find(|(_, r)| NAMES[r.aatype as usize] == entry.parent)
            .unwrap();
        let complex = assemble(
            &format!("{kind}={letter}{letter} modification=A1:{code} modification=A2:{code}"),
            100,
        )
        .unwrap();
        assert_eq!(
            complex.tokens,
            2 * entry.component.atoms.len() - 1,
            "{code}"
        );
        assert_eq!(complex.polymer_bonds.len(), 1);
        for r in &complex.chains[0].residues {
            assert!(r.component.bonds.iter().all(|&(i, j, order)| i.max(j)
                < r.component.atoms.len()
                && (1..=4).contains(&order)));
        }
    }
    for key in CATALOG.linkers.keys().chain(CATALOG.aliases.keys()) {
        let complex =
            assemble(&format!("protein=AK protein=KG crosslink={key}:A2-B1"), 100).unwrap();
        assert_eq!(complex.links.len(), 2);
        assert!(
            complex
                .links
                .iter()
                .all(|&(from, to, _)| from < complex.chains[2].first_atom
                    && to >= complex.chains[2].first_atom
                    && to < complex.atoms)
        );
    }
}
