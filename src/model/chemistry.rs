//! Offline components from reference revision 259d6341 (shared/chem/crosslinkers.js,
//! standard-components.js, reference-conformers-nucleic.js and tools/fixtures/ccd), supplemented
//! with wwPDB CCD ideal coordinates for the common protein modifications.
//! SMILES are converted in the prediction thread with sci-form.
use sci_form_conformer::{
    conformer::generate_3d_conformer,
    graph::{BondOrder, Molecule},
};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize, Clone)]
pub(super) struct Site(
    pub usize,
    pub String,
    pub u32,
    pub i32,
    pub f32,
    pub f32,
    pub f32,
);

#[derive(Deserialize)]
pub(super) struct Conformer {
    pub aatype: u32,
    pub internal: Vec<Site>,
    pub terminal: Vec<Site>,
}

type Table = BTreeMap<char, Conformer>;
#[derive(Deserialize)]
pub(super) struct Nucleic {
    pub dna: Table,
    pub rna: Table,
}

pub(super) static PROTEIN: LazyLock<Table> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../assets/chemistry/residues.json")).unwrap()
});
pub(super) static NUCLEIC: LazyLock<Nucleic> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../assets/chemistry/nucleic.json")).unwrap()
});

#[derive(Deserialize, Clone, Default)]
pub(super) struct Component {
    pub atoms: Vec<Site>,
    pub bonds: Vec<(usize, usize, u8)>,
}

#[derive(Deserialize)]
pub(super) struct Modification {
    pub parent: String,
    pub component: Component,
}

impl Modification {
    // Drop the leaving atom and renumber both endpoints of every remaining bond.
    pub fn residue(&self, terminal: bool) -> Component {
        let mut c = self.component.clone();
        if !terminal
            && let Some(drop) = c
                .atoms
                .iter()
                .position(|a| matches!(a.1.as_str(), "OXT" | "OP3"))
        {
            c.atoms.remove(drop);
            c.bonds.retain_mut(|(i, j, _)| {
                if *i == drop || *j == drop {
                    return false;
                }
                *i -= usize::from(*i > drop);
                *j -= usize::from(*j > drop);
                true
            });
        }
        c
    }
}

#[derive(Deserialize)]
pub(super) struct Linker {
    pub ends: [String; 2],
    pub attach: [String; 2],
    pub component: Component,
}

#[derive(Deserialize)]
pub(super) struct Catalog {
    pub standard: BTreeMap<String, Vec<(String, String, u8)>>,
    pub modifications: BTreeMap<String, Modification>,
    pub linkers: BTreeMap<String, Linker>,
    pub aliases: BTreeMap<String, String>,
    pub nhs: BTreeMap<String, String>,
    pub diazirine: BTreeMap<String, String>,
    pub elements: Vec<String>,
}

pub(super) static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../assets/chemistry/components.json")).unwrap()
});

pub(super) fn element(number: u32) -> &'static str {
    CATALOG.elements[number as usize - 1].as_str()
}

pub(super) fn smiles(text: &str, seed: u32) -> Result<Component, String> {
    // from_smiles would otherwise silently discard every fragment but one.
    if text.contains('.') {
        return Err("Enter each disconnected SMILES fragment as a separate entity".into());
    }
    if text.is_empty()
        || !text.is_ascii()
        || text.len() > 4096
        || text.contains("()")
        || text.ends_with(['-', '=', '+', '#', ':', '/', '\\'])
    {
        return Err("Invalid or oversized SMILES".into());
    }
    let mut depth = 0;
    for c in text.bytes() {
        match c {
            b'(' => depth += 1,
            b')' => depth -= 1,
            _ => (),
        }
        if !(0..=64).contains(&depth) {
            return Err("Invalid SMILES branch nesting".into());
        }
    }
    if depth != 0 {
        return Err("Unclosed SMILES branch".into());
    }
    let mol = Molecule::from_smiles_all(text).map_err(|why| format!("Invalid SMILES: {why}"))?;
    let graph = &mol.graph;
    // Distance geometry uses a dense matrix over all atoms, including hydrogens.
    if graph.node_count() > 512 {
        return Err("SMILES exceeds 512 atoms including hydrogens".into());
    }
    let mut c = Component::default();
    let mut indices = vec![None; graph.node_count()];
    let mut counts = [0usize; 128];
    for i in graph.node_indices() {
        let atom = &graph[i];
        if atom.element == 1 {
            continue;
        }
        let z = atom.element as usize;
        if !(1..=CATALOG.elements.len()).contains(&z) {
            return Err("Unsupported element in SMILES".into());
        }
        counts[z] += 1;
        let name = format!("{}{}", element(z as u32), counts[z]);
        if name.len() > 4 {
            return Err("SMILES atom name exceeds PDB field width".into());
        }
        indices[i.index()] = Some(c.atoms.len());
        c.atoms.push(Site(
            0,
            name,
            z as u32,
            i32::from(atom.formal_charge),
            0.,
            0.,
            0.,
        ));
    }
    if c.atoms.is_empty() {
        return Err("SMILES requires a heavy atom".into());
    }
    for e in graph.edge_indices() {
        let (i, j) = graph.edge_endpoints(e).unwrap();
        if let (Some(a), Some(b)) = (indices[i.index()], indices[j.index()]) {
            let order = match graph[e].order {
                BondOrder::Single => 1,
                BondOrder::Double => 2,
                BondOrder::Triple => 3,
                BondOrder::Aromatic => 4,
                _ => return Err("Unsupported SMILES bond".into()),
            };
            c.bonds.push((a, b, order));
        }
    }
    if c.atoms.len() > 1 {
        let coords = generate_3d_conformer(&mol, seed.into())
            .map_err(|e| format!("Cannot generate SMILES coordinates: {e}"))?;
        if coords.nrows() != indices.len()
            || coords.ncols() != 3
            || !coords.iter().all(|v| v.is_finite())
        {
            return Err("Invalid SMILES reference geometry".into());
        }
        for (i, dest) in indices.into_iter().enumerate() {
            if let Some(j) = dest {
                let atom = &mut c.atoms[j];
                [atom.4, atom.5, atom.6] = std::array::from_fn(|k| coords[(i, k)]);
            }
        }
    }
    Ok(c)
}

#[test]
fn smiles_preserves_heavy_atoms_rings_and_formal_charges() {
    let c = smiles("c1ccccc1", 42).unwrap();
    assert_eq!((c.atoms.len(), c.bonds.len()), (6, 6));
    assert_ne!(c.atoms[0].4, c.atoms[1].4);
    let ion = smiles("[Cl-]", 42).unwrap();
    assert_eq!((&*ion.atoms[0].1, ion.atoms[0].3), ("CL1", -1));
    for bad in ["C.C", "C1CC", "C)C", "C=", "", "C(", "NotSmiles"] {
        assert!(smiles(bad, 42).is_err(), "{bad}")
    }
}
