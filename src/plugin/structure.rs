//! Preserve predicted coordinates and explicit connectivity at the desktop
//! boundary. A PDB round trip would infer extra bonds from short distances.
use crate::model::{Polymer, Prediction};
use patinae_mol::{AtomFlags, BondOrder, Element};
use patinae_plugin::prelude::*;
use std::sync::Arc;

pub(super) fn format() -> FormatHandler {
    FormatHandler {
        name: "AF3 prediction".into(),
        extensions: vec!["af3mol".into()],
        reader: Some(Arc::new(|mut input| {
            let mut bytes = vec![];
            input.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            let prediction = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            Ok(vec![molecule(prediction)?])
        })),
        writer: None,
    }
}

fn molecule(prediction: Prediction) -> Result<ObjectMolecule, String> {
    if prediction.atoms.is_empty() {
        return Err("Missing predicted atoms".into());
    }
    let mut mol = ObjectMolecule::new("af3");
    let mut coords = Vec::with_capacity(3 * prediction.atoms.len());
    let mut polymer_atoms = Vec::new();
    let mut indices = Vec::with_capacity(prediction.atoms.len());
    for (i, a) in prediction.atoms.into_iter().enumerate() {
        let element = Element::from_atomic_number(a.element).ok_or("Unknown element")?;
        let mut atom = Atom::new(a.name, element);
        atom.set_residue(a.residue, a.number, a.chain.to_string());
        atom.state.hetatm = a.hetero;
        atom.b_factor = a.plddt;
        atom.formal_charge = a.charge;
        atom.id = i as i32 + 1;
        atom.rank = i as i32;
        if let Some(polymer) = a.polymer {
            let (class, guide) = match polymer {
                Polymer::Protein => (AtomFlags::PROTEIN, "CA"),
                Polymer::Nucleic => (AtomFlags::NUCLEIC, "C4'"),
            };
            let mut flags = class | AtomFlags::POLYMER;
            flags.set(AtomFlags::GUIDE, atom.name.as_ref() == guide);
            polymer_atoms.push((i, flags));
        }
        indices.push(mol.add_atom(atom));
        coords.extend(a.xyz);
    }
    for (i, j, order) in prediction.bonds {
        if i == j || j >= indices.len() || i >= indices.len() || !(1..=4).contains(&order) {
            return Err("Invalid predicted bond".into());
        }
        mol.add_bond(indices[i], indices[j], BondOrder::from_raw(order as i8))
            .map_err(|e| e.to_string())?;
    }
    mol.add_coord_set(CoordSet::from_coords(coords));
    mol.classify_atoms();
    // A modified residue is both a HETATM record and part of the polymer.
    // Generic residue classification may otherwise break the cartoon there.
    let atoms = mol.atoms_slice_mut();
    for (i, flags) in polymer_atoms {
        atoms[i].state.flags = flags;
    }
    Ok(mol)
}

#[test]
fn format_keeps_modified_guides_and_only_declared_bonds() {
    let json = br#"{
        "atoms": [
            {"name":"CA","element":6,"charge":0,"residue":"SEP","number":3,"chain":"A","hetero":true,"polymer":"Protein","xyz":[0,0,0],"plddt":91.125},
            {"name":"C1","element":6,"charge":0,"residue":"LIG","number":1,"chain":"B","hetero":true,"polymer":null,"xyz":[1,0,0],"plddt":72},
            {"name":"O1","element":8,"charge":0,"residue":"LIG","number":1,"chain":"B","hetero":true,"polymer":null,"xyz":[0,1,0],"plddt":72}
        ],
        "bonds":[[1,2,2]],"plddt":78.375,"ptm":0.5
    }"#;
    let read = format().reader.unwrap();
    let mol = read(Box::new(json.as_slice())).unwrap().remove(0);
    assert_eq!(mol.bond_count(), 1);
    assert_eq!(mol.bonds().next().unwrap().order, BondOrder::Double);
    let atom = mol.atoms().next().unwrap();
    assert!(
        atom.state
            .flags
            .contains(AtomFlags::PROTEIN | AtomFlags::GUIDE | AtomFlags::POLYMER)
    );
    assert!(atom.state.hetatm);
    assert_eq!(atom.b_factor, 91.125);
    let mut invalid: Prediction = serde_json::from_slice(json).unwrap();
    invalid.bonds.push((0, 3, 1));
    assert!(molecule(invalid).is_err());
}
