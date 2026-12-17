//! AF3 dense atom indexing and reference-space transforms, following
//! shared/af3/featurise/featurise.js at reference revision 259d6341.
use super::{Normal, assembly::Assembly, chemistry::Site};

pub const DENSE: usize = 24;

pub struct Atom {
    pub slot: usize,
    pub name: String,
    pub pos: [f32; 3],
    pub element: u32,
    pub charge: i32,
}

pub struct Features {
    pub atoms: Vec<Atom>,
    pub mask: Vec<f32>,
    pub codes: Vec<u32>,
    pub msa: Vec<u32>,
    pub depth: u32,
    pub ids: Vec<u32>,
    pub beta: Vec<usize>,
    pub residues: Vec<(String, bool)>,
    pub polymer_bonds: Vec<(usize, usize, u8)>,
    pub bonds: Vec<(usize, usize, u8)>,
    spaces: Vec<u32>,
}

impl Features {
    pub fn from_assembly(input: Assembly, seed: u32) -> Self {
        let mut random = Normal(seed);
        let mut atoms = Vec::with_capacity(input.atoms);
        let mut codes = Vec::with_capacity(input.tokens);
        let mut msa = Vec::with_capacity(input.tokens);
        let mut residues = Vec::with_capacity(input.tokens);
        let mut beta = Vec::with_capacity(input.tokens);
        let mut spaces = Vec::with_capacity(input.tokens);
        let mut space = 0;
        let mut ids: [Vec<u32>; 5] = Default::default();
        let mut bonds = input.links;
        for (chain, c) in input.chains.into_iter().enumerate() {
            for (r, group) in c.residues.into_iter().enumerate() {
                let sites = &group.component.atoms;
                let start = codes.len();
                let count = if group.atomized { sites.len() } else { 1 };
                for token in start..start + count {
                    codes.push(group.code);
                    // Ligands have unknown restype but a gap in the query and profile.
                    msa.push(if group.code == 20 { 21 } else { group.code });
                    residues.push((group.name.clone(), group.atomized));
                    beta.push(token * DENSE + group.beta);
                    spaces.push(space);
                    for (column, id) in ids.iter_mut().zip([
                        r as u32 + 1,
                        token as u32 + 1,
                        chain as u32 + 1,
                        c.entity,
                        c.copy,
                    ]) {
                        column.push(id)
                    }
                }
                space += 1;
                let offset = atoms.len();
                bonds.extend(
                    group
                        .component
                        .bonds
                        .into_iter()
                        .map(|(i, j, order)| (offset + i, offset + j, order)),
                );
                let mut centre = [0.; 3];
                for &Site(_, _, _, _, x, y, z) in sites {
                    for (s, v) in centre.iter_mut().zip([x, y, z]) {
                        *s += v as f64
                    }
                }
                let centre = centre.map(|s| s / sites.len() as f64);
                let [a, b, c, d] = std::array::from_fn(|_| random.next());
                let norm = (a * a + b * b + c * c + d * d).sqrt();
                let [a, b, c, d] = [a, b, c, d].map(|v| v / norm);
                let rotation = [
                    [
                        a * a + b * b - c * c - d * d,
                        2. * (b * c - a * d),
                        2. * (b * d + a * c),
                    ],
                    [
                        2. * (b * c + a * d),
                        a * a - b * b + c * c - d * d,
                        2. * (c * d - a * b),
                    ],
                    [
                        2. * (b * d - a * c),
                        2. * (c * d + a * b),
                        a * a - b * b - c * c + d * d,
                    ],
                ];
                let shift = random.vector();
                for (i, Site(slot, name, element, charge, x, y, z)) in
                    group.component.atoms.into_iter().enumerate()
                {
                    let token = if group.atomized { start + i } else { start };
                    let xyz = [x, y, z];
                    let [x, y, z] =
                        std::array::from_fn(|j| (xyz[j] as f64 - centre[j]) as f32 as f64);
                    let pos = std::array::from_fn(|j| {
                        let [u, v, w] = rotation[j];
                        (x * u + y * v + z * w + shift[j]) as f32
                    });
                    atoms.push(Atom {
                        slot: token * DENSE + slot,
                        name,
                        element,
                        charge,
                        pos,
                    });
                }
            }
        }
        let mut mask = vec![0.; codes.len() * DENSE];
        for atom in &atoms {
            mask[atom.slot] = 1.;
        }
        Self {
            atoms,
            mask,
            codes,
            msa,
            depth: input.depth,
            ids: ids.concat(),
            beta,
            residues,
            polymer_bonds: input.polymer_bonds,
            bonds,
            spaces,
        }
    }

    #[cfg(test)]
    pub(super) fn new(text: &str, seed: u32) -> Self {
        let mut request = crate::task::Request {
            entities: crate::task::Entity::parse_list(text).unwrap(),
            seed,
            ..Default::default()
        };
        request.validate().unwrap();
        Self::from_assembly(Assembly::build(&request, 4095).unwrap(), seed)
    }

    pub fn condition(&self, w: &[f32]) -> Vec<f32> {
        const C: usize = 128;
        let mut out = vec![0.; self.mask.len() * C];
        for atom in &self.atoms {
            let charge = (atom.charge as f64).asinh() as f32;
            let [x, y, z] = atom.pos.map(f64::from);
            let mut letters = [0; 4];
            for (slot, ch) in letters.iter_mut().zip(atom.name.bytes()) {
                *slot = (ch - 32) as usize
            }
            for c in 0..C {
                let p = (x * w[c] as f64 + y * w[C + c] as f64 + z * w[C * 2 + c] as f64) as f32;
                let mut value = p + w[C * 3 + c];
                value += w[(5 + atom.element as usize) * C + c];
                value += charge * w[4 * C + c];
                let names = letters
                    .iter()
                    .enumerate()
                    .map(|(i, l)| w[(133 + i * 64 + l) * C + c] as f64)
                    .sum::<f64>();
                out[atom.slot * C + c] = value + names as f32;
            }
        }
        out
    }
    // Query blocks of 32 compact atoms share a sliding window of up to 128 keys.
    // The final two tables deliberately use different layouts for reference IDs.
    pub fn gathers(&self) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let count = self.atoms.len();
        let queries = count.next_multiple_of(32);
        let keys = count.min(128);
        let rows = queries / 32 * keys;
        let mut qref = vec![0.; queries * 3];
        let mut kref = vec![0.; rows * 3];
        let mut index = vec![0; queries];
        let mut inverse = vec![0; self.mask.len()];
        for (i, atom) in self.atoms.iter().enumerate() {
            index[i] = atom.slot as u32;
            inverse[atom.slot] = i as u32;
            qref[i * 3..i * 3 + 3].copy_from_slice(&atom.pos);
        }
        let mut window = Vec::with_capacity(rows);
        for block in 0..queries / 32 {
            let start = (block * 32 + 16).saturating_sub(keys / 2).min(count - keys);
            for (k, atom) in self.atoms.iter().enumerate().skip(start).take(keys) {
                let slot = window.len() * 3;
                kref[slot..slot + 3].copy_from_slice(&atom.pos);
                window.push(k as u32);
            }
        }
        let mut data = index.clone();
        let token = |slot: &u32| *slot / DENSE as u32;
        let valid = (0..queries).map(|i| u32::from(i < count));
        data.extend(valid.clone());
        data.extend(index.iter().map(token));
        data.extend(valid);
        data.extend_from_slice(&window);
        data.extend(std::iter::repeat_n(1, rows));
        data.extend(window.iter().map(|&i| token(&index[i as usize])));
        data.extend(std::iter::repeat_n(1, rows));
        data.extend(inverse);
        data.extend(self.mask.iter().map(|&v| v as u32));
        let uid = |flat: &u32| self.spaces[token(flat) as usize];
        data.extend(index.iter().map(uid));
        data.extend(window.iter().map(uid));
        (data, qref, kref)
    }

    pub fn target(&self, act: &[f32]) -> Vec<f32> {
        let mut out = vec![0.; 447 * self.codes.len()];
        for ((r, (&code, &profile)), features) in out
            .as_chunks_mut::<447>()
            .0
            .iter_mut()
            .zip(self.codes.iter().zip(&self.msa))
            .zip(act.as_chunks::<384>().0)
        {
            r[code as usize] = 1.;
            r[31 + profile as usize] = 1.;
            r[63..].copy_from_slice(features);
        }
        out
    }
}
#[test]
fn chain_identity_and_terminal_atoms() {
    let f = Features::new("AA:AA:G", 42);
    assert_eq!(&f.ids[15..], &[1, 1, 1, 1, 2, 1, 1, 2, 2, 1]);
    assert_eq!(f.atoms.iter().filter(|a| a.name == "OXT").count(), 3);
    assert_eq!(f.beta[4], 97);
}
#[test]
fn seeded_reference_motion() {
    let f = Features::new("ACDEF:AAA", 42);
    assert_eq!(f.atoms.len(), 56);
    assert_eq!(f.atoms[0].pos, [0.9524102, 0.64939827, 0.033462398]);
}

#[test]
fn query_only_alignment_depends_on_entities() {
    assert_eq!(Features::new("AAAA", 7).depth, 2);
    assert_eq!(Features::new("AA:AA", 7).depth, 2);
    assert_eq!(Features::new("AA:AC", 7).depth, 1);
}

#[test]
fn mixed_complex_matches_reference_tokenization() {
    let f = Features::new(
        "protein=AKSK dna=ACGT rna=ACGU modification=A3:SEP crosslink=DSSO:A2-A4",
        42,
    );
    assert_eq!((f.codes.len(), f.atoms.len(), f.depth), (31, 213, 2));
    assert_eq!(&f.codes[13..21], &[26, 28, 27, 29, 22, 24, 23, 25]);
    assert_eq!(&f.msa[21..], &[21; 10]);
    assert_eq!(&f.ids[2..12], &[3; 10]);
    assert_eq!(&f.spaces[2..12], &[2; 10]);
    let edges: Vec<_> = f
        .bonds
        .iter()
        .map(|&(i, j, _)| (f.atoms[i].slot / DENSE, f.atoms[j].slot / DENSE))
        .collect();
    assert_eq!(edges.len(), 20);
    assert_eq!(&edges[..2], &[(1, 22), (12, 29)]);
    assert!(!edges.contains(&(22, 1)));
}

#[test]
fn standard_components_cover_all_atoms_including_unknown_bases() {
    let f = Features::new("protein=ACDEFGHIKLMNPQRSTVWY dna=NACGTN rna=NACGUN", 42);
    assert!(f.bonds.is_empty());
    let mut linked = vec![false; f.atoms.len()];
    for (a, b, _) in f.polymer_bonds {
        linked[a] = true;
        linked[b] = true;
    }
    for (atom, present) in f.atoms.iter().zip(linked) {
        assert!(
            present,
            "{} in {}",
            atom.name,
            f.residues[atom.slot / DENSE].0
        );
    }
}
