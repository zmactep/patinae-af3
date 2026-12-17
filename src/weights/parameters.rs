//! Buffer layouts for the portable FP32 kernels.
//! Only tensor names and packing instructions are embedded in the binary.
use super::{Store, Tensor};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    io::{self, Read, Seek},
};

#[derive(Deserialize)]
struct Packing {
    layers: usize,
    fields: Vec<Field>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Field {
    Data {
        tensor: String,
        #[serde(default)]
        order: Order,
    },
    Padding {
        zeros: usize,
    },
}
#[derive(Deserialize, Default, Clone, Copy)]
enum Order {
    #[default]
    Flat,
    Transpose,
    Even,
    Odd,
}

pub(crate) struct Parameters {
    pub(crate) store: Store,
    shards: BTreeMap<String, Vec<u8>>,
    packs: BTreeMap<String, Packing>,
}

fn packing() -> io::Result<BTreeMap<String, Packing>> {
    Ok(serde_json::from_str(include_str!(
        "../../assets/tensors/packing.json"
    ))?)
}

impl Parameters {
    pub fn open(store: Store) -> io::Result<Self> {
        let packs = packing()?;
        let mut shards = BTreeMap::new();
        // The large, layered diffusion weights are streamed directly into
        // reusable upload storage. Only the smaller CPU-packed shards stay live.
        for (name, pack) in &packs {
            for field in &pack.fields {
                let Field::Data { tensor, .. } = field else {
                    continue;
                };
                let shard = &store.layout.tensors[tensor].file;
                if name != "transformer" && !shards.contains_key(shard) {
                    let mut file = &store.files[shard];
                    file.rewind()?;
                    let mut bytes = Vec::with_capacity(file.metadata()?.len() as usize);
                    file.read_to_end(&mut bytes)?;
                    shards.insert(shard.clone(), bytes);
                }
            }
        }
        Ok(Self {
            store,
            shards,
            packs,
        })
    }

    // All transformer tensors are flat. Preserve INT5 codes, scales and
    // offsets verbatim and carry the small FP32 biases in the same stream.
    pub(crate) fn transformer(&self, layer: usize, up: &mut super::Upload) -> io::Result<u32> {
        let spec = &self.packs["transformer"];
        assert!(layer < spec.layers);
        up.clear();
        let mut dst = 0;
        for field in &spec.fields {
            let Field::Data {
                tensor,
                order: Order::Flat,
            } = field
            else {
                unreachable!("flat transformer layout")
            };
            let t = &self.store.layout.tensors[tensor];
            let count = t.shape.iter().product::<usize>() / spec.layers;
            up.flat(&self.store, t, layer, count, dst)?;
            dst += count as u32;
        }
        Ok(dst)
    }

    pub fn pack(&self, name: &str, layer: usize) -> Vec<f32> {
        let spec = &self.packs[name];
        assert!(layer < spec.layers);
        let mut out = Vec::new();
        let mut grid = None;
        for f in &spec.fields {
            match f {
                Field::Padding { zeros } => out.resize(out.len() + zeros, 0.),
                Field::Data { tensor, order } => {
                    let t = &self.store.layout.tensors[tensor];
                    let count = t.shape.iter().product::<usize>() / spec.layers;
                    let data = &self.shards[&t.file];
                    let factor = if matches!(order, Order::Odd | Order::Even) {
                        2
                    } else {
                        1
                    };
                    let size = count / factor;
                    let dim = size.isqrt();
                    let role = [
                        "q_projection",
                        "k_projection",
                        "v_projection",
                        "gating_query",
                    ]
                    .iter()
                    .position(|key| {
                        tensor.ends_with(&format!("/{key}/weights")) && name.contains("_grid")
                    });
                    let (start, stride) = if let Some(role) = role {
                        let offset = *grid.get_or_insert_with(|| {
                            let start = out.len();
                            out.resize(start + size * 4, 0.);
                            start
                        });
                        (offset + role, 4)
                    } else {
                        let start = out.len();
                        out.resize(start + size, 0.);
                        (start, 1)
                    };
                    let base = layer * count;
                    for i in 0..size {
                        let j = match order {
                            Order::Flat => i,
                            _ => {
                                ((i % dim) * dim + i / dim) * factor
                                    + usize::from(matches!(order, Order::Odd))
                            }
                        };
                        out[start + i * stride] = decode(t, data, base + j);
                    }
                }
            }
        }
        out
    }
}

fn decode(t: &Tensor, bytes: &[u8], i: usize) -> f32 {
    let base = t.byte_offset as usize;
    if t.block.is_none() {
        let pos = base + 4 * i;
        return f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
    }
    let half_at = |offset: u64| {
        let p = offset as usize + i / 32 * 2;
        half::f16::from_le_bytes([bytes[p], bytes[p + 1]]).to_f32()
    };
    let bit = i * 5;
    let pos = base + bit / 8;
    let bits = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
    let code = (bits >> (bit % 8)) & 31;
    code as f32 * half_at(t.scale_offset.unwrap()) + half_at(t.zero_offset.unwrap())
}

#[test]
fn packing_covers_whole_tensors() {
    let layout = super::full_layout();
    let packs = packing().unwrap();
    for spec in packs.values() {
        for f in &spec.fields {
            if let Field::Data { tensor, .. } = f {
                let t = &layout.tensors[tensor];
                assert_eq!(t.shape.iter().product::<usize>() % spec.layers, 0);
                assert!(matches!(
                    (t.dtype.as_str(), t.block),
                    ("float32", None) | ("int5", Some(32))
                ));
            }
        }
    }
}
