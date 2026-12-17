//! Compile the Pairformer pipelines for a fixed token count.
use super::{layout::pages, tuning::AttentionShape};
use crate::gpu::{Gpu, Kernel};

fn specialize(src: &str, n: u32) -> String {
    src.replace("__TOKENS__", &n.to_string())
        .replace("__PAGES__", &pages(n).to_string())
        .replace("__PAIRS__", &(n * n).to_string())
}
// Both orientations share the same source. Each pipeline specializes the
// layout once, so the inner loops have no runtime direction switch.
pub(super) fn directional(src: &str, n: u32, flip: bool) -> String {
    specialize(src, n).replace("__FLIP__", if flip { "true" } else { "false" })
}

macro_rules! shaders {
    ($($name:ident),+) => {
        pub(crate) struct Kernels {
            pub(super) triangle: [Kernel; 2],
            pub(super) attention: [Kernel; 2],
            pub(super) shape: AttentionShape,
            $(pub(super) $name: Kernel),+
        }
        impl Kernels {
            pub(crate) fn new(gpu: &Gpu, n: u32, shape: AttentionShape) -> Self {
                let triangle = [false, true].map(|flip| {
                    let name = if flip { "triangle_contract_in" } else { "triangle_contract" };
                    let source = include_str!("../shaders/pairformer/triangle_contract.wgsl");
                    Kernel::new(&gpu.device, name, &directional(source, n, flip))
                });
                Self {
                    triangle,
                    attention: shape.kernels(gpu, n, 8),
                    shape,
                    $($name: {
                        let src = include_str!(concat!("../shaders/pairformer/", stringify!($name), ".wgsl"));
                        Kernel::new(&gpu.device, stringify!($name), &specialize(src, n))
                    }),+
                }
            }
        }
    };
}
shaders!(
    triangle_norm,
    triangle_ab,
    triangle_hidden,
    triangle_project,
    grid_norm,
    grid_bias,
    grid_project,
    grid_norm_t,
    grid_out,
    grid_out_t,
    pair_transition,
    pair_logits,
    single_project,
    single_attend,
    single_out,
    single_transition,
    single_down
);

#[test]
fn specialization_keeps_channels_fixed() {
    let src = specialize(include_str!("../shaders/pairformer/triangle_ab.wgsl"), 63);
    assert!(src.contains("L: u32 = 63u") && src.contains("CZ: u32 = 128u"));
    let s = specialize(include_str!("../shaders/pairformer/grid_bias.wgsl"), 63);
    assert!(s.contains("PAIRS: u32 = 3969u") && !s.contains("__"));
}

#[test]
fn triangle_specializes_both_directions() {
    let source = include_str!("../shaders/pairformer/triangle_contract.wgsl");
    for n in [4, 31, 32, 63, 64, 255, 1025, 2049, 4095] {
        let normal = directional(source, n, false);
        let flipped = directional(source, n, true);
        assert!(!normal.contains("__") && !flipped.contains("__"));
        assert_ne!(normal, flipped);
    }
}
