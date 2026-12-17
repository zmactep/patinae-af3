//! AF3 shapes, pipelines and execution on the same device as the trunk.
use crate::{
    gpu::{Dispatch, Gpu, Kernel, buffer, init},
    pairformer::{AttentionShape, Kernels, pair_split},
    weights::Parameters,
};
use std::{cell::RefCell, collections::HashMap, num::NonZeroU64};
use wgpu::{Buffer, BufferBinding, BufferUsages as Usage};

pub(super) struct Model<'a> {
    pub gpu: &'a Gpu,
    pub weights: Parameters,
    pub n: u32,
    pub depth: u32,
    pub q: u32,
    pub k: u32,
    pub sequential_attention: [Kernel; 2],
    pub pair_kernels: Kernels,
    kernels: RefCell<HashMap<&'static str, Kernel>>,
}

pub(super) use crate::gpu::linear;

pub(super) fn window(b: &Buffer, start: u32, count: u32) -> BufferBinding<'_> {
    BufferBinding {
        buffer: b,
        offset: u64::from(start) * 4,
        size: NonZeroU64::new(u64::from(count) * 4),
    }
}

pub(super) type Plan = Vec<Dispatch>;

// Shader paths mirror the stage names used at the call site.
macro_rules! model_shader {
    ($stage:ident $(:: $shader:ident)?) => {
        include_str!(concat!(
            "../shaders/model/", stringify!($stage), $("/", stringify!($shader),)? ".wgsl"
        ))
    };
}

// Keep the original stage_operation labels for the pipeline cache and profiler.
macro_rules! op {
    ($model:expr, $plan:expr, $([$($shared:tt)+])? $stage:ident $(:: $shader:ident)?,
     $dims:expr, $($buf:expr),+ $(,)?) => {{
        let name = concat!(stringify!($stage), $("_", stringify!($shader),)?);
        let source = concat!(
            $(model_shader!($($shared)+),)?
            model_shader!($stage $(:: $shader)?)
        );
        $plan.push($model.call(
            name, source, $dims,
            &[$(($buf).as_entire_buffer_binding()),+],
        ))
    }};
}

impl<'a> Model<'a> {
    pub fn new(gpu: &'a Gpu, weights: Parameters, n: u32, atoms: u32, depth: u32) -> Self {
        Self {
            gpu,
            weights,
            n,
            depth,
            q: atoms.next_multiple_of(32),
            k: atoms.min(128),
            sequential_attention: AttentionShape::default().kernels(gpu, n, 1),
            pair_kernels: Kernels::new(gpu, n, Default::default()),
            kernels: RefCell::default(),
        }
    }
    pub fn call(
        &self,
        name: &'static str,
        src: &str,
        grid: [u32; 3],
        args: &[BufferBinding<'_>],
    ) -> Dispatch {
        let d = &self.gpu.device;
        self.kernels
            .borrow_mut()
            .entry(name)
            .or_insert_with(|| {
                let source = src
                    .replace("__DEPTH__", &self.depth.to_string())
                    .replace("__N__", &self.n.to_string())
                    .replace(
                        "__PAIR_SPLIT__",
                        &(pair_split(self.n) * self.n * 128).to_string(),
                    )
                    .replace("__Q__", &self.q.to_string())
                    .replace("__K__", &self.k.to_string())
                    .replace("__KR__", &(self.q / 32 * self.k).to_string());
                Kernel::new(d, name, &source)
            })
            .bind(d, grid, args)
    }

    pub fn run(&self, plan: &Plan) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in plan {
                op.encode(&mut pass)
            }
        }
        self.gpu.queue.submit([enc.finish()]);
    }
    pub fn alloc(&self, count: u32) -> Buffer {
        buffer(
            &self.gpu.device,
            "AF3 activation",
            u64::from(count) * 4,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            false,
        )
    }
    pub fn upload<T: bytemuck::Pod>(&self, x: &[T]) -> Buffer {
        init(
            &self.gpu.device,
            "AF3 input",
            bytemuck::cast_slice(x),
            Usage::STORAGE,
        )
    }
    pub fn params(&self, x: &[u32]) -> Buffer {
        init(
            &self.gpu.device,
            "AF3 params",
            bytemuck::cast_slice(x),
            Usage::UNIFORM,
        )
    }
    pub fn weight(&self, name: &str, index: usize) -> Buffer {
        self.upload(&self.weights.pack(name, index))
    }
    pub fn write(&self, b: &Buffer, x: &[f32]) {
        self.gpu.queue.write_buffer(b, 0, bytemuck::cast_slice(x))
    }
    pub fn read(&self, b: &Buffer) -> Vec<f32> {
        readback(self.gpu, b)
    }
}

pub(super) fn readback(gpu: &Gpu, b: &Buffer) -> Vec<f32> {
    let d = &gpu.device;
    let staging = buffer(
        d,
        "AF3 readback",
        b.size(),
        Usage::COPY_DST | Usage::MAP_READ,
        false,
    );
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(b, 0, &staging, 0, b.size());
    gpu.queue.submit([enc.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.wait();
    let out = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    staging.unmap();
    out
}
