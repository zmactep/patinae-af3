//! Device setup, buffers, bind groups and compute dispatches shared by all stages.
use std::io;
use wgpu::{
    BindGroup, Buffer, BufferBinding, BufferUsages as Usage, ComputePipeline, Device, Queue,
};

// Keep byte offsets within the range of 32-bit storage binding lengths
// across native backends, even on adapters reporting larger allocations.
pub(crate) const MAX_BINDING_BYTES: u64 = u32::MAX as u64 & !255;

pub(crate) struct Gpu {
    pub(crate) device: Device,
    pub(crate) queue: Queue,
    pub(crate) name: String,
    pub(crate) backend: wgpu::Backend,
}

impl Gpu {
    pub(crate) fn new() -> io::Result<Self> {
        Self::open(wgpu::Features::empty())
    }
    #[cfg(test)]
    pub(crate) fn for_profiling() -> io::Result<Self> {
        Self::open(wgpu::Features::TIMESTAMP_QUERY)
    }
    fn open(required_features: wgpu::Features) -> io::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(io::Error::other)?;
        let info = adapter.get_info();
        if !adapter.features().contains(required_features) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "GPU timestamps unavailable. Normal inference remains supported.",
            ));
        }
        let limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_compute_workgroup_storage_size: limits
                .max_compute_workgroup_storage_size
                .min(32768),
            max_storage_buffer_binding_size: limits
                .max_storage_buffer_binding_size
                .min(MAX_BINDING_BYTES),
            max_buffer_size: limits.max_buffer_size.min(MAX_BINDING_BYTES),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features,
            required_limits,
            ..Default::default()
        }))
        .map_err(io::Error::other)?;
        Ok(Self {
            device,
            queue,
            name: info.name,
            backend: info.backend,
        })
    }
    /// Finish queued writes before reusing upload buffers.
    pub(crate) fn finish_upload(&self) {
        self.queue.submit([]);
        self.wait();
    }
    pub(crate) fn wait(&self) {
        self.wait_for(None);
    }
    pub(crate) fn wait_for(&self, submission_index: Option<wgpu::SubmissionIndex>) {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index,
                timeout: None,
            })
            .unwrap();
    }
}

pub(crate) fn buffer(d: &Device, name: &str, size: u64, usage: Usage, mapped: bool) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size,
        usage,
        mapped_at_creation: mapped,
    })
}

pub(crate) fn init(d: &Device, name: &str, bytes: &[u8], usage: Usage) -> Buffer {
    let b = buffer(d, name, bytes.len() as u64, usage, true);
    b.slice(..)
        .get_mapped_range_mut()
        .unwrap()
        .copy_from_slice(bytes);
    b.unmap();
    b
}

/// A compiled shader shared by all dispatches with the same specialization.
pub(crate) struct Kernel {
    #[cfg(test)]
    name: &'static str,
    pipeline: ComputePipeline,
}

impl Kernel {
    pub(crate) fn new(d: &Device, name: &'static str, source: &str) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            // Shared tiles and reductions are filled explicitly before their first read.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        Self {
            #[cfg(test)]
            name,
            pipeline,
        }
    }

    pub(crate) fn bind(&self, d: &Device, grid: [u32; 3], views: &[BufferBinding<'_>]) -> Dispatch {
        let entries = views
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::Buffer(b.clone()),
            })
            .collect::<Vec<_>>();
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Dispatch {
            #[cfg(test)]
            name: self.name,
            pipeline: self.pipeline.clone(),
            bindings,
            grid,
        }
    }
}

/// A ready-to-encode compute operation with fixed bindings and workgroup counts.
pub(crate) struct Dispatch {
    #[cfg(test)]
    pub(crate) name: &'static str,
    pipeline: ComputePipeline,
    bindings: BindGroup,
    grid: [u32; 3],
}

impl Dispatch {
    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        let [x, y, z] = self.grid;
        pass.dispatch_workgroups(x, y, z);
    }
}

// The WGSL kernels flatten consecutive workgroups with this same stride.
pub(crate) fn linear(groups: u32) -> [u32; 3] {
    [groups.min(32768), groups.div_ceil(32768), 1]
}
