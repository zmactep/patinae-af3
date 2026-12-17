//! Optional pass timestamps. The normal runner never requires this feature.
use super::Pairformer;
use crate::gpu::buffer;
use serde_json::{Value, json};
use std::io;
use wgpu::BufferUsages as Usage;
use wgpu::{ComputePassDescriptor, ComputePassTimestampWrites, QuerySetDescriptor, QueryType};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GPU timestamp interval")
}
fn duration_ns(start: u64, end: u64, period: f64) -> io::Result<f64> {
    // Subtract before converting. Absolute tick counts need not fit in f64.
    if start == 0 || end == u64::MAX || !period.is_finite() || period <= 0.0 {
        return Err(invalid());
    }
    Ok(end.checked_sub(start).ok_or_else(invalid)? as f64 * period)
}

impl Pairformer<'_> {
    /// Record either normal batches or a separate compute pass per dispatch.
    /// Both schedules share the same pipeline, grid, bindings and dispatch order.
    pub fn profile(&self, split: bool) -> io::Result<Value> {
        let d = &self.gpu.device;
        if !d.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "profiling requires a timestamp-enabled device",
            ));
        }
        let batch_size = self.batch_size();
        let layers = &self.layers;
        let batches = layers.len() / batch_size;
        assert_eq!(batches * batch_size, layers.len());
        let order: Vec<_> = if split {
            layers[0].iter().map(|op| op.name).collect()
        } else {
            vec!["batch"]
        };
        let count = if split {
            2 * batch_size * order.len()
        } else {
            2
        };
        // Keep every sample until all the measured work has completed.
        let total = (count * batches) as u32;
        let capacity = wgpu::QUERY_SET_MAX_QUERIES;
        let queries: Vec<_> = (0..total.div_ceil(capacity))
            .map(|i| {
                d.create_query_set(&QuerySetDescriptor {
                    label: Some("pass timestamps"),
                    ty: QueryType::Timestamp,
                    count: (total - i * capacity).min(capacity),
                })
            })
            .collect();
        let bytes = u64::from(total) * 8;
        let resolved = buffer(
            d,
            "resolve",
            bytes,
            Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            false,
        );
        let read = buffer(
            d,
            "timestamps",
            bytes,
            Usage::MAP_READ | Usage::COPY_DST,
            false,
        );
        // No CPU wait or tensor readback between blocks.
        for (i, batch) in layers.chunks_exact(batch_size).enumerate() {
            let mut enc = d.create_command_encoder(&Default::default());
            let desc = |j: u32| {
                let idx = (i * count) as u32 + j * 2;
                let slot = idx % capacity;
                ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(ComputePassTimestampWrites {
                        query_set: &queries[(idx / capacity) as usize],
                        beginning_of_pass_write_index: Some(slot),
                        end_of_pass_write_index: Some(slot + 1),
                    }),
                }
            };
            if split {
                for (j, op) in batch.iter().flatten().enumerate() {
                    let mut pass = enc.begin_compute_pass(&desc(j as u32));
                    op.encode(&mut pass);
                }
            } else {
                let mut pass = enc.begin_compute_pass(&desc(0));
                for op in batch.iter().flatten() {
                    op.encode(&mut pass);
                }
            }
            self.gpu.queue.submit([enc.finish()]);
        }
        // Resolve only after completion. Resolving earlier gave a zero
        // final pair on the test device even with distinct query slots.
        self.gpu.wait();
        let mut enc = d.create_command_encoder(&Default::default());
        for (i, q) in queries.iter().enumerate() {
            enc.resolve_query_set(
                q,
                0..q.count(),
                &resolved,
                i as u64 * u64::from(capacity) * 8,
            );
        }
        enc.copy_buffer_to_buffer(&resolved, 0, &read, 0, bytes);
        self.gpu.queue.submit([enc.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.gpu.wait();
        rx.recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let data = slice.get_mapped_range().map_err(io::Error::other)?;
        let ticks = bytemuck::cast_slice::<u8, u64>(&data);
        let period = f64::from(self.gpu.queue.get_timestamp_period());
        let span = duration_ns(
            *ticks.iter().min().ok_or_else(invalid)?,
            *ticks.iter().max().ok_or_else(invalid)?,
            period,
        )?;
        let mut sum = 0.0;
        let mut ns = Vec::new();
        for row in ticks.chunks_exact(2 * order.len()) {
            let mut times = Vec::with_capacity(order.len());
            for &[start, end] in row.as_chunks::<2>().0 {
                let elapsed = duration_ns(start, end, period)?;
                sum += elapsed;
                times.push(elapsed);
            }
            ns.push(times);
        }
        drop(data);
        read.unmap();
        if sum <= 0.0 || span <= 0.0 {
            return Err(invalid());
        }
        Ok(
            json!({"order":order,"ns":ns,"periodNs":period,"sumMs":sum/1e6,"spanMs":span/1e6,
                  "dispatches":self.dispatch_count(),"layersPerBatch":batch_size}),
        )
    }
}

#[test]
fn timestamps_subtract_ticks_before_scaling() {
    let base = (1u64 << 59) + 7;
    assert_eq!(duration_ns(base, base + 3, 0.5).unwrap(), 1.5);
    assert_eq!(duration_ns(base, base, 1.).unwrap(), 0.);
    assert!(duration_ns(base, base - 1, 1.).is_err());
    assert!(duration_ns(0, 0, 1.).is_err());
    assert!(duration_ns(base, u64::MAX, 1.).is_err());
}
