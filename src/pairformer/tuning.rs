//! Optional calibration of the two grid attention kernels. No timestamps required.
use super::kernels::directional;
#[cfg(test)]
use crate::gpu::{Dispatch, buffer, init};
use crate::gpu::{Gpu, Kernel};
use serde::Serialize;
#[cfg(test)]
use serde_json::{Value, json};
#[cfg(test)]
use std::{io, time::Instant};
#[cfg(test)]
use wgpu::BufferUsages as Usage;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AttentionShape {
    lanes: u32,
    keys: u32,
}

const SHAPES: [AttentionShape; 5] = [
    AttentionShape {
        lanes: 64,
        keys: 32,
    },
    AttentionShape {
        lanes: 128,
        keys: 32,
    },
    AttentionShape {
        lanes: 64,
        keys: 16,
    },
    AttentionShape {
        lanes: 32,
        keys: 16,
    },
    AttentionShape {
        lanes: 256,
        keys: 32,
    },
];

impl Default for AttentionShape {
    fn default() -> Self {
        SHAPES[0]
    }
}

impl AttentionShape {
    fn source(self, n: u32, flip: bool, key_step: u32) -> String {
        directional(
            include_str!("../shaders/pairformer/grid_attend.wgsl"),
            n,
            flip,
        )
        .replace("__LANES__", &self.lanes.to_string())
        .replace("__KEY_STEP__", &key_step.to_string())
        .replace("__KEYS__", &self.keys.to_string())
    }

    pub(crate) fn kernels(self, gpu: &Gpu, n: u32, key_step: u32) -> [Kernel; 2] {
        [false, true].map(|flip| {
            let name = if flip { "grid_attend_t" } else { "grid_attend" };
            Kernel::new(&gpu.device, name, &self.source(n, flip, key_step))
        })
    }

    pub(super) fn grid(self, n: u32, height: u32) -> [u32; 3] {
        [n.div_ceil(self.lanes), height, 4]
    }

    /// Calibrate once before allocating a stack. Reuse the result for this GPU
    /// and token count. The returned report includes compilation and validation time.
    #[cfg(test)]
    pub fn tune(gpu: &Gpu, n: u32) -> io::Result<(Self, Value)> {
        let start = Instant::now();
        let d = &gpu.device;
        // Bound each Q/K/V buffer to 8 MiB and exercise nonzero mask offsets.
        let height = (16384 / n).min(n.div_ceil(4));
        let count = (n * height * 128) as usize;
        let size = count as u64 * 4;
        let mut seed = 12345u32;
        let mut data = |len| {
            let values: Vec<f32> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 8388608.0 - 1.0
                })
                .collect();
            init(
                d,
                "calibration",
                bytemuck::cast_slice(&values),
                Usage::STORAGE,
            )
        };
        let [q, k, v, bias] = [count, count, count, (4 * n * n) as usize].map(&mut data);
        let mask: Vec<f32> = (0..n * n)
            .map(|i| f32::from(i / n != n - 1 && i % n != n - 1 && i % 13 != 1))
            .collect();
        let mask = init(d, "mask", bytemuck::cast_slice(&mask), Usage::STORAGE);
        let params = init(
            d,
            "chunk",
            bytemuck::cast_slice(&[n - height, height, 0, 0]),
            Usage::UNIFORM,
        );
        let out = buffer(
            d,
            "output",
            size,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            false,
        );
        let views =
            [&q, &k, &v, &bias, &mask, &out, &params].map(wgpu::Buffer::as_entire_buffer_binding);
        let calls = SHAPES.map(|shape| {
            shape
                .kernels(gpu, n, 8)
                .map(|kernel| kernel.bind(d, shape.grid(n, height), &views))
        });

        let valid = validate(gpu, &calls, &out)?;
        let samples = measure(gpu, &calls, &valid);
        let chosen = SHAPES[choose(&samples, &valid)];
        let candidates: Vec<_> = (0..SHAPES.len()).map(|i| json!({
            "shape": SHAPES[i], "bitExact": valid[i], "samplesMs": valid[i].then_some(samples[i])
        })).collect();
        Ok((
            chosen,
            json!({"selected":chosen,"rows":height,"candidates":candidates,
            "elapsedMs":start.elapsed().as_secs_f64()*1000.0}),
        ))
    }
}

#[cfg(test)]
type Trials = [[Dispatch; 2]; SHAPES.len()];
#[cfg(test)]
fn validate(gpu: &Gpu, calls: &Trials, out: &wgpu::Buffer) -> io::Result<[bool; SHAPES.len()]> {
    let d = &gpu.device;
    let size = out.size();
    let read = buffer(
        d,
        "validation",
        size,
        Usage::MAP_READ | Usage::COPY_DST,
        false,
    );
    // Warm both orientations. Poison unwritten lanes before every check.
    let sentinel = vec![f32::NAN; size as usize / 4];
    let mut reference = [Vec::new(), Vec::new()];
    let mut valid = [true; SHAPES.len()];
    for (i, pair) in calls.iter().enumerate() {
        for (call, expected) in pair.iter().zip(&mut reference) {
            gpu.queue
                .write_buffer(out, 0, bytemuck::cast_slice(&sentinel));
            let mut enc = d.create_command_encoder(&Default::default());
            call.encode(&mut enc.begin_compute_pass(&Default::default()));
            enc.copy_buffer_to_buffer(out, 0, &read, 0, size);
            gpu.queue.submit([enc.finish()]);
            let slice = read.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
            gpu.wait();
            {
                let bytes = slice.get_mapped_range().unwrap();
                if i == 0 {
                    if !bytemuck::cast_slice::<u8, f32>(&bytes)
                        .iter()
                        .all(|v| v.is_finite())
                    {
                        return Err(io::Error::other("invalid baseline attention output"));
                    }
                    expected.extend_from_slice(&bytes);
                } else {
                    valid[i] &= bytes[..] == expected[..];
                }
            }
            read.unmap();
        }
    }
    Ok(valid)
}

#[cfg(test)]
const ROUNDS: usize = 5;
#[cfg(test)]
fn measure(
    gpu: &Gpu,
    calls: &Trials,
    valid: &[bool; SHAPES.len()],
) -> [[f64; ROUNDS]; SHAPES.len()] {
    // Rotate the starting point to spread clock and scheduling drift.
    let mut rounds = [[0.0; SHAPES.len()]; ROUNDS];
    for (round, results) in rounds.iter_mut().enumerate() {
        for (i, pair) in calls
            .iter()
            .enumerate()
            .cycle()
            .skip(round)
            .take(calls.len())
        {
            if !valid[i] {
                continue;
            }
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for call in pair {
                    call.encode(&mut pass);
                }
            }
            let batch = enc.finish();
            let t = Instant::now();
            gpu.queue.submit([batch]);
            gpu.wait();
            results[i] = t.elapsed().as_secs_f64() * 1000.0;
        }
    }
    std::array::from_fn(|i| rounds.map(|results| results[i]))
}

#[cfg(test)]
fn choose(samples: &[[f64; ROUNDS]], valid: &[bool]) -> usize {
    let median = |mut v: [f64; ROUNDS]| {
        v.sort_by(f64::total_cmp);
        v[ROUNDS / 2]
    };
    let mut best = 0;
    // Only switch if the median improves by more than 5% and the candidate
    // beats the baseline in at least four of the five paired measurements.
    let mut threshold = median(samples[0]) * 0.95;
    for (i, &times) in samples.iter().enumerate().skip(1) {
        let wins = times.iter().zip(&samples[0]).filter(|(a, b)| a < b).count();
        let time = median(times);
        if valid[i] && wins >= 4 && time < threshold {
            threshold = time;
            best = i;
        }
    }
    best
}

#[test]
fn candidates_fit_default_limits_and_cover_partial_groups() {
    let limits = wgpu::Limits::default();
    for shape in SHAPES {
        assert!(shape.lanes <= limits.max_compute_workgroup_size_x);
        assert!(shape.lanes <= limits.max_compute_invocations_per_workgroup);
        assert!(2 * shape.keys * 8 * 16 <= limits.max_compute_workgroup_storage_size);
        assert!(shape.keys.is_multiple_of(8));
        for n in [4, 31, 32, 63, 64, 255, 257, 512, 513, 1025, 2049, 4095] {
            let normal = shape.source(n, false, 8);
            let flipped = shape.source(n, true, 8);
            assert!(!normal.contains("__") && !flipped.contains("__"));
            assert_ne!(normal, flipped);
            assert!(normal.contains(&format!("LANES: u32 = {}u", shape.lanes)));
            assert!(normal.contains(&format!("KEYS: u32 = {}u", shape.keys)));
            let [x, y, z] = shape.grid(n, n.div_ceil(4));
            assert_eq!((y, z), (n.div_ceil(4), 4));
            assert!((x - 1) * shape.lanes < n && x * shape.lanes >= n);
        }
    }
}

#[test]
fn selection_rejects_mismatches_noise_and_small_gains() {
    let mut times = [
        [100.; ROUNDS],
        [50.; ROUNDS],
        [80., 80., 80., 120., 120.],
        [96.; ROUNDS],
    ];
    let valid = [true, false, true, true];
    assert_eq!(choose(&times, &valid), 0);
    times[2][3] = 81.;
    assert_eq!(choose(&times, &valid), 2);
    times[3] = [70.; ROUNDS];
    assert_eq!(choose(&times, &valid), 3);
}
