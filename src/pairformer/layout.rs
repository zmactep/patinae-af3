//! Map the pair track to pages that fit device storage and dispatch limits.
use crate::gpu::MAX_BINDING_BYTES;
#[cfg(test)]
use crate::gpu::linear;
use std::io;

pub(super) const PAIR_BYTES: u64 = 128 * 4;

// Row pages for the pair track, channel planes for triangle contractions.
// Using four planes for longer sequences also cuts the two temporary AB
// matrices to one quarter each. Keep the low-dispatch path for small inputs.
pub(super) fn pages(n: u32) -> u32 {
    if n > 256 { 4 } else { 1 }
}

// The two pair buffers split on a page boundary. Each also bounds the
// size of one grouped scratch allocation shared with the 64-channel path.
fn buffer_rows(n: u32, pages_per_buffer: u32) -> u32 {
    (pages_per_buffer * n.div_ceil(pages(n))).min(n)
}

pub(crate) fn pair_split(n: u32) -> u32 {
    buffer_rows(n, 2)
}

// Full inference binds two adjacent pages together. The standalone
// Pairformer benchmark binds each page separately.
pub(crate) fn token_capacity(limits: &wgpu::Limits, pages_per_buffer: u32) -> u32 {
    let bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size)
        .min(MAX_BINDING_BYTES);
    // Single attention holds a query, one score per key and a reduction.
    let scores = (limits.max_compute_workgroup_storage_size / 4).saturating_sub(24 + 64) & !3;
    let buffers = 4 / pages_per_buffer;
    let mut n = (u64::from(buffers) * (bytes / PAIR_BYTES)).isqrt() as u32;
    n = n
        .min(scores)
        .min(limits.max_compute_workgroups_per_dimension / 16);
    // Round up each page independently, as in Workspace::new.
    while u64::from(buffer_rows(n, pages_per_buffer)) * u64::from(n) * PAIR_BYTES > bytes {
        n -= 1;
    }
    n
}

pub(crate) fn check_tokens(limits: &wgpu::Limits, n: u32, pages_per_buffer: u32) -> io::Result<()> {
    let max = token_capacity(limits, pages_per_buffer);
    if !(4..=max).contains(&n) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Requested {n} tokens. This GPU supports 4–{max} tokens with the current FP32 layout."
            ),
        ));
    }
    Ok(())
}

pub(super) fn bands(n: u32, count: u32) -> impl Iterator<Item = (u32, u32)> {
    let height = n.div_ceil(count);
    (0..n)
        .step_by(height as usize)
        .map(move |start| (start, height.min(n - start)))
}

#[test]
fn page_limits_and_coverage() {
    let limits = wgpu::Limits {
        max_buffer_size: MAX_BINDING_BYTES,
        max_storage_buffer_binding_size: MAX_BINDING_BYTES,
        max_compute_workgroup_storage_size: 32768,
        ..Default::default()
    };
    for n in 4..=token_capacity(&limits, 2) {
        let num = pages(n);
        let mut end = 0;
        let capacity = u64::from(n.div_ceil(num) * n) * 512;
        assert!(capacity <= limits.max_storage_buffer_binding_size);
        assert!(capacity >= u64::from(n * n) * 16 * 4);
        assert!(capacity >= u64::from(n * n) * 512 / u64::from(num));
        // Two long slots must cover a full 64-channel template activation.
        let slab = if num == 1 { capacity } else { 2 * capacity };
        assert!(slab >= u64::from(n * n) * 64 * 4);
        assert_eq!(slab, u64::from(pair_split(n) * n) * PAIR_BYTES);
        assert!(slab <= limits.max_storage_buffer_binding_size);
        assert_eq!(
            capacity % u64::from(limits.min_storage_buffer_offset_alignment),
            0
        );
        for (start, height) in bands(n, num) {
            assert_eq!(start, end);
            let groups = (n * height).div_ceil(8);
            let [x, y, _] = linear(groups);
            assert!(x.max(y) <= limits.max_compute_workgroups_per_dimension);
            assert!(x * y >= groups);
            assert!(start + height <= pair_split(n) || start >= pair_split(n));
            end += height;
        }
        assert_eq!(end, n);
        assert_eq!(bands(n, num).count(), num as usize);
        assert_eq!(bands(n, num.max(2)).map(|(_, h)| h).sum::<u32>(), n);
    }
}

#[test]
fn capacity_tracks_the_device_and_page_padding() {
    let mut limits = wgpu::Limits {
        max_buffer_size: MAX_BINDING_BYTES,
        max_compute_workgroup_storage_size: 32768,
        ..Default::default()
    };
    assert_eq!(token_capacity(&limits, 1), 1024);
    for (mib, expected) in [
        (128, 724),
        (256, 1024),
        (512, 1448),
        (1024, 2048),
        (4096, 4095),
    ] {
        limits.max_storage_buffer_binding_size = mib << 20;
        assert_eq!(token_capacity(&limits, 2), expected);
        assert!(check_tokens(&limits, expected, 2).is_ok());
        assert!(check_tokens(&limits, expected + 1, 2).is_err());
    }
    limits.max_buffer_size = 512 << 20;
    assert_eq!(token_capacity(&limits, 2), 1448);
    // An odd length can fit as two exact halves but require extra page padding.
    limits.max_buffer_size = 1025 * 1025 * 256;
    assert_eq!(token_capacity(&limits, 2), 1024);
    limits.max_buffer_size = MAX_BINDING_BYTES;
    limits.max_compute_workgroup_storage_size = 16384;
    assert_eq!(token_capacity(&limits, 2), 4008);
    assert!(check_tokens(&limits, u32::MAX, 2).is_err());
}
