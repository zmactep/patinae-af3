//! Execute the trunk stack while keeping its pair and single tracks on the GPU.
#[cfg(test)]
mod benchmark;
mod kernels;
mod layout;
#[cfg(test)]
mod profile;
mod tuning;
mod workspace;

use crate::{
    gpu::{Dispatch, Gpu},
    task::Progress,
    weights,
};
use std::io;
#[cfg(test)]
use std::path::Path;

pub(crate) use kernels::Kernels;
pub(crate) use layout::{check_tokens, pair_split, token_capacity};
pub(crate) use tuning::AttentionShape;
pub(crate) use workspace::Workspace;

pub(crate) const LAYERS: usize = 48;

pub(crate) struct Pairformer<'a> {
    gpu: &'a Gpu,
    pub(crate) state: Workspace,
    layers: Vec<Vec<Dispatch>>,
}
impl<'a> Pairformer<'a> {
    /// Reuse a shape selected by `AttentionShape::tune` for this device and length.
    #[cfg(test)]
    fn with_attention(gpu: &'a Gpu, dir: &Path, n: u32, shape: AttentionShape) -> io::Result<Self> {
        let kernels = Kernels::new(gpu, n, shape);
        Self::with_state(
            gpu,
            &weights::Store::pairformer(dir)?,
            &kernels,
            Workspace::new(&gpu.device, n, None),
            &Progress::default(),
        )
    }
    pub(crate) fn with_state(
        gpu: &'a Gpu,
        store: &weights::Store,
        kernels: &Kernels,
        state: Workspace,
        progress: &Progress,
    ) -> io::Result<Self> {
        use weights::Part::*;
        let w = weights::load(gpu, store, progress)?;
        let layers = w
            .iter()
            .map(|b| {
                state.bind(
                    &gpu.device,
                    kernels,
                    &kernels.attention,
                    [Out, In, Grid1, Grid2, Pair].map(|p| p.view(b)),
                    Some([Logits, Single, Transition].map(|p| p.view(b))),
                )
            })
            .collect();
        Ok(Self { gpu, state, layers })
    }
    #[cfg(test)]
    fn weights_bytes(&self) -> u64 {
        weights::BLOCK_BYTES * self.layers.len() as u64
    }
    #[cfg(test)]
    fn workspace_bytes(&self) -> u64 {
        self.state.bytes()
    }
    #[cfg(test)]
    fn dispatch_count(&self) -> usize {
        self.layers.iter().map(Vec::len).sum()
    }

    fn batch_size(&self) -> usize {
        if self.state.n > 256 { 1 } else { 4 }
    }
    fn submit(&self, batch: &[Vec<Dispatch>]) -> wgpu::SubmissionIndex {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for call in batch.iter().flatten() {
                call.encode(&mut pass);
            }
        }
        self.gpu.queue.submit([enc.finish()])
    }

    pub(crate) fn run(&self, progress: &Progress) -> io::Result<()> {
        // Keep the GPU fed without queuing a whole pass after a cancellation.
        let mut previous = None;
        for batch in self.layers.chunks(self.batch_size()) {
            if progress.cancelled() {
                break;
            }
            if let Some(index) = previous.replace(self.submit(batch)) {
                self.gpu.wait_for(Some(index));
            }
        }
        self.gpu.wait();
        progress.check()
    }

    #[cfg(test)]
    fn enqueue(&self, layers: std::ops::Range<usize>) {
        for batch in self.layers[layers].chunks(self.batch_size()) {
            self.submit(batch);
        }
    }
}
