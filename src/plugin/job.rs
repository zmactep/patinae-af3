//! Keep GPU work off the host poll loop. The temporary file lives until load completes.
use super::command::{Predict, object_name};
use crate::{
    model,
    task::{Event, Progress},
    weights,
};
use patinae_plugin::{prelude::*, tasks::TaskProgress};
use serde_json::Value;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
};
use tempfile::NamedTempFile;

pub enum Update {
    Running(Option<TaskProgress>),
    Done(String),
    Cancelled,
}

struct Output {
    file: NamedTempFile,
    summary: String,
}

enum Phase {
    Predicting {
        progress: Arc<Progress>,
        handle: Option<JoinHandle<io::Result<Output>>>,
    },
    Loading {
        output: Output,
        pending: Pending,
    },
}

enum Pending {
    Command(u64),
    Wait(u64),
}

pub struct Job {
    pub task: TaskId,
    name: String,
    phase: Phase,
}

fn weight_dir(dirs: &[PathBuf]) -> io::Result<PathBuf> {
    env::var_os("PATINAE_AF3_HOME")
        .map(|dir| PathBuf::from(dir).join("weights"))
        .or_else(|| {
            dirs.iter()
                .map(|dir| dir.join("af3/weights"))
                .find(|dir| weights::Store::present(dir))
        })
        .or_else(|| option_env!("PATINAE_AF3_BUILD_HOME").map(|dir| PathBuf::from(dir).join("weights")))
        .map(std::path::absolute)
        .transpose()?
        .ok_or_else(|| io::Error::other(
            "Provide af3-int5.tar.gz under af3/weights or set PATINAE_AF3_HOME to the af3 directory."
        ))
}

fn unique(base: &str, objects: &[String], selections: &[String]) -> String {
    let taken = |n: &str| {
        objects
            .iter()
            .chain(selections)
            .any(|s| n.eq_ignore_ascii_case(s))
    };
    if !taken(base) {
        return base.to_string();
    }
    (2..)
        .map(|i| format!("{base}_{i}"))
        .find(|n| !taken(n))
        .unwrap()
}

fn progress(phase: &str, message: String, counts: Option<(u32, u32)>) -> TaskProgress {
    TaskProgress {
        phase: phase.into(),
        message,
        completed: counts.map(|(step, _)| u64::from(step)),
        total: counts.map(|(_, steps)| u64::from(steps)),
    }
}

fn task_progress(event: Event) -> TaskProgress {
    match event {
        Event::Msa { chain, stage } => progress("MSA", format!("MSA · {chain} · {stage}"), None),
        Event::Weights => progress("Weights", "Loading AF3 weights".into(), None),
        Event::Device { name } => progress("Device", name, None),
        Event::Trunk { pass } => progress("Trunk", format!("Trunk · pass {pass}"), None),
        Event::Pairformer { pass } => {
            progress("Pairformer", format!("Pairformer · pass {pass}"), None)
        }
        Event::Diffusion { step, steps } => progress(
            "Diffusion",
            format!("Diffusion · {step} / {steps}"),
            Some((step, steps)),
        ),
        Event::Confidence => progress("Confidence", "Confidence".into(), None),
    }
}

impl Job {
    pub fn start(task: TaskId, payload: &Value, dirs: &[PathBuf]) -> io::Result<Self> {
        let directory = weight_dir(dirs)?;
        let Predict { name, request } = serde_json::from_value(payload.clone())?;
        object_name(&name).map_err(io::Error::other)?;
        let progress = Arc::new(Progress::default());
        let control = Arc::clone(&progress);
        let handle = thread::Builder::new()
            .name("af3-prediction".into())
            .spawn(move || {
                let prediction = model::predict(&directory, request, &control)?;
                control.check()?;
                let mut file = tempfile::Builder::new()
                    .prefix("patinae-af3-")
                    .suffix(".af3mol")
                    .tempfile()?;
                {
                    let mut writer = BufWriter::new(&mut file);
                    serde_json::to_writer(&mut writer, &prediction)?;
                    writer.flush()?;
                }
                Ok(Output {
                    file,
                    summary: format!(
                        "mean pLDDT {:.1} · pTM {:.3}",
                        prediction.plddt, prediction.ptm
                    ),
                })
            })?;
        Ok(Self {
            task,
            name,
            phase: Phase::Predicting {
                progress,
                handle: Some(handle),
            },
        })
    }

    pub fn poll(&mut self, ctx: &mut PollContext<'_>, id: u64) -> Result<Update, String> {
        let cancelled = ctx.task_cancellations.contains(&self.task);
        let (output, pending) = match &mut self.phase {
            Phase::Predicting {
                progress: control,
                handle,
            } => {
                if cancelled && control.cancel() {
                    return Ok(Update::Running(Some(progress(
                        "cancel",
                        "Cancelling prediction…".into(),
                        None,
                    ))));
                }
                let Some(handle) = handle.take_if(|thread| thread.is_finished()) else {
                    let latest = control.take().filter(|_| !control.cancelled());
                    return Ok(Update::Running(latest.map(task_progress)));
                };
                let result = handle.join();
                if control.cancelled() {
                    return Ok(Update::Cancelled);
                }
                let output = result
                    .map_err(|_| "AF3 prediction thread panicked")?
                    .map_err(|error| error.to_string())?;
                let file = output.file.path();
                self.name = unique(
                    &self.name,
                    &ctx.poll_shared.object_names,
                    &ctx.poll_shared.selection_names,
                );
                let path = file.to_str().ok_or("Non-UTF8 temporary path")?;
                if path.contains(['\n', '\r', ';']) {
                    return Err("Unsupported temporary path".into());
                }
                let cmd = format!(
                    "load {}, {}",
                    serde_json::to_string(path).map_err(|e| e.to_string())?,
                    self.name
                );
                ctx.execute_task_command(id, self.task, &cmd, true);
                self.phase = Phase::Loading {
                    output,
                    pending: Pending::Command(id),
                };
                return Ok(Update::Running(Some(progress(
                    "load",
                    format!("Loading {}", self.name),
                    None,
                ))));
            }
            Phase::Loading { output, pending } => (output, pending),
        };
        if cancelled {
            if let Pending::Wait(query) = pending {
                ctx.forget_task_wait(*query);
            }
            return Ok(Update::Cancelled);
        }
        match pending {
            Pending::Command(query) => match ctx.task_result(*query) {
                None => return Ok(Update::Running(None)),
                Some(TaskQueryResult::Command(Ok(reply))) => {
                    reply.result.clone()?;
                    if let Some(child) = reply.task_ids.first() {
                        ctx.wait_task(id, *child, Some(self.task), None);
                        *pending = Pending::Wait(id);
                        return Ok(Update::Running(None));
                    }
                }
                Some(TaskQueryResult::Command(Err(error))) => return Err(error.message.clone()),
                _ => return Err("Cannot submit structure to Patinae".into()),
            },
            Pending::Wait(query) => match ctx.task_result(*query) {
                None => return Ok(Update::Running(None)),
                Some(TaskQueryResult::Wait(Ok(reply))) if reply.state == TaskState::Succeeded => {}
                Some(TaskQueryResult::Wait(Err(error))) => return Err(error.message.clone()),
                _ => return Err("Patinae failed to load the predicted PDB".into()),
            },
        }
        if !ctx.poll_shared.object_names.contains(&self.name) {
            return Err(format!("Object {} was not loaded", self.name));
        }
        Ok(Update::Done(format!("{} · {}", self.name, output.summary)))
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // The plugin library must outlive the thread.
        if let Phase::Predicting { progress, handle } = &mut self.phase {
            progress.cancel();
            if let Some(handle) = handle.take() {
                let _ = handle.join();
            }
        }
    }
}

#[test]
fn avoid_existing_objects_and_selections() {
    assert_eq!(
        unique("fold", &["FOLD".into()], &["fold_2".into()]),
        "fold_3"
    );
}

#[test]
fn dropping_job_cancels_and_joins_background_work() {
    let progress = Arc::new(Progress::default());
    let control = Arc::clone(&progress);
    let handle = thread::spawn(move || {
        let start = std::time::Instant::now();
        while !control.cancelled() && start.elapsed().as_secs() < 2 {
            thread::yield_now();
        }
        Err(io::Error::other("stopped"))
    });
    let job = Job {
        task: TaskId::new(0, 1),
        name: "test".into(),
        phase: Phase::Predicting {
            progress: Arc::clone(&progress),
            handle: Some(handle),
        },
    };
    drop(job);
    assert!(progress.cancelled());
    assert_eq!(Arc::strong_count(&progress), 1);
}
