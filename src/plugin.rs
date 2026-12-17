//! Patinae desktop entry point. The handler polls one background prediction at a time.
mod command;
mod job;
mod panel;
mod structure;

use command::Af3;
use job::{Job, Update};
use patinae_plugin::{
    patinae_plugin,
    prelude::*,
    tasks::{TaskEffects, TaskEvent, TaskOutcome},
};
use std::sync::{Arc, Mutex};

patinae_plugin! {
    name: "af3",
    description: "Run AlphaFold 3 locally with your own INT5 weights",
    commands: [Af3],
    background_registration: true,
    register: |reg| {
        let handler=Handler::default();
        reg.register_format_handler(structure::format());
        reg.register_panel(panel::Panel::new(handler.status.clone()));
        reg.set_message_handler(handler);
    },
}

#[derive(Clone, Default)]
struct Status(Arc<Mutex<(bool, String)>>);

impl Status {
    fn current(&self) -> (bool, String) {
        let (active, message) = self.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (
            active,
            if message.is_empty() {
                "Ready".into()
            } else {
                message
            },
        )
    }

    fn set(&self, ctx: &mut PollContext<'_>, active: bool, message: String) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = (active, message);
        ctx.request_panel_update();
    }
}

#[derive(Default)]
struct Handler {
    status: Status,
    job: Option<Job>,
    next_id: u64,
}

impl Handler {
    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn finish(&mut self, ctx: &mut PollContext<'_>, task: TaskId, outcome: TaskOutcome) {
        if let TaskOutcomeStatus::Failure { error } = &outcome.status {
            ctx.bus.print_error(format!("AF3: {}", error.message));
            if self.job.is_none() {
                self.status.set(ctx, false, error.message.clone());
            }
        }
        ctx.report_task_event(self.id(), task, TaskEvent::Finished(outcome));
    }

    fn advance(&mut self, ctx: &mut PollContext<'_>) {
        let Some(mut job) = self.job.take() else {
            return;
        };
        let task = job.task;
        let id = self.id();
        let outcome = match job.poll(ctx, id) {
            Ok(Update::Running(progress)) => {
                if let Some(p) = progress {
                    self.status.set(ctx, true, p.message.clone());
                    ctx.report_task_event(id, task, TaskEvent::Progress(p));
                }
                self.job = Some(job);
                return;
            }
            Ok(Update::Done(message)) => {
                ctx.bus.print_info(format!("AF3: {message}"));
                self.status.set(ctx, false, message);
                TaskOutcome::success(None, TaskEffects::Applied)
            }
            Ok(Update::Cancelled) => {
                self.status.set(ctx, false, "Prediction cancelled".into());
                ctx.bus.print_info("AF3: cancelled");
                TaskOutcome::cancelled("AF3 cancelled")
            }
            Err(message) => TaskOutcome::failure("af3", message),
        };
        self.finish(ctx, task, outcome);
    }
}

impl MessageHandler for Handler {
    fn on_message(&mut self, _: &AppMessage, _: &mut MessageBus) {}
    fn needs_poll(&self) -> bool {
        true
    }
    fn poll(&mut self, ctx: &mut PollContext<'_>) {
        self.advance(ctx);
        for invocation in ctx.task_invocations {
            let task = invocation.task_id;
            let outcome = match invocation.request.kind.as_str() {
                command::STATUS_TASK => {
                    ctx.bus
                        .print_info(format!("AF3: {}", self.status.current().1));
                    TaskOutcome::success(None, TaskEffects::None)
                }
                command::CANCEL_TASK => {
                    if let Some(target) = self.job.as_ref().map(|j| j.task) {
                        ctx.cancel_task(self.id(), target);
                    } else {
                        ctx.bus.print_info("AF3: idle");
                    }
                    TaskOutcome::success(None, TaskEffects::None)
                }
                kind if kind != command::PREDICT_TASK => {
                    TaskOutcome::failure("af3", format!("Unknown AF3 task '{kind}'"))
                }
                _ if ctx.task_cancellations.contains(&task) => {
                    TaskOutcome::cancelled("Cancelled before launch")
                }
                _ if self.job.is_some() => TaskOutcome::failure(
                    "busy",
                    "A prediction is running. Use af3 status or af3 cancel.",
                ),
                _ => match Job::start(task, &invocation.request.payload, ctx.plugin_dirs) {
                    Ok(job) => {
                        self.job = Some(job);
                        self.status.set(ctx, true, "Starting AF3…".into());
                        ctx.report_task_event(self.id(), task, TaskEvent::Started);
                        continue;
                    }
                    Err(e) => TaskOutcome::failure("launch", e.to_string()),
                },
            };
            self.finish(ctx, task, outcome);
        }
    }
}
