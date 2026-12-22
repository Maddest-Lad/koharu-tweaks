//! Agent requests belong to the selected local chat. The desktop owns the
//! stream and its receipts even while the panel is closed or reconnecting.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use futures::{
    FutureExt as _,
    future::{BoxFuture, Shared},
};
use koharu_agent::{Agent, AgentConfig, Panel, Selection, Tools, Workflow};
use koharu_llm::{Context, Size};
use koharu_scene::Uuid;
use rig_agent::tool::ToolSet;
use rig_core::{
    completion::{Message, Usage},
    driver::DynModel,
    operation::Completion,
};
use tauri::State;
use tokio_util::sync::{CancellationToken, DropGuard};
use tracing::Instrument as _;

use super::{Result, export::Export, import::Import};
use crate::{
    app::App,
    events,
    history::{AgentEvent, Open, Recovery, Transcript},
};

pub(crate) fn mcp_toolset() -> ToolSet {
    let mut toolset = Tools::toolset();
    toolset.add_tool(Import);
    toolset.add_tool(Export);
    toolset
}

#[derive(Default)]
pub(crate) struct Conversation {
    pub context: Context,
    pub connection: Option<(String, DynModel<Completion>)>,
}

pub(crate) struct Running {
    id: String,
    stop: CancellationToken,
    _guard: DropGuard,
    settled: Shared<BoxFuture<'static, ()>>,
}

/// A read never connects to a provider. Only the first read for an open
/// project needs to reconstruct the model's working context.
#[tauri::command(async)]
#[specta::specta]
pub fn get_agent_history(
    app: State<'_, Arc<App>>,
    session: Option<String>,
    before: Option<i64>,
) -> Result<Option<Transcript>> {
    let mut active = app.project.lock();
    let Some(project) = active.as_mut() else {
        return Ok(None);
    };
    if let Some(chat) = project.chat.clone() {
        drop(active);
        if session
            .as_ref()
            .is_some_and(|session| session != &chat.session)
        {
            return Ok(None);
        }
        return Ok(Some(app.history.read(&chat, before)?));
    }
    if session.is_some() {
        return Ok(None);
    }
    let (chat, snapshot) = app.history.open(&project.session.lock(), Open::Current)?;
    project.chat = Some(chat);
    Ok(Some(snapshot))
}

#[tauri::command]
#[specta::specta]
pub fn get_agent_progress(
    app: State<'_, Arc<App>>,
    session: String,
) -> Result<Option<koharu_agent::ReviewProgress>> {
    let tools = {
        let project = app.project.lock();
        let Some(project) = project.as_ref() else {
            return Ok(None);
        };
        let Some(chat) = project.chat.as_ref().filter(|chat| chat.session == session) else {
            return Ok(None);
        };
        app.tools(project).for_chat(chat.task.clone())
    };
    Ok(tools.review_progress()?)
}

/// Select a previously saved chat or create one. Only publish the new
/// conversation after its transaction and transcript read both succeed.
#[tauri::command(async)]
#[specta::specta]
pub fn select_agent_chat(
    app: State<'_, Arc<App>>,
    session: String,
    id: Option<String>,
) -> Result<Transcript> {
    let mut project = app.project.lock();
    let project = project.as_mut().context("no project is open")?;
    project
        .chat
        .as_ref()
        .filter(|chat| chat.session == session && project.run.is_none())
        .context("the chat changed or is still working")?;
    let (chat, snapshot) = app
        .history
        .open(&project.session.lock(), id.map_or(Open::New, Open::Select))?;
    project.chat = Some(chat);
    Ok(snapshot)
}

#[derive(serde::Deserialize, specta::Type)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AgentTarget {
    Message {
        selection: Selection,
        workflow: Option<Workflow>,
    },
    Edit(String),
}

#[derive(serde::Serialize, specta::Type)]
pub struct AgentStart {
    run: String,
    edited: Option<Transcript>,
}

#[tauri::command]
#[specta::specta]
pub async fn run_agent(
    app: State<'_, Arc<App>>,
    session: String,
    prompt: String,
    model: String,
    target: AgentTarget,
) -> Result<AgentStart> {
    // Editing while a tool is applying must wait for its receipt. Never
    // hold the project lock across that wait or stop a newly selected chat.
    if let AgentTarget::Edit(message) = &target {
        let settled = {
            let project = app.project.lock();
            let project = project.as_ref().context("no project is open")?;
            let chat = project
                .chat
                .as_ref()
                .filter(|chat| chat.session == session)
                .context("the chat changed")?;
            if let Some(active) = &project.run {
                app.history.check_edit(chat, message, &prompt)?;
                active.stop.cancel();
                Some(active.settled.clone())
            } else {
                None
            }
        };
        if let Some(settled) = settled {
            settled.await;
        }
    }
    let mut project = app.project.lock();
    let project = project.as_mut().context("no project is open")?;
    let mut chat = project
        .chat
        .as_ref()
        .filter(|chat| chat.session == session)
        .cloned()
        .context("the chat changed")?;
    if chat.recovery == Some(Recovery::ReadOnly) {
        return Err(anyhow::anyhow!("this chat could only be restored for reading").into());
    }
    let id = Uuid::now_v7().to_string();
    let mut previous = None;
    let mut edited = None;
    let (assignment, through, saved) = match target {
        AgentTarget::Edit(target) => {
            if project.run.is_some() {
                return Err(anyhow::anyhow!("the active request changed").into());
            }
            let (branch, snapshot) = app.history.open(
                &project.session.lock(),
                Open::Edit {
                    source: &chat,
                    target: &target,
                    run: &id,
                    prompt: &prompt,
                    model: &model,
                },
            )?;
            let through = snapshot.through;
            project.chat = Some(branch.clone());
            chat = branch;
            edited = Some(snapshot);
            (Ok(()), through, true)
        }
        AgentTarget::Message {
            selection,
            workflow,
        } => {
            // Stop accepting work from the old generation immediately. Its tool
            // receipts and context must settle before even a rapid second correction.
            let assignment = if let Some(active) = project.run.take() {
                active.stop.cancel();
                previous = Some((active.settled, selection.clone(), workflow.clone()));
                Ok(())
            } else {
                let scene = project.session.lock().project();
                chat.task
                    .lock()
                    .submit(&scene, selection.clone(), workflow.clone(), &prompt)
            };
            let sent = app.history.record(
                &chat,
                &id,
                AgentEvent::Sent {
                    prompt: prompt.clone(),
                    model: model.clone(),
                    selection,
                    workflow,
                },
                None,
            );
            let through = sent.entry.seq;
            let saved = sent.unsaved.is_none();
            app.emit(events::AGENT, sent);
            (assignment, through, saved)
        }
    };
    let journal = Arc::clone(&app);
    let target = chat.clone();
    let dispatch = id.clone();
    let tools =
        app.tools(project)
            .for_chat(chat.task.clone())
            .journal(move |scene, pages, task, value| {
                journal
                    .history
                    .prepare(&target, &dispatch, scene, pages, task, value)
            });
    let stop = CancellationToken::new();
    let cancel = stop.clone();
    let span = tracing::info_span!("agent run", sentry.op = "agent.run", id);
    let running = Arc::clone(&app);
    let run = id.clone();
    let settled = tokio::spawn(
        async move {
            let assignment = if let Some((previous, selection, workflow)) = previous {
                previous.await;
                let scene = tools.session().lock().project();
                chat.task.lock().submit(&scene, selection, workflow, &prompt)
            } else {
                assignment
            };
            let mut work = chat.work.lock().await;
            let result = async {
                let connected = async {
                    assignment?;
                    ensure!(saved, "the prompt couldn't be saved");
                    let config: AgentConfig = koharu_config::get()?;
                    ensure!(
                        config.model.as_ref() == Some(&model),
                        "the selected model changed before sending"
                    );
                    if let Some((name, connected)) = &work.connection
                        && name == &model
                        // LM Studio can reload a different context window between turns.
                        && !model.split_once('/').is_some_and(|(vendor, _)| vendor == koharu_llm::lm_studio::PROVIDER_NAME)
                    {
                        return anyhow::Ok((config, connected.clone()));
                    }
                    let connected = koharu_llm::connect(&model, Size::AGENT).await?;
                    work.connection = Some((model, connected.clone()));
                    Ok((config, connected))
                };
                let connection = tokio::select! {
                    biased;
                    _ = stop.cancelled() => Err(anyhow::anyhow!("interrupted")),
                    result = connected => result,
                };
                let (config, connected) = match connection {
                    Ok(value) => value,
                    Err(error) => {
                        work.context.record([(
                            vec![
                                Message::user(prompt),
                                Message::assistant("[Interrupted before generation.]"),
                            ],
                            Usage::default(),
                        )]);
                        return Err(error);
                    }
                };
                let mut tools_for_chat = Tools::panel_toolset();
                tools_for_chat.add_tool(Panel(Import));
                tools_for_chat.add_tool(Panel(Export));
                let mut agent = Agent::new(tools, tools_for_chat, connected, work.context.clone());
                agent.set_config(config);
                let owner = running.clone();
                let target = chat.clone();
                let turn = run.clone();
                let cancel = stop.clone();
                let result = agent
                    .run(&prompt, stop.clone(), move |event| {
                        let update =
                            owner
                                .history
                                .record(&target, &turn, AgentEvent::Event { event }, None);
                        if update.unsaved.is_some() {
                            cancel.cancel();
                        }
                        owner.emit(events::AGENT, update);
                    })
                    .await;
                work.context = agent.context().clone();
                result
            }
            .await;
            let end = match result {
                Ok(answer) => AgentEvent::Completed { answer },
                Err(_) if stop.is_cancelled() => AgentEvent::Stopped,
                Err(error) if error.is::<koharu_agent::RepeatedCalls>() => AgentEvent::Repetition,
                Err(error) if error.is::<koharu_agent::ReviewPaused>() => AgentEvent::ReviewPaused,
                Err(error) if error.is::<koharu_agent::OutputLimit>() => AgentEvent::OutputLimit,
                Err(error) => AgentEvent::Failed {
                    error: format!("{error:#}"),
                },
            };
            let update =
                running
                    .history
                    .record(&chat, &run, end, Some((through, work.context.clone())));
            if let Some(project) = running.project.lock().as_mut()
                && project.run.as_ref().is_some_and(|active| active.id == run)
            {
                project.run = None;
            }
            running.emit(events::AGENT, update);
        }
        .instrument(span),
    ).map(|_| ()).boxed().shared();
    project.run = Some(Running {
        id: id.clone(),
        stop: cancel.clone(),
        _guard: cancel.drop_guard(),
        settled,
    });
    Ok(AgentStart { run: id, edited })
}

#[tauri::command]
#[specta::specta]
pub fn stop_agent(app: State<'_, Arc<App>>, session: String, run: String) {
    if let Some(project) = app.project.lock().as_ref()
        && project
            .chat
            .as_ref()
            .is_some_and(|chat| chat.session == session)
        && let Some(active) = &project.run
        && active.id == run
    {
        active.stop.cancel();
    }
}
