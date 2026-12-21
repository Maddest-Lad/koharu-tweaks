//! The agent panel: the in-app agent's run on the open project, one at a
//! time, in the project's conversation, both of which close with it. Its
//! settings are the preferences' `[agent]`.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use anyhow::Context as _;
use koharu_agent::{Agent, AgentConfig, Tools};
use koharu_llm::{Context, Size};
use rig_agent::tool::ToolSet;
use rig_core::{
    completion::{Message, Usage},
    driver::DynModel,
    operation::Completion,
};
use serde::Serialize;
use specta::Type;
use tauri::{State, ipc::Channel};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use super::{Result, export::Export, import::Import};
use crate::app::App;

/// The agent's runs, numbered in the order they started.
static RUNS: AtomicU64 = AtomicU64::new(0);

/// The tools the in-app agent and the MCP server call: the agent's own, and
/// the app's import and export.
pub(crate) fn toolset() -> ToolSet {
    let mut toolset = Tools::toolset();
    toolset.add_tool(Import);
    toolset.add_tool(Export);
    toolset
}

#[derive(Default)]
pub(crate) struct Conversation {
    context: Context,
    connection: Option<(String, DynModel<Completion>)>,
}

/// What an agent run tells the panel: the agent's events as they come, then
/// how it ended. A cancelled run tells nothing more.
#[derive(Clone, Debug, Serialize, Type)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    Event { event: koharu_agent::Event },
    Completed { answer: String },
    Failed { error: String },
}

/// Runs `prompt` on the open project, in its conversation, in place of the
/// run going, and answers the run's id at once; `on_event` hears the run's
/// events and how it ended. The model connects inside the run, so closing
/// the project stops a connection as it stops a run.
#[tauri::command]
#[specta::specta]
pub async fn run_agent(
    app: State<'_, Arc<App>>,
    prompt: String,
    on_event: Channel<AgentEvent>,
) -> Result<u64> {
    let id = RUNS.fetch_add(1, Ordering::Relaxed) + 1;
    let mut project = app.project.lock();
    let project = project.as_mut().context("no project is open")?;
    let running = Arc::clone(&app);
    let conversation = Arc::clone(&project.conversation);
    let tools = app.tools(project);
    let stop = CancellationToken::new();
    project.run = Some((id, stop.clone().drop_guard()));
    let span = tracing::info_span!("agent run", sentry.op = "agent.run", id);
    tokio::spawn(
        async move {
            let events = on_event.clone();
            let mut chat = conversation.lock().await;
            let result = async {
                let connected = async {
                    let config: AgentConfig = koharu_config::get()?;
                    let model = config
                        .model
                        .clone()
                        .context("no agent model is set in the preferences")?;
                    if let Some((name, connected)) = &chat.connection
                        && name == &model
                    {
                        return anyhow::Ok((config, connected.clone()));
                    }
                    let connected = koharu_llm::connect(&model, Size::AGENT).await?;
                    chat.connection = Some((model, connected.clone()));
                    Ok((config, connected))
                };
                let connection = tokio::select! {
                    _ = stop.cancelled() => Err(anyhow::anyhow!("interrupted")),
                    result = connected => result,
                };
                let (config, connected) = match connection {
                    Ok(value) => value,
                    Err(error) => {
                        chat.context.record([(
                            vec![
                                Message::user(prompt),
                                Message::assistant("[Interrupted before generation.]"),
                            ],
                            Usage::default(),
                        )]);
                        return Err(error);
                    }
                };
                let mut agent = Agent::new(tools, toolset(), connected, chat.context.clone());
                agent.set_config(config);
                let result = agent
                    .run(&prompt, stop, move |event| {
                        let _ = events.send(AgentEvent::Event { event });
                    })
                    .await;
                chat.context = agent.context().clone();
                result
            }
            .await;
            let _ = on_event.send(match result {
                Ok(answer) => AgentEvent::Completed { answer },
                Err(error) => AgentEvent::Failed {
                    error: format!("{error:#}"),
                },
            });
            if let Some(project) = running.project.lock().as_mut()
                && project.run.as_ref().is_some_and(|(going, _)| *going == id)
            {
                project.run = None;
            }
        }
        .instrument(span),
    );
    Ok(id)
}

#[tauri::command]
#[specta::specta]
pub fn stop_agent(app: State<'_, Arc<App>>, run: u64) {
    if let Some(project) = app.project.lock().as_mut()
        && project.run.as_ref().is_some_and(|(going, _)| *going == run)
    {
        project.run = None;
    }
}

/// Starts the open project's conversation over, as a chat app's new chat
/// does: the run going stops, and the next run begins a new conversation.
#[tauri::command]
#[specta::specta]
pub fn reset_agent(app: State<'_, Arc<App>>) {
    if let Some(project) = app.project.lock().as_mut() {
        project.run = None;
        project.conversation = Default::default();
    }
}
