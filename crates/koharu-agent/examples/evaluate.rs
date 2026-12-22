//! Compare translation and Agent passes from the same closed project snapshot.
//! Each command creates a fresh project and prints JSON lines. Inputs are never edited.
//! cargo gc run -p koharu-agent --example evaluate -- --out raw.khr read 007.jpg 008.jpg
//! Repeat with --out draft.khr translate raw.khr koharu/model
//! and --out final.khr --endpoint URL --context N review draft.khr lmstudio/id prompt.txt --fluency.
//! Use --reasoning off to compare against the provider default. Per-call usage goes to
//! stderr with RUST_LOG=koharu_agent::agent=debug,koharu_pipeline::stages::translate::turn=debug.
//! Keep the projects and output private. JSON includes source text and translations.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use koharu_agent::{Agent, AgentConfig, Event, Selection, Task, Tools, Workflow};
use koharu_llm::{Context, Size};
use koharu_pipeline::{Event as Step, Outcome, Pipeline, PipelineConfig, Request, Stage, Target};
use koharu_renderer::{Renderer, RendererConfig};
use koharu_scene::{Edit, Hash, Meta, Op, Session};
use parking_lot::Mutex;
use rig_core::completion::Reasoning;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    out: PathBuf,
    /// Isolated, unauthenticated LM Studio instance for this worker.
    #[arg(long, requires = "context")]
    endpoint: Option<String>,
    #[arg(long, requires = "endpoint")]
    context: Option<u32>,
    /// Reasoning setting for this pass only, e.g. off or low.
    #[arg(long, global = true)]
    reasoning: Option<String>,
    #[command(subcommand)]
    action: Pass,
}

#[derive(Subcommand)]
enum Pass {
    /// Detect and recognize images, or reread the same frames on a copy.
    Read {
        #[arg(required_unless_present = "from", conflicts_with = "from")]
        pages: Vec<PathBuf>,
        #[arg(long)]
        from: Option<PathBuf>,
        /// Recognizer ID from Koharu's pipeline settings.
        #[arg(long)]
        recognizer: Option<String>,
    },
    /// Measure saved wording and lettering without making a model request.
    Measure { from: PathBuf },
    /// Translate all pages into English.
    Translate {
        from: PathBuf,
        model: String,
        #[arg(long)]
        instructions: Option<PathBuf>,
        #[arg(long)]
        text_only: bool,
    },
    /// Run the built-in panel tools, without desktop file access.
    Review {
        from: PathBuf,
        model: String,
        prompt: PathBuf,
        #[arg(long)]
        fluency: bool,
        #[arg(long, default_value_t = 1800)]
        seconds: u64,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let subscriber = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env())
        .with_ansi(false)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;
    let Cli {
        out,
        action,
        reasoning,
        endpoint,
        context,
    } = Cli::parse();
    if let Pass::Translate { model, .. } | Pass::Review { model, .. } = &action {
        ensure!(
            if endpoint.is_some() {
                model.starts_with("lmstudio/")
            } else {
                model.starts_with("koharu/")
            },
            "use a local koharu/ model or give an explicit endpoint and context for lmstudio/"
        );
    }
    if let (Some(address), Some(tokens)) = (endpoint, context) {
        koharu_llm::lm_studio::set_evaluation_target(&address, tokens)?;
    }
    let agent_config: AgentConfig = serde_json::from_value(json!({"reasoning":reasoning}))?;
    ensure!(!out.try_exists()?, "choose a fresh output file");
    let mut config = PipelineConfig::default();
    if let Pass::Read {
        recognizer: Some(model),
        ..
    } = &action
    {
        config.recognizer.model = serde_json::from_value(json!(model))?;
    }
    let session = match &action {
        Pass::Read {
            pages, from: None, ..
        } => {
            let mut meta = Meta::default();
            for (kernel, faces) in RendererConfig::default().styles {
                meta.styles.insert(kernel, faces.into_iter().collect());
            }
            let mut session = Session::create(&out, meta)?;
            let mut ops = Vec::new();
            for (index, file) in pages.iter().enumerate() {
                let bytes = fs_err::read(file)?;
                let background = Some(Hash::of(&bytes));
                ops.push(Op::AddFile { bytes });
                ops.push(Op::AddPage {
                    id: None,
                    index,
                    size: None,
                    background,
                    region: None,
                    name: None,
                });
            }
            session.apply(Edit {
                label: "Import".to_owned(),
                ops,
            })?;
            session
        }
        Pass::Read {
            from: Some(from), ..
        }
        | Pass::Measure { from }
        | Pass::Translate { from, .. }
        | Pass::Review { from, .. } => {
            let mut wal = from.as_os_str().to_owned();
            wal.push("-wal");
            ensure!(!PathBuf::from(wal).try_exists()?, "use a closed snapshot");
            let mut copy = fs_err::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&out)?;
            std::io::copy(&mut fs_err::File::open(from)?, &mut copy)?;
            drop(copy);
            Session::open(&out, Meta::default())?
        }
    };
    let session = Arc::new(Mutex::new(session));
    let started = Instant::now();
    let result = if let Pass::Measure { .. } = action {
        Ok(())
    } else if let Pass::Review {
        model,
        prompt,
        seconds,
        fluency,
        ..
    } = action
    {
        let prompt = fs_err::read_to_string(prompt)?;
        let mut agent_config = AgentConfig {
            model: Some(model.clone()),
            ..agent_config
        };
        let direct_model = if fluency && agent_config.reasoning == Some(Reasoning::Off) {
            agent_config.reasoning = None;
            Some(model.clone())
        } else {
            None
        };
        let model = koharu_llm::connect(&model, Size::AGENT).await?;
        let mut task = Task::default();
        task.submit(
            &session.lock().project(),
            Selection::default(),
            fluency.then_some(Workflow::Fluency { direct_model }),
            &prompt,
        )?;
        task.instruction(&prompt);
        let tools = Tools::new(
            session.clone(),
            Pipeline::new(config),
            Renderer::get().clone(),
        )
        .for_chat(Arc::new(Mutex::new(task)));
        let mut agent = Agent::new(
            tools.clone(),
            Tools::panel_toolset(),
            model,
            Context::default(),
        );
        agent.set_config(agent_config);
        let stop = CancellationToken::new();
        let timer = stop.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(seconds)).await;
            timer.cancel();
        });
        let clock = started;
        let pending = Arc::new(Mutex::new(0usize));
        let thinking = pending.clone();
        let run = agent.run(&prompt, stop, move |event| {
            let data = match event {
                Event::Reasoning { delta } => { *thinking.lock() += delta.chars().count(); return; }
                Event::ToolInput { .. } | Event::Text { .. } => return,
                Event::ContextUsed { tokens } => json!({"context":tokens, "thinking_chars":std::mem::take(&mut *thinking.lock())}),
                Event::ToolFinished { ref tool, call, ref error, .. } if tool == "view" =>
                    json!({"type":"tool_finished","tool":tool,"call":call,"error":error}),
                event => json!(event),
            };
            println!("{}",json!({"ms":clock.elapsed().as_millis(),"event":data}));
        }).await;
        println!(
            "{}",
            json!({"ms":clock.elapsed().as_millis(),"progress":tools.review_progress()?, "reply":run.as_ref().ok(), "error":run.as_ref().err().map(|err| format!("{err:#}")), "unreported_thinking_chars":*pending.lock()})
        );
        run.map(|_| ())
    } else {
        let stages = if let Pass::Translate {
            model,
            instructions,
            text_only,
            ..
        } = action
        {
            config.translator.model = model;
            config.translator.reasoning = agent_config.reasoning;
            config.translator.vision = !text_only;
            if let Some(path) = instructions {
                config.translator.instructions = fs_err::read_to_string(path)?;
            }
            vec![Stage::Translate]
        } else if matches!(action, Pass::Read { from: Some(_), .. }) {
            vec![Stage::Recognize]
        } else {
            vec![Stage::Detect, Stage::Recognize]
        };
        let pipeline = Pipeline::new(config);
        let mut events = pipeline.events();
        let request = Request {
            target: Target::Project,
            stages: stages.into_iter().collect(),
            config: None,
        };
        let run = pipeline.run(session.clone(), request)?;
        let mut failures = 0;
        let outcome = loop {
            let step = events.recv().await?;
            println!(
                "{}",
                json!({"ms":started.elapsed().as_millis(),"step":step})
            );
            match step {
                Step::Failed { .. } => failures += 1,
                Step::Ended { run: done, outcome } if done == run => {
                    break if failures == 0 && outcome == Outcome::Done {
                        Ok(())
                    } else {
                        Err(anyhow::anyhow!("{failures} page failures, {outcome:?}"))
                    };
                }
                _ => {}
            }
        };
        // Ended can precede the scheduler dropping its last session handle,
        // especially with other pages still in flight on a failed stage.
        drop(pipeline);
        while events.recv().await.is_ok() {}
        outcome
    };
    // Font lookup can open a runtime of its own. Keep layout outside inference timing.
    tokio::task::spawn_blocking(move || {
    let expected = session.lock().project();
    drop(session);
    let saved = Session::open(&out, Meta::default())?;
    let scene = saved.project();
    ensure!(
        expected.id() == scene.id()
            && serde_json::to_value(expected.meta())? == serde_json::to_value(scene.meta())?
            && expected.pages().count() == scene.pages().count(),
        "saved project differs from the completed operation"
    );
    println!("{}",json!({"project_id":scene.id(),"metadata":scene.meta()}));
    for (index, (before, page)) in expected.pages().zip(scene.pages()).enumerate() {
        if let Some(scan) = page.background {
            ensure!(Hash::of(&saved.file(&scan.file)?) == scan.file, "unexpected scan data");
        }
        let actual = serde_json::to_value(page)?;
        ensure!(actual == serde_json::to_value(before)?,
            "page {} changed on reopen", index + 1);
        println!("{}",json!({"saved_page":actual}));
        let mut blocks = Vec::new();
        for (id, b) in scene.blocks(page.id)? {
            let mut row = json!({"id":id,"source":b.source.content.text()});
            if let Some(text) = &b.translation {
                row["translation"] = text.content.text().into();
                if let Some(fit) = Renderer::get().layout(&scene,id,text)? {
                    row["fit"] = json!({"scale":fit.scale,"overflow":fit.overflowed,"lines":fit.lines.len(),"uncovered":fit.uncovered});
                }
            } else {
                row["translation"] = serde_json::Value::Null;
            }
            blocks.push(row);
        }
        println!("{}",json!({"page":index+1,"id":page.id,"blocks":blocks}));
    }
    result
    }).await?
}
