//! The local conversation ledger. A project file never contains chat data.
//! The transcript is append-only. The model's compactable working history is
//! a separate checkpoint at the end of a settled request.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, Weak},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, ensure};
use koharu_agent::{Agent, Event, Selection, Task, Workflow};
use koharu_llm::Context;
use koharu_scene::{Hash, PageChanges, Project, Session, Uuid};
use parking_lot::Mutex;
use rig_core::completion::{Message, Usage};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use specta::Type;

use crate::commands::agent::Conversation;

const PAGE: i64 = 20;

#[derive(Clone, Debug, Deserialize, Serialize, Type)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    Sent {
        prompt: String,
        model: String,
        selection: Selection,
        workflow: Option<Workflow>,
    },
    Event {
        event: Event,
    },
    Completed {
        answer: String,
    },
    Failed {
        error: String,
    },
    Repetition,
    ReviewPaused,
    OutputLimit,
    Damaged,
    Stopped,
}

#[derive(Clone, Debug, Serialize, Type)]
pub struct Entry {
    pub seq: i64,
    pub run: String,
    at: i64,
    pub event: AgentEvent,
}

#[derive(Clone, Debug, Serialize, Type)]
pub struct AgentUpdate {
    /// Unique to this opening, including when the same file is reopened.
    pub session: String,
    pub entry: Entry,
    pub unsaved: Option<String>,
}

#[derive(Clone, Debug, Serialize, Type)]
pub struct ChatInfo {
    id: String,
    title: Option<String>,
    /// Another location with this project ID, only if that file is gone.
    moved: Option<String>,
}

#[derive(Clone, Debug, Serialize, Type)]
pub struct Transcript {
    recovery: Option<Recovery>,
    session: String,
    id: String,
    model: Option<String>,
    chats: Vec<ChatInfo>,
    entries: Vec<Entry>,
    live: Vec<String>,
    older: bool,
    pub through: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Key {
    project: String,
    path: String,
}

impl Key {
    fn of(session: &Session) -> Result<Self> {
        let path = session.path().canonicalize()?;
        Ok(Self {
            project: session.id().to_string(),
            path: path
                .to_str()
                .context("the project path isn't UTF-8")?
                .to_owned(),
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Intent {
    run: String,
    call: u64,
    tool: String,
    pages: PageChanges,
    expected: Hash,
    receipt: Value,
    task: Task,
}

/// An independently readable snapshot for the settled model context.
/// The live task may already be further along in an interrupted request.
#[derive(Serialize, Deserialize)]
struct Checkpoint {
    messages: Vec<Message>,
    task: Task,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum Recovery {
    Rebuilt,
    ReadOnly,
}

pub(crate) struct Chat {
    pub recovery: Option<Recovery>,
    pub session: String,
    id: String,
    key: Key,
    pub work: tokio::sync::Mutex<Conversation>,
    pub task: Arc<Mutex<Task>>,
    head: Mutex<Head>,
}

#[derive(Default)]
struct Head {
    seq: i64,
    live: HashSet<String>,
}

pub(crate) enum Open<'a> {
    Current,
    New,
    Select(String),
    Edit {
        source: &'a Chat,
        target: &'a str,
        run: &'a str,
        prompt: &'a str,
        model: &'a str,
    },
}

/// A failed write stays queued in the app even if the project closes.
struct Write {
    chat: String,
    entry: Entry,
    context: Option<(i64, Context)>,
    task: Option<Task>,
}

#[derive(Default)]
struct Database {
    connection: Option<Connection>,
    pending: VecDeque<Write>,
}

pub(crate) struct History {
    path: PathBuf,
    db: Mutex<Database>,
    closing: Mutex<HashMap<String, Weak<Chat>>>,
}

impl History {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            db: Mutex::default(),
            closing: Mutex::default(),
        }
    }

    fn flush_db<'a>(&self, db: &'a mut Database) -> Result<&'a mut Connection> {
        if db.connection.is_none() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .mode(0o600)
                    .open(&self.path)?;
            }
            let conn = Connection::open(&self.path)?;
            conn.execute_batch(
                "
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS chats(
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, path TEXT NOT NULL,
                    title TEXT, model TEXT, active INTEGER NOT NULL, updated INTEGER NOT NULL,
                    checkpoint INTEGER NOT NULL DEFAULT 0, context BLOB, task BLOB
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_chat ON chats(project,path) WHERE active=1;
                CREATE TABLE IF NOT EXISTS entries(
                    chat TEXT NOT NULL REFERENCES chats(id), seq INTEGER NOT NULL,
                    run TEXT NOT NULL, at INTEGER NOT NULL, sent INTEGER NOT NULL,
                    event BLOB NOT NULL, PRIMARY KEY(chat,seq)
                );
                CREATE TABLE IF NOT EXISTS turn_states(
                    run TEXT PRIMARY KEY, messages BLOB NOT NULL, task BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS message_bodies(
                    hash BLOB PRIMARY KEY, body BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS intents(
                    chat TEXT PRIMARY KEY REFERENCES chats(id),run TEXT NOT NULL,payload BLOB NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS requests ON entries(chat,run) WHERE sent=1;
                CREATE INDEX IF NOT EXISTS turns ON entries(chat,sent,seq);
                CREATE INDEX IF NOT EXISTS by_run ON entries(chat,run,seq);
            ",
            )?;
            db.connection = Some(conn);
        }
        let conn = db.connection.as_mut().unwrap();
        if !db.pending.is_empty() {
            let tx = conn.transaction()?;
            for write in &db.pending {
                let entry = &write.entry;
                let sent = matches!(entry.event, AgentEvent::Sent { .. });
                tx.execute(
                    "INSERT INTO entries(chat,seq,run,at,sent,event) VALUES (?,?,?,?,?,?)",
                    params![
                        write.chat,
                        entry.seq,
                        entry.run,
                        entry.at,
                        sent,
                        serde_json::to_vec(&entry.event)?
                    ],
                )?;
                if let AgentEvent::Sent { prompt, model, .. } = &entry.event {
                    tx.execute(
                        "UPDATE chats SET title=coalesce(title,substr(?,1,96)),model=?,updated=? WHERE id=?",
                        params![prompt, model, entry.at, write.chat],
                    )?;
                }
                if matches!(
                    entry.event,
                    AgentEvent::Event {
                        event: Event::ToolFinished { .. }
                    }
                ) {
                    tx.execute(
                        "DELETE FROM intents WHERE chat=? AND run=?",
                        params![write.chat, entry.run],
                    )?;
                }
                if let Some(task) = &write.task {
                    tx.execute(
                        "UPDATE chats SET task=? WHERE id=?",
                        params![serde_json::to_vec(task)?, write.chat],
                    )?;
                }
                if let Some((through, context)) = &write.context {
                    let snapshot = Checkpoint {
                        messages: context
                            .messages()
                            .iter()
                            .map(|message| Message::clone(message))
                            .collect(),
                        task: write
                            .task
                            .as_ref()
                            .context("settled turn has no task")?
                            .clone(),
                    };
                    // Each settled request can be a branch point. Share messages
                    // across windows rather than copying every image for every turn.
                    let mut hashes = Vec::with_capacity(snapshot.messages.len());
                    let mut store = tx.prepare_cached(
                        "INSERT INTO message_bodies(hash,body) VALUES(?,?) ON CONFLICT(hash) DO NOTHING"
                    )?;
                    for message in &snapshot.messages {
                        let bytes = serde_json::to_vec(message)?;
                        let hash = Hash::of(&bytes);
                        store.execute(params![hash.as_bytes(), bytes])?;
                        hashes.push(hash);
                    }
                    tx.execute(
                        "INSERT INTO turn_states(run,messages,task) VALUES(?,?,?)",
                        params![
                            entry.run,
                            serde_json::to_vec(&hashes)?,
                            serde_json::to_vec(&snapshot.task)?
                        ],
                    )?;
                    tx.execute(
                        "UPDATE chats SET checkpoint=?,context=? WHERE id=?",
                        params![through, serde_json::to_vec(&snapshot)?, write.chat],
                    )?;
                }
            }
            tx.commit()?;
            db.pending.clear();
        }
        Ok(conn)
    }

    /// The caller holds the session and task locks. Do not acquire the chat
    /// head here. A correction can already be recording its own request.
    pub fn prepare(
        &self,
        chat: &Chat,
        run: &str,
        scene: &Project,
        pages: &PageChanges,
        task: &Task,
        receipt: &Value,
    ) -> Result<()> {
        let mut db = self.db.lock();
        let db = self.flush_db(&mut db)?;
        let event: Vec<u8> = db.query_row(
            "SELECT event FROM entries WHERE chat=? AND run=? ORDER BY seq DESC LIMIT 1",
            params![chat.id, run],
            |row| row.get(0),
        )?;
        let AgentEvent::Event {
            event: Event::ToolStarted { call, tool, .. },
        } = serde_json::from_slice(&event)?
        else {
            anyhow::bail!("no recorded dispatch for this edit")
        };
        let intent = Intent {
            run: run.to_owned(),
            call,
            tool,
            pages: pages.clone(),
            expected: pages.fingerprint(scene)?,
            receipt: receipt.clone(),
            task: task.clone(),
        };
        db.execute(
            "INSERT INTO intents(chat,run,payload) VALUES (?,?,?)",
            params![chat.id, run, serde_json::to_vec(&intent)?],
        )?;
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        let mut db = self.db.lock();
        if !db.pending.is_empty() {
            self.flush_db(&mut db)?;
        }
        Ok(())
    }

    /// Only interrupt a running reply for a valid edit. The transaction
    /// checks again after the worker and its last tool receipt have settled.
    pub fn check_edit(&self, source: &Chat, target: &str, prompt: &str) -> Result<()> {
        let mut db = self.db.lock();
        edit_target(self.flush_db(&mut db)?, source, target, prompt)?;
        Ok(())
    }

    /// A new chat and its selection are one transaction. A failed decode,
    /// validation or write leaves the old selection untouched.
    pub fn open(&self, session: &Session, open: Open<'_>) -> Result<(Arc<Chat>, Transcript)> {
        let key = Key::of(session)?;
        let references = if let Open::Edit { source, .. } = &open {
            ensure!(
                source.key == key && source.head.lock().live.is_empty(),
                "chat is unavailable for editing"
            );
            Some(source.task.lock())
        } else {
            None
        };
        // The same project may reopen while its last worker is winding down.
        // Keep its sequence and working context under the same owner.
        let mut closing = self.closing.lock();
        closing.retain(|_, chat| chat.strong_count() > 0);
        if matches!(open, Open::Current)
            && let Some(chat) = closing
                .values()
                .filter_map(Weak::upgrade)
                .find(|chat| chat.key == key && !chat.head.lock().live.is_empty())
        {
            let snapshot = self.read(&chat, None)?;
            return Ok((chat, snapshot));
        }
        let mut db = self.db.lock();
        let tx = self.flush_db(&mut db)?.transaction()?;
        let project = &key.project;
        let path = &key.path;
        let id = match &open {
            Open::Current => tx
                .query_row(
                    "SELECT id FROM chats WHERE project=? AND path=? AND active=1",
                    params![project, path],
                    |row| row.get(0),
                )
                .optional()?,
            Open::New | Open::Edit { .. } => None,
            Open::Select(id) => Some(id.clone()),
        };
        let id = if let Some(id) = id {
            let from: String = tx.query_row(
                "SELECT path FROM chats WHERE id=? AND project=?",
                params![id, project],
                |row| row.get(0),
            )?;
            ensure!(
                from == *path || !Path::new(&from).try_exists()?,
                "this chat belongs to a different copy"
            );
            id
        } else {
            let id = Uuid::now_v7().to_string();
            tx.execute(
                "INSERT INTO chats(id,project,path,active,updated) VALUES (?,?,?,0,?)",
                params![id, project, path, now()],
            )?;
            id
        };
        let mut replacement = None;
        let mut recovery = None;
        if let Open::Edit {
            source,
            target,
            run,
            prompt,
            model,
        } = open
        {
            let (cut, selection, workflow) = edit_target(&tx, source, target, prompt)?;
            // Responses can finish after a correction was sent. Copy complete
            // earlier requests, including late receipts, never a raw sequence slice.
            tx.execute(
                "INSERT INTO entries(chat,seq,run,at,sent,event)
                 SELECT ?1,seq,run,at,sent,event FROM entries
                 WHERE chat=?2 AND run IN (
                     SELECT run FROM entries WHERE chat=?2 AND sent=1 AND seq<?3
                 )",
                params![id, source.id, cut],
            )?;
            let prior: Option<(i64, String)> = tx
                .query_row(
                    "SELECT seq,run FROM entries WHERE chat=? AND sent=1 ORDER BY seq DESC LIMIT 1",
                    [&id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let mut base = Task::default();
            if let Some((through, prior)) = prior {
                let state: Option<(Vec<u8>, Vec<u8>)> = tx
                    .query_row(
                        "SELECT messages,task FROM turn_states WHERE run=?",
                        [prior],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .optional()?;
                if let Some((hashes, task)) = state {
                    base = serde_json::from_slice(&task)?;
                    let mut lookup = tx.prepare("SELECT body FROM message_bodies WHERE hash=?")?;
                    let mut messages = Vec::new();
                    for hash in serde_json::from_slice::<Vec<Hash>>(&hashes)? {
                        let bytes: Vec<u8> =
                            lookup.query_row([hash.as_bytes()], |row| row.get(0))?;
                        ensure!(Hash::of(&bytes) == hash, "damaged message in saved turn");
                        messages.push(serde_json::from_slice(&bytes)?);
                    }
                    let saved = Checkpoint {
                        messages,
                        task: base.clone(),
                    };
                    tx.execute(
                        "UPDATE chats SET checkpoint=?,context=? WHERE id=?",
                        params![through, serde_json::to_vec(&saved)?, id],
                    )?;
                } else {
                    // An older or interrupted exchange may have only a transcript.
                    // Recover its dialogue below, never later instructions or progress.
                    recovery = Some(Recovery::Rebuilt);
                }
            }
            base.inherit_references(references.as_deref().context("missing source chat")?);
            if recovery.is_some() {
                let mut requests =
                    tx.prepare("SELECT event FROM entries WHERE chat=? AND sent=1 ORDER BY seq")?;
                for row in requests.query_map([&id], |row| row.get::<_, Vec<u8>>(0))? {
                    let AgentEvent::Sent {
                        selection,
                        workflow,
                        prompt,
                        ..
                    } = serde_json::from_slice(&row?)?
                    else {
                        anyhow::bail!("missing assignment")
                    };
                    base.submit(&session.project(), selection, workflow, &prompt)?;
                }
            }
            base.submit(
                &session.project(),
                selection.clone(),
                workflow.clone(),
                prompt,
            )?;
            tx.execute(
                "UPDATE chats SET task=?,title=substr(?,1,96),model=? WHERE id=?",
                params![serde_json::to_vec(&base)?, prompt, model, id],
            )?;
            replacement = Some((
                run,
                AgentEvent::Sent {
                    prompt: prompt.to_owned(),
                    model: model.to_owned(),
                    selection,
                    workflow,
                },
            ));
        }
        tx.execute(
            "UPDATE chats SET active=0 WHERE project=? AND path=? AND active=1",
            params![project, path],
        )?;
        tx.execute(
            "UPDATE chats SET active=1,path=? WHERE id=?",
            params![path, id],
        )?;
        let (mut checkpoint, saved, mut seq): (i64, Option<Vec<u8>>, i64) = tx.query_row(
            "SELECT checkpoint,context,(SELECT coalesce(max(seq),0) FROM entries WHERE chat=?) FROM chats WHERE id=?",
            params![id, id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let mut messages = Vec::new();
        let mut settled = None;
        if let Some(saved) = saved {
            match serde_json::from_slice::<Checkpoint>(&saved) {
                Ok(saved) => {
                    messages = saved.messages;
                    settled = Some(saved.task);
                }
                Err(_) => {
                    recovery = Some(Recovery::Rebuilt);
                    checkpoint = 0;
                }
            }
        }
        let task: Option<Vec<u8>> =
            tx.query_row("SELECT task FROM chats WHERE id=?", [&id], |row| row.get(0))?;
        let mut task = if let Some(state) = task
            .as_deref()
            .and_then(|v| serde_json::from_slice::<Task>(v).ok())
        {
            state
        } else if seq == 0 && task.is_none() {
            Task::default()
        } else {
            let newer: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM entries WHERE chat=? AND sent=1 AND seq>?)",
                params![id, checkpoint],
                |row| row.get(0),
            )?;
            recovery = Some(if !newer && settled.is_some() {
                Recovery::Rebuilt
            } else {
                Recovery::ReadOnly
            });
            settled.unwrap_or_default()
        };
        // A crash may have committed the project but not its chat receipt.
        // Compare the exact pages of this edit. Never execute saved arguments.
        let proposal: Option<Vec<u8>> = tx
            .query_row("SELECT payload FROM intents WHERE chat=?", [&id], |row| {
                row.get(0)
            })
            .optional()?;
        if let Some(proposal) = proposal {
            if let Ok(intent) = serde_json::from_slice::<Intent>(&proposal) {
                let matches = intent.pages.fingerprint(&session.project())? == intent.expected;
                let (result, error) = if matches {
                    task = intent.task;
                    let mut result = intent.receipt;
                    result["verified_on_reopen"] = true.into();
                    (Some(result), None)
                } else {
                    let error = "Unconfirmed after restart. The current project differs. \
                                 Reread the affected targets. Never replay this operation.";
                    (None, Some(error.to_owned()))
                };
                let receipt = AgentEvent::Event {
                    event: Event::ToolFinished {
                        tool: intent.tool,
                        call: intent.call,
                        result,
                        error,
                    },
                };
                seq += 1;
                tx.execute(
                    "INSERT INTO entries(chat,seq,run,at,sent,event) VALUES(?,?,?,?,0,?)",
                    params![id, seq, intent.run, now(), serde_json::to_vec(&receipt)?],
                )?;
                if matches {
                    tx.execute(
                        "UPDATE chats SET task=? WHERE id=?",
                        params![serde_json::to_vec(&task)?, id],
                    )?;
                }
                tx.execute("DELETE FROM intents WHERE chat=?", [&id])?;
            } else {
                recovery = Some(Recovery::ReadOnly);
            }
        }
        let mut recovered = Vec::new();
        if seq > checkpoint {
            let unfinished = entries(&tx, &id, checkpoint, None, seq)?;
            if unfinished
                .iter()
                .any(|item| matches!(item.event, AgentEvent::Damaged))
            {
                recovery = Some(Recovery::ReadOnly);
            }
            // A rapid correction is journaled before the preceding request
            // settles. Until its first tool dispatch, its assignment can still
            // be missing from the saved task. Never replay a tool or reset
            // progress from a request that already dispatched one.
            if recovery.is_none() && replacement.is_none() {
                let started: HashSet<_> = unfinished
                    .iter()
                    .filter_map(|entry| match entry.event {
                        AgentEvent::Sent { .. }
                        | AgentEvent::Event {
                            event:
                                Event::Text { .. }
                                | Event::Reasoning { .. }
                                | Event::ToolInput { .. }
                                | Event::ContextUsed { .. },
                        } => None,
                        _ => Some(&entry.run),
                    })
                    .collect();
                for entry in &unfinished {
                    if let AgentEvent::Sent {
                        selection,
                        workflow,
                        prompt,
                        ..
                    } = &entry.event
                        && !started.contains(&entry.run)
                        && task
                            .submit(
                                &session.project(),
                                selection.clone(),
                                workflow.clone(),
                                prompt,
                            )
                            .is_err()
                    {
                        recovery = Some(Recovery::ReadOnly);
                        break;
                    }
                }
            }
            recover(&mut recovered, &unfinished);
        }
        // The compactable context may have dropped the initial assignment
        // or a recent correction. Fetch just those user messages.
        let mut requests = tx.prepare(
            "SELECT event FROM entries WHERE chat=?1 AND sent=1 AND
            (seq=(SELECT min(seq) FROM entries WHERE chat=?1 AND sent=1)
            OR seq IN (SELECT seq FROM entries WHERE chat=?1 AND sent=1 ORDER BY seq DESC LIMIT 8))
            ORDER BY seq",
        )?;
        for event in requests.query_map([&id], |row| row.get::<_, Vec<u8>>(0))? {
            if let Ok(AgentEvent::Sent { prompt, .. }) = serde_json::from_slice(&event?) {
                task.instruction(&prompt);
            }
        }
        drop(requests);
        let mut live = HashSet::new();
        if let Some((run, event)) = replacement {
            ensure!(
                recovery != Some(Recovery::ReadOnly),
                "cannot edit a damaged conversation"
            );
            if let AgentEvent::Sent { prompt, .. } = &event {
                task.instruction(prompt);
            }
            seq += 1;
            tx.execute(
                "INSERT INTO entries(chat,seq,run,at,sent,event) VALUES(?,?,?,?,1,?)",
                params![id, seq, run, now(), serde_json::to_vec(&event)?],
            )?;
            live.insert(run.to_owned());
        }
        let mut chat = Chat {
            recovery,
            session: Uuid::now_v7().to_string(),
            key,
            id,
            task: Arc::new(Mutex::new(task)),
            work: Default::default(),
            head: Mutex::new(Head { seq, live }),
        };
        let snapshot = transcript(&tx, &chat, &chat.head.lock(), None)?;
        // The transcript can contain a draft that never made it into the
        // compactable checkpoint. Match retained prompts from newest to oldest,
        // so repeated corrections stay distinct and compacted turns stay out.
        let mut boundary = messages.len();
        for sent in snapshot.entries.iter().rev() {
            let AgentEvent::Sent { prompt, .. } = &sent.event else {
                continue;
            };
            if sent.seq > checkpoint {
                continue;
            }
            let question = Message::user(prompt.clone());
            let Some(start) = messages[..boundary].iter().rposition(|m| m == &question) else {
                break;
            };
            for (reason, draft) in interruptions(&snapshot.entries, &sent.run)
                .into_iter()
                .rev()
            {
                if !draft.is_empty()
                    && !messages[start + 1..boundary].iter().any(|m| {
                        matches!(m, Message::Assistant(turn) if turn.content.iter()
                        .filter_map(|part| part.as_text()).any(|text| text.contains(&draft)))
                    })
                {
                    messages.insert(boundary, Agent::interrupted(reason, &draft, "", ""));
                }
            }
            boundary = start;
        }
        messages.extend(recovered);
        chat.work
            .get_mut()
            .context
            .record([(messages, Usage::default())]);
        let chat = Arc::new(chat);
        tx.commit()?;
        closing.insert(chat.id.clone(), Arc::downgrade(&chat));
        Ok((chat, snapshot))
    }

    pub fn read(&self, chat: &Chat, before: Option<i64>) -> Result<Transcript> {
        let head = chat.head.lock();
        let mut db = self.db.lock();
        transcript(self.flush_db(&mut db)?, chat, &head, before)
    }

    pub fn record(
        &self,
        chat: &Chat,
        run: &str,
        event: AgentEvent,
        checkpoint: Option<(i64, Context)>,
    ) -> AgentUpdate {
        let mut head = chat.head.lock();
        head.seq += 1;
        match &event {
            AgentEvent::Sent { .. } => {
                head.live.insert(run.to_owned());
            }
            AgentEvent::Event { .. } => (),
            _ => {
                head.live.remove(run);
            }
        }
        let entry = Entry {
            seq: head.seq,
            run: run.to_owned(),
            at: now(),
            event,
        };
        let task = match &entry.event {
            AgentEvent::Event {
                event:
                    Event::Text { .. }
                    | Event::Reasoning { .. }
                    | Event::ToolInput { .. }
                    | Event::ContextUsed { .. },
            } => None,
            _ => {
                let mut task = chat.task.lock();
                if let AgentEvent::Sent { prompt, .. } = &entry.event {
                    task.instruction(prompt);
                }
                Some(task.clone())
            }
        };
        let mut db = self.db.lock();
        db.pending.push_back(Write {
            task,
            chat: chat.id.clone(),
            entry: entry.clone(),
            context: checkpoint,
        });
        let unsaved = self
            .flush_db(&mut db)
            .err()
            .map(|error| format!("{error:#}"));
        AgentUpdate {
            session: chat.session.clone(),
            entry,
            unsaved,
        }
    }
}

fn edit_target(
    db: &Connection,
    source: &Chat,
    target: &str,
    prompt: &str,
) -> Result<(i64, Selection, Option<Workflow>)> {
    ensure!(
        source.recovery != Some(Recovery::ReadOnly),
        "chat is read only"
    );
    let (cut, bytes): (i64, Vec<u8>) = db
        .query_row(
            "SELECT e.seq,e.event FROM entries e JOIN chats c ON c.id=e.chat
         WHERE c.id=? AND c.active=1 AND e.run=? AND e.sent=1",
            params![source.id, target],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .context("the message is no longer in the active chat")?;
    let AgentEvent::Sent {
        selection,
        workflow,
        prompt: original,
        ..
    } = serde_json::from_slice(&bytes)?
    else {
        anyhow::bail!("only user messages can be edited")
    };
    ensure!(
        !prompt.trim().is_empty() && prompt.trim() != original.trim(),
        "enter a changed message"
    );
    Ok((cut, selection, workflow))
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

// Select the matching requests once. A self-join can scan every token of
// a run for each token in it. Only the lower bound applies to event rows:
// a previous request can finish after the next message was sent.
const READ_ENTRIES: &str = "
    SELECT seq,run,at,event FROM entries WHERE chat=?1 AND seq>?2 AND run IN (
        SELECT run FROM entries WHERE chat=?1 AND sent=1 AND seq>?2 AND (?3 IS NULL OR seq<?3)
    ) ORDER BY seq";

fn entries(
    db: &Connection,
    id: &str,
    after: i64,
    before: Option<i64>,
    through: i64,
) -> Result<Vec<Entry>> {
    let mut statement = db.prepare(READ_ENTRIES)?;
    let mut rows = statement.query(params![id, after, before])?;
    let mut entries: Vec<Entry> = Vec::new();
    while let Some(row) = rows.next()? {
        let seq = row.get(0)?;
        let run = row.get_ref(1)?.as_str()?;
        let event = row
            .get_ref(3)?
            .as_blob()
            .ok()
            .and_then(|bytes| serde_json::from_slice(bytes).ok())
            .unwrap_or(AgentEvent::Damaged);
        // Replay adjacent deltas as one chunk, preserving the first timestamp
        // and the final event used to time an interruption. The ledger is intact.
        if seq != through
            && let Some(last) = entries.last_mut()
            && last.run == run
            && let (AgentEvent::Event { event: previous }, AgentEvent::Event { event: next }) =
                (&mut last.event, &event)
        {
            match (previous, next) {
                (Event::Text { delta }, Event::Text { delta: more })
                | (Event::Reasoning { delta }, Event::Reasoning { delta: more }) => {
                    delta.push_str(more);
                    continue;
                }
                (
                    Event::ToolInput { part, delta, .. },
                    Event::ToolInput {
                        part: next,
                        tool: None,
                        delta: more,
                    },
                ) if part == next => {
                    delta.push_str(more);
                    continue;
                }
                _ => {}
            }
        }
        entries.push(Entry {
            seq,
            run: run.to_owned(),
            at: row.get(2)?,
            event,
        });
    }
    Ok(entries)
}

fn transcript(
    db: &Connection,
    chat: &Chat,
    head: &Head,
    before: Option<i64>,
) -> Result<Transcript> {
    let id = &chat.id;
    let model = db.query_row("SELECT model FROM chats WHERE id=?", [id], |row| row.get(0))?;
    let mut statement = db.prepare(
        "SELECT id,title,path FROM chats WHERE project=? AND (id=? OR title IS NOT NULL)
         ORDER BY updated DESC,id DESC",
    )?;
    let mut rows = statement.query(params![chat.key.project, id])?;
    let mut chats = Vec::new();
    while let Some(row) = rows.next()? {
        let path: String = row.get(2)?;
        let moved = (path != chat.key.path).then_some(path);
        if moved
            .as_ref()
            .is_some_and(|p| Path::new(p).try_exists().unwrap_or(true))
        {
            continue;
        }
        chats.push(ChatInfo {
            id: row.get(0)?,
            title: row.get(1)?,
            moved,
        });
    }
    let after: Option<i64> = db.query_row(
        "SELECT seq FROM entries WHERE chat=? AND sent=1 AND (?2 IS NULL OR seq<?2) ORDER BY seq DESC LIMIT 1 OFFSET ?3",
        params![id, before, PAGE], |row| row.get(0),
    ).optional()?;
    Ok(Transcript {
        session: chat.session.clone(),
        recovery: chat.recovery,
        id: id.clone(),
        model,
        chats,
        entries: entries(db, id, after.unwrap_or_default(), before, head.seq)?,
        live: head.live.iter().cloned().collect(),
        older: after.is_some(),
        through: head.seq,
    })
}

/// A retry starts a fresh draft. Between tool calls, keep the last one
/// until another actually starts, just as the live Agent does.
fn interruptions(entries: &[Entry], run: &str) -> Vec<(&'static str, String)> {
    let mut drafts = Vec::new();
    let mut draft = String::new();
    let mut new_call = false;
    let mut reason = "The application closed before generation finished.";
    for entry in entries.iter().filter(|entry| entry.run == run) {
        match &entry.event {
            AgentEvent::Event {
                event: Event::Reasoning { delta },
            } => {
                if new_call && !delta.is_empty() {
                    draft.clear();
                    new_call = false;
                }
                draft.push_str(delta);
            }
            AgentEvent::Event {
                event: Event::ContextUsed { .. } | Event::ToolFinished { .. },
            } => new_call = true,
            AgentEvent::Event {
                event: Event::Continuing { .. },
            } => {
                drafts.push(("The output limit was reached.", std::mem::take(&mut draft)));
            }
            AgentEvent::Completed { .. } => return drafts,
            AgentEvent::Stopped => reason = "Generation was stopped.",
            AgentEvent::OutputLimit => reason = "The output limit was reached.",
            AgentEvent::Failed { .. } => reason = "The request failed.",
            AgentEvent::Repetition => reason = "Repeated calls were stopped.",
            AgentEvent::ReviewPaused => {
                reason = "Review paused without progress. Resume at the unfinished batch."
            }
            _ => {}
        }
    }
    drafts.push((reason, draft));
    drafts
}

/// Store the text of a broken exchange as an explicitly unfinished note.
/// A partly streamed tool invocation is never model history or an instruction.
fn recover(turns: &mut Vec<Message>, entries: &[Entry]) {
    for sent in entries {
        let AgentEvent::Sent { prompt, .. } = &sent.event else {
            continue;
        };
        turns.push(Message::user(prompt.clone()));
        let mut drafts = interruptions(entries, &sent.run).into_iter();
        let mut text = String::new();
        let mut completed = None;
        let mut pending = BTreeMap::new();
        let mut receipts = String::new();
        for entry in entries.iter().filter(|e| e.run == sent.run) {
            match &entry.event {
                AgentEvent::Completed { answer } => completed = Some(answer),
                AgentEvent::Event {
                    event: Event::Continuing { .. },
                } => {
                    if let Some((reason, draft)) = drafts.next() {
                        turns.push(Agent::interrupted(reason, &draft, &text, &receipts));
                        text.clear();
                        receipts.clear();
                    }
                }
                AgentEvent::Event {
                    event: Event::Revisited { blocks },
                } => {
                    receipts.push_str(&format!("\nRevisited blocks: {blocks}"));
                }
                AgentEvent::Event {
                    event: Event::Text { delta },
                } => text.push_str(delta),
                AgentEvent::Event {
                    event:
                        Event::ToolStarted {
                            call,
                            tool,
                            arguments,
                        },
                } => {
                    pending.insert(call, (tool, arguments));
                }
                AgentEvent::Event {
                    event:
                        Event::ToolFinished {
                            call,
                            tool,
                            result,
                            error,
                        },
                } => {
                    pending.remove(call);
                    if let Some(error) = error {
                        receipts.push_str(&format!("\n{tool} failed: {error}"));
                    } else if let Some(value) = result
                        && !matches!(
                            tool.as_str(),
                            "get_texts" | "get_page" | "get_project" | "get_layer" | "view"
                        )
                    {
                        receipts.push_str(&format!("\n{tool} returned {value}"));
                    }
                }
                _ => (),
            }
        }
        for (tool, args) in pending.values() {
            receipts.push_str(&format!(
                "\nUnconfirmed {tool} {args}. Check current state. Never repeat automatically."
            ));
        }
        if let Some(answer) = completed {
            turns.push(Message::assistant(format!("{answer}{receipts}")));
        } else if let Some((reason, draft)) = drafts.next() {
            turns.push(Agent::interrupted(reason, &draft, &text, &receipts));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send(history: &History, chat: &Chat, run: &str) -> i64 {
        let sent = history.record(
            chat,
            run,
            AgentEvent::Sent {
                prompt: run.into(),
                model: "test/local".into(),
                selection: Selection::default(),
                workflow: None,
            },
            None,
        );
        assert!(sent.unsaved.is_none());
        sent.entry.seq
    }

    fn chapter(path: &Path, count: usize) -> Session {
        use serde_json::json;
        let mut session = Session::create(path, Default::default()).unwrap();
        let mut ops = Vec::new();
        for n in 1..=count {
            let page = format!("$p{n}");
            ops.push(
                json!({"op":"add_page","id":page,"index":n-1,"size":{"width":100,"height":100}}),
            );
            ops.push(json!({
                "op":"add_layer","page":page,"index":0,
                "layer":{"kind":"block","source":{"content":[{"insert":format!("Line {n}")}]}}
            }));
        }
        session
            .apply(serde_json::from_value(json!({"label":"chapter","ops":ops})).unwrap())
            .unwrap();
        session
    }

    #[tokio::test]
    async fn unfinished_review_restores_its_stage_and_decisions_but_an_edit_rolls_them_back() {
        use koharu_agent::{ReviewStage, Tools};
        use koharu_pipeline::Pipeline;
        use koharu_renderer::Renderer;
        use rig_core::test_utils::{MockCompletionModel, MockStreamEvent as Stream};
        use serde_json::json;
        use tokio_util::sync::CancellationToken;

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("chapter.khr");
        let db = dir.path().join("agent.sqlite3");
        let pipeline = Pipeline::new(Default::default());
        {
            let history = Arc::new(History::new(db.clone()));
            let mut session = chapter(&file, 3);
            let scene = session.project();
            let page = scene.pages().next().unwrap().id;
            let block = scene.story(page).unwrap()[0];
            session
                .apply(koharu_scene::Edit {
                    label: "Translate".into(),
                    ops: vec![koharu_scene::Op::SetText {
                        layer: block.into(),
                        text: "Captain".into(),
                    }],
                })
                .unwrap();
            let (chat, _) = history.open(&session, Open::Current).unwrap();
            let selection = Selection {
                layers: vec![block],
                ..Default::default()
            };
            let workflow = Some(Workflow::Fluency {
                direct_model: Some("test/local".into()),
            });
            chat.task
                .lock()
                .submit(
                    &session.project(),
                    selection.clone(),
                    workflow.clone(),
                    "Polish",
                )
                .unwrap();
            let sent = history.record(
                &chat,
                "original",
                AgentEvent::Sent {
                    prompt: "Polish".into(),
                    model: "test/local".into(),
                    selection,
                    workflow,
                },
                None,
            );
            assert!(sent.unsaved.is_none());
            let tools = Tools::new(
                Arc::new(Mutex::new(session)),
                pipeline.clone(),
                Renderer::new(),
            )
            .for_chat(chat.task.clone());
            let model = MockCompletionModel::from_stream_turns([
                vec![
                    Stream::tool_call("1", "get_project", json!({"scope":"selection"})),
                    Stream::final_response_with_default_usage(),
                ],
                vec![
                    Stream::tool_call("2", "get_texts", json!({})),
                    Stream::final_response_with_default_usage(),
                ],
                vec![
                    Stream::tool_call(
                        "3",
                        "defer_decision",
                        json!({"block":"b1","question":"Rank or title?","candidate":"Commander"}),
                    ),
                    Stream::final_response_with_default_usage(),
                ],
                vec![
                    Stream::tool_call("4", "mark_reviewed", json!({"reviewed":[[1,1]]})),
                    Stream::final_response_with_default_usage(),
                ],
            ]);
            let mut agent = Agent::new(
                tools,
                Tools::panel_toolset(),
                model.erase(),
                Context::default(),
            );
            let stop = CancellationToken::new();
            let result = agent.run("Polish",stop.clone(),{
                let history = history.clone();
                let chat = chat.clone();
                move |event| {
                    if matches!(&event, Event::ToolFinished {tool, error: None,..} if tool=="mark_reviewed") {
                        stop.cancel();
                    }
                    assert!(history.record(&chat,"original",AgentEvent::Event{event},None).unsaved.is_none());
                }
            }).await;
            assert!(result.is_err());
            // A second message was saved before the first request settled.
            // Simulate process exit before either terminal checkpoint.
            let sent = history.record(
                &chat,
                "correction",
                AgentEvent::Sent {
                    prompt: "Reconcile now".into(),
                    model: "test/local".into(),
                    selection: Selection::default(),
                    workflow: Some(Workflow::Resume {
                        stage: Some(ReviewStage::Reconciliation),
                        direct_model: Some("test/local".into()),
                    }),
                },
                None,
            );
            assert!(sent.unsaved.is_none());
        }
        let history = History::new(db);
        let session = Arc::new(Mutex::new(
            Session::open(&file, Default::default()).unwrap(),
        ));
        let (original, snapshot) = history.open(&session.lock(), Open::Current).unwrap();
        assert!(snapshot.live.is_empty());
        let progress = |chat: &Chat| {
            json!(
                Tools::new(session.clone(), pipeline.clone(), Renderer::new())
                    .for_chat(chat.task.clone())
                    .review_progress()
                    .unwrap()
            )
        };
        let prior = progress(&original);
        assert_eq!(prior["total"], 1);
        assert_eq!(prior["editorial"]["direct_model"], "test/local");
        assert_eq!(prior["reviewed"], json!([[1, 1]]));
        assert_eq!(prior["editorial"]["stage"], "reconciliation");
        assert_eq!(prior["editorial"]["decisions"][0]["candidate"], "Commander");
        let (branch, _) = history
            .open(
                &session.lock(),
                Open::Edit {
                    source: &original,
                    target: "original",
                    run: "replacement",
                    prompt: "Polish with different names",
                    model: "test/local",
                },
            )
            .unwrap();
        let fresh = progress(&branch);
        assert_eq!(fresh["total"], 3);
        assert_eq!(fresh["reviewed"], json!([]));
        assert_eq!(fresh["editorial"]["stage"], "editorial");
        assert_eq!(fresh["editorial"]["decisions"], json!([]));
        assert_eq!(progress(&original), prior);
    }

    #[tokio::test]
    async fn review_resumes_after_reopening_the_file_with_a_different_model() {
        use koharu_agent::{Agent, Tools};
        use koharu_pipeline::{Pipeline, PipelineConfig};
        use koharu_renderer::Renderer;
        use rig_core::test_utils::{
            MockCompletionModel, MockStreamEvent as Stream, sent_documents,
        };
        use serde_json::json;
        use tokio_util::sync::CancellationToken;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("chapter.khr");
        let db = dir.path().join("agent.sqlite3");
        let pipeline = Pipeline::new(PipelineConfig::default());
        let (chat_id, through) = {
            let history = Arc::new(History::new(db.clone()));
            let session = chapter(&file, 60);
            let (chat, _) = history.open(&session, Open::Current).unwrap();
            chat.task
                .lock()
                .begin(&session.project(), Selection::default())
                .unwrap();
            let sent = send(&history, &chat, "Review the chapter");
            let tools = Tools::new(
                Arc::new(Mutex::new(session)),
                pipeline.clone(),
                Renderer::new(),
            )
            .for_chat(chat.task.clone())
            .journal({
                let history = history.clone();
                let chat = chat.clone();
                move |scene, pages, task, value| {
                    history.prepare(&chat, "Review the chapter", scene, pages, task, value)
                }
            });
            let ops: Vec<_> = (1..=5)
                .map(|n| {
                    json!({
                        "op":"set_text","layer":format!("b{n}"),"text":format!("Revised {n}")
                    })
                })
                .collect();
            let model = MockCompletionModel::from_stream_turns([
                vec![
                    Stream::tool_call("1", "get_texts", json!({})),
                    Stream::final_response_with_default_usage(),
                ],
                vec![
                    Stream::tool_call("2", "edit", json!({"label":"first five","ops":ops})),
                    Stream::final_response_with_default_usage(),
                ],
                vec![
                    Stream::tool_call("3", "mark_reviewed", json!({"reviewed":[[1,15]]})),
                    Stream::final_response_with_default_usage(),
                ],
            ]);
            let mut agent = Agent::new(
                tools.clone(),
                Tools::panel_toolset(),
                model.erase(),
                Context::default(),
            );
            let stop = CancellationToken::new();
            let result = agent
                .run("Review the chapter", stop.clone(), {
                    let history = history.clone();
                    let chat = chat.clone();
                    move |event| {
                        if matches!(&event, Event::ToolFinished {
                        tool, result: Some(_), error: None, ..
                    } if tool == "mark_reviewed")
                        {
                            stop.cancel();
                        }
                        let update = history.record(
                            &chat,
                            "Review the chapter",
                            AgentEvent::Event { event },
                            None,
                        );
                        assert!(update.unsaved.is_none());
                    }
                })
                .await;
            assert!(result.is_err());
            let end = history.record(
                &chat,
                "Review the chapter",
                AgentEvent::Stopped,
                Some((sent, agent.context().clone())),
            );
            assert!(end.unsaved.is_none());
            assert_eq!(tools.session().lock().history().current, 2);
            (chat.id.clone(), end.entry.seq)
        };
        let history = History::new(db);
        let session = Session::open(&file, Default::default()).unwrap();
        let (chat, snapshot) = history.open(&session, Open::Current).unwrap();
        assert_eq!(chat_id, snapshot.id);
        assert_eq!(snapshot.through, through);
        assert_eq!(snapshot.entries.last().unwrap().seq, through);
        assert_eq!(
            snapshot
                .entries
                .iter()
                .filter(|entry| matches!(
                    entry.event,
                    AgentEvent::Event {
                        event: Event::ToolFinished { .. }
                    }
                ))
                .count(),
            3
        );
        assert!(snapshot.live.is_empty());
        assert!(snapshot.recovery.is_none());
        chat.task
            .lock()
            .begin(&session.project(), Selection::default())
            .unwrap();
        let scene = session.project();
        let id = scene.story(scene.pages().nth(7).unwrap().id).unwrap()[0];
        let tools = Tools::new(Arc::new(Mutex::new(session)), pipeline, Renderer::new())
            .for_chat(chat.task.clone());
        let model = MockCompletionModel::from_stream_turns([vec![
            Stream::text("Continuing."),
            Stream::final_response_with_default_usage(),
        ]]);
        let mut agent = Agent::new(
            tools.clone(),
            Tools::panel_toolset(),
            model.clone().erase(),
            chat.work.lock().await.context.clone(),
        );
        agent
            .run("continue", CancellationToken::new(), |_| {})
            .await
            .unwrap();
        let document = sent_documents(&model.requests()[0]);
        let project: Value = serde_json::from_str(&document[0].1).unwrap();
        let status = &project["task"]["progress"];
        assert_eq!(status["reviewed"], json!([[1, 15]]));
        assert_eq!(status["remaining"], json!([[16, 60]]));
        assert_eq!(status["confirmed"].as_array().unwrap().len(), 5);
        assert_eq!(tools.session().lock().history().current, 0);
        assert!(format!("{:?}", model.requests()[0].chat_history).contains("Review the chapter"));
        let edit =
            json!({"label":"manual","ops":[{"op":"set_text","layer":id,"text":"Correction"}]});
        tools
            .session()
            .lock()
            .apply(serde_json::from_value(edit).unwrap())
            .unwrap();
        assert_eq!(
            tools.context().unwrap()["task"]["progress"]["remaining"],
            json!([[8, 8], [16, 60]])
        );
        let (second, _) = history.open(&tools.session().lock(), Open::New).unwrap();
        assert!(
            tools
                .clone()
                .for_chat(second.task.clone())
                .review_progress()
                .unwrap()
                .is_none()
        );
        let (restored, previous) = history
            .open(&tools.session().lock(), Open::Select(chat_id))
            .unwrap();
        assert_eq!(previous.through, through);
        assert_eq!(
            serde_json::to_value(previous.entries).unwrap(),
            serde_json::to_value(snapshot.entries).unwrap()
        );

        // A later review advances progress. Editing that request must keep
        // the earlier work, the user's manual correction and the send selection.
        let tools = tools.for_chat(restored.task.clone());
        let scene = tools.session().lock().project();
        let page = scene.pages().nth(7).unwrap().id;
        let selection = Selection {
            page: Some(page),
            pages: vec![page],
            ..Default::default()
        };
        restored
            .task
            .lock()
            .begin(&scene, selection.clone())
            .unwrap();
        let sent = history.record(
            &restored,
            "later",
            AgentEvent::Sent {
                prompt: "Review the next page".into(),
                model: "local".into(),
                selection,
                workflow: None,
            },
            None,
        );
        let model = MockCompletionModel::from_stream_turns([
            vec![
                Stream::tool_call("read", "get_texts", json!({"start":16,"end":16})),
                Stream::final_response_with_default_usage(),
            ],
            vec![
                Stream::tool_call("review", "mark_reviewed", json!({"reviewed":[[16,16]]})),
                Stream::final_response_with_default_usage(),
            ],
            vec![
                Stream::text("Done."),
                Stream::final_response_with_default_usage(),
            ],
        ]);
        let mut agent = Agent::new(
            tools.clone(),
            Tools::panel_toolset(),
            model.erase(),
            restored.work.lock().await.context.clone(),
        );
        let answer = agent
            .run("Review the next page", CancellationToken::new(), |_| {})
            .await
            .unwrap();
        let end = history.record(
            &restored,
            "later",
            AgentEvent::Completed { answer },
            Some((sent.entry.seq, agent.context().clone())),
        );
        assert!(end.unsaved.is_none());
        assert_eq!(
            tools.context().unwrap()["task"]["progress"]["remaining"],
            json!([[8, 8], [17, 60]])
        );
        let revision = tools.session().lock().history().current;
        let (edited, _) = history
            .open(
                &tools.session().lock(),
                Open::Edit {
                    source: &restored,
                    target: "later",
                    run: "retry",
                    model: "local",
                    prompt: "Reconsider the selected page",
                },
            )
            .unwrap();
        let revised = tools
            .clone()
            .for_chat(edited.task.clone())
            .context()
            .unwrap();
        assert_eq!(
            revised["task"]["progress"]["remaining"],
            json!([[8, 8], [16, 60]])
        );
        assert_eq!(revised["task"]["selection_at_send"]["page"], "p8");
        assert_eq!(tools.session().lock().history().current, revision);
    }

    #[tokio::test]
    async fn a_crash_between_project_and_receipt_checks_the_project_without_replay() {
        use koharu_agent::Tools;
        use koharu_pipeline::{Pipeline, PipelineConfig};
        use koharu_renderer::Renderer;
        use serde_json::json;
        for mode in ["applied", "manual", "before_commit", "full"] {
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("project.khr");
            let db = dir.path().join("history.sqlite");
            {
                let history = Arc::new(History::new(db.clone()));
                let session = chapter(&file, 1);
                let scene = session.project();
                let id = scene.story(scene.pages().next().unwrap().id).unwrap()[0];
                let (chat, _) = history.open(&session, Open::Current).unwrap();
                chat.task
                    .lock()
                    .begin(&scene, Selection::default())
                    .unwrap();
                send(&history, &chat, "edit");
                let tools = Tools::new(
                    Arc::new(Mutex::new(session)),
                    Pipeline::new(PipelineConfig::default()),
                    Renderer::new(),
                )
                .for_chat(chat.task.clone())
                .journal({
                    let history = history.clone();
                    let chat = chat.clone();
                    move |scene, pages, task, value| {
                        history.prepare(&chat, "edit", scene, pages, task, value)?;
                        // The journal committed but the project transaction
                        // did not survive the interruption.
                        ensure!(mode != "before_commit", "interrupted");
                        Ok(())
                    }
                });
                Tools::panel_toolset()
                    .execute("get_texts", "{}", &mut tools.tool_context())
                    .await
                    .into_result()
                    .unwrap();
                let args =
                    json!({"label":"fix","ops":[{"op":"set_text","layer":"b1","text":"Revised"}]});
                history.record(
                    &chat,
                    "edit",
                    AgentEvent::Event {
                        event: Event::ToolStarted {
                            call: 3,
                            tool: "edit".into(),
                            arguments: args,
                        },
                    },
                    None,
                );
                let change = |text| {
                    serde_json::from_value(
                        json!({"label":"fix","ops":[{"op":"set_text","layer":id,"text":text}]}),
                    )
                    .unwrap()
                };
                if mode == "full" {
                    history.db.lock().connection.as_ref().unwrap().execute_batch(
                        "CREATE TRIGGER refuse BEFORE INSERT ON intents BEGIN SELECT RAISE(ABORT, 'full'); END;"
                    ).unwrap();
                    assert!(
                        tools
                            .apply(&mut tools.session().lock(), change("Revised"))
                            .is_err()
                    );
                    assert_eq!(tools.session().lock().history().current, 1);
                    continue;
                }
                let applied = tools.apply(&mut tools.session().lock(), change("Revised"));
                if mode == "before_commit" {
                    assert!(applied.is_err());
                    assert_eq!(tools.session().lock().history().current, 1);
                } else {
                    applied.unwrap();
                }
                if mode == "manual" {
                    tools.session().lock().apply(change("Manual")).unwrap();
                }
                // Deliberately no ToolFinished. The next process has no undo stack.
            }
            let history = History::new(db);
            let session = Session::open(&file, Default::default()).unwrap();
            let (chat, restored) = history.open(&session, Open::Current).unwrap();
            assert_eq!(restored.entries.len(), 3);
            let AgentEvent::Event {
                event:
                    Event::ToolFinished {
                        call: 3,
                        result,
                        error,
                        ..
                    },
            } = &restored.entries[2].event
            else {
                panic!("missing receipt")
            };
            assert_eq!(error.is_none(), mode == "applied");
            if mode == "applied" {
                assert_eq!(result.as_ref().unwrap()["verified_on_reopen"], true);
            }
            assert_eq!(session.history().current, 0);
            let context = format!("{:?}", chat.work.lock().await.context.messages());
            assert!(context.contains(if mode == "applied" {
                "verified_on_reopen"
            } else {
                "Unconfirmed"
            }));
            assert_eq!(
                history
                    .open(&session, Open::Current)
                    .unwrap()
                    .1
                    .entries
                    .len(),
                3
            );
        }
    }

    #[tokio::test]
    async fn checkpoint_damage_never_replaces_a_transcript_with_an_empty_chat() {
        let dir = tempfile::tempdir().unwrap();
        let session = chapter(&dir.path().join("chapter.khr"), 1);
        let history = History::new(dir.path().join("chat.sqlite"));
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        let sent = send(&history, &chat, "check names");
        let mut context = Context::default();
        context.record([(
            vec![Message::user("check names"), Message::assistant("Reviewed")],
            Usage::default(),
        )]);
        history.record(
            &chat,
            "check names",
            AgentEvent::Completed {
                answer: "Reviewed".into(),
            },
            Some((sent, context)),
        );
        let damage = |sql| {
            history
                .db
                .lock()
                .connection
                .as_ref()
                .unwrap()
                .execute_batch(sql)
                .unwrap()
        };
        damage("UPDATE chats SET task=x'00'");
        let (rebuilt, saved) = history.open(&session, Open::Current).unwrap();
        assert_eq!(saved.recovery, Some(Recovery::Rebuilt));
        assert_eq!(saved.entries.len(), 2);
        assert!(format!("{:?}", rebuilt.work.lock().await.context.messages()).contains("Reviewed"));
        damage("UPDATE chats SET context=x'00'");
        let (limited, saved) = history.open(&session, Open::Current).unwrap();
        assert_eq!(saved.recovery, Some(Recovery::ReadOnly));
        assert_eq!(saved.entries.len(), 2);
        assert_eq!(saved.id, chat.id);
        assert!(format!("{:?}", limited.work.lock().await.context.messages()).contains("Reviewed"));
    }

    #[tokio::test]
    async fn reopen_offline_after_an_abrupt_exit_keeps_the_stream_and_confirmed_work() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.sqlite");
        let session = Session::create(dir.path().join("chapter.khr"), Default::default()).unwrap();
        let history = History::new(path.clone());
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        let first = send(&history, &chat, "early instruction");
        let mut compacted = Context::default();
        compacted.record([(vec![Message::user("Earlier summary")], Usage::default())]);
        history.record(
            &chat,
            "early instruction",
            AgentEvent::Failed {
                error: "finish_reason=Length".into(),
            },
            Some((first, compacted)),
        );
        send(&history, &chat, "review");
        for event in [
            Event::Reasoning {
                delta: "thinking".into(),
            },
            Event::ToolStarted {
                call: 1,
                tool: "edit".into(),
                arguments: serde_json::json!({"label":"fix"}),
            },
            Event::ToolFinished {
                call: 1,
                tool: "edit".into(),
                result: Some(serde_json::json!({"changed":["b1"]})),
                error: None,
            },
            Event::Reasoning {
                delta: "draft before cutoff".into(),
            },
            Event::Continuing {
                attempt: 1,
                limit: 4,
            },
            Event::Reasoning {
                delta: "draft before crash".into(),
            },
            Event::Text {
                delta: "partial reply".into(),
            },
            Event::ToolInput {
                part: 0,
                tool: Some("edit".into()),
                delta: "unfinished arguments".into(),
            },
        ] {
            history.record(&chat, "review", AgentEvent::Event { event }, None);
        }
        drop(history);
        let history = History::new(path);
        let (reopened, snapshot) = history.open(&session, Open::Current).unwrap();
        assert_eq!(snapshot.id, chat.id);
        assert!(snapshot.live.is_empty());
        assert_eq!(snapshot.entries.len(), 11);
        assert!(
            matches!(&snapshot.entries[1].event, AgentEvent::Failed { error } if error.contains("Length"))
        );
        let working = format!("{:?}", reopened.work.lock().await.context.messages());
        for text in [
            "Earlier summary",
            "draft before cutoff",
            "draft before crash",
            "partial reply",
            "b1",
        ] {
            assert_eq!(working.matches(text).count(), 1, "{working}");
        }
        assert!(!working.contains("unfinished arguments"));
        assert!(working.contains("application closed"));
        let (new, fresh) = history.open(&session, Open::New).unwrap();
        assert!(fresh.entries.is_empty());
        assert_ne!(new.id, chat.id);
        let (_, previous) = history
            .open(&session, Open::Select(chat.id.clone()))
            .unwrap();
        assert_eq!(previous.entries.len(), 11);
    }

    #[tokio::test]
    async fn retained_drafts_follow_their_own_request_once_and_obey_message_edits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.sqlite");
        let session = chapter(&dir.path().join("chapter.khr"), 1);
        let history = History::new(path.clone());
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        chat.task
            .lock()
            .begin(&session.project(), Selection::default())
            .unwrap();
        let mut context = Context::default();
        for (run, draft) in [("one", "first proposal"), ("two", "second proposal")] {
            let sent = history.record(
                &chat,
                run,
                AgentEvent::Sent {
                    prompt: "continue".into(),
                    model: "local".into(),
                    selection: Selection::default(),
                    workflow: None,
                },
                None,
            );
            history.record(
                &chat,
                run,
                AgentEvent::Event {
                    event: Event::Reasoning {
                        delta: draft.into(),
                    },
                },
                None,
            );
            history.record(
                &chat,
                run,
                AgentEvent::Event {
                    event: Event::ContextUsed { tokens: Some(1024) },
                },
                None,
            );
            // Only the second checkpoint already includes its unfinished work.
            let note = if run == "one" {
                Message::assistant("The request failed.")
            } else {
                Agent::interrupted("Generation was stopped.", draft, "", "")
            };
            context.record([(vec![Message::user("continue"), note], Usage::default())]);
            let event = if run == "one" {
                AgentEvent::Failed {
                    error: "output limit".into(),
                }
            } else {
                AgentEvent::Stopped
            };
            let end = history.record(&chat, run, event, Some((sent.entry.seq, context.clone())));
            assert!(end.unsaved.is_none());
        }
        drop(history);
        let history = History::new(path);
        let (restored, _) = history.open(&session, Open::Current).unwrap();
        let working = format!("{:?}", restored.work.lock().await.context.messages());
        assert_eq!(working.matches("first proposal").count(), 1);
        assert_eq!(working.matches("second proposal").count(), 1);
        assert!(working.find("first proposal").unwrap() < working.rfind("continue").unwrap());
        let (edited, _) = history
            .open(
                &session,
                Open::Edit {
                    source: &restored,
                    target: "two",
                    run: "replacement",
                    prompt: "change direction",
                    model: "local",
                },
            )
            .unwrap();
        let working = format!("{:?}", edited.work.lock().await.context.messages());
        assert_eq!(working.matches("first proposal").count(), 1);
        assert!(!working.contains("second proposal"));
    }

    #[test]
    fn history_selection_is_atomic_and_projects_with_matching_ids_stay_isolated() {
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("a.khr");
        let moved = dir.path().join("b.khr");
        let first = Session::create(&original, Default::default()).unwrap();
        let history = History::new(dir.path().join("chat.sqlite"));
        let (chat, _) = history.open(&first, Open::Current).unwrap();
        send(&history, &chat, "instruction");
        drop(first);
        std::fs::copy(&original, &moved).unwrap();
        let copy_session = Session::open(&moved, Default::default()).unwrap();
        let (_, copy) = history.open(&copy_session, Open::Current).unwrap();
        assert!(copy.entries.is_empty());
        assert!(
            history
                .open(&copy_session, Open::Select(chat.id.clone()))
                .is_err()
        );
        let id = chat.id.clone();
        drop(chat);
        drop(copy_session);
        let relocated = dir.path().join("relocated.khr");
        std::fs::rename(&original, &relocated).unwrap();
        let reopened = Session::open(&relocated, Default::default()).unwrap();
        let (_, snapshot) = history.open(&reopened, Open::Current).unwrap();
        assert!(
            snapshot
                .chats
                .iter()
                .any(|info| info.moved.is_some() && info.id == id)
        );
        let (_, restored) = history.open(&reopened, Open::Select(id.clone())).unwrap();
        assert_eq!(restored.entries.len(), 1);
        history.db.lock().connection.as_ref().unwrap().execute_batch(
            "CREATE TRIGGER refuse BEFORE INSERT ON chats BEGIN SELECT RAISE(ABORT, 'full'); END;"
        ).unwrap();
        assert!(history.open(&reopened, Open::New).is_err());
        assert_eq!(history.open(&reopened, Open::Current).unwrap().1.id, id);
    }

    #[tokio::test]
    async fn editing_a_correction_keeps_the_prior_turn_including_its_late_receipt() {
        let dir = tempfile::tempdir().unwrap();
        let session = chapter(&dir.path().join("chapter.khr"), 3);
        let path = dir.path().join("chat.sqlite");
        let history = History::new(path.clone());
        let (original, _) = history.open(&session, Open::Current).unwrap();
        let scene = session.project();
        let pages = scene.pages().map(|p| p.id).collect::<Vec<_>>();
        let selected = Selection {
            page: Some(pages[1]),
            pages: vec![pages[1]],
            ..Default::default()
        };
        original
            .task
            .lock()
            .begin(&scene, Selection::default())
            .unwrap();
        let first = send(&history, &original, "keep");
        assert!(history.check_edit(&original, "missing", "new").is_err());
        assert!(history.check_edit(&original, "keep", "  keep  ").is_err());
        assert!(history.check_edit(&original, "keep", "  ").is_err());
        history.check_edit(&original, "keep", "new").unwrap();
        let second = history
            .record(
                &original,
                "replace",
                AgentEvent::Sent {
                    prompt: "obsolete".into(),
                    model: "old".into(),
                    selection: selected.clone(),
                    workflow: None,
                },
                None,
            )
            .entry
            .seq;
        let mut context = Context::default();
        context.record([(
            vec![
                Message::user("keep"),
                Message::assistant("prior model memory"),
            ],
            Usage::default(),
        )]);
        let late = history.record(
            &original,
            "keep",
            AgentEvent::Stopped,
            Some((first, context.clone())),
        );
        assert!(late.unsaved.is_none());
        original
            .task
            .lock()
            .begin(&scene, selected.clone())
            .unwrap();
        context.record([(
            vec![
                Message::user("obsolete"),
                Message::assistant("discarded reply"),
            ],
            Usage::default(),
        )]);
        let end = history.record(
            &original,
            "replace",
            AgentEvent::Completed {
                answer: "discarded reply".into(),
            },
            Some((second, context)),
        );
        assert!(end.unsaved.is_none());
        send(&history, &original, "later instruction");
        history.record(
            &original,
            "later instruction",
            AgentEvent::OutputLimit,
            None,
        );
        let revision = session.history().current;
        let (branch, saved) = history
            .open(
                &session,
                Open::Edit {
                    source: &original,
                    target: "replace",
                    run: "revised",
                    prompt: "new question",
                    model: "new/local",
                },
            )
            .unwrap();
        assert_ne!(saved.id, original.id);
        assert_ne!(saved.session, original.session);
        assert_eq!(saved.live, ["revised"]);
        assert_eq!(saved.entries.len(), 3);
        assert_eq!(saved.entries[1].seq, late.entry.seq);
        assert!(
            matches!(&saved.entries[2].event,AgentEvent::Sent{prompt,model,selection,..} if prompt=="new question" && model=="new/local" && *selection==selected)
        );
        let messages = format!("{:?}", branch.work.lock().await.context.messages());
        assert!(messages.contains("prior model memory"));
        for absent in [
            "obsolete",
            "discarded reply",
            "later instruction",
            "new question",
        ] {
            assert!(!messages.contains(absent), "{messages}");
        }
        assert_eq!(session.history().current, revision);
        assert_eq!(
            history
                .db
                .lock()
                .connection
                .as_ref()
                .unwrap()
                .query_row("SELECT count(*) FROM message_bodies", [], |row| row
                    .get::<_, i64>(0))
                .unwrap(),
            4
        );
        // Crash after acceptance but before the first streamed response.
        drop(history);
        let history = History::new(path);
        let (active, restored) = history.open(&session, Open::Current).unwrap();
        assert_eq!(restored.id, saved.id);
        let messages = format!("{:?}", active.work.lock().await.context.messages());
        assert_eq!(messages.matches("new question").count(), 1);
        assert!(!messages.contains("obsolete"));
        let (_, untouched) = history
            .open(&session, Open::Select(original.id.clone()))
            .unwrap();
        assert_eq!(untouched.entries.len(), 6);
        assert!(
            matches!(&untouched.entries[3].event,AgentEvent::Completed{answer} if answer=="discarded reply")
        );
    }

    #[tokio::test]
    async fn editing_an_older_page_is_atomic_and_never_inherits_the_tail() {
        let dir = tempfile::tempdir().unwrap();
        let history = History::new(dir.path().join("chat.sqlite"));
        let session = chapter(&dir.path().join("chapter.khr"), 1);
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        for i in 0..=PAGE + 1 {
            let run = format!("old {i}");
            send(&history, &chat, &run);
            history.record(
                &chat,
                &run,
                AgentEvent::Completed {
                    answer: format!("answer {i}"),
                },
                None,
            );
        }
        assert!(history.read(&chat, None).unwrap().older);
        let edit = |target| {
            history.open(
                &session,
                Open::Edit {
                    source: &chat,
                    target,
                    run: "new",
                    prompt: "rewrite",
                    model: "chosen",
                },
            )
        };
        assert!(edit("missing").is_err());
        history.db.lock().connection.as_ref().unwrap().execute_batch(
            "CREATE TRIGGER disk_full BEFORE INSERT ON entries WHEN new.run='new' BEGIN SELECT RAISE(ABORT,'disk full'); END;"
        ).unwrap();
        assert!(edit("old 1").is_err());
        assert_eq!(history.open(&session, Open::Current).unwrap().1.id, chat.id);
        history
            .db
            .lock()
            .connection
            .as_ref()
            .unwrap()
            .execute_batch("DROP TRIGGER disk_full")
            .unwrap();
        let (branch, snapshot) = edit("old 1").unwrap();
        assert_eq!(snapshot.chats.len(), 2);
        assert_eq!(snapshot.entries.len(), 3);
        let context = format!("{:?}", branch.work.lock().await.context.messages());
        assert!(context.contains("answer 0"));
        assert!(!context.contains("old 1"));
        assert_eq!(snapshot.recovery, Some(Recovery::Rebuilt));
        assert!(edit("old 0").is_err());
        history.record(&branch, "new", AgentEvent::Stopped, None);
        let (empty, snapshot) = history
            .open(
                &session,
                Open::Edit {
                    source: &branch,
                    target: "old 0",
                    run: "another",
                    prompt: "restart",
                    model: "chosen",
                },
            )
            .unwrap();
        assert_eq!(snapshot.entries.len(), 1);
        assert!(empty.work.lock().await.context.messages().is_empty());
        assert_eq!(snapshot.chats.len(), 3);
    }

    #[test]
    fn long_streams_reopen_without_rescanning_the_run_for_every_token() {
        let dir = tempfile::tempdir().unwrap();
        let history = History::new(dir.path().join("chat.sqlite"));
        let session = Session::create(dir.path().join("chapter.khr"), Default::default()).unwrap();
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        send(&history, &chat, "review");
        let push = |event| {
            let update = history.record(&chat, "review", AgentEvent::Event { event }, None);
            assert!(update.unsaved.is_none());
            update.entry
        };
        for _ in 0..1024 {
            push(Event::Reasoning {
                delta: "考".into()
            });
        }
        for (part, tool, delta) in [
            (0, Some("view"), "{"),
            (0, None, "}"),
            (1, Some("edit"), "{"),
        ] {
            push(Event::ToolInput {
                part,
                tool: tool.map(str::to_owned),
                delta: delta.into(),
            });
        }
        push(Event::Text {
            delta: "first".into(),
        });
        push(Event::Text {
            delta: " second".into(),
        });
        let tail = push(Event::Text {
            delta: " third".into(),
        });

        // Count SQLite instructions instead of depending on the speed of the host.
        {
            let db = history.db.lock();
            let mut statement = db
                .connection
                .as_ref()
                .unwrap()
                .prepare(READ_ENTRIES)
                .unwrap();
            let mut rows = statement.query(params![chat.id, 0, None::<i64>]).unwrap();
            let mut count = 0;
            while rows.next().unwrap().is_some() {
                count += 1;
            }
            drop(rows);
            assert_eq!(count, tail.seq);
            let steps = statement.get_status(rusqlite::StatementStatus::VmStep);
            assert!(
                i64::from(steps) < count * 100,
                "{steps} steps for {count} events"
            );
        }
        let (_, saved) = history.open(&session, Open::Current).unwrap();
        assert_eq!(saved.through, tail.seq);
        assert_eq!(saved.entries.len(), 6);
        assert!(matches!(&saved.entries[1].event, AgentEvent::Event {
            event: Event::Reasoning { delta }
        } if delta == &"考".repeat(1024)));
        assert!(matches!(&saved.entries[2].event, AgentEvent::Event {
            event: Event::ToolInput { part: 0, tool: Some(tool), delta }
        } if tool == "view" && delta == "{}"));
        assert!(matches!(&saved.entries[4].event, AgentEvent::Event {
            event: Event::Text { delta }
        } if delta == "first second"));
        assert_eq!(saved.entries[5].seq, tail.seq);
        assert_eq!(saved.entries[5].at, tail.at);
    }

    #[test]
    fn pagination_keeps_delayed_receipts_with_their_request_and_retries_storage() {
        let dir = tempfile::tempdir().unwrap();
        let history = History::new(dir.path().join("chat.sqlite"));
        let session = Session::create(dir.path().join("chapter.khr"), Default::default()).unwrap();
        let (chat, _) = history.open(&session, Open::Current).unwrap();
        for turn in 0..=PAGE {
            send(&history, &chat, &turn.to_string());
        }
        let query = |sql| {
            history
                .db
                .lock()
                .connection
                .as_ref()
                .unwrap()
                .execute_batch(sql)
                .unwrap()
        };
        query(
            "CREATE TRIGGER refuse BEFORE INSERT ON entries BEGIN SELECT RAISE(ABORT, 'full'); END;",
        );
        let write = history.record(&chat, "0", AgentEvent::Stopped, None);
        assert!(write.unsaved.is_some());
        query("DROP TRIGGER refuse;");
        let recent = history.read(&chat, None).unwrap();
        assert!(recent.older);
        assert_eq!(recent.entries.len() as i64, PAGE);
        let older = history.read(&chat, Some(recent.entries[0].seq)).unwrap();
        assert_eq!(older.entries.len(), 2);
        assert!(!older.older);
        assert_eq!(older.entries[1].seq, write.entry.seq);
    }
}
