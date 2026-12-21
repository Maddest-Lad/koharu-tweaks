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
use koharu_agent::{Event, Selection, Task};
use koharu_llm::Context;
use koharu_scene::{Session, Uuid};
use parking_lot::Mutex;
use rig_core::completion::{Message, Usage};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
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
    session: String,
    id: String,
    model: Option<String>,
    chats: Vec<ChatInfo>,
    entries: Vec<Entry>,
    live: Vec<String>,
    older: bool,
    through: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    project: String,
    path: String,
}

impl Key {
    pub fn of(session: &Session) -> Result<Self> {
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

pub(crate) struct Chat {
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

pub(crate) enum Open {
    Current,
    New,
    Select(String),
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
                if let Some(task) = &write.task {
                    tx.execute(
                        "UPDATE chats SET task=? WHERE id=?",
                        params![serde_json::to_vec(task)?, write.chat],
                    )?;
                }
                if let Some((through, context)) = &write.context {
                    let messages: Vec<_> = context.messages().iter().map(AsRef::as_ref).collect();
                    tx.execute(
                        "UPDATE chats SET checkpoint=?,context=? WHERE id=?",
                        params![through, serde_json::to_vec(&messages)?, write.chat],
                    )?;
                }
            }
            tx.commit()?;
            db.pending.clear();
        }
        Ok(conn)
    }

    pub fn flush(&self) -> Result<()> {
        let mut db = self.db.lock();
        if !db.pending.is_empty() {
            self.flush_db(&mut db)?;
        }
        Ok(())
    }

    /// A new chat and its selection are one transaction. A failed decode,
    /// validation or write leaves the old selection untouched.
    pub fn open(&self, key: Key, open: Open) -> Result<(Arc<Chat>, Transcript)> {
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
        let id = match open {
            Open::Current => tx
                .query_row(
                    "SELECT id FROM chats WHERE project=? AND path=? AND active=1",
                    params![project, path],
                    |row| row.get(0),
                )
                .optional()?,
            Open::New => None,
            Open::Select(id) => Some(id),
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
        tx.execute(
            "UPDATE chats SET active=0 WHERE project=? AND path=? AND active=1",
            params![project, path],
        )?;
        tx.execute(
            "UPDATE chats SET active=1,path=? WHERE id=?",
            params![path, id],
        )?;
        let (checkpoint, saved, seq): (i64, Option<Vec<u8>>, i64) = tx.query_row(
            "SELECT checkpoint,context,(SELECT coalesce(max(seq),0) FROM entries WHERE chat=?) FROM chats WHERE id=?",
            params![id, id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let task: Option<Vec<u8>> =
            tx.query_row("SELECT task FROM chats WHERE id=?", [&id], |row| row.get(0))?;
        let task = task
            .as_deref()
            .map(serde_json::from_slice::<Task>)
            .transpose()?
            .unwrap_or_default();
        let mut context = Context::default();
        if let Some(saved) = saved {
            let messages: Vec<Message> = serde_json::from_slice(&saved)?;
            context.record([(messages, Usage::default())]);
        }
        // A process can stop between any two events. Recover only requests
        // newer than the checkpoint. Nothing in this path runs a tool.
        if seq > checkpoint {
            let unfinished = entries(&tx, &id, checkpoint, None)?;
            recover(&mut context, &unfinished);
        }
        let chat = Arc::new(Chat {
            session: Uuid::now_v7().to_string(),
            key,
            id,
            task: Arc::new(Mutex::new(task)),
            work: tokio::sync::Mutex::new(Conversation {
                context,
                ..Default::default()
            }),
            head: Mutex::new(Head {
                seq,
                ..Head::default()
            }),
        });
        let snapshot = transcript(&tx, &chat, &chat.head.lock(), None)?;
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
                event: Event::Text { .. } | Event::Reasoning { .. } | Event::ToolInput { .. },
            } => None,
            _ => Some(chat.task.lock().clone()),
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

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Select whole requests. A correction can arrive before the previous
/// request's final receipt, so a range of event sequence numbers isn't enough.
fn entries(db: &Connection, id: &str, after: i64, before: Option<i64>) -> Result<Vec<Entry>> {
    let mut statement = db.prepare(
        "SELECT e.seq,e.run,e.at,e.event FROM entries s JOIN entries e ON e.chat=s.chat AND e.run=s.run
         WHERE s.chat=? AND s.sent=1 AND s.seq>? AND (?3 IS NULL OR s.seq<?3) ORDER BY e.seq")?;
    let mut rows = statement.query(params![id, after, before])?;
    let mut entries = Vec::new();
    while let Some(row) = rows.next()? {
        entries.push(Entry {
            seq: row.get(0)?,
            run: row.get(1)?,
            at: row.get(2)?,
            event: serde_json::from_slice(row.get_ref(3)?.as_blob()?)?,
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
    let mut statement = db.prepare("SELECT id,title,path FROM chats WHERE project=? AND (id=? OR title IS NOT NULL) ORDER BY updated DESC,id DESC")?;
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
        id: id.clone(),
        model,
        chats,
        entries: entries(db, id, after.unwrap_or_default(), before)?,
        live: head.live.iter().cloned().collect(),
        older: after.is_some(),
        through: head.seq,
    })
}

/// Store the text of a broken exchange as an explicitly unfinished note.
/// A partly streamed tool invocation is never model history or an instruction.
fn recover(context: &mut Context, entries: &[Entry]) {
    let mut turns = Vec::new();
    for sent in entries {
        let AgentEvent::Sent { prompt, .. } = &sent.event else {
            continue;
        };
        turns.push(Message::user(prompt.clone()));
        let mut text = String::new();
        let mut pending = BTreeMap::new();
        let mut receipts = String::new();
        for entry in entries.iter().filter(|e| e.run == sent.run) {
            match &entry.event {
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
                    } else if let Some(value) = result {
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
        turns.push(Message::assistant(format!(
            "[Interrupted on close. Recheck the project before continuing.]\n{text}{receipts}"
        )));
    }
    if !turns.is_empty() {
        context.record([(turns, Usage::default())]);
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
            },
            None,
        );
        assert!(sent.unsaved.is_none());
        sent.entry.seq
    }

    #[tokio::test]
    async fn reopen_offline_after_an_abrupt_exit_keeps_the_stream_and_confirmed_work() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.sqlite");
        let key = Key {
            project: "abc".into(),
            path: "chapter.khr".into(),
        };
        let history = History::new(path.clone());
        let (chat, _) = history.open(key.clone(), Open::Current).unwrap();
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
            Event::Text {
                delta: "partial reply".into(),
            },
        ] {
            history.record(&chat, "review", AgentEvent::Event { event }, None);
        }
        drop(history);
        let history = History::new(path);
        let (reopened, snapshot) = history.open(key.clone(), Open::Current).unwrap();
        assert_eq!(snapshot.id, chat.id);
        assert!(snapshot.live.is_empty());
        assert_eq!(snapshot.entries.len(), 7);
        assert!(
            matches!(&snapshot.entries[1].event, AgentEvent::Failed { error } if error.contains("Length"))
        );
        let working = format!("{:?}", reopened.work.lock().await.context.messages());
        for text in ["Earlier summary", "partial reply", "b1"] {
            assert_eq!(working.matches(text).count(), 1, "{working}");
        }
        let (new, fresh) = history.open(key.clone(), Open::New).unwrap();
        assert!(fresh.entries.is_empty());
        assert_ne!(new.id, chat.id);
        let (_, previous) = history.open(key, Open::Select(chat.id.clone())).unwrap();
        assert_eq!(previous.entries.len(), 7);
    }

    #[test]
    fn history_selection_is_atomic_and_projects_with_matching_ids_stay_isolated() {
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("a.khr");
        let moved = dir.path().join("b.khr");
        std::fs::write(&original, []).unwrap();
        let key = |path: &Path| Key {
            project: "same".into(),
            path: path.to_string_lossy().into_owned(),
        };
        let history = History::new(dir.path().join("chat.sqlite"));
        let (chat, _) = history.open(key(&original), Open::Current).unwrap();
        send(&history, &chat, "instruction");
        let (_, copy) = history.open(key(&moved), Open::Current).unwrap();
        assert!(copy.entries.is_empty());
        assert!(
            history
                .open(key(&moved), Open::Select(chat.id.clone()))
                .is_err()
        );
        let id = chat.id.clone();
        drop(chat);
        std::fs::rename(&original, &moved).unwrap();
        let (_, snapshot) = history.open(key(&moved), Open::Current).unwrap();
        assert!(
            snapshot
                .chats
                .iter()
                .any(|info| info.moved.is_some() && info.id == id)
        );
        let (_, restored) = history.open(key(&moved), Open::Select(id.clone())).unwrap();
        assert_eq!(restored.entries.len(), 1);
        history.db.lock().connection.as_ref().unwrap().execute_batch(
            "CREATE TRIGGER refuse BEFORE INSERT ON chats BEGIN SELECT RAISE(ABORT, 'full'); END;"
        ).unwrap();
        assert!(history.open(key(&moved), Open::New).is_err());
        assert_eq!(history.open(key(&moved), Open::Current).unwrap().1.id, id);
    }

    #[test]
    fn pagination_keeps_delayed_receipts_with_their_request_and_retries_storage() {
        let dir = tempfile::tempdir().unwrap();
        let history = History::new(dir.path().join("chat.sqlite"));
        let key = Key {
            project: "abc".into(),
            path: "chapter.khr".into(),
        };
        let (chat, _) = history.open(key, Open::Current).unwrap();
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
