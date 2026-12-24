//! A range read has one immutable Story snapshot, including the empty pages.
//! A cursor is valid for the next chunk of that read in this chat only.

use std::{collections::BTreeMap, sync::Arc};

use anyhow::{Context as _, Result, ensure};
use koharu_pipeline::Translations;
use koharu_scene::{Answer, PageId, PlainText, Project, Query, Revision, Session};
use rig_core::{
    completion::ToolAnnotations,
    tool::{Tool, ToolContext, ToolExecutionError},
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Task,
    fluency::{BATCH, ReviewStage},
};
use crate::{failed, project};

/// Limit UTF-8 bytes, including framing. Never split a line of dialogue.
pub(super) const BUDGET: usize = 24 * 1024;

pub(crate) struct GetTexts;

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum Read {
    All {},
    Range { start: usize, end: usize },
    Next { cursor: String },
}

impl Tool for GetTexts {
    const NAME: &'static str = "get_texts";
    type Args = Read;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Read source and translations in story order. The sfx flag identifies a sound effect. Only locked indicates a layer lock. Use {} for the default read (current batch in fluency, otherwise all pages), or start and end for an inclusive 1-based range. Supply both bounds together. Only copy a cursor from next.".into()
    }

    fn parameters(&self) -> Value {
        json!({"type":"object","additionalProperties":false,"properties":{
            "start":{"type":"integer","minimum":1}, "end":{"type":"integer","minimum":1},
            "cursor":{"type":"string","pattern":"^c[1-9][0-9]*$"}
        },"dependentRequired":{"start":["end"],"end":["start"]}})
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(&self, context: &mut ToolContext, read: Read) -> Result<Value, Self::Error> {
        let tools = project(context)?;
        tokio::task::spawn_blocking(move || {
            let task = tools.task.as_ref().context("no active chat")?;
            let session = tools.session().lock();
            let translations = tools.pipeline.translations(tools.session());
            task.lock().texts(&session, &translations, read, BUDGET)
        })
        .await
        .map_err(failed)?
        .map_err(failed)
    }
}

struct Page {
    number: usize,
    id: PageId,
    hidden: usize,
    rows: Vec<PlainText>,
}

#[derive(Clone)]
pub(super) struct Cursor {
    scene: Project,
    revision: Revision,
    pages: Arc<Vec<Page>>,
    page: usize,
    row: usize,
}

impl Task {
    pub(super) fn row(id: &str, row: &PlainText) -> Value {
        let mut entry = if let Some(source) = &row.source {
            json!({"id":id,"source":source,"translation":row.lettering})
        } else {
            json!({"id":id,"source":null,"text":row.lettering})
        };
        if row.sfx {
            entry["sfx"] = true.into();
        }
        if row.locked {
            entry["locked"] = true.into();
        }
        entry
    }

    pub(super) fn texts(
        &mut self,
        session: &Session,
        translations: &Translations,
        read: Read,
        budget: usize,
    ) -> Result<Value> {
        let scene = session.project();
        self.observe(&scene)?;
        let mut cursor = match read {
            Read::Next { cursor } => {
                ensure!(
                    cursor == format!("c{}", self.next),
                    "unknown or expired cursor"
                );
                self.cursor
                    .clone()
                    .context("expired cursor, reread the range")?
            }
            read => {
                let count = scene.pages().count();
                let (start, end) = match read {
                    Read::Range { start, end } => {
                        ensure!(
                            start > 0 && start <= end && end <= count,
                            "expected 1 <= start <= end <= {count}"
                        );
                        ensure!(
                            self.fluency.is_none() || end - start < BATCH,
                            "Read at most {BATCH} pages at a time."
                        );
                        (start, end)
                    }
                    _ if self.fluency.is_some() => self
                        .progress(&scene, translations)?
                        .editorial
                        .and_then(|review| review.batch)
                        .context("No outstanding batch. Specify start and end to reread a page.")?,
                    _ => (1, count),
                };
                let Answer::Texts(texts) = session.query(Query::GetTexts)? else {
                    unreachable!()
                };
                let mut rows = BTreeMap::new();
                for row in texts {
                    rows.entry(row.page).or_insert_with(Vec::new).push(row);
                }
                self.review.order = scene.pages().map(|page| page.id).collect();
                let mut pages = Vec::new();
                for (index, page) in scene.pages().enumerate().take(end).skip(start - 1) {
                    if self.fluency.is_some() && !self.guard.scope.includes(page.id) {
                        continue;
                    }
                    let mut rows = rows.remove(&page.id).unwrap_or_default();
                    let hidden = scene.blocks(page.id)?.len()
                        - rows.iter().filter(|row| row.source.is_some()).count();
                    if self.fluency.is_some() {
                        rows.retain(|row| self.guard.scope.contains(&scene, row.layer));
                    }
                    pages.push(Page {
                        number: index + 1,
                        id: page.id,
                        hidden,
                        rows,
                    });
                }
                Cursor {
                    scene,
                    revision: session.revision(),
                    pages: Arc::new(pages),
                    page: 0,
                    row: 0,
                }
            }
        };
        let next = self.next.checked_add(1).context("cursor overflow")?;
        let mut answer = json!({"pages":[], "next":format!("c{next}")});
        if cursor.revision != session.revision() {
            answer["stale"] = true.into();
        }
        let mut used = serde_json::to_vec(&answer)?.len();
        let mut output = Vec::new();
        while let Some(page) = cursor.pages.get(cursor.page) {
            let mut value = json!({"number":page.number, "page":self.page(page.id)?, "blocks":[]});
            if page.hidden != 0 {
                value["hidden"] = page.hidden.into();
            }
            let header = serde_json::to_vec(&value)?.len() + usize::from(!output.is_empty());
            if used + header > budget && !output.is_empty() {
                break;
            }
            used += header;
            let mut blocks = Vec::new();
            for row in &page.rows[cursor.row..] {
                let id = self.layer(row.layer)?;
                let mut entry = Self::row(&id, row);
                let pending = row.source.is_some()
                    && translations.covering(page.id, row.layer).next().is_some();
                if pending {
                    entry["pending"] = true.into();
                }
                let bytes = serde_json::to_vec(&entry)?.len() + usize::from(!blocks.is_empty());
                if used + bytes > budget {
                    ensure!(
                        !output.is_empty() || !blocks.is_empty(),
                        "entry {id} exceeds the {budget}-byte limit"
                    );
                    break;
                }
                used += bytes;
                if pending {
                    self.defer(&cursor.scene, page.id, row.layer, translations);
                } else {
                    self.saw(&cursor.scene, row.layer)?;
                }
                blocks.push(entry);
            }
            if blocks.is_empty() && !page.rows.is_empty() {
                break;
            }
            cursor.row += blocks.len();
            value["blocks"] = Value::Array(blocks);
            output.push(value);
            if cursor.row < page.rows.len() {
                break;
            }
            if session.revision() == cursor.revision
                || self
                    .review
                    .order
                    .iter()
                    .copied()
                    .eq(cursor.scene.pages().map(|p| p.id))
            {
                self.delivered(&cursor.scene, page.id)?;
            }
            cursor.page += 1;
            cursor.row = 0;
        }
        // A manual correction or explicit reread can reopen a completed review.
        if !output.is_empty()
            && let Some(review) = &mut self.fluency
        {
            review.turn.scope_fixed = true;
            if review.stage == ReviewStage::Final {
                review.stage = ReviewStage::Editorial;
            }
        }
        answer["pages"] = Value::Array(output);
        if cursor.page < cursor.pages.len() {
            self.next = next;
            self.cursor = Some(cursor);
        } else {
            self.cursor = None;
            answer["next"] = Value::Null;
        }
        Ok(answer)
    }
}

#[cfg(test)]
pub(crate) fn chapter() -> (tempfile::TempDir, Session) {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::create(
        dir.path().join("chapter.khr"),
        koharu_scene::Meta::default(),
    )
    .unwrap();
    let mut ops = Vec::new();
    for n in 1..=60 {
        let page = format!("$page{n}");
        ops.push(json!({"op":"add_page","id":page,"index":n-1,"size":{"width":100,"height":100}}));
        if n == 13 {
            continue;
        }
        let layer = json!({
            "kind":"block","source":{"content":[{"insert":format!("原文{n}")}]},
            "translation":{"content":[{"insert":format!("Line {n}")}]}
        });
        ops.push(json!({"op":"add_layer","page":page,"layer":layer,"index":0}));
        if n == 12 {
            for (index, layer) in [
                json!({"kind":"block","source":{},"visible":false}),
                json!({"kind":"block","locked":true,"role":"sfx","source":{"content":[{"insert":"え？"}]}}),
                json!({"kind":"block","source":{},"translation":{}}),
                json!({"kind":"text","content":[{"insert":"Chapter 2"}]}),
            ].into_iter().enumerate() {
                ops.push(json!({"op":"add_layer","page":page,"index":index+1,"layer":layer}));
            }
        }
    }
    session
        .apply(koharu_scene::Edit {
            label: "chapter".into(),
            ops: serde_json::from_value(Value::Array(ops)).unwrap(),
        })
        .unwrap();
    (dir, session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_pairs_match_story_in_one_read_and_across_cursors() {
        let (_dir, session) = chapter();
        let mut task = Task::default();
        let all = task
            .texts(&session, &Translations::default(), Read::All {}, BUDGET)
            .unwrap();
        let pages = all["pages"].as_array().unwrap();
        assert_eq!(pages.len(), 60);
        assert!(all["next"].is_null());
        let Answer::Texts(story) = session.query(Query::GetTexts).unwrap() else {
            unreachable!()
        };
        let returned: Vec<_> = pages
            .iter()
            .flat_map(|page| page["blocks"].as_array().unwrap())
            .collect();
        assert_eq!(returned.len(), story.len());
        for (actual, row) in returned.iter().zip(story) {
            assert_eq!(actual["source"], json!(row.source));
            assert_eq!(
                actual[if row.source.is_some() {
                    "translation"
                } else {
                    "text"
                }],
                json!(row.lettering)
            );
            assert_eq!(actual["id"], task.layer(row.layer).unwrap());
        }
        let range = task
            .texts(
                &session,
                &Translations::default(),
                Read::Range { start: 12, end: 13 },
                BUDGET,
            )
            .unwrap();
        let twelve = &range["pages"][0];
        assert_eq!(twelve["hidden"], 1);
        assert_eq!(twelve["blocks"][1]["sfx"], true);
        assert_eq!(twelve["blocks"][1]["locked"], true);
        assert_eq!(twelve["blocks"][1]["translation"], Value::Null);
        assert_eq!(twelve["blocks"][2]["translation"], "");
        assert_eq!(twelve["blocks"][3]["text"], "Chapter 2");
        assert_eq!(range["pages"][1]["blocks"], json!([]));
        let mut pieces = Vec::new();
        let mut read = Read::All {};
        loop {
            let part = task
                .texts(&session, &Translations::default(), read, 205)
                .unwrap();
            assert!(part.to_string().len() <= 205);
            for page in part["pages"].as_array().unwrap() {
                pieces.extend(page["blocks"].as_array().unwrap().iter().cloned());
            }
            let Some(cursor) = part["next"].as_str() else {
                break;
            };
            read = Read::Next {
                cursor: cursor.to_owned(),
            };
        }
        assert_eq!(pieces.iter().collect::<Vec<_>>(), returned);
        assert!(
            task.texts(
                &session,
                &Translations::default(),
                Read::Next {
                    cursor: "c1".into()
                },
                BUDGET
            )
            .is_err()
        );
    }

    #[test]
    fn chapter_reads_reject_invalid_inputs_and_never_mix_snapshots() {
        let (_dir, mut session) = chapter();
        let mut task = Task::default();
        for args in [
            json!({"start":1}),
            json!({"start":2,"end":3,"cursor":"c1"}),
            json!({"cursor":null}),
            json!({"unknown":0}),
        ] {
            assert!(serde_json::from_value::<Read>(args).is_err());
        }
        for (start, end) in [(0, 10), (2, 1), (1, 61)] {
            assert!(
                task.texts(
                    &session,
                    &Translations::default(),
                    Read::Range { start, end },
                    BUDGET
                )
                .is_err()
            );
        }
        let error = task
            .texts(&session, &Translations::default(), Read::All {}, 90)
            .unwrap_err();
        assert!(error.to_string().contains("b1"));
        let first = task
            .texts(&session, &Translations::default(), Read::All {}, 164)
            .unwrap();
        let next = first["next"].as_str().unwrap().to_owned();
        let page = session.project().pages().nth(1).unwrap().id;
        let layer = session.project().story(page).unwrap()[0];
        let edit =
            json!({"label":"manual", "ops":[{"op":"set_text","layer":layer,"text":"Manual"}]});
        session
            .apply(serde_json::from_value(edit).unwrap())
            .unwrap();
        let rest = task
            .texts(
                &session,
                &Translations::default(),
                Read::Next { cursor: next },
                BUDGET,
            )
            .unwrap();
        assert_eq!(rest["stale"], true);
        assert_eq!(rest["pages"][0]["blocks"][0]["translation"], "Line 2");
    }
}
