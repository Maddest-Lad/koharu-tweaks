//! The active turn owns its wait. Finishing a translation cannot schedule
//! another turn, and cancelling this wait has no effect on the pipeline.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};
use koharu_pipeline::{RunId, Translations};
use koharu_scene::{Answer, LayerId, PageId, Project, Query};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;
use tokio_util::sync::CancellationToken;

use super::{Task, texts::BUDGET};
use crate::Tools;

#[derive(Clone, Deserialize, Serialize)]
pub(super) struct Deferred {
    pub(super) page: PageId,
    // Run numbers are unique only for the lifetime of this pipeline.
    #[serde(skip)]
    runs: BTreeSet<RunId>,
}

impl Task {
    pub(super) fn defer(
        &mut self,
        scene: &Project,
        page: PageId,
        id: LayerId,
        translations: &Translations,
    ) -> bool {
        let mut runs = translations.covering(page, id).peekable();
        if runs.peek().is_none() {
            return false;
        }
        self.guard.seen.remove(&id);
        if self.guard.scope.contains(scene, id) {
            let item = self.deferred.entry(id).or_insert_with(|| Deferred {
                page,
                runs: BTreeSet::new(),
            });
            item.runs.extend(runs);
        }
        true
    }
}

impl Tools {
    pub(crate) async fn revisit(&self, stop: &CancellationToken) -> Result<Option<Value>> {
        let Some(task) = &self.task else {
            return Ok(None);
        };
        if task.lock().deferred.is_empty() {
            return Ok(None);
        }
        let mut changes = self.pipeline.events();
        loop {
            ensure!(!stop.is_cancelled(), "interrupted");
            {
                let session = self.session().lock();
                let translations = self.pipeline.translations(self.session());
                let scene = session.project();
                let mut task = task.lock();
                if task.deferred.is_empty() {
                    return Ok(None);
                }
                let mut ready = Vec::new();
                for (&id, item) in &mut task.deferred {
                    let page = item.page;
                    let mut runs = translations.covering(page, id).peekable();
                    if scene.layer(id).is_ok() && runs.peek().is_some() {
                        item.runs.extend(runs);
                    } else {
                        ready.push((id, page));
                    }
                }
                if !ready.is_empty() {
                    let Answer::Texts(texts) = session.query(Query::GetTexts)? else {
                        unreachable!()
                    };
                    let rows: BTreeMap<_, _> =
                        texts.into_iter().map(|row| (row.layer, row)).collect();
                    let mut result = Vec::new();
                    let mut bytes = 2;
                    for (id, page) in ready {
                        let name = task.layer(id)?;
                        let row = rows.get(&id).filter(|row| {
                            row.page == page && task.guard.scope.contains(&scene, id)
                        });
                        let mut entry = row
                            .map(|r| Task::row(&name, r))
                            .unwrap_or_else(|| json!({"id":name}));
                        entry["page"] = task.page(page)?.into();
                        let problem = if row.is_none() {
                            Some("removed, hidden or moved outside the assignment".to_owned())
                        } else {
                            task.deferred[&id]
                                .runs
                                .iter()
                                .find_map(|run| self.pipeline.translation_problem(*run, page))
                                .or_else(|| {
                                    row.filter(|r| r.lettering.as_deref().is_none_or(str::is_empty))
                                        .map(|_| "missing or empty translation".to_owned())
                                })
                        };
                        if let Some(reason) = &problem {
                            entry["issue"] = reason.clone().into();
                        }
                        bytes += serde_json::to_vec(&entry)?.len() + 1;
                        if bytes > BUDGET && !result.is_empty() {
                            break;
                        }
                        ensure!(
                            bytes <= BUDGET,
                            "entry {name} exceeds the {BUDGET}-byte limit"
                        );
                        if row.is_some() {
                            task.guard.seen.insert(id, Task::stamp(&scene, id)?);
                        }
                        if let Some(reason) = problem {
                            task.problems.insert(id, reason);
                        } else {
                            task.problems.remove(&id);
                        }
                        task.deferred.remove(&id);
                        result.push(entry);
                    }
                    return Ok(Some(Value::Array(result)));
                }
            }
            tokio::select! {
                biased;
                _ = stop.cancelled() => anyhow::bail!("interrupted"),
                result = changes.recv() => match result {
                    Ok(_) | Err(RecvError::Lagged(_)) => (),
                    Err(RecvError::Closed) => anyhow::bail!("translation pipeline closed"),
                }
            }
        }
    }
}
