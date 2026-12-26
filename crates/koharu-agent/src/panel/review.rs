//! A read establishes what the Agent saw. Only an explicit acknowledgment
//! establishes what it reviewed. Both are keyed by page identity, not position.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};
use indexmap::IndexSet;
use koharu_pipeline::Translations;
use koharu_scene::{Hash, LayerId, PageChanges, PageId, Project};
use rig_core::tool::{Tool, ToolContext, ToolExecutionError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::Task;
use crate::{Tools, failed, project, schema};

pub(super) type Ranges = Vec<(usize, usize)>;

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct Review {
    pub(super) order: Vec<PageId>,
    pub(super) delivered: BTreeMap<PageId, Hash>,
    reviewed: BTreeSet<PageId>,
    confirmed: BTreeMap<LayerId, Hash>,
    /// The pages looked at closely or edited since the user last wrote, the
    /// latest last.
    #[serde(default)]
    visited: IndexSet<PageId>,
}

#[derive(Default, Debug, Serialize, specta::Type)]
pub struct ReviewProgress {
    total: usize,
    delivered: usize,
    pub(super) reviewed: Ranges,
    pub(crate) remaining: Ranges,
    pub(super) confirmed: Vec<String>,
    deferred: Vec<String>,
    issues: BTreeMap<String, String>,
    changed: Vec<String>,
    pub(crate) editorial: Option<super::fluency::EditorialProgress>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Acknowledge {
    #[schemars(with = "Vec<[usize;2]>")]
    reviewed: Ranges,
}

pub(crate) struct MarkReviewed;

impl Tool for MarkReviewed {
    const NAME: &'static str = "mark_reviewed";
    type Args = Acknowledge;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Mark reviewed pages as ordered, disjoint, inclusive 1-based ranges, e.g. [[1,15],[19,20]]."
            .into()
    }

    fn parameters(&self) -> Value {
        schema::<Self::Args>()
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Value, Self::Error> {
        let tools = project(context)?;
        let task = tools
            .task
            .as_ref()
            .ok_or_else(|| failed("no active chat"))?;
        let session = tools.session().lock();
        let translations = tools.pipeline.translations(tools.session());
        task.lock()
            .mark(&session.project(), &translations, &args.reviewed)
            .map_err(failed)
    }
}

fn extend(ranges: &mut Ranges, number: usize) {
    if let Some((_, end)) = ranges.last_mut()
        && *end + 1 == number
    {
        *end = number;
    } else {
        ranges.push((number, number));
    }
}

impl Task {
    fn positions(&self, scene: &Project, ranges: &Ranges) -> Result<Vec<PageId>> {
        let order = &self.review.order;
        ensure!(
            order.iter().copied().eq(scene.pages().map(|page| page.id)),
            "page order changed or unknown. Refresh get_project and reconsider the ranges."
        );
        ensure!(!ranges.is_empty(), "expected at least one range");
        let mut pages = Vec::new();
        let mut previous = 0;
        for &(start, end) in ranges {
            ensure!(
                start > previous && start <= end && end <= order.len(),
                "expected ordered, nonoverlapping page ranges within 1..={}",
                order.len()
            );
            for &id in &order[start - 1..end] {
                ensure!(
                    self.guard.scope.includes(id),
                    "out_of_scope {}",
                    self.page(id)?
                );
                pages.push(id);
            }
            previous = end;
        }
        Ok(pages)
    }

    pub(crate) fn visit(&mut self, page: PageId) {
        self.review.visited.shift_remove(&page);
        self.review.visited.insert(page);
    }

    pub(super) fn revisit(&mut self) {
        self.review.visited.clear();
    }

    /// The pages visited for this request, and those of them the agent has
    /// left without marking though it could.
    pub(super) fn visited(
        &self,
        scene: &Project,
        translations: &Translations,
    ) -> Result<(Ranges, Ranges)> {
        /// A model works on up to two pages at a time.
        const CURRENT: usize = 2;
        let visited = &self.review.visited;
        let left = visited.len().saturating_sub(CURRENT);
        let (mut all, mut unmarked) = (Ranges::new(), Ranges::new());
        for (index, page) in scene.pages().enumerate() {
            let Some(at) = visited.get_index_of(&page.id) else {
                continue;
            };
            extend(&mut all, index + 1);
            if at < left
                && !self.review.reviewed.contains(&page.id)
                && self.guard.scope.includes(page.id)
                && self.current_read(scene, page.id)?
                && self.blocker(scene, translations, page.id)?.is_none()
            {
                extend(&mut unmarked, index + 1);
            }
        }
        Ok((all, unmarked))
    }

    pub(super) fn reconsider(&mut self, scene: &Project, ranges: &Ranges) -> Result<()> {
        for id in self.positions(scene, ranges)? {
            self.review.reviewed.remove(&id);
        }
        Ok(())
    }

    pub(super) fn current_read(&self, scene: &Project, page: PageId) -> Result<bool> {
        Ok(self.review.delivered.get(&page) == Some(&self.fingerprint(scene, page)?))
    }

    fn fingerprint(&self, scene: &Project, page: PageId) -> Result<Hash> {
        let scope = &self.guard.scope;
        let mut rows = Vec::new();
        for id in scene.story(page)? {
            if scope.contains(scene, id) {
                rows.push((id, Self::stamp(scene, id)?));
            }
        }
        Ok(Hash::of(&serde_json::to_vec(&rows)?))
    }

    pub(super) fn delivered(&mut self, scene: &Project, page: PageId) -> Result<()> {
        if self.guard.scope.includes(page) {
            let stamp = self.fingerprint(scene, page)?;
            if self.review.delivered.insert(page, stamp) != Some(stamp) {
                self.review.reviewed.remove(&page);
            }
        }
        Ok(())
    }

    pub(super) fn changed(
        &mut self,
        before: &Project,
        scene: &Project,
        pages: &PageChanges,
        layers: &BTreeSet<LayerId>,
    ) -> Result<()> {
        for id in layers {
            if let Some(stamp) = self.guard.seen.get(id) {
                if let Some(review) = &mut self.fluency {
                    review.edited(*id, *stamp);
                }
                self.review.confirmed.insert(*id, *stamp);
                self.problems.remove(id);
            } else {
                self.review.confirmed.remove(id);
            }
        }
        for id in layers {
            if let Ok((page, _)) = scene.parent(*id) {
                self.visit(page.id);
            }
        }
        for &page in &pages.changed {
            let Some(&prior) = self.review.delivered.get(&page) else {
                continue;
            };
            let stamp = self.fingerprint(scene, page)?;
            if stamp == prior {
                continue;
            }
            self.review.reviewed.remove(&page);
            // Carry a complete read through our own text edit only. A new
            // line or a pre-existing manual change still needs a fresh read.
            if prior == self.fingerprint(before, page)?
                && before.story(page)? == scene.story(page)?
            {
                self.review.delivered.insert(page, stamp);
            }
        }
        Ok(())
    }

    fn blocker(
        &self,
        scene: &Project,
        translations: &Translations,
        page: PageId,
    ) -> Result<Option<String>> {
        let scope = &self.guard.scope;
        for (&id, &owner) in &scope.layers {
            if owner == page && !scope.contains(scene, id) {
                return Ok(Some(format!("missing {}", self.layer(id)?)));
            }
        }
        for id in scene.story(page)? {
            if !scope.contains(scene, id) {
                continue;
            }
            if self.deferred.contains_key(&id)
                || (self.blocks.contains(&id) && translations.covering(page, id).next().is_some())
            {
                return Ok(Some(format!("pending {}", self.layer(id)?)));
            }
            if let Some(reason) = self.problems.get(&id) {
                return Ok(Some(format!("unresolved {}: {reason}", self.layer(id)?)));
            }
        }
        Ok(None)
    }

    fn mark(
        &mut self,
        scene: &Project,
        translations: &Translations,
        ranges: &Ranges,
    ) -> Result<Value> {
        let pages = self.positions(scene, ranges)?;
        let mut rejected = Vec::new();
        for &page in &pages {
            let problem = if let Some(reason) = self.blocker(scene, translations, page)? {
                Some(reason)
            } else {
                match self.review.delivered.get(&page) {
                    None => Some("unread or incomplete".to_owned()),
                    Some(&stamp) if stamp != self.fingerprint(scene, page)? => {
                        Some("changed_since_read".to_owned())
                    }
                    _ => None,
                }
            };
            if let Some(reason) = problem {
                rejected.push(format!("{} {reason}", self.page(page)?));
            }
        }
        ensure!(
            rejected.is_empty(),
            "No ranges marked. Reread and reconsider: {}",
            rejected.join(", ")
        );
        if let Some(review) = &mut self.fluency {
            review.turn.acknowledge(
                pages
                    .iter()
                    .copied()
                    .filter(|page| !self.review.reviewed.contains(page)),
            );
        }
        self.review.reviewed.extend(pages);
        let progress = self.progress(scene, translations)?;
        let mut result = json!({"reviewed":progress.reviewed,"remaining":progress.remaining});
        if let Some(editorial) = progress.editorial {
            if progress.remaining.is_empty() {
                use super::fluency::ReviewStage;
                let review = self.fluency.as_mut().unwrap();
                review.set_stage(if editorial.open().is_empty() {
                    ReviewStage::Final
                } else {
                    ReviewStage::Reconciliation
                });
                result["stage"] = json!(review.stage);
            }
            result["open_decisions"] = json!(editorial.open());
            result["next_batch"] = json!(editorial.batch);
            result["confirmed_edits"] = json!(progress.confirmed.len());
        }
        Ok(result)
    }

    pub(super) fn progress(
        &self,
        scene: &Project,
        translations: &Translations,
    ) -> Result<ReviewProgress> {
        let mut status = ReviewProgress::default();
        let scope = &self.guard.scope;
        for (index, page) in scene.pages().enumerate() {
            if !scope.includes(page.id) {
                continue;
            }
            status.total += 1;
            let current = match self.review.delivered.get(&page.id) {
                Some(&stamp) if stamp == self.fingerprint(scene, page.id)? => {
                    status.delivered += 1;
                    true
                }
                Some(_) => {
                    status.changed.push(self.page(page.id)?);
                    false
                }
                None => false,
            };
            let marked = current
                && self.review.reviewed.contains(&page.id)
                && self.blocker(scene, translations, page.id)?.is_none();
            extend(
                if marked {
                    &mut status.reviewed
                } else {
                    &mut status.remaining
                },
                index + 1,
            );
        }
        for (&id, &stamp) in &self.review.confirmed {
            if scope.contains(scene, id) && Self::stamp(scene, id)? == stamp {
                status.confirmed.push(self.layer(id)?);
            }
        }
        for &id in self.deferred.keys() {
            status.deferred.push(self.layer(id)?);
        }
        for (&id, reason) in &self.problems {
            status.issues.insert(self.layer(id)?, reason.clone());
        }
        if let Some(review) = &self.fluency {
            for &id in scope.layers.keys() {
                if !scope.contains(scene, id) {
                    status.issues.insert(self.layer(id)?, "missing".to_owned());
                }
            }
            status.editorial =
                Some(self.editorial_progress(scene, translations, review, &status.remaining)?);
        }
        Ok(status)
    }

    pub(super) fn tracking(&self) -> bool {
        self.fluency.is_some()
            || !self.review.delivered.is_empty()
            || !self.review.confirmed.is_empty()
            || !self.deferred.is_empty()
            || !self.problems.is_empty()
    }
}

impl Tools {
    /// The panel can refresh this small projection after an editor change
    /// without loading any conversation entries or connecting a model.
    pub fn review_progress(&self) -> Result<Option<ReviewProgress>> {
        let Some(task) = &self.task else {
            return Ok(None);
        };
        let scene = self.session().lock();
        let task = task.lock();
        if !task.tracking() {
            return Ok(None);
        }
        Ok(Some(task.progress(
            &scene.project(),
            &self.pipeline.translations(self.session()),
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::texts::{BUDGET, Read, chapter};
    use koharu_pipeline::{Pipeline, PipelineConfig};
    use koharu_renderer::Renderer;
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[test]
    fn fluency_counts_reopened_pages_once_per_user_request() {
        use crate::{Selection, Workflow};
        let (_dir, session) = chapter();
        let scene = session.project();
        let mut task = Task::default();
        let jobs = Translations::default();
        task.submit(
            &scene,
            Selection::default(),
            Some(Workflow::Fluency { direct_model: None }),
            "Review",
        )
        .unwrap();
        let range = vec![(1, 1)];
        let read = |task: &mut Task| {
            task.texts(&session, &jobs, Read::Range { start: 1, end: 1 }, BUDGET)
                .unwrap();
        };
        read(&mut task);
        task.mark(&scene, &jobs, &range).unwrap();
        task.submit(&scene, Selection::default(), None, "Check the names again")
            .unwrap();
        task.fluency.as_mut().unwrap().turn.tick(Some(8192));
        task.mark(&scene, &jobs, &range).unwrap();
        assert_eq!(task.fluency.as_ref().unwrap().turn.pressure(), 2);
        for expected in [0, 2] {
            task.reconsider(&scene, &range).unwrap();
            read(&mut task);
            task.fluency.as_mut().unwrap().turn.tick(Some(8192));
            task.mark(&scene, &jobs, &range).unwrap();
            assert_eq!(task.fluency.as_ref().unwrap().turn.pressure(), expected);
        }
    }

    #[test]
    fn pages_left_unmarked_are_told_until_marked_or_a_new_request() {
        let (_dir, session) = chapter();
        let scene = session.project();
        let jobs = Translations::default();
        let mut task = Task::default();
        task.begin(&scene, crate::Selection::default()).unwrap();
        task.texts(&session, &jobs, Read::All {}, BUDGET).unwrap();
        let ids: Vec<PageId> = scene.pages().map(|page| page.id).collect();
        for &page in &ids[..5] {
            task.visit(page);
        }
        // Whether a page was marked or not, a run that lost its history can
        // tell where it got to.
        let told = |task: &Task| task.visited(&scene, &jobs).unwrap();
        assert_eq!(told(&task), (vec![(1, 5)], vec![(1, 3)]));
        task.mark(&scene, &jobs, &vec![(1, 2)]).unwrap();
        assert_eq!(told(&task), (vec![(1, 5)], vec![(3, 3)]));
        task.visit(ids[2]);
        assert_eq!(told(&task).1, vec![(4, 4)]);
        task.begin(&scene, crate::Selection::default()).unwrap();
        assert_eq!(told(&task), (vec![], vec![]));
    }

    #[tokio::test]
    async fn review_records_only_explicit_ranges_and_reopens_changed_pages() {
        let (_dir, session) = chapter();
        let scene = session.project();
        let mut task = Task::default();
        task.begin(&scene, crate::Selection::default()).unwrap();
        let jobs = Translations::default();
        let chapter = task.texts(&session, &jobs, Read::All {}, BUDGET).unwrap();
        let task = Arc::new(Mutex::new(task));
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        )
        .for_chat(task.clone());
        let ops: Vec<_> = scene
            .pages()
            .take(5)
            .enumerate()
            .map(|(n, page)| {
                let layer = scene.story(page.id).unwrap()[0];
                json!({"op":"set_text","layer":layer,"text":format!("Revised {n}")})
            })
            .collect();
        tools
            .apply(
                &mut tools.session().lock(),
                serde_json::from_value(json!({"label":"review","ops":ops})).unwrap(),
            )
            .unwrap();
        let status = tools.review_progress().unwrap().unwrap();
        assert_eq!(
            (status.total, status.delivered, status.confirmed.len()),
            (60, 60, 5)
        );
        assert!(status.reviewed.is_empty());
        let mut ctx = tools.tool_context();
        for _ in 0..2 {
            let result = MarkReviewed
                .call(
                    &mut ctx,
                    Acknowledge {
                        reviewed: vec![(1, 15)],
                    },
                )
                .await
                .unwrap();
            assert_eq!(result, json!({"reviewed":[[1,15]],"remaining":[[16,60]]}));
        }
        let mut restored: Task =
            serde_json::from_slice(&serde_json::to_vec(&*task.lock()).unwrap()).unwrap();
        let mut session = tools.session().lock();
        let page = scene.pages().nth(7).unwrap().id;
        let block = scene.story(page).unwrap()[0];
        let edit = json!({"label":"manual","ops":[{"op":"set_text","layer":block,"text":"Editor's line"}]});
        session
            .apply(serde_json::from_value(edit).unwrap())
            .unwrap();
        let scene = session.project();
        let result = restored.progress(&scene, &jobs).unwrap();
        assert_eq!(result.reviewed, [(1, 7), (9, 15)]);
        assert_eq!(result.remaining, [(8, 8), (16, 60)]);
        assert_eq!(result.changed, ["p8"]);
        assert_eq!(result.confirmed.len(), 5);
        let error = restored
            .mark(&scene, &jobs, &vec![(8, 8), (16, 18)])
            .unwrap_err();
        assert!(error.to_string().contains("p8"));
        assert_eq!(
            restored.progress(&scene, &jobs).unwrap().remaining,
            result.remaining
        );
        restored
            .texts(&session, &jobs, Read::Range { start: 8, end: 8 }, BUDGET)
            .unwrap();
        let result = restored
            .mark(&scene, &jobs, &vec![(8, 8), (19, 20)])
            .unwrap();
        assert_eq!(
            result,
            json!({"reviewed":[[1,15],[19,20]],"remaining":[[16,18],[21,60]]})
        );
        restored.reconsider(&scene, &vec![(2, 4)]).unwrap();
        assert_eq!(
            restored.progress(&scene, &jobs).unwrap().remaining,
            [(2, 4), (16, 18), (21, 60)]
        );
        session
            .apply(
                serde_json::from_value(
                    json!({"label":"move","ops":[{"op":"move_page","page":page,"index":59}]}),
                )
                .unwrap(),
            )
            .unwrap();
        assert!(
            restored
                .mark(&session.project(), &jobs, &vec![(8, 8)])
                .is_err()
        );
        let result = restored.progress(&session.project(), &jobs).unwrap();
        assert_eq!(result.reviewed.last(), Some(&(60, 60)));
        assert_eq!(chapter["pages"][7]["page"], "p8");
    }

    #[test]
    fn review_rejects_incomplete_ranges_unseen_pages_and_changed_instructions() {
        let (_dir, session) = chapter();
        let scene = session.project();
        let mut task = Task::default();
        let pages: Vec<_> = scene.pages().take(13).map(|p| p.id).collect();
        task.begin(
            &scene,
            crate::Selection {
                pages,
                ..Default::default()
            },
        )
        .unwrap();
        let jobs = Translations::default();
        let first = task
            .texts(&session, &jobs, Read::Range { start: 12, end: 13 }, 165)
            .unwrap();
        assert!(first["next"].is_string());
        assert!(task.mark(&scene, &jobs, &vec![(12, 12)]).is_err());
        task.texts(
            &session,
            &jobs,
            Read::Next {
                cursor: first["next"].as_str().unwrap().into(),
            },
            BUDGET,
        )
        .unwrap();
        for bad in [
            vec![],
            vec![(0, 2)],
            vec![(10, 9)],
            vec![(12, 61)],
            vec![(12, 13), (13, 13)],
            vec![(13, 13), (12, 12)],
            vec![(1, 1), (12, 12)],
            vec![(12, 14)],
        ] {
            assert!(task.mark(&scene, &jobs, &bad).is_err());
        }
        assert!(
            serde_json::from_value::<Acknowledge>(json!({"reviewed":[[1,1]],"bad":true})).is_err()
        );
        assert!(task.review.reviewed.is_empty());
        assert_eq!(
            task.mark(&scene, &jobs, &vec![(12, 13)]).unwrap()["remaining"],
            json!([[1, 11]])
        );
    }
}
