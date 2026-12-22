//! A message carries a selection snapshot. Only a deliberate retarget by the
//! Agent can replace the assignment. Moving the canvas cannot do so.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context as _, Result, ensure};
use koharu_pipeline::Translations;
use koharu_scene::{Content, Edit, Hash, Layer, LayerId, Op, PageId, Project, Query, Ref};
use rig_core::{
    completion::ToolAnnotations,
    tool::{Tool, ToolContext, ToolExecutionError},
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::Task;
use crate::{failed, project, schema};

#[derive(Clone, Debug, Default, Deserialize, Serialize, specta::Type, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub page: Option<PageId>,
    pub pages: Vec<PageId>,
    pub layers: Vec<LayerId>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(super) struct Scope {
    pub(super) pages: BTreeSet<PageId>,
    pub(super) layers: BTreeMap<LayerId, PageId>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct Guard {
    pub(super) latest: Selection,
    pub(super) anchor: Option<Selection>,
    pub(super) scope: Scope,
    pub(super) seen: BTreeMap<LayerId, Hash>,
    pages: BTreeMap<PageId, Hash>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Focus {
    Selection,
    Page,
    Chapter,
    Range { start: usize, end: usize },
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProjectArgs {
    scope: Option<Focus>,
    #[schemars(with = "Option<Vec<[usize;2]>>")]
    reconsider: Option<Vec<(usize, usize)>>,
}

pub(crate) struct Outline;

impl Tool for Outline {
    const NAME: &'static str = "get_project";
    type Args = ProjectArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Page order, counts and task. Use reconsider to reopen ranges, e.g. [[2,4]]. Use scope before the first read only for an explicit page or subrange during a fluency review.".into()
    }

    fn parameters(&self) -> Value {
        schema::<ProjectArgs>()
    }
    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Value, Self::Error> {
        let tools = project(context)?;
        if args.scope.is_some() || args.reconsider.is_some() {
            let task = tools
                .task
                .as_ref()
                .ok_or_else(|| failed("no active chat"))?;
            let scene = tools.session().lock().project();
            let mut current = task.lock();
            let mut next = current.clone();
            if let Some(scope) = args.scope {
                if next.fluency.is_some() && !matches!(scope, Focus::Page | Focus::Range { .. }) {
                    return Err(failed(
                        "Use the assigned scope. Narrow a fluency review only to the original page or an explicit subrange.",
                    ));
                }
                next.focus(&scene, scope).map_err(failed)?;
                if current.fluency.is_some()
                    && (!current.review.delivered.is_empty()
                        || current.cursor.is_some()
                        || !current.guard.scope.layers.is_empty()
                        || !next.guard.scope.pages.is_subset(&current.guard.scope.pages)
                            && !current.guard.scope.pages.is_empty())
                {
                    return Err(failed(
                        "Stay in the original selection. Read the current batch with get_texts.",
                    ));
                }
            }
            if let Some(ranges) = args.reconsider {
                next.reconsider(&scene, &ranges).map_err(failed)?;
            }
            *current = next;
        }
        if let Some(task) = &tools.task {
            let scene = tools.session().lock().project();
            task.lock().review.order = scene.pages().map(|p| p.id).collect();
        }
        tools.context().map_err(failed)
    }
}

impl Scope {
    pub(super) fn includes(&self, page: PageId) -> bool {
        self.pages.is_empty() || self.pages.contains(&page)
    }

    pub(super) fn contains(&self, scene: &Project, id: LayerId) -> bool {
        let mut current = Some(id);
        while let Some(layer) = current {
            let Ok((page, parent)) = scene.parent(layer) else {
                return false;
            };
            if !self.includes(page.id) {
                return false;
            }
            if self.layers.is_empty() || self.layers.get(&layer) == Some(&page.id) {
                return true;
            }
            current = parent.map(|p| p.id);
        }
        false
    }
}

impl Task {
    pub fn begin(&mut self, scene: &Project, selection: Selection) -> Result<()> {
        self.observe(scene)?;
        self.review.order = scene.pages().map(|p| p.id).collect();
        // A very first message may have waited behind a write that removed
        // the selection. Reject that request without poisoning the next one.
        for id in selection.pages.iter().chain(&selection.page) {
            ensure!(self.pages.contains(id), "selected page is gone");
        }
        for id in &selection.layers {
            ensure!(
                self.layers.contains(id) || self.blocks.contains(id),
                "selected layer is gone"
            );
        }
        self.guard.latest = selection;
        if self.guard.anchor.is_none() {
            let choice =
                if !self.guard.latest.layers.is_empty() || self.guard.latest.pages.len() > 1 {
                    Focus::Selection
                } else {
                    // The editor normally selects the displayed page even for a
                    // chapter request. Keep it as the referent for "this page".
                    Focus::Chapter
                };
            self.focus(scene, choice)?;
        }
        Ok(())
    }

    fn focus(&mut self, scene: &Project, focus: Focus) -> Result<()> {
        // “This page” in a review refers to the page sent with the brief,
        // even if a follow-up reached the queue before the first read.
        let selection = if self.fluency.is_some() {
            self.guard.anchor.as_ref().unwrap_or(&self.guard.latest)
        } else {
            &self.guard.latest
        };
        let mut scope = Scope::default();
        match focus {
            Focus::Chapter => (),
            Focus::Page => {
                scope
                    .pages
                    .insert(selection.page.context("no displayed page")?);
            }
            Focus::Selection if !selection.layers.is_empty() => {
                for &id in &selection.layers {
                    let page = scene
                        .parent(id)
                        .map_err(|_| anyhow::anyhow!("selected layer is gone"))?
                        .0;
                    scope.layers.insert(id, page.id);
                    scope.pages.insert(page.id);
                }
            }
            Focus::Selection => {
                ensure!(!selection.pages.is_empty(), "nothing selected");
                scope.pages.extend(&selection.pages);
            }
            Focus::Range { start, end } => {
                ensure!(
                    start > 0 && start <= end && end <= scene.pages().count(),
                    "invalid page range"
                );
                scope
                    .pages
                    .extend(scene.pages().take(end).skip(start - 1).map(|p| p.id));
            }
        }
        self.guard.anchor = Some(selection.clone());
        self.deferred.retain(|id, _| scope.contains(scene, *id));
        self.problems.retain(|id, _| scope.contains(scene, *id));
        self.cursor = None;
        self.guard.scope = scope;
        Ok(())
    }

    pub(super) fn assignment(&self, scene: &Project) -> Result<Value> {
        let mut missing = BTreeSet::new();
        let mut page = |id: PageId| -> Result<String> {
            let name = self.page(id)?;
            if scene.page(id).is_err() {
                missing.insert(name.clone());
            }
            Ok(name)
        };
        let anchor = self.guard.anchor.as_ref().unwrap_or(&self.guard.latest);
        let mut selection = |selection: &Selection| -> Result<Value> {
            Ok(json!({
                "page":selection.page.map(&mut page).transpose()?,
                "pages":selection.pages.iter().copied().map(&mut page).collect::<Result<Vec<_>>>()?,
                "layers":selection.layers.iter().map(|id| self.layer(*id)).collect::<Result<Vec<_>>>()?,
            }))
        };
        let mut answer = json!({"selection":selection(anchor)?});
        if anchor != &self.guard.latest {
            answer["selection_at_send"] = selection(&self.guard.latest)?;
        }
        let scope = &self.guard.scope;
        answer["scope"] = if !scope.layers.is_empty() {
            json!({"layers":scope.layers.keys().map(|id| self.layer(*id)).collect::<Result<Vec<_>>>()?})
        } else if !scope.pages.is_empty() {
            json!({"pages":scope.pages.iter().copied().map(&mut page).collect::<Result<Vec<_>>>()?})
        } else {
            json!("chapter")
        };
        for id in anchor.layers.iter().chain(&self.guard.latest.layers) {
            if scene.layer(*id).is_err() {
                missing.insert(self.layer(*id)?);
            }
        }
        if !missing.is_empty() {
            answer["missing"] = json!(missing);
        }
        Ok(answer)
    }

    /// Include identity and effective visibility/locking up the parent
    /// chain, without making an unrelated sibling's text a dependency.
    pub(super) fn stamp(scene: &Project, id: LayerId) -> Result<Hash> {
        let layer = scene.layer(id)?;
        let (page, mut parent) = scene.parent(id)?;
        let mut ancestors = Vec::new();
        while let Some(above) = parent {
            ancestors.push((above.id, above.visible, above.locked));
            parent = scene.parent(above.id)?.1;
        }
        Ok(Hash::of(&serde_json::to_vec(&(page.id, ancestors, layer))?))
    }

    pub(super) fn saw(&mut self, scene: &Project, id: LayerId) -> Result<()> {
        let stamp = Self::stamp(scene, id)?;
        // A failed translation stays unresolved until the Agent has actually
        // reread a replacement, including one supplied by the editor.
        if self.guard.seen.insert(id, stamp) != Some(stamp)
            && self.problems.contains_key(&id)
            && let Content::Block(block) = &scene.layer(id)?.content
            && block
                .translation
                .as_ref()
                .is_some_and(|text| !text.content.text().is_empty())
        {
            self.problems.remove(&id);
        }
        Ok(())
    }

    fn read_tree(&mut self, scene: &Project, layer: &Layer) -> Result<()> {
        self.saw(scene, layer.id)?;
        for child in &layer.children {
            self.read_tree(scene, child)?;
        }
        Ok(())
    }

    pub(super) fn remember(&mut self, scene: &Project, query: &Query) -> Result<()> {
        match query {
            Query::GetPage { page } => {
                let value = scene.page(*page)?;
                self.guard
                    .pages
                    .insert(*page, Hash::of(&serde_json::to_vec(value)?));
                self.delivered(scene, *page)?;
                for layer in &value.layers {
                    self.read_tree(scene, layer)?;
                }
            }
            Query::GetLayer { layer } => self.read_tree(scene, scene.layer(*layer)?)?,
            _ => (),
        }
        Ok(())
    }

    pub(crate) fn check_target(
        &self,
        scene: &Project,
        target: &koharu_pipeline::Target,
    ) -> Result<()> {
        use koharu_pipeline::Target;
        let scope = &self.guard.scope;
        let whole = scope.layers.is_empty();
        let allowed = match target {
            Target::Project => whole && scope.pages.is_empty(),
            Target::Pages(ids) => whole && ids.iter().all(|id| scope.includes(*id)),
            Target::Blocks(ids) => ids.iter().all(|id| scope.contains(scene, *id)),
            Target::Area { page, .. } => whole && scope.includes(*page),
        };
        ensure!(allowed, "out_of_scope pipeline target");
        Ok(())
    }

    /// Called under the same session lock as apply. A failed check rejects
    /// the entire batch, including unrelated operations earlier in it.
    pub(crate) fn check(
        &mut self,
        scene: &Project,
        edit: &Edit,
        translations: &Translations,
    ) -> Result<()> {
        ensure!(self.project == Some(scene.id()), "wrong project");
        if self.fluency.is_some() {
            self.check_translations(scene, edit)?;
        }
        let scope = &self.guard.scope;
        let mut targets = BTreeSet::new();
        let mut target = |layer: &Ref| {
            if let Some(id) = layer.uuid().map(LayerId) {
                targets.insert(*self.parts.get(&id).unwrap_or(&id));
            }
        };
        for op in &edit.ops {
            match op {
                Op::SetText { layer, .. }
                | Op::SetRichText { layer, .. }
                | Op::UpdateLayer { layer, .. }
                | Op::RemoveLayer { layer }
                | Op::TransformLayer { layer, .. }
                | Op::DuplicateLayer { layer, .. }
                | Op::SetAttribute { layer, .. }
                | Op::WritePixels { layer, .. } => target(layer),
                Op::MoveLayer { layer, parent, .. } => {
                    target(layer);
                    if let Some(parent) = parent {
                        target(parent);
                    }
                }
                Op::AddLayer { page, parent, .. } => {
                    if let Some(parent) = parent {
                        target(parent);
                    }
                    if let Some(page) = page.uuid().map(PageId) {
                        ensure!(
                            scope.includes(page) && (parent.is_some() || scope.layers.is_empty()),
                            "out_of_scope {}",
                            self.page(page)?
                        );
                    }
                }
                Op::RemovePage { page }
                | Op::SetBackground { page, .. }
                | Op::MovePage { page, .. } => {
                    if let Some(id) = page.uuid().map(PageId) {
                        ensure!(
                            scope.layers.is_empty() && scope.includes(id),
                            "out_of_scope {}",
                            self.page(id)?
                        );
                        if matches!(op, Op::RemovePage { .. }) {
                            ensure!(
                                !translations.on_page(id),
                                "pending translation on {}",
                                self.page(id)?
                            );
                        }
                        if !matches!(op, Op::MovePage { .. }) {
                            let stamp = Hash::of(&serde_json::to_vec(scene.page(id)?)?);
                            ensure!(
                                self.guard.pages.get(&id) == Some(&stamp),
                                "changed_since_read or unread {}. Reread the page.",
                                self.page(id)?
                            );
                        }
                    }
                }
                Op::UpdateMeta { .. } | Op::AddPage { .. } | Op::AddFile { .. } => ensure!(
                    scope.layers.is_empty() && scope.pages.is_empty(),
                    "out_of_scope project change"
                ),
            }
        }
        let mut stale = Vec::new();
        let mut covered = BTreeSet::new();
        for id in targets {
            let name = self.layer(id)?;
            ensure!(scope.contains(scene, id), "out_of_scope or removed {name}");
            let page = scene.parent(id)?.0.id;
            if translations.on_page(page) {
                let mut tree = vec![scene.layer(id)?];
                while let Some(layer) = tree.pop() {
                    if self.blocks.contains(&layer.id)
                        && translations.covering(page, layer.id).next().is_some()
                    {
                        covered.insert((page, layer.id));
                    }
                    tree.extend(&layer.children);
                }
            }
            if self.guard.seen.get(&id) != Some(&Self::stamp(scene, id)?) {
                stale.push(name);
            }
        }
        if !covered.is_empty() {
            let mut names = Vec::new();
            for (page, id) in covered {
                self.defer(scene, page, id, translations);
                names.push(self.layer(id)?);
            }
            anyhow::bail!(
                "pending translation on {}. Skip these blocks until released. No edits were applied.",
                names.join(", ")
            );
        }
        ensure!(
            stale.is_empty(),
            "changed_since_read or unread {}. Reread the source and current wording and reconsider the edit.",
            stale.join(", ")
        );
        Ok(())
    }
}
