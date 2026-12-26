//! The built-in Agent's vocabulary. The scene, project files and the MCP
//! registration always work in persistent IDs. Only typed fields cross here.

mod deferred;
pub(crate) mod fluency;
pub(crate) mod guard;
pub(crate) mod review;
pub(crate) mod texts;

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context as _, Result, bail, ensure};
use indexmap::IndexSet;
use koharu_pipeline::Translations;
use koharu_renderer::Renderer;
use koharu_scene::{
    Content, Created, Fit, Frame, LayerId, PageChanges, PageId, PathFit, Project, ProjectId, Query,
};
use rig_core::{
    completion::ToolAnnotations,
    tool::{Tool, ToolContext, ToolExecutionError},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{failed, project};

/// Insertion positions are permanent. Even an object deleted and later
/// restored by undo retains its reference in old instructions.
#[derive(Clone, Default, Deserialize, Serialize)]
pub struct Task {
    project: Option<ProjectId>,
    guard: guard::Guard,
    review: review::Review,
    pub(crate) fluency: Option<fluency::Fluency>,
    // The desktop rebuilds these from submitted messages, never assistant text.
    #[serde(skip)]
    instructions: Vec<String>,
    deferred: BTreeMap<LayerId, deferred::Deferred>,
    problems: BTreeMap<LayerId, String>,
    pages: IndexSet<PageId>,
    blocks: IndexSet<LayerId>,
    layers: IndexSet<LayerId>,
    parts: BTreeMap<LayerId, LayerId>,
    next: u64,
    #[serde(skip)]
    cursor: Option<texts::Cursor>,
    #[serde(skip)]
    waited: BTreeMap<koharu_pipeline::RunId, usize>,
}

impl Task {
    /// References in an edited prompt still name the same objects, even
    /// when the project has been reordered since the saved turn.
    pub fn inherit_references(&mut self, source: &Self) {
        self.pages.clone_from(&source.pages);
        self.blocks.clone_from(&source.blocks);
        self.layers.clone_from(&source.layers);
        self.parts.clone_from(&source.parts);
        self.next = source.next;
    }

    /// Keep the initial assignment and the most recent corrections nearby.
    /// The transcript holds every message even when the model window shrinks.
    pub fn instruction(&mut self, prompt: &str) {
        if self.instructions.len() == 9 {
            self.instructions.remove(1);
        }
        self.instructions.push(prompt.to_owned());
    }

    pub(crate) fn recall(
        &self,
        history: &[std::sync::Arc<rig_core::completion::Message>],
        pending: &rig_core::completion::Message,
    ) -> Vec<&str> {
        let mut budget = 8192;
        let mut recalled = Vec::new();
        let brief = self.fluency.as_ref().map(|r| &r.brief);
        for text in brief.into_iter().chain(&self.instructions) {
            let request = rig_core::completion::Message::user(text.clone());
            if pending == &request
                || history.iter().any(|m| **m == request)
                || recalled.contains(&text.as_str())
            {
                continue;
            }
            // Do not truncate an instruction in the middle of a qualification.
            if brief == Some(text) {
                recalled.push(text.as_str());
            } else if text.len() <= budget {
                recalled.push(text.as_str());
                budget -= text.len();
            }
        }
        recalled
    }

    pub(crate) fn observe(&mut self, scene: &Project) -> Result<()> {
        ensure!(
            *self.project.get_or_insert(scene.id()) == scene.id(),
            "wrong project"
        );
        for page in scene.pages() {
            self.pages.insert(page.id);
            for layer in scene.layers_of(page.id)? {
                if let Content::Block(block) = &layer.content {
                    self.blocks.insert(layer.id);
                    for part in [block.mask.id, block.cleanup.id] {
                        self.layers.insert(part);
                        self.parts.insert(part, layer.id);
                    }
                } else {
                    self.layers.insert(layer.id);
                }
            }
        }
        Ok(())
    }

    fn page(&self, page: PageId) -> Result<String> {
        Ok(format!(
            "p{}",
            self.pages.get_index_of(&page).context("unknown page")? + 1
        ))
    }

    fn layer(&self, layer: LayerId) -> Result<String> {
        if let Some(index) = self.blocks.get_index_of(&layer) {
            return Ok(format!("b{}", index + 1));
        }
        Ok(format!(
            "l{}",
            self.layers.get_index_of(&layer).context("unknown layer")? + 1
        ))
    }

    fn resolve(&self, scene: &Project, value: &mut Value, field: &str, edit: bool) -> Result<()> {
        let name = value.as_str().context("expected a short reference")?;
        if edit && name.starts_with('$') {
            koharu_scene::Ref::try_from(name.to_owned()).map_err(anyhow::Error::msg)?;
            return Ok(());
        }
        ensure!(field != "id", "a new object takes a $label");
        let Some((kind, digits)) = name.split_at_checked(1) else {
            bail!("invalid reference")
        };
        ensure!(
            !digits.starts_with('0')
                && !digits.is_empty()
                && digits.bytes().all(|c| c.is_ascii_digit()),
            "invalid reference {name}"
        );
        let index = digits.parse::<usize>()? - 1;
        let id = match (field, kind) {
            ("page", "p") => {
                let id = self
                    .pages
                    .get_index(index)
                    .with_context(|| format!("unknown page {name}"))?;
                ensure!(scene.page(*id).is_ok(), "page {name} is gone");
                id.to_string()
            }
            ("layer" | "parent" | "block", "b" | "l") => {
                ensure!(
                    field != "block" || kind == "b",
                    "expected a block, got {name}"
                );
                let ids = if kind == "b" {
                    &self.blocks
                } else {
                    &self.layers
                };
                let id = ids
                    .get_index(index)
                    .with_context(|| format!("unknown layer {name}"))?;
                if let Some(block) = self.parts.get(id) {
                    ensure!(
                        matches!(scene.layer(*block).map(|l| &l.content), Ok(Content::Block(b)) if b.mask.id == *id || b.cleanup.id == *id),
                        "part {name} is gone"
                    );
                } else {
                    let layer = scene
                        .layer(*id)
                        .map_err(|_| anyhow::anyhow!("layer {name} is gone"))?;
                    ensure!(
                        matches!(layer.content, Content::Block(_)) == (kind == "b"),
                        "wrong kind for {name}"
                    );
                }
                id.to_string()
            }
            _ => bail!("expected a {field} reference, got {name}"),
        };
        *value = Value::String(id);
        Ok(())
    }

    /// The untyped contents of layer definitions, patches, spans, filenames
    /// and dialogue are authored data. Never walk those looking for IDs.
    fn arguments(&self, scene: &Project, tool: &str, args: &mut Value) -> Result<()> {
        ensure!(self.project == Some(scene.id()), "wrong project");
        match tool {
            "get_page" | "view" => self.resolve(
                scene,
                args.get_mut("page").context("expected page")?,
                "page",
                false,
            )?,
            "get_layer" => self.resolve(
                scene,
                args.get_mut("layer").context("expected layer")?,
                "layer",
                false,
            )?,
            "edit" => {
                for op in args
                    .get_mut("ops")
                    .and_then(Value::as_array_mut)
                    .context("expected an array of operations")?
                {
                    for field in ["page", "layer", "parent", "id"] {
                        if field == "layer" && op["op"] == "add_layer" {
                            continue;
                        }
                        if let Some(value) = op.get_mut(field).filter(|v| !v.is_null()) {
                            self.resolve(scene, value, field, true)?;
                        }
                    }
                }
            }
            "export" | "run" => {
                let target = if tool == "run" {
                    args.get_mut("target").context("expected target")?
                } else {
                    args
                };
                for (key, field) in [("pages", "page"), ("blocks", "block")] {
                    if let Some(ids) = target.get_mut(key).and_then(Value::as_array_mut) {
                        for id in ids {
                            self.resolve(scene, id, field, false)?;
                        }
                    }
                }
                if tool == "export" {
                    let scope = &self.guard.scope;
                    let pages: Option<Vec<PageId>> =
                        serde_json::from_value(target["pages"].clone())?;
                    ensure!(
                        scope.layers.is_empty()
                            && pages.as_ref().map_or_else(
                                || scope.pages.is_empty(),
                                |ids| ids.iter().all(|page| scope.includes(*page)),
                            ),
                        "out_of_scope export"
                    );
                } else if let Some(area) = target.get_mut("area") {
                    self.resolve(
                        scene,
                        area.get_mut("page").context("expected area page")?,
                        "page",
                        false,
                    )?;
                    if let Some(id) = area.get_mut("onto").and_then(|onto| onto.get_mut("layer")) {
                        self.resolve(scene, id, "layer", false)?;
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }

    fn tree(
        &mut self,
        scene: &Project,
        value: &mut Value,
        translations: &Translations,
    ) -> Result<()> {
        let id = serde_json::from_value(value["id"].take())?;
        value["id"] = self.layer(id)?.into();
        if self.blocks.contains(&id) && self.defer(scene, scene.parent(id)?.0.id, id, translations)
        {
            value["pending"] = true.into();
        }
        for field in ["mask", "cleanup"] {
            if let Some(part) = value.get_mut(field).filter(|part| part.get("id").is_some()) {
                self.tree(scene, part, translations)?;
            }
        }
        if let Some(children) = value.get_mut("children").and_then(Value::as_array_mut) {
            for child in children {
                self.tree(scene, child, translations)?;
            }
        }
        Ok(())
    }

    pub(crate) fn answer(
        &mut self,
        scene: &Project,
        query: &Query,
        value: &mut Value,
        translations: &Translations,
    ) -> Result<()> {
        self.remember(scene, query)?;
        match query {
            Query::GetProject => {
                value["task"] = self.assignment(scene)?;
                if !self.review.order.is_empty()
                    && !self
                        .review
                        .order
                        .iter()
                        .copied()
                        .eq(scene.pages().map(|p| p.id))
                {
                    value["task"]["refresh_order_before_marking"] = true.into();
                }
                if self.tracking() {
                    let progress = self.progress(scene, translations)?;
                    // Reconsidering pages can reopen a finished review. The edit
                    // guard must use the same stage as the tools we offer.
                    if let (Some(review), Some(status)) = (&mut self.fluency, &progress.editorial)
                        && !review.turn.report_only
                    {
                        review.set_stage(status.stage);
                    }
                    let mut progress = serde_json::to_value(progress)?;
                    if let Some(review) = progress["editorial"].as_object_mut() {
                        review.remove("direct_model");
                    }
                    value["task"]["progress"] = progress;
                }
                if self.fluency.is_none() {
                    let (visited, unmarked) = self.visited(scene, translations)?;
                    if !visited.is_empty() {
                        value["task"]["visited"] = json!(visited);
                    }
                    if !unmarked.is_empty() {
                        value["task"]["left_unmarked"] = json!(unmarked);
                        value["task"]["reminder"] = "You moved on from the pages in left_unmarked. Use mark_reviewed now for those you finished.".into();
                    }
                }
                let project = value.as_object_mut().context("expected a project")?;
                project.remove("id");
                if self.fluency.is_some() {
                    // The font table cannot affect a translation-only assignment.
                    project.remove("meta");
                }
                for (index, page) in value["pages"]
                    .as_array_mut()
                    .context("expected pages")?
                    .iter_mut()
                    .enumerate()
                {
                    page["id"] = self
                        .page(serde_json::from_value(page["id"].take())?)?
                        .into();
                    page["number"] = (index + 1).into();
                }
            }
            Query::GetPage { page } => {
                self.visit(*page);
                value["id"] = self.page(*page)?.into();
                for layer in value["layers"].as_array_mut().context("expected layers")? {
                    self.tree(scene, layer, translations)?;
                }
            }
            Query::GetLayer { .. } => self.tree(scene, value, translations)?,
            _ => bail!("unsupported panel query"),
        }
        Ok(())
    }

    pub(crate) fn change(
        &mut self,
        before: &Project,
        scene: &Project,
        pages: &PageChanges,
        layers: &BTreeSet<LayerId>,
        objects: &[Created],
    ) -> Result<Value> {
        for &id in layers {
            if scene.layer(id).is_ok() {
                self.guard.seen.insert(id, Self::stamp(scene, id)?);
            } else {
                self.guard.seen.remove(&id);
            }
        }
        self.changed(before, scene, pages, layers)?;
        let mut created = Vec::new();
        for object in objects {
            let (id, label) = match object {
                Created::Page { id, label } => {
                    self.pages.insert(*id);
                    (self.page(*id)?, label)
                }
                Created::Layer { id, label } => {
                    if !self.blocks.contains(id) {
                        self.layers.insert(*id);
                    }
                    (self.layer(*id)?, label)
                }
            };
            created.push(json!({"id":id, "label":label}));
        }
        let mut result = json!({});
        let mut changed = Vec::new();
        if !created.is_empty() {
            result["created"] = Value::Array(created);
        }
        if !pages.removed.is_empty() {
            result["removed"] = json!(
                pages
                    .removed
                    .iter()
                    .map(|id| self.page(*id))
                    .collect::<Result<Vec<_>>>()?
            );
        }
        if pages.reordered {
            result["reordered"] = true.into();
        }
        // Changing a project style invalidates every page for rendering.
        // It is one metadata update even if the project has no pages yet.
        let metadata = before.meta() != scene.meta();
        if metadata {
            result["metadata_changed"] = true.into();
        }
        if layers.is_empty() && !metadata {
            for id in &pages.changed {
                changed.push(self.page(*id)?);
            }
        } else {
            for id in layers {
                if !objects
                    .iter()
                    .any(|obj| matches!(obj, Created::Layer { id: created, .. } if id == created))
                {
                    changed.push(self.layer(*id)?);
                }
            }
        }
        if !changed.is_empty() {
            result["changed"] = json!(changed);
        }
        if result == json!({}) {
            result["noop"] = true.into();
            if let Some(review) = &self.fluency {
                result["next"] = if review.stage == fluency::ReviewStage::Reconciliation {
                    "These lines already match. Do not repeat the edit. Use resolve_decision for a retained or uncertain line."
                } else {
                    "All these lines already match. Do not repeat the edit. Use mark_reviewed for completed pages, even if nothing changed."
                }.into();
            }
        }
        Ok(result)
    }

    /// How the texts among `layers` came out, which a picture shows less
    /// exactly: a hyphen in the art looks like one in the lettering. More
    /// than a dozen tell only of those with a problem.
    pub(crate) fn lettered(
        &self,
        scene: &Project,
        renderer: &Renderer,
        layers: &BTreeSet<LayerId>,
    ) -> Result<Option<Value>> {
        const ALL: usize = 12;
        let mut rows = serde_json::Map::new();
        for &id in layers {
            let Ok(layer) = scene.layer(id) else {
                continue;
            };
            let text = match &layer.content {
                Content::Block(block) => block.translation.as_ref(),
                Content::Text(text) => Some(&**text),
                _ => None,
            };
            let Some(text) = text else { continue };
            let content = text.content.text();
            if content.is_empty() {
                continue;
            }
            let lettering = renderer.lettering(scene, id, text)?;
            let laid = lettering.resolved();
            if layers.len() > ALL && !laid.overflowed && laid.hyphens.is_empty() {
                continue;
            }
            let lines: Vec<_> = (0..lettering.lines())
                .filter_map(|line| content.get(lettering.line_text(line)))
                .map(str::trim)
                .collect();
            let size = laid.runs.iter().map(|run| run.size).fold(0.0, f32::max);
            let mut row = json!({
                "lines": lines,
                "size": (size * 10.0).round() / 10.0,
                "hyphens_added": laid.hyphens.len(),
                "overflows": laid.overflowed,
            });
            if matches!(
                text.frame,
                Frame::Box { fit: Fit::Best, .. }
                    | Frame::Path {
                        fit: PathFit::Best,
                        ..
                    }
            ) {
                row["size_set_by"] = "frame".into();
            }
            rows.insert(self.layer(id)?, row);
        }
        Ok((!rows.is_empty()).then_some(Value::Object(rows)))
    }

    pub(crate) fn updates(
        &mut self,
        run: koharu_pipeline::RunId,
        events: &[koharu_pipeline::Event],
    ) -> Result<Value> {
        let mut values = serde_json::to_value(events)?;
        let values = values.as_array_mut().context("expected run events")?;
        for event in &mut *values {
            self.event_page(event)?;
            if let Some(outcome) = event.get_mut("outcome") {
                self.event_page(outcome)?;
            }
            if let Some(fields) = event.as_object_mut() {
                fields.remove("run");
            }
        }
        let failures: Vec<_> = values
            .iter()
            .filter(|event| event["kind"] == "failed")
            .cloned()
            .collect();
        let status = match values.last() {
            Some(event) if event["kind"] == "ended" => event["outcome"].clone(),
            Some(event) if event["kind"] == "queued" => json!({"kind":"queued"}),
            _ => json!({"kind":"running"}),
        };
        let seen = self.waited.insert(run, values.len()).unwrap_or_default();
        Ok(
            json!({"status":status,"events":values.get(seen..).unwrap_or_default(), "failures":failures}),
        )
    }

    fn event_page(&self, value: &mut Value) -> Result<()> {
        if let Some(id) = value.get_mut("page") {
            *id = self.page(serde_json::from_value(id.take())?)?.into();
        }
        Ok(())
    }

    pub(crate) fn error(&self, error: ToolExecutionError) -> ToolExecutionError {
        let message = error.to_string();
        if message.len() < 36 || !message.contains('-') {
            return error;
        }
        let mut short = message.clone();
        for (i, id) in self.pages.iter().enumerate() {
            short = short.replace(&id.to_string(), &format!("p{}", i + 1));
        }
        for (kind, ids) in [("b", &self.blocks), ("l", &self.layers)] {
            for (i, id) in ids.iter().enumerate() {
                short = short.replace(&id.to_string(), &format!("{kind}{}", i + 1));
            }
        }
        if short == message {
            error
        } else {
            failed(short)
        }
    }
}

/// Resolve a panel call after validating its short form, before deserializing
/// it into the same typed arguments as the MCP tool.
pub struct Panel<T>(pub T);

impl<T: Tool<Error = ToolExecutionError>> Tool for Panel<T> {
    const NAME: &'static str = T::NAME;
    type Args = Value;
    type Output = T::Output;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        match T::NAME {
            "get_page"=>"Page, scan and nested layers in reading order, with drawn text under lettering. Use get_layer for paths and masks.".into(),
            "get_layer"=>"Full layer and children.".into(),
            "edit"=>"Apply all ops as one undo step or none. Returns changes and drawn text under lettering. If size_set_by is frame, change the frame or fit, not the size.".into(),
            "run"=>"Run stages in the background, replacing their prior output. Returns a run ID for wait.".into(),
            "wait" => "Wait up to 30 seconds for new events, status and failures.".into(),
            "unload"=>"Release idle pipeline models after current GPU work.".into(),
            "view"=>"View an edited page or raw scan at up to 1280 px. Crop to read small text.".into(),
            _ => self.0.description(),
        }
    }
    fn annotations(&self) -> ToolAnnotations {
        self.0.annotations()
    }

    fn parameters(&self) -> Value {
        fn adapt(schema: &mut Value, field: &str, edit: bool) {
            let Some(obj) = schema.as_object_mut() else {
                return;
            };
            obj.remove("title");
            let label = edit
                && matches!(field, "page" | "layer" | "parent" | "id")
                && obj.get("type").is_some_and(|t| {
                    t == "string"
                        || t.as_array()
                            .is_some_and(|values| values.iter().any(|v| v == "string"))
                });
            if obj.get("format").is_some_and(|f| f == "uuid") || label {
                let prefix = match field {
                    "page" | "pages" => "p",
                    "blocks" => "b",
                    "parent" | "layer" => "[bl]",
                    "id" => "",
                    _ => return,
                };
                let pattern = match (prefix, label) {
                    ("", _) => r"^\$[a-zA-Z0-9_.-]+$".to_owned(),
                    (_, true) => format!(r"^({prefix}[1-9][0-9]*|\$[a-zA-Z0-9_.-]+)$"),
                    _ => format!("^{prefix}[1-9][0-9]*$"),
                };
                obj.remove("format");
                obj.remove("description");
                obj.insert("pattern".into(), pattern.into());
            }
            if let Some(properties) = obj.get_mut("properties").and_then(Value::as_object_mut) {
                for (key, child) in properties {
                    adapt(child, key, edit);
                }
            }
            if let Some(items) = obj.get_mut("items") {
                adapt(items, field, edit);
            }
            for keyword in ["oneOf", "anyOf", "allOf"] {
                if let Some(items) = obj.get_mut(keyword).and_then(Value::as_array_mut) {
                    for item in items {
                        adapt(item, field, edit);
                    }
                }
            }
        }
        let mut schema = self.0.parameters();
        adapt(&mut schema, "", T::NAME == "edit");
        schema
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        mut args: Value,
    ) -> Result<Self::Output, Self::Error> {
        let tools = project(context)?;
        let task = tools
            .task
            .as_ref()
            .ok_or_else(|| failed("no active chat"))?;
        let scene = tools.session().lock().project();
        task.lock()
            .arguments(&scene, Self::NAME, &mut args)
            .map_err(failed)?;
        let typed = serde_json::from_value(args).map_err(failed)?;
        self.0
            .call(context, typed)
            .await
            .map_err(|error| task.lock().error(error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_and_area_resolve_only_their_typed_targets_inside_the_assignment() {
        let (_dir, session) = texts::chapter();
        let scene = session.project();
        let page = scene.pages().next().unwrap().id;
        let block = scene.story(page).unwrap()[0];
        let mut task = Task::default();
        task.begin(
            &scene,
            guard::Selection {
                pages: scene.pages().take(2).map(|p| p.id).collect(),
                ..Default::default()
            },
        )
        .unwrap();
        let mut export = json!({"pages":["p1"],"destination":"p1/b1.cbz"});
        task.arguments(&scene, "export", &mut export).unwrap();
        assert_eq!(export, json!({"pages":[page],"destination":"p1/b1.cbz"}));
        for mut args in [
            json!({}),
            json!({"pages":["p1","p3"]}),
            json!({"pages":["b1"]}),
        ] {
            assert!(task.arguments(&scene, "export", &mut args).is_err());
        }
        let mut run =
            json!({"target":{"area":{"page":"p1","onto":{"layer":"b1"},"prompt":"p1 b1"}}});
        task.arguments(&scene, "run", &mut run).unwrap();
        assert_eq!(
            run["target"]["area"],
            json!({"page":page,"onto":{"layer":block},"prompt":"p1 b1"})
        );
        assert!(
            task.arguments(&scene, "run", &mut json!({"target":{"area":"p1"}}))
                .is_err()
        );
    }
}
