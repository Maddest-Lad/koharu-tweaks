//! A fluency pass owns editorial decisions, distinct from outstanding pipeline
//! jobs. Stable layer IDs and read stamps live in the chat, never in the scene.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{Context as _, Result, bail, ensure};
use koharu_pipeline::Translations;
use koharu_scene::{Bounds, Content, Edit, Hash, LayerId, Op, PageId, Project};
use rig_core::{
    completion::message::ToolResultContent,
    tool::{Tool, ToolContext, ToolExecutionError},
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Task, guard::Selection, review::Ranges};
use crate::{
    Tools, failed, project, schema,
    tools::{View, ViewArgs},
};

pub(super) const BATCH: usize = 8;
pub(crate) const REPLY_LIMIT: u64 = 16_384;
const QUESTION_LIMIT: usize = 360;
const CANDIDATE_LIMIT: usize = 500;

/// None on a follow-up means keep the chat's workflow. An explicit choice
/// travels with the message, so editing its wording doesn't change the tools.
#[derive(Clone, Debug, Deserialize, Serialize, specta::Type)]
#[serde(rename_all = "snake_case")]
pub enum Workflow {
    Fluency {
        direct_model: Option<String>,
    },
    General,
    Resume {
        stage: Option<ReviewStage>,
        direct_model: Option<String>,
    },
}

#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    Deserialize,
    Serialize,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    JsonSchema,
    specta::Type,
)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStage {
    #[default]
    Editorial,
    Reconciliation,
    Final,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema, specta::Type, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Resolution {
    #[schemars(skip)]
    Corrected,
    Retained,
    Ambiguous,
    NeedsReview,
}

#[derive(Clone, Deserialize, Serialize)]
struct Question {
    page: PageId,
    stamp: Hash,
    question: String,
    candidate: Option<String>,
    resolution: Option<Resolution>,
    // A new user message can supply evidence even without a scene change.
    #[serde(skip)]
    settled_this_turn: bool,
}

impl Question {
    fn settle(&mut self, stamp: Hash, resolution: Resolution) {
        self.stamp = stamp;
        self.resolution = Some(resolution);
        self.settled_this_turn = true;
    }
}

#[derive(Debug, Serialize, specta::Type)]
struct Decision {
    page: String,
    block: String,
    question: String,
    candidate: Option<String>,
    resolution: Option<Resolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    current: Option<String>,
}

#[derive(Debug, Serialize, specta::Type)]
pub(crate) struct EditorialProgress {
    pub(crate) stage: ReviewStage,
    pub(crate) batch: Option<(usize, usize)>,
    direct_model: Option<String>,
    decisions: Vec<Decision>,
}

impl EditorialProgress {
    pub(crate) fn open(&self) -> Vec<&str> {
        self.decisions
            .iter()
            .filter(|q| q.resolution.is_none())
            .map(|q| q.block.as_str())
            .collect()
    }
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct Fluency {
    pub(crate) stage: ReviewStage,
    // A review may opt one model out of reasoning. Switching models must
    // never carry the override over to a different provider or instance.
    pub(crate) direct_model: Option<String>,
    // The preset can be sent long after the chat started. Keep the edited
    // brief and cast notes even when that turn falls outside both windows.
    pub(super) brief: String,
    questions: BTreeMap<LayerId, Question>,
    #[serde(skip)]
    pub(crate) turn: Turn,
}

impl Fluency {
    // A last mark and an explicit stage change can arrive together.
    // Confirm the same stage twice without resetting the progress guard.
    pub(super) fn set_stage(&mut self, stage: ReviewStage) {
        self.stage = stage;
        if stage > self.turn.furthest {
            self.turn.furthest = stage;
            self.turn.advance();
        }
    }

    pub(super) fn edited(&mut self, id: LayerId, stamp: Hash) {
        if let Some(q) = self.questions.get_mut(&id) {
            q.settle(stamp, Resolution::Corrected);
        }
        if self.turn.edited.insert(id) {
            self.turn.advance();
        }
    }
}

/// The loop guard spans automatic retries, but a new request can ask to
/// recheck pages. Keep these counters separate from the durable coverage.
#[derive(Clone, Default)]
pub(crate) struct Turn {
    // A user-directed final check reports partial work without resuming it.
    pub(crate) report_only: bool,
    // The next user message can redirect the review. Automatic retries
    // and batches within the same request share the chosen scope.
    pub(super) scope_fixed: bool,
    // A later user request may need a scan that is no longer in context.
    views: HashSet<Hash>,
    furthest: ReviewStage,
    reviewed: BTreeSet<PageId>,
    edited: BTreeSet<LayerId>,
    pub(crate) advances: u64,
    rounds: u8,
    generated: u64,
}

impl Turn {
    fn advance(&mut self) {
        self.advances += 1;
        self.rounds = 0;
        self.generated = 0;
    }

    pub(super) fn acknowledge(&mut self, pages: impl Iterator<Item = PageId>) {
        let before = self.reviewed.len();
        self.reviewed.extend(pages);
        if before != self.reviewed.len() {
            self.advance();
        }
    }

    pub(crate) fn tick(&mut self, output: Option<u64>) {
        self.generated = self.generated.saturating_add(output.unwrap_or(0));
        // Long model turns reach the same decision deadline as many short ones.
        self.rounds = self.rounds.saturating_add(1).max(match self.generated {
            REPLY_LIMIT.. => 9,
            8192.. => 6,
            4096.. => 3,
            _ => 0,
        });
    }

    pub(crate) fn pressure(&self) -> u8 {
        (self.rounds / 3).min(4)
    }
}

impl Task {
    pub fn submit(
        &mut self,
        scene: &Project,
        selection: Selection,
        workflow: Option<Workflow>,
        prompt: &str,
    ) -> Result<()> {
        let mut next = self.clone();
        let mut report_only = false;
        match workflow {
            Some(Workflow::General) if next.fluency.is_none() => (),
            Some(Workflow::Resume {
                stage,
                direct_model,
            }) => {
                let review = next.fluency.as_mut().context("no active fluency review")?;
                review.direct_model = direct_model;
                if let Some(stage) = stage {
                    report_only = stage == ReviewStage::Final;
                    // Asking for a status report must not change where “continue” resumes.
                    if !report_only {
                        review.stage = stage;
                    }
                    // A user explicitly revisiting doubts may have supplied the
                    // missing evidence. Agent stage changes alone never reopen them.
                    if stage == ReviewStage::Reconciliation {
                        for q in review.questions.values_mut() {
                            if matches!(
                                q.resolution,
                                Some(Resolution::Ambiguous | Resolution::NeedsReview)
                            ) {
                                q.resolution = None;
                            }
                        }
                    }
                }
            }
            Some(change) => {
                next.fluency = if let Workflow::Fluency { direct_model } = change {
                    Some(Fluency {
                        direct_model,
                        brief: prompt.to_owned(),
                        ..Default::default()
                    })
                } else {
                    None
                };
                next.guard = Default::default();
                next.review = Default::default();
                next.cursor = None;
            }
            None => (),
        }
        if let Some(review) = &mut next.fluency {
            // A user correction grants a fresh attempt, even after a pause.
            review.turn = Turn {
                report_only,
                furthest: review.stage,
                ..Default::default()
            };
            for q in review.questions.values_mut() {
                q.settled_this_turn = false;
            }
        }
        next.begin(scene, selection)?;
        *self = next;
        Ok(())
    }

    fn block_id(&self, scene: &Project, name: &str) -> Result<LayerId> {
        let mut value = json!(name);
        self.resolve(scene, &mut value, "block", false)?;
        let id = serde_json::from_value(value)?;
        ensure!(self.guard.scope.contains(scene, id), "out_of_scope {name}");
        Ok(id)
    }

    pub(super) fn check_translations(&self, scene: &Project, edit: &Edit) -> Result<()> {
        let review = self.fluency.as_ref().context("no active fluency review")?;
        ensure!(
            !review.turn.report_only
                && matches!(
                    review.stage,
                    ReviewStage::Editorial | ReviewStage::Reconciliation
                ),
            "Use set_stage to enter editorial or reconciliation before editing."
        );
        let mut targets = BTreeSet::new();
        ensure!(!edit.ops.is_empty(), "Provide at least one translation.");
        for op in &edit.ops {
            let Op::SetText { layer, text } = op else {
                bail!("Only set_text is allowed in a fluency review.")
            };
            let id = LayerId(layer.uuid().context("expected an existing block")?);
            ensure!(
                !text.trim().is_empty() && targets.insert(id),
                "A block takes one nonblank translation."
            );
            let name = self.layer(id)?;
            let Content::Block(block) = &scene.layer(id)?.content else {
                bail!("Not a translation: {name}")
            };
            ensure!(
                scene.locked_at(id).is_none(),
                "Skip {name}. The block or a parent layer is locked. No edits applied."
            );
            ensure!(
                !block.source.content.text().trim().is_empty(),
                "Skip {name}. Source text is missing. No edits applied."
            );
            ensure!(
                block
                    .translation
                    .as_ref()
                    .is_some_and(|t| !t.content.text().trim().is_empty()),
                "Skip {name}. There is no existing translation to edit. No edits applied."
            );
            if let Some(q) = review.questions.get(&id)
                && q.settled_this_turn
                && q.stamp == Self::stamp(scene, id)?
            {
                ensure!(
                    block
                        .translation
                        .as_ref()
                        .is_some_and(|t| t.content.text() == *text),
                    "Already decided {name}. Leave it alone until the text or user instructions change."
                );
            }
        }
        Ok(())
    }

    pub(super) fn editorial_progress(
        &self,
        scene: &Project,
        translations: &Translations,
        review: &Fluency,
        remaining: &Ranges,
    ) -> Result<EditorialProgress> {
        let order: Vec<_> = scene.pages().map(|p| p.id).collect();
        let mut blocked: BTreeSet<_> = self.deferred.values().map(|d| d.page).collect();
        for (&id, &page) in &self.guard.scope.layers {
            if !self.guard.scope.contains(scene, id) {
                blocked.insert(page);
            }
        }
        for &id in self.problems.keys() {
            if let Ok((page, _)) = scene.parent(id)
                && self.guard.seen.get(&id) == Some(&Self::stamp(scene, id)?)
            {
                blocked.insert(page.id);
            }
        }
        let batch = remaining.iter().find_map(|&(start, end)| {
            let available = |n: &usize| !blocked.contains(&order[*n - 1]);
            let first = (start..=end).find(available)?;
            let last = (first..=end.min(first + BATCH - 1))
                .take_while(available)
                .last()?;
            Some((first, last))
        });
        let mut decisions = Vec::new();
        for (&id, q) in &review.questions {
            let scope = &self.guard.scope;
            if !scope.includes(q.page)
                || (!scope.layers.is_empty()
                    && !scope.layers.contains_key(&id)
                    && !scope.contains(scene, id))
            {
                continue;
            }
            let block = scene.layer(id).ok().and_then(|l| match &l.content {
                Content::Block(b)
                    if self.guard.scope.contains(scene, id)
                        && scene.parent(id).is_ok_and(|(p, _)| p.id == q.page) =>
                {
                    Some(b)
                }
                _ => None,
            });
            let resolution = if block.is_none() {
                Some(Resolution::NeedsReview)
            } else if Self::stamp(scene, id)? == q.stamp {
                q.resolution
            } else {
                None
            };
            let show = block.filter(|_| {
                resolution.is_none()
                    && review.stage == ReviewStage::Reconciliation
                    && translations.covering(q.page, id).next().is_none()
            });
            decisions.push(Decision {
                page: self.page(q.page)?,
                block: self.layer(id)?,
                question: q.question.clone(),
                candidate: q.candidate.clone(),
                resolution,
                source: show.map(|b| b.source.content.text()),
                current: show.and_then(|b| b.translation.as_ref().map(|t| t.content.text())),
            });
        }
        // Manual changes can invalidate a finished page before the next read.
        let stage = match review.stage {
            ReviewStage::Final if batch.is_some() => ReviewStage::Editorial,
            stage => stage,
        };
        Ok(EditorialProgress {
            stage,
            batch,
            decisions,
            direct_model: review.direct_model.clone(),
        })
    }

    fn decide(
        &mut self,
        scene: &Project,
        translations: &Translations,
        action: Action,
    ) -> Result<Value> {
        let progress = self.progress(scene, translations)?;
        let status = progress.editorial.context("no active review")?;
        match action {
            Action::Stage(stage) => {
                use ReviewStage::*;
                if matches!(stage, Reconciliation | Final) {
                    ensure!(
                        status.batch.is_none(),
                        "Finish the remaining pages in editorial first: {:?}",
                        status.batch
                    );
                }
                if stage == Final {
                    ensure!(
                        status.open().is_empty(),
                        "Resolve open decisions first: {:?}",
                        status.open()
                    );
                }
                self.fluency.as_mut().unwrap().set_stage(stage);
                Ok(json!({
                    "stage":stage, "open_decisions":status.open(), "next_batch":status.batch,
                    "reviewed":progress.reviewed, "remaining":progress.remaining, "confirmed_edits":progress.confirmed.len(),
                }))
            }
            Action::Defer(Ask {
                block,
                question,
                candidate,
            }) => {
                ensure!(
                    status.stage == ReviewStage::Editorial,
                    "Defer during editorial only."
                );
                ensure!(
                    !question.trim().is_empty()
                        && question.chars().count() <= QUESTION_LIMIT
                        && candidate
                            .as_ref()
                            .is_none_or(|s| s.chars().count() <= CANDIDATE_LIMIT),
                    "Ask one question in 1–{QUESTION_LIMIT} characters. Suggested wording is optional, up to {CANDIDATE_LIMIT} characters."
                );
                let (id, page, stamp) = self.decision_target(scene, translations, &block)?;
                let review = self.fluency.as_mut().unwrap();
                ensure!(
                    !review.questions.contains_key(&id),
                    "Decision already recorded. Revisit in reconciliation."
                );
                review.questions.insert(
                    id,
                    Question {
                        page,
                        stamp,
                        question,
                        candidate,
                        resolution: None,
                        settled_this_turn: false,
                    },
                );
                review.turn.advance();
                Ok(json!({"deferred":block}))
            }
            Action::Resolve(Close { block, resolution }) => {
                ensure!(
                    status.stage == ReviewStage::Reconciliation,
                    "Resolve during reconciliation."
                );
                let (id, _, stamp) = self.decision_target(scene, translations, &block)?;
                let review = self.fluency.as_mut().unwrap();
                let q = review.questions.get_mut(&id).context("unknown decision")?;
                ensure!(
                    q.stamp != stamp || q.resolution.is_none(),
                    "Already resolved. Reconsider only with new evidence."
                );
                ensure!(
                    resolution != Resolution::Corrected,
                    "Apply the correction with edit. That resolves it automatically."
                );
                q.settle(stamp, resolution);
                review.turn.advance();
                // A correction still needs a fresh page mark. A decision alone
                // can finish the review without asking for another model turn.
                if progress.remaining.is_empty() && status.open() == [block.as_str()] {
                    review.set_stage(ReviewStage::Final);
                }
                Ok(json!({"block":block,"resolution":resolution,"stage":review.stage}))
            }
        }
    }

    fn decision_target(
        &self,
        scene: &Project,
        translations: &Translations,
        block: &str,
    ) -> Result<(LayerId, PageId, Hash)> {
        let id = self.block_id(scene, block)?;
        let page = scene.parent(id)?.0.id;
        ensure!(
            translations.covering(page, id).next().is_none() && !self.deferred.contains_key(&id),
            "Pending translation. Skip this block."
        );
        let stamp = Self::stamp(scene, id)?;
        ensure!(
            self.guard.seen.get(&id) == Some(&stamp),
            "Reread {block} and reconsider its current text."
        );
        Ok((id, page, stamp))
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChangeStage {
    stage: ReviewStage,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Ask {
    #[schemars(regex(pattern = "^b[1-9][0-9]*$"))]
    block: String,
    #[schemars(length(min = 1, max = QUESTION_LIMIT))]
    question: String,
    #[schemars(length(max = CANDIDATE_LIMIT))]
    candidate: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Close {
    #[schemars(regex(pattern = "^b[1-9][0-9]*$"))]
    block: String,
    resolution: Resolution,
}

enum Action {
    Stage(ReviewStage),
    Defer(Ask),
    Resolve(Close),
}

macro_rules! decision_tool {
    ($tool:ident, $name:literal, $description:literal, $args:ty, $action:expr) => {
        pub(crate) struct $tool;

        impl Tool for $tool {
            const NAME: &'static str = $name;
            type Args = $args;
            type Output = Value;
            type Error = ToolExecutionError;

            fn description(&self) -> String {
                $description.into()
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
                    .decide(&session.project(), &translations, ($action)(args))
                    .map_err(failed)
            }
        }
    };
}

decision_tool!(
    SetStage,
    "set_stage",
    "Return to editorial for a correction, revisit deferred lines in reconciliation, or finish with final. Marking the last page advances the stage automatically.",
    ChangeStage,
    |args: ChangeStage| Action::Stage(args.stage)
);
decision_tool!(
    Defer,
    "defer_decision",
    "Park a specific wording question for one block. Keep reviewing the rest of its page.",
    Ask,
    Action::Defer
);
decision_tool!(
    Resolve,
    "resolve_decision",
    "In reconciliation retain a line, preserve ambiguity, or flag for user review. An edit resolves a correction automatically.",
    Close,
    Action::Resolve
);

pub(crate) struct EditTranslations;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Rewrites {
    label: String,
    edits: Vec<Rewrite>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Rewrite {
    #[schemars(regex(pattern = "^b[1-9][0-9]*$"))]
    block: String,
    text: String,
}

impl Tool for EditTranslations {
    const NAME: &'static str = "edit";
    type Args = Rewrites;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Replace existing English translations, including SFX, by block (b1 etc.) in a single undo step. Include only changed, unlocked lines.".into()
    }
    fn parameters(&self) -> Value {
        schema::<Self::Args>()
    }
    async fn call(
        &self,
        context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Value, Self::Error> {
        Tools::write(context, move |tools| {
            let mut session = tools.session().lock();
            let scene = session.project();
            let task = tools
                .task
                .as_ref()
                .ok_or_else(|| failed("no active chat"))?;
            let ops = {
                let task = task.lock();
                args.edits
                    .into_iter()
                    .map(|change| {
                        Ok(Op::SetText {
                            layer: task.block_id(&scene, &change.block)?.into(),
                            text: change.text,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
                    .map_err(failed)?
            };
            tools.apply(
                &mut session,
                Edit {
                    label: args.label,
                    ops,
                },
            )
        })
        .await
    }
}

pub(crate) struct Inspect;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Visual {
    /// A block whose English depends on a visual detail. For example b17.
    #[schemars(regex(pattern = "^b[1-9][0-9]*$"))]
    block: String,
    /// Show the full page for speaker or action context instead of the close-up.
    #[serde(default)]
    full_page: bool,
}

impl Tool for Inspect {
    const NAME: &'static str = "view";
    type Args = Visual;
    type Output = ToolResultContent;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Check the Japanese print for one uncertain line after get_texts. Only if the answer would change the edit.".into()
    }
    fn parameters(&self) -> Value {
        schema::<Self::Args>()
    }
    async fn call(
        &self,
        context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let tools = project(context)?;
        let task = tools
            .task
            .as_ref()
            .ok_or_else(|| failed("no active chat"))?;
        let scene = tools.session().lock().project();
        let (view, stamp) = task.lock().inspect(&scene, args).map_err(failed)?;
        let result = View.call(context, view).await?;
        if let Some(review) = &mut task.lock().fluency {
            review.turn.views.insert(stamp);
        }
        Ok(result)
    }
}

impl Task {
    fn inspect(&self, scene: &Project, args: Visual) -> Result<(ViewArgs, Hash)> {
        let review = self.fluency.as_ref().context("no active review")?;
        let id = self.block_id(scene, &args.block)?;
        ensure!(
            !self.deferred.contains_key(&id),
            "Skip pending translations."
        );
        let page = scene.parent(id)?.0.id;
        ensure!(
            self.current_read(scene, page)?,
            "Read the current page with get_texts first."
        );
        let scan = scene
            .page(page)?
            .background
            .as_ref()
            .context("no original scan")?;
        let region = if args.full_page {
            None
        } else {
            let Content::Block(b) = &scene.layer(id)?.content else {
                bail!("expected block")
            };
            let rect = b
                .source
                .bounds()
                .context("no source bounds")?
                .inflate(80.0, 80.0);
            Some(Bounds {
                x: rect.x0,
                y: rect.y0,
                width: rect.width(),
                height: rect.height(),
            })
        };
        let stamp = Hash::of(&serde_json::to_vec(&(page, scan, &region))?);
        ensure!(
            !review.turn.views.contains(&stamp),
            "Already viewed. Decide or defer."
        );
        Ok((
            ViewArgs {
                page,
                original: true,
                region,
            },
            stamp,
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::{
        guard::Focus,
        review::{Acknowledge, MarkReviewed},
        texts::{BUDGET, Read, chapter},
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[tokio::test]
    async fn fluency_bypasses_pending_pages_and_rereads_manual_replacements_after_failure() {
        use koharu_pipeline::{Pipeline, Request, Stage, Target};
        let (_dir, session) = chapter();
        let scene = session.project();
        let page = scene.pages().nth(1).unwrap().id;
        let block = scene.story(page).unwrap()[0];
        let mut task = Task::default();
        task.submit(
            &scene,
            Selection {
                pages: scene.pages().take(4).map(|p| p.id).collect(),
                ..Default::default()
            },
            Some(Workflow::Fluency { direct_model: None }),
            "Review the selected pages",
        )
        .unwrap();
        task.focus(&scene, Focus::Selection).unwrap();
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(Default::default()),
            koharu_renderer::Renderer::new(),
        );
        let run = tools
            .pipeline
            .run(
                tools.session().clone(),
                Request {
                    target: Target::Blocks(vec![block]),
                    stages: [Stage::Translate].into(),
                    config: None,
                },
            )
            .unwrap();
        let jobs = tools.pipeline.translations(tools.session());
        let rows = task
            .texts(&tools.session().lock(), &jobs, Read::All {}, BUDGET)
            .unwrap();
        assert_eq!(rows["pages"][1]["blocks"][0]["pending"], true);
        let question = Action::Defer(Ask {
            block: "b2".into(),
            question: "Which one?".into(),
            candidate: None,
        });
        assert!(task.decide(&scene, &jobs, question).is_err());
        assert_eq!(
            task.progress(&scene, &jobs)
                .unwrap()
                .editorial
                .unwrap()
                .batch,
            Some((1, 1))
        );
        let tools = tools.for_chat(Arc::new(Mutex::new(task)));
        let mut ctx = tools.tool_context();
        let mark = |ranges: Value| serde_json::from_value(json!({"reviewed":ranges})).unwrap();
        assert!(
            MarkReviewed
                .call(&mut ctx, mark(json!([[1, 4]])))
                .await
                .is_err()
        );
        let result = MarkReviewed
            .call(&mut ctx, mark(json!([[1, 1]])))
            .await
            .unwrap();
        assert_eq!(result["next_batch"], json!([3, 4]));
        MarkReviewed
            .call(&mut ctx, mark(json!([[3, 4]])))
            .await
            .unwrap();
        tools.pipeline.stop();
        tools
            .pipeline
            .history(run, std::time::Duration::from_secs(5))
            .await
            .unwrap();
        let rows = tools
            .revisit(&tokio_util::sync::CancellationToken::new())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rows[0]["id"], "b2");
        let status = json!(tools.review_progress().unwrap());
        assert!(status["editorial"]["batch"].is_null());
        assert_eq!(status["remaining"], json!([[2, 2]]));
        tools
            .session()
            .lock()
            .apply(Edit {
                label: "Manual".into(),
                ops: vec![Op::SetText {
                    layer: block.into(),
                    text: "Replaced".into(),
                }],
            })
            .unwrap();
        assert_eq!(
            json!(tools.review_progress().unwrap())["editorial"]["batch"],
            json!([2, 2])
        );
        super::super::texts::GetTexts
            .call(&mut ctx, Read::All {})
            .await
            .unwrap();
        let result = MarkReviewed
            .call(&mut ctx, mark(json!([[2, 2]])))
            .await
            .unwrap();
        assert_eq!(result["remaining"], json!([]));
        assert_eq!(result["stage"], "final");
        tools
            .session()
            .lock()
            .apply(Edit {
                label: "Manual".into(),
                ops: vec![Op::SetText {
                    layer: block.into(),
                    text: "New wording".into(),
                }],
            })
            .unwrap();
        let reopened = tools.review_progress().unwrap().unwrap().editorial.unwrap();
        assert_eq!(reopened.stage, ReviewStage::Editorial);
        assert_eq!(reopened.batch, Some((2, 2)));
    }

    #[tokio::test]
    async fn fluency_rechecks_manual_changes_and_restricts_the_entire_edit() {
        let (_dir, session) = chapter();
        let scene = session.project();
        let pages = scene.pages().take(2).map(|p| p.id).collect::<Vec<_>>();
        let first = scene.story(pages[0]).unwrap()[0];
        let mut task = Task::default();
        let jobs = Translations::default();
        task.submit(
            &scene,
            Selection {
                layers: vec![first],
                ..Default::default()
            },
            Some(Workflow::Fluency { direct_model: None }),
            "Review the selected block",
        )
        .unwrap();
        task.focus(&scene, Focus::Selection).unwrap();
        let read = task.texts(&session, &jobs, Read::All {}, BUDGET).unwrap();
        assert_eq!(read["pages"].as_array().unwrap().len(), 1);
        let defer = || {
            Action::Defer(Ask {
                block: "b1".into(),
                question: "A or B?".into(),
                candidate: Some("A".into()),
            })
        };
        task.decide(&scene, &jobs, defer()).unwrap();
        assert!(task.decide(&scene, &jobs, defer()).is_err());
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            koharu_pipeline::Pipeline::new(Default::default()),
            koharu_renderer::Renderer::new(),
        )
        .for_chat(Arc::new(Mutex::new(task)));
        let mut context = tools.tool_context();
        let mark = || serde_json::from_value::<Acknowledge>(json!({"reviewed":[[1,1]]})).unwrap();
        let marked = MarkReviewed.call(&mut context, mark()).await.unwrap();
        assert_eq!(marked["open_decisions"], json!(["b1"]));
        let state = tools.task.as_ref().unwrap();
        let before = state.lock().fluency.as_ref().unwrap().turn.advances;
        MarkReviewed.call(&mut context, mark()).await.unwrap();
        state
            .lock()
            .decide(&scene, &jobs, Action::Stage(ReviewStage::Reconciliation))
            .unwrap();
        assert!(
            state
                .lock()
                .decide(&scene, &jobs, Action::Stage(ReviewStage::Final))
                .is_err()
        );
        assert_eq!(state.lock().fluency.as_ref().unwrap().turn.advances, before);
        let saved = serde_json::to_vec(&*state.lock()).unwrap();
        *state.lock() = serde_json::from_slice(&saved).unwrap();
        assert_eq!(
            state.lock().fluency.as_ref().unwrap().stage,
            ReviewStage::Reconciliation
        );
        let settle = || {
            Action::Resolve(Close {
                block: "b1".into(),
                resolution: Resolution::Retained,
            })
        };
        let result = state.lock().decide(&scene, &jobs, settle()).unwrap();
        assert_eq!(result["stage"], "final");
        state
            .lock()
            .decide(&scene, &jobs, Action::Stage(ReviewStage::Reconciliation))
            .unwrap();
        assert!(state.lock().decide(&scene, &jobs, settle()).is_err());
        let rewrite = |text: &str| Edit {
            label: "Proofread".into(),
            ops: vec![Op::SetText {
                layer: first.into(),
                text: text.into(),
            }],
        };
        let mut session = tools.session().lock();
        state
            .lock()
            .fluency
            .as_mut()
            .unwrap()
            .turn
            .tick(Some(16384));
        tools.apply(&mut session, rewrite("Line 1")).unwrap();
        {
            let task = state.lock();
            let review = task.fluency.as_ref().unwrap();
            assert_eq!(review.turn.pressure(), 3);
            assert_eq!(
                review.questions[&first].resolution,
                Some(Resolution::Retained)
            );
        }
        assert!(
            tools
                .apply(&mut session, rewrite("Changed my mind"))
                .is_err()
        );
        let mut invalid = rewrite("Forbidden");
        invalid.ops.push(Op::RemovePage {
            page: pages[0].into(),
        });
        assert!(tools.apply(&mut session, invalid).is_err());
        assert_eq!(
            session.project().page(pages[0]).unwrap(),
            scene.page(pages[0]).unwrap()
        );
        session.apply(rewrite("Manual")).unwrap();
        let scene = session.project();
        assert!(state.lock().decide(&scene, &jobs, settle()).is_err());
        assert!(tools.apply(&mut session, rewrite("Stale")).is_err());
        let info = state
            .lock()
            .progress(&scene, &jobs)
            .unwrap()
            .editorial
            .unwrap();
        assert_eq!(info.open(), ["b1"]);
        assert_eq!(info.decisions[0].current.as_deref(), Some("Manual"));
        state
            .lock()
            .texts(&session, &jobs, Read::All {}, BUDGET)
            .unwrap();
        tools.apply(&mut session, rewrite("Reconsidered")).unwrap();
        drop(session);
        let status = json!(tools.review_progress().unwrap());
        assert_eq!(
            status["editorial"]["decisions"][0]["resolution"],
            "corrected"
        );
        assert_eq!(status["remaining"], json!([[1, 1]]));
        let mut session = tools.session().lock();
        assert!(tools.apply(&mut session, rewrite("Again")).is_err());
        state
            .lock()
            .submit(
                &session.project(),
                Selection::default(),
                None,
                "Use my spelling",
            )
            .unwrap();
        tools.apply(&mut session, rewrite("My spelling")).unwrap();
        session
            .apply(Edit {
                label: "Delete".into(),
                ops: vec![Op::RemoveLayer {
                    layer: first.into(),
                }],
            })
            .unwrap();
        let progress = state.lock().progress(&session.project(), &jobs).unwrap();
        let status = json!(progress);
        assert_eq!(status["issues"]["b1"], "missing");
        assert_eq!(status["remaining"], json!([[1, 1]]));
        assert!(status["editorial"]["batch"].is_null());
    }
}
