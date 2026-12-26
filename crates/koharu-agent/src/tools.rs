//! Koharu's tools on the open project, as rig's own tools: the scene's
//! queries but its undo history, which an agent can't act on, an edit of the
//! scene's ops, the pipeline's run, wait, stop, and unload, and a look at a
//! page. The in-app agent registers them with rig, and the MCP server serves
//! the same set to outside agents. A call finds the open project in the tool
//! context it runs with. The app adds its own tools to the set, which find
//! the project the same way.

use std::{collections::BTreeSet, io::Cursor, sync::Arc, time::Duration};

use base64::Engine as _;
use image::{
    DynamicImage, ImageFormat, Rgba, RgbaImage,
    imageops::{self, FilterType},
};
use koharu_pipeline::{Event, Pipeline, Request, RunId, Stage, Target};
use koharu_renderer::Renderer;
use koharu_scene::{Bounds, LayerId, Op, PageId, Query, Session, Transform};
use kurbo::{BezPath, Shape as _};
use parking_lot::Mutex;
use rig_agent::tool::ToolSet;
use rig_core::{
    completion::{
        ToolAnnotations,
        message::{ImageMediaType, ToolResultContent},
    },
    tool::{Tool, ToolContext, ToolExecutionError, validate::validate},
};
use schemars::{JsonSchema, generate::SchemaSettings};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Panel, Task, agent::Execution};

/// How long `wait` waits for a run to end, so an agent following a run
/// doesn't spend a turn on every look, as Codex waits on a long command for
/// up to 30 seconds before it answers.
const WAIT: Duration = Duration::from_secs(30);

/// The longer side of what `view` shows, as translation's sight is.
const SIGHT: u32 = 1280;

type Journal = dyn Fn(&koharu_scene::Project, &koharu_scene::PageChanges, &Task, &Value) -> anyhow::Result<()>
    + Send
    + Sync;

/// What the tools work on: one open project, with the pipeline that runs its
/// stages and the renderer that draws its pages.
#[derive(Clone)]
pub struct Tools {
    session: Arc<Mutex<Session>>,
    pub(crate) pipeline: Pipeline,
    renderer: Renderer,
    pub(crate) task: Option<Arc<Mutex<Task>>>,
    journal: Option<Arc<Journal>>,
}

impl Tools {
    /// The tools on `session`, running stages on `pipeline` and drawing pages
    /// with `renderer`.
    pub fn new(session: Arc<Mutex<Session>>, pipeline: Pipeline, renderer: Renderer) -> Self {
        Self {
            session,
            pipeline,
            renderer,
            task: None,
            journal: None,
        }
    }

    /// The agent's own tools, the same whichever project is open.
    pub fn toolset() -> ToolSet {
        let mut tools = ToolSet::default();
        tools.add_tool(GetProject);
        tools.add_tool(GetPage);
        tools.add_tool(GetLayer);
        tools.add_tool(Edit);
        tools.add_tool(Run);
        tools.add_tool(Wait);
        tools.add_tool(Stop);
        tools.add_tool(Unload);
        tools.add_tool(View);
        tools
    }

    pub fn panel_toolset() -> ToolSet {
        let mut tools = ToolSet::default();
        tools.add_tool(crate::panel::guard::Outline);
        tools.add_tool(crate::panel::texts::GetTexts);
        tools.add_tool(crate::panel::review::MarkReviewed);
        tools.add_tool(Panel(GetPage));
        tools.add_tool(Panel(GetLayer));
        tools.add_tool(Panel(Edit));
        tools.add_tool(Panel(Run));
        tools.add_tool(Panel(Wait));
        tools.add_tool(Panel(Stop));
        tools.add_tool(Panel(Unload));
        tools.add_tool(Panel(View));
        tools
    }

    pub(crate) fn fluency_toolset() -> ToolSet {
        use crate::panel::fluency;
        let mut tools = ToolSet::default();
        tools.add_tool(crate::panel::guard::Outline);
        tools.add_tool(crate::panel::texts::GetTexts);
        tools.add_tool(crate::panel::review::MarkReviewed);
        tools.add_tool(fluency::EditTranslations);
        tools.add_tool(fluency::Inspect);
        tools.add_tool(fluency::SetStage);
        tools.add_tool(fluency::Defer);
        tools.add_tool(fluency::Resolve);
        tools
    }

    pub fn for_chat(mut self, task: Arc<Mutex<Task>>) -> Self {
        self.task = Some(task);
        self
    }

    pub fn journal(
        mut self,
        save: impl Fn(
            &koharu_scene::Project,
            &koharu_scene::PageChanges,
            &Task,
            &Value,
        ) -> anyhow::Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.journal = Some(Arc::new(save));
        self
    }

    pub fn session(&self) -> &Arc<Mutex<Session>> {
        &self.session
    }

    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// The context a call on this project runs with.
    pub fn tool_context(&self) -> ToolContext {
        ToolContext::default().with_scope(Arc::new(self.clone()))
    }

    /// A blocking write can outlive its caller. Report the receipt from the
    /// worker, before returning to Rig, so a dropped stream cannot lose it.
    pub async fn write<T: serde::Serialize + Send + 'static>(
        context: &ToolContext,
        write: impl FnOnce(Arc<Self>) -> Result<T, ToolExecutionError> + Send + 'static,
    ) -> Result<T, ToolExecutionError> {
        let tools = project(context)?;
        let execution = context.scope::<Execution>();
        tokio::task::spawn_blocking(move || {
            let task = tools.task.clone();
            let result = write(tools).map_err(|error| match task {
                Some(task) => task.lock().error(error),
                None => error,
            });
            if let Some(execution) = execution {
                match &result {
                    Ok(value) => execution.finish(serde_json::to_value(value).ok(), None),
                    Err(error) => execution.finish(None, Some(error.to_string())),
                }
            }
            result
        })
        .await
        .map_err(failed)?
    }

    /// The project's outline, which goes with each of the agent's requests.
    pub fn context(&self) -> anyhow::Result<Value> {
        self.read(Query::GetProject, outline)
    }

    fn read(&self, query: Query, cut: fn(&mut Value)) -> anyhow::Result<Value> {
        let (scene, answer, translations) = {
            let session = self.session.lock();
            (
                session.project(),
                session.query(query.clone())?,
                self.task
                    .as_ref()
                    .map(|_| self.pipeline.translations(&self.session)),
            )
        };
        let mut answer = serde_json::to_value(answer)?;
        cut(&mut answer);
        if let (Some(task), Some(translations)) = (&self.task, translations) {
            let mut task = task.lock();
            task.observe(&scene)?;
            task.answer(&scene, &query, &mut answer, &translations)?;
            // A page whose text can't be laid out is still read.
            if let Query::GetPage { page } = query
                && let Ok(Some(rows)) = task.lettered(
                    &scene,
                    &self.renderer,
                    &scene.story(page)?.into_iter().collect(),
                )
            {
                answer["lettering"] = rows;
            }
        }
        Ok(answer)
    }

    pub fn apply(
        &self,
        session: &mut Session,
        edit: koharu_scene::Edit,
    ) -> Result<Value, ToolExecutionError> {
        if let Some(task) = &self.task {
            let mut task = task.lock();
            task.check(
                &session.project(),
                &edit,
                &self.pipeline.translations(&self.session),
            )
            .map_err(failed)?;
            let before = session.project();
            let mut next = task.clone();
            let (_, receipt) = session
                .apply_with(edit, |scene, pages, layers, created| {
                    next.observe(scene)?;
                    let mut result = next.change(&before, scene, pages, layers, created)?;
                    // A text that can't be laid out is still edited.
                    if next.fluency.is_none()
                        && let Ok(Some(rows)) = next.lettered(scene, &self.renderer, layers)
                    {
                        result["lettering"] = rows;
                    }
                    if let Some(save) = &self.journal {
                        save(scene, pages, &next, &result)?;
                    }
                    anyhow::Ok(result)
                })
                .map_err(failed)?;
            *task = next;
            return Ok(receipt);
        }
        serde_json::to_value(session.apply(edit).map_err(failed)?).map_err(failed)
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct PageArgs {
    /// The page.
    page: PageId,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct LayerArgs {
    /// The layer to read.
    layer: LayerId,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EditArgs {
    /// What the edit does, for the undo menu.
    label: String,
    /// The ops, applied in order. A later op can refer to a page or layer an
    /// earlier one made by the `$label` it gave as `id`.
    ops: Vec<Op>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RunArgs {
    /// What the run works on.
    target: Target,
    /// The stages to run; each page's run in the order detect, recognize,
    /// inpaint, translate.
    stages: BTreeSet<Stage>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct WaitArgs {
    /// The run, as `run` answered it.
    run: RunId,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ViewArgs {
    /// The page.
    pub(crate) page: PageId,
    /// Look at the page's scan alone, as it was imported, without its layers:
    /// what a block's source says, whether or not it's been cleaned up.
    #[serde(default)]
    pub(crate) original: bool,
    /// The part of the page to look at, in page pixels, such as a block's
    /// source bounds with some room around them; the whole page when left
    /// out.
    pub(crate) region: Option<Bounds>,
}

// schemars leaves `properties` out of a struct without fields, and LM Studio
// refuses a request when one of its tools has none.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("properties" = {}))]
struct NoArgs {}

struct GetProject;

impl Tool for GetProject {
    const NAME: &'static str = "get_project";
    type Args = NoArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "The project's pages in order, each with how many blocks it has and how many are translated."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<NoArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(&self, context: &mut ToolContext, _: NoArgs) -> Result<Value, Self::Error> {
        query(context, Query::GetProject, outline).await
    }
}

struct GetPage;

impl Tool for GetPage {
    const NAME: &'static str = "get_page";
    type Args = PageArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "A page with its size, its scan, and its layers nested in reading order: panels, \
         balloons, and blocks, each block with its source and translation. A path is shown by \
         its bounds; get_layer has it, with a layer's attributes, its mask, and its clean-up."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<PageArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(&self, context: &mut ToolContext, args: PageArgs) -> Result<Value, Self::Error> {
        let page = Query::GetPage { page: args.page };
        query(context, page, |page| sparse(&mut page["layers"])).await
    }
}

struct GetLayer;

impl Tool for GetLayer {
    const NAME: &'static str = "get_layer";
    type Args = LayerArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "One layer with all its values, and what's inside it as get_page shows it.".to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<LayerArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(&self, context: &mut ToolContext, args: LayerArgs) -> Result<Value, Self::Error> {
        let layer = Query::GetLayer { layer: args.layer };
        query(context, layer, |layer| sparse(&mut layer["children"])).await
    }
}

struct Edit;

impl Tool for Edit {
    const NAME: &'static str = "edit";
    type Args = EditArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Change the project with the scene's ops, all of them as one undo step, or none if one \
         fails. Answers what changed."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<EditArgs>()
    }

    async fn call(&self, context: &mut ToolContext, args: EditArgs) -> Result<Value, Self::Error> {
        let edit = koharu_scene::Edit {
            label: args.label,
            ops: args.ops,
        };
        Tools::write(context, move |tools| {
            tools.apply(&mut tools.session.lock(), edit)
        })
        .await
    }
}

struct Run;

impl Tool for Run {
    const NAME: &'static str = "run";
    type Args = RunArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Run the pipeline's stages on the project, some pages, some blocks, or a painted area, \
         replacing what they wrote before. Answers the run's id at once; the run goes on in the \
         background, and wait follows it."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<RunArgs>()
    }

    async fn call(&self, context: &mut ToolContext, args: RunArgs) -> Result<String, Self::Error> {
        let tools = project(context)?;
        if let Some(task) = &tools.task {
            let scene = tools.session.lock().project();
            task.lock()
                .check_target(&scene, &args.target)
                .map_err(failed)?;
        }
        let request = Request {
            target: args.target,
            stages: args.stages,
            config: None,
        };
        let run = tools
            .pipeline
            .run(Arc::clone(&tools.session), request)
            .map_err(failed)?;
        Ok(run.0.to_string())
    }
}

struct Stop;

impl Tool for Stop {
    const NAME: &'static str = "stop";
    type Args = NoArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Stop every run, running and queued. What they finished stays.".to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<NoArgs>()
    }

    async fn call(&self, context: &mut ToolContext, _: NoArgs) -> Result<String, Self::Error> {
        project(context)?.pipeline.stop();
        Ok("Every run is stopped.".to_owned())
    }
}

struct Unload;

impl Tool for Unload {
    const NAME: &'static str = "unload";
    type Args = NoArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Unload every model the pipeline loaded, as Edit → Unload Models does, once the GPU's \
         current work ends, to give its memory back. A later run loads what it needs again."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<NoArgs>()
    }

    async fn call(&self, context: &mut ToolContext, _: NoArgs) -> Result<String, Self::Error> {
        project(context)?.pipeline.unload();
        Ok("The models unload once the GPU's current work ends.".to_owned())
    }
}

struct Wait;

impl Tool for Wait {
    const NAME: &'static str = "wait";
    type Args = WaitArgs;
    type Output = Value;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Wait up to 30 seconds for a run to end, then answer what it told so far, in order: how \
         many page stages it does, each page's stages as they started and finished, or failed \
         on that page alone, and last, once it ended, how: done, failed with its reason, or \
         stopped."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<WaitArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(&self, context: &mut ToolContext, args: WaitArgs) -> Result<Value, Self::Error> {
        let tools = project(context)?;
        let history = tools.pipeline.history(args.run, WAIT);
        let events: Vec<Event> = if let Some(execution) = context.scope::<Execution>() {
            tokio::select! {
                _ = execution.stop.cancelled() => Err(failed("interrupted")),
                result = history => result.map_err(failed),
            }
        } else {
            history.await.map_err(failed)
        }?;
        if let Some(task) = &tools.task {
            return task.lock().updates(args.run, &events).map_err(failed);
        }
        serde_json::to_value(events).map_err(failed)
    }
}

pub(crate) struct View;

impl Tool for View {
    const NAME: &'static str = "view";
    type Args = ViewArgs;
    type Output = ToolResultContent;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Look at a page as the editor draws it, its translations and clean-ups included, or at its \
         scan alone, 1,280 pixels on its longer side. A region fills those, so look at one to read \
         small text."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<ViewArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_read_only(true)
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: ViewArgs,
    ) -> Result<ToolResultContent, Self::Error> {
        let tools = project(context)?;
        let jpeg = tokio::task::spawn_blocking(move || {
            let mut frame = tools
                .renderer
                .render(&tools.session.lock(), args.page)
                .map_err(failed)?;
            let mut area = frame.area();
            if let Some(region) = args.region {
                area = area.intersect(region.into());
                if area.is_zero_area() {
                    return Err(failed("the region is outside the page"));
                }
            }
            if args.original {
                frame = frame
                    .background()
                    .ok_or_else(|| failed("the page has no scan"))?
                    .cropped();
            }
            let jpeg = seen(&frame.rasterize_rect(area.expand()).map_err(failed)?)?;
            if let Some(task) = &tools.task {
                task.lock().visit(args.page);
            }
            Ok::<_, ToolExecutionError>(jpeg)
        })
        .await
        .map_err(failed)??;
        Ok(ToolResultContent::image_base64(
            jpeg,
            Some(ImageMediaType::JPEG),
            None,
        ))
    }
}

/// The open project the call runs on.
pub fn project(context: &ToolContext) -> Result<Arc<Tools>, ToolExecutionError> {
    context
        .scope::<Tools>()
        .ok_or_else(|| ToolExecutionError::other("no project is open"))
}

/// `query`'s answer, the project's own values, cut by `cut` to what a model
/// reads them for.
async fn query(
    context: &ToolContext,
    query: Query,
    cut: fn(&mut Value),
) -> Result<Value, ToolExecutionError> {
    let tools = project(context)?;
    tokio::task::spawn_blocking(move || tools.read(query, cut).map_err(failed))
        .await
        .map_err(failed)?
}

/// Takes each page's size and scan out of a project, which the page's own
/// answer has: a scan's hash is half of what a page takes in every request.
fn outline(project: &mut Value) {
    for page in project["pages"].as_array_mut().into_iter().flatten() {
        if let Value::Object(page) = page {
            page.retain(|key, _| !matches!(key.as_str(), "size" | "background"));
        }
    }
}

/// Cuts layers to what each is, where it is, and what it says, as Figma's
/// `get_metadata` answers a layer tree: whole, one page's can take more than a
/// small model's context.
fn sparse(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for key in ["outline", "path"] {
                let path = fields.get(key).and_then(Value::as_str);
                if let Some(Ok(path)) = path.map(BezPath::from_svg) {
                    let bounds = path.bounding_box().expand();
                    let bounds = json!({
                        "x": bounds.x0, "y": bounds.y0,
                        "width": bounds.width(), "height": bounds.height(),
                    });
                    fields.remove(key);
                    fields.insert("bounds".to_owned(), bounds);
                }
            }
            // A span's attributes are its marks, so only a layer's go.
            let layer = fields.contains_key("kind");
            fields.retain(|key, value| match key.as_str() {
                "attributes" | "mask" | "cleanup" if layer => false,
                "transform" => *value != json!(Transform::default()),
                _ => !value.is_null(),
            });
            fields.values_mut().for_each(sparse);
        }
        Value::Array(values) => values.iter_mut().for_each(sparse),
        _ => {}
    }
}

/// `error` as the model sees it, word for word: rig shows a model only the
/// kind of an error it wasn't handed as a tool error.
pub fn failed(error: impl ToString) -> ToolExecutionError {
    ToolExecutionError::other(error.to_string())
}

/// What the model is told when `arguments` don't fit `schema`.
pub(crate) fn refusal(schema: &Value, arguments: &Value) -> Option<String> {
    let problems = validate(schema, arguments).err()?;
    let problems = problems
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!(
        "the arguments don't fit the tool's schema: {problems}"
    ))
}

/// `T`'s schema with every subschema inlined: some providers refuse a tool
/// schema that refers to definitions. It names no meta-schema, which a model
/// has no use for and every tool would repeat.
pub fn schema<T: JsonSchema>() -> Value {
    let schema = SchemaSettings::draft2020_12()
        .with(|settings| {
            settings.inline_subschemas = true;
            settings.meta_schema = None;
        })
        .into_generator()
        .into_root_schema_for::<T>();
    serde_json::to_value(schema).unwrap_or_default()
}

/// `drawn` as the model sees it: over white, scaled to `SIGHT`, as a JPEG in
/// base 64.
fn seen(drawn: &RgbaImage) -> Result<String, ToolExecutionError> {
    let (width, height) = drawn.dimensions();
    let mut view = RgbaImage::from_pixel(width, height, Rgba([255; 4]));
    imageops::overlay(&mut view, drawn, 0, 0);
    let view = DynamicImage::ImageRgba8(view);
    let view = if width.max(height) > SIGHT {
        view.thumbnail(SIGHT, SIGHT)
    } else {
        view.resize(SIGHT, SIGHT, FilterType::CatmullRom)
    };
    let mut bytes = Vec::new();
    DynamicImage::ImageRgb8(view.to_rgb8())
        .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Jpeg)
        .map_err(failed)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

#[cfg(test)]
mod tests {
    use image::Rgb;
    use koharu_pipeline::PipelineConfig;
    use koharu_scene::{Background, Created, Hash, Ref};
    use rig_core::completion::message::DocumentSourceKind;
    use serde_json::json;

    use super::*;

    /// Tools on an empty project, with the pipeline and renderer at their
    /// defaults.
    fn open() -> (tempfile::TempDir, Tools) {
        let dir = tempfile::tempdir().expect("a folder");
        let session = Session::create(dir.path().join("test.khr"), koharu_scene::Meta::default())
            .expect("a project");
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        );
        (dir, tools)
    }

    fn add_page(tools: &Tools, width: u32, height: u32) -> PageId {
        let op = json!({"op": "add_page", "index": 0, "size": {"width": width, "height": height}});
        let change = tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "test".to_owned(),
                ops: vec![serde_json::from_value(op).expect("an op")],
            })
            .expect("a page");
        match change.created.first() {
            Some(Created::Page { id, .. }) => *id,
            _ => panic!("{change:?}"),
        }
    }

    #[tokio::test]
    async fn panel_refs_survive_reordering_and_are_never_reused() {
        let (_dir, tools) = open();
        let second = add_page(&tools, 140, 100);
        let first = add_page(&tools, 120, 100);
        let book = Arc::new(Mutex::new(Task::default()));
        let panel = tools.clone().for_chat(book.clone());
        let outline = panel.context().unwrap();
        assert_eq!(outline["pages"][0]["id"], "p1");
        assert!(!outline.to_string().contains(&first.to_string()));
        assert_eq!(tools.context().unwrap()["pages"][0]["id"], json!(first));
        let mut context = panel.tool_context();
        let edit = json!({"label":"letter", "ops":[
            {"op":"move_page","page":"p1","index":1},
            {"op":"add_layer","id":"$line","page":"p1","index":0,"layer":{"kind":"block","source":{}}},
            {"op":"set_text","layer":"$line","text":second.to_string()},
            {"op":"set_attribute","layer":"$line","namespace":"note","key":"id","value":"p2"}
        ]});
        assert_eq!(refusal(&Panel(Edit).parameters(), &edit), None);
        let result = Panel(Edit).call(&mut context, edit).await.unwrap();
        assert!(!result.to_string().contains(&first.to_string()));
        assert_eq!(panel.context().unwrap()["pages"][1]["id"], "p1");
        let value = Panel(GetPage)
            .call(&mut context, json!({"page":"p1"}))
            .await
            .unwrap();
        assert_eq!(value["size"]["width"], 120);
        assert_eq!(value["layers"][0]["id"], "b1");
        let layer = Panel(GetLayer)
            .call(&mut context, json!({"layer":"b1"}))
            .await
            .unwrap();
        assert_eq!(
            layer["translation"]["content"][0]["insert"],
            second.to_string()
        );
        assert_eq!(layer["attributes"]["note"]["id"], "p2");
        assert!(layer["mask"]["id"].as_str().unwrap().starts_with('l'));
        let outside = GetPage
            .call(&mut tools.tool_context(), PageArgs { page: first })
            .await
            .unwrap();
        assert_eq!(outside["id"], json!(first));
        assert_ne!(outside["layers"][0]["id"], "b1");
        let saved = serde_json::to_vec(&*book.lock()).unwrap();
        let reopened = tools.for_chat(Arc::new(Mutex::new(
            serde_json::from_slice(&saved).unwrap(),
        )));
        let mut context = reopened.tool_context();
        Panel(Edit)
            .call(
                &mut context,
                json!({"label":"replace","ops":[
                    {"op":"remove_layer","layer":"b1"},
                    {"op":"add_layer","page":"p1","index":0,"layer":{"kind":"block","source":{}}}
                ]}),
            )
            .await
            .unwrap();
        for id in ["b1", "b01", "p1", "b404"] {
            assert!(
                Panel(GetLayer)
                    .call(&mut context, json!({"layer":id}))
                    .await
                    .is_err()
            );
        }
        assert!(
            Panel(GetPage)
                .call(&mut context, json!({"page":first}))
                .await
                .is_err()
        );
        assert_eq!(
            Panel(GetLayer)
                .call(&mut context, json!({"layer":"b2"}))
                .await
                .unwrap()["id"],
            "b2"
        );
    }

    #[test]
    fn panel_schemas_validate_handles_without_changing_external_tools() {
        let fields = Panel(GetPage).parameters();
        assert_eq!(refusal(&fields, &json!({"page":"p5"})), None, "{fields}");
        // Rig's structural check deliberately ignores pattern and format.
        // Runtime validation belongs to the panel adapter and scene ID types.
        assert_eq!(fields["properties"]["page"]["pattern"], "^p[1-9][0-9]*$");
        assert_eq!(GetPage.parameters()["properties"]["page"]["format"], "uuid");
        assert!(serde_json::from_value::<PageArgs>(json!({"page":"p5"})).is_err());
        let schemas = Tools::panel_toolset().tool_definitions();
        let size: usize = schemas
            .iter()
            .map(|tool| {
                let parameters = tool.parameters.to_string();
                assert!(
                    !parameters.contains(r#""$ref":"#)
                        && !parameters.contains(r#""format":"uuid""#),
                    "{}",
                    tool.name.as_str()
                );
                parameters.len() + tool.description.len()
            })
            .sum();
        assert!(size < 32_000, "{size} characters");
    }

    /// Some providers refuse a tool schema that refers to definitions.
    #[test]
    fn every_tool_schema_is_inlined() {
        for definition in Tools::toolset().tool_definitions() {
            let schema = definition.parameters.to_string();
            assert!(
                !schema.contains(r#""$ref":"#),
                "{}",
                definition.name.as_str()
            );
        }
    }

    /// They go with every request, and with a layer's types inlined they took
    /// more than a local model's whole context.
    #[test]
    fn the_tools_leave_a_small_context_room() {
        let definitions = Tools::toolset().tool_definitions();
        let taken: usize = definitions
            .iter()
            .map(|tool| tool.description.len() + tool.parameters.to_string().len())
            .sum();
        assert!(taken < 32_000, "{taken} characters");
    }

    /// What agents never send is skipped by schemars attributes on `Op`.
    #[test]
    fn edit_offers_the_ops_agents_send() {
        let schema = Edit.parameters().to_string();
        for op in [
            "update_layer",
            "set_rich_text",
            "set_attribute",
            "translation",
        ] {
            assert!(schema.contains(op), "{op}");
        }
        for op in ["add_file", "write_pixels", "\"add_page\""] {
            assert!(!schema.contains(op), "{op}");
        }
    }

    #[tokio::test]
    async fn a_page_is_read_without_the_paths_its_layers_are_read_with() {
        let (_dir, tools) = open();
        let page = add_page(&tools, 100, 100);
        let block = json!({"kind": "block", "source": {
            "content": [{"insert": "a", "attributes": {"stroke_width": 8.0}}],
        }});
        let ops = json!([
            {"op": "add_layer", "id": "$balloon", "page": page, "index": 0,
             "layer": {"kind": "balloon", "outline": "M10 20 H50 V40 H10 Z"}},
            {"op": "add_layer", "page": page, "parent": "$balloon", "index": 0, "layer": block},
        ]);
        let change = tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "test".to_owned(),
                ops: serde_json::from_value(ops).expect("ops"),
            })
            .expect("a balloon and its block");
        let Some(Created::Layer { id: layer, .. }) = change.created.first() else {
            panic!("{change:?}");
        };

        let mut context = tools.tool_context();
        let read = GetPage
            .call(&mut context, PageArgs { page })
            .await
            .expect("the page");
        let balloon = &read["layers"][0];
        let bounds = json!({"x": 10.0, "y": 20.0, "width": 40.0, "height": 20.0});
        assert_eq!(balloon["bounds"], bounds);
        assert!(balloon.get("outline").is_none(), "{balloon}");
        let inside = &balloon["children"][0];
        assert!(inside.get("attributes").is_none(), "{inside}");
        // A span's marks share their name with a layer's attributes.
        let marks = &inside["source"]["content"][0]["attributes"];
        assert_eq!(*marks, json!({"stroke_width": 8.0}));

        let whole = GetLayer
            .call(&mut context, LayerArgs { layer: *layer })
            .await
            .expect("the balloon");
        assert_eq!(whole["outline"], "M10 20 H50 V40 H10 Z");
        assert_eq!(whole["children"][0], *inside);
    }

    #[tokio::test]
    async fn rich_text_is_written_as_the_schema_offers_it_and_read_back() {
        let (_dir, tools) = open();
        let page = add_page(&tools, 100, 100);
        let spans = json!([
            {"insert": "The "},
            {"insert": "Holy Sword", "ruby": "Excalibur", "attributes": {"weight": 700}},
            {"insert": " rises"},
        ]);
        let args = json!({"label": "Letter", "ops": [
            {"op": "add_layer", "id": "$block", "page": page, "index": 0,
             "layer": {"kind": "block", "source": {}}},
            {"op": "set_rich_text", "layer": "$block", "spans": spans},
        ]});
        assert_eq!(refusal(&Edit.parameters(), &args), None);
        let mut context = tools.tool_context();
        Edit.call(&mut context, serde_json::from_value(args).expect("an edit"))
            .await
            .expect("the block is lettered");
        let read = GetPage
            .call(&mut context, PageArgs { page })
            .await
            .expect("the page");
        let content = &read["layers"][0]["translation"]["content"];
        assert_eq!(*content, spans, "{read}");
    }

    #[tokio::test]
    async fn an_edit_is_one_undo_step_under_its_label() {
        let (_dir, tools) = open();
        let page = add_page(&tools, 100, 100);
        let before = tools.session.lock().history().steps.len();
        let layer =
            json!({"op": "add_layer", "page": page, "index": 0, "layer": {"kind": "raster"}});
        let args = json!({"label": "Add rasters", "ops": [layer, layer]});
        Edit.call(
            &mut tools.tool_context(),
            serde_json::from_value(args).expect("an edit"),
        )
        .await
        .expect("the layers are added");
        let history = tools.session.lock().history();
        assert_eq!(history.steps.len(), before + 1);
        assert_eq!(
            history.steps.last().map(String::as_str),
            Some("Add rasters")
        );
    }

    #[tokio::test]
    async fn panel_guard_checks_only_the_read_targets_before_an_atomic_edit() {
        let (_dir, session) = crate::panel::texts::chapter();
        let scene = session.project();
        let page = scene.pages().nth(11).unwrap().id;
        let other = scene.pages().nth(17).unwrap().id;
        let layers = scene.story(page).unwrap();
        let book = Arc::new(Mutex::new(Task::default()));
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        )
        .for_chat(book.clone());
        book.lock()
            .begin(
                &scene,
                crate::Selection {
                    page: Some(page),
                    pages: vec![page],
                    layers: vec![layers[0], layers[2], layers[3]],
                },
            )
            .unwrap();
        let mut ctx = tools.tool_context();
        let texts = crate::panel::texts::GetTexts
            .call(&mut ctx, serde_json::from_value(json!({})).unwrap())
            .await
            .unwrap();
        let rows = &texts["pages"][11]["blocks"];
        let a = &rows[0]["id"];
        let b = &rows[2]["id"];
        let c = &texts["pages"][17]["blocks"][0]["id"];
        let manual = |id: LayerId, text: &str| {
            tools
                .session
                .lock()
                .apply(
                    serde_json::from_value(
                        json!({"label":"manual","ops":[{"op":"set_text","layer":id,"text":text}]}),
                    )
                    .unwrap(),
                )
                .unwrap();
        };
        let proposal = json!({"label":"polish","ops":[
            {"op":"set_text","layer":a,"text":"first"},
            {"op":"set_text","layer":b,"text":"second"}
        ]});
        manual(layers[2], "editor wording");
        book.lock()
            .begin(
                &scene,
                crate::Selection {
                    page: Some(other),
                    pages: vec![other],
                    layers: vec![],
                },
            )
            .unwrap();
        let assignment = &tools.context().unwrap()["task"];
        assert_eq!(assignment["selection"]["page"], "p12");
        assert_eq!(assignment["selection_at_send"]["page"], "p18");
        let before = tools.session.lock().history().current;
        let error = Panel(Edit)
            .call(&mut ctx, proposal.clone())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("changed_since_read"), "{error}");
        assert_eq!(tools.session.lock().history().current, before);
        let read = Panel(GetLayer)
            .call(&mut ctx, json!({"layer":b}))
            .await
            .unwrap();
        assert_eq!(
            read["translation"]["content"][0]["insert"],
            "editor wording"
        );
        manual(scene.story(other).unwrap()[0], "elsewhere");
        Panel(Edit).call(&mut ctx, proposal).await.unwrap();
        let other_edit =
            json!({"label":"outside","ops":[{"op":"set_text","layer":c,"text":"third"}]});
        let error = Panel(Edit)
            .call(&mut ctx, other_edit.clone())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("out_of_scope"), "{error}");
        crate::panel::guard::Outline
            .call(
                &mut ctx,
                serde_json::from_value(json!({"scope":"page"})).unwrap(),
            )
            .await
            .unwrap();
        Panel(GetPage)
            .call(&mut ctx, json!({"page":"p18"}))
            .await
            .unwrap();
        Panel(Edit).call(&mut ctx, other_edit).await.unwrap();
    }

    #[tokio::test]
    async fn fluency_reopens_sfx_and_respects_real_locks_in_both_modes() {
        use crate::panel::{
            fluency::EditTranslations, guard::Outline, review::MarkReviewed, texts,
        };
        use crate::{Selection, Workflow};

        let (_dir, tools) = open();
        let page = add_page(&tools, 100, 100);
        let add = |index: usize, role: &str, locked: bool| {
            json!({"op":"add_layer","page":page,"index":index,"layer":{
                "kind":"block","role":role,"locked":locked,
                "source":{"content":[{"insert":"プッ"}]},
                "translation":{"content":[{"insert":"Pfft"}]}
            }})
        };
        tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "Sample".into(),
                ops: serde_json::from_value(json!([
                    add(0, "text", false),
                    add(1, "sfx", false),
                    add(2, "sfx", true)
                ]))
                .unwrap(),
            })
            .unwrap();
        let scene = tools.session.lock().project();
        let mut task = Task::default();
        task.submit(
            &scene,
            Selection::default(),
            Some(Workflow::Fluency { direct_model: None }),
            "Review",
        )
        .unwrap();
        let task = Arc::new(Mutex::new(task));
        let tools = tools.for_chat(task.clone());
        let mut ctx = tools.tool_context();
        let rows = texts::GetTexts
            .call(&mut ctx, texts::Read::All {})
            .await
            .unwrap();
        let blocks = &rows["pages"][0]["blocks"];
        assert_eq!(blocks[1]["sfx"], true);
        assert!(blocks[1].get("locked").is_none());
        assert_eq!(blocks[2]["locked"], true);
        let mark = serde_json::from_value(json!({"reviewed":[[1,1]]})).unwrap();
        let done = MarkReviewed.call(&mut ctx, mark).await.unwrap();
        assert_eq!(done["stage"], "final");

        task.lock()
            .submit(&scene, Selection::default(), None, "Fix the SFX")
            .unwrap();
        let retry = serde_json::from_value(json!({"reconsider":[[1,1]]})).unwrap();
        let status = Outline.call(&mut ctx, retry).await.unwrap();
        assert_eq!(
            status["task"]["progress"]["editorial"]["stage"],
            "editorial"
        );
        let rewrite = |other: &str| {
            serde_json::from_value(json!({"label":"Polish","edits":[
                {"block":"b2","text":"*Pfft*"},{"block":other,"text":"Ha!"}
            ]}))
            .unwrap()
        };
        assert!(
            EditTranslations
                .call(&mut ctx, rewrite("b3"))
                .await
                .is_err()
        );
        let change = EditTranslations
            .call(&mut ctx, rewrite("b1"))
            .await
            .unwrap();
        assert_eq!(change["changed"].as_array().unwrap().len(), 2);

        let scene = tools.session.lock().project();
        task.lock()
            .submit(
                &scene,
                Selection::default(),
                Some(Workflow::General),
                "Check again",
            )
            .unwrap();
        let rows = texts::GetTexts
            .call(&mut ctx, texts::Read::All {})
            .await
            .unwrap();
        assert_eq!(rows["pages"][0]["blocks"][1]["translation"], "*Pfft*");
        let edit = |layer: &str| json!({"label":"SFX","ops":[{"op":"set_text","layer":layer,"text":"*Pff*"}]});
        assert!(Panel(Edit).call(&mut ctx, edit("b3")).await.is_err());
        let change = Panel(Edit).call(&mut ctx, edit("b2")).await.unwrap();
        assert_eq!(change["changed"], json!(["b2"]));
    }

    #[tokio::test]
    async fn fluency_page_request_stays_with_the_brief_after_interruption() {
        use crate::{Selection, Workflow, panel::guard::Outline};
        let (_dir, session) = crate::panel::texts::chapter();
        let scene = session.project();
        let selection = |n| {
            let id = scene.pages().nth(n).unwrap().id;
            Selection {
                page: Some(id),
                pages: vec![id],
                layers: vec![],
            }
        };
        let mut task = Task::default();
        task.submit(
            &scene,
            selection(11),
            Some(Workflow::Fluency { direct_model: None }),
            "Polish just this page.",
        )
        .unwrap();
        task.submit(&scene, selection(17), None, "Continue.")
            .unwrap();
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        )
        .for_chat(Arc::new(Mutex::new(task)));
        let mut ctx = tools.tool_context();
        let args = |scope: Value| serde_json::from_value(json!({"scope":scope})).unwrap();
        let result = Outline.call(&mut ctx, args(json!("page"))).await.unwrap();
        assert_eq!(result["task"]["scope"]["pages"], json!(["p12"]));
        assert_eq!(result["task"]["selection_at_send"]["page"], "p18");
        assert!(
            Outline
                .call(&mut ctx, args(json!({"range":{"start":12,"end":18}})))
                .await
                .is_err()
        );
        assert_eq!(
            json!(tools.review_progress().unwrap())["remaining"],
            json!([[12, 12]])
        );
    }

    #[tokio::test]
    async fn panel_deferred_wait_stops_without_stopping_the_background_job() {
        let (_dir, session) = crate::panel::texts::chapter();
        let scene = session.project();
        let page = scene.pages().nth(11).unwrap().id;
        let ids = scene.story(page).unwrap();
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        )
        .for_chat(Arc::default());
        let run = tools
            .pipeline
            .run(
                tools.session.clone(),
                Request {
                    target: Target::Blocks(vec![ids[0], ids[1]]),
                    stages: BTreeSet::from([Stage::Translate]),
                    config: None,
                },
            )
            .unwrap();
        let output = tools.read(Query::GetPage { page }, sparse).unwrap();
        let rows = output["layers"].as_array().unwrap();
        assert_eq!(rows.iter().filter(|row| row["pending"] == true).count(), 2);
        let change = |id: LayerId| {
            tools.apply(
                &mut tools.session.lock(),
                serde_json::from_value(
                    json!({"label":"polish","ops":[{"op":"set_text","layer":id,"text":"edited"}]}),
                )
                .unwrap(),
            )
        };
        assert!(change(ids[0]).unwrap_err().to_string().contains("pending"));
        change(ids[2]).unwrap();
        let stop = tokio_util::sync::CancellationToken::new();
        let wait = tools.revisit(&stop);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        stop.cancel();
        assert!(wait.await.is_err());
        assert!(tools.pipeline.translations(&tools.session).on_page(page));
        // The editor, independently, ends the job. No queued model is needed.
        tools.pipeline.stop();
        tools
            .pipeline
            .history(run, Duration::from_secs(5))
            .await
            .unwrap();
        let again = tokio_util::sync::CancellationToken::new();
        let released = tools.revisit(&again).await.unwrap().unwrap();
        assert_eq!(released.as_array().unwrap().len(), 2);
        assert!(
            released
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["issue"] == "stopped")
        );
        assert!(tools.revisit(&again).await.unwrap().is_none());
        change(ids[0]).unwrap();
    }

    #[tokio::test]
    async fn panel_chapter_edits_and_run_receipts_are_compact() {
        let (_dir, session) = crate::panel::texts::chapter();
        let tools = Tools::new(
            Arc::new(Mutex::new(session)),
            Pipeline::new(PipelineConfig::default()),
            Renderer::new(),
        )
        .for_chat(Arc::new(Mutex::new(Task::default())));
        let mut ctx = tools.tool_context();
        let chapter = crate::panel::texts::GetTexts
            .call(&mut ctx, serde_json::from_value(json!({})).unwrap())
            .await
            .unwrap();
        assert_eq!(chapter["pages"].as_array().unwrap().len(), 60);
        let edit =
            json!({"label":"Polish","ops":[{"op":"set_text","layer":"b1","text":"Hold on!"}]});
        let change = Panel(Edit).call(&mut ctx, edit.clone()).await.unwrap();
        assert_eq!(change["changed"], json!(["b1"]));
        let lettering = &change["lettering"]["b1"];
        assert_eq!(lettering["lines"], json!(["Hold on!"]), "{change}");
        assert_eq!(lettering["hyphens_added"], 0);
        let noop = Panel(Edit).call(&mut ctx, edit).await.unwrap();
        assert_eq!(noop, json!({"noop":true}));
        let style = json!({"label":"style","ops":[{"op":"update_meta","patch":{
            "styles":{"rounded":{"Latn":{"italic":true}}}
        }}]});
        let changed = Panel(Edit).call(&mut ctx, style).await.unwrap();
        assert_eq!(changed, json!({"metadata_changed":true}));
        let page = tools.session.lock().project().pages().next().unwrap().id;
        let run = RunId(2);
        let mut task = tools.task.as_ref().unwrap().lock();
        let mut events = vec![Event::Queued { run, steps: 1 }];
        assert_eq!(
            task.updates(run, &events).unwrap()["events"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        events.push(Event::Failed {
            run,
            page,
            stage: Stage::Translate,
            reason: "offline".into(),
        });
        events.push(Event::Ended {
            run,
            outcome: koharu_pipeline::Outcome::Done,
        });
        let update = task.updates(run, &events).unwrap();
        assert_eq!(update["events"].as_array().unwrap().len(), 2);
        assert_eq!(update["failures"][0]["page"], "p1");
        assert_eq!(task.updates(run, &events).unwrap()["events"], json!([]));
    }

    #[tokio::test]
    async fn a_run_is_waited_for_to_its_end() {
        // The project has no pages, so detection loads no model.
        let (_dir, tools) = open();
        let args = json!({"target": "project", "stages": ["detect"]});
        let started = Run
            .call(
                &mut tools.tool_context(),
                serde_json::from_value(args).expect("a run"),
            )
            .await
            .expect("the run starts");
        let run = RunId(started.parse().expect("the run's id"));
        let events = Wait
            .call(&mut tools.tool_context(), WaitArgs { run })
            .await
            .expect("the run's events");
        assert_eq!(
            events.as_array().and_then(|events| events.last()).cloned(),
            Some(json!({"kind": "ended", "run": run, "outcome": {"kind": "done"}}))
        );
    }

    async fn view(tools: &Tools, args: Value) -> Result<DynamicImage, ToolExecutionError> {
        let args = serde_json::from_value(args).expect("a view's arguments");
        let view = View.call(&mut tools.tool_context(), args).await?;
        let ToolResultContent::Image(image) = view else {
            panic!("{view:?}");
        };
        assert_eq!(image.media_type, Some(ImageMediaType::JPEG));
        let DocumentSourceKind::Base64(data) = &image.data else {
            panic!("{:?}", image.data);
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .expect("base 64");
        Ok(image::load_from_memory(&bytes).expect("a JPEG"))
    }

    #[tokio::test]
    async fn fluency_views_require_a_current_read_and_reject_only_duplicate_regions() {
        use crate::{
            Selection, Workflow,
            panel::{fluency::Inspect, texts::GetTexts},
        };
        let (_dir, tools) = open();
        let page = add_page(&tools, 600, 800);
        let mut bytes = Vec::new();
        image::RgbImage::new(600, 800)
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        let file = Hash::of(&bytes);
        let block = json!({"op":"add_layer","page":page,"index":0,"layer":{
            "kind":"block","source":{"frame":{"box":{"bounds":{"x":12,"y":10,"width":40,"height":100}}},"content":[{"insert":"Source"}]},
            "translation":{"content":[{"insert":"Draft"}]}
        }});
        let mut other = block.clone();
        other["layer"]["source"]["frame"]["box"]["bounds"]["x"] = json!(320);
        other["index"] = json!(1);
        tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "Scan".into(),
                ops: vec![
                    Op::AddFile { bytes },
                    Op::SetBackground {
                        page: page.into(),
                        background: Some(Background {
                            file,
                            visible: true,
                            region: None,
                        }),
                    },
                    serde_json::from_value(block).unwrap(),
                    serde_json::from_value(other).unwrap(),
                ],
            })
            .unwrap();
        let scene = tools.session.lock().project();
        let layer = scene.story(page).unwrap()[0];
        let mut task = Task::default();
        task.submit(
            &scene,
            Selection::default(),
            Some(Workflow::Fluency { direct_model: None }),
            "Review",
        )
        .unwrap();
        let tools = tools.for_chat(Arc::new(Mutex::new(task)));
        let mut ctx = tools.tool_context();
        let scan = || serde_json::from_value(json!({"block":"b1","full_page":true})).unwrap();
        let detail = || serde_json::from_value(json!({"block":"b1"})).unwrap();
        assert!(Inspect.call(&mut ctx, scan()).await.is_err());
        assert!(Inspect.call(&mut ctx, detail()).await.is_err());
        GetTexts
            .call(&mut ctx, serde_json::from_value(json!({})).unwrap())
            .await
            .unwrap();
        Inspect.call(&mut ctx, detail()).await.unwrap();
        assert!(Inspect.call(&mut ctx, detail()).await.is_err());
        Inspect
            .call(
                &mut ctx,
                serde_json::from_value(json!({"block":"b2"})).unwrap(),
            )
            .await
            .unwrap();
        Inspect.call(&mut ctx, scan()).await.unwrap();
        assert!(
            Inspect
                .call(
                    &mut ctx,
                    serde_json::from_value(json!({"block":"b2","full_page":true})).unwrap()
                )
                .await
                .is_err()
        );
        tools
            .task
            .as_ref()
            .unwrap()
            .lock()
            .submit(&scene, Selection::default(), None, "Check the full page.")
            .unwrap();
        Inspect.call(&mut ctx, scan()).await.unwrap();
        assert!(Inspect.call(&mut ctx, scan()).await.is_err());
        tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "Manual".into(),
                ops: vec![Op::SetText {
                    layer: layer.into(),
                    text: "Manual change".into(),
                }],
            })
            .unwrap();
        assert!(Inspect.call(&mut ctx, detail()).await.is_err());
        GetTexts
            .call(&mut ctx, serde_json::from_value(json!({})).unwrap())
            .await
            .unwrap();
        Inspect.call(&mut ctx, detail()).await.unwrap();
        assert!(Inspect.call(&mut ctx, detail()).await.is_err());
    }

    #[tokio::test]
    async fn a_page_view_fits_in_1280_pixels() {
        let (_dir, tools) = open();
        let page = add_page(&tools, 2000, 3000);
        let view = view(&tools, json!({"page": page})).await.expect("a view");
        assert_eq!(view.width().max(view.height()), 1280);
    }

    /// A block's source is read off the scan, whatever was drawn over it
    /// since.
    #[tokio::test]
    async fn a_view_shows_a_region_of_the_scan_under_the_layers() {
        // Under a red layer, a scan whose left half is green and right blue.
        let (_dir, tools) = open();
        let page = add_page(&tools, 200, 100);
        let region = json!({"x": 100, "y": 20, "width": 60, "height": 120});
        let original = json!({"page": page, "original": true, "region": region});
        let error = view(&tools, original.clone()).await.expect_err("no scan");
        assert_eq!(error.message(), "the page has no scan");
        let scan = image::RgbImage::from_fn(200, 100, |x, _| match x < 100 {
            true => Rgb([0, 255, 0]),
            false => Rgb([0, 0, 255]),
        });
        let mut bytes = Vec::new();
        scan.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .expect("a PNG");
        let background = Background {
            file: Hash::of(&bytes),
            visible: true,
            region: None,
        };
        let layer = json!({"op": "add_layer", "page": page, "index": 0, "layer": {
            "kind": "shape", "path": "M0 0 H200 V100 H0 Z", "fill": [1.0, 0.0, 0.0, 1.0],
        }});
        let ops = vec![
            Op::AddFile { bytes },
            Op::SetBackground {
                page: Ref::from(page),
                background: Some(background),
            },
            serde_json::from_value(layer).expect("an op"),
        ];
        tools
            .session
            .lock()
            .apply(koharu_scene::Edit {
                label: "test".to_owned(),
                ops,
            })
            .expect("a scan under a layer");
        // The middle's strongest channel, as a JPEG keeps it.
        let strongest = |view: &DynamicImage| {
            let pixel = view
                .to_rgb8()
                .get_pixel(view.width() / 2, view.height() / 2)
                .0;
            (0..3).max_by_key(|&channel| pixel[channel])
        };
        let scan = view(&tools, original).await.expect("a view");
        // 60 by the 80 of its 120 the page has.
        assert_eq!((scan.width(), scan.height()), (960, 1280));
        assert_eq!(strongest(&scan), Some(2));
        let drawn = view(&tools, json!({"page": page, "region": region}))
            .await
            .expect("a view");
        assert_eq!(strongest(&drawn), Some(0));
        let outside = json!({"x": 200.5, "y": 0, "width": 10, "height": 10});
        let error = view(&tools, json!({"page": page, "region": outside}))
            .await
            .expect_err("outside");
        assert_eq!(error.message(), "the region is outside the page");
    }
}
