//! LM Studio serves Chat Completions and manages model instances through
//! its native REST API. Only a loaded instance has a usable context window.

use std::time::Duration;

use anyhow::{Context as _, Result, ensure};
use rig_core::{
    catalog::{ModelFacts, ModelSpec, ReasoningSupport},
    driver::DynModel,
    operation::Completion,
    providers::{openai::OpenAIConfig, registry::ProviderId},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use specta::Type;

use super::{Http, key, reqwest, unlisted, untimed};

pub const PROVIDER_NAME: &str = "lmstudio";
const URL: &str = "http://localhost:1234";

// Each evaluation process owns one anonymous endpoint. Never forward the desktop
// credential to a server selected by an experiment.
#[cfg(feature = "evaluation")]
static EVALUATION: std::sync::OnceLock<(String, u32)> = std::sync::OnceLock::new();

#[cfg(feature = "evaluation")]
pub fn set_evaluation_target(address: &str, context: u32) -> Result<()> {
    let url = url::Url::parse(address)?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none()
            && context > 0,
        "expected a server origin and a positive context length"
    );
    EVALUATION
        .set((url.origin().ascii_serialization(), context))
        .map_err(|_| anyhow::anyhow!("evaluation target already set"))
}

#[derive(Serialize, Type)]
pub struct StudioModel {
    key: String,
    name: String,
    maximum: Option<u32>,
    reasoning_switch: bool,
    instances: Vec<StudioInstance>,
    #[serde(skip)]
    capabilities: Value,
}

#[derive(Serialize, Type)]
pub struct StudioInstance {
    id: String,
    context: Option<u32>,
}

#[derive(Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StudioAction {
    Load { model: String, context: Option<u32> },
    Unload { instance: String },
}

struct Server {
    url: String,
    token: Option<String>,
}

impl Server {
    async fn configured() -> Result<Self> {
        Ok(Self {
            url: super::base_url(PROVIDER_NAME)?.unwrap_or_else(|| URL.to_owned()),
            token: key(PROVIDER_NAME).await?,
        })
    }

    async fn request(&self, action: Option<&StudioAction>) -> Result<Value> {
        let url = format!("{}/api/v1/models", self.url);
        let client = reqwest()?;
        let mut request = match action {
            None => client.get(url).timeout(Duration::from_secs(8)),
            Some(StudioAction::Load { model, context }) => {
                ensure!(
                    !model.trim().is_empty() && *context != Some(0),
                    "invalid LM Studio load settings"
                );
                let mut body = json!({"model":model});
                if let Some(tokens) = context {
                    body["context_length"] = json!(tokens);
                }
                client
                    .post(format!("{url}/load"))
                    .json(&body)
                    .timeout(Duration::from_secs(300))
            }
            Some(StudioAction::Unload { instance }) => {
                ensure!(!instance.trim().is_empty(), "missing LM Studio instance");
                client
                    .post(format!("{url}/unload"))
                    .json(&json!({"instance_id":instance}))
                    .timeout(Duration::from_secs(60))
            }
        };
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await?;
        let status = response.status();
        ensure!(
            status.is_success(),
            "LM Studio answered {status}: {}",
            response.text().await.unwrap_or_default()
        );
        let body: Value = response.json().await?;
        match action {
            Some(StudioAction::Load { .. }) => ensure!(
                body["status"] == "loaded"
                    && body["instance_id"]
                        .as_str()
                        .is_some_and(|id| !id.is_empty()),
                "LM Studio did not confirm loading"
            ),
            Some(StudioAction::Unload { instance }) => ensure!(
                body["instance_id"].as_str() == Some(instance.as_str()),
                "LM Studio did not confirm unloading this instance"
            ),
            None => (),
        }
        Ok(body)
    }

    async fn list(&self) -> Result<Vec<StudioModel>> {
        let body = self.request(None).await?;
        let models = body["models"]
            .as_array()
            .context("LM Studio returned no models array")?;
        models
            .iter()
            .filter(|m| matches!(m["type"].as_str(), Some("llm" | "vlm")))
            .map(|m| {
                let key = m["key"].as_str().context("missing model key")?;
                let mut name = m["display_name"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != key)
                    .map(str::to_owned)
                    .unwrap_or_else(|| key.rsplit('/').next().unwrap_or(key).replace('-', " "));
                if let Some(quant) = m["quantization"]["name"]
                    .as_str()
                    .filter(|q| !name.to_lowercase().contains(&q.to_lowercase()))
                {
                    name.push_str(" · ");
                    name.push_str(quant);
                }
                let tokens = |value: &Value| {
                    value
                        .as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .filter(|&n| n > 0)
                };
                let instances = m["loaded_instances"]
                    .as_array()
                    .context("missing LM Studio instance list")?
                    .iter()
                    .map(|instance| {
                        Ok(StudioInstance {
                            id: instance["id"]
                                .as_str()
                                .context("missing instance id")?
                                .to_owned(),
                            context: tokens(&instance["config"]["context_length"]),
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(StudioModel {
                    key: key.to_owned(),
                    name,
                    maximum: tokens(&m["max_context_length"]),
                    reasoning_switch: m["capabilities"]["reasoning"]["allowed_options"]
                        .as_array()
                        .is_some_and(|options| {
                            options.len() == 2
                                && options.iter().any(|x| x == "on")
                                && options.iter().any(|x| x == "off")
                        }),
                    instances,
                    capabilities: m["capabilities"].clone(),
                })
            })
            .collect()
    }
}

pub async fn inventory() -> Result<Vec<StudioModel>> {
    Server::configured().await?.list().await
}

pub async fn manage(action: StudioAction) -> Result<()> {
    Server::configured().await?.request(Some(&action)).await?;
    Ok(())
}

fn instance<'a>(models: &'a [StudioModel], id: &str) -> Option<&'a StudioInstance> {
    // An exact loaded identifier supersedes the catalog key, even with siblings.
    models
        .iter()
        .flat_map(|m| &m.instances)
        .find(|i| i.id == id)
        .or_else(|| {
            let model = models.iter().find(|m| m.key == id)?;
            match model.instances.as_slice() {
                [only] => Some(only),
                _ => None,
            }
        })
}

pub(super) async fn connect(id: &str) -> Result<DynModel<Completion>> {
    #[cfg(feature = "evaluation")]
    let target_config = EVALUATION.get();
    #[cfg(not(feature = "evaluation"))]
    let target_config: Option<&(String, u32)> = None;
    let server = match target_config {
        Some((url, _)) => Server {
            url: url.clone(),
            token: None,
        },
        None => Server::configured().await?,
    };
    let vendor = ProviderId::declare(PROVIDER_NAME)?;
    let mut spec = unlisted(vendor, id);
    let mut target = id.to_owned();
    // An unavailable catalog must not prevent a configured chat endpoint from answering.
    let inventory = server.list().await;
    if let Some((_, context)) = target_config {
        let models = inventory?;
        ensure!(
            models
                .iter()
                .flat_map(|m| &m.instances)
                .any(|i| i.id == id && i.context == Some(*context)),
            "evaluation model or context changed"
        );
        spec = spec.with_context_window(*context);
    } else if let Ok(models) = inventory
        && let Some(instance) = instance(&models, id)
    {
        target.clone_from(&instance.id);
        if let Some(context) = instance.context {
            spec = spec.with_context_window(context);
        }
    }
    let mut model = OpenAIConfig::new(server.token.unwrap_or_default())
        .with_base_url(format!("{}/v1", server.url))
        .connect(Http::default())
        .chat(&target);
    model.wire = model.wire.with_facts(ModelFacts::new(spec));
    Ok(untimed(model))
}

pub(super) async fn models() -> Result<Vec<ModelSpec>> {
    let vendor = ProviderId::declare(PROVIDER_NAME)?;
    Ok(inventory()
        .await?
        .into_iter()
        .map(|model| {
            let caps = model.capabilities;
            let mut spec = ModelSpec::new(vendor, model.key)
                .with_display_name(model.name)
                .with_tools(caps["trained_for_tool_use"] == true);
            if caps.get("reasoning").is_some() {
                spec = spec.with_reasoning(ReasoningSupport::Unknown { default: None });
            }
            spec.input.image = caps["vision"] == true;
            spec
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
    };

    #[tokio::test]
    async fn management_distinguishes_model_keys_instance_ids_and_limits() {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = Server {
            url: format!("http://{}", socket.local_addr().unwrap()),
            token: Some("fixture".into()),
        };
        let mock = std::thread::spawn(move || {
            for (method, body, reply) in [
                (
                    "GET /api/v1/models",
                    Value::Null,
                    json!({"models":[{"type":"embedding"},{"type":"llm","key":"owner/model","display_name":"Studio Test","capabilities":{"reasoning":{"allowed_options":["on","off"]}},"quantization":{"name":"Q4_K_P"},"max_context_length":65536,"loaded_instances":[{"id":"custom","config":{"context_length":8192}}]}]}),
                ),
                (
                    "POST /api/v1/models/load",
                    json!({"model":"owner/model","context_length":16384}),
                    json!({"status":"loaded","instance_id":"custom-2"}),
                ),
                (
                    "POST /api/v1/models/unload",
                    json!({"instance_id":"custom-2"}),
                    json!({"instance_id":"custom-2"}),
                ),
            ] {
                let (mut stream, _) = socket.accept().unwrap();
                let mut input = BufReader::new(&stream);
                let headers: Vec<_> = input
                    .by_ref()
                    .lines()
                    .map(Result::unwrap)
                    .take_while(|line| !line.is_empty())
                    .collect();
                assert_eq!(headers[0], format!("{method} HTTP/1.1"));
                assert!(
                    headers
                        .iter()
                        .any(|h| h.eq_ignore_ascii_case("authorization: Bearer fixture"))
                );
                if !body.is_null() {
                    let len = headers
                        .iter()
                        .find_map(|h| {
                            h.to_lowercase()
                                .strip_prefix("content-length: ")?
                                .parse()
                                .ok()
                        })
                        .unwrap();
                    let mut bytes = vec![0; len];
                    input.read_exact(&mut bytes).unwrap();
                    assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), body);
                }
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                    reply.to_string().len(),
                    reply
                )
                .unwrap();
            }
        });
        let mut list = server.list().await.unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "Studio Test · Q4_K_P");
        assert_eq!(list[0].maximum, Some(65536));
        assert!(list[0].reasoning_switch);
        assert_eq!(list[0].instances[0].context, Some(8192));
        assert_eq!(instance(&list, "owner/model").unwrap().id, "custom");
        list[0].instances.push(StudioInstance {
            id: "other".into(),
            context: Some(4096),
        });
        assert_eq!(instance(&list, "custom").unwrap().context, Some(8192));
        assert!(instance(&list, "owner/model").is_none());
        server
            .request(Some(&StudioAction::Load {
                model: list[0].key.clone(),
                context: Some(16384),
            }))
            .await
            .unwrap();
        server
            .request(Some(&StudioAction::Unload {
                instance: "custom-2".into(),
            }))
            .await
            .unwrap();
        mock.join().unwrap();
    }
}
