//! The models of every connected provider.

use crate::config::{ModelConfig, Price, PricePaths, ProviderConfig};
use crate::error::Error;
use crate::prices::{self, PriceSource, has_word};
use crate::server::App;
use crate::upstream;
use futures::future::join_all;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

const KEEP: Duration = Duration::from_secs(600);
const KEEP_FAILURE: Duration = Duration::from_secs(30);
const MAX_PAGES: usize = 20;
const INPUT_KINDS: [&str; 3] = [
    "/architecture/input_modalities",
    "/input_modalities",
    "/modalities/input",
];
const OUTPUT_KINDS: [&str; 3] = [
    "/architecture/output_modalities",
    "/output_modalities",
    "/modalities/output",
];
const TASKS: [&str; 5] = [
    "/type",
    "/task",
    "/task/name",
    "/model_type",
    "/pipeline_tag",
];
const OTHER_TASKS: [&str; 20] = [
    "asr",
    "decision",
    "decisions",
    "embed",
    "embedding",
    "embeddings",
    "evaluation",
    "extraction",
    "moderation",
    "moderations",
    "realtime",
    "rerank",
    "reranker",
    "reranking",
    "speech",
    "stt",
    "transcribe",
    "transcription",
    "transcriptions",
    "tts",
];
const OTHER_NAMES: [&str; 9] = [
    "embed",
    "embedding",
    "embeddings",
    "moderation",
    "rerank",
    "reranker",
    "transcribe",
    "tts",
    "whisper",
];

/// A model a connected provider offers.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Model {
    /// The provider's ID.
    pub provider: String,
    /// The name to ask for it by, `provider/model`.
    pub id: String,
    /// The display name.
    pub name: String,
    /// Input plus output tokens, when known.
    pub context_window: Option<u64>,
    /// The most output tokens, when known.
    pub max_output_tokens: Option<u64>,
    /// What it costs, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub price: Option<Price>,
    /// Where the price is known from. It is there whenever the price is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub price_source: Option<PriceSource>,
}

/// The lists fetched so far.
#[derive(Default)]
pub struct Lists(Mutex<HashMap<String, Arc<Slot>>>);

#[derive(Default)]
struct Slot {
    asking: tokio::sync::Mutex<()>,
    kept: Mutex<Option<Fetched>>,
}

#[derive(Clone)]
struct Fetched {
    until: Instant,
    access: u64,
    models: Vec<ModelConfig>,
    failure: Option<Error>,
}

impl Lists {
    fn slot(&self, id: &str) -> Arc<Slot> {
        let mut lists = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        lists.entry(id.into()).or_default().clone()
    }

    fn kept(&self, id: &str, access: u64) -> Option<Fetched> {
        let slot = self.slot(id);
        let kept = slot.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.as_ref().filter(|kept| kept.access == access).cloned()
    }
}

/// The models of every connected provider, ordered by ID. Lists are kept for ten minutes;
/// `refresh` asks again. A provider that is slow or fails adds only the models already known,
/// and [`failures`] says why.
pub async fn list(state: &App, refresh: bool) -> Vec<Model> {
    let lists = connected(state).map(|(id, config)| async move {
        let listed = fetched(state, id, config, refresh).await;
        describe(state, id, config, listed)
    });
    sorted(join_all(lists).await)
}

/// Like [`list`], but answers after `wait` with what is known by then. The rest keeps loading.
pub async fn list_soon(app: &App, wait: Duration) -> Vec<Model> {
    let loading = app.clone();
    let loading = tokio::spawn(async move { list(&loading, false).await });
    if let Ok(Ok(models)) = tokio::time::timeout(wait, loading).await {
        return models;
    }
    let lists = connected(app).map(|(id, config)| {
        let kept = app.lists.kept(id, access(app, id, config));
        let models = kept.map_or_else(Vec::new, |kept| kept.models);
        describe(app, id, config, models)
    });
    sorted(lists.collect())
}

/// Why each connected provider failed to list its models the last time it was asked, by
/// provider ID. A provider whose list arrived is not in it.
pub fn failures(app: &App) -> BTreeMap<String, Error> {
    connected(app)
        .filter_map(|(id, config)| {
            let kept = app.lists.kept(id, access(app, id, config))?;
            Some((id.to_owned(), kept.failure?))
        })
        .collect()
}

/// The connected providers, ordered by ID.
pub(crate) fn connected(app: &App) -> impl Iterator<Item = (&str, &ProviderConfig)> {
    app.registry
        .iter()
        .filter(|(id, config)| app.credentials.is_connected(id, config))
}

fn describe(
    app: &App,
    id: &str,
    config: &ProviderConfig,
    mut listed: Vec<ModelConfig>,
) -> Vec<Model> {
    listed.retain(|model| !prices::cannot_chat(app, config, &model.id));
    merge(listed, &config.models.known)
        .into_iter()
        .map(|model| {
            let price = prices::find(app, config, &model.id, model.price);
            Model {
                provider: id.into(),
                id: format!("{id}/{}", model.id),
                name: model.name.unwrap_or(model.id),
                context_window: model.context_window,
                max_output_tokens: model.max_output_tokens,
                price: price.map(|(price, _)| price),
                price_source: price.map(|(_, source)| source),
            }
        })
        .collect()
}

fn sorted(lists: Vec<Vec<Model>>) -> Vec<Model> {
    let mut models: Vec<_> = lists.into_iter().flatten().collect();
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models
}

async fn fetched(app: &App, id: &str, config: &ProviderConfig, refresh: bool) -> Vec<ModelConfig> {
    let Some(path) = &config.models.list_path else {
        return Vec::new();
    };
    let slot = app.lists.slot(id);
    let asked = Instant::now();
    let access = access(app, id, config);
    let _asking = slot.asking.lock().await;
    let kept = app.lists.kept(id, access);
    if let Some(kept) = &kept {
        let fresh_enough = if refresh {
            kept.until > asked + KEEP
        } else {
            kept.until > asked
        };
        if fresh_enough {
            return kept.models.clone();
        }
    }
    let wait = app.limits.list;
    let answer = tokio::time::timeout(wait, fetch(app, id, config, path, wait)).await;
    let (keep, models, failure) = match answer.unwrap_or_else(|_| Err(upstream::silent(config))) {
        Ok(models) => (KEEP, models, None),
        Err(mut failure) => {
            let secrets = upstream::secrets(id, config, &app.credentials);
            failure.message = upstream::redact(&failure.message, &secrets);
            let models = kept.map_or_else(Vec::new, |kept| kept.models);
            (KEEP_FAILURE, models, Some(failure))
        }
    };
    *slot.kept.lock().unwrap_or_else(PoisonError::into_inner) = Some(Fetched {
        until: Instant::now() + keep,
        access,
        models: models.clone(),
        failure,
    });
    models
}

/// The most output tokens of a provider's model, from its file or a list fetched before. A
/// limit that would leave no room for input is not returned.
pub fn output_limit(app: &App, id: &str, config: &ProviderConfig, model: &str) -> Option<u64> {
    let kept = app.lists.kept(id, access(app, id, config));
    let listed = kept
        .as_ref()
        .and_then(|kept| kept.models.iter().find(|listed| listed.id == model));
    let known = config.models.known.iter().find(|known| known.id == model);
    let either = |read: fn(&ModelConfig) -> Option<u64>| {
        known.and_then(read).or_else(|| listed.and_then(read))
    };
    let context = either(|model| model.context_window);
    either(|model| model.max_output_tokens).filter(|limit| context.is_none_or(|all| *limit < all))
}

/// The price of a provider's model and where it is from, using a list fetched before.
pub fn price(
    app: &App,
    id: &str,
    config: &ProviderConfig,
    model: &str,
) -> Option<(Price, PriceSource)> {
    let kept = app.lists.kept(id, access(app, id, config));
    let listed = kept.and_then(|kept| {
        let mut models = kept.models.into_iter();
        models.find(|listed| listed.id == model)?.price
    });
    prices::find(app, config, model, listed)
}

fn access(app: &App, id: &str, config: &ProviderConfig) -> u64 {
    let mut hasher = DefaultHasher::new();
    app.credentials.key(id, config).hash(&mut hasher);
    for name in config.variables.keys() {
        app.credentials.variable(id, name, config).hash(&mut hasher);
    }
    hasher.finish()
}

async fn fetch(
    app: &App,
    id: &str,
    config: &ProviderConfig,
    path: &str,
    wait: Duration,
) -> Result<Vec<ModelConfig>, Error> {
    let mut models = Vec::new();
    let mut page = path.to_owned();
    for _ in 0..MAX_PAGES {
        let answer = upstream::get_json(app, id, config, &page, wait).await?;
        let prices = config.models.prices.as_ref();
        models.extend(read_list(&answer, prices).ok_or_else(|| {
            Error::new(
                502,
                "invalid_answer",
                format!("{} did not answer with a list of models.", config.name),
            )
        })?);
        let Some((name, cursor)) = next_page(&answer) else {
            break;
        };
        let joint = if path.contains('?') { '&' } else { '?' };
        page = format!("{path}{joint}{name}={cursor}");
    }
    Ok(models)
}

fn next_page(answer: &Value) -> Option<(&'static str, String)> {
    let (name, cursor) = if let Some(token) = answer.get("nextPageToken") {
        ("pageToken", token)
    } else if answer.get("has_more") == Some(&Value::Bool(true)) {
        ("after_id", answer.get("last_id")?)
    } else {
        return None;
    };
    let cursor = cursor.as_str().filter(|cursor| !cursor.is_empty())?;
    let encoded = cursor
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                char::from(b).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect();
    Some((name, encoded))
}

/// Reads a provider's list of models: an array, or an object holding one under `data`,
/// `models` or `result`. `prices` says where its entries give prices, if they do. Leaves out
/// models that cannot answer a conversation, such as those for embeddings or speech. Returns
/// nothing when there is no list.
pub fn read_list(answer: &Value, prices: Option<&PricePaths>) -> Option<Vec<ModelConfig>> {
    let items = answer.as_array().or_else(|| {
        ["data", "models", "result"]
            .iter()
            .find_map(|key| answer.get(key)?.as_array())
    })?;
    let models = items.iter().filter_map(|item| read_model(item, prices));
    Some(models.collect())
}

fn read_model(item: &Value, prices: Option<&PricePaths>) -> Option<ModelConfig> {
    let text = |keys: &[&str]| {
        keys.iter()
            .find_map(|key| item.get(key)?.as_str().filter(|text| !text.is_empty()))
    };
    let count = |paths: &[&str]| {
        paths.iter().find_map(|path| {
            let value = item.pointer(path)?;
            let number = value
                .as_u64()
                .or_else(|| value.as_f64().map(|n| n as u64))
                .or_else(|| value.as_str()?.parse().ok());
            number.filter(|n| *n > 0)
        })
    };
    let id = item.as_str().or_else(|| text(&["id", "name", "model"]))?;
    let id = id.strip_prefix("models/").unwrap_or(id);
    if !can_chat(item).unwrap_or_else(|| !is_named_otherwise(id)) {
        return None;
    }
    Some(ModelConfig {
        id: id.into(),
        name: text(&["display_name", "displayName", "name"])
            .filter(|name| name.strip_prefix("models/").unwrap_or(name) != id)
            .map(Into::into),
        context_window: count(&[
            "/context_window",
            "/context_length",
            "/max_context_length",
            "/max_model_len",
            "/contextWindow",
            "/inputTokenLimit",
            "/max_input_tokens",
        ]),
        max_output_tokens: count(&[
            "/max_output_tokens",
            "/max_completion_tokens",
            "/top_provider/max_completion_tokens",
            "/maxOutputTokens",
            "/outputTokenLimit",
            "/max_tokens",
        ]),
        format: None,
        price: prices.and_then(|paths| prices::read_price(id, item, paths)),
    })
}

fn can_chat(item: &Value) -> Option<bool> {
    let any_text = |paths: &[&str]| {
        let mut lists = paths.iter().filter_map(|path| item.pointer(path));
        let kinds = lists.find_map(|list| list.as_array().filter(|list| !list.is_empty()))?;
        let text = |kind: &Value| kind.as_str().is_some_and(|kind| has_word(kind, "text"));
        Some(kinds.iter().any(text))
    };
    let flag = |path: &str| item.pointer(path).and_then(Value::as_bool);
    let methods = item.get("supportedGenerationMethods");
    let refuses = any_text(&OUTPUT_KINDS) == Some(false)
        || any_text(&INPUT_KINDS) == Some(false)
        || flag("/capabilities/completion_chat") == Some(false)
        || methods.and_then(Value::as_array).is_some_and(|methods| {
            !methods.is_empty() && !methods.iter().any(|method| method == "generateContent")
        });
    if refuses {
        return Some(false);
    }
    let tags = item.pointer("/metadata/tags").and_then(Value::as_array);
    let tasks = TASKS.iter().filter_map(|path| item.pointer(path)?.as_str());
    let tasks = tasks.chain(tags.into_iter().flatten().filter_map(Value::as_str));
    let said: Vec<_> = tasks.filter_map(is_for_chat).collect();
    (!said.is_empty()).then(|| said.contains(&true))
}

fn is_for_chat(task: &str) -> Option<bool> {
    let any = |words: &[&str]| words.iter().any(|word| has_word(task, word));
    if any(&["chat", "language", "llm"]) {
        Some(true)
    } else if any(&OTHER_TASKS)
        || any(&["image", "video", "audio"]) && !task.to_ascii_lowercase().ends_with("text")
    {
        Some(false)
    } else {
        None
    }
}

fn is_named_otherwise(id: &str) -> bool {
    OTHER_NAMES.iter().any(|name| has_word(id, name))
        || id.rsplit('/').next().is_some_and(|name| {
            let name = name.to_ascii_lowercase();
            name == "dall-e" || name.starts_with("dall-e-")
        })
}

fn merge(listed: Vec<ModelConfig>, known: &[ModelConfig]) -> Vec<ModelConfig> {
    let mut seen = std::collections::HashSet::new();
    let mut models: Vec<_> = listed
        .into_iter()
        .filter(|model| seen.insert(model.id.clone()))
        .collect();
    for model in known {
        match models.iter_mut().find(|listed| listed.id == model.id) {
            Some(listed) => {
                listed.name = model.name.clone().or(listed.name.take());
                listed.context_window = model.context_window.or(listed.context_window);
                listed.max_output_tokens = model.max_output_tokens.or(listed.max_output_tokens);
                listed.price = model.price.or(listed.price);
            }
            None => models.push(model.clone()),
        }
    }
    models
}
