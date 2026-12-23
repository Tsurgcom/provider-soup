//! The models of every connected provider.

use crate::config::{ModelConfig, ProviderConfig};
use crate::error::Error;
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

/// A model a connected provider offers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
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
        describe(id, config, listed)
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
        describe(id, config, kept.map_or_else(Vec::new, |kept| kept.models))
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

fn connected(app: &App) -> impl Iterator<Item = (&str, &ProviderConfig)> {
    app.registry
        .iter()
        .filter(|(id, config)| app.credentials.is_connected(id, config))
}

fn describe(id: &str, config: &ProviderConfig, listed: Vec<ModelConfig>) -> Vec<Model> {
    merge(listed, &config.models.known)
        .into_iter()
        .map(|model| Model {
            provider: id.into(),
            name: model.name.unwrap_or_else(|| model.id.clone()),
            id: format!("{id}/{}", model.id),
            context_window: model.context_window,
            max_output_tokens: model.max_output_tokens,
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
        models.extend(read_list(&answer).ok_or_else(|| {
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
/// `models` or `result`. Returns nothing when there is no list.
pub fn read_list(answer: &Value) -> Option<Vec<ModelConfig>> {
    let items = answer.as_array().or_else(|| {
        ["data", "models", "result"]
            .iter()
            .find_map(|key| answer.get(key)?.as_array())
    })?;
    Some(items.iter().filter_map(read_model).collect())
}

fn read_model(item: &Value) -> Option<ModelConfig> {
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
            }
            None => models.push(model.clone()),
        }
    }
    models
}
