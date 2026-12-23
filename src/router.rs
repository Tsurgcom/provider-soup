//! Turning the model a client asks for into the providers to try, in order.
//!
//! The user's `config.toml` may name models and give them fallbacks:
//!
//! ```toml
//! hosts = ["soup.lan"]
//! price_updates = false
//!
//! [aliases]
//! fast = ["groq/x", "cerebras/y"]
//! smart = "anthropic/z"
//! ```

use crate::config::{Format, ProviderConfig};
use crate::error::Error;
use crate::models;
use crate::server::App;
use crate::upstream;
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::io::ErrorKind;
use std::path::Path;

/// The user's `config.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Names, besides `localhost` and IP addresses, that clients may reach this program by.
    pub hosts: Vec<String>,
    /// The user's own model names.
    pub aliases: BTreeMap<String, Alias>,
    /// Whether prices may be fetched from models.dev once a day.
    pub price_updates: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            hosts: Vec::new(),
            aliases: BTreeMap::new(),
            price_updates: true,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Written {
    hosts: Vec<String>,
    aliases: BTreeMap<String, toml::Value>,
    price_updates: Option<bool>,
}

/// What a user's own model name stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Alias {
    /// One model.
    One(String),
    /// Models to try in order.
    Many(Vec<String>),
}

impl Alias {
    /// The models it stands for, in the order to try them.
    pub fn models(&self) -> &[String] {
        match self {
            Self::One(model) => std::slice::from_ref(model),
            Self::Many(models) => models,
        }
    }

    fn read(written: toml::Value) -> Option<Self> {
        match written {
            toml::Value::String(model) => Some(Self::One(model)),
            toml::Value::Array(models) if !models.is_empty() => {
                let models = models.into_iter().map(|model| match model {
                    toml::Value::String(model) => Some(model),
                    _ => None,
                });
                models.collect::<Option<_>>().map(Self::Many)
            }
            _ => None,
        }
    }
}

/// What is wrong with `config.toml` now, if anything. The settings that loaded last stay in
/// use until it is fixed.
pub fn settings_problem(app: &App) -> Option<Error> {
    app.settings().err()
}

impl Settings {
    /// Reads `config.toml` in `dir`. A missing file means no settings.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with the file.
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let file = dir.join("config.toml");
        let fail = |reason: String| {
            Error::new(
                400,
                "invalid_config",
                format!("{}: {reason}", file.display()),
            )
        };
        let text = match std::fs::read_to_string(&file) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(fail(e.to_string())),
        };
        let written: Written = toml::from_str(&text).map_err(|e| fail(e.to_string()))?;
        let mut aliases = BTreeMap::new();
        for (name, alias) in written.aliases {
            let Some(alias) = Alias::read(alias) else {
                return Err(fail(format!(
                    "the alias {name:?} must be a model such as \"openai/gpt-5\", or a list of them"
                )));
            };
            aliases.insert(name, alias);
        }
        Ok(Self {
            hosts: written.hosts,
            aliases,
            price_updates: written.price_updates.unwrap_or(true),
        })
    }
}

/// One provider and model to send a request to.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    /// The provider's ID.
    pub provider: String,
    /// The provider's file.
    pub config: ProviderConfig,
    /// The provider's own model ID.
    pub model: String,
    /// The API this model needs.
    pub format: Format,
}

impl Target {
    /// The target for `model` at one provider.
    pub fn new(provider: &str, config: &ProviderConfig, model: &str) -> Self {
        let known = config.models.known.iter().find(|m| m.id == model);
        Self {
            provider: provider.into(),
            config: config.clone(),
            model: model.into(),
            format: known.and_then(|m| m.format).unwrap_or(config.format),
        }
    }
}

/// The targets for `model`: an alias, a `provider/model`, or a bare model name that exactly one
/// connected provider has. Providers at the same address count as one. Targets whose provider
/// is not connected are left out when another one is.
///
/// # Errors
///
/// Returns a 404 for an unknown model, and a 400 listing the choices for an ambiguous one.
pub async fn resolve(app: &App, model: &str) -> Result<Vec<Target>, Error> {
    let settings = app.last_settings();
    let mut targets = Vec::new();
    match settings.aliases.get(model) {
        Some(alias) => {
            for name in alias.models() {
                targets.push(one(app, name).await?);
            }
        }
        None => targets.push(one(app, model).await?),
    }
    let connected = |t: &Target| app.credentials.is_connected(&t.provider, &t.config);
    if targets.iter().any(connected) {
        targets.retain(connected);
    }
    Ok(targets)
}

async fn one(app: &App, name: &str) -> Result<Target, Error> {
    if let Some((provider, config, model)) = app.registry.resolve(name) {
        return Ok(Target::new(provider, config, model));
    }
    let listed = models::list(app, false).await;
    let mut addresses = HashSet::new();
    let found: Vec<_> = listed
        .iter()
        .filter_map(|m| app.registry.resolve(&m.id))
        .filter(|(_, _, model)| *model == name)
        .filter(|(id, config, _)| {
            upstream::base_url(id, config, &app.credentials)
                .map_or(true, |address| addresses.insert(address))
        })
        .collect();
    match found.as_slice() {
        [(provider, config, model)] => Ok(Target::new(provider, config, model)),
        [] => {
            let mut message = format!(
                "No connected provider has the model {name:?}, and no alias has that name. Ask for provider/model; GET /v1/models lists them."
            );
            let failed: Vec<_> = models::failures(app).into_keys().collect();
            if !failed.is_empty() {
                message.push_str(&format!(
                    " These providers could not list their models: {}.",
                    failed.join(", ")
                ));
            }
            if let Some(problem) = settings_problem(app) {
                message.push_str(&format!(
                    " Recent changes to config.toml are not used, because it has a mistake. {}",
                    problem.message
                ));
            }
            Err(Error::new(404, "unknown_model", message))
        }
        several => {
            let choices: Vec<_> = several
                .iter()
                .map(|(provider, _, model)| format!("{provider}/{model}"))
                .collect();
            Err(Error::new(
                400,
                "ambiguous_model",
                format!(
                    "Several providers have {name:?}. Ask for one of: {}.",
                    choices.join(", ")
                ),
            ))
        }
    }
}
