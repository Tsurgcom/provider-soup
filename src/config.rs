//! The `provider.toml` format: everything that differs between providers, as data.

use axum::http::HeaderName;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The API a provider speaks upstream, or a client speaks to us.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    /// OpenAI Chat Completions.
    OpenaiChat,
    /// OpenAI Responses.
    OpenaiResponses,
    /// Anthropic Messages.
    AnthropicMessages,
    /// Google Gemini `generateContent`.
    Gemini,
}

impl Format {
    /// The name used in provider files.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenaiChat => "openai_chat",
            Self::OpenaiResponses => "openai_responses",
            Self::AnthropicMessages => "anthropic_messages",
            Self::Gemini => "gemini",
        }
    }

    /// The format called `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::OpenaiChat,
            Self::OpenaiResponses,
            Self::AnthropicMessages,
            Self::Gemini,
        ]
        .into_iter()
        .find(|format| format.as_str() == name)
    }
}

/// What kind of service a provider is, used to group it in lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A company serving models behind an API key.
    Cloud,
    /// A service that resells or routes to other providers.
    Gateway,
    /// A server on the user's machine or network.
    Local,
    /// A plan the user signs in to instead of paying per token.
    Subscription,
}

/// How requests to a provider are authorised.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Auth {
    /// No credentials.
    None,
    /// A key sent in a header.
    ApiKey {
        /// The header that carries the key.
        #[serde(default = "authorization")]
        header: String,
        /// Text placed before the key, including any space.
        #[serde(default = "bearer")]
        prefix: String,
        /// Environment variables read for the key, first match wins.
        #[serde(default)]
        env: Vec<String>,
        /// Page where the user creates a key.
        #[serde(default)]
        key_url: Option<String>,
        /// Whether requests may be sent without a key.
        #[serde(default)]
        optional: bool,
    },
    /// A sign-in flow implemented in `src/auth/`, named by `flow`.
    Login {
        /// The flow's name.
        flow: String,
    },
}

fn authorization() -> String {
    "authorization".into()
}

fn bearer() -> String {
    "Bearer ".into()
}

/// A value the user supplies once, substituted as `{name}` in `base_url` and `headers`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    /// What to ask the user for.
    pub prompt: String,
    /// Environment variables read for the value.
    #[serde(default)]
    pub env: Vec<String>,
    /// The value used when none is given.
    #[serde(default)]
    pub default: Option<String>,
}

/// A model listed in the config file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// The provider's own model ID.
    pub id: String,
    /// The display name.
    #[serde(default)]
    pub name: Option<String>,
    /// Input plus output tokens.
    #[serde(default)]
    pub context_window: Option<u64>,
    /// The most output tokens.
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// The API this model needs when it differs from the provider's.
    #[serde(default)]
    pub format: Option<Format>,
    /// What the provider charges for it.
    #[serde(default)]
    pub price: Option<Price>,
}

/// What a model costs, in US dollars per million tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Price {
    /// Input tokens that no cache served.
    pub input: f64,
    /// Output tokens, reasoning included.
    pub output: f64,
    /// Input tokens read from the provider's cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    /// Input tokens written to the provider's cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
    /// Whether long prompts cost more, so that this is a starting price.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub long_context: bool,
}

impl Price {
    /// This price when every number in it is finite and not negative.
    pub fn valid(self) -> Option<Self> {
        let numbers = [
            Some(self.input),
            Some(self.output),
            self.cache_read,
            self.cache_write,
        ];
        let good = |number: f64| number.is_finite() && number >= 0.0;
        numbers.into_iter().flatten().all(good).then_some(self)
    }
}

/// Where the entries of a provider's model list give prices in US dollars, as JSON pointers
/// into one entry. A list with prices in another currency is not described here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PricePaths {
    /// The number of tokens a listed price is for: 1, 1000 or 1000000.
    pub per_tokens: u64,
    /// The input price.
    pub input: String,
    /// The output price.
    pub output: String,
    /// The price of reading the cache.
    #[serde(default)]
    pub cache_read: Option<String>,
    /// The price of writing the cache.
    #[serde(default)]
    pub cache_write: Option<String>,
    /// Places that hold something only when long prompts cost more. Null, false, zero and empty
    /// values count as nothing.
    #[serde(default)]
    pub long_context: Vec<String>,
}

/// Where a provider's models come from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Models {
    /// Path under `base_url` that lists models, or none when the provider has no such call.
    pub list_path: Option<String>,
    /// Models known without asking, also used when listing fails.
    pub known: Vec<ModelConfig>,
    /// Where the list gives prices, if it does.
    pub prices: Option<PricePaths>,
    /// The provider's ID on models.dev, whose prices fill in what the list leaves out.
    pub models_dev: Option<String>,
}

/// Corrections applied to a request body before it is sent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestRules {
    /// Top-level fields the provider rejects.
    pub drop: Vec<String>,
    /// Top-level fields to rename, old name to new.
    pub rename: BTreeMap<String, String>,
    /// Top-level fields set when the client did not send them.
    pub defaults: BTreeMap<String, toml::Value>,
    /// Fields the provider rejects inside each entry of `messages`.
    pub message_drop: Vec<String>,
    /// Fields to rename inside each entry of `messages`, old name to new.
    pub message_rename: BTreeMap<String, String>,
}

/// One provider, read from `providers/<id>/provider.toml`. The folder name is the ID.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    /// The display name.
    pub name: String,
    /// What kind of service it is.
    pub kind: Kind,
    /// Other words people search for it by, such as its best-known models.
    #[serde(default)]
    pub search: Vec<String>,
    /// The provider's website.
    pub website: String,
    /// The API documentation the file was written from.
    pub docs: String,
    /// The API it speaks.
    pub format: Format,
    /// The URL the format's paths are appended to, without a trailing slash.
    pub base_url: String,
    /// The path requests go to, when it is not the format's usual one.
    #[serde(default)]
    pub path: Option<String>,
    /// How requests are authorised.
    pub auth: Auth,
    /// Fixed headers sent with every request.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// The header in which it wants an ID that stays the same for a whole conversation.
    #[serde(default)]
    pub session_header: Option<String>,
    /// Values the user supplies once.
    #[serde(default)]
    pub variables: BTreeMap<String, Variable>,
    /// Where its models come from.
    #[serde(default)]
    pub models: Models,
    /// Corrections to request bodies.
    #[serde(default)]
    pub request: RequestRules,
}

/// Why a provider file was refused.
#[derive(Clone, Debug, thiserror::Error)]
#[error("providers/{id}/provider.toml: {reason}")]
pub struct ConfigError {
    /// The provider's folder name.
    pub id: String,
    /// What is wrong, in words.
    pub reason: String,
}

impl ProviderConfig {
    /// Parses and checks one provider file.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with the file.
    pub fn parse(id: &str, text: &str) -> Result<Self, ConfigError> {
        let fail = |reason: String| ConfigError {
            id: id.into(),
            reason,
        };
        let config: Self = toml::from_str(text).map_err(|e| fail(e.to_string()))?;
        let good_id = !id.is_empty()
            && id
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
        if !good_id {
            return Err(fail(
                "the folder name must be lowercase letters, digits and dashes".into(),
            ));
        }
        let local = config.kind == Kind::Local;
        if !(config.base_url.starts_with("https://")
            || local && config.base_url.starts_with("http://")
            || config.base_url.starts_with('{'))
        {
            return Err(fail("base_url must use https unless kind is local".into()));
        }
        if config.base_url.ends_with('/') {
            return Err(fail("base_url must not end with a slash".into()));
        }
        for path in [&config.path, &config.models.list_path]
            .into_iter()
            .flatten()
        {
            if !path.starts_with('/') {
                return Err(fail(format!("{path:?} must start with a slash")));
            }
        }
        if let Some(name) = &config.session_header
            && name.parse::<HeaderName>().is_err()
        {
            return Err(fail(format!(
                "session_header {name:?} is not a header's name"
            )));
        }
        for model in &config.models.known {
            if model.price.is_some_and(|price| price.valid().is_none()) {
                let id = &model.id;
                return Err(fail(format!("the price of {id:?} must not be negative")));
            }
        }
        if let Some(prices) = &config.models.prices {
            if config.models.list_path.is_none() {
                return Err(fail("models.prices needs models.list_path".into()));
            }
            if !matches!(prices.per_tokens, 1 | 1000 | 1_000_000) {
                return Err(fail(
                    "models.prices.per_tokens must be 1, 1000 or 1000000".into(),
                ));
            }
            let caches = prices.cache_read.iter().chain(&prices.cache_write);
            for path in [&prices.input, &prices.output]
                .into_iter()
                .chain(caches)
                .chain(&prices.long_context)
            {
                if !path.starts_with('/') {
                    return Err(fail(format!("{path:?} must start with a slash")));
                }
            }
        }
        for text in std::iter::once(&config.base_url).chain(config.headers.values()) {
            for name in placeholders(text) {
                if !config.variables.contains_key(name) {
                    return Err(fail(format!("{{{name}}} has no [variables.{name}]")));
                }
            }
        }
        if config.models.list_path.is_none() && config.models.known.is_empty() {
            return Err(fail("set models.list_path or list models.known".into()));
        }
        Ok(config)
    }
}

/// The `{name}` placeholders in `text`.
pub fn placeholders(text: &str) -> impl Iterator<Item = &str> {
    text.split('{')
        .skip(1)
        .filter_map(|rest| rest.split_once('}').map(|(name, _)| name))
}
