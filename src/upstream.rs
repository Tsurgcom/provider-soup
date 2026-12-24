//! Calling providers: addresses, credentials, body corrections and reading what comes back.

use crate::config::{Auth, Kind, ProviderConfig, RequestRules, placeholders};
use crate::credentials::Credentials;
use crate::error::Error;
use crate::format::Sse;
use crate::server::App;
use bytes::Bytes;
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue, RETRY_AFTER};
use reqwest::{Method, Response, Url};
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::Value;
use serde_json::value::RawValue;
use std::collections::BTreeMap;
use std::fmt;
use std::time::{Duration, SystemTime};

const ERROR_BODY_LIMIT: usize = 1024 * 1024;
const ERROR_BODY_WAIT: Duration = Duration::from_secs(15);
const SECRET_NAMES: [&str; 4] = ["key", "token", "secret", "password"];

/// Whether a variable's name says that its value is secret.
pub fn is_secret(variable: &str) -> bool {
    let name = variable.to_ascii_lowercase();
    SECRET_NAMES.iter().any(|word| name.contains(word))
}

/// A provider's address with the user's values filled in, without a trailing slash.
///
/// # Errors
///
/// Returns a 400 when a value is missing, or would send requests somewhere the provider file
/// does not say.
pub fn base_url(
    id: &str,
    config: &ProviderConfig,
    credentials: &Credentials,
) -> Result<Url, Error> {
    let mut address = String::new();
    let mut rest = config.base_url.as_str();
    while let Some((before, after)) = rest.split_once('{') {
        let Some((name, after)) = after.split_once('}') else {
            break;
        };
        address.push_str(before);
        let local = config.kind == Kind::Local;
        let place = Place::of(&address, after);
        let value = place.tidy(&variable(id, name, config, credentials)?, after, local);
        if !place.accepts(&value) {
            return Err(invalid_variable(config, name, place.wants(local)));
        }
        address.push_str(&value);
        rest = after;
    }
    address.push_str(rest);

    let invalid = |reason: &str| {
        Error::new(
            400,
            "invalid_address",
            format!("The address of {} {reason}.", config.name),
        )
    };
    let url = Url::parse(&address).map_err(|_| invalid("is not a valid URL"))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(invalid("must not contain a user name or password"));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(invalid("must not contain ? or #"));
    }
    let secure = match url.scheme() {
        "https" => true,
        "http" => config.kind == Kind::Local || is_loopback(&url),
        _ => false,
    };
    if !secure {
        return Err(invalid(
            "must start with https://, because it is not on this computer",
        ));
    }
    Ok(url)
}

pub(crate) fn is_loopback(url: &Url) -> bool {
    let host = url.host_str().unwrap_or_default();
    let name = host.trim_end_matches('.');
    let address = host.trim_start_matches('[').trim_end_matches(']');
    name == "localhost"
        || name.ends_with(".localhost")
        || address
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.to_canonical().is_loopback() || ip.is_unspecified())
}

#[derive(Clone, Copy)]
enum Place {
    Address,
    Host,
    Subdomain,
    Label,
    Path,
}

impl Place {
    fn of(before: &str, after: &str) -> Self {
        if before.is_empty() {
            return Self::Address;
        }
        match before.split_once("://") {
            Some((_, host)) if !host.contains('/') => {
                if host.is_empty() && (after.is_empty() || after.starts_with(['/', ':'])) {
                    Self::Host
                } else if after.starts_with('.') {
                    Self::Subdomain
                } else {
                    Self::Label
                }
            }
            _ => Self::Path,
        }
    }

    fn tidy(self, value: &str, after: &str, local: bool) -> String {
        if !matches!(self, Self::Address | Self::Host) {
            return value.into();
        }
        let value = value.trim_end_matches('/');
        let value = value.strip_suffix(after).unwrap_or(value);
        let value = value.trim_end_matches('/');
        if matches!(self, Self::Address) {
            let prefix = if local && !value.contains("://") {
                "http://"
            } else {
                ""
            };
            return format!("{prefix}{value}");
        }
        let bare = value.strip_prefix("https://");
        bare.or_else(|| value.strip_prefix("http://"))
            .unwrap_or(value)
            .into()
    }

    fn accepts(self, value: &str) -> bool {
        let only = |extra: &str| {
            value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || extra.contains(c))
        };
        let dotted = !value.starts_with('.') && !value.ends_with('.') && !value.contains("..");
        match self {
            Self::Address => value.starts_with("https://") || value.starts_with("http://"),
            Self::Host => only("-.:[]") && dotted,
            Self::Subdomain => only("-.") && dotted,
            Self::Label => only("-"),
            Self::Path => only("-._~@:") && dotted,
        }
    }

    fn wants(self, local: bool) -> &'static str {
        match self {
            Self::Address if local => "it must be an address such as http://127.0.0.1:8000",
            Self::Address => "it must be a full address starting with https://",
            Self::Host => "it must be a host name, with a port if needed",
            Self::Subdomain => "it may contain only letters, digits, dashes and dots",
            Self::Label => "it may contain only letters, digits and dashes",
            Self::Path => "it may not contain slashes or other special characters",
        }
    }
}

fn variable(
    id: &str,
    name: &str,
    config: &ProviderConfig,
    credentials: &Credentials,
) -> Result<String, Error> {
    credentials
        .variable(id, name, config)
        .ok_or_else(|| not_connected(id, config, credentials))
}

fn invalid_variable(config: &ProviderConfig, name: &str, wants: &str) -> Error {
    Error::new(
        400,
        "invalid_variable",
        format!(
            "The value of {name:?} for {} cannot be used: {wants}.",
            config.name
        ),
    )
}

fn not_connected(id: &str, config: &ProviderConfig, credentials: &Credentials) -> Error {
    let name = &config.name;
    let message = if credentials.address_changed(id, config) {
        format!(
            "The address of {name} changed since you connected it, so what you saved for it is not used. If you trust the new address, run: provider-soup connect {id}"
        )
    } else {
        format!("{name} is not connected. Run: provider-soup connect {id}")
    };
    Error::new(401, "not_connected", message)
}

/// The headers sent to a provider: its fixed ones, then the user's key.
///
/// # Errors
///
/// Returns a 401 when the provider is not connected and a 400 when a value cannot be sent.
pub fn headers(
    id: &str,
    config: &ProviderConfig,
    credentials: &Credentials,
) -> Result<HeaderMap, Error> {
    let mut headers = HeaderMap::new();
    let unusable = |name: &str| {
        Error::new(
            400,
            "invalid_header",
            format!("The header {name:?} for {} cannot be sent.", config.name),
        )
    };
    let mut add = |name: &str, value: &str, secret: bool| {
        let header = HeaderName::from_bytes(name.as_bytes()).map_err(|_| unusable(name))?;
        let mut value = HeaderValue::from_str(value).map_err(|_| unusable(name))?;
        value.set_sensitive(secret);
        headers.insert(header, value);
        Ok::<_, Error>(())
    };
    for (name, template) in &config.headers {
        let mut value = template.clone();
        for placeholder in placeholders(template) {
            let filled = variable(id, placeholder, config, credentials)?;
            value = value.replace(&format!("{{{placeholder}}}"), &filled);
        }
        add(name, &value, placeholders(template).next().is_some())?;
    }
    match &config.auth {
        Auth::None => {}
        Auth::ApiKey {
            header,
            prefix,
            optional,
            ..
        } => match credentials.key(id, config) {
            Some(key) => add(header, &format!("{prefix}{key}"), true)?,
            None if *optional && !credentials.address_changed(id, config) => {}
            None => return Err(not_connected(id, config, credentials)),
        },
        Auth::Login { .. } => return Err(not_connected(id, config, credentials)),
    }
    Ok(headers)
}

/// What must never be repeated from a provider's messages, longest first: the key, the values
/// sent in headers and the values whose name says they are secret.
pub fn secrets(id: &str, config: &ProviderConfig, credentials: &Credentials) -> Vec<String> {
    let variables = config.variables.iter().filter_map(|(name, variable)| {
        let named = is_secret(name);
        let sent = config
            .headers
            .values()
            .any(|template| placeholders(template).any(|used| used == name));
        let shortest = match (named, sent) {
            (true, _) => 4,
            (false, true) => 8,
            (false, false) => return None,
        };
        credentials
            .variable(id, name, config)
            .filter(|value| value.len() >= shortest && variable.default.as_ref() != Some(value))
    });
    let key = credentials.key(id, config).filter(|key| key.len() >= 4);
    let mut secrets: Vec<_> = key.into_iter().chain(variables).collect();
    secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
    secrets
}

/// `text` with every secret replaced, also where it is written with JSON escapes.
pub fn redact(text: &str, secrets: &[String]) -> String {
    secrets.iter().fold(text.to_owned(), |text, secret| {
        redact_one(&text, secret).unwrap_or(text)
    })
}

fn redact_one(text: &str, secret: &str) -> Option<String> {
    let first = secret.chars().next()?;
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(['\\', first]) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let used = match length_of(secret, rest) {
            Some(length) => {
                out.push_str("[key]");
                length
            }
            None => {
                let slashes = rest.len() - rest.trim_start_matches('\\').len();
                let skipped = slashes.max(rest.chars().next()?.len_utf8());
                out.push_str(&rest[..skipped]);
                skipped
            }
        };
        rest = &rest[used..];
    }
    out.push_str(rest);
    Some(out)
}

fn length_of(secret: &str, text: &str) -> Option<usize> {
    let mut rest = text;
    let mut wanted = secret.chars().peekable();
    while let Some(c) = wanted.next() {
        let bare = rest.trim_start_matches('\\');
        let escaped = bare.len() < rest.len();
        let after_code = bare
            .strip_prefix('u')
            .filter(|_| escaped)
            .and_then(|code| code.split_at_checked(4))
            .filter(|(code, _)| u32::from_str_radix(code, 16) == Ok(c.into()))
            .map(|(_, after)| after);
        rest = match after_code {
            Some(after) => after,
            None if c == '\\' && escaped => {
                while wanted.next_if_eq(&'\\').is_some() {}
                bare
            }
            None => bare.strip_prefix(c)?,
        };
    }
    Some(text.len() - rest.len())
}

/// A request body whose fields are kept as the client wrote them.
pub struct RawObject<'a> {
    body: &'a [u8],
    fields: Vec<(String, &'a RawValue)>,
}

struct Fields<'a>(Vec<(String, &'a RawValue)>);

impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Object;
        impl<'de> Visitor<'de> for Object {
            type Value = Fields<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut fields = Vec::new();
                while let Some(field) = map.next_entry()? {
                    fields.push(field);
                }
                Ok(Fields(fields))
            }
        }
        deserializer.deserialize_map(Object)
    }
}

impl<'a> RawObject<'a> {
    /// Reads the top level of a JSON object.
    ///
    /// # Errors
    ///
    /// Returns a 400 saying where the JSON is wrong.
    pub fn parse(body: &'a [u8]) -> Result<Self, Error> {
        let Fields(fields) = serde_json::from_slice(body).map_err(|e| {
            Error::new(
                400,
                "invalid_request",
                format!("The request body is not valid: {e}"),
            )
        })?;
        Ok(Self { body, fields })
    }

    /// The value of a top-level field, when it is there and of the wanted type.
    pub fn get<T: Deserialize<'a>>(&self, name: &str) -> Option<T> {
        let (_, value) = self.fields.iter().rev().find(|(key, _)| key == name)?;
        serde_json::from_str(value.get()).ok()
    }

    /// The body with the fields in `set` given new values, written as JSON, and then the
    /// provider's corrections. Everything else stays byte for byte.
    pub fn rewrite(&self, set: &[(&str, String)], rules: &RequestRules) -> Vec<u8> {
        let new = |key: &str| set.iter().find(|(name, _)| *name == key);
        let missing = || {
            set.iter()
                .filter(|(name, _)| !self.fields.iter().any(|(key, _)| key == name))
                .map(|(name, value)| (*name, value.as_str()))
        };
        if *rules == RequestRules::default()
            && let Some((_, last)) = self.fields.last()
        {
            let start =
                |value: &RawValue| value.get().as_ptr() as usize - self.body.as_ptr() as usize;
            let mut out = Vec::with_capacity(self.body.len() + 64);
            let mut copied = 0;
            for (key, value) in &self.fields {
                if let Some((_, new)) = new(key) {
                    out.extend_from_slice(&self.body[copied..start(value)]);
                    out.extend_from_slice(new.as_bytes());
                    copied = start(value) + value.get().len();
                }
            }
            let end = start(last) + last.get().len();
            out.extend_from_slice(&self.body[copied..end]);
            for (key, value) in missing() {
                out.extend_from_slice(format!(",{}:{value}", Value::from(key)).as_bytes());
            }
            out.extend_from_slice(&self.body[end..]);
            return out;
        }

        let fields = self.fields.iter().map(|(key, value)| {
            let value = new(key).map_or(value.get(), |(_, new)| new);
            (key.as_str(), value)
        });
        let mut fields = correct(fields.chain(missing()), &rules.drop, &rules.rename);
        let messages = fields.iter().find(|(key, _)| *key == "messages");
        let messages = messages.and_then(|(_, text)| correct_messages(text, rules));
        if let Some(messages) = &messages {
            for (key, value) in &mut fields {
                if *key == "messages" {
                    *value = messages;
                }
            }
        }
        let defaults: Vec<(&String, String)> = rules
            .defaults
            .iter()
            .filter(|(key, _)| !fields.iter().any(|(present, _)| present == key))
            .filter_map(|(key, value)| Some((key, serde_json::to_string(value).ok()?)))
            .collect();
        fields.extend(defaults.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        write_object(&fields).into_bytes()
    }
}

fn correct<'a>(
    fields: impl Iterator<Item = (&'a str, &'a str)>,
    drop: &[String],
    rename: &'a BTreeMap<String, String>,
) -> Vec<(&'a str, &'a str)> {
    let fields: Vec<_> = fields.collect();
    let renamed = |key: &'a str| match rename.get(key) {
        Some(new) if fields.iter().any(|(other, _)| other == new) => None,
        Some(new) => Some(new.as_str()),
        None => Some(key),
    };
    fields
        .iter()
        .filter(|(key, _)| !drop.iter().any(|dropped| dropped == key))
        .filter_map(|(key, value)| Some((renamed(key)?, *value)))
        .collect()
}

fn correct_messages(text: &str, rules: &RequestRules) -> Option<String> {
    if rules.message_drop.is_empty() && rules.message_rename.is_empty() {
        return None;
    }
    let messages: Vec<&RawValue> = serde_json::from_str(text).ok()?;
    let corrected: Vec<_> = messages
        .into_iter()
        .map(|message| match serde_json::from_str(message.get()) {
            Ok(Fields(fields)) => {
                let fields = fields
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.get()));
                write_object(&correct(fields, &rules.message_drop, &rules.message_rename))
            }
            Err(_) => message.get().to_owned(),
        })
        .collect();
    Some(format!("[{}]", corrected.join(",")))
}

fn write_object(fields: &[(&str, &str)]) -> String {
    let fields: Vec<_> = fields
        .iter()
        .map(|(key, value)| format!("{}:{value}", Value::from(*key)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

/// Sends a request to a provider and waits for the start of its answer, whatever its status.
/// `path` is added to the provider's address and may carry a query.
///
/// # Errors
///
/// Returns why the provider could not be asked or did not answer in time.
pub async fn send(
    app: &App,
    id: &str,
    config: &ProviderConfig,
    path: &str,
    extra: &HeaderMap,
    body: Option<Vec<u8>>,
    wait: Duration,
) -> Result<Response, Error> {
    let keychain_wait = app.limits.keychain.min(wait / 2);
    app.credentials.load(id, config, keychain_wait).await?;
    let base = base_url(id, config, &app.credentials)?;
    let own = headers(id, config, &app.credentials)?;
    let prefix = base.path().trim_end_matches('/').to_owned();
    let url = Url::parse(&format!("{}{path}", base.as_str().trim_end_matches('/')))
        .ok()
        .filter(|url| url.origin() == base.origin() && url.path().starts_with(&prefix))
        .ok_or_else(|| Error::new(400, "invalid_model", "The model name cannot be used."))?;
    let method = if body.is_some() {
        Method::POST
    } else {
        Method::GET
    };
    let client = app.client_for(&url);
    let mut request = client.request(method, url).headers(extra.clone());
    if let Some(body) = body {
        request = request
            .header("content-type", "application/json")
            .body(body);
    } else {
        request = request.header(ACCEPT, "application/json");
    }
    let sent = tokio::time::timeout(wait, request.headers(own).send()).await;
    match sent {
        Ok(Ok(response)) if response.status().is_redirection() => Err(Error::new(
            400,
            "provider_redirect",
            format!(
                "{} answered with a redirect, which is not followed so the key stays with it. Check its address.",
                config.name
            ),
        )),
        Ok(Ok(response)) => Ok(response),
        Ok(Err(e)) => Err(unreachable(config, &e)),
        Err(_) => Err(silent(config)),
    }
}

/// The error for a provider that stopped answering.
pub fn silent(config: &ProviderConfig) -> Error {
    Error::new(
        504,
        "provider_timeout",
        format!("{} did not answer in time.", config.name),
    )
}

/// The error for a connection that could not be made or broke.
pub fn unreachable(config: &ProviderConfig, error: &reqwest::Error) -> Error {
    let mut source = std::error::Error::source(error);
    let mut cause = "the connection failed".to_owned();
    while let Some(deeper) = source {
        cause = deeper.to_string();
        source = deeper.source();
    }
    let reason = if error.is_timeout() {
        "it took too long".to_owned()
    } else {
        cause
    };
    let problem = if error.is_connect() {
        "Could not reach"
    } else {
        "Lost the connection to"
    };
    Error::new(
        502,
        "provider_unreachable",
        format!("{problem} {}: {reason}.", config.name),
    )
}

/// Reads a whole answer, giving up when nothing arrives for `silence`.
///
/// # Errors
///
/// Returns why it could not be read, or that it is longer than `limit`.
pub async fn read_whole(
    config: &ProviderConfig,
    mut response: Response,
    limit: usize,
    silence: Duration,
) -> Result<Bytes, Error> {
    let mut body = Vec::new();
    loop {
        match tokio::time::timeout(silence, response.chunk()).await {
            Err(_) => return Err(silent(config)),
            Ok(Err(e)) => return Err(unreachable(config, &e)),
            Ok(Ok(None)) => return Ok(body.into()),
            Ok(Ok(Some(chunk))) => body.extend_from_slice(&chunk),
        }
        if body.len() > limit {
            return Err(Error::new(
                502,
                "answer_too_large",
                format!("The answer from {} is too large.", config.name),
            ));
        }
    }
}

/// Reads the body of a refusal. What cannot be read is left out.
pub async fn read_refusal(mut response: Response) -> Vec<u8> {
    let mut body = Vec::new();
    let _ = tokio::time::timeout(ERROR_BODY_WAIT, async {
        while let Ok(Some(chunk)) = response.chunk().await {
            body.extend_from_slice(&chunk);
            if body.len() > ERROR_BODY_LIMIT {
                break;
            }
        }
    })
    .await;
    body
}

/// Fetches JSON from a provider, such as its model list.
///
/// # Errors
///
/// Returns why it failed, with the provider's status when it refused.
pub async fn get_json(
    app: &App,
    id: &str,
    config: &ProviderConfig,
    path: &str,
    wait: Duration,
) -> Result<Value, Error> {
    let response = send(app, id, config, path, &HeaderMap::new(), None, wait).await?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let message = match status {
            401 | 403 => format!("{} refused the key ({status}).", config.name),
            _ => format!("{} answered {status}.", config.name),
        };
        return Err(Error::new(status, "provider_refused", message));
    }
    let body = read_whole(config, response, app.limits.body, wait).await?;
    serde_json::from_slice(&body).map_err(|_| {
        Error::new(
            502,
            "invalid_answer",
            format!("{} did not answer with JSON.", config.name),
        )
    })
}

/// The seconds a provider asked to wait, from `Retry-After` in seconds or as a date, or from
/// `retry-after-ms`.
pub fn retry_after(headers: &HeaderMap, now: SystemTime) -> Option<u64> {
    let text = |name: &str| headers.get(name)?.to_str().ok().map(str::trim);
    if let Some(milliseconds) = text("retry-after-ms").and_then(|v| v.parse::<u64>().ok()) {
        return Some(milliseconds.div_ceil(1000));
    }
    let value = text(RETRY_AFTER.as_str())?;
    if let Ok(seconds) = value.parse::<f64>() {
        return (seconds.is_finite() && seconds >= 0.0).then_some(seconds.ceil() as u64);
    }
    let until = httpdate::parse_http_date(value).ok()?;
    let left = until.duration_since(now).unwrap_or_default();
    Some(left.as_millis().div_ceil(1000) as u64)
}

/// Splits a byte stream into server-sent events, however the bytes are cut.
#[derive(Debug)]
pub struct SseDecoder {
    limit: usize,
    line: Vec<u8>,
    event: Option<String>,
    data: Option<String>,
    unfinished: usize,
    after_cr: bool,
    first_line: bool,
}

impl SseDecoder {
    /// A decoder that refuses events longer than `limit` bytes, counting comments in them.
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            line: Vec::new(),
            event: None,
            data: None,
            unfinished: 0,
            after_cr: false,
            first_line: true,
        }
    }

    /// Takes the next bytes and returns the events they complete.
    ///
    /// # Errors
    ///
    /// Returns a 502 when an event is too long.
    pub fn push(&mut self, mut bytes: &[u8]) -> Result<Vec<Sse>, Error> {
        let mut events = Vec::new();
        while let Some((event, used)) = self.next(bytes)? {
            events.push(event);
            bytes = &bytes[used..];
        }
        Ok(events)
    }

    /// Takes bytes up to the end of the first event they complete, and returns it with the
    /// number of bytes taken. Returns nothing when it took them all without completing one.
    ///
    /// # Errors
    ///
    /// Returns a 502 when an event is too long.
    pub fn next(&mut self, bytes: &[u8]) -> Result<Option<(Sse, usize)>, Error> {
        let mut at = 0;
        while at < bytes.len() {
            if std::mem::take(&mut self.after_cr) && bytes[at] == b'\n' {
                at += 1;
                continue;
            }
            let rest = &bytes[at..];
            let Some(end) = rest.iter().position(|b| matches!(b, b'\n' | b'\r')) else {
                self.line.extend_from_slice(rest);
                self.unfinished += rest.len();
                break;
            };
            self.line.extend_from_slice(&rest[..end]);
            self.unfinished += end + 1;
            self.after_cr = rest[end] == b'\r';
            at += end + 1;
            let event = self.end_line();
            if self.at_boundary() {
                self.unfinished = 0;
            }
            if let Some(event) = event {
                if self.after_cr && bytes.get(at) == Some(&b'\n') {
                    self.after_cr = false;
                    at += 1;
                }
                return Ok(Some((event, at)));
            }
        }
        if self.unfinished > self.limit {
            return Err(Error::new(
                502,
                "answer_too_large",
                "The provider sent an event that is too large.",
            ));
        }
        Ok(None)
    }

    /// Returns the last event of a stream that ended without its closing blank line.
    pub fn finish(&mut self) -> Option<Sse> {
        let last = (!self.line.is_empty()).then(|| self.end_line()).flatten();
        last.or_else(|| self.dispatch())
    }

    /// Whether the bytes so far end between two events.
    pub fn at_boundary(&self) -> bool {
        self.line.is_empty() && self.event.is_none() && self.data.is_none()
    }

    fn end_line(&mut self) -> Option<Sse> {
        let line = std::mem::take(&mut self.line);
        let mut line = String::from_utf8_lossy(&line);
        if std::mem::take(&mut self.first_line)
            && let Some(rest) = line.strip_prefix('\u{feff}')
        {
            line = rest.to_owned().into();
        }
        if line.is_empty() {
            return self.dispatch();
        }
        let (field, value) = line.split_once(':').unwrap_or((&line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.event = Some(value.into()),
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.into()),
            },
            _ => {}
        }
        None
    }

    fn dispatch(&mut self) -> Option<Sse> {
        let event = self.event.take();
        self.data.take().map(|data| Sse { event, data })
    }
}

/// The bytes of one server-sent event.
pub fn encode_sse(sse: &Sse) -> Bytes {
    let mut out = String::with_capacity(sse.data.len() + 32);
    if let Some(event) = &sse.event {
        out.push_str("event: ");
        out.push_str(event);
        out.push('\n');
    }
    for line in sse.data.split('\n') {
        out.push_str("data: ");
        out.push_str(line);
        out.push('\n');
    }
    out.push('\n');
    out.into()
}
