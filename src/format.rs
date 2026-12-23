//! Converting between the API formats and [`crate::ir`].

use crate::config::Format;
use crate::error::Error;
use crate::ir::{Event, Request};
use serde_json::{Value, json};

pub mod anthropic;
pub mod gemini;
pub mod openai_chat;
pub mod openai_responses;

/// One server-sent event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sse {
    /// The `event:` name, when there is one.
    pub event: Option<String>,
    /// The `data:` text.
    pub data: String,
}

/// Reads a provider's stream. One is made for each answer.
pub trait StreamReader: Send {
    /// Turns one server-sent event into neutral events.
    fn read(&mut self, sse: &Sse) -> Vec<Event>;
    /// Called when the provider closes the stream; returns an `Error` event when the answer
    /// was cut short.
    fn end(&mut self) -> Vec<Event>;
}

/// Writes an answer to a client. One is made for each answer.
pub trait StreamWriter: Send {
    /// Turns one neutral event into the server-sent events the client expects, including the
    /// closing ones after `Finish` or `Error`.
    fn write(&mut self, event: &Event) -> Vec<Sse>;
}

/// Whether JSON text could hold the mark of a signature from another format, or spells a letter,
/// digit or `-_:` as a `\u` escape, which could hide the mark or any other word.
pub fn has_mark(body: &str) -> bool {
    body.contains("soup-sig:")
        || body.match_indices("\\u00").any(|(at, escape)| {
            let digits = at + escape.len();
            body.get(digits..digits + 2)
                .and_then(|digits| u8::from_str_radix(digits, 16).ok())
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || b"-_:".contains(&byte))
        })
}

const STRICT_KEYWORDS: [&str; 23] = [
    "$defs",
    "$schema",
    "additionalProperties",
    "anyOf",
    "const",
    "definitions",
    "description",
    "enum",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "items",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "multipleOf",
    "pattern",
    "properties",
    "required",
    "title",
    "type",
];

const STRICT_STRING_FORMATS: [&str; 9] = [
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "time",
    "uuid",
];

/// Whether a schema meets the rules OpenAI sets for `strict`: every object is closed and requires
/// all its properties, and no unsupported keyword is used. OpenAI refuses `strict` otherwise.
pub fn allows_strict(schema: &Value) -> bool {
    schema["type"] == "object" && schema.get("anyOf").is_none() && follows_strict_rules(schema)
}

fn follows_strict_rules(schema: &Value) -> bool {
    let Some(fields) = schema.as_object() else {
        return false;
    };
    if fields.contains_key("$ref") {
        return fields.len() == 1;
    }
    let is_known = fields.iter().all(|(name, value)| match name.as_str() {
        "format" => value
            .as_str()
            .is_some_and(|format| STRICT_STRING_FORMATS.contains(&format)),
        name => STRICT_KEYWORDS.contains(&name),
    });
    let is_closed = !is_object_schema(schema)
        || schema.get("additionalProperties") == Some(&json!(false))
            && schema
                .get("properties")
                .and_then(Value::as_object)
                .is_none_or(|properties| {
                    let required = schema.get("required").and_then(Value::as_array);
                    properties
                        .keys()
                        .all(|name| required.is_some_and(|all| all.iter().any(|one| one == name)))
                });
    (fields.contains_key("type") || fields.contains_key("anyOf"))
        && is_known
        && is_closed
        && sub_schemas(schema).into_iter().all(follows_strict_rules)
}

pub(crate) fn sub_schemas(schema: &Value) -> Vec<&Value> {
    let mut found = Vec::new();
    for name in ["properties", "$defs", "definitions"] {
        if let Some(fields) = schema.get(name).and_then(Value::as_object) {
            found.extend(fields.values());
        }
    }
    for name in ["anyOf", "oneOf", "allOf"] {
        if let Some(list) = schema.get(name).and_then(Value::as_array) {
            found.extend(list);
        }
    }
    found.extend(schema.get("items"));
    found
}

pub(crate) fn is_object_schema(schema: &Value) -> bool {
    schema.get("properties").is_some()
        || match schema.get("type") {
            Some(Value::String(name)) => name == "object",
            Some(Value::Array(names)) => names.iter().any(|name| name == "object"),
            _ => false,
        }
}

/// One API format, able to act as both the client's and the provider's side.
pub trait Codec: Send + Sync {
    /// The format.
    fn format(&self) -> Format;
    /// The path under `base_url` for this request; Gemini puts the model in it.
    fn path(&self, request: &Request) -> String;
    /// Reads a client's request body. `model` is left as the client sent it.
    ///
    /// # Errors
    ///
    /// Returns a 400 naming the field that is wrong.
    fn read_request(&self, body: &Value) -> Result<Request, Error>;
    /// Builds the body sent to a provider.
    ///
    /// # Errors
    ///
    /// Returns a 400 when the request needs something this format cannot express.
    fn write_request(&self, request: &Request) -> Result<Value, Error>;
    /// Removes from a body that is passed through unconverted every signature marked as coming
    /// from another format, with the thinking block it belongs to where the format requires one.
    /// `body` names the model it is sent to, which can decide what must go.
    fn strip_foreign(&self, body: &mut Value);
    /// Whether [`Codec::strip_foreign`] could change this JSON text. A quick look that may say
    /// yes without need, but never no by mistake.
    fn may_hold_foreign(&self, body: &str) -> bool {
        has_mark(body)
    }
    /// Reads a provider's complete, unstreamed answer.
    ///
    /// # Errors
    ///
    /// Returns a 502 when it is not an answer in this format.
    fn read_response(&self, body: &Value) -> Result<Vec<Event>, Error>;
    /// Builds the complete, unstreamed answer for a client.
    fn write_response(&self, request: &Request, events: &[Event]) -> Value;
    /// Reads a provider's error body.
    fn read_error(&self, status: u16, body: &[u8]) -> Error;
    /// Builds the error body a client of this format expects.
    fn write_error(&self, error: &Error) -> Value;
    /// Starts reading a provider's stream.
    fn stream_reader(&self) -> Box<dyn StreamReader>;
    /// Starts writing a stream to a client.
    fn stream_writer(&self, request: &Request) -> Box<dyn StreamWriter>;
}
