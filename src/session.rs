//! A stable ID for each conversation, for providers that route requests by it.

use crate::config::Format;
use crate::format::Codec;
use crate::ir::{Part, Request};
use crate::upstream::RawObject;
use axum::http::HeaderMap;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

const CLIENT_HEADERS: [&[&str]; 8] = [
    &["x-opencode-session"],
    &["x-claude-code-session-id", "x-claude-code-agent-id"],
    &["thread-id"],
    &["session-id"],
    &["session_id"],
    &["x-deepseek-harness-session-id"],
    &["x-session-id"],
    &["x-session-affinity"],
];
const CLIENT_FIELD: &str = "prompt_cache_key";
const INSTRUCTIONS: [&str; 4] = [
    "system",
    "instructions",
    "systemInstruction",
    "system_instruction",
];
const TURNS: [&str; 3] = ["messages", "input", "contents"];

/// The conversation's ID, from what the client says of it. It is a hash, because a client's
/// own ID may hold a name.
pub fn from_client(headers: &HeaderMap, body: &RawObject<'_>) -> Option<String> {
    let sent = |name: &str| {
        let value = headers.get(name)?.as_bytes().trim_ascii();
        (!value.is_empty()).then_some(value)
    };
    let in_headers = CLIENT_HEADERS.iter().find_map(|names| {
        sent(names[0])?;
        let parts = names.iter().filter_map(|name| sent(name));
        Some(hash(parts))
    });
    in_headers.or_else(|| {
        let key = body.get::<String>(CLIENT_FIELD)?;
        (!key.trim().is_empty()).then(|| hash([key.as_bytes()]))
    })
}

/// The conversation's ID, from how it begins: the instructions and everything before the first
/// answer. These stay the same while it grows, whichever API it arrives in. Two conversations
/// that begin alike share an ID.
pub fn from_opening(codec: &dyn Codec, body: &Value) -> String {
    let opening = Value::Object(opening(codec.format(), body));
    let mut request = opening.clone();
    for name in ["model", "max_tokens"] {
        if let Some(value) = body.get(name) {
            request[name] = value.clone();
        }
    }
    match codec.read_request(&request) {
        Ok(request) => {
            let said = said(&request);
            hash([request.system.concat().as_bytes(), said.as_bytes()])
        }
        Err(_) => hash([opening.to_string().as_bytes()]),
    }
}

fn opening(format: Format, body: &Value) -> Map<String, Value> {
    let mut opening = Map::new();
    for name in INSTRUCTIONS {
        if let Some(value) = body.get(name) {
            opening.insert(name.into(), value.clone());
        }
    }
    let is_user = |turn: &Value| match turn.get("role") {
        Some(role) => role == "user",
        None => format == Format::Gemini,
    };
    for name in TURNS {
        let turns = match body.get(name) {
            Some(Value::Array(turns)) => {
                let before = turns.iter().take_while(|turn| !is_user(turn)).count();
                let asked = turns[before..].iter().take_while(|turn| is_user(turn));
                let length = match asked.count() {
                    0 => 1,
                    asked => before + asked,
                };
                turns.iter().take(length).cloned().collect()
            }
            Some(turns) => turns.clone(),
            None => continue,
        };
        opening.insert(name.into(), turns);
    }
    opening
}

fn said(request: &Request) -> String {
    let parts = request.messages.iter().flat_map(|message| &message.parts);
    parts
        .map(|part| match part {
            Part::Text(text) | Part::Reasoning { text, .. } => text.as_str(),
            Part::MediaUrl { url, .. } => url,
            Part::Media { data, .. } => data,
            Part::ToolCall { arguments, .. } => arguments,
            Part::ToolResult { id, .. } => id,
        })
        .collect()
}

fn hash<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update(part.len().to_be_bytes());
        hash.update(part);
    }
    let digest = hash.finalize();
    digest[..16].iter().map(|b| format!("{b:02x}")).collect()
}
