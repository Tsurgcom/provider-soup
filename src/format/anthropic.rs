//! Anthropic Messages, documented at <https://platform.claude.com/docs/en/api/messages>.

use super::{
    Codec, Sse, StreamReader, StreamWriter, allows_strict, has_mark, is_object_schema, sub_schemas,
};
use crate::config::Format;
use crate::error::Error;
use crate::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};

/// The `max_tokens` sent for Claude 4.5 and later when the client set no limit. Anthropic
/// requires the field, and every one of these models accepts this much; it covers thinking and
/// the answer together.
pub const CLAUDE_MAX_TOKENS: u64 = 64_000;

/// The `max_tokens` sent for any other model when the client set no limit.
pub const OTHER_MAX_TOKENS: u64 = 32_000;

/// Marks a reasoning signature that holds a `redacted_thinking` block's data. Its length keeps
/// base64 data valid as base64.
pub const REDACTED_PREFIX: &str = "redactedThinking";

const EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

const NATIVE_FIELDS: [&str; 10] = [
    "cache_control",
    "container",
    "context_management",
    "diagnostics",
    "fallbacks",
    "inference_geo",
    "mcp_servers",
    "speed",
    "thread",
    "output_config",
];

const ERROR_KINDS: [(u16, &str, &str); 11] = [
    (400, "invalid_request_error", "invalid_request"),
    (401, "authentication_error", "unauthorized"),
    (402, "billing_error", "billing"),
    (403, "permission_error", "forbidden"),
    (404, "not_found_error", "not_found"),
    (409, "conflict_error", "conflict"),
    (413, "request_too_large", "too_large"),
    (429, "rate_limit_error", "rate_limited"),
    (500, "api_error", "provider_error"),
    (504, "timeout_error", "timeout"),
    (529, "overloaded_error", "overloaded"),
];

const DETAILED_CODES: [&str; 3] = ["thread_", "resumption_", "enforced_spend_limit_reached"];

/// The Anthropic Messages API.
///
/// Reasoning effort becomes `output_config.effort` with adaptive thinking on Claude 4.6 and
/// later, and a thinking budget on older Claude models and on other models behind this API.
/// Sampling settings a model rejects are left out.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnthropicMessages;

impl Codec for AnthropicMessages {
    fn format(&self) -> Format {
        Format::AnthropicMessages
    }

    fn path(&self, _request: &Request) -> String {
        "/messages".into()
    }

    fn read_request(&self, body: &Value) -> Result<Request, Error> {
        read_request(body)
    }

    fn write_request(&self, request: &Request) -> Result<Value, Error> {
        write_request(request)
    }

    fn strip_foreign(&self, body: &mut Value) {
        strip_foreign(body);
    }

    fn may_hold_foreign(&self, body: &str) -> bool {
        let is_value = |(at, word): (usize, &str)| {
            let rest = body[at + word.len()..].trim_start();
            !rest.starts_with(':')
        };
        has_mark(body)
            || body.contains("\"redacted_thinking\"")
            || body.match_indices("\"thinking\"").any(is_value)
    }

    fn read_response(&self, body: &Value) -> Result<Vec<Event>, Error> {
        read_response(body)
    }

    fn write_response(&self, request: &Request, events: &[Event]) -> Value {
        write_response(request, events)
    }

    fn read_error(&self, status: u16, body: &[u8]) -> Error {
        read_error(status, body)
    }

    fn write_error(&self, error: &Error) -> Value {
        let mut body = json!({
            "type": "error",
            "error": {"type": error_type(error.status), "message": error.message},
        });
        if DETAILED_CODES
            .iter()
            .any(|start| error.code.starts_with(start))
        {
            body["error"]["details"] = json!({"error_code": error.code});
        }
        body
    }

    fn stream_reader(&self) -> Box<dyn StreamReader> {
        Box::new(Reader::default())
    }

    fn stream_writer(&self, request: &Request) -> Box<dyn StreamWriter> {
        Box::new(Writer {
            model: request.model.clone(),
            ..Writer::default()
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Thinking {
    Adaptive,
    Budget,
    Unsupported,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkingOff {
    Omit,
    Disabled,
    BetweenTools,
    LowestEffort,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sampling {
    Free,
    Limited,
    Rejected,
}

struct Abilities {
    claude: bool,
    thinking: Thinking,
    off: ThinkingOff,
    efforts: &'static [&'static str],
    sampling: Sampling,
    max_tokens: u64,
    system_turns: bool,
}

fn abilities(model: &str) -> Abilities {
    let model = model.to_ascii_lowercase();
    let Some(version) = claude_version(&model) else {
        return Abilities {
            claude: false,
            thinking: Thinking::Budget,
            off: ThinkingOff::Disabled,
            efforts: &[],
            sampling: Sampling::Free,
            max_tokens: OTHER_MAX_TOKENS,
            system_turns: false,
        };
    };
    let is = |family: &str| model.contains(family);
    let preview = is("mythos-preview");
    let adaptive = version >= (4, 6);
    let off = if !adaptive {
        ThinkingOff::Omit
    } else if (is("opus") || is("sonnet")) && version <= (5, 0) || is("haiku") && version == (5, 5)
    {
        ThinkingOff::Disabled
    } else if is("sonnet") && version == (5, 5) {
        ThinkingOff::BetweenTools
    } else {
        ThinkingOff::LowestEffort
    };
    Abilities {
        claude: true,
        thinking: if adaptive {
            Thinking::Adaptive
        } else if version >= (3, 7) {
            Thinking::Budget
        } else {
            Thinking::Unsupported
        },
        off,
        efforts: if preview || version == (4, 6) {
            &["low", "medium", "high", "max"]
        } else if adaptive {
            &EFFORTS
        } else if is("opus") && version == (4, 5) {
            &["low", "medium", "high"]
        } else {
            &[]
        },
        sampling: if version >= (4, 7) {
            Sampling::Rejected
        } else {
            Sampling::Limited
        },
        max_tokens: if version >= (4, 5) {
            CLAUDE_MAX_TOKENS
        } else {
            OTHER_MAX_TOKENS
        },
        system_turns: !preview
            && (version >= (5, 5)
                || is("opus") && version >= (4, 8)
                || (is("fable") || is("mythos")) && version >= (5, 0)),
    }
}

fn claude_version(model: &str) -> Option<(u32, u32)> {
    let (_, rest) = model.split_once("claude-")?;
    let numbers: Vec<u32> = rest
        .split(['-', '.', '@', ':', '_', '/'])
        .map(|piece| piece.parse().ok().filter(|_| piece.len() <= 2))
        .skip_while(Option::is_none)
        .map_while(|number| number)
        .take(2)
        .collect();
    Some(match numbers[..] {
        [] => (u32::MAX, 0),
        [major] => (major, 0),
        [major, minor, ..] => (major, minor),
    })
}

fn invalid(at: &str, problem: &str) -> Error {
    Error::new(400, "invalid_request", format!("{at}: {problem}"))
}

fn text_field(value: &Value, name: &str, at: &str) -> Result<String, Error> {
    value
        .get(name)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| invalid(&format!("{at}.{name}"), "must be a string"))
}

fn kind(value: &Value) -> &str {
    value.get("type").and_then(Value::as_str).unwrap_or("")
}

fn read_request(body: &Value) -> Result<Request, Error> {
    let fields = body
        .as_object()
        .ok_or_else(|| invalid("body", "must be a JSON object"))?;
    let mut request = Request::default();
    let mut named_model = false;
    let mut early_system = Vec::new();
    for (name, value) in fields {
        if value.is_null() {
            continue;
        }
        let number = || {
            value
                .as_f64()
                .ok_or_else(|| invalid(name, "must be a number"))
        };
        match name.as_str() {
            "model" => {
                request.model = value
                    .as_str()
                    .ok_or_else(|| invalid(name, "must be a string"))?
                    .into();
                named_model = true;
            }
            "system" => request.system = read_system(value, name)?,
            "messages" => {
                let list = value
                    .as_array()
                    .ok_or_else(|| invalid(name, "must be a list"))?;
                for (index, message) in list.iter().enumerate() {
                    let at = format!("messages.{index}");
                    let content = message.get("content").unwrap_or(&Value::Null);
                    let role = match message.get("role").and_then(Value::as_str) {
                        Some("user") => Role::User,
                        Some("assistant") => Role::Assistant,
                        Some("system") => {
                            let texts = read_system(content, &format!("{at}.content"))?;
                            if request.messages.is_empty() {
                                early_system.extend(texts);
                            } else if !texts.is_empty() {
                                request.messages.push(Message {
                                    role: Role::Developer,
                                    parts: texts.into_iter().map(Part::Text).collect(),
                                });
                            }
                            continue;
                        }
                        _ => {
                            return Err(invalid(
                                &format!("{at}.role"),
                                "must be user, assistant or system",
                            ));
                        }
                    };
                    let parts = read_content(content, &format!("{at}.content"))?;
                    if !parts.is_empty() {
                        request.messages.push(Message { role, parts });
                    }
                }
            }
            "tools" => read_tools(value, &mut request)?,
            "tool_choice" => {
                request.tool_choice = Some(match kind(value) {
                    "auto" => ToolChoice::Auto,
                    "any" => ToolChoice::Required,
                    "none" => ToolChoice::None,
                    "tool" => ToolChoice::Named(text_field(value, "name", name)?),
                    _ => {
                        return Err(invalid(
                            "tool_choice.type",
                            "must be auto, any, tool or none",
                        ));
                    }
                });
                request.parallel_tool_calls = value
                    .get("disable_parallel_tool_use")
                    .and_then(Value::as_bool)
                    .map(|disabled| !disabled);
            }
            "max_tokens" => {
                request.max_output_tokens = Some(
                    value
                        .as_u64()
                        .ok_or_else(|| invalid(name, "must be a whole number"))?,
                );
            }
            "temperature" => request.temperature = Some(number()?),
            "top_p" => request.top_p = Some(number()?),
            "top_k" => {
                request.top_k = Some(
                    value
                        .as_u64()
                        .ok_or_else(|| invalid(name, "must be a whole number"))?,
                );
            }
            "stop_sequences" => {
                request.stop = value
                    .as_array()
                    .and_then(|list| {
                        list.iter()
                            .map(|item| item.as_str().map(str::to_owned))
                            .collect()
                    })
                    .ok_or_else(|| invalid(name, "must be a list of strings"))?;
            }
            "stream" => {
                request.stream = value
                    .as_bool()
                    .ok_or_else(|| invalid(name, "must be true or false"))?;
            }
            "output_format" => request.output_schema = Some(read_output_format(value, name)?),
            "output_config" => {
                let mut rest = value
                    .as_object()
                    .cloned()
                    .ok_or_else(|| invalid(name, "must be an object"))?;
                if let Some(format) = rest.shift_remove("format").filter(|f| !f.is_null()) {
                    request.output_schema =
                        Some(read_output_format(&format, "output_config.format")?);
                }
                if !rest.is_empty() {
                    request.extra.insert(name.clone(), Value::Object(rest));
                }
            }
            "thread" if kind(value) != "create" => {
                return Err(Error::new(
                    400,
                    "thread_unsupported_request",
                    "thread: this model's provider does not keep conversations. Send the whole \
                     conversation, with system and tools, and no thread.",
                ));
            }
            "resumption" if value.get("token").is_some_and(|token| !token.is_null()) => {
                return Err(Error::new(
                    400,
                    "resumption_token_unusable",
                    "resumption.token: only Anthropic can continue from this token. Send the \
                     request again without it and without the unfinished turn.",
                ));
            }
            _ => {
                request.extra.insert(name.clone(), value.clone());
            }
        }
    }
    if !named_model {
        return Err(invalid("model", "is required"));
    }
    if !fields.contains_key("messages") {
        return Err(invalid("messages", "is required"));
    }
    request.system.extend(early_system);
    request.reasoning_effort = read_effort(&request.extra);
    request.reasoning_summary = request
        .extra
        .get("thinking")
        .and_then(|thinking| thinking.get("display"))
        .filter(|display| *display == "summarized")
        .map(|_| "auto".into());
    Ok(request)
}

fn read_effort(extra: &Map<String, Value>) -> Option<String> {
    let thinking = extra.get("thinking").unwrap_or(&Value::Null);
    if matches!(kind(thinking), "disabled" | "between_tools") {
        return Some("none".into());
    }
    if let Some(effort) = extra
        .get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(Value::as_str)
    {
        return Some(effort.into());
    }
    let budget = thinking.get("budget_tokens").and_then(Value::as_u64)?;
    Some(
        match budget {
            0..=4_096 => "low",
            4_097..=12_288 => "medium",
            _ => "high",
        }
        .into(),
    )
}

fn read_output_format(format: &Value, at: &str) -> Result<OutputSchema, Error> {
    let schema = format
        .get("schema")
        .filter(|schema| schema.is_object() && kind(format) == "json_schema")
        .ok_or_else(|| invalid(at, "must have type json_schema and a schema"))?;
    Ok(OutputSchema {
        name: "output".into(),
        schema: Some(schema.clone()),
        strict: allows_strict(schema),
    })
}

fn read_system(value: &Value, at: &str) -> Result<Vec<String>, Error> {
    match value {
        Value::String(text) => Ok(vec![text.clone()]),
        Value::Array(blocks) => blocks
            .iter()
            .enumerate()
            .map(|(index, block)| text_field(block, "text", &format!("{at}.{index}")))
            .collect(),
        Value::Null => Ok(Vec::new()),
        _ => Err(invalid(at, "must be a string or a list of text blocks")),
    }
}

fn read_tools(value: &Value, request: &mut Request) -> Result<(), Error> {
    let list = value
        .as_array()
        .ok_or_else(|| invalid("tools", "must be a list"))?;
    let mut native = Vec::new();
    for (index, tool) in list.iter().enumerate() {
        let at = format!("tools.{index}");
        if !matches!(kind(tool), "" | "custom") {
            native.push(tool.clone());
            continue;
        }
        let parameters = tool
            .get("input_schema")
            .filter(|schema| schema.is_object())
            .cloned()
            .ok_or_else(|| invalid(&format!("{at}.input_schema"), "must be a JSON schema"))?;
        request.tools.push(Tool {
            name: text_field(tool, "name", &at)?,
            description: tool
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned),
            strict: tool
                .get("strict")
                .and_then(Value::as_bool)
                .filter(|strict| !strict || allows_strict(&parameters)),
            parameters,
        });
    }
    if !native.is_empty() {
        request.extra.insert("tools".into(), Value::Array(native));
    }
    Ok(())
}

fn read_content(content: &Value, at: &str) -> Result<Vec<Part>, Error> {
    let blocks = match content {
        Value::String(text) => return Ok(vec![Part::Text(text.clone())]),
        Value::Array(blocks) => blocks,
        Value::Null => return Ok(Vec::new()),
        _ => return Err(invalid(at, "must be a string or a list of blocks")),
    };
    let mut parts = Vec::new();
    let mut call_signature = None;
    for (index, block) in blocks.iter().enumerate() {
        let at = format!("{at}.{index}");
        let optional = |name: &str| {
            block
                .get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        match kind(block) {
            "text" => parts.push(Part::Text(text_field(block, "text", &at)?)),
            "image" | "document" => parts.extend(read_source(block, &at)?),
            "thinking" => parts.push(Part::Reasoning {
                text: text_field(block, "thinking", &at)?,
                signature: optional("signature")
                    .map(|text| Signature::from_wire(Format::AnthropicMessages, &text)),
            }),
            "redacted_thinking" => {
                let data = text_field(block, "data", &at)?;
                let signature = Signature::from_wire(Format::AnthropicMessages, &data);
                if signature.origin == Format::AnthropicMessages {
                    parts.push(Part::Reasoning {
                        text: String::new(),
                        signature: Some(own(format!("{REDACTED_PREFIX}{}", signature.data))),
                    });
                } else {
                    call_signature = Some(signature);
                }
            }
            "tool_use" => parts.push(Part::ToolCall {
                id: text_field(block, "id", &at)?,
                name: text_field(block, "name", &at)?,
                arguments: block
                    .get("input")
                    .filter(|input| input.is_object())
                    .ok_or_else(|| invalid(&format!("{at}.input"), "must be an object"))?
                    .to_string(),
                signature: call_signature.take(),
            }),
            "tool_result" => parts.push(Part::ToolResult {
                id: text_field(block, "tool_use_id", &at)?,
                content: read_content(
                    block.get("content").unwrap_or(&Value::Null),
                    &format!("{at}.content"),
                )?,
                is_error: block.get("is_error").and_then(Value::as_bool) == Some(true)
                    || block.get("status").and_then(Value::as_str) == Some("failed"),
            }),
            "search_result" => {
                let mut lines: Vec<String> = ["title", "source"]
                    .into_iter()
                    .filter_map(optional)
                    .collect();
                lines.extend(read_system(
                    block.get("content").unwrap_or(&Value::Null),
                    &format!("{at}.content"),
                )?);
                parts.push(Part::Text(lines.join("\n")));
            }
            "compaction" => parts.extend(optional("content").map(Part::Text)),
            "server_tool_use" | "mcp_tool_use" | "tool_reference" | "fallback" => {}
            other if other.ends_with("_tool_result") => {}
            other => {
                return Err(invalid(
                    &format!("{at}.type"),
                    &format!("{other:?} content can only be sent to Anthropic"),
                ));
            }
        }
    }
    Ok(parts)
}

fn read_source(block: &Value, at: &str) -> Result<Vec<Part>, Error> {
    let at = format!("{at}.source");
    let source = block.get("source").unwrap_or(&Value::Null);
    let document = kind(block) == "document";
    let text = |name: &str| block.get(name).and_then(Value::as_str).map(str::to_owned);
    let name = text("title");
    let mut parts = Vec::new();
    if matches!(kind(source), "text" | "content") {
        parts.extend(name.clone().map(Part::Text));
    }
    parts.extend(text("context").map(Part::Text));
    match kind(source) {
        "base64" => parts.push(Part::Media {
            mime: text_field(source, "media_type", &at)?,
            data: text_field(source, "data", &at)?,
            name,
            detail: None,
        }),
        "url" => parts.push(Part::MediaUrl {
            mime: document.then(|| "application/pdf".into()),
            url: text_field(source, "url", &at)?,
            name,
            detail: None,
        }),
        "text" => parts.push(Part::Text(text_field(source, "data", &at)?)),
        "content" => parts.extend(read_content(
            source.get("content").unwrap_or(&Value::Null),
            &format!("{at}.content"),
        )?),
        "file" => {
            return Err(invalid(
                &at,
                "files uploaded to Anthropic can only be sent to Anthropic; send the content itself",
            ));
        }
        _ => return Err(invalid(&at, "must be base64, url, text, content or file")),
    }
    Ok(parts)
}

fn strip_foreign(body: &mut Value) {
    let claude = body
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(|model| abilities(model).claude);
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    messages.retain_mut(|message| {
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            return true;
        };
        let before = blocks.len();
        blocks.retain(|block| {
            let field = match kind(block) {
                "thinking" => "signature",
                "redacted_thinking" => "data",
                _ => return true,
            };
            match block.get(field).and_then(Value::as_str) {
                None | Some("") => !claude,
                Some(text) => {
                    let format = Format::AnthropicMessages;
                    Signature::from_wire(format, text).origin == format
                }
            }
        });
        !blocks.is_empty() || before == 0
    });
}

fn write_request(request: &Request) -> Result<Value, Error> {
    let abilities = abilities(&request.model);
    let max_tokens = request.max_output_tokens.unwrap_or(abilities.max_tokens);
    let mut system: Vec<String> = request.system.clone();
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("max_tokens".into(), json!(max_tokens));

    for name in NATIVE_FIELDS {
        if let Some(value) = request.extra.get(name) {
            body.insert(name.into(), value.clone());
        }
    }
    if let Some(metadata) = request.extra.get("metadata").and_then(Value::as_object)
        && metadata.keys().all(|key| key == "user_id")
    {
        body.insert("metadata".into(), json!(metadata));
    }
    if let Some(tier @ ("auto" | "standard_only")) =
        request.extra.get("service_tier").and_then(Value::as_str)
    {
        body.insert("service_tier".into(), json!(tier));
    }

    let mut output = match body.shift_remove("output_config") {
        Some(Value::Object(config)) => config,
        _ => Map::new(),
    };
    if let Some(wanted) = &request.output_schema {
        match &wanted.schema {
            None => system.push("Answer only with one JSON object, with no other text.".into()),
            Some(schema) if !is_open(schema) => {
                output.insert(
                    "format".into(),
                    json!({"type": "json_schema", "schema": enforceable(schema)}),
                );
            }
            Some(_) if wanted.strict => {
                return Err(invalid(
                    "output schema",
                    "Anthropic can only enforce a schema whose objects list all their properties",
                ));
            }
            Some(schema) => system.push(format!(
                "Answer only with JSON that matches this schema, with no other text:\n{schema}"
            )),
        }
    }
    let native_thinking = request
        .extra
        .get("thinking")
        .filter(|value| match kind(value) {
            "adaptive" | "disabled" | "between_tools" => true,
            "enabled" => value.get("budget_tokens").is_some(),
            _ => false,
        });
    let thinking = if native_thinking.is_some() || output.contains_key("effort") {
        native_thinking.cloned()
    } else {
        write_effort(request, &abilities, max_tokens, &mut output)?
    };
    let is_thinking = thinking
        .as_ref()
        .is_some_and(|value| matches!(kind(value), "adaptive" | "enabled"));
    if let Some(thinking) = thinking {
        body.insert("thinking".into(), thinking);
    }
    if !output.is_empty() {
        body.insert("output_config".into(), Value::Object(output));
    }
    write_sampling(request, abilities.sampling, is_thinking, &mut body);

    let messages = write_messages(&request.messages, &abilities, &mut system)?;
    system.retain(|text| !text.trim().is_empty());
    match &system[..] {
        [] => {}
        [text] => {
            body.insert("system".into(), json!(text));
        }
        texts => {
            let blocks: Vec<Value> = texts.iter().map(|text| text_block(text)).collect();
            body.insert("system".into(), json!(blocks));
        }
    }
    body.insert("messages".into(), messages);
    write_tools(request, &mut body);
    if !request.stop.is_empty() {
        body.insert("stop_sequences".into(), json!(request.stop));
    }
    if request.stream {
        body.insert("stream".into(), json!(true));
    }
    Ok(Value::Object(body))
}

fn write_effort(
    request: &Request,
    abilities: &Abilities,
    max_tokens: u64,
    output: &mut Map<String, Value>,
) -> Result<Option<Value>, Error> {
    let adaptive = json!({"type": "adaptive", "display": "summarized"});
    let wanted = match request.reasoning_effort.as_deref() {
        None | Some("" | "auto" | "default") => {
            let shown = request.reasoning_summary.is_some();
            return Ok((shown && abilities.thinking == Thinking::Adaptive).then_some(adaptive));
        }
        Some("none") => {
            return Ok(match abilities.off {
                ThinkingOff::Omit => None,
                ThinkingOff::Disabled => Some(json!({"type": "disabled"})),
                ThinkingOff::BetweenTools => Some(json!({"type": "between_tools"})),
                ThinkingOff::LowestEffort => {
                    output.insert("effort".into(), json!("low"));
                    None
                }
            });
        }
        Some("minimal") => "low",
        Some(effort) => effort,
    };
    let rank = EFFORTS
        .iter()
        .position(|effort| *effort == wanted)
        .ok_or_else(|| {
            invalid(
                "reasoning effort",
                &format!("{wanted:?} is not one of none, minimal, low, medium, high, xhigh or max"),
            )
        })?;
    if let Some(effort) = EFFORTS[..=rank]
        .iter()
        .rev()
        .find(|effort| abilities.efforts.contains(effort))
    {
        output.insert("effort".into(), json!(effort));
    }
    let forced = matches!(
        request.tool_choice,
        Some(ToolChoice::Required | ToolChoice::Named(_))
    );
    let budget = [2_048, 8_192, 16_384, 32_000, 32_000][rank].min(max_tokens / 2);
    Ok(match abilities.thinking {
        Thinking::Adaptive => Some(adaptive),
        Thinking::Budget if !forced && budget >= 1_024 => {
            Some(json!({"type": "enabled", "budget_tokens": budget}))
        }
        Thinking::Budget | Thinking::Unsupported => None,
    })
}

fn write_sampling(
    request: &Request,
    sampling: Sampling,
    is_thinking: bool,
    body: &mut Map<String, Value>,
) {
    let (temperature, top_p, top_k) = match sampling {
        Sampling::Rejected => return,
        Sampling::Free => (request.temperature, request.top_p, request.top_k),
        Sampling::Limited if is_thinking => (
            None,
            request.top_p.filter(|value| (0.95..=1.0).contains(value)),
            None,
        ),
        Sampling::Limited => (
            request.temperature.map(|value| value.clamp(0.0, 1.0)),
            request.top_p.filter(|_| request.temperature.is_none()),
            request.top_k,
        ),
    };
    if let Some(value) = temperature {
        body.insert("temperature".into(), json!(value));
    }
    if let Some(value) = top_p {
        body.insert("top_p".into(), json!(value));
    }
    if let Some(value) = top_k {
        body.insert("top_k".into(), json!(value));
    }
}

fn write_tools(request: &Request, body: &mut Map<String, Value>) {
    let mut tools: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            let strict = tool.strict == Some(true) && !is_open(&tool.parameters);
            let mut schema = if strict {
                enforceable(&tool.parameters)
            } else {
                tool.parameters.clone()
            };
            match &mut schema {
                Value::Object(fields) => {
                    fields.entry("type").or_insert_with(|| json!("object"));
                }
                other => *other = json!({"type": "object", "properties": {}}),
            }
            let mut out = Map::new();
            out.insert("name".into(), json!(tool.name));
            if let Some(description) = &tool.description {
                out.insert("description".into(), json!(description));
            }
            out.insert("input_schema".into(), schema);
            if strict {
                out.insert("strict".into(), json!(true));
            }
            Value::Object(out)
        })
        .collect();
    if let Some(native) = request.extra.get("tools").and_then(Value::as_array) {
        tools.extend(native.iter().filter(|tool| is_native_tool(tool)).cloned());
    }
    if tools.is_empty() {
        return;
    }
    body.insert("tools".into(), Value::Array(tools));
    let single = request.parallel_tool_calls == Some(false);
    let mut choice = match &request.tool_choice {
        None if single => json!({"type": "auto"}),
        None => return,
        Some(ToolChoice::Auto) => json!({"type": "auto"}),
        Some(ToolChoice::None) => json!({"type": "none"}),
        Some(ToolChoice::Required) => json!({"type": "any"}),
        Some(ToolChoice::Named(name)) => json!({"type": "tool", "name": name}),
    };
    if single && kind(&choice) != "none" {
        choice["disable_parallel_tool_use"] = json!(true);
    }
    body.insert("tool_choice".into(), choice);
}

fn is_native_tool(tool: &Value) -> bool {
    let name = kind(tool);
    name == "mcp_toolset"
        || name.rsplit_once('_').is_some_and(|(_, date)| {
            date.len() == 8 && date.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn is_open(schema: &Value) -> bool {
    let has = |names: &[&str]| names.iter().any(|name| schema.get(name).is_some());
    let extra = schema.get("additionalProperties");
    let listed = schema
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|fields| !fields.is_empty());
    let combined = has(&["$ref", "anyOf", "oneOf", "allOf", "enum", "const"]);
    let open = match extra {
        Some(Value::Bool(false)) => false,
        Some(_) => true,
        None if is_object_schema(schema) => !listed && !combined,
        None => !combined && !has(&["type"]),
    };
    open || sub_schemas(schema).into_iter().any(is_open)
}

fn enforceable(schema: &Value) -> Value {
    let Some(fields) = schema.as_object() else {
        return schema.clone();
    };
    let each = |value: &Value| match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(name, value)| (name.clone(), enforceable(value)))
                .collect(),
        ),
        Value::Array(list) => Value::Array(list.iter().map(enforceable).collect()),
        other => other.clone(),
    };
    let mut out = Map::new();
    let mut limits = Vec::new();
    for (name, value) in fields {
        match name.as_str() {
            "properties" | "$defs" | "definitions" | "anyOf" | "allOf" => {
                out.insert(name.clone(), each(value));
            }
            "oneOf" => {
                out.insert("anyOf".into(), each(value));
            }
            "items" => {
                out.insert(name.clone(), enforceable(value));
            }
            "additionalProperties" => {}
            "minItems" if value.as_u64().is_some_and(|count| count <= 1) => {
                out.insert(name.clone(), value.clone());
            }
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf"
            | "minItems" | "maxItems" | "uniqueItems" | "minProperties" | "maxProperties" => {
                limits.push(format!("{name}: {value}"));
            }
            _ => {
                out.insert(name.clone(), value.clone());
            }
        }
    }
    if is_object_schema(schema) {
        out.insert("additionalProperties".into(), json!(false));
    }
    if !limits.is_empty() {
        let limits = limits.join(", ");
        let description = match out.get("description").and_then(Value::as_str) {
            Some(text) => format!("{text} ({limits})"),
            None => limits,
        };
        out.insert("description".into(), json!(description));
    }
    Value::Object(out)
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

#[derive(Default)]
struct Turns {
    turns: Vec<(Role, Vec<Value>)>,
    instructions: Vec<String>,
    system: Vec<String>,
    system_turns: bool,
}

impl Turns {
    fn push(&mut self, role: Role, block: Value) {
        if role == Role::Assistant {
            let calling = matches!(self.turns.last(), Some((Role::Assistant, blocks))
                if blocks.iter().any(|block| kind(block) == "tool_use"));
            if !calling {
                self.place_instructions();
            }
        }
        match self.turns.last_mut() {
            Some((last, blocks)) if *last == role => blocks.push(block),
            _ => self.turns.push((role, vec![block])),
        }
    }

    fn place_instructions(&mut self) {
        let instructions = std::mem::take(&mut self.instructions);
        if instructions.is_empty() {
            return;
        }
        let after_user = matches!(self.turns.last(), Some((Role::User, _)));
        if self.turns.is_empty() || after_user && !self.system_turns {
            self.system.extend(instructions);
            return;
        }
        let role = if after_user {
            Role::Developer
        } else {
            Role::User
        };
        let blocks = instructions.iter().map(|text| text_block(text)).collect();
        self.turns.push((role, blocks));
    }
}

fn join_text(parts: &[Part], all: bool) -> Vec<Cow<'_, Part>> {
    let mut out: Vec<Cow<'_, Part>> = Vec::new();
    let mut blank = String::new();
    for part in parts {
        let Part::Text(text) = part else {
            blank.clear();
            out.push(Cow::Borrowed(part));
            continue;
        };
        let is_blank = text.trim().is_empty();
        match out.last_mut() {
            Some(last) if (all || is_blank) && matches!(**last, Part::Text(_)) => {
                if let Part::Text(whole) = last.to_mut() {
                    whole.push_str(text);
                }
            }
            _ if is_blank => blank.push_str(text),
            _ if blank.is_empty() => out.push(Cow::Borrowed(part)),
            _ => out.push(Cow::Owned(Part::Text(std::mem::take(&mut blank) + text))),
        }
    }
    out
}

fn write_messages(
    messages: &[Message],
    abilities: &Abilities,
    system: &mut Vec<String>,
) -> Result<Value, Error> {
    let mut placed = Turns {
        system_turns: abilities.system_turns,
        ..Turns::default()
    };
    for message in messages {
        for part in &join_text(&message.parts, message.role == Role::Assistant) {
            let role = match &**part {
                Part::ToolCall { .. } | Part::Reasoning { .. } => Role::Assistant,
                Part::ToolResult { .. } | Part::Media { .. } | Part::MediaUrl { .. } => Role::User,
                Part::Text(text) if message.role == Role::Developer => {
                    placed.instructions.push(text.clone());
                    continue;
                }
                Part::Text(_) => message.role,
            };
            if let Some(block) = write_part(part, abilities.claude)? {
                placed.push(role, block);
            }
        }
    }
    placed.place_instructions();
    system.append(&mut placed.system);
    let mut turns = placed.turns;
    match turns.first() {
        None => return Err(invalid("messages", "at least one message needs content")),
        Some((Role::Assistant, _)) => turns.insert(0, (Role::User, vec![text_block("Begin.")])),
        Some(_) => {}
    }
    if let Some((Role::Assistant, blocks)) = turns.last_mut()
        && let Some(Value::String(text)) = blocks.last_mut().and_then(|last| last.get_mut("text"))
    {
        text.truncate(text.trim_end().len());
    }
    Ok(turns
        .into_iter()
        .map(|(role, mut blocks)| match role {
            Role::User => {
                blocks.sort_by_key(|block| kind(block) != "tool_result");
                json!({"role": "user", "content": blocks})
            }
            Role::Assistant => json!({"role": "assistant", "content": blocks}),
            Role::Developer => json!({"role": "system", "content": blocks}),
        })
        .collect())
}

fn write_part(part: &Part, claude: bool) -> Result<Option<Value>, Error> {
    Ok(match part {
        Part::Text(text) => Some(text_block(text)),
        Part::Media {
            mime, data, name, ..
        } => Some(titled(media_block(mime, data)?, name.as_deref())),
        Part::MediaUrl {
            mime, url, name, ..
        } => Some(titled(
            media_url_block(mime.as_deref(), url)?,
            name.as_deref(),
        )),
        Part::Reasoning { text, signature } => match signature
            .as_ref()
            .and_then(|signature| signature.for_provider(Format::AnthropicMessages))
        {
            Some(signature) => Some(redacted_block(signature).unwrap_or_else(
                || json!({"type": "thinking", "thinking": text, "signature": signature}),
            )),
            None if claude || text.is_empty() => None,
            None => Some(json!({"type": "thinking", "thinking": text, "signature": ""})),
        },
        Part::ToolCall {
            id,
            name,
            arguments,
            ..
        } => Some(json!({
            "type": "tool_use",
            "id": clean_id(id),
            "name": name,
            "input": arguments_object(arguments),
        })),
        Part::ToolResult {
            id,
            content,
            is_error,
        } => {
            let mut blocks = Vec::new();
            for part in &join_text(content, false) {
                blocks.extend(write_part(part, claude)?);
            }
            if blocks.is_empty() && *is_error {
                blocks.push(text_block("The tool failed."));
            }
            let mut out = json!({"type": "tool_result", "tool_use_id": clean_id(id)});
            match &blocks[..] {
                [] => {}
                [only] if kind(only) == "text" => out["content"] = only["text"].clone(),
                _ => out["content"] = Value::Array(blocks),
            }
            if *is_error {
                out["is_error"] = json!(true);
            }
            Some(out)
        }
    })
}

fn clean_id(id: &str) -> String {
    id.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | '-' => c,
            _ => '_',
        })
        .collect()
}

fn arguments_object(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str(arguments) {
        Ok(value @ Value::Object(_)) => value,
        _ => json!({"INVALID_JSON": arguments}),
    }
}

fn media_block(mime: &str, data: &str) -> Result<Value, Error> {
    let mime = mime.split(';').next().unwrap_or("").trim();
    let mime = match mime.to_ascii_lowercase() {
        jpeg if jpeg == "image/jpg" => "image/jpeg".to_owned(),
        other => other,
    };
    let block = match mime.as_str() {
        "image/jpeg" | "image/png" | "image/gif" | "image/webp" => "image",
        "application/pdf" => "document",
        "application/json" | "application/xml" | "application/yaml" => "text",
        text if text.starts_with("text/") => "text",
        _ => return Err(unsupported_media(&mime)),
    };
    if block == "text" {
        let text = decode_base64(data)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .ok_or_else(|| invalid("messages", "a text file is not base64-encoded UTF-8"))?;
        return Ok(json!({
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": text},
        }));
    }
    let data: String = data.split_whitespace().collect();
    Ok(json!({
        "type": block,
        "source": {"type": "base64", "media_type": mime, "data": data},
    }))
}

fn media_url_block(mime: Option<&str>, url: &str) -> Result<Value, Error> {
    if let Some(inline) = url.strip_prefix("data:") {
        let (mime, data) = inline
            .split_once(',')
            .and_then(|(header, data)| Some((header.strip_suffix(";base64")?, data)))
            .ok_or_else(|| invalid("messages", "a data URL must be base64-encoded"))?;
        return media_block(mime, data);
    }
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err(invalid(
            "messages",
            "Anthropic can only load files from http and https addresses",
        ));
    }
    let path = url.split(['?', '#']).next().unwrap_or("");
    let block = match mime {
        Some("application/pdf") => "document",
        Some(mime) if mime.starts_with("image/") => "image",
        Some(mime) => return Err(unsupported_media(mime)),
        None if path.to_ascii_lowercase().ends_with(".pdf") => "document",
        None => "image",
    };
    Ok(json!({"type": block, "source": {"type": "url", "url": url}}))
}

fn titled(mut block: Value, name: Option<&str>) -> Value {
    let title: String = name.unwrap_or("").trim().chars().take(500).collect();
    if kind(&block) == "document" && !title.is_empty() {
        block["title"] = json!(title);
    }
    block
}

fn unsupported_media(mime: &str) -> Error {
    invalid(
        "messages",
        &format!(
            "Anthropic does not accept {mime} here. Send JPEG, PNG, GIF, WebP, PDF or inline text"
        ),
    )
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut buffer, mut bits) = (0u32, 0u32);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        buffer = ((buffer << 6) | u32::from(value)) & 0xffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

#[derive(Clone, Copy, Default)]
struct Counts {
    uncached: u64,
    cache_read: u64,
    cache_write: u64,
    output: u64,
    reasoning: u64,
}

fn read_usage(counts: &mut Option<Counts>, usage: Option<&Value>) {
    let Some(usage) = usage.filter(|usage| usage.is_object()) else {
        return;
    };
    let counts = counts.get_or_insert_default();
    for (path, slot) in [
        ("/input_tokens", &mut counts.uncached),
        ("/cache_read_input_tokens", &mut counts.cache_read),
        ("/cache_creation_input_tokens", &mut counts.cache_write),
        ("/output_tokens", &mut counts.output),
        (
            "/output_tokens_details/thinking_tokens",
            &mut counts.reasoning,
        ),
    ] {
        if let Some(value) = usage.pointer(path).and_then(Value::as_u64) {
            *slot = value;
        }
    }
}

fn total_usage(counts: Counts) -> Usage {
    Usage {
        input: counts
            .uncached
            .saturating_add(counts.cache_read)
            .saturating_add(counts.cache_write),
        cache_read: counts.cache_read,
        cache_write: counts.cache_write,
        output: counts.output,
        reasoning: counts.reasoning,
    }
}

fn write_usage(usage: Option<Usage>) -> Value {
    let usage = usage.unwrap_or_default();
    let mut out = json!({
        "input_tokens": usage
            .input
            .saturating_sub(usage.cache_read)
            .saturating_sub(usage.cache_write),
        "cache_creation_input_tokens": usage.cache_write,
        "cache_read_input_tokens": usage.cache_read,
        "output_tokens": usage.output,
    });
    if usage.reasoning > 0 {
        out["output_tokens_details"] = json!({"thinking_tokens": usage.reasoning});
    }
    out
}

fn read_stop(reason: Option<&str>, called: bool) -> Result<StopReason, Error> {
    Ok(match reason {
        Some("end_turn" | "pause_turn") => StopReason::End,
        Some("stop_sequence") => StopReason::StopSequence,
        Some("max_tokens" | "model_context_window_exceeded") => StopReason::Length,
        Some("tool_use") => StopReason::ToolCalls,
        Some("refusal") => StopReason::ContentFilter,
        Some("schema_enforcement_failed") => {
            return Err(Error::new(
                502,
                "schema_enforcement_failed",
                "The model's answer did not match the required schema. Try again.",
            ));
        }
        _ if called => StopReason::ToolCalls,
        _ => StopReason::End,
    })
}

fn write_stop(reason: StopReason, called: bool) -> &'static str {
    match reason {
        StopReason::End if called => "tool_use",
        StopReason::End => "end_turn",
        StopReason::StopSequence => "stop_sequence",
        StopReason::Length => "max_tokens",
        StopReason::ToolCalls => "tool_use",
        StopReason::ContentFilter => "refusal",
    }
}

fn read_response(body: &Value) -> Result<Vec<Event>, Error> {
    if kind(body) == "error" {
        return Err(error_from(None, body));
    }
    let blocks = body
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::new(
                502,
                "invalid_response",
                "The provider's answer is not an Anthropic message.",
            )
        })?;
    let mut reader = Reader::default();
    let mut events = reader.start(body);
    for (index, block) in blocks.iter().enumerate() {
        let index = index as u64;
        events.extend(reader.open(index, block));
        events.extend(reader.close(index));
    }
    read_usage(&mut reader.counts, body.get("usage"));
    reader.read_stop_fields(body);
    events.push(reader.finish()?);
    Ok(events)
}

enum Block {
    Thinking { signature: String },
    Call { index: usize, input: Option<Value> },
}

#[derive(Default)]
struct Reader {
    started: bool,
    done: bool,
    counts: Option<Counts>,
    stop: Option<String>,
    stop_sequence: Option<String>,
    detail: Option<String>,
    blocks: BTreeMap<u64, Block>,
    calls: usize,
}

fn own(data: String) -> Signature {
    Signature {
        origin: Format::AnthropicMessages,
        data,
    }
}

impl Reader {
    fn start(&mut self, message: &Value) -> Vec<Event> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let text = |name: &str| {
            message
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        vec![Event::Start {
            id: text("id"),
            model: text("model"),
        }]
    }

    fn open(&mut self, at: u64, block: &Value) -> Vec<Event> {
        let text = |name: &str| {
            block
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let mut events = Vec::new();
        match kind(block) {
            "text" => events.push(Event::Text(text("text"))),
            "thinking" => {
                events.push(Event::Reasoning(text("thinking")));
                self.blocks.insert(
                    at,
                    Block::Thinking {
                        signature: text("signature"),
                    },
                );
            }
            "redacted_thinking" => events.push(Event::ReasoningSignature(own(format!(
                "{REDACTED_PREFIX}{}",
                text("data")
            )))),
            "tool_use" => {
                let index = self.calls;
                self.calls += 1;
                self.blocks.insert(
                    at,
                    Block::Call {
                        index,
                        input: Some(block.get("input").cloned().unwrap_or_else(|| json!({}))),
                    },
                );
                events.push(Event::ToolCallStart {
                    index,
                    id: text("id"),
                    name: text("name"),
                    signature: None,
                });
            }
            _ => {}
        }
        events.retain(
            |event| !matches!(event, Event::Text(text) | Event::Reasoning(text) if text.is_empty()),
        );
        events
    }

    fn delta(&mut self, at: u64, delta: &Value) -> Option<Event> {
        let text = |name: &str| {
            delta
                .get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        match kind(delta) {
            "text_delta" => text("text").map(Event::Text),
            "thinking_delta" => text("thinking").map(Event::Reasoning),
            "signature_delta" => {
                let block = self.blocks.entry(at).or_insert_with(|| Block::Thinking {
                    signature: String::new(),
                });
                if let (Block::Thinking { signature }, Some(more)) = (block, text("signature")) {
                    signature.push_str(&more);
                }
                None
            }
            "input_json_delta" => {
                let delta = text("partial_json")?;
                let Some(Block::Call { index, input }) = self.blocks.get_mut(&at) else {
                    return None;
                };
                *input = None;
                Some(Event::ToolCallArguments {
                    index: *index,
                    delta,
                })
            }
            _ => None,
        }
    }

    fn close(&mut self, at: u64) -> Option<Event> {
        match self.blocks.remove(&at)? {
            Block::Thinking { signature } if signature.is_empty() => None,
            Block::Thinking { signature } => Some(Event::ReasoningSignature(own(signature))),
            Block::Call { index, input } => input.map(|input| Event::ToolCallArguments {
                index,
                delta: input.to_string(),
            }),
        }
    }

    fn read_stop_fields(&mut self, message: &Value) {
        let text = |path: &str| {
            message
                .pointer(path)
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        if let Some(reason) = text("/stop_reason") {
            self.stop = Some(reason);
            self.stop_sequence = text("/stop_sequence");
            self.detail = text("/stop_details/explanation").or(text("/stop_details/category"));
        }
    }

    fn finish(&mut self) -> Result<Event, Error> {
        Ok(Event::Finish {
            reason: read_stop(self.stop.as_deref(), self.calls > 0)?,
            stop_sequence: self.stop_sequence.take(),
            detail: self.detail.take(),
            usage: self.counts.map(total_usage),
        })
    }

    fn fail(&mut self, error: Error) -> Vec<Event> {
        self.done = true;
        vec![Event::Error(error)]
    }
}

impl StreamReader for Reader {
    fn read(&mut self, sse: &Sse) -> Vec<Event> {
        let data = sse.data.trim();
        if self.done || data.is_empty() || data == "[DONE]" {
            return Vec::new();
        }
        let Ok(data) = serde_json::from_str::<Value>(data) else {
            return self.fail(Error::new(
                502,
                "invalid_response",
                "The provider sent a stream event that is not JSON.",
            ));
        };
        let name = match kind(&data) {
            "" => sse.event.as_deref().unwrap_or(""),
            name => name,
        };
        let at = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        match name {
            "message_start" => {
                let message = data.get("message").unwrap_or(&Value::Null);
                read_usage(&mut self.counts, message.get("usage"));
                self.start(message)
            }
            "content_block_start" => {
                let mut events = self.start(&Value::Null);
                events.extend(self.open(at, data.get("content_block").unwrap_or(&Value::Null)));
                events
            }
            "content_block_delta" => {
                let mut events = self.start(&Value::Null);
                events.extend(self.delta(at, data.get("delta").unwrap_or(&Value::Null)));
                events
            }
            "content_block_stop" => self.close(at).into_iter().collect(),
            "message_delta" => {
                read_usage(&mut self.counts, data.get("usage"));
                if let Some(delta) = data.get("delta") {
                    self.read_stop_fields(delta);
                }
                Vec::new()
            }
            "message_stop" => {
                let mut events = self.start(&Value::Null);
                let open: Vec<u64> = self.blocks.keys().copied().collect();
                for at in open {
                    events.extend(self.close(at));
                }
                events.push(self.finish().unwrap_or_else(Event::Error));
                self.done = true;
                events
            }
            "error" => self.fail(error_from(None, &data)),
            _ => Vec::new(),
        }
    }

    fn end(&mut self) -> Vec<Event> {
        if self.done {
            return Vec::new();
        }
        self.fail(Error::new(
            502,
            "stream_closed",
            "The provider closed the connection before the answer was complete.",
        ))
    }
}

fn message(id: &str, model: &str, content: Vec<Value>) -> Value {
    json!({
        "id": if id.is_empty() { "msg_unknown" } else { id },
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": null,
        "stop_sequence": null,
        "usage": write_usage(None),
    })
}

fn refusal(detail: Option<&str>) -> Value {
    json!({"type": "refusal", "category": null, "explanation": detail})
}

fn thinking_block(signature: &str) -> Value {
    json!({"type": "thinking", "thinking": "", "signature": signature})
}

fn redacted_block(signature: &str) -> Option<Value> {
    signature
        .strip_prefix(REDACTED_PREFIX)
        .map(|data| json!({"type": "redacted_thinking", "data": data}))
}

fn call_signature_block(signature: &Signature) -> Option<Value> {
    (signature.origin != Format::AnthropicMessages).then(|| {
        json!({
            "type": "redacted_thinking",
            "data": signature.to_wire(Format::AnthropicMessages),
        })
    })
}

fn write_response(request: &Request, events: &[Event]) -> Value {
    let mut out = message("", &request.model, Vec::new());
    let mut blocks: Vec<Value> = Vec::new();
    let mut held: Vec<Value> = Vec::new();
    let mut calls: BTreeMap<usize, (usize, String)> = BTreeMap::new();
    let mut thinking_open = false;
    let append = |blocks: &mut Vec<Value>, name: &str, text: &str| {
        if let Some(Value::String(whole)) = blocks.last_mut().and_then(|last| last.get_mut(name)) {
            whole.push_str(text);
        }
    };
    for event in events {
        match event {
            Event::Start { id, model } => {
                let model = if model.is_empty() {
                    &request.model
                } else {
                    model
                };
                out = message(id, model, Vec::new());
            }
            Event::Text(text) if !text.is_empty() => {
                if blocks.last().map(kind) != Some("text") {
                    blocks.append(&mut held);
                    blocks.push(text_block(""));
                }
                append(&mut blocks, "text", text);
                thinking_open = false;
            }
            Event::Reasoning(text) if !text.is_empty() => {
                if !thinking_open || blocks.last().map(kind) != Some("thinking") {
                    blocks.append(&mut held);
                    blocks.push(thinking_block(""));
                }
                append(&mut blocks, "thinking", text);
                thinking_open = true;
            }
            Event::Text(_) | Event::Reasoning(_) => {}
            Event::ReasoningSignature(signature) => {
                let is_foreign = signature.origin != Format::AnthropicMessages;
                let signature = signature.to_wire(Format::AnthropicMessages);
                let last = blocks.last().map(kind);
                if let Some(block) = redacted_block(&signature) {
                    blocks.push(block);
                } else if thinking_open && last == Some("thinking") {
                    append(&mut blocks, "signature", &signature);
                } else if is_foreign && matches!(last, Some("text" | "tool_use")) {
                    held.push(thinking_block(&signature));
                } else {
                    blocks.push(thinking_block(&signature));
                }
                thinking_open = false;
            }
            Event::ToolCallStart {
                index,
                id,
                name,
                signature,
            } => {
                blocks.append(&mut held);
                blocks.extend(signature.as_ref().and_then(call_signature_block));
                calls.insert(*index, (blocks.len(), String::new()));
                blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": {}}));
            }
            Event::ToolCallArguments { index, delta } => {
                if let Some((_, arguments)) = calls.get_mut(index) {
                    arguments.push_str(delta);
                }
            }
            Event::Media { .. } => {}
            Event::Finish {
                reason,
                stop_sequence,
                detail,
                usage,
            } => {
                out["stop_reason"] = json!(write_stop(*reason, !calls.is_empty()));
                out["stop_sequence"] = json!(stop_sequence);
                if *reason == StopReason::ContentFilter {
                    out["stop_details"] = refusal(detail.as_deref());
                }
                out["usage"] = write_usage(*usage);
            }
            Event::Error(error) => return AnthropicMessages.write_error(error),
        }
    }
    for (at, arguments) in calls.into_values() {
        blocks[at]["input"] = arguments_object(&arguments);
    }
    let before_last = blocks.len().saturating_sub(1);
    blocks.splice(before_last..before_last, held);
    out["content"] = Value::Array(blocks);
    out
}

struct PendingCall {
    index: usize,
    id: String,
    name: String,
    signature: Option<Value>,
    arguments: String,
}

#[derive(PartialEq, Eq)]
enum Open {
    Text,
    Thinking,
    Call { index: usize, arguments: String },
}

#[derive(Default)]
struct Writer {
    model: String,
    started: bool,
    done: bool,
    called: bool,
    next: usize,
    open: Option<Open>,
    pending: VecDeque<PendingCall>,
    held: Vec<String>,
    out: Vec<Sse>,
}

impl Writer {
    fn send(&mut self, data: Value) {
        self.out.push(Sse {
            event: Some(kind(&data).to_owned()),
            data: data.to_string(),
        });
    }

    fn start(&mut self, id: &str, model: &str) {
        if self.started {
            return;
        }
        self.started = true;
        let model = if model.is_empty() {
            self.model.clone()
        } else {
            model.to_owned()
        };
        self.send(json!({"type": "message_start", "message": message(id, &model, Vec::new())}));
    }

    fn close(&mut self) {
        if self.open.take().is_some() {
            self.send(json!({"type": "content_block_stop", "index": self.next}));
            self.next += 1;
        }
    }

    fn begin(&mut self, open: Open, block: Value) {
        self.close();
        self.send(json!({
            "type": "content_block_start",
            "index": self.next,
            "content_block": block,
        }));
        self.open = Some(open);
    }

    fn delta(&mut self, delta: Value) {
        self.send(json!({"type": "content_block_delta", "index": self.next, "delta": delta}));
    }

    fn arguments(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(Open::Call { arguments, .. }) = &mut self.open {
            arguments.push_str(text);
        }
        self.delta(json!({"type": "input_json_delta", "partial_json": text}));
    }

    fn begin_call(&mut self, call: PendingCall) {
        if let Some(signature) = call.signature {
            self.begin(Open::Thinking, signature);
        }
        self.begin(
            Open::Call {
                index: call.index,
                arguments: String::new(),
            },
            json!({"type": "tool_use", "id": call.id, "name": call.name, "input": {}}),
        );
        self.arguments(&call.arguments);
    }

    fn advance(&mut self) {
        while !self.pending.is_empty() {
            if let Some(Open::Call { arguments, .. }) = &self.open
                && serde_json::from_str::<IgnoredAny>(arguments).is_err()
            {
                return;
            }
            if let Some(call) = self.pending.pop_front() {
                self.begin_call(call);
            }
        }
    }

    fn settle(&mut self) {
        while let Some(call) = self.pending.pop_front() {
            self.begin_call(call);
        }
        self.close();
    }

    fn begin_thinking(&mut self) {
        if self.open != Some(Open::Thinking) {
            self.settle();
            self.begin(Open::Thinking, thinking_block(""));
        }
    }

    fn release(&mut self) {
        for signature in std::mem::take(&mut self.held) {
            self.begin_thinking();
            self.delta(json!({"type": "signature_delta", "signature": signature}));
            self.close();
        }
    }
}

impl StreamWriter for Writer {
    fn write(&mut self, event: &Event) -> Vec<Sse> {
        if self.done {
            return Vec::new();
        }
        if !matches!(event, Event::Start { .. } | Event::Error(_)) {
            self.start("", "");
        }
        match event {
            Event::Start { id, model } => self.start(id, model),
            Event::Text(text) if !text.is_empty() => {
                if self.open != Some(Open::Text) {
                    self.release();
                    self.settle();
                    self.begin(Open::Text, text_block(""));
                }
                self.delta(json!({"type": "text_delta", "text": text}));
            }
            Event::Reasoning(text) if !text.is_empty() => {
                self.release();
                self.begin_thinking();
                self.delta(json!({"type": "thinking_delta", "thinking": text}));
            }
            Event::Text(_) | Event::Reasoning(_) => {}
            Event::ReasoningSignature(signature) => {
                let is_foreign = signature.origin != Format::AnthropicMessages;
                let signature = signature.to_wire(Format::AnthropicMessages);
                if let Some(block) = redacted_block(&signature) {
                    self.settle();
                    self.begin(Open::Thinking, block);
                } else if is_foreign && matches!(self.open, Some(Open::Text | Open::Call { .. })) {
                    self.held.push(signature);
                    return Vec::new();
                } else {
                    self.begin_thinking();
                    self.delta(json!({"type": "signature_delta", "signature": signature}));
                }
                self.close();
            }
            Event::ToolCallStart {
                index,
                id,
                name,
                signature,
            } => {
                self.release();
                self.called = true;
                self.pending.push_back(PendingCall {
                    index: *index,
                    id: id.clone(),
                    name: name.clone(),
                    signature: signature.as_ref().and_then(call_signature_block),
                    arguments: String::new(),
                });
                self.advance();
            }
            Event::ToolCallArguments { index, delta } => {
                if matches!(&self.open, Some(Open::Call { index: open, .. }) if open == index) {
                    self.arguments(delta);
                    self.advance();
                } else if let Some(call) = self.pending.iter_mut().find(|call| call.index == *index)
                {
                    call.arguments.push_str(delta);
                }
            }
            Event::Media { .. } => {}
            Event::Finish {
                reason,
                stop_sequence,
                detail,
                usage,
            } => {
                self.settle();
                let mut delta = json!({
                    "stop_reason": write_stop(*reason, self.called),
                    "stop_sequence": stop_sequence,
                });
                if *reason == StopReason::ContentFilter {
                    delta["stop_details"] = refusal(detail.as_deref());
                }
                self.send(json!({
                    "type": "message_delta",
                    "delta": delta,
                    "usage": write_usage(*usage),
                }));
                self.send(json!({"type": "message_stop"}));
                self.done = true;
            }
            Event::Error(error) => {
                self.send(AnthropicMessages.write_error(error));
                self.done = true;
            }
        }
        std::mem::take(&mut self.out)
    }
}

fn error_type(status: u16) -> &'static str {
    match ERROR_KINDS.iter().find(|(code, ..)| *code == status) {
        Some((_, name, _)) => name,
        None => match status {
            408 => "timeout_error",
            503 => "overloaded_error",
            400..=499 => "invalid_request_error",
            _ => "api_error",
        },
    }
}

fn read_error(status: u16, body: &[u8]) -> Error {
    match serde_json::from_slice::<Value>(body) {
        Ok(body) if body.is_object() => error_from(Some(status), &body),
        _ => {
            let text = String::from_utf8_lossy(body);
            let text = text.trim();
            let message = if text.is_empty() || text.starts_with('<') {
                Value::Null
            } else {
                json!(text.chars().take(500).collect::<String>())
            };
            error_from(Some(status), &json!({"error": {"message": message}}))
        }
    }
}

fn error_from(status: Option<u16>, body: &Value) -> Error {
    let error = body.get("error").unwrap_or(&Value::Null);
    let known = |wanted: &str| ERROR_KINDS.iter().find(|(_, name, _)| *name == wanted);
    let status = status
        .filter(|status| *status >= 400)
        .or_else(|| known(kind(error)).map(|(status, ..)| *status))
        .unwrap_or(502);
    let code = error
        .pointer("/details/error_code")
        .and_then(Value::as_str)
        .or_else(|| {
            known(kind(error))
                .or_else(|| known(error_type(status)))
                .map(|(.., code)| *code)
        })
        .unwrap_or("provider_error");
    let message = [
        error.get("message"),
        Some(error),
        body.get("message"),
        body.get("detail"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .find(|text| !text.trim().is_empty())
    .map_or_else(
        || format!("The provider failed with status {status} and gave no reason."),
        str::to_owned,
    );
    Error::new(status, code, message)
}
