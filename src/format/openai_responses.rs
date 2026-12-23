//! The OpenAI Responses API.

use super::{Codec, Sse, StreamReader, StreamWriter, allows_strict, has_mark};
use crate::config::Format;
use crate::error::Error;
use crate::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Map, Value, json};
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;
use std::mem::discriminant;
use std::time::{SystemTime, UNIX_EPOCH};

const FORMAT: Format = Format::OpenaiResponses;

const CALL: &str = "call:";

const UNSTORED: &str = "rs_soup";

const UNSTORED_IMAGE: &str = "ig_soup";

const CONVERTED_FIELDS: &[&str] = &[
    "model",
    "instructions",
    "input",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_output_tokens",
    "temperature",
    "top_p",
    "stream",
];

const PERMANENT_FAILURES: &[&str] = &[
    "invalid_prompt",
    "context_length_exceeded",
    "data_residency_mismatch",
    "bio_policy",
    "misalignment_policy_violation",
    "invalid_image",
    "invalid_image_format",
    "invalid_base64_image",
    "invalid_image_url",
    "image_too_large",
    "image_too_small",
    "image_parse_error",
    "image_content_policy_violation",
    "invalid_image_mode",
    "image_file_too_large",
    "unsupported_image_media_type",
    "empty_image_file",
    "failed_to_download_image",
    "image_file_not_found",
];

const EXHAUSTED: &[&str] = &["insufficient_quota", "credit_balance_exhausted"];

const FILE_TYPES: &[(&str, &str)] = &[
    ("pdf", "application/pdf"),
    ("txt", "text/plain"),
    ("md", "text/markdown"),
    ("csv", "text/csv"),
    ("html", "text/html"),
    ("json", "application/json"),
    (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    (
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    (
        "pptx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ),
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
];

/// Reads and writes the OpenAI Responses API.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenaiResponses;

impl Codec for OpenaiResponses {
    fn format(&self) -> Format {
        FORMAT
    }

    fn path(&self, _request: &Request) -> String {
        "/responses".into()
    }

    fn read_request(&self, body: &Value) -> Result<Request, Error> {
        let Some(fields) = body.as_object() else {
            return Err(bad("The request body must be a JSON object."));
        };
        refuse_unsupported(body)?;
        let mut request = Request {
            model: required_text(body, "", "model")?.into(),
            parallel_tool_calls: read_bool(body, "", "parallel_tool_calls")?,
            max_output_tokens: read_count(body, "max_output_tokens")?,
            temperature: read_number(body, "temperature")?,
            top_p: read_number(body, "top_p")?,
            stream: read_bool(body, "", "stream")?.unwrap_or(false),
            ..Request::default()
        };
        if let Some(text) = read_text(body, "", "instructions")?.filter(|t| !t.is_empty()) {
            request.system.push(text.into());
        }
        match field(body, "input") {
            Some(Value::String(text)) => request.messages.push(Message {
                role: Role::User,
                parts: vec![Part::Text(text.clone())],
            }),
            Some(Value::Array(items)) => read_items(items, &mut request)?,
            Some(_) => return Err(bad("input: must be a string or a list of items.")),
            None => return Err(bad("input: is required.")),
        }
        read_tools(body, &mut request)?;
        if let Some(reasoning) = read_object(body, "reasoning")? {
            request.reasoning_effort = read_text(reasoning, "reasoning", "effort")?.map(Into::into);
            let summary = match read_text(reasoning, "reasoning", "summary")? {
                None => read_text(reasoning, "reasoning", "generate_summary")?,
                summary => summary,
            };
            request.reasoning_summary = summary.map(Into::into);
            let converted = ["effort", "summary", "generate_summary"];
            keep_rest(&mut request.extra, "reasoning", reasoning, &converted);
        }
        if let Some(text) = read_object(body, "text")? {
            request.output_schema = read_output_schema(text)?;
            keep_rest(&mut request.extra, "text", text, &["format"]);
        }
        for (name, value) in fields {
            let converted = CONVERTED_FIELDS.contains(&name.as_str());
            if !converted && name != "reasoning" && name != "text" && !value.is_null() {
                request.extra.insert(name.clone(), value.clone());
            }
        }
        Ok(request)
    }

    fn write_request(&self, request: &Request) -> Result<Value, Error> {
        if !request.stop.is_empty() {
            return Err(bad(
                "Stop sequences are not available for this model: the OpenAI Responses API has none.",
            ));
        }
        let mut input = Vec::new();
        for message in &request.messages {
            write_message(message, &mut input)?;
        }
        show_unstored_images(&mut input);
        drop_orphaned_reasoning(&mut input);
        let mut body = Map::new();
        body.insert("model".into(), json!(request.model));
        if !request.system.is_empty() {
            body.insert("instructions".into(), json!(request.system.join("\n\n")));
        }
        body.insert("input".into(), Value::Array(input));
        if !request.tools.is_empty() {
            let mut tools = request.tools.clone();
            for tool in &mut tools {
                tool.strict = Some(tool.strict == Some(true) && allows_strict(&tool.parameters));
            }
            body.insert("tools".into(), write_tools(&tools));
            if let Some(choice) = &request.tool_choice {
                body.insert("tool_choice".into(), write_tool_choice(choice));
            }
            if let Some(parallel) = request.parallel_tool_calls {
                body.insert("parallel_tool_calls".into(), json!(parallel));
            }
        }
        if let Some(limit) = request.max_output_tokens {
            body.insert("max_output_tokens".into(), json!(limit));
        }
        if let Some(temperature) = request.temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = request.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        let mut reasoning = Map::new();
        if let Some(effort) = &request.reasoning_effort {
            reasoning.insert("effort".into(), json!(effort));
        }
        let summary = request.reasoning_summary.as_deref();
        if let Some(summary @ ("auto" | "concise" | "detailed")) = summary {
            reasoning.insert("summary".into(), json!(summary));
        }
        if !reasoning.is_empty() {
            if request.reasoning_effort.as_deref() != Some("none") {
                body.insert("include".into(), json!(["reasoning.encrypted_content"]));
            }
            body.insert("reasoning".into(), Value::Object(reasoning));
        }
        if let Some(schema) = &request.output_schema {
            let mut format = write_output_schema(schema);
            if let Some(shape) = schema.schema.as_ref().filter(|_| schema.strict) {
                format["strict"] = json!(allows_strict(shape));
            }
            body.insert("text".into(), json!({ "format": format }));
        }
        body.insert("store".into(), json!(false));
        body.insert("stream".into(), json!(request.stream));
        Ok(Value::Object(body))
    }

    fn strip_foreign(&self, body: &mut Value) {
        if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
            items.retain(|item| !is_foreign_reasoning(item));
            show_unstored_images(items);
        }
    }

    fn may_hold_foreign(&self, body: &str) -> bool {
        has_mark(body) || body.contains(UNSTORED) || body.contains(UNSTORED_IMAGE)
    }

    fn read_response(&self, body: &Value) -> Result<Vec<Event>, Error> {
        let status = body.get("status").and_then(Value::as_str);
        let failed = status == Some("failed");
        let output = body.get("output").and_then(Value::as_array);
        if output.is_none() && !failed {
            return Err(Error::new(
                502,
                "invalid_response",
                "The provider's answer is not an OpenAI Responses answer.",
            ));
        }
        if let Some(status @ ("queued" | "in_progress" | "cancelled")) = status {
            return Err(Error::new(
                502,
                "invalid_response",
                format!("The provider returned an unfinished answer with status `{status}`."),
            ));
        }
        let mut reader = Reader::default();
        let mut events = Vec::new();
        reader.finish(body, status.unwrap_or("completed"), &mut events);
        Ok(events)
    }

    fn write_response(&self, request: &Request, events: &[Event]) -> Value {
        let mut writer = Writer::new(request);
        for event in events {
            writer.write(event);
        }
        if !writer.finished {
            writer.write(&Event::Error(cut_short()));
        }
        writer.last
    }

    fn read_error(&self, status: u16, body: &[u8]) -> Error {
        let text = String::from_utf8_lossy(body);
        let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let detail = parsed.get("error").unwrap_or(&parsed);
        let message = detail
            .as_str()
            .or_else(|| detail.get("message").and_then(Value::as_str))
            .or_else(|| detail.get("detail").and_then(Value::as_str))
            .filter(|message| !message.is_empty())
            .map(str::to_owned)
            .or_else(|| plain_text(&text, &parsed))
            .unwrap_or_else(|| format!("The provider answered with status {status}."));
        Error::new(
            status,
            error_code(detail).unwrap_or(code_for_status(status)),
            message,
        )
    }

    fn write_error(&self, error: &Error) -> Value {
        let kind = match error.status {
            401 => "authentication_error",
            403 => "permission_error",
            429 => "rate_limit_error",
            400..=499 => "invalid_request_error",
            _ => "server_error",
        };
        json!({
            "error": {
                "message": error.message,
                "type": kind,
                "param": null,
                "code": error.code,
            }
        })
    }

    fn stream_reader(&self) -> Box<dyn StreamReader> {
        Box::new(Reader::default())
    }

    fn stream_writer(&self, request: &Request) -> Box<dyn StreamWriter> {
        Box::new(Writer::new(request))
    }
}

fn bad(message: impl Into<String>) -> Error {
    Error::new(400, "invalid_request", message)
}

fn cut_short() -> Error {
    Error::new(
        502,
        "incomplete_stream",
        "The provider closed the connection before the answer was complete.",
    )
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value.get(name).filter(|value| !value.is_null())
}

fn place(at: &str, name: &str) -> String {
    if at.is_empty() {
        name.into()
    } else {
        format!("{at}.{name}")
    }
}

fn read_text<'a>(value: &'a Value, at: &str, name: &str) -> Result<Option<&'a str>, Error> {
    field(value, name)
        .map(|found| {
            found
                .as_str()
                .ok_or_else(|| bad(format!("{}: must be a string.", place(at, name))))
        })
        .transpose()
}

fn required_text<'a>(value: &'a Value, at: &str, name: &str) -> Result<&'a str, Error> {
    read_text(value, at, name)?.ok_or_else(|| bad(format!("{}: is required.", place(at, name))))
}

fn read_bool(value: &Value, at: &str, name: &str) -> Result<Option<bool>, Error> {
    field(value, name)
        .map(|found| {
            found
                .as_bool()
                .ok_or_else(|| bad(format!("{}: must be true or false.", place(at, name))))
        })
        .transpose()
}

fn read_count(value: &Value, name: &str) -> Result<Option<u64>, Error> {
    field(value, name)
        .map(|found| {
            found
                .as_u64()
                .ok_or_else(|| bad(format!("{name}: must be a whole number.")))
        })
        .transpose()
}

fn read_number(value: &Value, name: &str) -> Result<Option<f64>, Error> {
    field(value, name)
        .map(|found| {
            found
                .as_f64()
                .ok_or_else(|| bad(format!("{name}: must be a number.")))
        })
        .transpose()
}

fn read_object<'a>(value: &'a Value, name: &str) -> Result<Option<&'a Value>, Error> {
    match field(value, name) {
        Some(found) if !found.is_object() => Err(bad(format!("{name}: must be an object."))),
        found => Ok(found),
    }
}

fn keep_rest(extra: &mut Map<String, Value>, name: &str, value: &Value, converted: &[&str]) {
    let rest: Map<String, Value> = value
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, value)| !converted.contains(&key.as_str()) && !value.is_null())
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    if !rest.is_empty() {
        extra.insert(name.into(), Value::Object(rest));
    }
}

fn refuse_unsupported(body: &Value) -> Result<(), Error> {
    for name in ["previous_response_id", "conversation"] {
        if field(body, name).is_some() {
            return Err(bad(format!(
                "{name}: this model's provider does not store conversations. Send the whole conversation in `input`."
            )));
        }
    }
    if field(body, "prompt").is_some() {
        return Err(bad(
            "prompt: saved prompts are not available for this model. Send the text in `instructions` and `input`.",
        ));
    }
    if read_bool(body, "", "background")? == Some(true) {
        return Err(bad(
            "background: this model cannot answer in the background. Remove it or set it to false.",
        ));
    }
    let compacts = field(body, "context_management")
        .is_some_and(|entries| entries.as_array().is_none_or(|list| !list.is_empty()));
    if compacts {
        return Err(bad(
            "context_management: this model's provider cannot compact conversations. Shorten `input` yourself.",
        ));
    }
    if field(body, "moderation").is_some() {
        return Err(bad("moderation: is not available for this model."));
    }
    if body.pointer("/prompt_cache_options/prewarm") == Some(&json!(true)) {
        return Err(bad(
            "prompt_cache_options.prewarm: is not available for this model.",
        ));
    }
    let wants_logprobs = field(body, "top_logprobs").is_some_and(|count| count != &json!(0))
        || field(body, "include")
            .and_then(Value::as_array)
            .is_some_and(|list| list.contains(&json!("message.output_text.logprobs")));
    if wants_logprobs {
        return Err(bad(
            "top_logprobs: token probabilities are not available for this model.",
        ));
    }
    Ok(())
}

fn read_items(items: &[Value], request: &mut Request) -> Result<(), Error> {
    let mut signatures: HashMap<String, Signature> = HashMap::new();
    for (index, item) in items.iter().enumerate() {
        let at = format!("input[{index}]");
        let kind = match read_text(item, &at, "type")? {
            Some(kind) => kind,
            None if field(item, "role").is_some() => "message",
            None if field(item, "id").is_some() => "item_reference",
            None => return Err(bad(format!("{at}.type: is required."))),
        };
        match kind {
            "message" => read_message(item, &at, request)?,
            "function_call" => {
                let id = required_text(item, &at, "call_id")?;
                let part = Part::ToolCall {
                    id: id.into(),
                    name: required_text(item, &at, "name")?.into(),
                    arguments: required_text(item, &at, "arguments")?.into(),
                    signature: signatures.remove(id),
                };
                push_assistant(&mut request.messages, part);
            }
            "function_call_output" => {
                let content = match field(item, "output") {
                    Some(output) => read_content(output, &format!("{at}.output"))?,
                    None => return Err(bad(format!("{at}.output: is required."))),
                };
                let part = Part::ToolResult {
                    id: required_text(item, &at, "call_id")?.into(),
                    content,
                    is_error: false,
                };
                push_result(&mut request.messages, part);
            }
            "reasoning" => {
                let signature = read_text(item, &at, "encrypted_content")?
                    .filter(|text| !text.is_empty())
                    .map(|text| Signature::from_wire(FORMAT, text));
                if let Some((id, signature)) = signature.as_ref().and_then(read_call_signature) {
                    signatures.insert(id, signature);
                    continue;
                }
                let signature = signature.map(|signature| match signature.origin {
                    FORMAT => own_signature(item, &signature.data),
                    _ => signature,
                });
                let text = reasoning_text(item);
                if !text.is_empty() || signature.is_some() {
                    push_assistant(&mut request.messages, Part::Reasoning { text, signature });
                }
            }
            "image_generation_call" => match read_text(item, &at, "result")? {
                Some(data) => {
                    let part = Part::Media {
                        mime: image_type(item),
                        data: data.into(),
                        name: None,
                        detail: None,
                    };
                    push_assistant(&mut request.messages, part);
                }
                None if item.get("status") == Some(&json!("failed")) => {}
                None => return Err(bad(format!("{at}.result: is required."))),
            },
            "item_reference" => {
                return Err(bad(format!(
                    "{at}: this model's provider does not store items. Send the item itself instead of a reference."
                )));
            }
            other => {
                return Err(bad(format!(
                    "{at}.type: `{other}` items are not available for this model. Use messages, reasoning, function_call and function_call_output."
                )));
            }
        }
    }
    Ok(())
}

fn read_message(item: &Value, at: &str, request: &mut Request) -> Result<(), Error> {
    let content = match field(item, "content") {
        Some(content) => read_content(content, &format!("{at}.content"))?,
        None => return Err(bad(format!("{at}.content: is required."))),
    };
    match required_text(item, at, "role")? {
        "user" => {
            if !content.is_empty() {
                request.messages.push(Message {
                    role: Role::User,
                    parts: content,
                });
            }
        }
        "assistant" => {
            for part in content {
                push_assistant(&mut request.messages, part);
            }
        }
        "system" | "developer" if !request.messages.is_empty() => {
            if !content.is_empty() {
                request.messages.push(Message {
                    role: Role::Developer,
                    parts: content,
                });
            }
        }
        "system" | "developer" => {
            let mut lines = Vec::new();
            for part in content {
                match part {
                    Part::Text(text) => lines.push(text),
                    _ => {
                        return Err(bad(format!(
                            "{at}.content: instructions before the first message can only hold text for this model."
                        )));
                    }
                }
            }
            if !lines.is_empty() {
                request.system.push(lines.join("\n"));
            }
        }
        other => {
            return Err(bad(format!(
                "{at}.role: `{other}` is not one of user, assistant, system or developer."
            )));
        }
    }
    Ok(())
}

fn push_assistant(messages: &mut Vec<Message>, part: Part) {
    match messages.last_mut() {
        Some(last) if last.role == Role::Assistant => last.parts.push(part),
        _ => messages.push(Message {
            role: Role::Assistant,
            parts: vec![part],
        }),
    }
}

fn push_result(messages: &mut Vec<Message>, part: Part) {
    match messages.last_mut() {
        Some(last)
            if last.role == Role::User
                && last
                    .parts
                    .iter()
                    .all(|part| matches!(part, Part::ToolResult { .. })) =>
        {
            last.parts.push(part);
        }
        _ => messages.push(Message {
            role: Role::User,
            parts: vec![part],
        }),
    }
}

fn read_content(content: &Value, at: &str) -> Result<Vec<Part>, Error> {
    match content {
        Value::String(text) => Ok(vec![Part::Text(text.clone())]),
        Value::Array(parts) => parts
            .iter()
            .enumerate()
            .map(|(index, part)| read_part(part, &format!("{at}[{index}]")))
            .collect(),
        _ => Err(bad(format!("{at}: must be a string or a list of parts."))),
    }
}

fn read_part(part: &Value, at: &str) -> Result<Part, Error> {
    let kind = required_text(part, at, "type")?;
    if matches!(kind, "input_image" | "input_file" | "input_audio")
        && field(part, "file_id").is_some()
    {
        return Err(bad(format!(
            "{at}.file_id: this model's provider cannot read files uploaded to OpenAI. Send the content or a URL."
        )));
    }
    let mut read = match kind {
        "input_text" | "output_text" => Ok(Part::Text(required_text(part, at, "text")?.to_owned())),
        "refusal" => Ok(Part::Text(required_text(part, at, "refusal")?.to_owned())),
        "input_image" => {
            let url = required_text(part, at, "image_url")?;
            read_url(url, &place(at, "image_url"), type_of(url))
        }
        "input_file" => {
            let name = read_text(part, at, "filename")?;
            let named = name.and_then(type_of);
            if let Some(url) = read_text(part, at, "file_url")? {
                let mime = named.or_else(|| type_of(url)).unwrap_or("application/pdf");
                read_url(url, &place(at, "file_url"), Some(mime))
            } else {
                let data = read_text(part, at, "file_data")?
                    .ok_or_else(|| bad(format!("{at}: needs `file_data` or `file_url`.")))?;
                if data.starts_with("data:") {
                    read_url(data, &place(at, "file_data"), None)
                } else {
                    Ok(Part::Media {
                        mime: named.unwrap_or("application/pdf").into(),
                        data: data.into(),
                        name: None,
                        detail: None,
                    })
                }
            }
        }
        "input_audio" => {
            if let Some(audio) = field(part, "input_audio") {
                let at = place(at, "input_audio");
                return Ok(Part::Media {
                    mime: match required_text(audio, &at, "format")? {
                        "mp3" => "audio/mpeg".into(),
                        format => format!("audio/{format}"),
                    },
                    data: required_text(audio, &at, "data")?.into(),
                    name: None,
                    detail: None,
                });
            }
            let url = required_text(part, at, "audio_url")?;
            if !url.starts_with("data:") {
                return Err(bad(format!("{at}.audio_url: must be a base64 data URL.")));
            }
            read_url(url, &place(at, "audio_url"), None)
        }
        other => Err(bad(format!(
            "{at}.type: `{other}` parts are not available for this model."
        ))),
    }?;
    if let Part::Media { name, detail, .. } | Part::MediaUrl { name, detail, .. } = &mut read {
        *name = read_text(part, at, "filename")?.map(Into::into);
        *detail = read_text(part, at, "detail")?.map(Into::into);
    }
    Ok(read)
}

fn read_url(url: &str, at: &str, mime: Option<&str>) -> Result<Part, Error> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Ok(Part::MediaUrl {
            mime: mime.map(Into::into),
            url: url.into(),
            name: None,
            detail: None,
        });
    };
    let (kind, data) = rest
        .split_once(',')
        .and_then(|(head, data)| Some((head.strip_suffix(";base64")?, data)))
        .ok_or_else(|| bad(format!("{at}: data URLs must be base64-encoded.")))?;
    let mime = kind.split(';').next().unwrap_or_default();
    if mime.is_empty() {
        return Err(bad(format!("{at}: the data URL does not say its type.")));
    }
    Ok(Part::Media {
        mime: mime.into(),
        data: data.into(),
        name: None,
        detail: None,
    })
}

fn type_of(name: &str) -> Option<&'static str> {
    let path = name.split(['?', '#']).next()?;
    let (_, extension) = path.rsplit_once('.')?;
    FILE_TYPES
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(extension))
        .map(|(_, mime)| *mime)
}

fn read_tools(body: &Value, request: &mut Request) -> Result<(), Error> {
    let tools = match field(body, "tools") {
        None => &[],
        Some(Value::Array(tools)) => tools.as_slice(),
        Some(_) => return Err(bad("tools: must be a list.")),
    };
    for (index, tool) in tools.iter().enumerate() {
        let at = format!("tools[{index}]");
        let kind = required_text(tool, &at, "type")?;
        if kind != "function" {
            return Err(bad(format!(
                "{at}.type: `{kind}` tools are not available for this model. Use `function` tools."
            )));
        }
        let parameters = match field(tool, "parameters") {
            None => json!({ "type": "object", "properties": {} }),
            Some(schema) if schema.is_object() => schema.clone(),
            Some(_) => return Err(bad(format!("{at}.parameters: must be a JSON schema."))),
        };
        request.tools.push(Tool {
            name: required_text(tool, &at, "name")?.into(),
            description: read_text(tool, &at, "description")?.map(Into::into),
            parameters,
            strict: read_bool(tool, &at, "strict")?,
        });
    }
    let Some(choice) = field(body, "tool_choice") else {
        return Ok(());
    };
    if let Some(mode) = choice.as_str() {
        request.tool_choice = Some(read_choice_mode(mode, "tool_choice")?);
        return Ok(());
    }
    match required_text(choice, "tool_choice", "type")? {
        "function" => {
            let name = required_text(choice, "tool_choice", "name")?;
            request.tool_choice = Some(ToolChoice::Named(name.into()));
        }
        "allowed_tools" => {
            let mode = required_text(choice, "tool_choice", "mode")?;
            let allowed = field(choice, "tools")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("tool_choice.tools: must be a list."))?;
            let mut names = HashSet::new();
            for (index, tool) in allowed.iter().enumerate() {
                let at = format!("tool_choice.tools[{index}]");
                if required_text(tool, &at, "type")? != "function" {
                    return Err(bad(format!(
                        "{at}.type: only `function` tools are available for this model."
                    )));
                }
                names.insert(required_text(tool, &at, "name")?);
            }
            request
                .tools
                .retain(|tool| names.contains(tool.name.as_str()));
            request.tool_choice = Some(read_choice_mode(mode, "tool_choice.mode")?);
        }
        other => {
            return Err(bad(format!(
                "tool_choice.type: `{other}` is not available for this model. Use `function` tools."
            )));
        }
    }
    Ok(())
}

fn read_choice_mode(mode: &str, at: &str) -> Result<ToolChoice, Error> {
    match mode {
        "auto" => Ok(ToolChoice::Auto),
        "none" => Ok(ToolChoice::None),
        "required" => Ok(ToolChoice::Required),
        other => Err(bad(format!(
            "{at}: `{other}` is not one of auto, none or required."
        ))),
    }
}

fn read_output_schema(text: &Value) -> Result<Option<OutputSchema>, Error> {
    let Some(format) = field(text, "format") else {
        return Ok(None);
    };
    let at = "text.format";
    match required_text(format, at, "type")? {
        "text" => Ok(None),
        "json_object" => Ok(Some(OutputSchema {
            name: "json_object".into(),
            schema: None,
            strict: false,
        })),
        "json_schema" => {
            let schema = field(format, "schema")
                .filter(|schema| schema.is_object())
                .ok_or_else(|| bad("text.format.schema: must be a JSON schema."))?;
            Ok(Some(OutputSchema {
                name: required_text(format, at, "name")?.into(),
                schema: Some(schema.clone()),
                strict: read_bool(format, at, "strict")?.unwrap_or(false),
            }))
        }
        other => Err(bad(format!(
            "text.format.type: `{other}` is not one of text, json_object or json_schema."
        ))),
    }
}

fn write_message(message: &Message, input: &mut Vec<Value>) -> Result<(), Error> {
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Developer => "developer",
    };
    let mut content = Vec::new();
    for part in &message.parts {
        let item = match part {
            Part::Text(text) if message.role == Role::Assistant => {
                json!({ "type": "message", "role": role, "content": text })
            }
            Part::Media { mime, data, .. } if message.role == Role::Assistant => {
                write_image(UNSTORED_IMAGE, "completed", mime, Some(data)).ok_or_else(|| {
                    bad("This model cannot be sent this kind of file in an assistant message.")
                })?
            }
            Part::MediaUrl { .. } if message.role == Role::Assistant => {
                return Err(bad(
                    "This model cannot be sent images or files by URL in an assistant message.",
                ));
            }
            Part::Text(_) | Part::MediaUrl { .. } | Part::Media { .. } => {
                content.push(write_part(part)?);
                continue;
            }
            Part::Reasoning { text, signature } => {
                match signature.as_ref().and_then(|s| s.for_provider(FORMAT)) {
                    Some(data) => write_reasoning(text, data),
                    None => continue,
                }
            }
            Part::ToolCall {
                id,
                name,
                arguments,
                ..
            } => json!({
                "type": "function_call",
                "call_id": id,
                "name": name,
                "arguments": if arguments.is_empty() { "{}" } else { arguments },
            }),
            Part::ToolResult {
                id,
                content,
                is_error,
            } => json!({
                "type": "function_call_output",
                "call_id": id,
                "output": write_result(content, *is_error)?,
            }),
        };
        flush(role, &mut content, input);
        input.push(item);
    }
    flush(role, &mut content, input);
    Ok(())
}

fn show_unstored_images(input: &mut Vec<Value>) {
    let is_unstored = |item: &Value| {
        let id = item.get("id").and_then(Value::as_str);
        id.is_some_and(|id| id.starts_with(UNSTORED_IMAGE))
    };
    if !input.iter().any(is_unstored) {
        return;
    }
    let mut unanswered = HashSet::new();
    let mut waiting = Vec::new();
    for item in std::mem::take(input) {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if let Some(id) = item.get("call_id").and_then(Value::as_str) {
            if kind.ends_with("_output") {
                unanswered.remove(id);
            } else {
                unanswered.insert(id.to_owned());
            }
        }
        if !is_unstored(&item) {
            input.push(item);
        } else if let Some(data) = item.get("result").and_then(Value::as_str) {
            let url = format!("data:{};base64,{data}", image_type(&item));
            waiting.push(json!({
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "You made this image:" },
                    write_input_image(&url, None),
                ],
            }));
        }
        if unanswered.is_empty() {
            input.append(&mut waiting);
        }
    }
    input.append(&mut waiting);
}

fn drop_orphaned_reasoning(input: &mut Vec<Value>) {
    let mut followed = false;
    let mut keep: Vec<bool> = input
        .iter()
        .rev()
        .map(|item| {
            if item["type"] != "reasoning" {
                followed = item["type"] == "function_call" || item["role"] == "assistant";
            }
            followed || item["type"] != "reasoning"
        })
        .collect();
    input.retain(|_| keep.pop().unwrap_or(true));
}

fn flush(role: &str, content: &mut Vec<Value>, input: &mut Vec<Value>) {
    if !content.is_empty() {
        input.push(json!({
            "type": "message",
            "role": role,
            "content": std::mem::take(content),
        }));
    }
}

fn write_part(part: &Part) -> Result<Value, Error> {
    match part {
        Part::Text(text) => Ok(json!({ "type": "input_text", "text": text })),
        Part::MediaUrl {
            mime,
            url,
            name,
            detail,
        } => {
            let mime = mime
                .as_deref()
                .or_else(|| type_of(url))
                .or_else(|| name.as_deref().and_then(type_of));
            if mime.is_some_and(|mime| mime.starts_with("audio/") || mime.starts_with("video/")) {
                return Err(bad("This model cannot read audio or video from a URL."));
            }
            if mime.is_none_or(|mime| mime.starts_with("image/")) {
                Ok(write_input_image(url, detail.as_deref()))
            } else {
                let file = json!({ "type": "input_file", "file_url": url });
                Ok(with_file_detail(file, detail.as_deref()))
            }
        }
        Part::Media {
            mime,
            data,
            name,
            detail,
        } => {
            let url = format!("data:{mime};base64,{data}");
            if mime.starts_with("image/") {
                Ok(write_input_image(&url, detail.as_deref()))
            } else if mime.starts_with("audio/") {
                Ok(json!({ "type": "input_audio", "audio_url": url }))
            } else if mime.starts_with("video/") {
                Err(bad("This model cannot be sent video."))
            } else {
                let extension = FILE_TYPES
                    .iter()
                    .find(|(_, known)| known == mime)
                    .map_or("bin", |(extension, _)| extension);
                let file = json!({
                    "type": "input_file",
                    "filename": name.clone().unwrap_or_else(|| format!("file.{extension}")),
                    "file_data": url,
                });
                Ok(with_file_detail(file, detail.as_deref()))
            }
        }
        Part::Reasoning { .. } | Part::ToolCall { .. } | Part::ToolResult { .. } => Err(bad(
            "A tool result can only hold text, images and files for this model.",
        )),
    }
}

fn write_input_image(url: &str, detail: Option<&str>) -> Value {
    let detail = detail.filter(|detail| matches!(*detail, "low" | "high" | "original"));
    json!({ "type": "input_image", "image_url": url, "detail": detail.unwrap_or("auto") })
}

fn with_file_detail(mut file: Value, detail: Option<&str>) -> Value {
    if let Some(detail @ ("auto" | "low" | "high")) = detail {
        file["detail"] = json!(detail);
    }
    file
}

fn write_image(id: &str, status: &str, mime: &str, data: Option<&str>) -> Option<Value> {
    let format = match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        _ => return None,
    };
    Some(json!({
        "type": "image_generation_call",
        "id": id,
        "status": status,
        "output_format": format,
        "result": data,
    }))
}

fn image_type(item: &Value) -> String {
    match item.get("output_format").and_then(Value::as_str) {
        Some("svg") => "image/svg+xml".into(),
        format => format!("image/{}", format.unwrap_or("png")),
    }
}

fn write_result(content: &[Part], is_error: bool) -> Result<Value, Error> {
    let mark = match content {
        [Part::Text(text), ..] if text.trim_start().starts_with("Error:") => "",
        _ if is_error => "Error: ",
        _ => "",
    };
    match content {
        [] if is_error => Ok(json!("Error: the tool failed.")),
        [] => Ok(json!("")),
        [Part::Text(text)] => Ok(json!(format!("{mark}{text}"))),
        parts => {
            let mut parts = parts
                .iter()
                .map(write_part)
                .collect::<Result<Vec<_>, _>>()?;
            if !mark.is_empty() {
                match parts.first_mut().and_then(|part| part.get_mut("text")) {
                    Some(text) => *text = json!(format!("{mark}{}", text.as_str().unwrap_or(""))),
                    None => {
                        let text = "Error: the tool failed.";
                        parts.insert(0, json!({ "type": "input_text", "text": text }));
                    }
                }
            }
            Ok(Value::Array(parts))
        }
    }
}

fn write_reasoning(text: &str, signature: &str) -> Value {
    let summary = if text.is_empty() {
        json!([])
    } else {
        json!([{ "type": "summary_text", "text": text }])
    };
    let (id, encrypted) = split_signature(signature);
    let mut item = json!({
        "type": "reasoning",
        "summary": summary,
        "encrypted_content": encrypted,
    });
    if let Some(id) = id {
        item["id"] = json!(id);
    }
    item
}

fn split_signature(data: &str) -> (Option<&str>, &str) {
    match data.split_once(':') {
        Some((id, encrypted)) if id.starts_with("rs_") => (Some(id), encrypted),
        _ => (None, data),
    }
}

fn own_signature(item: &Value, encrypted: &str) -> Signature {
    let id = item
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| id.starts_with("rs_") && !id.starts_with(UNSTORED));
    Signature {
        origin: FORMAT,
        data: match id {
            Some(id) => format!("{id}:{encrypted}"),
            None => encrypted.into(),
        },
    }
}

fn is_foreign_reasoning(item: &Value) -> bool {
    let text = |name: &str| item.get(name).and_then(Value::as_str);
    if text("type") != Some("reasoning") {
        return false;
    }
    match text("encrypted_content") {
        Some(encrypted) => Signature::from_wire(FORMAT, encrypted).origin != FORMAT,
        None => text("id").is_some_and(|id| id.starts_with(UNSTORED)),
    }
}

fn write_tools(tools: &[Tool]) -> Value {
    tools
        .iter()
        .map(|tool| {
            let mut entry = json!({ "type": "function", "name": tool.name });
            if let Some(description) = &tool.description {
                entry["description"] = json!(description);
            }
            entry["parameters"] = tool.parameters.clone();
            entry["strict"] = json!(tool.strict.unwrap_or(false));
            entry
        })
        .collect()
}

fn write_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(name) => json!({ "type": "function", "name": name }),
    }
}

fn write_output_schema(format: &OutputSchema) -> Value {
    let Some(schema) = &format.schema else {
        return json!({ "type": "json_object" });
    };
    json!({
        "type": "json_schema",
        "name": if format.name.is_empty() { "output" } else { &format.name },
        "schema": schema,
        "strict": format.strict,
    })
}

fn write_call_signature(id: &str, signature: &Signature) -> Signature {
    Signature {
        origin: signature.origin,
        data: format!("{CALL}{}", json!([id, signature.data])),
    }
}

fn read_call_signature(signature: &Signature) -> Option<(String, Signature)> {
    if signature.origin == FORMAT {
        return None;
    }
    let (id, data) = serde_json::from_str(signature.data.strip_prefix(CALL)?).ok()?;
    let origin = signature.origin;
    Some((id, Signature { origin, data }))
}

fn reasoning_text(item: &Value) -> String {
    let join = |name: &str| {
        field(item, name)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    let summary = join("summary");
    if summary.is_empty() {
        join("content")
    } else {
        summary
    }
}

fn read_usage(usage: &Value) -> Usage {
    let count = |path: &str| usage.pointer(path).and_then(Value::as_u64).unwrap_or(0);
    Usage {
        input: count("/input_tokens"),
        cache_read: count("/input_tokens_details/cached_tokens"),
        cache_write: count("/input_tokens_details/cache_write_tokens"),
        output: count("/output_tokens"),
        reasoning: count("/output_tokens_details/reasoning_tokens"),
    }
}

fn write_usage(usage: &Usage) -> Value {
    json!({
        "input_tokens": usage.input,
        "input_tokens_details": {
            "cached_tokens": usage.cache_read,
            "cache_write_tokens": usage.cache_write,
        },
        "output_tokens": usage.output,
        "output_tokens_details": { "reasoning_tokens": usage.reasoning },
        "total_tokens": usage.input.saturating_add(usage.output),
    })
}

fn error_code(detail: &Value) -> Option<&str> {
    ["code", "type"]
        .into_iter()
        .filter_map(|name| detail.get(name).and_then(Value::as_str))
        .find(|code| !code.is_empty() && *code != "error")
}

fn code_for_status(status: u16) -> &'static str {
    match status {
        401 => "unauthorized",
        403 => "forbidden",
        404 => "not_found",
        408 | 504 => "timeout",
        429 => "rate_limited",
        400..=499 => "invalid_request",
        _ => "provider_error",
    }
}

fn plain_text(text: &str, parsed: &Value) -> Option<String> {
    let text = text.trim();
    let readable = parsed.is_null() && !text.is_empty() && !text.starts_with('<');
    readable.then(|| text.chars().take(300).collect())
}

fn stream_failure(detail: &Value) -> Error {
    let code = error_code(detail).unwrap_or("provider_error");
    let kind = detail.get("type").and_then(Value::as_str);
    let status = match code {
        "rate_limit_exceeded" | "slow_down" => 429,
        "server_is_overloaded" => 503,
        "vector_store_timeout" => 504,
        "server_error" => 500,
        "invalid_api_key" => 401,
        code if EXHAUSTED.contains(&code) => 402,
        code if PERMANENT_FAILURES.contains(&code) => 400,
        code if code.starts_with("invalid_") || code.starts_with("unsupported_") => 400,
        _ if kind == Some("insufficient_quota") => 402,
        _ if kind == Some("invalid_request_error") => 400,
        _ => 502,
    };
    let message = detail
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty())
        .unwrap_or("The provider failed without saying why.");
    Error::new(status, code, message)
}

fn failure_code(error: &Error) -> &str {
    let code = error.code.as_str();
    if PERMANENT_FAILURES.contains(&code)
        || EXHAUSTED.contains(&code)
        || matches!(code, "server_is_overloaded" | "vector_store_timeout")
    {
        return code;
    }
    match error.status {
        429 => "rate_limit_exceeded",
        _ if error.is_transient() => "server_error",
        _ => "invalid_prompt",
    }
}

#[derive(Default)]
struct Progress {
    call: Option<usize>,
    streamed: bool,
    done: bool,
}

#[derive(Default)]
struct Reader {
    started: bool,
    finished: bool,
    refused: bool,
    calls: usize,
    items: HashMap<u64, Progress>,
}

impl Reader {
    fn start(&mut self, response: &Value, out: &mut Vec<Event>) {
        if self.started {
            return;
        }
        self.started = true;
        let text = |name: &str| {
            let found = response.get(name).and_then(Value::as_str);
            found.unwrap_or_default().to_owned()
        };
        out.push(Event::Start {
            id: text("id"),
            model: text("model"),
        });
    }

    fn call(&mut self, position: u64, item: &Value, out: &mut Vec<Event>) -> usize {
        if let Some(index) = self.items.entry(position).or_default().call {
            return index;
        }
        let index = self.calls;
        self.calls += 1;
        self.items.entry(position).or_default().call = Some(index);
        let text = |name: &str| {
            item.get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        };
        out.push(Event::ToolCallStart {
            index,
            id: text("call_id")
                .or_else(|| text("id"))
                .map_or_else(|| format!("call_{}", token()), Into::into),
            name: text("name").unwrap_or_default().into(),
            signature: None,
        });
        index
    }

    fn arguments(&mut self, position: u64, text: &str, out: &mut Vec<Event>) {
        let progress = self.items.entry(position).or_default();
        if let Some(index) = progress.call
            && !text.is_empty()
        {
            progress.streamed = true;
            out.push(Event::ToolCallArguments {
                index,
                delta: text.into(),
            });
        }
    }

    fn content(&mut self, position: u64, event: Event, out: &mut Vec<Event>) {
        self.items.entry(position).or_default().streamed = true;
        out.push(event);
    }

    fn item_done(&mut self, position: u64, item: &Value, out: &mut Vec<Event>) {
        let progress = self.items.entry(position).or_default();
        if std::mem::replace(&mut progress.done, true) {
            return;
        }
        let streamed = progress.streamed;
        match item.get("type").and_then(Value::as_str) {
            Some("function_call") => {
                self.call(position, item, out);
                if !streamed {
                    let arguments = item.get("arguments").and_then(Value::as_str);
                    self.arguments(position, arguments.unwrap_or_default(), out);
                }
            }
            Some("reasoning") => {
                let text = reasoning_text(item);
                if !streamed && !text.is_empty() {
                    self.content(position, Event::Reasoning(text), out);
                }
                let encrypted = item.get("encrypted_content").and_then(Value::as_str);
                if let Some(encrypted) = encrypted.filter(|text| !text.is_empty()) {
                    out.push(Event::ReasoningSignature(own_signature(item, encrypted)));
                }
            }
            Some("image_generation_call") => {
                let result = item.get("result").and_then(Value::as_str);
                if let Some(data) = result.filter(|data| !data.is_empty()) {
                    out.push(Event::Media {
                        mime: image_type(item),
                        data: data.into(),
                    });
                }
            }
            Some("message") => {
                let parts = item.get("content").and_then(Value::as_array);
                for part in parts.into_iter().flatten() {
                    let refusal = part.get("refusal").and_then(Value::as_str);
                    self.refused |= refusal.is_some();
                    let text = refusal.or_else(|| part.get("text").and_then(Value::as_str));
                    if let Some(text) = text.filter(|text| !streamed && !text.is_empty()) {
                        self.content(position, Event::Text(text.into()), out);
                    }
                }
            }
            _ => {}
        }
    }

    fn finish(&mut self, response: &Value, status: &str, out: &mut Vec<Event>) {
        self.start(response, out);
        self.finished = true;
        if self.items.is_empty() {
            let output = response.get("output").and_then(Value::as_array);
            for (position, item) in (0..).zip(output.into_iter().flatten()) {
                self.item_done(position, item, out);
            }
        }
        if status == "failed" {
            let detail = response.get("error").unwrap_or(&Value::Null);
            out.push(Event::Error(stream_failure(detail)));
            return;
        }
        let cause = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str);
        let reason = match (status, cause) {
            ("incomplete", Some("content_filter")) => StopReason::ContentFilter,
            ("incomplete", _) => StopReason::Length,
            _ if self.calls > 0 => StopReason::ToolCalls,
            _ if self.refused => StopReason::ContentFilter,
            _ => StopReason::End,
        };
        out.push(Event::Finish {
            reason,
            stop_sequence: None,
            detail: cause
                .filter(|cause| !matches!(*cause, "content_filter" | "max_output_tokens"))
                .map(Into::into),
            usage: field(response, "usage").map(read_usage),
        });
    }

    fn fail(&mut self, error: Error, out: &mut Vec<Event>) {
        self.finished = true;
        out.push(Event::Error(error));
    }
}

impl StreamReader for Reader {
    fn read(&mut self, sse: &Sse) -> Vec<Event> {
        let mut out = Vec::new();
        let data = sse.data.trim();
        if self.finished || data.is_empty() || data == "[DONE]" {
            return out;
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else {
            let message = "The provider sent a stream event that is not valid JSON.";
            self.fail(Error::new(502, "invalid_response", message), &mut out);
            return out;
        };
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or(sse.event.as_deref())
            .unwrap_or_default();
        let position = value
            .get("output_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let delta = value
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let response = value.get("response").unwrap_or(&Value::Null);
        let item = value.get("item").unwrap_or(&Value::Null);
        match kind {
            "response.created" | "response.queued" | "response.in_progress" => {
                self.start(response, &mut out);
            }
            "response.output_item.added" => {
                self.start(&Value::Null, &mut out);
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    self.call(position, item, &mut out);
                }
            }
            "response.output_text.delta" | "response.refusal.delta" if !delta.is_empty() => {
                self.start(&Value::Null, &mut out);
                self.refused |= kind == "response.refusal.delta";
                self.content(position, Event::Text(delta.into()), &mut out);
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
                if !delta.is_empty() =>
            {
                self.start(&Value::Null, &mut out);
                self.content(position, Event::Reasoning(delta.into()), &mut out);
            }
            "response.reasoning_summary_part.added" => {
                if self.items.get(&position).is_some_and(|item| item.streamed) {
                    out.push(Event::Reasoning("\n\n".into()));
                }
            }
            "response.function_call_arguments.delta" => {
                self.arguments(position, delta, &mut out);
            }
            "response.function_call_arguments.done" => {
                let arguments = value.get("arguments").and_then(Value::as_str);
                if self.items.get(&position).is_some_and(|item| !item.streamed) {
                    self.arguments(position, arguments.unwrap_or_default(), &mut out);
                }
            }
            "response.output_item.done" => {
                self.start(&Value::Null, &mut out);
                self.item_done(position, item, &mut out);
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let named = kind.trim_start_matches("response.");
                let status = match response.get("status").and_then(Value::as_str) {
                    Some(status @ ("incomplete" | "failed")) => status,
                    _ => named,
                };
                self.finish(response, status, &mut out);
            }
            "error" => {
                let detail = field(&value, "error").unwrap_or(&value);
                self.fail(stream_failure(detail), &mut out);
            }
            _ => {}
        }
        out
    }

    fn end(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if !self.finished {
            self.fail(cut_short(), &mut out);
        }
        out
    }
}

enum Kind {
    Message,
    Refusal,
    Image { mime: String, data: String },
    Reasoning { signature: Option<String> },
    Call { call_id: String, name: String },
}

struct Item {
    id: String,
    kind: Kind,
    text: String,
    status: &'static str,
}

impl Item {
    fn part(&self) -> Value {
        match self.kind {
            Kind::Reasoning { .. } => json!({ "type": "summary_text", "text": self.text }),
            Kind::Refusal => json!({ "type": "refusal", "refusal": self.text }),
            _ => json!({
                "type": "output_text",
                "annotations": [],
                "logprobs": [],
                "text": self.text,
            }),
        }
    }

    fn to_json(&self) -> Value {
        let parts = if self.text.is_empty() {
            json!([])
        } else {
            json!([self.part()])
        };
        match &self.kind {
            Kind::Image { mime, data } => {
                let data = (self.status == "completed").then_some(data.as_str());
                write_image(&self.id, self.status, mime, data).unwrap_or_default()
            }
            Kind::Message | Kind::Refusal => json!({
                "id": self.id,
                "type": "message",
                "status": self.status,
                "role": "assistant",
                "content": parts,
            }),
            Kind::Reasoning { signature } => {
                let mut item = json!({
                    "id": self.id,
                    "type": "reasoning",
                    "status": self.status,
                    "summary": parts,
                });
                if let Some(signature) = signature {
                    item["encrypted_content"] = json!(signature);
                }
                item
            }
            Kind::Call { call_id, name } => json!({
                "id": self.id,
                "type": "function_call",
                "status": self.status,
                "arguments": self.text,
                "call_id": call_id,
                "name": name,
            }),
        }
    }
}

struct Writer {
    settings: Map<String, Value>,
    id: String,
    model: String,
    created_at: u64,
    token: String,
    sequence: u64,
    items: Vec<Item>,
    open: Option<usize>,
    calls: HashMap<usize, usize>,
    started: bool,
    finished: bool,
    last: Value,
}

impl Writer {
    fn new(request: &Request) -> Self {
        let system = (!request.system.is_empty()).then(|| request.system.join("\n\n"));
        let format = request
            .output_schema
            .as_ref()
            .map_or_else(|| json!({ "type": "text" }), write_output_schema);
        let choice = request.tool_choice.as_ref().unwrap_or(&ToolChoice::Auto);
        let metadata = request.extra.get("metadata").filter(|m| m.is_object());
        let mut settings = Map::new();
        for (name, value) in [
            ("background", json!(false)),
            ("instructions", json!(system)),
            ("max_output_tokens", json!(request.max_output_tokens)),
            ("metadata", metadata.cloned().unwrap_or_else(|| json!({}))),
            (
                "parallel_tool_calls",
                json!(request.parallel_tool_calls.unwrap_or(true)),
            ),
            ("previous_response_id", Value::Null),
            (
                "reasoning",
                json!({
                    "effort": request.reasoning_effort,
                    "summary": request.reasoning_summary,
                }),
            ),
            ("store", json!(false)),
            ("temperature", json!(request.temperature)),
            ("text", json!({ "format": format })),
            ("tool_choice", write_tool_choice(choice)),
            ("tools", write_tools(&request.tools)),
            ("top_p", json!(request.top_p)),
            ("truncation", json!("disabled")),
        ] {
            settings.insert(name.into(), value);
        }
        let token = token();
        Self {
            settings,
            id: format!("resp_{token}"),
            model: request.model.clone(),
            created_at: now(),
            token,
            sequence: 0,
            items: Vec::new(),
            open: None,
            calls: HashMap::new(),
            started: false,
            finished: false,
            last: Value::Null,
        }
    }

    fn emit(&mut self, kind: &str, fields: Value, out: &mut Vec<Sse>) {
        let mut data = json!({ "type": kind, "sequence_number": self.sequence });
        self.sequence += 1;
        if let (Value::Object(data), Value::Object(fields)) = (&mut data, fields) {
            data.extend(fields);
        }
        out.push(Sse {
            event: Some(kind.into()),
            data: data.to_string(),
        });
    }

    fn response(&self, status: &str) -> Value {
        let output: Vec<Value> = self.items.iter().map(Item::to_json).collect();
        let mut response = json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "completed_at": (status == "completed").then(now),
            "error": null,
            "incomplete_details": null,
            "model": self.model,
            "output": output,
            "usage": null,
        });
        if let Value::Object(fields) = &mut response {
            fields.extend(self.settings.clone());
        }
        response
    }

    fn start(&mut self, out: &mut Vec<Sse>) {
        if self.started {
            return;
        }
        self.started = true;
        let response = self.response("in_progress");
        self.emit("response.created", json!({ "response": &response }), out);
        self.emit("response.in_progress", json!({ "response": response }), out);
    }

    fn add(&mut self, kind: Kind, out: &mut Vec<Sse>) -> usize {
        let index = self.items.len();
        let prefix = match kind {
            Kind::Message | Kind::Refusal => "msg",
            Kind::Image { .. } => UNSTORED_IMAGE,
            Kind::Reasoning { .. } => UNSTORED,
            Kind::Call { .. } => "fc",
        };
        let item = Item {
            id: format!("{prefix}_{}_{index}", self.token),
            kind,
            text: String::new(),
            status: "in_progress",
        };
        let fields = json!({ "output_index": index, "item": item.to_json() });
        self.items.push(item);
        self.emit("response.output_item.added", fields, out);
        index
    }

    fn emit_part(&mut self, index: usize, stage: &str, out: &mut Vec<Sse>) {
        let item = &self.items[index];
        let (kind, position) = part_names(&item.kind);
        let mut fields = json!({
            "item_id": item.id,
            "output_index": index,
            "part": item.part(),
        });
        fields[position] = json!(0);
        self.emit(&format!("response.{kind}.{stage}"), fields, out);
    }

    fn emit_text(&mut self, index: usize, delta: Option<&str>, out: &mut Vec<Sse>) {
        let item = &self.items[index];
        let mut fields = json!({ "item_id": item.id, "output_index": index });
        let (kind, whole) = match item.kind {
            Kind::Message => {
                fields["logprobs"] = json!([]);
                ("output_text", "text")
            }
            Kind::Refusal => ("refusal", "refusal"),
            _ => ("reasoning_summary_text", "text"),
        };
        let (field, text, stage) = match delta {
            Some(delta) => ("delta", delta, "delta"),
            None => (whole, item.text.as_str(), "done"),
        };
        fields[part_names(&item.kind).1] = json!(0);
        fields[field] = json!(text);
        self.emit(&format!("response.{kind}.{stage}"), fields, out);
    }

    fn text(&mut self, kind: Kind, delta: &str, out: &mut Vec<Sse>) {
        if delta.is_empty() {
            return;
        }
        let open = self
            .open
            .filter(|index| discriminant(&self.items[*index].kind) == discriminant(&kind));
        let index = match open {
            Some(index) => index,
            None => {
                self.close_open("completed", out);
                let index = self.add(kind, out);
                self.emit_part(index, "added", out);
                self.open = Some(index);
                index
            }
        };
        self.items[index].text.push_str(delta);
        self.emit_text(index, Some(delta), out);
    }

    fn image(&mut self, mime: &str, data: &str, out: &mut Vec<Sse>) {
        if data.is_empty() || write_image("", "", mime, None).is_none() {
            return;
        }
        self.close_open("completed", out);
        let kind = Kind::Image {
            mime: mime.into(),
            data: data.into(),
        };
        let index = self.add(kind, out);
        let fields = json!({ "item_id": self.items[index].id, "output_index": index });
        for stage in ["in_progress", "generating"] {
            let kind = format!("response.image_generation_call.{stage}");
            self.emit(&kind, fields.clone(), out);
        }
        self.close(index, "completed", out);
    }

    fn sign(&mut self, signature: &Signature, out: &mut Vec<Sse>) {
        let open = self
            .open
            .filter(|index| matches!(self.items[*index].kind, Kind::Reasoning { .. }));
        let index = match open {
            Some(index) => index,
            None => {
                self.close_open("completed", out);
                self.add(Kind::Reasoning { signature: None }, out)
            }
        };
        self.items[index].kind = Kind::Reasoning {
            signature: Some(match signature.for_provider(FORMAT) {
                Some(own) => split_signature(own).1.into(),
                None => signature.to_wire(FORMAT),
            }),
        };
        self.open = None;
        self.close(index, "completed", out);
    }

    fn close_open(&mut self, status: &'static str, out: &mut Vec<Sse>) {
        if let Some(index) = self.open.take() {
            self.close(index, status, out);
        }
    }

    fn close(&mut self, index: usize, status: &'static str, out: &mut Vec<Sse>) {
        self.items[index].status = status;
        let item = &self.items[index];
        if let Kind::Image { .. } = &item.kind {
            let fields = json!({ "item_id": item.id, "output_index": index });
            self.emit("response.image_generation_call.completed", fields, out);
        } else if let Kind::Call { name, .. } = &item.kind {
            let fields = json!({
                "item_id": item.id,
                "output_index": index,
                "name": name,
                "arguments": item.text,
            });
            self.emit("response.function_call_arguments.done", fields, out);
        } else if !item.text.is_empty() {
            self.emit_text(index, None, out);
            self.emit_part(index, "done", out);
        }
        let fields = json!({ "output_index": index, "item": self.items[index].to_json() });
        self.emit("response.output_item.done", fields, out);
    }

    fn call_arguments(&mut self, index: usize, delta: &str, out: &mut Vec<Sse>) {
        self.items[index].text.push_str(delta);
        let fields = json!({
            "item_id": self.items[index].id,
            "output_index": index,
            "delta": delta,
        });
        self.emit("response.function_call_arguments.delta", fields, out);
    }

    fn open_calls(&self) -> Vec<usize> {
        (0..self.items.len())
            .filter(|index| {
                let item = &self.items[*index];
                matches!(item.kind, Kind::Call { .. }) && item.status == "in_progress"
            })
            .collect()
    }

    fn finish(
        &mut self,
        reason: StopReason,
        detail: Option<&str>,
        usage: Option<&Usage>,
        out: &mut Vec<Sse>,
    ) {
        if let (StopReason::ContentFilter, Some(detail)) = (reason, detail) {
            self.text(Kind::Refusal, detail, out);
        }
        let cause = match reason {
            StopReason::Length => Some("max_output_tokens"),
            StopReason::ContentFilter => Some("content_filter"),
            StopReason::End | StopReason::StopSequence | StopReason::ToolCalls => None,
        };
        let status = if cause.is_some() {
            "incomplete"
        } else {
            "completed"
        };
        self.close_open(status, out);
        for index in self.open_calls() {
            if cause.is_none() && self.items[index].text.is_empty() {
                self.call_arguments(index, "{}", out);
            }
            let whole = serde_json::from_str::<Value>(&self.items[index].text).is_ok();
            let status = if whole { "completed" } else { status };
            self.close(index, status, out);
        }
        let mut response = self.response(status);
        response["usage"] = json!(usage.map(write_usage));
        if let Some(cause) = cause {
            response["incomplete_details"] = json!({ "reason": cause });
        }
        self.end(response, out);
    }

    fn fail(&mut self, error: &Error, out: &mut Vec<Sse>) {
        self.close_open("incomplete", out);
        for index in self.open_calls() {
            self.items[index].status = "incomplete";
        }
        let mut response = self.response("failed");
        response["error"] = json!({ "code": failure_code(error), "message": error.message });
        self.end(response, out);
    }

    fn end(&mut self, response: Value, out: &mut Vec<Sse>) {
        self.finished = true;
        let status = response["status"].as_str().unwrap_or("failed");
        let kind = format!("response.{status}");
        self.emit(&kind, json!({ "response": &response }), out);
        self.last = response;
    }
}

impl StreamWriter for Writer {
    fn write(&mut self, event: &Event) -> Vec<Sse> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        if let Event::Start { id, model } = event
            && !self.started
        {
            if id.starts_with("resp_") {
                self.id.clone_from(id);
            }
            if !model.is_empty() {
                self.model.clone_from(model);
            }
        }
        self.start(&mut out);
        match event {
            Event::Start { .. } => {}
            Event::Text(delta) => self.text(Kind::Message, delta, &mut out),
            Event::Reasoning(delta) => {
                self.text(Kind::Reasoning { signature: None }, delta, &mut out);
            }
            Event::ReasoningSignature(signature) => self.sign(signature, &mut out),
            Event::Media { mime, data } => self.image(mime, data, &mut out),
            Event::ToolCallStart {
                index,
                id,
                name,
                signature,
            } => {
                self.close_open("completed", &mut out);
                if let Some(signature) = signature.as_ref().filter(|s| s.origin != FORMAT) {
                    self.sign(&write_call_signature(id, signature), &mut out);
                }
                let kind = Kind::Call {
                    call_id: id.clone(),
                    name: name.clone(),
                };
                let item = self.add(kind, &mut out);
                self.calls.insert(*index, item);
            }
            Event::ToolCallArguments { index, delta } => {
                if let Some(item) = self.calls.get(index).copied()
                    && !delta.is_empty()
                {
                    self.call_arguments(item, delta, &mut out);
                }
            }
            Event::Finish {
                reason,
                detail,
                usage,
                ..
            } => self.finish(*reason, detail.as_deref(), usage.as_ref(), &mut out),
            Event::Error(error) => self.fail(error, &mut out),
        }
        out
    }
}

fn part_names(kind: &Kind) -> (&'static str, &'static str) {
    match kind {
        Kind::Reasoning { .. } => ("reasoning_summary_part", "summary_index"),
        _ => ("content_part", "content_index"),
    }
}

fn token() -> String {
    let random = || RandomState::new().hash_one(0u8);
    format!("{:016x}{:016x}", random(), random())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}
