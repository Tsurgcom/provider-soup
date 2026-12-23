//! OpenAI Chat Completions, the format most providers offer.
//!
//! Answers are read leniently, because compatible providers differ in many small ways, and
//! written exactly as OpenAI's reference describes.

use super::{Codec, Sse, StreamReader, StreamWriter, allows_strict};
use crate::config::Format;
use crate::error::Error;
use crate::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Map, Value, json};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

/// OpenAI Chat Completions, as the client's or the provider's side.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenaiChat;

impl Codec for OpenaiChat {
    fn format(&self) -> Format {
        Format::OpenaiChat
    }

    fn path(&self, _request: &Request) -> String {
        "/chat/completions".into()
    }

    fn read_request(&self, body: &Value) -> Result<Request, Error> {
        read_request(body)
    }

    fn write_request(&self, request: &Request) -> Result<Value, Error> {
        write_request(request)
    }

    fn strip_foreign(&self, body: &mut Value) {
        let messages = body.get_mut("messages").and_then(Value::as_array_mut);
        for message in messages.into_iter().flatten() {
            if let Some(fields) = message.as_object_mut() {
                strip_message(fields);
            }
        }
    }

    fn read_response(&self, body: &Value) -> Result<Vec<Event>, Error> {
        read_response(body)
    }

    fn write_response(&self, request: &Request, events: &[Event]) -> Value {
        write_response(request, events)
    }

    fn read_error(&self, status: u16, body: &[u8]) -> Error {
        let status = (status >= 400).then_some(status);
        let text = String::from_utf8_lossy(body);
        match serde_json::from_str::<Value>(&text) {
            Ok(value) => failure(status, &value),
            Err(_) => failure(status, &Value::String(text.into_owned())),
        }
    }

    fn write_error(&self, error: &Error) -> Value {
        let kind = match error.status {
            401 => "authentication_error",
            403 => "permission_error",
            429 => "rate_limit_error",
            400..=499 => "invalid_request_error",
            _ => "server_error",
        };
        json!({"error": {
            "message": error.message,
            "type": kind,
            "param": null,
            "code": error.code,
        }})
    }

    fn stream_reader(&self) -> Box<dyn StreamReader> {
        Box::new(Reader::default())
    }

    fn stream_writer(&self, request: &Request) -> Box<dyn StreamWriter> {
        let include_usage = request
            .extra
            .get("stream_options")
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Box::new(Writer {
            include_usage,
            id: String::new(),
            model: request.model.clone(),
            created: now(),
            thinking: String::new(),
            thoughts: 0,
            done: false,
        })
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs())
}

fn new_id(prefix: &str) -> String {
    format!(
        "{prefix}{:016x}",
        RandomState::new().build_hasher().finish()
    )
}

fn bad(field: &str, problem: &str) -> Error {
    Error::new(400, "invalid_request", format!("{field} {problem}"))
}

fn present<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|found| !found.is_null())
}

fn text_of<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

fn count(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|number| *number >= 0.0 && number.fract() == 0.0)
            .map(|number| number as u64)
    })
}

fn json_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn empty_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

fn own_signature(data: String) -> Signature {
    Signature {
        origin: Format::OpenaiChat,
        data,
    }
}

fn is_foreign(text: &str) -> bool {
    Signature::from_wire(Format::OpenaiChat, text).origin != Format::OpenaiChat
}

fn has_foreign_signature(item: &Value) -> bool {
    text_of(item, "signature").is_some_and(is_foreign)
}

fn strip_message(message: &mut Map<String, Value>) {
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for call in calls.into_iter().flatten() {
        if call_signature(call).as_deref().is_some_and(is_foreign)
            && let Some(call) = call.as_object_mut()
        {
            remove_nested(call, &["extra_content", "google", "thought_signature"]);
        }
    }
    let parts = message.get_mut("content").and_then(Value::as_array_mut);
    for part in parts.into_iter().flatten() {
        if has_foreign_signature(part)
            && let Some(part) = part.as_object_mut()
        {
            part.shift_remove("signature");
        }
    }
    let repeated = ["reasoning_content", "reasoning"].iter().any(|key| {
        message
            .get(*key)
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    });
    let Some(details) = message
        .get_mut("reasoning_details")
        .and_then(Value::as_array_mut)
    else {
        return;
    };
    let before = details.len();
    details.retain(|detail| {
        !has_foreign_signature(detail) || !repeated && text_of(detail, "text").is_some()
    });
    for detail in details.iter_mut() {
        if has_foreign_signature(detail)
            && let Some(detail) = detail.as_object_mut()
        {
            detail.shift_remove("signature");
        }
    }
    if before > 0 && details.is_empty() {
        message.shift_remove("reasoning_details");
    }
}

fn remove_nested(fields: &mut Map<String, Value>, path: &[&str]) {
    let Some((key, rest)) = path.split_first() else {
        return;
    };
    let emptied = match fields.get_mut(*key).and_then(Value::as_object_mut) {
        Some(inner) if !rest.is_empty() => {
            remove_nested(inner, rest);
            inner.is_empty()
        }
        _ => rest.is_empty(),
    };
    if emptied {
        fields.shift_remove(*key);
    }
}

fn read_request(body: &Value) -> Result<Request, Error> {
    let fields = body
        .as_object()
        .ok_or_else(|| bad("The request body", "must be a JSON object"))?;
    let mut request = Request {
        model: text_of(body, "model")
            .ok_or_else(|| bad("model", "must name a model"))?
            .into(),
        ..Request::default()
    };
    let mut allowed = None;
    let mut max_tokens = None;
    for (key, value) in fields {
        if value.is_null() {
            continue;
        }
        match key.as_str() {
            "model" | "messages" => {}
            "stream" => request.stream = boolean(key, value)?,
            "temperature" => request.temperature = Some(number(key, value)?),
            "top_p" => request.top_p = Some(number(key, value)?),
            "top_k" => request.top_k = Some(whole(key, value)?),
            "seed" => {
                let seed = value
                    .as_i64()
                    .ok_or_else(|| bad(key, "must be a whole number"))?;
                request.seed = Some(seed);
            }
            "presence_penalty" => request.presence_penalty = Some(number(key, value)?),
            "frequency_penalty" => request.frequency_penalty = Some(number(key, value)?),
            "max_completion_tokens" => request.max_output_tokens = Some(whole(key, value)?),
            "max_tokens" => max_tokens = Some(whole(key, value)?),
            "parallel_tool_calls" => request.parallel_tool_calls = Some(boolean(key, value)?),
            "reasoning_effort" => {
                let effort = value.as_str().ok_or_else(|| bad(key, "must be text"))?;
                request.reasoning_effort = Some(effort.into());
            }
            "stop" => request.stop = read_stop(value)?,
            "tools" => request.tools = read_tools(value)?,
            "tool_choice" => {
                let (choice, names) = read_tool_choice(value)?;
                request.tool_choice = Some(choice);
                allowed = names;
            }
            "response_format" if text_of(value, "type") == Some("json_schema") => {
                request.output_schema = Some(read_output_schema(value)?);
            }
            "response_format" if text_of(value, "type") == Some("json_object") => {
                request.output_schema = Some(OutputSchema {
                    name: "response".into(),
                    schema: present(value, "schema").cloned(),
                    strict: false,
                });
            }
            "response_format" if text_of(value, "type") == Some("text") => {}
            "n" if count(value) == Some(1) => {}
            "n" => return Err(bad(key, "must be 1 for this model")),
            "functions" | "function_call" => {
                return Err(bad(key, "is not supported; use tools and tool_choice"));
            }
            _ => {
                request.extra.insert(key.clone(), value.clone());
            }
        }
    }
    request.max_output_tokens = request.max_output_tokens.or(max_tokens);
    if let Some(names) = allowed {
        request.tools.retain(|tool| names.contains(&tool.name));
    }
    let messages = present(body, "messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("messages", "must be a list"))?;
    for (index, message) in messages.iter().enumerate() {
        read_message(&format!("messages[{index}]"), message, &mut request)?;
    }
    Ok(request)
}

fn boolean(field: &str, value: &Value) -> Result<bool, Error> {
    value
        .as_bool()
        .ok_or_else(|| bad(field, "must be true or false"))
}

fn number(field: &str, value: &Value) -> Result<f64, Error> {
    value.as_f64().ok_or_else(|| bad(field, "must be a number"))
}

fn whole(field: &str, value: &Value) -> Result<u64, Error> {
    count(value).ok_or_else(|| bad(field, "must be a whole number"))
}

fn read_stop(value: &Value) -> Result<Vec<String>, Error> {
    let wrong = || bad("stop", "must be text or a list of text");
    match value {
        Value::String(text) => Ok(vec![text.clone()]),
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_str().map(String::from).ok_or_else(wrong))
            .collect(),
        _ => Err(wrong()),
    }
}

fn read_tools(value: &Value) -> Result<Vec<Tool>, Error> {
    let items = value
        .as_array()
        .ok_or_else(|| bad("tools", "must be a list"))?;
    let mut tools = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let field = format!("tools[{index}]");
        let function = present(item, "function").ok_or_else(|| {
            bad(
                &field,
                "must have a function; other kinds of tool do not work with this model",
            )
        })?;
        tools.push(Tool {
            name: text_of(function, "name")
                .ok_or_else(|| bad(&format!("{field}.function.name"), "is missing"))?
                .into(),
            description: text_of(function, "description").map(String::from),
            parameters: present(function, "parameters")
                .cloned()
                .unwrap_or_else(empty_schema),
            strict: function.get("strict").and_then(Value::as_bool),
        });
    }
    Ok(tools)
}

fn read_tool_choice(value: &Value) -> Result<(ToolChoice, Option<Vec<String>>), Error> {
    let wrong = || {
        bad(
            "tool_choice",
            "must be none, auto, required or one function tool",
        )
    };
    let mode = |name: &str| match name {
        "auto" => Some(ToolChoice::Auto),
        "none" => Some(ToolChoice::None),
        "required" | "any" => Some(ToolChoice::Required),
        _ => None,
    };
    if let Some(name) = value.as_str() {
        return Ok((mode(name).ok_or_else(wrong)?, None));
    }
    if let Some(name) = value.get("function").and_then(|f| text_of(f, "name")) {
        return Ok((ToolChoice::Named(name.into()), None));
    }
    if let Some(allowed) = present(value, "allowed_tools") {
        let choice = text_of(allowed, "mode").and_then(mode).ok_or_else(wrong)?;
        let names = allowed
            .get("tools")
            .and_then(Value::as_array)
            .ok_or_else(wrong)?
            .iter()
            .map(|tool| {
                tool.get("function")
                    .and_then(|function| text_of(function, "name"))
                    .map(String::from)
                    .ok_or_else(wrong)
            })
            .collect::<Result<_, _>>()?;
        return Ok((choice, Some(names)));
    }
    let choice = text_of(value, "type").and_then(mode).ok_or_else(wrong)?;
    Ok((choice, None))
}

fn read_output_schema(value: &Value) -> Result<OutputSchema, Error> {
    let format = present(value, "json_schema").unwrap_or(value);
    Ok(OutputSchema {
        name: text_of(format, "name").unwrap_or("response").into(),
        schema: Some(
            present(format, "schema")
                .ok_or_else(|| bad("response_format.json_schema.schema", "is missing"))?
                .clone(),
        ),
        strict: format
            .get("strict")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn read_message(field: &str, message: &Value, request: &mut Request) -> Result<(), Error> {
    let role = message.get("role").and_then(Value::as_str).unwrap_or("");
    let content = message.get("content").unwrap_or(&Value::Null);
    let content_field = format!("{field}.content");
    let mut parts = Vec::new();
    match role {
        "system" | "developer" => {
            read_content(&content_field, content, &mut parts)?;
            let text = join_text(&parts, "\n")
                .ok_or_else(|| bad(&content_field, "must be text in a system message"))?;
            if text.is_empty() {
                return Ok(());
            }
            if request.messages.is_empty() {
                request.system.push(text);
            } else {
                request.messages.push(Message {
                    role: Role::Developer,
                    parts: vec![Part::Text(text)],
                });
            }
            return Ok(());
        }
        "tool" => {
            let id = text_of(message, "tool_call_id")
                .ok_or_else(|| bad(&format!("{field}.tool_call_id"), "is missing"))?;
            read_content(&content_field, content, &mut parts)?;
            let result = Part::ToolResult {
                id: id.into(),
                content: parts,
                is_error: false,
            };
            match request.messages.last_mut() {
                Some(last)
                    if last
                        .parts
                        .iter()
                        .all(|part| matches!(part, Part::ToolResult { .. })) =>
                {
                    last.parts.push(result);
                }
                _ => request.messages.push(Message {
                    role: Role::User,
                    parts: vec![result],
                }),
            }
            return Ok(());
        }
        "user" => read_content(&content_field, content, &mut parts)?,
        "assistant" => {
            for (text, signature) in read_reasoning(message) {
                parts.push(Part::Reasoning {
                    text,
                    signature: signature
                        .map(|text| Signature::from_wire(Format::OpenaiChat, &text)),
                });
            }
            read_content(&content_field, content, &mut parts)?;
            parts.extend(image_urls(message).map(|url| media(url, None, None)));
            if let Some(refusal) = text_of(message, "refusal") {
                parts.push(Part::Text(refusal.into()));
            }
            if present(message, "function_call").is_some() {
                return Err(bad(
                    &format!("{field}.function_call"),
                    "is not supported; use tool_calls",
                ));
            }
            read_calls(field, message, &mut parts)?;
        }
        "function" => {
            return Err(bad(
                &format!("{field}.role"),
                "function is not supported; use tool",
            ));
        }
        _ => {
            return Err(bad(
                &format!("{field}.role"),
                "must be system, developer, user, assistant or tool",
            ));
        }
    }
    if !parts.is_empty() {
        request.messages.push(Message {
            role: if role == "user" {
                Role::User
            } else {
                Role::Assistant
            },
            parts,
        });
    }
    Ok(())
}

fn read_calls(field: &str, message: &Value, parts: &mut Vec<Part>) -> Result<(), Error> {
    let Some(calls) = present(message, "tool_calls") else {
        return Ok(());
    };
    let calls = calls
        .as_array()
        .ok_or_else(|| bad(&format!("{field}.tool_calls"), "must be a list"))?;
    for (index, call) in calls.iter().enumerate() {
        let field = format!("{field}.tool_calls[{index}]");
        let function = present(call, "function")
            .ok_or_else(|| bad(&format!("{field}.function"), "is missing"))?;
        let arguments = function.get("arguments").map(json_text).unwrap_or_default();
        parts.push(Part::ToolCall {
            id: text_of(call, "id")
                .ok_or_else(|| bad(&format!("{field}.id"), "is missing"))?
                .into(),
            name: text_of(function, "name")
                .ok_or_else(|| bad(&format!("{field}.function.name"), "is missing"))?
                .into(),
            arguments: or_empty_object(&arguments),
            signature: call_signature(call)
                .map(|text| Signature::from_wire(Format::OpenaiChat, &text)),
        });
    }
    Ok(())
}

fn image_urls(message: &Value) -> impl Iterator<Item = &str> {
    message
        .get("images")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|image| text_of(image.get("image_url")?, "url"))
}

fn or_empty_object(arguments: &str) -> String {
    if arguments.trim().is_empty() {
        "{}".into()
    } else {
        arguments.into()
    }
}

fn call_signature(call: &Value) -> Option<String> {
    call.pointer("/extra_content/google/thought_signature")
        .and_then(Value::as_str)
        .map(String::from)
}

fn read_content(field: &str, content: &Value, parts: &mut Vec<Part>) -> Result<(), Error> {
    match content {
        Value::Null => {}
        Value::String(text) => push_text(text, parts),
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                read_part(&format!("{field}[{index}]"), item, parts)?;
            }
        }
        _ => return Err(bad(field, "must be text or a list of parts")),
    }
    Ok(())
}

fn push_text(text: &str, parts: &mut Vec<Part>) {
    if !text.is_empty() {
        parts.push(Part::Text(text.into()));
    }
}

fn read_part(field: &str, item: &Value, parts: &mut Vec<Part>) -> Result<(), Error> {
    if let Some(text) = item.as_str() {
        push_text(text, parts);
        return Ok(());
    }
    match item.get("type").and_then(Value::as_str).unwrap_or("") {
        "text" | "input_text" | "output_text" => {
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| bad(&format!("{field}.text"), "must be text"))?;
            push_text(text, parts);
        }
        "refusal" => push_text(text_of(item, "refusal").unwrap_or(""), parts),
        "thinking" => parts.push(Part::Reasoning {
            text: thinking_text(item),
            signature: text_of(item, "signature")
                .map(|text| Signature::from_wire(Format::OpenaiChat, text)),
        }),
        "image_url" => {
            let image = item.get("image_url").unwrap_or(&Value::Null);
            let url = image
                .as_str()
                .or_else(|| text_of(image, "url"))
                .ok_or_else(|| bad(&format!("{field}.image_url.url"), "is missing"))?;
            parts.push(media(url, None, text_of(image, "detail")));
        }
        "input_audio" => {
            let audio = item.get("input_audio").unwrap_or(&Value::Null);
            let data = text_of(audio, "data")
                .ok_or_else(|| bad(&format!("{field}.input_audio.data"), "is missing"))?;
            let format = text_of(audio, "format")
                .ok_or_else(|| bad(&format!("{field}.input_audio.format"), "is missing"))?;
            parts.push(Part::Media {
                mime: match format {
                    "mp3" => "audio/mpeg".into(),
                    other => format!("audio/{other}"),
                },
                data: data.into(),
                name: None,
                detail: None,
            });
        }
        "file" => {
            let file = item.get("file").unwrap_or(&Value::Null);
            let data = text_of(file, "file_data").ok_or_else(|| {
                bad(
                    &format!("{field}.file.file_data"),
                    "is missing; uploaded file IDs do not work with this model",
                )
            })?;
            let name = text_of(file, "filename");
            parts.push(if data.contains(':') {
                media(data, name, None)
            } else {
                Part::Media {
                    mime: "application/pdf".into(),
                    data: data.into(),
                    name: name.map(String::from),
                    detail: None,
                }
            });
        }
        _ => {
            return Err(bad(
                &format!("{field}.type"),
                "must be text, image_url, input_audio or file",
            ));
        }
    }
    Ok(())
}

fn inline_data(url: &str) -> Option<(String, String)> {
    let (head, data) = url.strip_prefix("data:")?.split_once(',')?;
    let mime = match head.strip_suffix(";base64")?.split(';').next() {
        Some(mime) if !mime.is_empty() => mime,
        _ => "application/octet-stream",
    };
    Some((mime.into(), data.into()))
}

fn media(url: &str, name: Option<&str>, detail: Option<&str>) -> Part {
    let name = name.map(String::from);
    let detail = detail.map(String::from);
    match inline_data(url) {
        Some((mime, data)) => Part::Media {
            mime,
            data,
            name,
            detail,
        },
        None => Part::MediaUrl {
            mime: None,
            url: url.into(),
            name,
            detail,
        },
    }
}

fn thinking_text(item: &Value) -> String {
    match item.get("thinking") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(pieces)) => pieces
            .iter()
            .filter_map(|piece| piece.as_str().or_else(|| text_of(piece, "text")))
            .collect(),
        _ => String::new(),
    }
}

fn read_reasoning(message: &Value) -> Vec<(String, Option<String>)> {
    let mut found: Vec<(String, Option<String>)> = message
        .get("reasoning_details")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|detail| {
            let text = text_of(detail, "text")
                .or_else(|| text_of(detail, "summary"))
                .unwrap_or("");
            let signature = text_of(detail, "signature").map(String::from);
            (!text.is_empty() || signature.is_some()).then(|| (text.into(), signature))
        })
        .collect();
    let plain = text_of(message, "reasoning_content").or_else(|| text_of(message, "reasoning"));
    if let Some(plain) = plain
        && found.iter().all(|(text, _)| text.is_empty())
    {
        match found.first_mut() {
            Some(first) => first.0 = plain.into(),
            None => found.push((plain.into(), None)),
        }
    }
    found
}

fn join_text(parts: &[Part], separator: &str) -> Option<String> {
    parts
        .iter()
        .map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(|texts| texts.join(separator))
}

fn write_request(request: &Request) -> Result<Value, Error> {
    let mut conversation = Conversation::default();
    if !request.system.is_empty() {
        let text = request.system.join("\n\n");
        conversation
            .messages
            .push(json!({"role": "system", "content": text}));
    }
    let mut rest = request.messages.as_slice();
    while let Some(message) = rest.first() {
        let mut length = 1;
        match message.role {
            Role::User => conversation.user(message)?,
            Role::Developer => conversation.developer(message)?,
            Role::Assistant => {
                length += rest
                    .windows(2)
                    .take_while(|pair| pair[1].role == Role::Assistant && calls_tools(&pair[0]))
                    .count();
                conversation.assistant(&rest[..length])?;
            }
        }
        rest = &rest[length..];
    }
    conversation.end_turn();

    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("messages".into(), Value::Array(conversation.messages));
    if !request.tools.is_empty() {
        body.insert(
            "tools".into(),
            request.tools.iter().map(write_tool).collect(),
        );
        if let Some(choice) = &request.tool_choice {
            body.insert(
                "tool_choice".into(),
                match choice {
                    ToolChoice::Auto => json!("auto"),
                    ToolChoice::None => json!("none"),
                    ToolChoice::Required => json!("required"),
                    ToolChoice::Named(name) => {
                        json!({"type": "function", "function": {"name": name}})
                    }
                },
            );
        }
        if let Some(parallel) = request.parallel_tool_calls {
            body.insert("parallel_tool_calls".into(), json!(parallel));
        }
    }
    if let Some(limit) = request.max_output_tokens {
        body.insert("max_tokens".into(), json!(limit));
    }
    if let Some(temperature) = request.temperature {
        body.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_p) = request.top_p {
        body.insert("top_p".into(), json!(top_p));
    }
    if let Some(penalty) = request.presence_penalty {
        body.insert("presence_penalty".into(), json!(penalty));
    }
    if let Some(penalty) = request.frequency_penalty {
        body.insert("frequency_penalty".into(), json!(penalty));
    }
    if let Some(seed) = request.seed {
        body.insert("seed".into(), json!(seed));
    }
    if !request.stop.is_empty() {
        body.insert("stop".into(), json!(request.stop));
    }
    if let Some(effort) = &request.reasoning_effort {
        body.insert("reasoning_effort".into(), json!(effort));
    }
    if let Some(output) = &request.output_schema {
        body.insert(
            "response_format".into(),
            match &output.schema {
                Some(schema) => json!({"type": "json_schema", "json_schema": {
                    "name": output.name,
                    "schema": schema,
                    "strict": output.strict && allows_strict(schema),
                }}),
                None => json!({"type": "json_object"}),
            },
        );
    }
    if request.stream {
        body.insert("stream".into(), json!(true));
        body.insert("stream_options".into(), json!({"include_usage": true}));
    }
    Ok(Value::Object(body))
}

fn write_tool(tool: &Tool) -> Value {
    let mut function = Map::new();
    function.insert("name".into(), json!(tool.name));
    if let Some(description) = &tool.description {
        function.insert("description".into(), json!(description));
    }
    let parameters = if tool.parameters.is_null() {
        empty_schema()
    } else {
        tool.parameters.clone()
    };
    let strict = tool
        .strict
        .map(|strict| strict && allows_strict(&parameters));
    function.insert("parameters".into(), parameters);
    if let Some(strict) = strict {
        function.insert("strict".into(), json!(strict));
    }
    json!({"type": "function", "function": function})
}

fn calls_tools(message: &Message) -> bool {
    message
        .parts
        .iter()
        .any(|part| matches!(part, Part::ToolCall { .. }))
}

#[derive(Default)]
struct Conversation {
    messages: Vec<Value>,
    held: Vec<Value>,
    parts: Vec<Value>,
}

impl Conversation {
    fn end_message(&mut self) {
        if self.parts.is_empty() {
            return;
        }
        let parts = std::mem::take(&mut self.parts);
        let texts: Option<Vec<&str>> = parts
            .iter()
            .map(|part| part.get("text").and_then(Value::as_str))
            .collect();
        let content = match texts {
            Some(texts) => json!(texts.join("\n")),
            None => Value::Array(parts),
        };
        self.held.push(json!({"role": "user", "content": content}));
    }

    fn end_turn(&mut self) {
        self.end_message();
        self.messages.append(&mut self.held);
    }

    fn attach(&mut self, label: String, mut attachments: Vec<Value>) {
        self.parts.push(json!({"type": "text", "text": label}));
        self.parts.append(&mut attachments);
    }

    fn user(&mut self, message: &Message) -> Result<(), Error> {
        let mut own = Vec::new();
        for part in &message.parts {
            match part {
                Part::ToolResult {
                    id,
                    content,
                    is_error,
                } => self.tool_result(id, content, *is_error)?,
                other => own.push(write_part(other)?),
            }
        }
        if !own.is_empty() {
            self.parts.append(&mut own);
            self.end_message();
        }
        Ok(())
    }

    fn tool_result(&mut self, id: &str, content: &[Part], is_error: bool) -> Result<(), Error> {
        let mut texts = Vec::new();
        let mut attachments = Vec::new();
        for piece in content {
            match piece {
                Part::Text(text) => texts.push(text.as_str()),
                other => attachments.push(write_part(other)?),
            }
        }
        let mut text = texts.join("\n");
        if !attachments.is_empty() {
            if text.is_empty() {
                text = "The result is attached to the next user message.".into();
            }
            self.attach(
                format!("Attached to the result of tool call {id}:"),
                attachments,
            );
        }
        if is_error {
            text = format!("Error: {text}");
        }
        self.messages
            .push(json!({"role": "tool", "tool_call_id": id, "content": text}));
        Ok(())
    }

    fn developer(&mut self, message: &Message) -> Result<(), Error> {
        self.end_message();
        let mut texts = Vec::new();
        let mut attachments = Vec::new();
        for part in &message.parts {
            match part {
                Part::Text(text) => texts.push(text.as_str()),
                other => attachments.push(write_part(other)?),
            }
        }
        if !texts.is_empty() {
            self.held
                .push(json!({"role": "system", "content": texts.join("\n")}));
        }
        if !attachments.is_empty() {
            self.attach("Attached to the instructions:".into(), attachments);
            self.end_message();
        }
        Ok(())
    }

    fn assistant(&mut self, group: &[Message]) -> Result<(), Error> {
        self.end_turn();
        let mut texts = Vec::new();
        let mut thoughts = Vec::new();
        let mut calls = Vec::new();
        let mut attachments = Vec::new();
        for message in group {
            let mut text = String::new();
            for part in &message.parts {
                match part {
                    Part::Text(piece) => text.push_str(piece),
                    Part::Reasoning { text, signature } => {
                        let signature = signature
                            .as_ref()
                            .and_then(|made| made.for_provider(Format::OpenaiChat));
                        if !text.is_empty() || signature.is_some() {
                            thoughts.push((text.as_str(), signature));
                        }
                    }
                    Part::ToolCall {
                        id,
                        name,
                        arguments,
                        signature,
                    } => {
                        let signature = signature
                            .as_ref()
                            .and_then(|made| made.for_provider(Format::OpenaiChat));
                        calls.push(write_call(id, name, arguments, signature));
                    }
                    other => attachments.push(write_part(other)?),
                }
            }
            if !text.is_empty() {
                texts.push(text);
            }
        }
        let mut text = texts.join("\n");
        if !attachments.is_empty() {
            if text.is_empty() && calls.is_empty() {
                text = "The answer is attached to the next user message.".into();
            }
            self.attach("Attached to your previous message:".into(), attachments);
        }
        if text.is_empty() && thoughts.is_empty() && calls.is_empty() {
            return Ok(());
        }
        let mut out = Map::new();
        out.insert("role".into(), json!("assistant"));
        let content = if text.is_empty() && !calls.is_empty() {
            Value::Null
        } else {
            json!(text)
        };
        out.insert("content".into(), content);
        write_thoughts(&thoughts, &mut out);
        if !calls.is_empty() {
            out.insert("tool_calls".into(), Value::Array(calls));
        }
        self.messages.push(Value::Object(out));
        Ok(())
    }
}

fn write_thoughts(thoughts: &[(&str, Option<&str>)], message: &mut Map<String, Value>) {
    let reasoning: String = thoughts.iter().map(|(text, _)| *text).collect();
    if !reasoning.is_empty() {
        message.insert("reasoning_content".into(), json!(reasoning));
    }
    if thoughts.iter().any(|(_, signature)| signature.is_some()) {
        let details = thoughts
            .iter()
            .enumerate()
            .map(|(index, (text, signature))| thought(index, text, *signature))
            .collect();
        message.insert("reasoning_details".into(), details);
    }
}

fn image_url(url: &str, detail: Option<&str>) -> Value {
    let mut image = json!({"url": url});
    if let Some(detail) = detail {
        image["detail"] = json!(detail);
    }
    json!({"type": "image_url", "image_url": image})
}

fn write_part(part: &Part) -> Result<Value, Error> {
    let cannot = |what: &str| Error::new(400, "unsupported_content", what);
    match part {
        Part::Text(text) => Ok(json!({"type": "text", "text": text})),
        Part::MediaUrl {
            mime, url, detail, ..
        } => match mime {
            Some(mime) if !mime.starts_with("image/") => Err(cannot(
                "This provider takes files only as inline data, not by URL",
            )),
            _ => Ok(image_url(url, detail.as_deref())),
        },
        Part::Media {
            mime,
            data,
            name,
            detail,
        } => {
            let url = format!("data:{mime};base64,{data}");
            if mime.starts_with("image/") {
                return Ok(image_url(&url, detail.as_deref()));
            }
            let audio = match mime.as_str() {
                "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
                "audio/mpeg" | "audio/mp3" => Some("mp3"),
                _ => None,
            };
            if let Some(format) = audio {
                return Ok(json!({
                    "type": "input_audio",
                    "input_audio": {"data": data, "format": format},
                }));
            }
            if mime.starts_with("audio/") || mime.starts_with("video/") {
                return Err(cannot(&format!("This provider does not take {mime}")));
            }
            let extension = match mime.as_str() {
                "application/pdf" => "pdf",
                "application/json" => "json",
                _ if mime.starts_with("text/") => "txt",
                _ => "bin",
            };
            let name = name.clone().unwrap_or_else(|| format!("file.{extension}"));
            Ok(json!({"type": "file", "file": {"filename": name, "file_data": url}}))
        }
        Part::Reasoning { .. } | Part::ToolCall { .. } | Part::ToolResult { .. } => Err(cannot(
            "Thinking, tool calls and tool results are in a message that cannot hold them",
        )),
    }
}

fn write_call(id: &str, name: &str, arguments: &str, signature: Option<&str>) -> Value {
    let mut call = json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": or_empty_object(arguments)},
    });
    if let Some(signature) = signature {
        call["extra_content"] = signed(signature);
    }
    call
}

fn signed(signature: &str) -> Value {
    json!({"google": {"thought_signature": signature}})
}

fn read_response(body: &Value) -> Result<Vec<Event>, Error> {
    if is_failure(body) {
        return Err(failure(None, body));
    }
    let choice = first_choice(body).ok_or_else(|| {
        Error::new(
            502,
            "invalid_response",
            "The provider's answer has no choices",
        )
    })?;
    let message = present(choice, "message")
        .or_else(|| present(choice, "delta"))
        .ok_or_else(|| {
            Error::new(
                502,
                "invalid_response",
                "The provider's answer has no message",
            )
        })?;
    let mut reader = Reader::default();
    let mut events = Vec::new();
    reader.start(body, &mut events);
    reader.read_choice(choice, message, &mut events)?;
    reader.usage = read_usage(body).or_else(|| read_usage(choice));
    reader.reason.get_or_insert(StopReason::End);
    events.extend(reader.finish());
    match events.pop() {
        Some(Event::Error(error)) => Err(error),
        Some(last) => {
            events.push(last);
            Ok(events)
        }
        None => Ok(events),
    }
}

fn first_choice(body: &Value) -> Option<&Value> {
    body.get("choices")?
        .as_array()?
        .iter()
        .find(|choice| choice.get("index").and_then(count).unwrap_or(0) == 0)
}

fn read_usage(holder: &Value) -> Option<Usage> {
    let usage = present(holder, "usage")?;
    let at = |path: &str| usage.pointer(path).and_then(count).unwrap_or(0);
    let prompt = at("/prompt_tokens");
    let completion = at("/completion_tokens");
    if prompt == 0 && completion == 0 {
        return None;
    }
    let cache_read = [
        "/prompt_tokens_details/cached_tokens",
        "/prompt_cache_hit_tokens",
        "/cached_tokens",
    ]
    .into_iter()
    .map(at)
    .max()
    .unwrap_or(0);
    let cache_write = at("/prompt_tokens_details/cache_write_tokens");
    let reasoning = at("/completion_tokens_details/reasoning_tokens").max(at("/reasoning_tokens"));
    let apart = prompt.saturating_add(completion).saturating_add(reasoning);
    let output = if reasoning > 0 && at("/total_tokens") >= apart {
        completion.saturating_add(reasoning)
    } else {
        completion.max(reasoning)
    };
    Some(Usage {
        input: prompt.max(cache_read.saturating_add(cache_write)),
        cache_read,
        cache_write,
        output,
        reasoning,
    })
}

fn write_usage(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.input,
        "completion_tokens": usage.output,
        "total_tokens": usage.input.saturating_add(usage.output),
        "prompt_tokens_details": {
            "cached_tokens": usage.cache_read,
            "cache_write_tokens": usage.cache_write,
        },
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning},
    })
}

fn read_reason(reason: &str) -> Option<StopReason> {
    match reason {
        "error" | "aborted" | "insufficient_system_resource" | "network_error" => None,
        "length" | "max_tokens" | "model_length" => Some(StopReason::Length),
        "tool_calls" | "tool_use" | "function_call" => Some(StopReason::ToolCalls),
        "content_filter" | "sensitive" | "safety" => Some(StopReason::ContentFilter),
        "stop_sequence" => Some(StopReason::StopSequence),
        _ => Some(StopReason::End),
    }
}

fn matched_stop(choice: &Value) -> Option<String> {
    let kinds = [
        "stop",
        "end_turn",
        "eos",
        "eos_token",
        "stop_sequence",
        "length",
        "max_tokens",
        "tool_calls",
        "tool_use",
    ];
    text_of(choice, "stop_reason")
        .filter(|matched| !kinds.contains(matched))
        .map(String::from)
}

fn write_reason(reason: StopReason) -> &'static str {
    match reason {
        StopReason::End | StopReason::StopSequence => "stop",
        StopReason::Length => "length",
        StopReason::ToolCalls => "tool_calls",
        StopReason::ContentFilter => "content_filter",
    }
}

#[derive(Default)]
struct Reader {
    started: bool,
    done: bool,
    produced: bool,
    reason: Option<StopReason>,
    stop_sequence: Option<String>,
    usage: Option<Usage>,
    calls: Vec<Call>,
    named: usize,
}

#[derive(Default)]
struct Call {
    key: Option<u64>,
    id: Option<String>,
    name: String,
    arguments: String,
    index: Option<usize>,
}

impl Call {
    fn is_complete(&self) -> bool {
        serde_json::from_str::<Map<String, Value>>(&self.arguments).is_ok()
    }
}

impl Reader {
    fn start(&mut self, chunk: &Value, out: &mut Vec<Event>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push(Event::Start {
            id: text_of(chunk, "id").map_or_else(|| new_id("chatcmpl-"), String::from),
            model: text_of(chunk, "model").unwrap_or("").into(),
        });
    }

    fn read_choice(
        &mut self,
        choice: &Value,
        message: &Value,
        out: &mut Vec<Event>,
    ) -> Result<(), Error> {
        if has_error(choice) {
            return Err(failure(None, choice));
        }
        let before = out.len();
        for (text, signature) in read_reasoning(message) {
            if !text.is_empty() {
                out.push(Event::Reasoning(text));
            }
            out.extend(signature.map(|data| Event::ReasoningSignature(own_signature(data))));
        }
        read_answer(message.get("content").unwrap_or(&Value::Null), out);
        out.extend(image_urls(message).filter_map(read_image));
        if let Some(refusal) = text_of(message, "refusal") {
            out.push(Event::Text(refusal.into()));
        }
        let mut seen = Vec::new();
        match message.get("tool_calls") {
            Some(Value::Array(pieces)) => {
                for piece in pieces {
                    self.read_call(piece, &mut seen, out);
                }
            }
            Some(piece @ Value::Object(_)) => self.read_call(piece, &mut seen, out),
            _ => {}
        }
        if let Some(function) = present(message, "function_call") {
            self.read_call(&json!({"function": function}), &mut seen, out);
        }
        self.produced |= out.len() > before;
        if let Some(reason) = text_of(choice, "finish_reason") {
            self.reason = Some(read_reason(reason).ok_or_else(|| {
                Error::new(
                    502,
                    "provider_error",
                    format!("The provider stopped before finishing its answer ({reason})"),
                )
            })?);
            if self.reason == Some(StopReason::End) {
                self.stop_sequence = matched_stop(choice);
            }
        }
        Ok(())
    }

    fn read_call(&mut self, piece: &Value, seen: &mut Vec<usize>, out: &mut Vec<Event>) {
        let function = piece.get("function").unwrap_or(&Value::Null);
        let key = piece.get("index").and_then(count);
        let id = text_of(piece, "id");
        let name = text_of(function, "name");
        let arguments = function.get("arguments").map(json_text).unwrap_or_default();
        if key.is_none() && id.is_none() && name.is_none() && arguments.is_empty() {
            return;
        }
        let position = self
            .find_call(key, id, name, &arguments)
            .filter(|position| name.is_none() || !seen.contains(position))
            .unwrap_or_else(|| {
                self.calls.push(Call {
                    key,
                    ..Call::default()
                });
                self.calls.len() - 1
            });
        seen.push(position);
        let call = &mut self.calls[position];
        call.key = call.key.or(key);
        if call.id.is_none() {
            call.id = id.map(String::from);
        }
        let resent = name.is_some() && call.arguments == arguments && call.is_complete();
        if !resent {
            call.arguments.push_str(&arguments);
        }
        match (call.index, name) {
            (Some(index), _) => {
                if !resent && !arguments.is_empty() {
                    out.push(Event::ToolCallArguments {
                        index,
                        delta: arguments,
                    });
                }
            }
            (None, Some(name)) => {
                let index = self.named;
                self.named += 1;
                call.index = Some(index);
                call.name = name.into();
                let id = call.id.clone().unwrap_or_else(|| new_id("call_"));
                out.push(Event::ToolCallStart {
                    index,
                    id,
                    name: name.into(),
                    signature: call_signature(piece).map(own_signature),
                });
                if !call.arguments.is_empty() {
                    out.push(Event::ToolCallArguments {
                        index,
                        delta: call.arguments.clone(),
                    });
                }
            }
            (None, None) => {}
        }
    }

    fn find_call(
        &self,
        key: Option<u64>,
        id: Option<&str>,
        name: Option<&str>,
        arguments: &str,
    ) -> Option<usize> {
        let last = self.calls.len().checked_sub(1);
        let by_id = || {
            id.and_then(|id| {
                self.calls
                    .iter()
                    .rposition(|call| call.id.as_deref() == Some(id))
            })
        };
        let position = match (key, id) {
            (Some(key), _) => self
                .calls
                .iter()
                .rposition(|call| call.key == Some(key))
                .or_else(|| {
                    name.is_none()
                        .then(|| {
                            by_id().or_else(|| last.filter(|last| self.calls[*last].key.is_none()))
                        })
                        .flatten()
                }),
            (None, Some(_)) => by_id().or_else(|| name.is_none().then_some(last).flatten()),
            (None, None) => last,
        }?;
        let call = &self.calls[position];
        let another = name.is_some_and(|name| match (id, call.id.as_deref()) {
            (Some(id), Some(known)) => id != known,
            _ => {
                !call.name.is_empty()
                    && (call.name != name
                        || !arguments.is_empty()
                            && call.arguments != arguments
                            && call.is_complete())
            }
        });
        (!another).then_some(position)
    }

    fn fail(&mut self, error: Error) -> Vec<Event> {
        self.done = true;
        vec![Event::Error(error)]
    }

    fn finish(&mut self) -> Vec<Event> {
        if self.done {
            return Vec::new();
        }
        let Some(reason) = self.reason else {
            return self.fail(Error::new(
                502,
                "incomplete_response",
                "The provider's answer was cut short",
            ));
        };
        if self
            .calls
            .iter()
            .any(|call| call.index.is_none() && !call.arguments.is_empty())
        {
            return self.fail(Error::new(
                502,
                "invalid_response",
                "The provider sent a tool call without a name",
            ));
        }
        self.done = true;
        let mut out = Vec::new();
        self.start(&Value::Null, &mut out);
        for call in &self.calls {
            if let Some(index) = call.index
                && call.arguments.trim().is_empty()
            {
                out.push(Event::ToolCallArguments {
                    index,
                    delta: "{}".into(),
                });
            }
        }
        out.push(Event::Finish {
            reason: match reason {
                StopReason::End | StopReason::StopSequence if self.named > 0 => {
                    StopReason::ToolCalls
                }
                StopReason::ToolCalls if self.named == 0 => StopReason::End,
                StopReason::End if self.stop_sequence.is_some() => StopReason::StopSequence,
                other => other,
            },
            stop_sequence: self.stop_sequence.take(),
            detail: None,
            usage: self.usage,
        });
        out
    }
}

impl StreamReader for Reader {
    fn read(&mut self, sse: &Sse) -> Vec<Event> {
        let data = sse.data.trim();
        if self.done || data.is_empty() {
            return Vec::new();
        }
        if data == "[DONE]" {
            return self.finish();
        }
        let named_error = sse.event.as_deref() == Some("error");
        let chunk = match serde_json::from_str::<Value>(data) {
            Ok(chunk) => chunk,
            Err(_) if named_error => {
                return self.fail(failure(None, &Value::String(data.into())));
            }
            Err(_) => {
                return self.fail(Error::new(
                    502,
                    "invalid_response",
                    "The provider sent part of its answer in a form that could not be read",
                ));
            }
        };
        if named_error || is_failure(&chunk) {
            return self.fail(failure(None, &chunk));
        }
        let mut out = Vec::new();
        let choice = first_choice(&chunk);
        if let Some(usage) = read_usage(&chunk).or_else(|| choice.and_then(read_usage)) {
            self.usage = Some(usage);
        }
        if let Some(choice) = choice {
            self.start(&chunk, &mut out);
            let message = present(choice, "delta")
                .or_else(|| present(choice, "message").filter(|_| !self.produced))
                .unwrap_or(&Value::Null);
            if let Err(error) = self.read_choice(choice, message, &mut out) {
                out.extend(self.fail(error));
            }
        }
        out
    }

    fn end(&mut self) -> Vec<Event> {
        self.finish()
    }
}

fn read_answer(content: &Value, out: &mut Vec<Event>) {
    match content {
        Value::String(text) if !text.is_empty() => out.push(Event::Text(text.clone())),
        Value::Array(items) => {
            for item in items {
                if text_of(item, "type") == Some("thinking") {
                    let text = thinking_text(item);
                    if !text.is_empty() {
                        out.push(Event::Reasoning(text));
                    }
                    if let Some(signature) = text_of(item, "signature") {
                        out.push(Event::ReasoningSignature(own_signature(signature.into())));
                    }
                } else if text_of(item, "type") == Some("image_url") {
                    let url = item
                        .get("image_url")
                        .and_then(|image| image.as_str().or_else(|| text_of(image, "url")));
                    out.extend(url.and_then(read_image));
                } else if let Some(text) = item
                    .as_str()
                    .or_else(|| text_of(item, "text"))
                    .or_else(|| text_of(item, "refusal"))
                {
                    out.push(Event::Text(text.into()));
                }
            }
        }
        _ => {}
    }
}

fn read_image(url: &str) -> Option<Event> {
    inline_data(url).map(|(mime, data)| Event::Media { mime, data })
}

fn write_image(mime: &str, data: &str) -> Option<Value> {
    mime.starts_with("image/")
        .then(|| image_url(&format!("data:{mime};base64,{data}"), None))
}

fn write_refusal(reason: StopReason, detail: Option<&str>) -> Option<&str> {
    detail.filter(|_| reason == StopReason::ContentFilter)
}

#[derive(Default)]
struct Answer {
    id: String,
    model: String,
    text: String,
    images: Vec<Value>,
    thoughts: Vec<(String, Option<String>)>,
    calls: Vec<(String, String, String, Option<String>)>,
    refusal: Option<String>,
    finish: Option<(StopReason, Option<Usage>)>,
}

fn write_response(request: &Request, events: &[Event]) -> Value {
    let mut answer = Answer {
        model: request.model.clone(),
        ..Answer::default()
    };
    let to_wire = |signature: &Signature| signature.to_wire(Format::OpenaiChat);
    for event in events {
        match event {
            Event::Start { id, model } => {
                answer.id.clone_from(id);
                if !model.is_empty() {
                    answer.model.clone_from(model);
                }
            }
            Event::Media { mime, data } => answer.images.extend(write_image(mime, data)),
            Event::Text(text) => answer.text.push_str(text),
            Event::Reasoning(text) => match answer.thoughts.last_mut() {
                Some((thought, None)) => thought.push_str(text),
                _ => answer.thoughts.push((text.clone(), None)),
            },
            Event::ReasoningSignature(signature) => match answer.thoughts.last_mut() {
                Some((_, slot @ None)) => *slot = Some(to_wire(signature)),
                _ => answer
                    .thoughts
                    .push((String::new(), Some(to_wire(signature)))),
            },
            Event::ToolCallStart {
                id,
                name,
                signature,
                ..
            } => {
                let signature = signature.as_ref().map(to_wire);
                answer
                    .calls
                    .push((id.clone(), name.clone(), String::new(), signature));
            }
            Event::ToolCallArguments { index, delta } => {
                if let Some(call) = answer.calls.get_mut(*index) {
                    call.2.push_str(delta);
                }
            }
            Event::Finish {
                reason,
                detail,
                usage,
                ..
            } => {
                answer.refusal = write_refusal(*reason, detail.as_deref()).map(String::from);
                answer.finish = Some((*reason, *usage));
            }
            Event::Error(error) => return OpenaiChat.write_error(error),
        }
    }
    let Some((reason, usage)) = answer.finish else {
        return OpenaiChat.write_error(&Error::new(
            502,
            "incomplete_response",
            "The provider's answer was cut short",
        ));
    };

    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    let content = if answer.text.is_empty() && !answer.calls.is_empty() {
        Value::Null
    } else {
        json!(answer.text)
    };
    message.insert("content".into(), content);
    message.insert("refusal".into(), json!(answer.refusal));
    let thoughts: Vec<_> = answer
        .thoughts
        .iter()
        .map(|(text, signature)| (text.as_str(), signature.as_deref()))
        .collect();
    write_thoughts(&thoughts, &mut message);
    if !answer.images.is_empty() {
        message.insert("images".into(), Value::Array(answer.images));
    }
    if !answer.calls.is_empty() {
        let calls = answer
            .calls
            .iter()
            .map(|(id, name, arguments, sign)| write_call(id, name, arguments, sign.as_deref()))
            .collect();
        message.insert("tool_calls".into(), calls);
    }
    let mut body = json!({
        "id": answer.id,
        "object": "chat.completion",
        "created": now(),
        "model": answer.model,
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": null,
            "finish_reason": write_reason(reason),
        }],
    });
    if let Some(usage) = usage {
        body["usage"] = write_usage(&usage);
    }
    body
}

fn thought(index: usize, text: &str, signature: Option<&str>) -> Value {
    json!({
        "type": "reasoning.text",
        "index": index,
        "text": text,
        "signature": signature,
    })
}

struct Writer {
    include_usage: bool,
    id: String,
    model: String,
    created: u64,
    thinking: String,
    thoughts: usize,
    done: bool,
}

impl Writer {
    fn chunk(&self, choices: Value, usage: Option<Value>) -> Sse {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        });
        if self.include_usage {
            chunk["usage"] = usage.unwrap_or(Value::Null);
        }
        Sse {
            event: None,
            data: chunk.to_string(),
        }
    }

    fn delta(&self, delta: Value, reason: Option<StopReason>) -> Sse {
        self.chunk(
            json!([{
                "index": 0,
                "delta": delta,
                "logprobs": null,
                "finish_reason": reason.map(write_reason),
            }]),
            None,
        )
    }
}

impl StreamWriter for Writer {
    fn write(&mut self, event: &Event) -> Vec<Sse> {
        if self.done {
            return Vec::new();
        }
        let delta = match event {
            Event::Start { id, model } => {
                self.id.clone_from(id);
                if !model.is_empty() {
                    self.model.clone_from(model);
                }
                json!({"role": "assistant", "content": ""})
            }
            Event::Text(text) => json!({"content": text}),
            Event::Reasoning(text) => {
                self.thinking.push_str(text);
                json!({"reasoning_content": text})
            }
            Event::ReasoningSignature(signature) => {
                let text = std::mem::take(&mut self.thinking);
                let signature = signature.to_wire(Format::OpenaiChat);
                let detail = thought(self.thoughts, &text, Some(&signature));
                self.thoughts += 1;
                json!({"reasoning_details": [detail]})
            }
            Event::ToolCallStart {
                index,
                id,
                name,
                signature,
            } => {
                let mut call = json!({
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                });
                if let Some(signature) = signature {
                    call["extra_content"] = signed(&signature.to_wire(Format::OpenaiChat));
                }
                json!({"tool_calls": [call]})
            }
            Event::Media { mime, data } => match write_image(mime, data) {
                Some(image) => json!({"images": [image]}),
                None => return Vec::new(),
            },
            Event::ToolCallArguments { index, delta } => {
                json!({"tool_calls": [{"index": index, "function": {"arguments": delta}}]})
            }
            Event::Finish {
                reason,
                detail,
                usage,
                ..
            } => {
                self.done = true;
                let mut out = Vec::new();
                if let Some(refusal) = write_refusal(*reason, detail.as_deref()) {
                    out.push(self.delta(json!({"refusal": refusal}), None));
                }
                out.push(self.delta(json!({}), Some(*reason)));
                if let Some(usage) = usage.filter(|_| self.include_usage) {
                    out.push(self.chunk(json!([]), Some(write_usage(&usage))));
                }
                out.push(Sse {
                    event: None,
                    data: "[DONE]".into(),
                });
                return out;
            }
            Event::Error(error) => {
                self.done = true;
                return vec![Sse {
                    event: None,
                    data: OpenaiChat.write_error(error).to_string(),
                }];
            }
        };
        vec![self.delta(delta, None)]
    }
}

fn has_error(value: &Value) -> bool {
    match value.get("error") {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
        Some(_) => true,
    }
}

fn is_failure(body: &Value) -> bool {
    if has_error(body) || body.is_array() {
        return true;
    }
    let refused = body
        .pointer("/base_resp/status_code")
        .and_then(Value::as_i64)
        .is_some_and(|code| code != 0);
    let answered = present(body, "choices").is_some() || present(body, "usage").is_some();
    refused
        || !answered
            && (text_of(body, "object") == Some("error")
                || ["errors", "message", "detail", "msg", "error_msg"]
                    .iter()
                    .any(|key| present(body, key).is_some()))
}

fn failure(status: Option<u16>, body: &Value) -> Error {
    let detail = error_detail(body);
    let numeric = ["code", "status", "status_code"]
        .iter()
        .flat_map(|key| [detail.get(key), body.get(key)])
        .flatten()
        .find_map(|value| {
            count(value)
                .or_else(|| value.as_str()?.parse().ok())
                .filter(|code| (400..600).contains(code))
        })
        .and_then(|code| u16::try_from(code).ok());
    let words: Vec<&str> = ["code", "type", "status"]
        .iter()
        .flat_map(|key| [detail.get(key), body.get(key)])
        .chain([body.get("error")])
        .flatten()
        .filter_map(Value::as_str)
        .filter(|word| {
            *word != "error"
                && !word.contains(char::is_whitespace)
                && word.contains(|c: char| c.is_ascii_alphabetic())
        })
        .collect();
    let status = status
        .or(numeric)
        .or_else(|| words.iter().find_map(|word| status_of(word)))
        .unwrap_or(502);
    let message = error_message(body, 0)
        .unwrap_or_else(|| format!("The provider answered with status {status} and no message"));
    let code = words.first().copied().unwrap_or_else(|| code_of(status));
    Error::new(status, code, message)
}

fn error_detail(body: &Value) -> &Value {
    match body {
        Value::Array(items) => items.first().map_or(body, error_detail),
        _ => match body.get("error").or_else(|| body.get("errors")) {
            Some(inner @ (Value::Object(_) | Value::Array(_))) => match inner {
                Value::Array(items) => items.first().unwrap_or(body),
                _ => inner,
            },
            _ => present(body, "base_resp").unwrap_or(body),
        },
    }
}

fn error_message(value: &Value, depth: usize) -> Option<String> {
    if depth > 6 {
        return None;
    }
    let next = |value: &Value| error_message(value, depth + 1);
    match value {
        Value::String(text) => readable(text),
        Value::Array(items) => {
            let messages: Vec<String> = items.iter().take(5).filter_map(next).collect();
            (!messages.is_empty()).then(|| shorten(&messages.join("; ")))
        }
        Value::Object(fields) => {
            let nested = fields
                .get("error")
                .filter(|error| !error.is_string())
                .and_then(next);
            let message = nested.or_else(|| {
                [
                    "message",
                    "msg",
                    "detail",
                    "error_description",
                    "error_message",
                    "error_msg",
                    "status_msg",
                    "errors",
                    "base_resp",
                    "error",
                    "title",
                ]
                .iter()
                .find_map(|key| fields.get(*key).and_then(next))
            })?;
            let place = fields
                .get("loc")
                .and_then(Value::as_array)
                .map(|steps| steps.iter().map(json_text).collect::<Vec<_>>().join("."));
            let cause = value
                .pointer("/metadata/raw")
                .and_then(|raw| match raw.as_str() {
                    Some(text) => match serde_json::from_str::<Value>(text) {
                        Ok(inner) => next(&inner),
                        Err(_) => next(raw),
                    },
                    None => next(raw),
                });
            Some(shorten(&match (place, cause) {
                (Some(place), _) => format!("{place}: {message}"),
                (None, Some(cause)) if cause != message => format!("{message}: {cause}"),
                _ => message,
            }))
        }
        _ => None,
    }
}

fn readable(text: &str) -> Option<String> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if !text.starts_with('<') {
        return Some(shorten(text));
    }
    let lower = text.to_ascii_lowercase();
    let title = lower
        .find("<title")
        .and_then(|open| Some(open + lower[open..].find('>')? + 1))
        .and_then(|start| Some(text[start..start + lower[start..].find("</title")?].trim()))
        .filter(|title| !title.is_empty());
    Some(match title {
        Some(title) => shorten(&format!(
            "The provider sent a web page instead of an answer: {title}"
        )),
        None => "The provider sent a web page instead of an answer".into(),
    })
}

fn shorten(text: &str) -> String {
    const LONGEST: usize = 2000;
    match text.char_indices().nth(LONGEST) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.into(),
    }
}

fn status_of(word: &str) -> Option<u16> {
    let word = word.to_ascii_lowercase();
    let has = |needles: &[&str]| needles.iter().any(|needle| word.contains(needle));
    if has(&["rate_limit", "ratelimit", "quota", "too_many", "exhausted"]) {
        Some(429)
    } else if has(&["authentication", "unauthorized", "api_key"]) {
        Some(401)
    } else if has(&["permission", "forbidden"]) {
        Some(403)
    } else if has(&["not_found", "notfound"]) {
        Some(404)
    } else if has(&["overloaded", "unavailable"]) {
        Some(503)
    } else if has(&[
        "invalid",
        "badrequest",
        "bad_request",
        "context_length",
        "unsupported",
        "content_filter",
        "content_policy",
        "validation",
    ]) {
        Some(400)
    } else {
        None
    }
}

fn code_of(status: u16) -> &'static str {
    match status {
        401 => "authentication_failed",
        402 => "payment_required",
        403 => "permission_denied",
        404 => "not_found",
        408 => "timeout",
        429 => "rate_limited",
        400..=499 => "invalid_request",
        _ => "provider_error",
    }
}
