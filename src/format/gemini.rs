//! Google Gemini `generateContent` and `streamGenerateContent`.

use crate::config::Format;
use crate::error::Error;
use crate::format::{Codec, Sse, StreamReader, StreamWriter, has_mark};
use crate::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hasher};

/// Google Gemini `generateContent`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gemini;

const UNSIGNED_CALL: &str = "skip_thought_signature_validator";

const ONE_CALL: &str = "Call at most one function in each reply.";

const FROM_DEVELOPER: &str = "Instructions from the developer:\n";

const TOKENS_ONLY_GEMINI_HOLDS: [&str; 2] = ["cachedContent", "continuationToken"];

impl Codec for Gemini {
    fn format(&self) -> Format {
        Format::Gemini
    }

    fn path(&self, request: &Request) -> String {
        let (collection, model) = match request.model.strip_prefix("tunedModels/") {
            Some(model) => ("tunedModels", model),
            None => ("models", bare_model(&request.model)),
        };
        let method = if request.stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        format!("/{collection}/{}:{method}", escape(model))
    }

    fn read_request(&self, body: &Value) -> Result<Request, Error> {
        let mut rest = body
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("The body must be a JSON object."))?;
        let mut request = Request::default();
        if let Some(model) = take(&mut rest, "model") {
            request.model = string(&model, "model")?;
        }
        if let Some(system) = take(&mut rest, "systemInstruction") {
            request.system = read_system(&system)?;
        }
        let contents = take(&mut rest, "contents")
            .ok_or_else(|| invalid("contents is required and must be a list."))?;
        request.messages = read_contents(&contents)?;
        if let Some(tools) = take(&mut rest, "tools") {
            read_tools(&tools, &mut request.tools)?;
        }
        if let Some(Value::Object(mut config)) = take(&mut rest, "toolConfig") {
            if let Some(calling) = take(&mut config, "functionCallingConfig") {
                read_tool_choice(&calling, &mut request)?;
            }
            if !config.is_empty() {
                request.extra.insert("toolConfig".into(), config.into());
            }
        }
        if let Some(config) = take(&mut rest, "generationConfig") {
            let Value::Object(config) = config else {
                return Err(invalid("generationConfig must be an object."));
            };
            let other = read_generation_config(config, &mut request)?;
            if !other.is_empty() {
                request
                    .extra
                    .insert("generationConfig".into(), other.into());
            }
        }
        for name in TOKENS_ONLY_GEMINI_HOLDS {
            if take(&mut rest, name).is_some() {
                return Err(only_gemini(name));
            }
        }
        for (name, value) in rest {
            request.extra.insert(camel(&name), value);
        }
        Ok(request)
    }

    fn write_request(&self, request: &Request) -> Result<Value, Error> {
        let mut body = Map::new();
        let mut system: Vec<Value> = request
            .system
            .iter()
            .filter(|text| !text.is_empty())
            .map(|text| json!({"text": text}))
            .collect();
        let may_call = !request.tools.is_empty() && request.tool_choice != Some(ToolChoice::None);
        if request.parallel_tool_calls == Some(false) && may_call {
            system.push(json!({"text": ONE_CALL}));
        }
        if !system.is_empty() {
            body.insert("systemInstruction".into(), json!({"parts": system}));
        }
        body.insert("contents".into(), write_contents(request)?.into());

        if !request.tools.is_empty() {
            let declarations: Vec<Value> = request.tools.iter().map(write_tool).collect();
            body.insert(
                "tools".into(),
                json!([{"functionDeclarations": declarations}]),
            );
        }
        if let Some(calling) = write_tool_choice(request) {
            body.insert(
                "toolConfig".into(),
                json!({"functionCallingConfig": calling}),
            );
        }
        let config = write_generation_config(request)?;
        if !config.is_empty() {
            body.insert("generationConfig".into(), config.into());
        }
        Ok(body.into())
    }

    fn read_response(&self, body: &Value) -> Result<Vec<Event>, Error> {
        let mut reader = Reader::default();
        let mut events = reader.chunk(body);
        if !reader.started && !reader.finished {
            return Err(bad_answer(
                "The provider's answer has no candidates.".to_string(),
            ));
        }
        events.extend(reader.end());
        match events.pop() {
            Some(Event::Error(error)) => Err(error),
            Some(last) => {
                events.push(last);
                Ok(events)
            }
            None => Ok(events),
        }
    }

    fn strip_foreign(&self, body: &mut Value) {
        let signs = signs_calls(text_field(body, "model").unwrap_or_default());
        match body.get_mut("contents") {
            Some(Value::Array(contents)) => {
                contents.retain_mut(|content| !strip_content(content, signs));
            }
            Some(content) => {
                if strip_content(content, signs) {
                    *content = json!([]);
                }
            }
            None => {}
        }
    }

    fn may_hold_foreign(&self, body: &str) -> bool {
        has_mark(body) || body.contains(MARK_IN_BASE64)
    }

    fn write_response(&self, request: &Request, events: &[Event]) -> Value {
        let mut answer = Answer::new(request);
        let mut parts: Vec<Value> = Vec::new();
        let mut calls: BTreeMap<usize, (usize, String)> = BTreeMap::new();
        let mut joined = false;
        for event in events {
            match event {
                Event::Start { id, model } => answer.start(id, model),
                Event::Text(text) => joined = append_text(&mut parts, text, false),
                Event::Reasoning(text) => joined = append_text(&mut parts, text, true),
                Event::ReasoningSignature(signature) => {
                    attach_signature(&mut parts, &write_signature(signature), joined);
                }
                Event::Media { mime, data } => {
                    joined = false;
                    parts.push(json!({"inlineData": {"mimeType": mime, "data": data}}));
                }
                Event::ToolCallStart {
                    index,
                    id,
                    name,
                    signature,
                } => {
                    let signature = write_call_signature(signature.as_ref(), calls.is_empty());
                    calls.insert(*index, (parts.len(), String::new()));
                    parts.push(call_part(id, name, signature.as_deref()));
                }
                Event::ToolCallArguments { index, delta } => {
                    if let Some((_, arguments)) = calls.get_mut(index) {
                        arguments.push_str(delta);
                    }
                }
                Event::Finish {
                    reason,
                    detail,
                    usage,
                    ..
                } => {
                    let mut broken = Vec::new();
                    for (position, arguments) in calls.values() {
                        match object(arguments) {
                            Some(args) => parts[*position]["functionCall"]["args"] = args,
                            None => broken.push(*position),
                        }
                    }
                    broken.sort_unstable();
                    for position in broken.iter().rev() {
                        parts.remove(*position);
                    }
                    let reason = finish_reason(*reason, !broken.is_empty());
                    return answer.last(parts, reason, detail.as_deref(), usage.as_ref());
                }
                Event::Error(error) => return self.write_error(error),
            }
        }
        self.write_error(&cut_short())
    }

    fn read_error(&self, status: u16, body: &[u8]) -> Error {
        let body: Value = serde_json::from_slice(body).unwrap_or_default();
        let body = body.get(0).unwrap_or(&body);
        google_error(status, body.get("error").unwrap_or(&Value::Null))
    }

    fn write_error(&self, error: &Error) -> Value {
        let mut inner = json!({
            "code": error.status,
            "message": error.message,
            "status": status_name(error.status),
        });
        if let Some(seconds) = error.retry_after {
            inner["details"] = json!([{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": format!("{seconds}s"),
            }]);
        }
        json!({"error": inner})
    }

    fn stream_reader(&self) -> Box<dyn StreamReader> {
        Box::new(Reader::default())
    }

    fn stream_writer(&self, request: &Request) -> Box<dyn StreamWriter> {
        Box::new(Writer {
            answer: Answer::new(request),
            thinking: false,
            called: false,
            calls: BTreeMap::new(),
        })
    }
}

fn bare_model(model: &str) -> &str {
    model.strip_prefix("models/").unwrap_or(model)
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(400, "invalid_request", message)
}

fn bad_answer(message: impl Into<String>) -> Error {
    Error::new(502, "bad_response", message)
}

fn cut_short() -> Error {
    bad_answer("The provider closed the connection before the answer was complete.")
}

fn snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for c in name.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

fn camel(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut upper = false;
    for c in name.chars() {
        if c == '_' && !out.is_empty() {
            upper = true;
        } else if upper {
            out.push(c.to_ascii_uppercase());
            upper = false;
        } else {
            out.push(c);
        }
    }
    out
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .get(name)
        .or_else(|| value.get(snake(name)))
        .filter(|v| !v.is_null())
}

fn text_field<'a>(value: &'a Value, name: &str) -> Option<&'a str> {
    field(value, name)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

fn take(map: &mut Map<String, Value>, name: &str) -> Option<Value> {
    let camel = map.shift_remove(name);
    let snake = map.shift_remove(&snake(name));
    camel.or(snake).filter(|v| !v.is_null())
}

fn list(value: &Value) -> &[Value] {
    match value {
        Value::Array(items) => items,
        Value::Null => &[],
        one => std::slice::from_ref(one),
    }
}

fn string(value: &Value, at: &str) -> Result<String, Error> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| invalid(format!("{at} must be text.")))
}

fn whole(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_str()?.parse().ok())
        .or_else(|| {
            value
                .as_f64()
                .filter(|n| n.fract() == 0.0 && n.abs() < 9e15)
                .map(|n| n as i64)
        })
}

fn object(arguments: &str) -> Option<Value> {
    if arguments.trim().is_empty() {
        return Some(json!({}));
    }
    serde_json::from_str(arguments)
        .ok()
        .filter(Value::is_object)
}

fn only_gemini(what: &str) -> Error {
    invalid(format!("{what} works only with a Gemini provider."))
}

fn read_system(system: &Value) -> Result<Vec<String>, Error> {
    if let Some(text) = system.as_str() {
        return Ok(vec![text.to_string()]);
    }
    list(field(system, "parts").unwrap_or(&Value::Null))
        .iter()
        .enumerate()
        .map(|(i, part)| {
            let at = format!("systemInstruction.parts[{i}].text");
            string(field(part, "text").unwrap_or(&Value::Null), &at)
        })
        .collect()
}

const MARK_IN_BASE64: &str = "c291cC1zaWc6";

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let bits = (0..3).fold(0, |bits, i| {
            bits << 8 | usize::from(group.get(i).copied().unwrap_or(0))
        });
        for i in 0..4 {
            if i <= group.len() {
                out.push(char::from(BASE64[bits >> (18 - 6 * i) & 63]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut bits = 0_u32;
    let mut held = 0;
    for byte in text.trim_end_matches('=').bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        bits = bits << 6 | u32::from(value);
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push(((bits >> held) & 255) as u8);
        }
    }
    Some(out)
}

fn standard_base64(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len() + 2);
    for c in text.trim_end().trim_end_matches('=').chars() {
        match c {
            '-' => out.push('+'),
            '_' => out.push('/'),
            '+' | '/' => out.push(c),
            c if c.is_ascii_alphanumeric() => out.push(c),
            c if c.is_ascii_whitespace() => {}
            _ => return None,
        }
    }
    match out.len() % 4 {
        0 => {}
        1 => return None,
        held => out.push_str(&"=="[held - 2..]),
    }
    Some(out)
}

fn read_signature(part: &Value) -> Option<Signature> {
    let text = text_field(part, "thoughtSignature")?;
    let unwrapped = decode_base64(text).and_then(|bytes| String::from_utf8(bytes).ok());
    let foreign = |text: &str| {
        Some(Signature::from_wire(Format::Gemini, text))
            .filter(|signature| signature.origin != Format::Gemini)
    };
    unwrapped
        .and_then(|text| foreign(&text))
        .or_else(|| foreign(text))
        .or_else(|| {
            Some(Signature {
                origin: Format::Gemini,
                data: text.into(),
            })
        })
}

fn write_signature(signature: &Signature) -> String {
    let text = signature.to_wire(Format::Gemini);
    if signature.origin == Format::Gemini {
        return text;
    }
    encode_base64(text.as_bytes())
}

fn write_call_signature(signature: Option<&Signature>, first: bool) -> Option<String> {
    let unsigned = Signature {
        origin: Format::OpenaiChat,
        data: String::new(),
    };
    signature
        .or_else(|| first.then_some(&unsigned))
        .map(write_signature)
}

fn strip_content(content: &mut Value, signs: bool) -> bool {
    let parts = match content.get_mut("parts") {
        Some(Value::Array(parts)) => parts.iter_mut().collect(),
        Some(part) => vec![part],
        None => return false,
    };
    let mut stripped = false;
    let mut emptied = Vec::new();
    for (i, part) in parts.into_iter().enumerate() {
        if !read_signature(part).is_some_and(|s| s.origin != Format::Gemini) {
            continue;
        }
        stripped = true;
        if let Value::Object(part) = part {
            take(part, "thoughtSignature");
            let bare = ["text", "thought"];
            if part.keys().all(|key| bare.contains(&key.as_str()))
                && part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
            {
                emptied.push(i);
            }
        }
    }
    if !stripped {
        return false;
    }
    match content.get_mut("parts") {
        Some(Value::Array(parts)) => {
            for i in emptied.into_iter().rev() {
                parts.remove(i);
            }
            if signs {
                sign_first_call(parts);
            }
            parts.is_empty()
        }
        Some(part) => {
            if signs {
                sign_first_call(std::slice::from_mut(part));
            }
            !emptied.is_empty()
        }
        None => false,
    }
}

fn sign_first_call(parts: &mut [Value]) {
    let first = parts
        .iter_mut()
        .find(|part| field(part, "functionCall").is_some());
    if let Some(call) = first
        && field(call, "thoughtSignature").is_none()
    {
        call["thoughtSignature"] = UNSIGNED_CALL.into();
    }
}

struct Call {
    id: String,
    name: String,
    named: bool,
    answered: bool,
}

fn read_contents(contents: &Value) -> Result<Vec<Message>, Error> {
    let mut calls: Vec<Call> = Vec::new();
    let mut messages: Vec<Message> = Vec::new();
    for (i, content) in list(contents).iter().enumerate() {
        let role = match text_field(content, "role") {
            None | Some("user" | "function") => Role::User,
            Some("model") => Role::Assistant,
            Some(_) => {
                return Err(invalid(format!(
                    "contents[{i}].role must be user or model."
                )));
            }
        };
        let mut parts = messages
            .pop_if(|last| last.role == role)
            .map_or_else(Vec::new, |last| last.parts);
        for (j, part) in list(field(content, "parts").unwrap_or(&Value::Null))
            .iter()
            .enumerate()
        {
            read_part(
                part,
                &format!("contents[{i}].parts[{j}]"),
                role == Role::Assistant,
                &mut calls,
                &mut parts,
            )?;
        }
        if !parts.is_empty() {
            messages.push(Message { role, parts });
        }
    }
    Ok(messages)
}

fn read_part(
    part: &Value,
    at: &str,
    from_model: bool,
    calls: &mut Vec<Call>,
    parts: &mut Vec<Part>,
) -> Result<(), Error> {
    let signature = read_signature(part);
    if let Some(call) = field(part, "functionCall") {
        let name = string(
            field(call, "name").unwrap_or(&Value::Null),
            &format!("{at}.functionCall.name"),
        )?;
        let given = text_field(call, "id");
        let id = given.map_or_else(|| format!("call_{}", calls.len()), str::to_string);
        calls.push(Call {
            id: id.clone(),
            name: name.clone(),
            named: given.is_some(),
            answered: false,
        });
        parts.push(Part::ToolCall {
            id,
            name,
            arguments: read_args(call),
            signature: signature.filter(|signature| !signature.data.is_empty()),
        });
        return Ok(());
    }
    if let Some(answer) = field(part, "functionResponse") {
        let id = match_call(answer, calls).ok_or_else(|| {
            invalid(format!(
                "{at}.functionResponse answers no earlier functionCall."
            ))
        })?;
        let (content, is_error) = read_result(answer, &format!("{at}.functionResponse"))?;
        parts.push(Part::ToolResult {
            id,
            content,
            is_error,
        });
        return Ok(());
    }
    if let Some(media) = read_media(part, at)? {
        parts.push(media);
    } else {
        let known = ["text", "thought", "thoughtSignature"];
        let other = part.as_object().and_then(|map| {
            map.keys()
                .find(|key| !known.contains(&camel(key).as_str()) && camel(key) != "partMetadata")
        });
        let text = match (field(part, "text"), other) {
            (Some(text), _) => string(text, &format!("{at}.text"))?,
            (None, None) => String::new(),
            (None, Some(other)) => {
                return Err(only_gemini(&format!("{at}.{other}")));
            }
        };
        if is_thought(part) {
            match parts.last_mut() {
                Some(Part::Reasoning {
                    text: before,
                    signature: unsigned @ None,
                }) if signature.is_none() || text.is_empty() => {
                    before.push_str(&text);
                    *unsigned = signature;
                }
                _ if text.is_empty() && signature.is_none() => {}
                _ => parts.push(Part::Reasoning { text, signature }),
            }
            return Ok(());
        }
        match parts.last_mut() {
            Some(Part::Text(before)) if from_model && signature.is_none() => {
                before.push_str(&text);
            }
            _ if text.is_empty() => {}
            _ => parts.push(Part::Text(text)),
        }
    }
    if signature.is_some() {
        parts.push(Part::Reasoning {
            text: String::new(),
            signature,
        });
    }
    Ok(())
}

fn is_thought(part: &Value) -> bool {
    field(part, "thought").and_then(Value::as_bool) == Some(true)
}

fn read_args(call: &Value) -> String {
    field(call, "args").map_or_else(|| "{}".to_string(), Value::to_string)
}

fn match_call(answer: &Value, calls: &mut [Call]) -> Option<String> {
    let id = text_field(answer, "id");
    let name = text_field(answer, "name");
    let position = id
        .and_then(|id| calls.iter().position(|call| call.id == id))
        .or_else(|| {
            calls.iter().position(|call| {
                !call.answered && Some(call.name.as_str()) == name && (id.is_none() || !call.named)
            })
        })?;
    calls[position].answered = true;
    Some(calls[position].id.clone())
}

fn read_result(answer: &Value, at: &str) -> Result<(Vec<Part>, bool), Error> {
    let mut content = Vec::new();
    let mut is_error = false;
    match field(answer, "response") {
        Some(Value::Object(response)) if !response.is_empty() => {
            is_error = says_it_failed(response);
            let only = (response.len() == 1)
                .then(|| response.iter().next())
                .flatten();
            let text = match only {
                Some((_, value)) if is_error => value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_string),
                Some((key, Value::String(text)))
                    if key == "output" && structured(text).is_none() =>
                {
                    text.clone()
                }
                _ => Value::Object(response.clone()).to_string(),
            };
            content.push(Part::Text(text));
        }
        None | Some(Value::Object(_)) => {}
        Some(_) => return Err(invalid(format!("{at}.response must be an object."))),
    }
    for (i, part) in list(field(answer, "parts").unwrap_or(&Value::Null))
        .iter()
        .enumerate()
    {
        let at = format!("{at}.parts[{i}]");
        match read_media(part, &at)? {
            Some(media) => content.push(media),
            None => {
                return Err(invalid(format!("{at} must have inlineData or fileData.")));
            }
        }
    }
    Ok((content, is_error))
}

fn says_it_failed(response: &Map<String, Value>) -> bool {
    match response.get("error") {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(error)) => !error.is_empty() || response.len() == 1,
        Some(_) => true,
    }
}

fn read_media(part: &Value, at: &str) -> Result<Option<Part>, Error> {
    let level = field(part, "mediaResolution").and_then(|r| text_field(r, "level"));
    let detail = match level {
        Some("MEDIA_RESOLUTION_LOW") => Some("low".to_string()),
        Some("MEDIA_RESOLUTION_HIGH" | "MEDIA_RESOLUTION_ULTRA_HIGH") => Some("high".to_string()),
        _ => None,
    };
    if let Some(blob) = field(part, "inlineData") {
        let get = |name: &str| {
            string(
                field(blob, name).unwrap_or(&Value::Null),
                &format!("{at}.inlineData.{name}"),
            )
        };
        return Ok(Some(Part::Media {
            mime: get("mimeType")?,
            data: standard_base64(&get("data")?)
                .ok_or_else(|| invalid(format!("{at}.inlineData.data must be base64.")))?,
            name: text_field(blob, "displayName").map(str::to_string),
            detail,
        }));
    }
    if let Some(file) = field(part, "fileData") {
        return Ok(Some(Part::MediaUrl {
            mime: text_field(file, "mimeType").map(str::to_string),
            url: string(
                field(file, "fileUri").unwrap_or(&Value::Null),
                &format!("{at}.fileData.fileUri"),
            )?,
            name: text_field(file, "displayName").map(str::to_string),
            detail,
        }));
    }
    Ok(None)
}

fn read_tools(tools: &Value, out: &mut Vec<Tool>) -> Result<(), Error> {
    for (i, tool) in list(tools).iter().enumerate() {
        let Value::Object(tool) = tool else {
            return Err(invalid(format!("tools[{i}] must be an object.")));
        };
        let mut tool = tool.clone();
        let declarations = take(&mut tool, "functionDeclarations").unwrap_or_default();
        for (j, declaration) in list(&declarations).iter().enumerate() {
            let at = format!("tools[{i}].functionDeclarations[{j}].name");
            let parameters = if let Some(schema) = field(declaration, "parametersJsonSchema") {
                schema.clone()
            } else if let Some(schema) = field(declaration, "parameters") {
                from_openapi(schema)
            } else {
                json!({"type": "object", "properties": {}})
            };
            out.push(Tool {
                name: string(field(declaration, "name").unwrap_or(&Value::Null), &at)?,
                description: text_field(declaration, "description").map(str::to_string),
                parameters,
                strict: None,
            });
        }
        if let Some(other) = tool.keys().next() {
            return Err(only_gemini(&format!("tools[{i}].{other}")));
        }
    }
    Ok(())
}

fn read_tool_choice(calling: &Value, request: &mut Request) -> Result<(), Error> {
    let allowed: Vec<&str> = list(field(calling, "allowedFunctionNames").unwrap_or(&Value::Null))
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let choice = match text_field(calling, "mode") {
        None | Some("MODE_UNSPECIFIED") => return Ok(()),
        Some("AUTO") => ToolChoice::Auto,
        Some("NONE") => ToolChoice::None,
        Some(mode @ ("ANY" | "VALIDATED")) => {
            let any = mode == "ANY";
            if let ([name], true) = (allowed.as_slice(), any) {
                ToolChoice::Named((*name).to_string())
            } else {
                if !allowed.is_empty() {
                    request
                        .tools
                        .retain(|tool| allowed.contains(&tool.name.as_str()));
                }
                if any {
                    ToolChoice::Required
                } else {
                    ToolChoice::Auto
                }
            }
        }
        Some(_) => {
            return Err(invalid(
                "toolConfig.functionCallingConfig.mode must be AUTO, ANY, NONE or VALIDATED.",
            ));
        }
    };
    request.tool_choice = Some(choice);
    Ok(())
}

fn read_generation_config(
    mut config: Map<String, Value>,
    request: &mut Request,
) -> Result<Map<String, Value>, Error> {
    let number = |value: Option<Value>, name: &str| {
        value
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| invalid(format!("generationConfig.{name} must be a number.")))
            })
            .transpose()
    };
    if let Some(limit) = take(&mut config, "maxOutputTokens") {
        let limit = whole(&limit).and_then(|n| u64::try_from(n).ok());
        request.max_output_tokens =
            Some(limit.ok_or_else(|| {
                invalid("generationConfig.maxOutputTokens must be a whole number.")
            })?);
    }
    request.temperature = number(take(&mut config, "temperature"), "temperature")?;
    request.top_p = number(take(&mut config, "topP"), "topP")?;
    request.presence_penalty = number(take(&mut config, "presencePenalty"), "presencePenalty")?;
    request.frequency_penalty = number(take(&mut config, "frequencyPenalty"), "frequencyPenalty")?;
    if let Some(top_k) = take(&mut config, "topK") {
        let top_k = whole(&top_k).and_then(|n| u64::try_from(n).ok());
        request.top_k =
            Some(top_k.ok_or_else(|| invalid("generationConfig.topK must be a whole number."))?);
    }
    if let Some(seed) = take(&mut config, "seed") {
        let seed = whole(&seed);
        request.seed =
            Some(seed.ok_or_else(|| invalid("generationConfig.seed must be a whole number."))?);
    }
    if let Some(stop) = take(&mut config, "stopSequences") {
        request.stop = list(&stop)
            .iter()
            .map(|text| string(text, "generationConfig.stopSequences"))
            .collect::<Result<_, _>>()?;
    }
    read_output_schema(&mut config, request)?;
    if let Some(thinking) = take(&mut config, "thinkingConfig") {
        request.reasoning_effort = read_effort(&thinking)?;
        if field(&thinking, "includeThoughts") == Some(&Value::Bool(true)) {
            request.reasoning_summary = Some("auto".into());
        }
    }
    if take(&mut config, "candidateCount").is_some_and(|count| whole(&count) != Some(1)) {
        return Err(only_gemini("generationConfig.candidateCount above 1"));
    }
    let modalities = take(&mut config, "responseModalities").unwrap_or_default();
    if list(&modalities).iter().any(|kind| kind != "TEXT") {
        return Err(only_gemini("generationConfig.responseModalities"));
    }
    Ok(config
        .into_iter()
        .map(|(name, value)| (camel(&name), value))
        .collect())
}

fn read_output_schema(config: &mut Map<String, Value>, request: &mut Request) -> Result<(), Error> {
    let mut mime = take(config, "responseMimeType");
    let mut schema = take(config, "responseJsonSchema");
    schema = schema.or(config.shift_remove("_responseJsonSchema"));
    schema = schema.or(take(config, "responseSchema").map(|s| from_openapi(&s)));
    if let Some(Value::Object(mut format)) = take(config, "responseFormat") {
        if let Some(text) = take(&mut format, "text") {
            mime = mime.or(field(&text, "mimeType").cloned());
            schema = schema.or(field(&text, "schema").cloned());
        }
        if let Some(other) = format.keys().next() {
            return Err(only_gemini(&format!(
                "generationConfig.responseFormat.{other}"
            )));
        }
    }
    let json_wanted = match mime.as_ref().and_then(Value::as_str) {
        None => schema.is_some(),
        Some("application/json" | "APPLICATION_JSON") => true,
        Some("text/plain" | "TEXT_PLAIN" | "MIME_TYPE_UNSPECIFIED" | "") => false,
        Some(other) => {
            return Err(only_gemini(&format!(
                "generationConfig.responseMimeType {other}"
            )));
        }
    };
    if json_wanted {
        request.output_schema = Some(OutputSchema {
            name: "response".into(),
            schema,
            strict: false,
        });
    }
    Ok(())
}

fn read_effort(thinking: &Value) -> Result<Option<String>, Error> {
    if let Some(level) = field(thinking, "thinkingLevel") {
        let level = string(level, "generationConfig.thinkingConfig.thinkingLevel")?;
        return Ok((level != "THINKING_LEVEL_UNSPECIFIED").then(|| level.to_ascii_lowercase()));
    }
    let Some(budget) = field(thinking, "thinkingBudget") else {
        return Ok(None);
    };
    let budget = whole(budget).ok_or_else(|| {
        invalid("generationConfig.thinkingConfig.thinkingBudget must be a whole number.")
    })?;
    let effort = match budget {
        ..0 => return Ok(None),
        0 => "none",
        1..=1024 => "low",
        1025..=8192 => "medium",
        _ => "high",
    };
    Ok(Some(effort.into()))
}

struct Turn {
    model: bool,
    developer: bool,
    parts: Vec<Value>,
}

fn write_contents(request: &Request) -> Result<Vec<Value>, Error> {
    let mut turns: Vec<Turn> = Vec::new();
    let mut names: HashMap<&str, &str> = HashMap::new();
    let signs = signs_calls(&request.model);
    for message in &request.messages {
        let mut parts = Vec::new();
        for part in &message.parts {
            parts.extend(write_part(part, &mut names, signs)?);
        }
        if parts.is_empty() {
            continue;
        }
        let model = message.role == Role::Assistant;
        let developer = message.role == Role::Developer;
        if developer {
            match parts.iter_mut().find_map(|part| part.get_mut("text")) {
                Some(Value::String(text)) => text.insert_str(0, FROM_DEVELOPER),
                _ => parts.insert(0, json!({"text": FROM_DEVELOPER.trim_end()})),
            }
        }
        match turns.last_mut() {
            Some(turn) if turn.model == model => {
                turn.developer |= developer;
                turn.parts.extend(parts);
            }
            _ => turns.push(Turn {
                model,
                developer,
                parts,
            }),
        }
    }
    if turns.is_empty() {
        return Err(invalid("The conversation needs at least one message."));
    }
    Ok(turns
        .into_iter()
        .map(|mut turn| {
            if turn.model && signs {
                sign_first_call(&mut turn.parts);
            }
            if turn.developer {
                turn.parts
                    .sort_by_key(|part| part.get("functionResponse").is_none());
            }
            let role = if turn.model { "model" } else { "user" };
            json!({"role": role, "parts": turn.parts})
        })
        .collect())
}

fn signs_calls(model: &str) -> bool {
    let model = bare_model(model);
    !["gemini-1", "gemini-2", "gemma", "tunedModels/"]
        .iter()
        .any(|old| model.starts_with(old))
}

fn write_part<'a>(
    part: &'a Part,
    names: &mut HashMap<&'a str, &'a str>,
    current: bool,
) -> Result<Option<Value>, Error> {
    let usable = |signature: &'a Option<Signature>| {
        signature
            .as_ref()
            .and_then(|signature| signature.for_provider(Format::Gemini))
    };
    Ok(Some(match part {
        Part::Text(text) if text.is_empty() => return Ok(None),
        Part::Text(text) => json!({"text": text}),
        Part::Media { .. } | Part::MediaUrl { .. } => write_media(part, current),
        Part::Reasoning { text, signature } => match (text.is_empty(), usable(signature)) {
            (true, None) => return Ok(None),
            (true, Some(signature)) => json!({"text": "", "thoughtSignature": signature}),
            (false, None) => json!({"text": text, "thought": true}),
            (false, Some(signature)) => {
                json!({"text": text, "thought": true, "thoughtSignature": signature})
            }
        },
        Part::ToolCall {
            id,
            name,
            arguments,
            signature,
        } => {
            names.insert(id, name);
            let mut call = call_part(id, name, usable(signature));
            call["functionCall"]["args"] = object(arguments).ok_or_else(|| {
                invalid(format!(
                    "The arguments of tool call {id} must be a JSON object."
                ))
            })?;
            call
        }
        Part::ToolResult {
            id,
            content,
            is_error,
        } => {
            let name = names.get(id.as_str()).ok_or_else(|| {
                invalid(format!(
                    "The tool result {id} answers no earlier tool call."
                ))
            })?;
            write_result(id, name, content, *is_error, current)?
        }
    }))
}

fn call_part(id: &str, name: &str, signature: Option<&str>) -> Value {
    let mut part = json!({"functionCall": {"id": id, "name": name, "args": {}}});
    if let Some(signature) = signature {
        part["thoughtSignature"] = signature.into();
    }
    part
}

fn write_result(
    id: &str,
    name: &str,
    content: &[Part],
    is_error: bool,
    current: bool,
) -> Result<Value, Error> {
    let mut texts = Vec::new();
    let mut media = Vec::new();
    for part in content {
        match part {
            Part::Text(text) => texts.push(text.as_str()),
            Part::Media { .. } | Part::MediaUrl { .. } => media.push(write_media(part, current)),
            _ => {
                return Err(invalid(format!(
                    "The tool result {id} may hold only text and files."
                )));
            }
        }
    }
    let text = texts.join("\n");
    let response = match (structured(&text), is_error) {
        (Some(value), true) => json!({"error": value}),
        (None, true) => json!({"error": text}),
        (Some(value), false) => value,
        (None, false) if texts.is_empty() => json!({}),
        (None, false) => json!({"output": text}),
    };
    let mut answer = json!({"id": id, "name": name, "response": response});
    if !media.is_empty() {
        answer["parts"] = media.into();
    }
    Ok(json!({"functionResponse": answer}))
}

fn structured(text: &str) -> Option<Value> {
    fn refers(value: &Value) -> bool {
        match value {
            Value::Object(map) => map.contains_key("$ref") || map.values().any(refers),
            Value::Array(items) => items.iter().any(refers),
            _ => false,
        }
    }
    serde_json::from_str(text)
        .ok()
        .filter(|value: &Value| value.is_object() && !refers(value))
}

fn write_media(part: &Part, current: bool) -> Value {
    let (mut out, name, detail) = match part {
        Part::Media {
            mime,
            data,
            name,
            detail,
        } => (
            json!({"inlineData": {"mimeType": mime, "data": data}}),
            name,
            detail,
        ),
        Part::MediaUrl {
            mime,
            url,
            name,
            detail,
        } => {
            let inline = url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"));
            let out = if let Some((kind, data)) = inline {
                let kind = kind.split(';').next().unwrap_or(kind);
                json!({"inlineData": {"mimeType": kind, "data": data}})
            } else {
                let mut file = json!({"fileUri": url});
                if let Some(mime) = mime.as_deref().or_else(|| guess_mime(url)) {
                    file["mimeType"] = mime.into();
                }
                json!({"fileData": file})
            };
            (out, name, detail)
        }
        _ => return Value::Null,
    };
    if let Some(name) = name {
        for kind in ["inlineData", "fileData"] {
            if let Some(file) = out.get_mut(kind) {
                file["displayName"] = name.as_str().into();
            }
        }
    }
    let level = match detail.as_deref() {
        Some("low") => "MEDIA_RESOLUTION_LOW",
        Some("medium") => "MEDIA_RESOLUTION_MEDIUM",
        Some("high") => "MEDIA_RESOLUTION_HIGH",
        Some("original") => "MEDIA_RESOLUTION_ULTRA_HIGH",
        _ => return out,
    };
    if current {
        out["mediaResolution"] = json!({"level": level});
    }
    out
}

fn guess_mime(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?;
    let (_, extension) = path.rsplit('/').next()?.rsplit_once('.')?;
    Some(match extension.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "pdf" => "application/pdf",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mp3",
        "wav" => "audio/wav",
        _ => return None,
    })
}

fn write_tool(tool: &Tool) -> Value {
    let mut declaration = json!({"name": tool.name});
    if let Some(description) = &tool.description {
        declaration["description"] = description.as_str().into();
    }
    let takes_nothing = tool.parameters.as_object().is_none_or(|schema| {
        schema.iter().all(|(key, value)| match key.as_str() {
            "type" | "$schema" => true,
            "additionalProperties" => value == false,
            "properties" => value.as_object().is_some_and(Map::is_empty),
            "required" => value.as_array().is_some_and(Vec::is_empty),
            _ => false,
        })
    });
    if !takes_nothing {
        declaration["parametersJsonSchema"] = to_gemini_schema(&tool.parameters);
    }
    declaration
}

fn write_tool_choice(request: &Request) -> Option<Value> {
    if request.tools.is_empty() {
        return None;
    }
    let strict = request.tools.iter().any(|tool| tool.strict == Some(true));
    Some(match &request.tool_choice {
        None | Some(ToolChoice::Auto) if strict => json!({"mode": "VALIDATED"}),
        None => return None,
        Some(ToolChoice::Auto) => json!({"mode": "AUTO"}),
        Some(ToolChoice::None) => json!({"mode": "NONE"}),
        Some(ToolChoice::Required) => json!({"mode": "ANY"}),
        Some(ToolChoice::Named(name)) => json!({"mode": "ANY", "allowedFunctionNames": [name]}),
    })
}

fn write_generation_config(request: &Request) -> Result<Map<String, Value>, Error> {
    let mut config = Map::new();
    if let Some(limit) = request.max_output_tokens {
        config.insert("maxOutputTokens".into(), limit.into());
    }
    if let Some(temperature) = request.temperature {
        config.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = request.top_p {
        config.insert("topP".into(), top_p.into());
    }
    if let Some(top_k) = request.top_k {
        config.insert("topK".into(), top_k.into());
    }
    if let Some(seed) = request.seed {
        config.insert("seed".into(), (seed as i32).into());
    }
    if let Some(penalty) = request.presence_penalty {
        config.insert("presencePenalty".into(), penalty.into());
    }
    if let Some(penalty) = request.frequency_penalty {
        config.insert("frequencyPenalty".into(), penalty.into());
    }
    if !request.stop.is_empty() {
        config.insert("stopSequences".into(), json!(request.stop));
    }
    if let Some(output) = &request.output_schema {
        let mut text = json!({"mimeType": "APPLICATION_JSON"});
        let open = [json!({}), json!({"type": "object"}), json!(true)];
        if let Some(schema) = output.schema.as_ref().filter(|s| !open.contains(s)) {
            text["schema"] = to_gemini_schema(schema);
        }
        config.insert("responseFormat".into(), json!({"text": text}));
    }
    let effort = request.reasoning_effort.as_deref();
    let mut thinking = match effort {
        Some(effort) => write_effort(&request.model, effort)?,
        None => json!({}),
    };
    let shown = match request.reasoning_summary.as_deref() {
        Some(summary) => !["none", "omitted"].contains(&summary),
        None => effort.is_some(),
    };
    if shown && effort != Some("none") {
        thinking["includeThoughts"] = true.into();
    }
    if thinking != json!({}) {
        config.insert("thinkingConfig".into(), thinking);
    }
    Ok(config)
}

fn write_effort(model: &str, effort: &str) -> Result<Value, Error> {
    let model = bare_model(model);
    let known = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
    if !known.contains(&effort) {
        return Err(invalid(format!(
            "The reasoning effort must be one of {}.",
            known.join(", ")
        )));
    }
    if ["gemini-1", "gemini-2"]
        .iter()
        .any(|old| model.starts_with(old))
    {
        let budget = match effort {
            "none" => 0,
            "minimal" | "low" => 1024,
            "medium" => 8192,
            _ => 24576,
        };
        return Ok(json!({"thinkingBudget": budget}));
    }
    let has = |names: &[&str]| names.iter().any(|name| model.contains(name));
    let level = match effort {
        "none" | "minimal"
            if has(&["helium", "flash", "nano-banana", "robotics"])
                && !has(&["gemini-3.8-flash"]) =>
        {
            "MINIMAL"
        }
        "none" | "minimal" | "low" => "LOW",
        "medium" => "MEDIUM",
        "xhigh" | "max" if has(&["helium", "neon", "hydrogen"]) => "XHIGH",
        _ => "HIGH",
    };
    Ok(json!({"thinkingLevel": level}))
}

const SUPPORTED: [&str; 21] = [
    "$id",
    "$defs",
    "$ref",
    "$anchor",
    "type",
    "format",
    "title",
    "description",
    "enum",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "oneOf",
    "properties",
    "additionalProperties",
    "required",
    "propertyOrdering",
];

const NOTES: [&str; 9] = [
    "title",
    "description",
    "default",
    "example",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "definitions",
];

const MERGE_LIMIT: usize = 32;

fn is_note(key: &str) -> bool {
    key.starts_with('$') || NOTES.contains(&key)
}

struct Refs<'a> {
    root: &'a Value,
    open: Vec<String>,
}

impl Refs<'_> {
    fn resolve(&mut self, node: &Value, outer: usize) -> Option<Map<String, Value>> {
        match node {
            Value::Bool(true) => Some(Map::new()),
            Value::Object(map) if map.len() == 1 && map.contains_key("$ref") => {
                let pointer = map["$ref"].as_str()?.strip_prefix('#')?;
                if self.open[..outer].iter().any(|open| open == pointer) {
                    return None;
                }
                let target = self.root.pointer(pointer)?.as_object()?.clone();
                self.open.push(pointer.to_string());
                Some(target)
            }
            Value::Object(map) => Some(map.clone()),
            _ => None,
        }
    }
}

fn to_gemini_schema(schema: &Value) -> Value {
    let mut refs = Refs {
        root: schema,
        open: Vec::new(),
    };
    convert_schema(schema, &mut refs)
}

fn convert_schema(node: &Value, refs: &mut Refs) -> Value {
    let outer = refs.open.len();
    let converted = convert_node(node, refs, outer);
    refs.open.truncate(outer);
    converted
}

fn convert_node(node: &Value, refs: &mut Refs, outer: usize) -> Value {
    let mut map = match node {
        Value::Object(map) => map.clone(),
        Value::Bool(false) => Map::from_iter([("not".to_string(), json!({}))]),
        _ => return json!({}),
    };
    let mut rules = Map::new();
    if map.shift_remove("nullable") == Some(Value::Bool(true)) {
        allow_null(&mut map);
    }
    if let Some(Value::Object(old)) = map.shift_remove("definitions") {
        let mut defs = old;
        if let Some(Value::Object(new)) = map.shift_remove("$defs") {
            defs.extend(new);
        }
        map.insert("$defs".into(), defs.into());
    }
    if !map.contains_key("enum")
        && let Some(only) = map.shift_remove("const")
    {
        map.insert("enum".into(), json!([only]));
    }
    merge_all_of(&mut map, refs, outer, &mut rules);
    if map.contains_key("$ref") && map.keys().any(|key| !key.starts_with('$')) {
        let target = map.shift_remove("$ref");
        map.insert("anyOf".into(), json!([{"$ref": target}]));
    }
    spread_unions(&mut map, refs, outer, &mut rules);
    whole_bounds(&mut map);
    plain_enum(&mut map, &mut rules);
    tuple_items(&mut map);

    for key in ["properties", "$defs"] {
        if let Some(Value::Object(children)) = map.get_mut(key) {
            for child in children.values_mut() {
                *child = convert_schema(child, refs);
            }
        }
    }
    for key in ["anyOf", "oneOf", "prefixItems"] {
        if let Some(Value::Array(children)) = map.get_mut(key) {
            for child in children {
                *child = convert_schema(child, refs);
            }
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child @ Value::Object(_)) = map.get_mut(key) {
            *child = convert_schema(child, refs);
        }
    }
    if let Some(Value::String(target)) = map.get_mut("$ref")
        && let Some(name) = target.strip_prefix("#/definitions/")
    {
        *target = format!("#/$defs/{name}");
    }

    let mut notes = Vec::new();
    let keys: Vec<String> = map.keys().cloned().collect();
    for key in keys {
        if SUPPORTED.contains(&key.as_str()) {
            continue;
        }
        let Some(value) = map.shift_remove(&key) else {
            continue;
        };
        match key.as_str() {
            "default" => notes.push(format!("Default: {value}.")),
            "example" | "examples" => notes.push(format!("Examples: {value}.")),
            key if is_note(key) => {}
            _ => {
                rules.insert(key, value);
            }
        }
    }
    if !rules.is_empty() {
        notes.push(format!(
            "Must also match this JSON Schema: {}",
            Value::Object(rules)
        ));
    }
    if !notes.is_empty() {
        let before = map.get("description").and_then(Value::as_str);
        let text = before.into_iter().chain(notes.iter().map(String::as_str));
        let text = text.collect::<Vec<_>>().join("\n");
        map.insert("description".into(), text.into());
    }
    map.into()
}

fn allow_null(map: &mut Map<String, Value>) {
    match map.get_mut("type") {
        Some(Value::Array(types)) if !types.contains(&json!("null")) => types.push("null".into()),
        Some(kind @ Value::String(_)) if kind != "null" => *kind = json!([kind.clone(), "null"]),
        _ => {}
    }
    if let Some(Value::Array(values)) = map.get_mut("enum")
        && !values.contains(&Value::Null)
    {
        values.push(Value::Null);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get_mut(key) {
            branches.push(json!({"type": "null"}));
        }
    }
}

fn merge_all_of(
    map: &mut Map<String, Value>,
    refs: &mut Refs,
    outer: usize,
    rules: &mut Map<String, Value>,
) {
    let mut unmerged = Vec::new();
    for _ in 0..MERGE_LIMIT {
        if map.contains_key("$ref")
            && map.keys().any(|key| !is_note(key))
            && let Some(target) = map.shift_remove("$ref")
        {
            let mut subs = vec![json!({"$ref": target})];
            if let Some(Value::Array(more)) = map.shift_remove("allOf") {
                subs.extend(more);
            }
            map.insert("allOf".into(), subs.into());
        }
        let Some(Value::Array(subs)) = map.shift_remove("allOf") else {
            break;
        };
        if let [Value::Object(only)] = subs.as_slice()
            && only.len() == 1
            && let Some(target) = only.get("$ref")
            && map.keys().all(|key| is_note(key))
        {
            map.insert("$ref".into(), target.clone());
            break;
        }
        for sub in subs {
            match refs.resolve(&sub, outer).and_then(|sub| merge(map, &sub)) {
                Some(merged) => *map = merged,
                None => unmerged.push(sub),
            }
        }
    }
    if !unmerged.is_empty() {
        rules.insert("allOf".into(), unmerged.into());
    }
}

fn spread_unions(
    map: &mut Map<String, Value>,
    refs: &mut Refs,
    outer: usize,
    rules: &mut Map<String, Value>,
) {
    for name in ["anyOf", "oneOf"] {
        if !map.keys().any(|key| key != name && !is_note(key)) {
            continue;
        }
        let Some(Value::Array(branches)) = map.shift_remove(name) else {
            continue;
        };
        let base: Map<String, Value> = map
            .iter()
            .filter(|(key, _)| !is_note(key))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let merged: Option<Vec<Value>> = branches
            .iter()
            .map(|branch| merge(&base, &refs.resolve(branch, outer)?).map(Value::Object))
            .collect();
        match merged {
            Some(merged) => {
                map.retain(|key, _| is_note(key));
                map.insert(name.into(), merged.into());
            }
            None => {
                rules.insert(name.into(), branches.into());
            }
        }
    }
}

fn merge(a: &Map<String, Value>, b: &Map<String, Value>) -> Option<Map<String, Value>> {
    if closes_out(a, b) || closes_out(b, a) {
        return None;
    }
    let mut out = a.clone();
    for (key, theirs) in b {
        let Some(ours) = out.get_mut(key) else {
            out.insert(key.clone(), theirs.clone());
            continue;
        };
        if ours == theirs {
            continue;
        }
        match (key.as_str(), &mut *ours, theirs) {
            ("properties", Value::Object(ours), Value::Object(theirs)) => {
                for (name, theirs) in theirs {
                    let merged = match ours.get(name) {
                        None => theirs.clone(),
                        Some(ours) if ours == theirs => continue,
                        Some(ours) => merge(ours.as_object()?, theirs.as_object()?)?.into(),
                    };
                    ours.insert(name.clone(), merged);
                }
            }
            ("$defs", Value::Object(ours), Value::Object(theirs)) => {
                ours.extend(theirs.clone());
            }
            ("required", Value::Array(ours), Value::Array(theirs)) => {
                for name in theirs {
                    if !ours.contains(name) {
                        ours.push(name.clone());
                    }
                }
            }
            ("allOf", Value::Array(ours), Value::Array(theirs)) => ours.extend(theirs.clone()),
            ("enum", Value::Array(ours), Value::Array(theirs)) => {
                ours.retain(|value| theirs.contains(value));
                if ours.is_empty() {
                    return None;
                }
            }
            ("type", ours, theirs) => {
                let both: Vec<Value> = list(ours)
                    .iter()
                    .filter(|kind| {
                        list(theirs).contains(kind)
                            || **kind == "integer" && list(theirs).contains(&json!("number"))
                    })
                    .cloned()
                    .collect();
                *ours = match both.as_slice() {
                    [] => return None,
                    [one] => one.clone(),
                    _ => both.into(),
                };
            }
            ("minimum" | "minItems" | "minLength", ours, theirs) => {
                if theirs.as_f64()? > ours.as_f64()? {
                    *ours = theirs.clone();
                }
            }
            ("maximum" | "maxItems" | "maxLength", ours, theirs) => {
                if theirs.as_f64()? < ours.as_f64()? {
                    *ours = theirs.clone();
                }
            }
            ("description", Value::String(ours), Value::String(theirs)) => {
                ours.push('\n');
                ours.push_str(theirs);
            }
            (key, _, _) if is_note(key) && key != "$ref" => {}
            _ => return None,
        }
    }
    Some(out)
}

fn closes_out(closed: &Map<String, Value>, other: &Map<String, Value>) -> bool {
    if closed.get("additionalProperties") != Some(&Value::Bool(false)) {
        return false;
    }
    let known = closed.get("properties").and_then(Value::as_object);
    other
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|properties| {
            properties
                .keys()
                .any(|name| known.is_none_or(|known| !known.contains_key(name)))
        })
}

fn whole_bounds(map: &mut Map<String, Value>) {
    if map.get("type") != Some(&json!("integer")) {
        return;
    }
    for (exclusive, inclusive, step) in [
        ("exclusiveMinimum", "minimum", 1),
        ("exclusiveMaximum", "maximum", -1),
    ] {
        let Some(bound) = map.get(exclusive).and_then(Value::as_i64) else {
            continue;
        };
        let Some(bound) = bound.checked_add(step) else {
            continue;
        };
        let bound = match map.get(inclusive).map(Value::as_i64) {
            None => bound,
            Some(Some(other)) if step > 0 => bound.max(other),
            Some(Some(other)) => bound.min(other),
            Some(None) => continue,
        };
        map.shift_remove(exclusive);
        map.insert(inclusive.into(), bound.into());
    }
}

fn plain_enum(map: &mut Map<String, Value>, rules: &mut Map<String, Value>) {
    let Some(Value::Array(values)) = map.get("enum").cloned() else {
        return;
    };
    let types: Vec<Value> = map.get("type").map_or(Vec::new(), |t| list(t).to_vec());
    let null =
        values.contains(&Value::Null) && (types.is_empty() || types.contains(&json!("null")));
    let rest: Vec<Value> = values.iter().filter(|v| !v.is_null()).cloned().collect();
    if rest.is_empty() {
        map.shift_remove("enum");
        map.insert("type".into(), "null".into());
        return;
    }
    if rest.iter().all(Value::is_boolean) {
        map.shift_remove("enum");
        let kind = if null {
            json!(["boolean", "null"])
        } else {
            json!("boolean")
        };
        map.insert("type".into(), kind);
        if !(rest.contains(&json!(true)) && rest.contains(&json!(false))) {
            rules.insert("enum".into(), values.into());
        }
        return;
    }
    if !rest.iter().all(|v| v.is_string() || v.is_number()) {
        map.shift_remove("enum");
        rules.insert("enum".into(), values.into());
        return;
    }
    let mut kinds: Vec<Value> = types.into_iter().filter(|t| t != "null").collect();
    if kinds.is_empty() && rest.iter().all(Value::is_string) {
        kinds.push("string".into());
    }
    match kinds.as_slice() {
        [] => map.shift_remove("type"),
        [one] => map.insert("type".into(), one.clone()),
        _ => map.insert("type".into(), kinds.into()),
    };
    map.insert("enum".into(), rest.into());
    if null {
        let mut branch = map.clone();
        branch.retain(|key, _| !is_note(key));
        map.retain(|key, _| is_note(key));
        map.insert("anyOf".into(), json!([branch, {"type": "null"}]));
    }
}

fn tuple_items(map: &mut Map<String, Value>) {
    let more = map.shift_remove("additionalItems");
    if let Some(Value::Array(first)) = map.get("items").cloned() {
        map.shift_remove("items");
        map.insert("prefixItems".into(), first.into());
        if let Some(more) = more {
            map.insert("items".into(), more);
        }
    }
    match map.get("items") {
        Some(Value::Bool(true)) => {
            map.shift_remove("items");
        }
        Some(Value::Bool(false)) => {
            map.shift_remove("items");
            let first = map
                .get("prefixItems")
                .and_then(Value::as_array)
                .map_or(0, |items| items.len() as u64);
            let limit = map.get("maxItems").and_then(Value::as_u64);
            let limit = limit.map_or(first, |limit| limit.min(first));
            map.insert("maxItems".into(), limit.into());
        }
        _ => {}
    }
}

fn from_openapi(schema: &Value) -> Value {
    let Value::Object(schema) = schema else {
        return schema.clone();
    };
    let mut map: Map<String, Value> = schema
        .iter()
        .map(|(key, value)| (camel(key), value.clone()))
        .collect();
    match map.get("type").and_then(Value::as_str) {
        Some("TYPE_UNSPECIFIED") => {
            map.shift_remove("type");
        }
        Some(kind) => {
            let kind = kind.to_ascii_lowercase();
            map.insert("type".into(), kind.into());
        }
        None => {}
    }
    if map.get("format").and_then(Value::as_str) == Some("enum") {
        map.shift_remove("format");
    }
    for key in [
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
    ] {
        if let Some(value) = map.get_mut(key)
            && let Some(number) = whole(value)
        {
            *value = number.into();
        }
    }
    if let Some(items) = map.get_mut("items") {
        *items = from_openapi(items);
    }
    if let Some(Value::Array(branches)) = map.get_mut("anyOf") {
        for branch in branches {
            *branch = from_openapi(branch);
        }
    }
    let order = map.shift_remove("propertyOrdering").unwrap_or_default();
    if let Some(Value::Object(properties)) = map.get_mut("properties") {
        let mut ordered = Map::new();
        for name in list(&order).iter().filter_map(Value::as_str) {
            if let Some(property) = properties.shift_remove(name) {
                ordered.insert(name.to_string(), property);
            }
        }
        ordered.append(properties);
        for property in ordered.values_mut() {
            *property = from_openapi(property);
        }
        *properties = ordered;
    }
    if let Some(example) = map.shift_remove("example") {
        map.insert("examples".into(), json!([example]));
    }
    if map.shift_remove("nullable") == Some(Value::Bool(true)) {
        allow_null(&mut map);
    }
    map.into()
}

#[derive(Default)]
struct Reader {
    started: bool,
    finished: bool,
    calls: usize,
    prefix: String,
    reason: Option<StopReason>,
    detail: Option<String>,
    usage: Option<Usage>,
}

impl Reader {
    fn fail(&mut self, error: Error) -> Event {
        self.finished = true;
        Event::Error(error)
    }

    fn chunk(&mut self, body: &Value) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        if let Some(error) = field(body, "error") {
            let status = field(error, "code")
                .and_then(Value::as_u64)
                .and_then(|code| u16::try_from(code).ok())
                .filter(|code| (400..600).contains(code))
                .unwrap_or(502);
            return vec![self.fail(google_error(status, error))];
        }
        let blocked = field(body, "promptFeedback")
            .and_then(|feedback| text_field(feedback, "blockReason"))
            .filter(|reason| *reason != "BLOCK_REASON_UNSPECIFIED");
        let candidates = list(field(body, "candidates").unwrap_or(&Value::Null));
        let usage = field(body, "usageMetadata").map(read_usage);
        if candidates.is_empty() && usage.is_none() && blocked.is_none() {
            return Vec::new();
        }
        let counted = usage.is_some();
        self.usage = usage.or(self.usage);
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            let id = text_field(body, "responseId").map_or_else(unique_id, str::to_string);
            self.prefix = id
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
                .take(40)
                .collect();
            events.push(Event::Start {
                id,
                model: bare_model(text_field(body, "modelVersion").unwrap_or_default()).to_string(),
            });
        }
        if let (true, Some(reason)) = (candidates.is_empty(), blocked) {
            self.reason = Some(StopReason::ContentFilter);
            self.detail = Some(format!("Gemini blocked the prompt ({reason})."));
        }
        let first = candidates
            .iter()
            .find(|c| field(c, "index").and_then(Value::as_u64).unwrap_or(0) == 0);
        if let Some(candidate) = first
            && let Err(error) = self.candidate(candidate, &mut events)
        {
            events.push(self.fail(error));
            return events;
        }
        if counted {
            events.extend(self.finish());
        }
        events
    }

    fn candidate(&mut self, candidate: &Value, events: &mut Vec<Event>) -> Result<(), Error> {
        let parts = field(candidate, "content").and_then(|content| field(content, "parts"));
        for part in list(parts.unwrap_or(&Value::Null)) {
            self.part(part, events)?;
        }
        if let Some(reason) = text_field(candidate, "finishReason") {
            let message = text_field(candidate, "finishMessage");
            if let Some(stop) = read_reason(reason, message)? {
                self.reason = Some(stop);
                self.detail = message.map(str::to_string).or_else(|| {
                    (stop == StopReason::ContentFilter)
                        .then(|| format!("Gemini withheld the answer ({reason})."))
                });
            }
        }
        Ok(())
    }

    fn part(&mut self, part: &Value, events: &mut Vec<Event>) -> Result<(), Error> {
        let signature = text_field(part, "thoughtSignature").map(|data| Signature {
            origin: Format::Gemini,
            data: data.into(),
        });
        if let Some(call) = field(part, "functionCall") {
            let name = text_field(call, "name")
                .ok_or_else(|| bad_answer("The provider sent a tool call without a name."))?;
            let index = self.calls;
            self.calls += 1;
            events.push(Event::ToolCallStart {
                index,
                id: text_field(call, "id")
                    .map_or_else(|| format!("call_{}_{index}", self.prefix), str::to_string),
                name: name.to_string(),
                signature,
            });
            events.push(Event::ToolCallArguments {
                index,
                delta: read_args(call),
            });
            return Ok(());
        }
        let thought = is_thought(part);
        if field(part, "fileData").is_some() && !thought {
            return Err(Error::new(
                400,
                "unsupported_output",
                "The model answered with a link to a file. Use the Gemini API to receive it.",
            ));
        }
        if let Some(blob) = field(part, "inlineData").filter(|_| !thought) {
            events.push(Event::Media {
                mime: text_field(blob, "mimeType").unwrap_or_default().to_string(),
                data: standard_base64(text_field(blob, "data").unwrap_or_default())
                    .ok_or_else(|| bad_answer("The provider sent a file that is not base64."))?,
            });
        }
        if let Some(text) = text_field(part, "text") {
            events.push(if thought {
                Event::Reasoning(text.to_string())
            } else {
                Event::Text(text.to_string())
            });
        }
        if let Some(signature) = signature {
            events.push(Event::ReasoningSignature(signature));
        }
        Ok(())
    }

    fn finish(&mut self) -> Option<Event> {
        let reason = match self.reason? {
            StopReason::End if self.calls > 0 => StopReason::ToolCalls,
            reason => reason,
        };
        self.finished = true;
        Some(Event::Finish {
            reason,
            stop_sequence: None,
            detail: self.detail.take(),
            usage: self.usage,
        })
    }
}

impl StreamReader for Reader {
    fn read(&mut self, sse: &Sse) -> Vec<Event> {
        if self.finished || sse.data.trim().is_empty() {
            return Vec::new();
        }
        match serde_json::from_str(&sse.data) {
            Ok(body) => self.chunk(&body),
            Err(_) => vec![self.fail(bad_answer("The provider sent an answer that is not JSON."))],
        }
    }

    fn end(&mut self) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        let last = self.finish();
        vec![last.unwrap_or_else(|| self.fail(cut_short()))]
    }
}

fn unique_id() -> String {
    let hash = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    format!("{hash:016x}")
}

fn read_usage(usage: &Value) -> Usage {
    let count = |name: &str| field(usage, name).and_then(Value::as_u64).unwrap_or(0);
    let reasoning = count("thoughtsTokenCount");
    Usage {
        input: count("promptTokenCount") + count("toolUsePromptTokenCount"),
        cache_read: count("cachedContentTokenCount"),
        cache_write: 0,
        output: count("candidatesTokenCount") + reasoning,
        reasoning,
    }
}

fn write_usage(usage: &Usage) -> Value {
    let mut out = json!({
        "promptTokenCount": usage.input,
        "candidatesTokenCount": usage.output.saturating_sub(usage.reasoning),
        "totalTokenCount": usage.input + usage.output,
    });
    if usage.cache_read > 0 {
        out["cachedContentTokenCount"] = usage.cache_read.into();
    }
    if usage.reasoning > 0 {
        out["thoughtsTokenCount"] = usage.reasoning.into();
    }
    out
}

fn read_reason(reason: &str, message: Option<&str>) -> Result<Option<StopReason>, Error> {
    let fail = |status, code, text: &str| {
        let message = message.map_or_else(
            || format!("{text} ({reason})."),
            |message| format!("{text} ({reason}): {message}"),
        );
        Err(Error::new(status, code, message))
    };
    Ok(Some(match reason {
        "FINISH_REASON_UNSPECIFIED" => return Ok(None),
        "STOP" => StopReason::End,
        "MAX_TOKENS" | "CONTINUATION" => StopReason::Length,
        "SAFETY"
        | "RECITATION"
        | "LANGUAGE"
        | "OTHER"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "ESCALATION"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION" => StopReason::ContentFilter,
        "MALFORMED_FUNCTION_CALL" => {
            return fail(
                502,
                "bad_tool_call",
                "The model made a tool call that is not valid",
            );
        }
        "UNEXPECTED_TOOL_CALL" | "TOO_MANY_TOOL_CALLS" => {
            return fail(
                502,
                "bad_tool_call",
                "The model called tools it may not call",
            );
        }
        "MISSING_THOUGHT_SIGNATURE" => {
            return fail(
                400,
                "invalid_request",
                "An earlier tool call was sent back without its signature",
            );
        }
        "PUP_LIMITED_DISABLED" => {
            return fail(
                403,
                "permission_denied",
                "Google limited or disabled this account",
            );
        }
        _ => return fail(502, "bad_response", "The model stopped before finishing"),
    }))
}

fn finish_reason(reason: StopReason, broken_call: bool) -> &'static str {
    match reason {
        StopReason::Length => "MAX_TOKENS",
        StopReason::ContentFilter => "SAFETY",
        _ if broken_call => "MALFORMED_FUNCTION_CALL",
        StopReason::End | StopReason::StopSequence | StopReason::ToolCalls => "STOP",
    }
}

fn append_text(parts: &mut Vec<Value>, text: &str, thought: bool) -> bool {
    if let Some(Value::Object(last)) = parts.last_mut()
        && !last.contains_key("thoughtSignature")
        && last.contains_key("thought") == thought
        && let Some(Value::String(before)) = last.get_mut("text")
    {
        before.push_str(text);
        return true;
    }
    if !text.is_empty() {
        parts.push(text_part(text, thought));
    }
    false
}

fn text_part(text: &str, thought: bool) -> Value {
    if thought {
        json!({"text": text, "thought": true})
    } else {
        json!({"text": text})
    }
}

fn attach_signature(parts: &mut Vec<Value>, signature: &str, joined: bool) {
    if !joined
        && let Some(Value::Object(last)) = parts.last_mut()
        && (last.contains_key("text") || last.contains_key("inlineData"))
        && !last.contains_key("thoughtSignature")
    {
        last.insert("thoughtSignature".into(), signature.into());
        return;
    }
    parts.push(json!({"text": "", "thoughtSignature": signature}));
}

struct Answer {
    id: Option<String>,
    model: String,
}

impl Answer {
    fn new(request: &Request) -> Self {
        Self {
            id: None,
            model: bare_model(&request.model).to_string(),
        }
    }

    fn start(&mut self, id: &str, model: &str) {
        self.id = Some(id.to_string());
        if !model.is_empty() {
            self.model = model.to_string();
        }
    }

    fn body(&self, parts: Vec<Value>) -> Value {
        let mut body = json!({
            "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}],
            "modelVersion": self.model,
        });
        if let Some(id) = &self.id {
            body["responseId"] = id.as_str().into();
        }
        body
    }

    fn last(
        &self,
        parts: Vec<Value>,
        reason: &str,
        detail: Option<&str>,
        usage: Option<&Usage>,
    ) -> Value {
        let mut body = self.body(parts);
        body["candidates"][0]["finishReason"] = reason.into();
        if let Some(detail) = detail {
            body["candidates"][0]["finishMessage"] = detail.into();
        }
        if let Some(usage) = usage {
            body["usageMetadata"] = write_usage(usage);
        }
        body
    }
}

struct Writer {
    answer: Answer,
    thinking: bool,
    called: bool,
    calls: BTreeMap<usize, (Value, String)>,
}

impl Writer {
    fn take_calls(&mut self) -> (Vec<Value>, bool) {
        let mut parts = Vec::new();
        let mut broken = false;
        for (mut part, arguments) in std::mem::take(&mut self.calls).into_values() {
            match object(&arguments) {
                Some(args) => {
                    part["functionCall"]["args"] = args;
                    parts.push(part);
                }
                None => broken = true,
            }
        }
        (parts, broken)
    }

    fn send(&mut self, part: Value) -> Vec<Sse> {
        let mut parts = Vec::new();
        self.calls.retain(|_, (call, arguments)| {
            let args = object(arguments).filter(|_| !arguments.trim().is_empty());
            let Some(args) = args else {
                return true;
            };
            call["functionCall"]["args"] = args;
            parts.push(call.take());
            false
        });
        parts.push(part);
        vec![sse(&self.answer.body(parts))]
    }
}

fn sse(body: &Value) -> Sse {
    Sse {
        event: None,
        data: body.to_string(),
    }
}

impl StreamWriter for Writer {
    fn write(&mut self, event: &Event) -> Vec<Sse> {
        match event {
            Event::Start { id, model } => {
                self.answer.start(id, model);
                Vec::new()
            }
            Event::Text(text) | Event::Reasoning(text) => {
                if text.is_empty() {
                    return Vec::new();
                }
                self.thinking = matches!(event, Event::Reasoning(_));
                self.send(text_part(text, self.thinking))
            }
            Event::ReasoningSignature(signature) => {
                let mut part = text_part("", self.thinking);
                part["thoughtSignature"] = write_signature(signature).into();
                self.send(part)
            }
            Event::Media { mime, data } => {
                self.thinking = false;
                self.send(json!({"inlineData": {"mimeType": mime, "data": data}}))
            }
            Event::ToolCallStart {
                index,
                id,
                name,
                signature,
            } => {
                let signature = write_call_signature(signature.as_ref(), !self.called);
                self.called = true;
                let part = call_part(id, name, signature.as_deref());
                self.calls.insert(*index, (part, String::new()));
                Vec::new()
            }
            Event::ToolCallArguments { index, delta } => {
                if let Some((_, arguments)) = self.calls.get_mut(index) {
                    arguments.push_str(delta);
                }
                Vec::new()
            }
            Event::Finish {
                reason,
                detail,
                usage,
                ..
            } => {
                let (mut parts, broken) = self.take_calls();
                if parts.is_empty() {
                    parts.push(text_part("", false));
                }
                let reason = finish_reason(*reason, broken);
                let body = self
                    .answer
                    .last(parts, reason, detail.as_deref(), usage.as_ref());
                vec![sse(&body)]
            }
            Event::Error(error) => vec![sse(&Gemini.write_error(error))],
        }
    }
}

fn google_error(status: u16, error: &Value) -> Error {
    let details = list(field(error, "details").unwrap_or(&Value::Null));
    let bad_key = details
        .iter()
        .any(|detail| text_field(detail, "reason") == Some("API_KEY_INVALID"));
    let code = match status {
        _ if bad_key => "authentication",
        401 => "authentication",
        403 => "permission_denied",
        404 => "not_found",
        429 => "rate_limited",
        400..=499 => "invalid_request",
        _ => "provider_error",
    };
    let message = text_field(error, "message").map_or_else(
        || format!("The provider answered with status {status}."),
        str::to_string,
    );
    Error {
        retry_after: details
            .iter()
            .find_map(|detail| text_field(detail, "retryDelay"))
            .and_then(|delay| delay.strip_suffix('s')?.parse::<f64>().ok())
            .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
            .map(|seconds| seconds.ceil() as u64),
        ..Error::new(status, code, message)
    }
}

fn status_name(status: u16) -> &'static str {
    match status {
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        499 => "CANCELLED",
        501 => "UNIMPLEMENTED",
        502 | 503 => "UNAVAILABLE",
        504 => "DEADLINE_EXCEEDED",
        500.. => "INTERNAL",
        _ => "INVALID_ARGUMENT",
    }
}
