use provider_soup::config::Format;
use provider_soup::error::Error;
use provider_soup::format::anthropic::AnthropicMessages;
use provider_soup::format::openai_responses::OpenaiResponses;
use provider_soup::format::{Codec, Sse};
use provider_soup::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Value, json};
use std::collections::HashMap;

fn read(body: Value) -> Request {
    OpenaiResponses.read_request(&body).unwrap()
}

fn refusal(body: Value) -> String {
    let error = OpenaiResponses.read_request(&body).unwrap_err();
    assert_eq!(error.status, 400);
    error.message
}

fn text(text: &str) -> Part {
    Part::Text(text.into())
}

fn user(parts: Vec<Part>) -> Message {
    Message {
        role: Role::User,
        parts,
    }
}

fn assistant(parts: Vec<Part>) -> Message {
    Message {
        role: Role::Assistant,
        parts,
    }
}

fn own(data: &str) -> Signature {
    Signature {
        origin: Format::OpenaiResponses,
        data: data.into(),
    }
}

fn foreign(origin: Format, data: &str) -> Signature {
    Signature {
        origin,
        data: data.into(),
    }
}

fn media(mime: &str, data: &str, name: Option<&str>, detail: Option<&str>) -> Part {
    Part::Media {
        mime: mime.into(),
        data: data.into(),
        name: name.map(Into::into),
        detail: detail.map(Into::into),
    }
}

fn start() -> Event {
    Event::Start {
        id: "resp_1".into(),
        model: "gpt".into(),
    }
}

fn call(index: usize, id: &str, name: &str) -> Event {
    Event::ToolCallStart {
        index,
        id: id.into(),
        name: name.into(),
        signature: None,
    }
}

fn arguments(index: usize, delta: &str) -> Event {
    Event::ToolCallArguments {
        index,
        delta: delta.into(),
    }
}

fn finish(reason: StopReason) -> Event {
    Event::Finish {
        reason,
        stop_sequence: None,
        detail: None,
        usage: Some(USAGE),
    }
}

const USAGE: Usage = Usage {
    input: 100,
    cache_read: 60,
    cache_write: 10,
    output: 40,
    reasoning: 25,
};

fn usage_json() -> Value {
    json!({
        "input_tokens": 100,
        "input_tokens_details": { "cached_tokens": 60, "cache_write_tokens": 10 },
        "output_tokens": 40,
        "output_tokens_details": { "reasoning_tokens": 25 },
        "total_tokens": 140,
    })
}

fn sse(data: Value) -> Sse {
    Sse {
        event: data["type"].as_str().map(Into::into),
        data: data.to_string(),
    }
}

fn read_stream(events: &[Value]) -> Vec<Event> {
    let mut reader = OpenaiResponses.stream_reader();
    let mut out = Vec::new();
    for event in events {
        out.extend(reader.read(&sse(event.clone())));
    }
    out.extend(reader.end());
    out
}

fn write_stream(request: &Request, events: &[Event]) -> Vec<Value> {
    let mut writer = OpenaiResponses.stream_writer(request);
    let stream: Vec<Sse> = events.iter().flat_map(|e| writer.write(e)).collect();
    stream
        .iter()
        .map(|sse| {
            let data: Value = serde_json::from_str(&sse.data).unwrap();
            assert_eq!(sse.event.as_deref(), data["type"].as_str());
            data
        })
        .collect()
}

fn kinds(stream: &[Value]) -> Vec<&str> {
    stream.iter().map(|e| e["type"].as_str().unwrap()).collect()
}

fn joined(events: Vec<Event>) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    for event in events {
        match (out.last_mut(), &event) {
            (Some(Event::Text(last)), Event::Text(more))
            | (Some(Event::Reasoning(last)), Event::Reasoning(more)) => last.push_str(more),
            (
                Some(Event::ToolCallArguments { index, delta }),
                Event::ToolCallArguments {
                    index: next,
                    delta: more,
                },
            ) if index == next => delta.push_str(more),
            _ => out.push(event),
        }
    }
    out
}

fn check_like_an_sdk(stream: &[Value]) -> Value {
    let mut items: Vec<Value> = Vec::new();
    let mut texts: HashMap<u64, String> = HashMap::new();
    let mut done = 0;
    for (number, event) in stream.iter().enumerate() {
        assert_eq!(event["sequence_number"], json!(number));
        let kind = event["type"].as_str().unwrap();
        if number == 0 {
            assert_eq!(kind, "response.created");
        }
        let Some(index) = event["output_index"].as_u64() else {
            continue;
        };
        if kind == "response.output_item.added" {
            assert_eq!(index, items.len() as u64);
            assert_eq!(event["item"]["status"], "in_progress");
            items.push(event["item"].clone());
            continue;
        }
        let item = &mut items[usize::try_from(index).unwrap()];
        if kind == "response.output_item.done" {
            assert_eq!(item["id"], event["item"]["id"]);
            assert_eq!(item["type"], event["item"]["type"]);
            *item = event["item"].clone();
            done += 1;
            continue;
        }
        assert_eq!(item["id"], event["item_id"]);
        let seen = texts.entry(index).or_default();
        if kind.ends_with(".delta") {
            seen.push_str(event["delta"].as_str().unwrap());
        } else if kind.ends_with("arguments.done") {
            assert_eq!(event["arguments"], json!(seen));
        } else if kind.ends_with("text.done") {
            assert_eq!(event["text"], json!(seen));
        } else if kind.ends_with("part.done") {
            let part = &event["part"];
            let text = part.get("text").or_else(|| part.get("refusal"));
            assert_eq!(text, Some(&json!(seen)));
        }
    }
    let last = &stream[stream.len() - 1];
    let response = last["response"].clone();
    let status = response["status"].as_str().unwrap();
    assert_eq!(last["type"], json!(format!("response.{status}")));
    assert_eq!(response["id"], stream[0]["response"]["id"]);
    assert_eq!(response["created_at"], stream[0]["response"]["created_at"]);
    if status != "failed" {
        assert_eq!(done, items.len());
        assert_eq!(response["output"], json!(items));
    }
    response
}

#[test]
fn reads_a_plain_question() {
    let request = read(json!({
        "model": "openai/gpt",
        "instructions": "Be brief.",
        "input": "Hi",
        "max_output_tokens": 50,
        "temperature": 0.5,
        "top_p": 0.9,
        "stream": true,
        "store": true,
        "metadata": { "a": "b" },
        "reasoning": { "effort": "low", "summary": "auto", "context": "auto" },
        "text": { "verbosity": "low", "format": { "type": "text" } },
        "previous_response_id": null,
    }));
    assert_eq!(request.model, "openai/gpt");
    assert_eq!(request.system, ["Be brief."]);
    assert_eq!(request.messages, [user(vec![text("Hi")])]);
    assert_eq!(request.max_output_tokens, Some(50));
    assert_eq!(request.temperature, Some(0.5));
    assert_eq!(request.top_p, Some(0.9));
    assert_eq!(request.reasoning_effort.as_deref(), Some("low"));
    assert_eq!(request.reasoning_summary.as_deref(), Some("auto"));
    assert_eq!(request.output_schema, None);
    assert!(request.stream);
    assert_eq!(
        Value::Object(request.extra),
        json!({
            "reasoning": { "context": "auto" },
            "text": { "verbosity": "low" },
            "store": true,
            "metadata": { "a": "b" },
        })
    );
}

fn conversation() -> Value {
    json!([
        { "role": "developer", "content": "Use tools." },
        { "role": "user", "content": [
            { "type": "input_text", "text": "Look" },
            { "type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high" },
            { "type": "input_image", "image_url": "https://x.test/cat.jpg?size=1", "detail": "auto" },
            { "type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,BBBB", "detail": "low" },
            { "type": "input_file", "file_url": "https://x.test/report" },
            { "type": "input_audio", "audio_url": "data:audio/wav;base64,CCCC" },
        ] },
        { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "Hm" }], "encrypted_content": "enc" },
        { "type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [
            { "type": "output_text", "text": "Checking", "annotations": [] },
        ] },
        { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "a", "arguments": "{\"x\":1}" },
        { "type": "function_call", "id": "fc_2", "call_id": "c2", "name": "b", "arguments": "{}" },
        { "type": "function_call_output", "call_id": "c1", "output": "one" },
        { "type": "function_call_output", "call_id": "c2", "output": [
            { "type": "input_text", "text": "two" },
            { "type": "input_image", "image_url": "data:image/png;base64,DDDD", "detail": "auto" },
        ] },
        { "role": "developer", "content": "Be careful." },
        { "role": "user", "content": "Go on" },
    ])
}

#[test]
fn reads_a_conversation() {
    let request = read(json!({ "model": "m", "input": conversation() }));
    let link = |mime: &str, url: &str, detail: Option<&str>| Part::MediaUrl {
        mime: Some(mime.into()),
        url: url.into(),
        name: None,
        detail: detail.map(Into::into),
    };
    let tool_call = |id: &str, name: &str, arguments: &str| Part::ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: arguments.into(),
        signature: None,
    };
    let result = |id: &str, content: Vec<Part>| Part::ToolResult {
        id: id.into(),
        content,
        is_error: false,
    };
    assert_eq!(request.system, ["Use tools."]);
    assert_eq!(
        request.messages,
        [
            user(vec![
                text("Look"),
                media("image/png", "AAAA", None, Some("high")),
                link("image/jpeg", "https://x.test/cat.jpg?size=1", Some("auto")),
                media("application/pdf", "BBBB", Some("a.pdf"), Some("low")),
                link("application/pdf", "https://x.test/report", None),
                media("audio/wav", "CCCC", None, None),
            ]),
            assistant(vec![
                Part::Reasoning {
                    text: "Hm".into(),
                    signature: Some(own("rs_1:enc")),
                },
                text("Checking"),
                tool_call("c1", "a", "{\"x\":1}"),
                tool_call("c2", "b", "{}"),
            ]),
            user(vec![
                result("c1", vec![text("one")]),
                result(
                    "c2",
                    vec![text("two"), media("image/png", "DDDD", None, Some("auto"))]
                ),
            ]),
            Message {
                role: Role::Developer,
                parts: vec![text("Be careful.")],
            },
            user(vec![text("Go on")]),
        ]
    );
}

#[test]
fn a_request_survives_a_round_trip() {
    let shape = json!({ "type": "object", "properties": {}, "additionalProperties": false });
    let request = read(json!({
        "model": "m",
        "instructions": "Be brief.",
        "input": conversation(),
        "tools": [
            { "type": "function", "name": "a", "description": "A", "parameters": shape, "strict": true },
            { "type": "function", "name": "b", "parameters": { "type": "object" }, "strict": false },
        ],
        "tool_choice": { "type": "function", "name": "a" },
        "parallel_tool_calls": false,
        "max_output_tokens": 9,
        "temperature": 1.0,
        "top_p": 0.5,
        "reasoning": { "effort": "high", "summary": "detailed" },
        "text": { "format": { "type": "json_schema", "name": "out", "schema": shape, "strict": true } },
        "stream": true,
    }));
    assert_eq!(request.tool_choice, Some(ToolChoice::Named("a".into())));
    assert_eq!(
        request.output_schema,
        Some(OutputSchema {
            name: "out".into(),
            schema: Some(shape),
            strict: true,
        })
    );
    let body = OpenaiResponses.write_request(&request).unwrap();
    assert_eq!(body["store"], false);
    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    let mut again = read(body);
    again.extra.clear();
    assert_eq!(again.system, ["Be brief.\n\nUse tools."]);
    again.system.clone_from(&request.system);
    assert_eq!(again, request);
}

#[test]
fn writes_what_the_api_needs() {
    let request = Request {
        model: "gpt".into(),
        messages: vec![
            user(vec![media("text/csv", "QQ==", None, None)]),
            assistant(vec![
                Part::Reasoning {
                    text: "unsigned".into(),
                    signature: None,
                },
                Part::Reasoning {
                    text: String::new(),
                    signature: Some(own("rs_9:enc")),
                },
                Part::Reasoning {
                    text: "elsewhere".into(),
                    signature: Some(foreign(Format::Gemini, "thought")),
                },
                Part::ToolCall {
                    id: "c".into(),
                    name: "now".into(),
                    arguments: String::new(),
                    signature: Some(foreign(Format::Gemini, "thought")),
                },
            ]),
            user(vec![Part::ToolResult {
                id: "c".into(),
                content: vec![],
                is_error: true,
            }]),
        ],
        tools: vec![Tool {
            name: "now".into(),
            description: None,
            parameters: json!({ "type": "object" }),
            strict: None,
        }],
        top_k: Some(4),
        seed: Some(1),
        presence_penalty: Some(0.1),
        frequency_penalty: Some(0.1),
        ..Request::default()
    };
    assert_eq!(OpenaiResponses.path(&request), "/responses");
    assert_eq!(
        OpenaiResponses.write_request(&request).unwrap(),
        json!({
            "model": "gpt",
            "input": [
                { "type": "message", "role": "user", "content": [
                    { "type": "input_file", "filename": "file.csv", "file_data": "data:text/csv;base64,QQ==" },
                ] },
                { "type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": "enc" },
                { "type": "function_call", "call_id": "c", "name": "now", "arguments": "{}" },
                { "type": "function_call_output", "call_id": "c", "output": "Error: the tool failed." },
            ],
            "tools": [{ "type": "function", "name": "now", "parameters": { "type": "object" }, "strict": false }],
            "store": false,
            "stream": false,
        })
    );
}

#[test]
fn refuses_to_write_what_the_api_lacks() {
    let stop = Request {
        stop: vec!["END".into()],
        ..Request::default()
    };
    let audio = Request {
        messages: vec![assistant(vec![media("audio/wav", "AA", None, None)])],
        ..Request::default()
    };
    for request in [stop, audio] {
        assert_eq!(
            OpenaiResponses.write_request(&request).unwrap_err().status,
            400
        );
    }
}

#[test]
fn refuses_what_cannot_be_converted() {
    for (name, value) in [
        ("previous_response_id", json!("resp_0")),
        ("conversation", json!("conv_0")),
        ("prompt", json!({ "id": "p" })),
        ("background", json!(true)),
        ("context_management", json!([{ "type": "compaction" }])),
        ("moderation", json!({ "model": "omni" })),
        ("top_logprobs", json!(3)),
    ] {
        let mut body = json!({ "model": "m", "input": "Hi" });
        body[name] = value;
        assert!(refusal(body).starts_with(name), "{name}");
    }
    for kind in [
        "web_search",
        "file_search",
        "mcp",
        "code_interpreter",
        "custom",
    ] {
        let message = refusal(
            json!({ "model": "m", "input": "Hi", "tools": [{ "type": kind, "name": "x" }] }),
        );
        assert!(message.starts_with("tools[0].type") && message.contains(kind));
    }
    for (item, place) in [
        (
            json!({ "type": "item_reference", "id": "msg_1" }),
            "input[0]",
        ),
        (json!({ "id": "msg_1" }), "input[0]"),
        (
            json!({ "type": "web_search_call", "id": "ws_1" }),
            "input[0].type",
        ),
        (
            json!({ "type": "compaction", "encrypted_content": "x" }),
            "input[0].type",
        ),
        (
            json!({ "role": "user", "content": [{ "type": "input_image", "file_id": "file_1" }] }),
            "input[0].content[0].file_id",
        ),
        (
            json!({ "role": "user", "content": [{ "type": "input_image", "image_url": "data:image/png,x" }] }),
            "input[0].content[0].image_url",
        ),
        (json!({ "role": "tool", "content": "x" }), "input[0].role"),
        (
            json!({ "type": "function_call_output", "output": "x" }),
            "input[0].call_id",
        ),
    ] {
        let message = refusal(json!({ "model": "m", "input": [item] }));
        assert!(message.starts_with(place), "{message}");
    }
}

#[test]
fn names_the_wrong_field() {
    assert!(refusal(json!([])).contains("JSON object"));
    assert!(refusal(json!({ "input": "Hi" })).starts_with("model"));
    assert!(refusal(json!({ "model": "m" })).starts_with("input"));
    for (name, value) in [
        ("input", json!(3)),
        ("instructions", json!([])),
        ("max_output_tokens", json!("9")),
        ("temperature", json!("hot")),
        ("stream", json!("yes")),
        ("tools", json!({})),
        ("tool_choice", json!("maybe")),
        ("reasoning", json!("high")),
        (
            "text",
            json!({ "format": { "type": "json_schema", "name": "x" } }),
        ),
    ] {
        let mut body = json!({ "model": "m", "input": "Hi" });
        body[name] = value;
        assert!(refusal(body).starts_with(name), "{name}");
    }
}

#[test]
fn allowed_tools_narrow_the_list() {
    let tool = |name: &str| json!({ "type": "function", "name": name, "parameters": null });
    let request = read(json!({
        "model": "m",
        "input": "Hi",
        "tools": [tool("a"), tool("b")],
        "tool_choice": { "type": "allowed_tools", "mode": "required", "tools": [{ "type": "function", "name": "b" }] },
    }));
    assert_eq!(request.tool_choice, Some(ToolChoice::Required));
    assert_eq!(request.tools.len(), 1);
    assert_eq!(request.tools[0].name, "b");
    assert_eq!(request.tools[0].parameters["type"], "object");
}

#[test]
fn json_mode_has_no_schema() {
    let text = json!({ "format": { "type": "json_object" } });
    let request = read(json!({ "model": "m", "input": "Hi", "text": text }));
    assert_eq!(request.output_schema.as_ref().unwrap().schema, None);
    let body = OpenaiResponses.write_request(&request).unwrap();
    assert_eq!(body["text"], text);
}

#[test]
fn asks_for_a_summary_only_when_the_client_did() {
    let write = |effort: Option<&str>, summary: Option<&str>| {
        let request = Request {
            reasoning_effort: effort.map(Into::into),
            reasoning_summary: summary.map(Into::into),
            ..Request::default()
        };
        let body = OpenaiResponses.write_request(&request).unwrap();
        (body["reasoning"].clone(), body.get("include").is_some())
    };
    assert_eq!(write(None, None), (Value::Null, false));
    assert_eq!(write(Some("low"), None), (json!({ "effort": "low" }), true));
    assert_eq!(
        write(None, Some("auto")),
        (json!({ "summary": "auto" }), true)
    );
    assert_eq!(
        write(Some("none"), Some("other")),
        (json!({ "effort": "none" }), false)
    );
}

fn answer(status: &str) -> Value {
    json!({
        "id": "resp_1",
        "object": "response",
        "model": "gpt",
        "status": status,
        "output": [
            { "type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": [
                { "type": "summary_text", "text": "One" },
                { "type": "summary_text", "text": "Two" },
            ] },
            { "type": "web_search_call", "id": "ws_1", "status": "completed" },
            { "type": "message", "id": "msg_1", "role": "assistant", "content": [
                { "type": "output_text", "text": "Hello", "annotations": [] },
            ] },
            { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "a", "arguments": "{\"x\":1}" },
        ],
        "usage": usage_json(),
    })
}

fn answer_events() -> Vec<Event> {
    vec![
        start(),
        Event::Reasoning("One\n\nTwo".into()),
        Event::ReasoningSignature(own("rs_1:enc")),
        Event::Text("Hello".into()),
        call(0, "c1", "a"),
        arguments(0, "{\"x\":1}"),
        finish(StopReason::ToolCalls),
    ]
}

fn answer_stream() -> Vec<Value> {
    let mut events = vec![
        json!({ "type": "response.created", "response": { "id": "resp_1", "model": "gpt", "output": [] } }),
        json!({ "type": "response.in_progress", "response": { "id": "resp_1", "model": "gpt", "output": [] } }),
        json!({ "type": "response.output_item.added", "output_index": 0, "item": { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "partial" } }),
    ];
    for (index, part) in ["One", "Two"].into_iter().enumerate() {
        events.push(json!({ "type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": index, "part": { "type": "summary_text", "text": "" } }));
        for piece in part.chars() {
            events.push(json!({ "type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": index, "delta": piece, "obfuscation": "zz" }));
        }
        events.push(json!({ "type": "response.reasoning_summary_text.done", "output_index": 0, "summary_index": index, "text": part }));
    }
    let output = answer("completed")["output"].clone();
    events.extend([
        json!({ "type": "response.output_item.done", "output_index": 0, "item": output[0] }),
        json!({ "type": "response.output_item.added", "output_index": 1, "item": output[1] }),
        json!({ "type": "response.web_search_call.searching", "output_index": 1, "item_id": "ws_1" }),
        json!({ "type": "response.output_item.done", "output_index": 1, "item": output[1] }),
        json!({ "type": "response.brand_new_event", "delta": "ignored" }),
        json!({ "type": "response.output_item.added", "output_index": 2, "item": { "type": "message", "id": "msg_1", "content": [] } }),
        json!({ "type": "response.content_part.added", "output_index": 2, "content_index": 0, "part": { "type": "output_text", "text": "" } }),
    ]);
    for piece in ["H", "e", "l", "l", "o"] {
        events.push(json!({ "type": "response.output_text.delta", "output_index": 2, "content_index": 0, "delta": piece }));
    }
    events.extend([
        json!({ "type": "response.output_text.done", "output_index": 2, "content_index": 0, "text": "Hello" }),
        json!({ "type": "response.output_item.done", "output_index": 2, "item": output[2] }),
        json!({ "type": "response.output_item.added", "output_index": 3, "item": { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "a", "arguments": "" } }),
    ]);
    for piece in ["{\"", "x\"", ":", "1", "}"] {
        events.push(json!({ "type": "response.function_call_arguments.delta", "output_index": 3, "item_id": "fc_1", "delta": piece }));
    }
    events.extend([
        json!({ "type": "response.function_call_arguments.done", "output_index": 3, "arguments": "{\"x\":1}" }),
        json!({ "type": "response.output_item.done", "output_index": 3, "item": output[3] }),
        json!({ "type": "response.completed", "response": answer("completed") }),
    ]);
    events
}

#[test]
fn reads_a_whole_answer() {
    let events = OpenaiResponses.read_response(&answer("completed")).unwrap();
    assert_eq!(events, answer_events());
}

#[test]
fn reads_a_stream_in_small_pieces() {
    assert_eq!(joined(read_stream(&answer_stream())), answer_events());
}

#[test]
fn a_cut_stream_is_an_error() {
    let stream = answer_stream();
    for length in 0..stream.len() {
        let events = read_stream(&stream[..length]);
        assert!(
            matches!(events.last(), Some(Event::Error(error)) if error.status == 502),
            "{length}"
        );
    }
    let ended = read_stream(&stream);
    assert!(matches!(ended.last(), Some(Event::Finish { .. })));
}

#[test]
fn reads_items_that_were_never_streamed() {
    let output = answer("completed")["output"].clone();
    let created =
        json!({ "type": "response.created", "response": { "id": "resp_1", "model": "gpt" } });
    let completed = json!({ "type": "response.completed", "response": answer("completed") });
    let mut only_done = vec![created.clone()];
    for index in 0..4 {
        only_done.push(json!({ "type": "response.output_item.done", "output_index": index, "item": output[index] }));
    }
    only_done.push(completed.clone());
    assert_eq!(read_stream(&only_done), answer_events());
    assert_eq!(read_stream(&[created, completed]), answer_events());
}

#[test]
fn reads_why_an_answer_stopped() {
    let ending = |change: &dyn Fn(&mut Value)| {
        let mut body =
            json!({ "id": "resp_1", "model": "gpt", "status": "completed", "output": [] });
        change(&mut body);
        let kind = format!("response.{}", body["status"].as_str().unwrap());
        let whole = OpenaiResponses.read_response(&body).unwrap();
        assert_eq!(
            whole,
            read_stream(&[json!({ "type": kind, "response": body })])
        );
        whole.last().cloned().unwrap()
    };
    let stopped = |reason| Event::Finish {
        reason,
        stop_sequence: None,
        detail: None,
        usage: None,
    };
    assert_eq!(ending(&|_| ()), stopped(StopReason::End));
    let late = ending(&|body| {
        body["status"] = json!("incomplete");
        body["incomplete_details"] = json!({ "reason": "reasoning_deadline_exceeded" });
    });
    assert!(matches!(
        late,
        Event::Finish { reason: StopReason::Length, detail: Some(detail), .. }
            if detail == "reasoning_deadline_exceeded"
    ));
    for (cause, reason) in [
        ("max_output_tokens", StopReason::Length),
        ("content_filter", StopReason::ContentFilter),
    ] {
        let event = ending(&|body| {
            body["status"] = json!("incomplete");
            body["incomplete_details"] = json!({ "reason": cause });
        });
        assert_eq!(event, stopped(reason));
    }
    let refused = ending(&|body| {
        body["output"] =
            json!([{ "type": "message", "content": [{ "type": "refusal", "refusal": "No" }] }]);
    });
    assert_eq!(refused, stopped(StopReason::ContentFilter));
    for (code, status) in [
        ("rate_limit_exceeded", 429),
        ("server_error", 500),
        ("invalid_prompt", 400),
        ("insufficient_quota", 402),
        ("something_new", 502),
    ] {
        let event = ending(&|body| {
            body["status"] = json!("failed");
            body["error"] = json!({ "code": code, "message": "Broken" });
        });
        assert_eq!(event, Event::Error(Error::new(status, code, "Broken")));
    }
}

#[test]
fn reads_error_events_and_bad_json() {
    for event in [
        json!({ "type": "error", "code": "server_is_overloaded", "message": "Busy", "param": null }),
        json!({ "type": "error", "error": { "code": "server_is_overloaded", "message": "Busy" } }),
    ] {
        assert_eq!(
            read_stream(&[event]),
            [Event::Error(Error::new(
                503,
                "server_is_overloaded",
                "Busy"
            ))]
        );
    }
    let mut reader = OpenaiResponses.stream_reader();
    let broken = Sse {
        event: None,
        data: "{\"type\":".into(),
    };
    assert!(matches!(reader.read(&broken)[..], [Event::Error(_)]));
    assert!(reader.end().is_empty());
}

#[test]
fn refuses_answers_in_another_format() {
    for body in [
        json!({ "choices": [] }),
        json!("text"),
        json!({ "status": "queued", "output": [] }),
    ] {
        let error = OpenaiResponses.read_response(&body).unwrap_err();
        assert_eq!(error.status, 502);
    }
}

#[test]
fn writes_the_full_event_sequence() {
    let request = read(json!({
        "model": "openai/gpt",
        "instructions": "Be brief.",
        "input": "Hi",
        "tools": [{ "type": "function", "name": "a", "parameters": { "type": "object" }, "strict": true }],
        "metadata": { "k": "v" },
    }));
    let events = [
        start(),
        Event::Reasoning("H".into()),
        Event::Reasoning("m".into()),
        Event::ReasoningSignature(own("sig")),
        Event::Text("Hel".into()),
        Event::Text(String::new()),
        Event::Text("lo".into()),
        call(0, "c1", "a"),
        arguments(0, "{\"x\""),
        arguments(0, ":1}"),
        finish(StopReason::ToolCalls),
        Event::Text("late".into()),
    ];
    let stream = write_stream(&request, &events);
    assert_eq!(
        kinds(&stream),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let response = check_like_an_sdk(&stream);
    assert_eq!(response["id"], "resp_1");
    assert_eq!(response["model"], "gpt");
    assert_eq!(response["instructions"], "Be brief.");
    assert_eq!(response["metadata"], json!({ "k": "v" }));
    assert_eq!(response["tools"][0]["name"], "a");
    assert_eq!(response["usage"], usage_json());
    assert_eq!(response["error"], Value::Null);
    let output = &response["output"];
    assert_eq!(output[0]["encrypted_content"], "sig");
    assert_eq!(output[0]["summary"][0]["text"], "Hm");
    assert_eq!(output[1]["content"][0]["text"], "Hello");
    assert_eq!(output[2]["arguments"], "{\"x\":1}");
    assert_eq!(output[2]["call_id"], "c1");
}

#[test]
fn parallel_calls_may_interleave() {
    let stream = write_stream(
        &Request::default(),
        &[
            start(),
            call(0, "c1", "a"),
            call(1, "c2", "b"),
            call(2, "c3", "c"),
            arguments(1, "{\"y\":"),
            arguments(0, "{\"x\":1}"),
            arguments(1, "2}"),
            finish(StopReason::ToolCalls),
        ],
    );
    let output = check_like_an_sdk(&stream)["output"].clone();
    assert_eq!(output[0]["arguments"], "{\"x\":1}");
    assert_eq!(output[1]["arguments"], "{\"y\":2}");
    assert_eq!(output[2]["arguments"], "{}");
}

#[test]
fn writes_incomplete_answers() {
    for (reason, cause) in [
        (StopReason::Length, "max_output_tokens"),
        (StopReason::ContentFilter, "content_filter"),
    ] {
        let events = [
            start(),
            Event::Text("Hel".into()),
            call(0, "c1", "a"),
            arguments(0, "{\"x\":1}"),
            call(1, "c2", "a"),
            arguments(1, "{\"x"),
            finish(reason),
        ];
        let response = check_like_an_sdk(&write_stream(&Request::default(), &events));
        assert_eq!(response["status"], "incomplete");
        assert_eq!(response["incomplete_details"]["reason"], cause);
        assert_eq!(response["output"][0]["status"], "completed");
        assert_eq!(response["output"][1]["status"], "completed");
        assert_eq!(response["output"][2]["status"], "incomplete");
    }
    let events = [
        start(),
        Event::Text("Hel".into()),
        finish(StopReason::Length),
    ];
    let response = check_like_an_sdk(&write_stream(&Request::default(), &events));
    assert_eq!(response["output"][0]["status"], "incomplete");
}

#[test]
fn writes_failures_without_finishing_tool_calls() {
    let events = [
        start(),
        call(0, "c1", "delete"),
        arguments(0, "{\"path\":\"/"),
        Event::Error(Error::new(503, "overloaded", "Busy")),
    ];
    let stream = write_stream(&Request::default(), &events);
    assert!(!kinds(&stream).contains(&"response.output_item.done"));
    let response = check_like_an_sdk(&stream);
    assert_eq!(
        response["error"],
        json!({ "code": "server_error", "message": "Busy" })
    );
    assert_eq!(response["output"][0]["status"], "incomplete");
    for (error, code) in [
        (Error::new(429, "rate_limited", "x"), "rate_limit_exceeded"),
        (Error::new(400, "invalid_request", "x"), "invalid_prompt"),
        (
            Error::new(402, "insufficient_quota", "x"),
            "insufficient_quota",
        ),
    ] {
        let stream = write_stream(&Request::default(), &[Event::Error(error)]);
        assert_eq!(
            kinds(&stream),
            [
                "response.created",
                "response.in_progress",
                "response.failed"
            ]
        );
        assert_eq!(check_like_an_sdk(&stream)["error"]["code"], code);
    }
}

#[test]
fn an_answer_survives_a_round_trip() {
    let mut expected = answer_events();
    let body = OpenaiResponses.write_response(&Request::default(), &expected);
    assert_eq!(body["status"], "completed");
    assert_eq!(body["output"][0]["encrypted_content"], "enc");
    expected[2] = Event::ReasoningSignature(own("enc"));
    assert_eq!(OpenaiResponses.read_response(&body).unwrap(), expected);

    let stream = write_stream(&Request::default(), &answer_events());
    assert_eq!(joined(read_stream(&stream)), expected);
}

#[test]
fn a_whole_answer_echoes_the_request() {
    let request = read(json!({
        "model": "m",
        "instructions": "Be brief.",
        "input": "Hi",
        "tools": [{ "type": "function", "name": "a", "parameters": { "type": "object" }, "strict": true }],
        "tool_choice": "required",
        "parallel_tool_calls": false,
        "max_output_tokens": 9,
        "temperature": 0.5,
        "reasoning": { "effort": "low", "summary": "auto" },
        "text": { "format": { "type": "json_object" } },
    }));
    let body = OpenaiResponses.write_response(&request, &answer_events());
    assert_eq!(body["instructions"], "Be brief.");
    assert_eq!(body["tools"][0]["name"], "a");
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["max_output_tokens"], 9);
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(
        body["reasoning"],
        json!({ "effort": "low", "summary": "auto" })
    );
    assert_eq!(body["text"]["format"]["type"], "json_object");
}

#[test]
fn pictures_travel_as_image_generation_calls() {
    let picture = |mime: &str| Event::Media {
        mime: mime.into(),
        data: "AAAA".into(),
    };
    let events = [
        start(),
        Event::Text("Here".into()),
        picture("image/jpeg"),
        picture("audio/wav"),
        finish(StopReason::End),
    ];
    let stream = write_stream(&Request::default(), &events);
    assert!(kinds(&stream).contains(&"response.image_generation_call.completed"));
    let output = check_like_an_sdk(&stream)["output"].clone();
    assert_eq!(output.as_array().unwrap().len(), 2);
    assert_eq!(output[1]["type"], "image_generation_call");
    assert_eq!(output[1]["result"], "AAAA");
    let mut expected = events.to_vec();
    expected.remove(3);
    assert_eq!(read_stream(&stream), expected);

    let request = read(json!({ "model": "m", "input": output }));
    assert_eq!(
        request.messages,
        [assistant(vec![
            text("Here"),
            media("image/jpeg", "AAAA", None, None)
        ])]
    );
    let body = OpenaiResponses.write_request(&request).unwrap();
    let shown = json!({ "type": "message", "role": "user", "content": [
        { "type": "input_text", "text": "You made this image:" },
        { "type": "input_image", "image_url": "data:image/jpeg;base64,AAAA", "detail": "auto" },
    ] });
    assert_eq!(body["input"][1], shown);

    let stored = json!({ "type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "BBBB" });
    let call = json!({ "type": "function_call", "call_id": "c1", "name": "a", "arguments": "{}" });
    let result = json!({ "type": "function_call_output", "call_id": "c1", "output": "ok" });
    let mut passed = json!({ "input": [stored, call, output[1], result] });
    assert!(OpenaiResponses.may_hold_foreign(&passed.to_string()));
    OpenaiResponses.strip_foreign(&mut passed);
    assert_eq!(passed, json!({ "input": [stored, call, result, shown] }));
}

#[test]
fn a_failed_tool_says_so() {
    let output = |content: Vec<Part>, is_error: bool| {
        let request = Request {
            messages: vec![user(vec![Part::ToolResult {
                id: "c1".into(),
                content,
                is_error,
            }])],
            ..Request::default()
        };
        OpenaiResponses.write_request(&request).unwrap()["input"][0]["output"].clone()
    };
    let picture = || media("image/png", "AA", None, None);
    assert_eq!(output(vec![text("No disk")], true), "Error: No disk");
    assert_eq!(output(vec![text("Error: No disk")], true), "Error: No disk");
    assert_eq!(output(vec![text("No disk")], false), "No disk");
    assert_eq!(output(vec![], true), "Error: the tool failed.");
    assert_eq!(output(vec![], false), "");
    let mixed = output(vec![text("No disk"), picture()], true);
    assert_eq!(mixed[0]["text"], "Error: No disk");
    assert_eq!(mixed[1]["type"], "input_image");
    let pictured = output(vec![picture()], true);
    assert_eq!(pictured[0]["text"], "Error: the tool failed.");
    assert_eq!(pictured[1]["type"], "input_image");
}

#[test]
fn thinking_with_nothing_after_it_is_left_out() {
    let thought = |id: &str| Part::Reasoning {
        text: String::new(),
        signature: Some(own(id)),
    };
    let sent = |messages: Vec<Message>| {
        let request = Request {
            messages,
            ..Request::default()
        };
        let body = OpenaiResponses.write_request(&request).unwrap();
        let items = body["input"].as_array().unwrap().clone();
        let ids = items.iter().filter_map(|item| item["id"].as_str());
        ids.map(str::to_owned).collect::<Vec<_>>()
    };
    let call = Part::ToolCall {
        id: "c1".into(),
        name: "a".into(),
        arguments: "{}".into(),
        signature: None,
    };
    assert_eq!(
        sent(vec![
            assistant(vec![thought("rs_1:a"), thought("rs_2:b"), text("Hi")]),
            user(vec![text("Go on")]),
            assistant(vec![text("Well"), thought("rs_3:c")]),
            user(vec![text("Go on")]),
            assistant(vec![thought("rs_4:d"), call]),
            assistant(vec![thought("rs_5:e")]),
        ]),
        ["rs_1", "rs_2", "rs_4"]
    );
}

#[test]
fn earlier_answers_are_sent_without_ids() {
    let request = Request {
        messages: vec![assistant(vec![text("One"), text("Two")])],
        ..Request::default()
    };
    let body = OpenaiResponses.write_request(&request).unwrap();
    assert_eq!(
        body["input"],
        json!([
            { "type": "message", "role": "assistant", "content": "One" },
            { "type": "message", "role": "assistant", "content": "Two" },
        ])
    );
    assert_eq!(
        read(json!({ "model": "m", "input": body["input"] })).messages,
        request.messages
    );
}

#[test]
fn strict_is_sent_only_for_schemas_that_allow_it() {
    let closed = |properties: Value, required: Value| json!({ "type": "object", "properties": properties, "required": required, "additionalProperties": false });
    let word = json!({ "type": "string" });
    let good = closed(
        json!({
            "not": word,
            "list": { "type": "array", "items": closed(json!({ "a": word }), json!(["a"])) },
            "either": { "anyOf": [{ "$ref": "#/$defs/x" }, { "type": "null" }] },
        }),
        json!(["not", "list", "either"]),
    );
    let mut combined = closed(json!({ "a": word }), json!(["a"]));
    combined["allOf"] = json!([]);
    let mut union = closed(json!({}), json!([]));
    union["anyOf"] = json!([closed(json!({}), json!([]))]);
    let inner = closed(json!({ "a": word, "b": word }), json!(["a"]));
    let mut defined = closed(json!({}), json!([]));
    defined["$defs"] = json!({ "x": inner });
    for (schema, allowed) in [
        (good, true),
        (closed(json!({}), json!([])), true),
        (closed(json!({ "a": word, "b": word }), json!(["a"])), false),
        (closed(json!({ "a": inner }), json!(["a"])), false),
        (
            closed(
                json!({ "a": { "type": "array", "items": inner } }),
                json!(["a"]),
            ),
            false,
        ),
        (
            json!({ "type": "object", "properties": { "a": word }, "required": ["a"] }),
            false,
        ),
        (json!({ "type": "object" }), false),
        (word.clone(), false),
        (combined, false),
        (union, false),
        (defined, false),
    ] {
        let tool = |strict| Tool {
            name: "a".into(),
            description: None,
            parameters: schema.clone(),
            strict,
        };
        let request = Request {
            tools: vec![tool(Some(true)), tool(Some(false)), tool(None)],
            output_schema: Some(OutputSchema {
                name: "out".into(),
                schema: Some(schema.clone()),
                strict: true,
            }),
            ..Request::default()
        };
        let body = OpenaiResponses.write_request(&request).unwrap();
        assert_eq!(body["tools"][0]["strict"], allowed, "{schema}");
        assert_eq!(body["tools"][1]["strict"], false);
        assert_eq!(body["tools"][2]["strict"], false);
        assert_eq!(body["text"]["format"]["strict"], allowed, "{schema}");
        assert_eq!(body["text"]["format"]["schema"], schema);
    }
}

#[test]
fn a_withheld_answer_says_why() {
    let events = [
        start(),
        Event::Finish {
            reason: StopReason::ContentFilter,
            stop_sequence: None,
            detail: Some("Unsafe".into()),
            usage: None,
        },
    ];
    let stream = write_stream(&Request::default(), &events);
    assert!(kinds(&stream).contains(&"response.refusal.done"));
    let response = check_like_an_sdk(&stream);
    assert_eq!(response["incomplete_details"]["reason"], "content_filter");
    assert_eq!(
        response["output"][0]["content"],
        json!([{ "type": "refusal", "refusal": "Unsafe" }])
    );
}

#[test]
fn our_signature_survives_a_client_of_another_format() {
    let events = OpenaiResponses.read_response(&answer("completed")).unwrap();
    let shown = AnthropicMessages.write_response(&Request::default(), &events);
    let request = AnthropicMessages
        .read_request(&json!({
            "model": "m",
            "max_tokens": 9,
            "messages": [
                { "role": "user", "content": "Hi" },
                { "role": "assistant", "content": shown["content"] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "c1", "content": "ok" }] },
            ],
        }))
        .unwrap();
    let body = OpenaiResponses.write_request(&request).unwrap();
    let sent = &body["input"][1];
    assert_eq!(sent["type"], "reasoning");
    assert_eq!(sent["id"], "rs_1");
    assert_eq!(sent["encrypted_content"], "enc");
}

#[test]
fn foreign_thinking_never_reaches_the_provider() {
    let events = [
        start(),
        Event::Reasoning("unsigned".into()),
        Event::Text("Hello".into()),
        Event::Reasoning("signed".into()),
        Event::ReasoningSignature(foreign(Format::AnthropicMessages, "sig")),
        Event::ToolCallStart {
            index: 0,
            id: "c1".into(),
            name: "a".into(),
            signature: Some(foreign(Format::Gemini, "thought")),
        },
        finish(StopReason::ToolCalls),
    ];
    let output = OpenaiResponses.write_response(&Request::default(), &events)["output"].clone();
    let own_items = [
        json!({ "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc" }),
        json!({ "type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": null }),
        json!({ "role": "assistant", "content": "Go on" }),
    ];
    let mut input = output.as_array().unwrap().clone();
    assert_eq!(input.len(), 5);
    input.extend(own_items.clone());
    let mut body =
        json!({ "model": "m", "input": input, "previous_response_id": "resp_0", "new_field": 1 });

    let converted = OpenaiResponses
        .write_request(&read(json!({ "model": "m", "input": input })))
        .unwrap();
    let thinking: Vec<&Value> = converted["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "reasoning")
        .collect();
    assert_eq!(thinking.len(), 1);
    assert_eq!(thinking[0]["encrypted_content"], "enc");
    assert!(!converted.to_string().contains("soup-sig"));

    OpenaiResponses.strip_foreign(&mut body);
    let mut kept = vec![output[1].clone(), output[4].clone()];
    kept.extend(own_items);
    assert_eq!(
        body,
        json!({ "model": "m", "input": kept, "previous_response_id": "resp_0", "new_field": 1 })
    );

    let mut plain = json!({ "model": "m", "input": "soup-sig:gemini:x" });
    let before = plain.clone();
    OpenaiResponses.strip_foreign(&mut plain);
    assert_eq!(plain, before);
}

#[test]
fn an_unfinished_whole_answer_fails() {
    let events = [start(), Event::Text("Hi".into())];
    let body = OpenaiResponses.write_response(&Request::default(), &events);
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"][0]["content"][0]["text"], "Hi");
}

#[test]
fn signatures_come_back_with_the_conversation() {
    let events = [
        start(),
        Event::Reasoning("Hm".into()),
        Event::ReasoningSignature(foreign(Format::AnthropicMessages, "sig:1")),
        Event::ToolCallStart {
            index: 0,
            id: "c:1".into(),
            name: "a".into(),
            signature: Some(foreign(Format::Gemini, "thought")),
        },
        arguments(0, "{}"),
        finish(StopReason::ToolCalls),
    ];
    let output = check_like_an_sdk(&write_stream(&Request::default(), &events))["output"].clone();
    let request = read(json!({ "model": "m", "input": output }));
    assert_eq!(
        request.messages,
        [assistant(vec![
            Part::Reasoning {
                text: "Hm".into(),
                signature: Some(foreign(Format::AnthropicMessages, "sig:1")),
            },
            Part::ToolCall {
                id: "c:1".into(),
                name: "a".into(),
                arguments: "{}".into(),
                signature: Some(foreign(Format::Gemini, "thought")),
            },
        ])]
    );
}

#[test]
fn reads_and_writes_error_bodies() {
    let body = json!({ "error": { "message": "Slow", "type": "requests", "param": null, "code": "rate_limit_exceeded" } });
    let error = OpenaiResponses.read_error(429, body.to_string().as_bytes());
    assert_eq!(error, Error::new(429, "rate_limit_exceeded", "Slow"));
    assert_eq!(
        OpenaiResponses.write_error(&error),
        json!({ "error": { "message": "Slow", "type": "rate_limit_error", "param": null, "code": "rate_limit_exceeded" } })
    );
    for (body, message) in [
        ("{\"error\":\"No such model\"}", "No such model"),
        ("{\"detail\":\"No such model\"}", "No such model"),
        ("No such model", "No such model"),
        ("<html>404</html>", "The provider answered with status 404."),
        ("", "The provider answered with status 404."),
    ] {
        let error = OpenaiResponses.read_error(404, body.as_bytes());
        assert_eq!(error, Error::new(404, "not_found", message));
    }
}
