use provider_soup::config::Format;
use provider_soup::error::Error;
use provider_soup::format::anthropic::AnthropicMessages;
use provider_soup::format::openai_chat::OpenaiChat;
use provider_soup::format::{Codec, Sse};
use provider_soup::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Value, json};

fn signature(origin: Format, data: &str) -> Signature {
    Signature {
        origin,
        data: data.into(),
    }
}

fn own(data: &str) -> Signature {
    signature(Format::OpenaiChat, data)
}

fn inline(mime: &str, data: &str, name: Option<&str>, detail: Option<&str>) -> Part {
    Part::Media {
        mime: mime.into(),
        data: data.into(),
        name: name.map(String::from),
        detail: detail.map(String::from),
    }
}

fn finished(reason: StopReason, usage: Option<Usage>) -> Event {
    Event::Finish {
        reason,
        stop_sequence: None,
        detail: None,
        usage,
    }
}

fn sse(data: &Value) -> Sse {
    Sse {
        event: None,
        data: data.to_string(),
    }
}

fn read_stream(chunks: &[Value]) -> Vec<Event> {
    let mut reader = OpenaiChat.stream_reader();
    let mut events: Vec<Event> = chunks.iter().flat_map(|c| reader.read(&sse(c))).collect();
    events.extend(reader.end());
    events
}

fn chunk(delta: Value) -> Value {
    json!({"id": "c1", "object": "chat.completion.chunk", "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
}

fn last(reason: &str) -> Value {
    json!({"id": "c1", "model": "m",
        "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
}

fn calls(pieces: Value) -> Value {
    chunk(json!({"tool_calls": pieces}))
}

fn text(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

fn reasoning(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Reasoning(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

fn tool_calls(events: &[Event]) -> Vec<(String, String, String)> {
    let mut found: Vec<(String, String, String)> = Vec::new();
    for event in events {
        match event {
            Event::ToolCallStart {
                index, id, name, ..
            } => {
                assert_eq!(*index, found.len());
                found.push((id.clone(), name.clone(), String::new()));
            }
            Event::ToolCallArguments { index, delta } => found[*index].2.push_str(delta),
            _ => {}
        }
    }
    found
}

fn finish(events: &[Event]) -> (StopReason, Option<Usage>) {
    match events.last() {
        Some(Event::Finish { reason, usage, .. }) => (*reason, *usage),
        other => panic!("not finished: {other:?}"),
    }
}

fn error(events: &[Event]) -> &Error {
    match events.last() {
        Some(Event::Error(error)) => error,
        other => panic!("no error: {other:?}"),
    }
}

fn call(id: &str, name: &str, arguments: &str) -> (String, String, String) {
    (id.into(), name.into(), arguments.into())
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

fn read(body: Value) -> Request {
    OpenaiChat.read_request(&body).unwrap()
}

fn refused(body: Value) -> String {
    let error = OpenaiChat.read_request(&body).unwrap_err();
    assert_eq!(error.status, 400);
    error.message
}

fn full_request() -> Request {
    Request {
        model: "m".into(),
        system: vec!["Be brief.".into()],
        messages: vec![
            user(vec![
                Part::Text("What is this?".into()),
                inline("image/png", "aGk=", None, Some("high")),
                Part::MediaUrl {
                    mime: None,
                    url: "https://example.com/a.jpg".into(),
                    name: None,
                    detail: Some("low".into()),
                },
                inline("application/pdf", "QQ==", Some("a.pdf"), None),
            ]),
            assistant(vec![
                Part::Reasoning {
                    text: "Look it up.".into(),
                    signature: None,
                },
                Part::Text("Checking.".into()),
                Part::ToolCall {
                    id: "a".into(),
                    name: "find".into(),
                    arguments: "{\"q\":1}".into(),
                    signature: Some(own("sig")),
                },
                Part::ToolCall {
                    id: "b".into(),
                    name: "find".into(),
                    arguments: "{}".into(),
                    signature: None,
                },
            ]),
            user(vec![
                Part::ToolResult {
                    id: "a".into(),
                    content: vec![Part::Text("one".into())],
                    is_error: false,
                },
                Part::ToolResult {
                    id: "b".into(),
                    content: vec![Part::Text("two".into())],
                    is_error: false,
                },
            ]),
            Message {
                role: Role::Developer,
                parts: vec![Part::Text("Be quick now.".into())],
            },
            user(vec![Part::Text("Go on.".into())]),
        ],
        tools: vec![Tool {
            name: "find".into(),
            description: Some("Finds things".into()),
            parameters: json!({"type": "object", "properties": {"q": {"type": "integer"}},
                "required": ["q"], "additionalProperties": false}),
            strict: Some(true),
        }],
        tool_choice: Some(ToolChoice::Named("find".into())),
        parallel_tool_calls: Some(true),
        max_output_tokens: Some(100),
        temperature: Some(0.5),
        top_p: Some(0.9),
        presence_penalty: Some(0.25),
        frequency_penalty: Some(-0.5),
        seed: Some(-3),
        stop: vec!["END".into()],
        reasoning_effort: Some("high".into()),
        output_schema: Some(OutputSchema {
            name: "answer".into(),
            schema: Some(json!({"type": "object", "additionalProperties": false})),
            strict: true,
        }),
        ..Request::default()
    }
}

#[test]
fn a_request_survives_a_round_trip() {
    let request = full_request();
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(read(body), request);
}

#[test]
fn a_request_is_written_as_the_reference_describes() {
    let mut request = full_request();
    request.stream = true;
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(
        body,
        json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64,aGk=", "detail": "high"}},
                    {"type": "image_url", "image_url": {
                        "url": "https://example.com/a.jpg", "detail": "low"}},
                    {"type": "file", "file": {"filename": "a.pdf",
                        "file_data": "data:application/pdf;base64,QQ=="}},
                ]},
                {"role": "assistant", "content": "Checking.",
                 "reasoning_content": "Look it up.", "tool_calls": [
                    {"id": "a", "type": "function",
                     "function": {"name": "find", "arguments": "{\"q\":1}"},
                     "extra_content": {"google": {"thought_signature": "sig"}}},
                    {"id": "b", "type": "function",
                     "function": {"name": "find", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "a", "content": "one"},
                {"role": "tool", "tool_call_id": "b", "content": "two"},
                {"role": "system", "content": "Be quick now."},
                {"role": "user", "content": "Go on."},
            ],
            "tools": [{"type": "function", "function": {
                "name": "find", "description": "Finds things",
                "parameters": {"type": "object", "properties": {"q": {"type": "integer"}},
                    "required": ["q"], "additionalProperties": false},
                "strict": true,
            }}],
            "tool_choice": {"type": "function", "function": {"name": "find"}},
            "parallel_tool_calls": true,
            "max_tokens": 100,
            "temperature": 0.5,
            "top_p": 0.9,
            "presence_penalty": 0.25,
            "frequency_penalty": -0.5,
            "seed": -3,
            "stop": ["END"],
            "reasoning_effort": "high",
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": true,
                "schema": {"type": "object", "additionalProperties": false},
            }},
            "stream": true,
            "stream_options": {"include_usage": true},
        })
    );
    assert_eq!(OpenaiChat.path(&request), "/chat/completions");
}

#[test]
fn strict_is_sent_only_for_schemas_that_allow_it() {
    let shape = |required: Value, inner: Value| {
        json!({"type": "object", "additionalProperties": false, "required": required,
            "properties": {"a": {"type": "string"}, "b": inner}})
    };
    let word = json!({"type": "string"});
    let good = shape(json!(["a", "b"]), word.clone());
    let optional = shape(json!(["a"]), word);
    let nested = shape(json!(["a", "b"]), optional.clone());
    for (schema, allowed) in [
        (good, true),
        (optional, false),
        (nested, false),
        (json!({"type": "object"}), false),
        (Value::Null, false),
    ] {
        let tool = |strict| Tool {
            name: "f".into(),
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
        let body = OpenaiChat.write_request(&request).unwrap();
        let strict = |index: usize| body["tools"][index]["function"].get("strict").cloned();
        assert_eq!(strict(0), Some(json!(allowed)), "{schema}");
        assert_eq!(strict(1), Some(json!(false)));
        assert_eq!(strict(2), None);
        let format = &body["response_format"]["json_schema"];
        assert_eq!(format["strict"], allowed, "{schema}");
        assert_eq!(format["schema"], schema);
    }
}

#[test]
fn a_client_request_is_read_in_every_accepted_shape() {
    let request = read(json!({
        "model": "p/m",
        "messages": [
            {"role": "system", "content": "one"},
            {"role": "developer", "content": [{"type": "text", "text": "two"}]},
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "QQ==", "format": "mp3"}},
                {"type": "file", "file": {"filename": "a.pdf",
                    "file_data": "data:application/pdf;base64,QQ=="}},
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "a", "content": [
                {"type": "text", "text": "x"}, {"type": "text", "text": "y"}]},
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]},
        ],
        "max_tokens": 5,
        "max_completion_tokens": 7,
        "stop": "END",
        "stream": true,
        "stream_options": {"include_usage": true},
        "seed": 3,
        "top_k": 40,
        "logprobs": true,
        "temperature": null,
        "tool_choice": "required",
        "response_format": {"type": "text"},
    }));
    assert_eq!(request.model, "p/m");
    assert_eq!(request.system, ["one", "two"]);
    assert_eq!(request.max_output_tokens, Some(7));
    assert_eq!(request.stop, ["END"]);
    assert_eq!(request.temperature, None);
    assert_eq!(request.tool_choice, Some(ToolChoice::Required));
    assert!(request.stream);
    assert_eq!((request.seed, request.top_k), (Some(3), Some(40)));
    assert_eq!(request.extra["logprobs"], true);
    assert_eq!(
        request.messages,
        [
            user(vec![
                inline("audio/mpeg", "QQ==", None, None),
                inline("application/pdf", "QQ==", Some("a.pdf"), None),
            ]),
            assistant(vec![Part::ToolCall {
                id: "a".into(),
                name: "f".into(),
                arguments: "{}".into(),
                signature: None,
            }]),
            user(vec![Part::ToolResult {
                id: "a".into(),
                content: vec![Part::Text("x".into()), Part::Text("y".into())],
                is_error: false,
            }]),
            assistant(vec![Part::Text("No.".into())]),
        ]
    );
    let old = read(json!({"model": "m", "messages": [], "max_tokens": 5}));
    assert_eq!(old.max_output_tokens, Some(5));
}

#[test]
fn allowed_tools_narrow_the_tools() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name}});
    let request = read(json!({
        "model": "m", "messages": [],
        "tool_choice": {"type": "allowed_tools",
            "allowed_tools": {"mode": "auto", "tools": [tool("b")]}},
        "tools": [tool("a"), tool("b")],
    }));
    assert_eq!(request.tool_choice, Some(ToolChoice::Auto));
    assert_eq!(request.tools.len(), 1);
    assert_eq!(request.tools[0].name, "b");
    assert_eq!(
        request.tools[0].parameters,
        json!({"type": "object", "properties": {}})
    );
}

#[test]
fn a_bad_request_names_the_field() {
    let with = |message: Value| json!({"model": "m", "messages": [message]});
    for (body, field) in [
        (json!([]), "request body"),
        (json!({"messages": []}), "model"),
        (json!({"model": "m"}), "messages"),
        (
            json!({"model": "m", "messages": [], "max_tokens": -1}),
            "max_tokens",
        ),
        (json!({"model": "m", "messages": [], "n": 2}), "n "),
        (
            json!({"model": "m", "messages": [], "tools": [{"type": "custom"}]}),
            "tools[0]",
        ),
        (
            json!({"model": "m", "messages": [], "functions": []}),
            "functions",
        ),
        (with(json!({"role": "robot"})), "messages[0].role"),
        (
            with(json!({"role": "tool", "content": "x"})),
            "messages[0].tool_call_id",
        ),
        (
            with(json!({"role": "user", "content": 4})),
            "messages[0].content",
        ),
        (
            with(json!({"role": "user", "content": [{"type": "image_url"}]})),
            "messages[0].content[0].image_url.url",
        ),
        (
            with(json!({"role": "user", "content": [{"type": "file", "file": {"file_id": "f"}}]})),
            "messages[0].content[0].file.file_data",
        ),
        (
            with(json!({"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]})),
            "messages[0].tool_calls[0].id",
        ),
    ] {
        let message = refused(body);
        assert!(message.contains(field), "{message:?} lacks {field:?}");
    }
}

#[test]
fn images_in_tool_results_follow_all_the_results() {
    let result = |id: &str, content| {
        user(vec![Part::ToolResult {
            id: id.into(),
            content,
            is_error: id == "b",
        }])
    };
    let request = Request {
        messages: vec![
            result("a", vec![inline("image/png", "QQ==", None, None)]),
            Message {
                role: Role::Developer,
                parts: vec![Part::Text("Hurry".into())],
            },
            result("b", vec![Part::Text("no disk".into())]),
            assistant(vec![Part::Text("Ok".into())]),
        ],
        ..Request::default()
    };
    let body = OpenaiChat.write_request(&request).unwrap();
    let messages = body["messages"].as_array().unwrap();
    let roles: Vec<_> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["tool", "tool", "user", "system", "assistant"]);
    assert!(messages[0]["content"].is_string());
    assert_eq!(messages[1]["content"], "Error: no disk");
    assert_eq!(messages[2]["content"][1]["type"], "image_url");
}

#[test]
fn tool_settings_are_left_out_without_tools() {
    let request = Request {
        tool_choice: Some(ToolChoice::Auto),
        parallel_tool_calls: Some(false),
        ..Request::default()
    };
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(body, json!({"model": "", "messages": []}));
}

#[test]
fn content_the_format_lacks_is_refused() {
    for part in [
        inline("video/mp4", "", None, None),
        Part::MediaUrl {
            mime: Some("application/pdf".into()),
            url: "https://example.com/a.pdf".into(),
            name: None,
            detail: None,
        },
    ] {
        let request = Request {
            messages: vec![user(vec![part])],
            ..Request::default()
        };
        assert_eq!(OpenaiChat.write_request(&request).unwrap_err().status, 400);
    }
}

#[test]
fn a_whole_answer_is_read() {
    let events = OpenaiChat
        .read_response(&json!({
            "id": "c1", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Hi", "reasoning_content": "Hmm",
                "tool_calls": [
                    {"id": "a", "type": "function",
                     "function": {"name": "f", "arguments": "{\"x\":1}"}},
                    {"id": "", "type": "function", "function": {"name": "g", "arguments": {"y": 2}}},
                    {"function": {"name": "g"}},
                ],
            }}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
                "completion_tokens_details": {"reasoning_tokens": 3}},
        }))
        .unwrap();
    assert_eq!(
        events[..3],
        [
            Event::Start {
                id: "c1".into(),
                model: "m".into()
            },
            Event::Reasoning("Hmm".into()),
            Event::Text("Hi".into()),
        ]
    );
    let found = tool_calls(&events);
    assert_eq!(found[0], call("a", "f", "{\"x\":1}"));
    assert_eq!(found[1].2, "{\"y\":2}");
    assert_eq!(found[2].2, "{}");
    assert!(!found[1].0.is_empty() && !found[2].0.is_empty() && found[1].0 != found[2].0);
    assert_eq!(
        finish(&events),
        (
            StopReason::ToolCalls,
            Some(Usage {
                input: 10,
                cache_read: 4,
                cache_write: 2,
                output: 5,
                reasoning: 3
            })
        )
    );
}

#[test]
fn a_whole_answer_that_is_not_one_is_an_error() {
    let fail = |body: Value| OpenaiChat.read_response(&body).unwrap_err();
    assert_eq!(fail(json!({"choices": []})).status, 502);
    assert_eq!(fail(json!("hello")).status, 502);
    let limited = fail(json!({"error": {"code": 429, "message": "Slow down"}}));
    assert_eq!(
        (limited.status, limited.message.as_str()),
        (429, "Slow down")
    );
    let partial = fail(json!({"choices": [{"message": {"content": "Hal"},
        "finish_reason": "error", "error": {"code": 503, "message": "Gone"}}]}));
    assert_eq!((partial.status, partial.message.as_str()), (503, "Gone"));
    let refused = fail(json!({"choices": null,
        "base_resp": {"status_code": 1004, "status_msg": "login fail"}}));
    assert_eq!(refused.message, "login fail");
}

#[test]
fn reasoning_is_found_under_every_name() {
    for message in [
        json!({"reasoning_content": "why", "content": "x"}),
        json!({"reasoning": "why", "content": "x"}),
        json!({"reasoning": "why", "reasoning_content": "why", "content": "x"}),
        json!({"reasoning": "why", "content": "x",
            "reasoning_details": [{"type": "reasoning.text", "text": "why"}]}),
        json!({"content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "why"}]},
            {"type": "text", "text": "x"}]}),
    ] {
        let streamed = read_stream(&[chunk(message.clone()), last("stop")]);
        let whole = OpenaiChat
            .read_response(&json!({"id": "c1", "model": "m",
                "choices": [{"message": message, "finish_reason": "stop"}]}))
            .unwrap();
        assert_eq!(streamed, whole);
        assert_eq!(reasoning(&whole), "why");
        assert_eq!(text(&whole), "x");
    }
}

#[test]
fn a_stream_in_small_pieces_is_read() {
    let mut chunks = vec![
        json!({"id": "", "model": "", "choices": [], "prompt_filter_results": []}),
        chunk(json!({"role": "assistant", "content": ""})),
    ];
    chunks.extend("Hello, wörld".chars().map(|c| chunk(json!({"content": c}))));
    chunks.push(calls(json!([{"index": 0, "id": "a", "type": "function",
        "function": {"name": "f", "arguments": ""}}])));
    let arguments = "{\"city\":\"Zürich\"}";
    chunks.extend(
        arguments
            .chars()
            .map(|c| calls(json!([{"index": 0, "function": {"arguments": c}}]))),
    );
    chunks.push(calls(json!([{"index": 1, "id": "b", "type": "function",
        "function": {"name": "g", "arguments": "{}"}}])));
    chunks.push(last("tool_calls"));
    chunks.push(json!({"id": "c1", "choices": [],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}));
    let events = read_stream(&chunks);
    assert_eq!(
        events[0],
        Event::Start {
            id: "c1".into(),
            model: "m".into()
        }
    );
    assert_eq!(text(&events), "Hello, wörld");
    assert_eq!(
        tool_calls(&events),
        [call("a", "f", arguments), call("b", "g", "{}")]
    );
    let (reason, usage) = finish(&events);
    assert_eq!(reason, StopReason::ToolCalls);
    assert_eq!(usage.map(|u| (u.input, u.output)), Some((3, 2)));
}

#[test]
fn done_finishes_once() {
    let mut reader = OpenaiChat.stream_reader();
    reader.read(&sse(&chunk(json!({"content": "x"}))));
    assert!(reader.read(&sse(&last("stop"))).is_empty());
    let done = Sse {
        event: None,
        data: "[DONE]".into(),
    };
    assert_eq!(finish(&reader.read(&done)).0, StopReason::End);
    assert!(reader.read(&done).is_empty());
    assert!(reader.end().is_empty());
}

#[test]
fn tool_calls_are_matched_without_ids_or_indexes() {
    let args = |text: &str| json!({"arguments": text});
    let named = |name: &str, text: &str| json!({"name": name, "arguments": text});
    let two = [call("a", "f", "{\"x\":1}"), call("b", "f", "{\"x\":2}")];
    for (case, pieces) in [
        (
            "no index or id after the first piece",
            vec![
                json!([{"id": "a", "function": named("f", "")}]),
                json!([{"function": args("{\"x\"")}]),
                json!([{"function": args(":1}")}]),
                json!([{"id": "b", "function": named("f", "{\"x\"")}]),
                json!([{"function": args(":2}")}]),
            ],
        ),
        (
            "whole calls in one piece",
            vec![json!([
                {"id": "a", "function": named("f", "{\"x\":1}")},
                {"id": "b", "function": named("f", "{\"x\":2}")},
            ])],
        ),
        (
            "every call at index 0",
            vec![
                json!([{"index": 0, "id": "a", "function": named("f", "{\"x\":1}")}]),
                json!([{"index": 0, "id": "b", "function": named("f", "{\"x\"")}]),
                json!([{"index": 0, "function": args(":2}")}]),
            ],
        ),
        (
            "id and name on every piece",
            vec![
                json!([{"index": 0, "id": "a", "function": named("f", "{\"x\"")}]),
                json!([{"index": 0, "id": "a", "function": named("f", ":1}")}]),
                json!([{"index": 1, "id": "b", "function": named("f", "{\"x\":2}")}]),
            ],
        ),
        (
            "index only at first",
            vec![
                json!([{"index": 0, "id": "a", "function": named("f", "")}]),
                json!([{"function": args("{\"x\":1}")}]),
                json!([{"index": 1, "id": "b", "function": named("f", "")}]),
                json!([{"function": args("{\"x\":2}")}]),
            ],
        ),
        (
            "interleaved",
            vec![
                json!([{"index": 0, "id": "a", "function": named("f", "")},
                    {"index": 1, "id": "b", "function": named("f", "")}]),
                json!([{"index": 1, "function": args("{\"x\"")},
                    {"index": 0, "function": args("{\"x\":1}")}]),
                json!([{"index": 1, "function": args(":2}")}]),
            ],
        ),
        (
            "the whole call sent again at the end",
            vec![
                json!([{"index": 0, "id": "a", "function": named("f", "")}]),
                json!([{"index": 0, "function": args("{\"x\":1}")}]),
                json!([{"index": 0, "id": "a", "function": named("f", "{\"x\":1}")}]),
                json!([{"index": 1, "id": "b", "function": named("f", "{\"x\":2}")}]),
            ],
        ),
        (
            "the name after the arguments",
            vec![
                json!([{"index": 0, "id": "a", "function": args("{\"x\"")}]),
                json!([{"index": 0, "function": named("f", ":1}")}]),
                json!([{"index": 1, "id": "b", "function": named("f", "{\"x\":2}")}]),
            ],
        ),
    ] {
        let mut chunks: Vec<Value> = pieces.into_iter().map(calls).collect();
        chunks.push(last("stop"));
        let events = read_stream(&chunks);
        assert_eq!(tool_calls(&events), two, "{case}");
        assert_eq!(finish(&events).0, StopReason::ToolCalls, "{case}");
    }
}

#[test]
fn calls_with_no_ids_at_all_get_their_own() {
    let events = read_stream(&[
        calls(json!([
            {"function": {"name": "f", "arguments": "{\"x\":1}"}},
            {"function": {"name": "f", "arguments": "{\"x\":2}"}},
            {"function": {"name": "g", "arguments": ""}},
        ])),
        last("stop"),
    ]);
    let found = tool_calls(&events);
    let shapes: Vec<_> = found.iter().map(|c| (c.1.as_str(), c.2.as_str())).collect();
    assert_eq!(
        shapes,
        [("f", "{\"x\":1}"), ("f", "{\"x\":2}"), ("g", "{}")]
    );
    assert!(!found[0].0.is_empty() && found[0].0 != found[1].0);
}

#[test]
fn a_call_that_never_gets_a_name_is_an_error() {
    let events = read_stream(&[
        calls(json!([{"index": 0, "function": {"arguments": "{}"}}])),
        last("tool_calls"),
    ]);
    assert_eq!(error(&events).status, 502);
}

#[test]
fn a_full_message_after_the_pieces_is_not_repeated() {
    let whole = json!({"id": "c1", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Hi"}}]});
    assert_eq!(text(&read_stream(std::slice::from_ref(&whole))), "Hi");
    assert_eq!(
        text(&read_stream(&[chunk(json!({"content": "Hi"})), whole])),
        "Hi"
    );
}

#[test]
fn usage_is_read_wherever_it_is_put() {
    let usage = json!({"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13,
        "prompt_cache_hit_tokens": 6, "prompt_cache_miss_tokens": 3});
    let mut beside = last("stop");
    beside["usage"] = usage.clone();
    let mut inside = last("stop");
    inside["choices"][0]["usage"] = usage.clone();
    let after = json!({"choices": [], "usage": usage});
    let empty = json!({"choices": [], "usage": null});
    for chunks in [
        vec![beside, empty.clone()],
        vec![inside],
        vec![last("stop"), after, empty],
    ] {
        let used = finish(&read_stream(&chunks)).1.unwrap();
        assert_eq!((used.input, used.cache_read, used.output), (9, 6, 4));
    }
    assert_eq!(finish(&read_stream(&[last("stop")])).1, None);
}

#[test]
fn reasoning_counted_apart_is_added_to_the_output() {
    let mut chunk = last("stop");
    chunk["usage"] = json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 35,
        "completion_tokens_details": {"reasoning_tokens": 20}});
    let usage = finish(&read_stream(&[chunk])).1.unwrap();
    assert_eq!((usage.output, usage.reasoning), (25, 20));
}

#[test]
fn a_stream_cut_short_is_an_error() {
    let cut = read_stream(&[chunk(json!({"content": "Hal"}))]);
    assert_eq!(text(&cut), "Hal");
    assert_eq!(error(&cut).status, 502);
    assert_eq!(error(&read_stream(&[])).status, 502);

    let mut reader = OpenaiChat.stream_reader();
    reader.read(&sse(&chunk(json!({"content": "Hal"}))));
    let events = reader.read(&Sse {
        event: None,
        data: "[DONE]".into(),
    });
    assert_eq!(error(&events).code, "incomplete_response");
    assert!(reader.end().is_empty());

    for reason in ["error", "aborted", "insufficient_system_resource"] {
        let events = read_stream(&[chunk(json!({"content": "Hal"})), last(reason)]);
        assert_eq!(error(&events).status, 502);
    }
}

#[test]
fn an_error_inside_a_stream_ends_it() {
    let start = chunk(json!({"content": "Hal"}));
    for (body, status, message) in [
        (
            json!({"error": {"message": "Slow", "type": "rate_limit_error", "code": null}}),
            429,
            "Slow",
        ),
        (
            json!({"id": "c1", "error": {"code": 503, "message": "Busy"},
                "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]}),
            503,
            "Busy",
        ),
        (json!({"error": "Broken"}), 502, "Broken"),
        (
            json!({"object": "error", "message": "Too long", "type": "BadRequestError", "code": 400}),
            400,
            "Too long",
        ),
        (
            json!({"error": {"message": "Too long", "code": "context_length_exceeded"}}),
            400,
            "Too long",
        ),
    ] {
        let events = read_stream(&[start.clone(), body, last("stop")]);
        let found = error(&events);
        assert_eq!((found.status, found.message.as_str()), (status, message));
    }
    let mut reader = OpenaiChat.stream_reader();
    let events = reader.read(&Sse {
        event: Some("error".into()),
        data: "upstream died".into(),
    });
    assert_eq!(error(&events).message, "upstream died");
    let events = OpenaiChat.stream_reader().read(&Sse {
        event: None,
        data: "{\"choices\": [".into(),
    });
    assert_eq!(error(&events).code, "invalid_response");
}

#[test]
fn finish_reasons_are_understood() {
    for (reason, expected) in [
        ("stop", StopReason::End),
        ("eos", StopReason::End),
        ("tool_calls", StopReason::End),
        ("length", StopReason::Length),
        ("model_length", StopReason::Length),
        ("content_filter", StopReason::ContentFilter),
    ] {
        let events = read_stream(&[chunk(json!({"content": "x"})), last(reason)]);
        assert_eq!(finish(&events).0, expected, "{reason}");
    }
    let cut = read_stream(&[
        calls(json!([{"index": 0, "id": "a", "function": {"name": "f", "arguments": "{\"x"}}])),
        last("length"),
    ]);
    assert_eq!(finish(&cut).0, StopReason::Length);
}

#[test]
fn errors_are_read_in_every_shape() {
    for (status, body, code, message) in [
        (
            400,
            r#"{"error":{"message":"Bad","type":"invalid_request_error","param":null,"code":null}}"#,
            "invalid_request_error",
            "Bad",
        ),
        (
            429,
            r#"{"error":{"message":"Pay","code":"insufficient_quota"}}"#,
            "insufficient_quota",
            "Pay",
        ),
        (
            404,
            r#"{"error":"no such model"}"#,
            "not_found",
            "no such model",
        ),
        (
            401,
            r#"{"error":"unauthorized","message":"Wrong key"}"#,
            "unauthorized",
            "Wrong key",
        ),
        (
            503,
            r#"[{"error":{"code":503,"message":"Busy","status":"UNAVAILABLE"}}]"#,
            "UNAVAILABLE",
            "Busy",
        ),
        (
            422,
            r#"{"detail":[{"loc":["body","top_k"],"msg":"Extra field","type":"extra_forbidden"}]}"#,
            "invalid_request",
            "body.top_k: Extra field",
        ),
        (
            402,
            r#"{"error":{"code":402,"message":"Failed","metadata":{"raw":"{\"error\":{\"message\":\"No credit\"}}"}}}"#,
            "payment_required",
            "Failed: No credit",
        ),
        (
            502,
            "<html><head><title>502 Bad Gateway</title></head></html>",
            "provider_error",
            "The provider sent a web page instead of an answer: 502 Bad Gateway",
        ),
        (
            403,
            "<!DOCTYPE html><p>no",
            "permission_denied",
            "The provider sent a web page instead of an answer",
        ),
        (500, "it broke", "provider_error", "it broke"),
        (
            500,
            "",
            "provider_error",
            "The provider answered with status 500 and no message",
        ),
    ] {
        assert_eq!(
            OpenaiChat.read_error(status, body.as_bytes()),
            Error::new(status, code, message),
            "{body}"
        );
    }
    let long = "é".repeat(5000);
    assert!(OpenaiChat.read_error(500, long.as_bytes()).message.len() < 5000);
    assert_eq!(OpenaiChat.read_error(500, &[0xff, 0xfe]).status, 500);
}

#[test]
fn an_error_survives_a_round_trip() {
    for status in [400, 401, 403, 429, 500] {
        let error = Error::new(status, "some_code", "What went wrong");
        let body = OpenaiChat.write_error(&error);
        assert_eq!(
            OpenaiChat.read_error(status, body.to_string().as_bytes()),
            error
        );
    }
}

fn answer() -> Vec<Event> {
    vec![
        Event::Start {
            id: "c1".into(),
            model: "m".into(),
        },
        Event::Reasoning("Think".into()),
        Event::ReasoningSignature(own("sealed")),
        Event::Text("Hello".into()),
        Event::ToolCallStart {
            index: 0,
            id: "a".into(),
            name: "f".into(),
            signature: Some(own("sig")),
        },
        Event::ToolCallArguments {
            index: 0,
            delta: "{\"x\":1}".into(),
        },
        Event::ToolCallStart {
            index: 1,
            id: "b".into(),
            name: "g".into(),
            signature: None,
        },
        Event::ToolCallArguments {
            index: 1,
            delta: "{}".into(),
        },
        finished(
            StopReason::ToolCalls,
            Some(Usage {
                input: 10,
                cache_read: 4,
                cache_write: 1,
                output: 6,
                reasoning: 2,
            }),
        ),
    ]
}

#[test]
fn a_whole_answer_is_written_and_survives_a_round_trip() {
    let body = OpenaiChat.write_response(&Request::default(), &answer());
    let choice = &body["choices"][0];
    assert_eq!(body["object"], "chat.completion");
    assert!(body["created"].as_u64().unwrap() > 0);
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "Hello");
    assert_eq!(choice["message"]["reasoning_content"], "Think");
    assert_eq!(body["usage"]["total_tokens"], 16);
    assert_eq!(OpenaiChat.read_response(&body).unwrap(), answer());

    let echoed = read(json!({"model": "m", "messages": [choice["message"]]}));
    assert_eq!(
        echoed.messages[0].parts[0],
        Part::Reasoning {
            text: "Think".into(),
            signature: Some(own("sealed"))
        }
    );
    let sent = OpenaiChat.write_request(&echoed).unwrap();
    assert_eq!(
        sent["messages"][0]["reasoning_details"],
        choice["message"]["reasoning_details"]
    );
}

fn foreign_answer() -> Vec<Event> {
    let mut events = answer();
    events[2] = Event::ReasoningSignature(signature(Format::AnthropicMessages, "sealed"));
    if let Event::ToolCallStart {
        signature: made, ..
    } = &mut events[4]
    {
        *made = Some(signature(Format::Gemini, "sig"));
    }
    events
}

#[test]
fn a_foreign_signature_comes_back_to_its_own_provider_only() {
    let body = OpenaiChat.write_response(&Request::default(), &foreign_answer());
    let message = &body["choices"][0]["message"];
    let conversation = json!({"model": "m", "messages": [message]});
    let request = read(conversation.clone());
    let signatures: Vec<_> = request.messages[0]
        .parts
        .iter()
        .filter_map(|part| match part {
            Part::Reasoning { signature, .. } | Part::ToolCall { signature, .. } => {
                signature.clone()
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        signatures,
        [
            signature(Format::AnthropicMessages, "sealed"),
            signature(Format::Gemini, "sig")
        ]
    );

    let converted = OpenaiChat.write_request(&request).unwrap();
    let mut passed = conversation;
    OpenaiChat.strip_foreign(&mut passed);
    for sent in [converted, passed] {
        let text = sent.to_string();
        assert!(
            !text.contains("sealed") && !text.contains("sig\""),
            "{text}"
        );
        let message = &sent["messages"][0];
        assert_eq!(message["reasoning_content"], "Think");
        assert_eq!(message["tool_calls"][0]["id"], "a");
        assert_eq!(message["tool_calls"][0].get("extra_content"), None);
        assert_eq!(message.get("reasoning_details"), None);
    }
}

#[test]
fn stripping_leaves_everything_else_alone() {
    let body = OpenaiChat.write_response(&Request::default(), &answer());
    let own = json!({"model": "m", "unknown": [1], "messages": [
        "odd",
        {"role": "user", "content": "x"},
        body["choices"][0]["message"],
        {"role": "assistant", "reasoning_details": [], "content": [
            {"type": "thinking", "thinking": [], "signature": "mine"}]},
    ]});
    let mut passed = own.clone();
    OpenaiChat.strip_foreign(&mut passed);
    assert_eq!(passed.to_string(), own.to_string());

    let marked = signature(Format::Gemini, "x").to_wire(Format::OpenaiChat);
    let mut mixed = json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "a", "signature": marked}],
        "reasoning_details": [
            {"type": "reasoning.text", "text": "kept", "signature": marked},
            {"type": "reasoning.text", "text": "", "signature": marked},
            {"type": "reasoning.text", "text": "own", "signature": "mine"}],
        "tool_calls": [{"id": "a", "extra_content": {
            "google": {"thought_signature": marked}, "other": 1}}],
    }]});
    OpenaiChat.strip_foreign(&mut mixed);
    assert_eq!(
        mixed,
        json!({"messages": [{"role": "assistant",
            "content": [{"type": "thinking", "thinking": "a"}],
            "reasoning_details": [
                {"type": "reasoning.text", "text": "kept"},
                {"type": "reasoning.text", "text": "own", "signature": "mine"}],
            "tool_calls": [{"id": "a", "extra_content": {"other": 1}}],
        }]})
    );
    let mut nothing = json!(null);
    OpenaiChat.strip_foreign(&mut nothing);
    assert_eq!(nothing, Value::Null);
}

#[test]
fn a_signature_survives_a_client_of_another_format() {
    let events = OpenaiChat
        .read_response(&json!({"id": "c1", "model": "m", "choices": [{
            "finish_reason": "stop",
            "message": {"content": "Hi", "reasoning_details": [
                {"type": "reasoning.text", "text": "Think", "signature": "sealed"}]},
        }]}))
        .unwrap();
    let client = AnthropicMessages;
    let answer = client.write_response(&Request::default(), &events);
    let request = client
        .read_request(&json!({"model": "m", "max_tokens": 9, "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": answer["content"]},
            {"role": "user", "content": "More"},
        ]}))
        .unwrap();
    let sent = OpenaiChat.write_request(&request).unwrap();
    let message = &sent["messages"][1];
    assert_eq!(message["reasoning_content"], "Think");
    assert_eq!(message["reasoning_details"][0]["signature"], "sealed");
}

#[test]
fn json_without_a_schema_is_asked_for() {
    let asked = json!({"type": "json_object"});
    let request = read(json!({"model": "m", "messages": [], "response_format": asked}));
    assert_eq!(request.output_schema.as_ref().unwrap().schema, None);
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(body["response_format"], asked);
}

#[test]
fn instructions_keep_their_place() {
    let request = read(json!({"model": "m", "messages": [
        {"role": "system", "content": "a"},
        {"role": "developer", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "developer", "content": "d"},
        {"role": "user", "content": "e"},
    ]}));
    assert_eq!(request.system, ["a", "b"]);
    assert_eq!(request.messages[1].role, Role::Developer);
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(
        body["messages"],
        json!([
            {"role": "system", "content": "a\n\nb"},
            {"role": "user", "content": "c"},
            {"role": "system", "content": "d"},
            {"role": "user", "content": "e"},
        ])
    );
}

#[test]
fn calls_in_separate_messages_are_joined() {
    let call = |id: &str| {
        assistant(vec![Part::ToolCall {
            id: id.into(),
            name: "f".into(),
            arguments: "{}".into(),
            signature: None,
        }])
    };
    let request = Request {
        messages: vec![
            call("a"),
            call("b"),
            assistant(vec![Part::Text("x".into())]),
        ],
        ..Request::default()
    };
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["messages"][0]["content"], "x");
    assert_eq!(body["messages"][0]["tool_calls"][1]["id"], "b");
}

#[test]
fn images_in_an_answer_are_read_and_written() {
    let url = "data:image/png;base64,QQ==";
    let image = Event::Media {
        mime: "image/png".into(),
        data: "QQ==".into(),
    };
    let images = json!([{"type": "image_url", "image_url": {"url": url}}]);
    for delta in [json!({"images": images}), json!({"content": images})] {
        assert_eq!(read_stream(&[chunk(delta), last("stop")])[1], image);
    }
    let events = [
        Event::Text("Here".into()),
        image,
        Event::Media {
            mime: "audio/wav".into(),
            data: "QQ==".into(),
        },
        finished(StopReason::End, None),
    ];
    let whole = OpenaiChat.write_response(&Request::default(), &events);
    let message = &whole["choices"][0]["message"];
    assert_eq!(message["images"], images);
    let written = write_stream(&events, Value::Null);
    assert_eq!(written.len(), 4);
    let streamed: Value = serde_json::from_str(&written[1].data).unwrap();
    assert_eq!(streamed["choices"][0]["delta"]["images"], images);

    let request = read(json!({"model": "m", "messages": [
        message, {"role": "user", "content": "Bigger"}]}));
    let body = OpenaiChat.write_request(&request).unwrap();
    assert_eq!(
        body["messages"][0],
        json!({"role": "assistant", "content": "Here"})
    );
    let content = &body["messages"][1]["content"];
    assert_eq!(content[1], images[0]);
    assert_eq!(content[2]["text"], "Bigger");
}

#[test]
fn a_matched_stop_sequence_is_reported() {
    let ended = |matched: Value| {
        let mut chunk = last("stop");
        chunk["choices"][0]["stop_reason"] = matched;
        read_stream(&[chunk]).pop().unwrap()
    };
    assert_eq!(
        ended(json!("END")),
        Event::Finish {
            reason: StopReason::StopSequence,
            stop_sequence: Some("END".into()),
            detail: None,
            usage: None,
        }
    );
    for ordinary in [json!(null), json!(128001), json!("end_turn")] {
        assert_eq!(ended(ordinary), finished(StopReason::End, None));
    }
}

#[test]
fn a_withheld_answer_says_why() {
    let events = [Event::Finish {
        reason: StopReason::ContentFilter,
        stop_sequence: None,
        detail: Some("Not allowed".into()),
        usage: None,
    }];
    let request = Request {
        model: "asked".into(),
        ..Request::default()
    };
    let whole = OpenaiChat.write_response(&request, &events);
    assert_eq!(whole["model"], "asked");
    assert_eq!(whole["choices"][0]["message"]["refusal"], "Not allowed");
    assert_eq!(whole["choices"][0]["finish_reason"], "content_filter");
    let written = write_stream(&events, Value::Null);
    let first: Value = serde_json::from_str(&written[0].data).unwrap();
    assert_eq!(first["choices"][0]["delta"]["refusal"], "Not allowed");
}

#[test]
fn a_failed_answer_is_written_as_an_error() {
    let failed = [Event::Error(Error::new(429, "rate_limited", "Slow down"))];
    let body = OpenaiChat.write_response(&Request::default(), &failed);
    assert_eq!(
        body,
        json!({"error": {"message": "Slow down", "type": "rate_limit_error",
            "param": null, "code": "rate_limited"}})
    );
    let cut = OpenaiChat.write_response(&Request::default(), &answer()[..4]);
    assert_eq!(cut["error"]["code"], "incomplete_response");
}

fn write_stream(events: &[Event], options: Value) -> Vec<Sse> {
    let request = read(json!({"model": "m", "messages": [], "stream": true,
        "stream_options": options}));
    let mut writer = OpenaiChat.stream_writer(&request);
    events
        .iter()
        .flat_map(|event| writer.write(event))
        .collect()
}

#[test]
fn a_stream_is_written_and_survives_a_round_trip() {
    let written = write_stream(&answer(), json!({"include_usage": true}));
    assert_eq!(written.last().unwrap().data, "[DONE]");
    let chunks: Vec<Value> = written[..written.len() - 1]
        .iter()
        .map(|sse| serde_json::from_str(&sse.data).unwrap())
        .collect();
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    let (usage, others) = chunks.split_last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], 10);
    for chunk in others {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], "c1");
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunk.get("usage"), Some(&Value::Null));
    }
    assert_eq!(
        others.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    let mut reader = OpenaiChat.stream_reader();
    let events: Vec<Event> = written.iter().flat_map(|sse| reader.read(sse)).collect();
    assert_eq!(text(&events), "Hello");
    assert_eq!(tool_calls(&events), tool_calls(&answer()));
    assert_eq!(finish(&events), finish(&answer()));
    assert!(events.contains(&Event::ReasoningSignature(own("sealed"))));
}

#[test]
fn usage_is_streamed_only_when_asked_for() {
    let written = write_stream(&answer(), Value::Null);
    assert!(written.iter().all(|sse| !sse.data.contains("usage")));
    assert_eq!(written.last().unwrap().data, "[DONE]");
}

#[test]
fn a_streamed_error_is_the_last_thing_written() {
    let events = [
        Event::Text("Hal".into()),
        Event::Error(Error::new(503, "overloaded", "Busy")),
        Event::Text("late".into()),
    ];
    let written = write_stream(&events, Value::Null);
    assert_eq!(written.len(), 2);
    let body: Value = serde_json::from_str(&written[1].data).unwrap();
    assert_eq!(body["error"]["message"], "Busy");
}
