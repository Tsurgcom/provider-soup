use provider_soup::config::Format;
use provider_soup::error::Error;
use provider_soup::format::anthropic::{
    AnthropicMessages, CLAUDE_MAX_TOKENS, OTHER_MAX_TOKENS, REDACTED_PREFIX,
};
use provider_soup::format::{Codec, Sse};
use provider_soup::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Value, json};

const CODEC: AnthropicMessages = AnthropicMessages;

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

fn request(model: &str) -> Request {
    Request {
        model: model.into(),
        messages: vec![user(vec![text("Hi")])],
        ..Request::default()
    }
}

fn write(request: &Request) -> Value {
    CODEC.write_request(request).expect("a valid request")
}

fn read(body: Value) -> Request {
    CODEC.read_request(&body).expect("a valid request")
}

fn call(id: &str, arguments: &str) -> Part {
    Part::ToolCall {
        id: id.into(),
        name: "look".into(),
        arguments: arguments.into(),
        signature: None,
    }
}

fn result(id: &str, content: Vec<Part>) -> Part {
    Part::ToolResult {
        id: id.into(),
        content,
        is_error: false,
    }
}

fn sse(data: Value) -> Sse {
    Sse {
        event: data["type"].as_str().map(str::to_owned),
        data: data.to_string(),
    }
}

fn read_stream(events: Vec<Value>) -> Vec<Event> {
    let mut reader = CODEC.stream_reader();
    let mut out: Vec<Event> = events
        .into_iter()
        .flat_map(|event| reader.read(&sse(event)))
        .collect();
    out.extend(reader.end());
    out
}

fn write_stream(events: &[Event]) -> Vec<Value> {
    let mut writer = CODEC.stream_writer(&request("asked"));
    events
        .iter()
        .flat_map(|event| writer.write(event))
        .map(|sse| {
            let data: Value = serde_json::from_str(&sse.data).expect("JSON data");
            assert_eq!(sse.event.as_deref(), data["type"].as_str());
            data
        })
        .collect()
}

fn streamed_content(events: &[Event]) -> Value {
    let events = joined(read_stream(write_stream(events)));
    CODEC.write_response(&request("m"), &events)["content"].clone()
}

fn own(data: &str) -> Signature {
    Signature {
        origin: Format::AnthropicMessages,
        data: data.into(),
    }
}

fn foreign(data: &str) -> Signature {
    Signature {
        origin: Format::Gemini,
        data: data.into(),
    }
}

fn joined(events: Vec<Event>) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    for event in events {
        match (out.last_mut(), event) {
            (Some(Event::Text(whole)), Event::Text(more))
            | (Some(Event::Reasoning(whole)), Event::Reasoning(more)) => whole.push_str(&more),
            (
                Some(Event::ToolCallArguments { index, delta }),
                Event::ToolCallArguments {
                    index: other,
                    delta: more,
                },
            ) if *index == other => delta.push_str(&more),
            (_, event) => out.push(event),
        }
    }
    out
}

fn in_pieces(events: &[Event]) -> Vec<Event> {
    let split = |text: &str| -> Vec<String> { text.chars().map(String::from).collect() };
    events
        .iter()
        .flat_map(|event| match event {
            Event::Text(text) => split(text).into_iter().map(Event::Text).collect(),
            Event::Reasoning(text) => split(text).into_iter().map(Event::Reasoning).collect(),
            Event::ToolCallArguments { index, delta } => split(delta)
                .into_iter()
                .map(|delta| Event::ToolCallArguments {
                    index: *index,
                    delta,
                })
                .collect(),
            other => vec![other.clone()],
        })
        .collect()
}

fn start() -> Event {
    Event::Start {
        id: "msg_1".into(),
        model: "claude-opus-5-6".into(),
    }
}

fn call_start(index: usize, id: &str, signature: Option<Signature>) -> Event {
    Event::ToolCallStart {
        index,
        id: id.into(),
        name: "look".into(),
        signature,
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
        usage: Some(Usage {
            input: 60,
            cache_read: 30,
            cache_write: 20,
            output: 9,
            reasoning: 4,
        }),
    }
}

fn full_answer() -> Vec<Event> {
    vec![
        start(),
        Event::Reasoning("Consider \"both\".".into()),
        Event::ReasoningSignature(own("c2ln")),
        Event::ReasoningSignature(own(&format!("{REDACTED_PREFIX}ZGF0YQ=="))),
        Event::Text("Héllo\nthere".into()),
        call_start(0, "toolu_1", None),
        arguments(0, r#"{"path":"a b","n":1}"#),
        call_start(1, "toolu_2", None),
        arguments(1, "{}"),
        finish(StopReason::ToolCalls),
    ]
}

#[test]
fn names_its_format_and_path() {
    assert_eq!(CODEC.format(), Format::AnthropicMessages);
    assert_eq!(CODEC.path(&request("any")), "/messages");
}

#[test]
fn reads_a_full_request() {
    let request = read(json!({
        "model": "claude-opus-5-6",
        "max_tokens": 1000,
        "stream": true,
        "temperature": 1,
        "top_p": 0.99,
        "top_k": 5,
        "stop_sequences": ["END"],
        "metadata": {"user_id": "u1"},
        "system": [{"type": "text", "text": "One"}, {"type": "text", "text": "Two"}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": "xhigh",
            "format": {"type": "json_schema", "schema": {"type": "object"}},
        },
        "tools": [
            {"name": "look", "description": "Looks", "strict": true,
             "input_schema": {"type": "object", "properties": {}, "additionalProperties": false}},
            {"type": "web_search_20260318", "name": "web_search"},
        ],
        "tool_choice": {"type": "tool", "name": "look", "disable_parallel_tool_use": true},
        "messages": [
            {"role": "system", "content": "Zero"},
            {"role": "user", "content": [
                {"type": "text", "text": "See"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                {"type": "image", "source": {"type": "url", "url": "https://x.test/a"}},
                {"type": "document", "title": "Plan", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGk="}},
                {"type": "document", "title": "T", "source": {"type": "text", "media_type": "text/plain", "data": "words"}},
                {"type": "document", "source": {"type": "url", "url": "https://x.test/b"}},
            ]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "c2ln"},
                {"type": "redacted_thinking", "data": "ZGF0YQ=="},
                {"type": "tool_use", "id": "t1", "name": "look", "input": {"b": 1, "a": 2}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": [
                    {"type": "text", "text": "bad"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                ]},
            ]},
            {"role": "system", "content": "Three"},
            {"role": "assistant", "content": "Done"},
        ],
    }));
    let image = Part::Media {
        mime: "image/png".into(),
        data: "aGk=".into(),
        name: None,
        detail: None,
    };
    assert_eq!(request.system, ["One", "Two", "Zero"]);
    assert_eq!(request.max_output_tokens, Some(1000));
    assert!(request.stream);
    assert_eq!(
        (request.temperature, request.top_p),
        (Some(1.0), Some(0.99))
    );
    assert_eq!(request.stop, ["END"]);
    assert_eq!(request.reasoning_effort.as_deref(), Some("xhigh"));
    assert_eq!(request.tool_choice, Some(ToolChoice::Named("look".into())));
    assert_eq!(request.parallel_tool_calls, Some(false));
    assert_eq!(request.tools.len(), 1);
    assert_eq!(request.tools[0].strict, Some(true));
    assert_eq!(
        request.output_schema.and_then(|wanted| wanted.schema),
        Some(json!({"type": "object"}))
    );
    assert_eq!(request.top_k, Some(5));
    assert!(!request.extra.contains_key("top_k"));
    assert_eq!(request.extra["tools"][0]["name"], "web_search");
    assert_eq!(
        request.messages,
        [
            user(vec![
                text("See"),
                image.clone(),
                Part::MediaUrl {
                    mime: None,
                    url: "https://x.test/a".into(),
                    name: None,
                    detail: None,
                },
                Part::Media {
                    mime: "application/pdf".into(),
                    data: "aGk=".into(),
                    name: Some("Plan".into()),
                    detail: None,
                },
                text("T"),
                text("words"),
                Part::MediaUrl {
                    mime: Some("application/pdf".into()),
                    url: "https://x.test/b".into(),
                    name: None,
                    detail: None,
                },
            ]),
            assistant(vec![
                Part::Reasoning {
                    text: "hmm".into(),
                    signature: Some(own("c2ln"))
                },
                Part::Reasoning {
                    text: String::new(),
                    signature: Some(own(&format!("{REDACTED_PREFIX}ZGF0YQ==")))
                },
                call("t1", r#"{"b":1,"a":2}"#),
            ]),
            user(vec![Part::ToolResult {
                id: "t1".into(),
                content: vec![text("bad"), image],
                is_error: true
            }]),
            Message {
                role: Role::Developer,
                parts: vec![text("Three")],
            },
            assistant(vec![text("Done")]),
        ]
    );
}

#[test]
fn a_native_request_survives_a_round_trip() {
    let body = json!({
        "model": "claude-opus-4-6",
        "max_tokens": 4000,
        "metadata": {"user_id": "u1"},
        "output_config": {"effort": "max", "task_budget": {"type": "tokens", "total": 20000}},
        "thinking": {"type": "adaptive", "display": "omitted"},
        "system": "Be brief",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Go"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "", "signature": "c2ln"},
                {"type": "redacted_thinking", "data": "ZGF0YQ=="},
                {"type": "text", "text": "Looking"},
                {"type": "tool_use", "id": "t1", "name": "look", "input": {"b": 1, "a": [2]}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "found", "is_error": true},
                {"type": "text", "text": "And?"},
            ]},
        ],
        "tools": [
            {"name": "look", "description": "Looks", "input_schema": {"type": "object", "properties": {}}},
            {"type": "bash_20250124", "name": "bash"},
        ],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        "stop_sequences": ["END"],
        "stream": true,
    });
    assert_eq!(write(&read(body.clone())), body);
}

#[test]
fn names_the_wrong_field() {
    let message =
        |content: Value| json!({"model": "m", "messages": [{"role": "user", "content": content}]});
    for (body, at) in [
        (json!([]), "body"),
        (json!({"messages": []}), "model"),
        (json!({"model": "m"}), "messages"),
        (json!({"model": "m", "messages": {}}), "messages"),
        (
            json!({"model": "m", "messages": [{"role": "tool", "content": ""}]}),
            "messages.0.role",
        ),
        (message(json!(5)), "messages.0.content"),
        (
            message(json!([{"type": "text"}])),
            "messages.0.content.0.text",
        ),
        (
            message(json!([{"type": "tool_use", "id": "a", "name": "b", "input": "x"}])),
            "messages.0.content.0.input",
        ),
        (
            message(json!([{"type": "image", "source": {"type": "file", "file_id": "f"}}])),
            "messages.0.content.0.source",
        ),
        (
            message(json!([{"type": "container_upload", "file_id": "f"}])),
            "messages.0.content.0.type",
        ),
        (
            json!({"model": "m", "messages": [], "tools": [{"name": "x"}]}),
            "tools.0.input_schema",
        ),
        (
            json!({"model": "m", "messages": [], "tool_choice": {"type": "some"}}),
            "tool_choice.type",
        ),
        (
            json!({"model": "m", "messages": [], "max_tokens": "9"}),
            "max_tokens",
        ),
    ] {
        let error = CODEC.read_request(&body).expect_err(at);
        assert_eq!(error.status, 400);
        assert!(
            error.message.starts_with(&format!("{at}: ")),
            "{}",
            error.message
        );
    }
}

#[test]
fn turns_alternate_and_results_come_first() {
    let mut request = request("claude-opus-5-6");
    request.messages = vec![
        assistant(vec![text("Welcome")]),
        user(vec![text("Look"), text("  ")]),
        user(vec![text("twice")]),
        assistant(vec![call("functions.look:0", "")]),
        assistant(vec![call("b", r#"{"a":"#)]),
        user(vec![text("Hurry")]),
        user(vec![result("functions.look:0", vec![text("one")])]),
        user(vec![
            result("b", vec![]),
            Part::ToolResult {
                id: "c".into(),
                content: vec![],
                is_error: true,
            },
        ]),
        assistant(vec![text("So far \n")]),
    ];
    assert_eq!(
        write(&request)["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "Begin."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Welcome"}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Look  "},
                {"type": "text", "text": "twice"},
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "functions_look_0", "name": "look", "input": {}},
                {"type": "tool_use", "id": "b", "name": "look", "input": {"INVALID_JSON": "{\"a\":"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "functions_look_0", "content": "one"},
                {"type": "tool_result", "tool_use_id": "b"},
                {"type": "tool_result", "tool_use_id": "c", "content": "The tool failed.", "is_error": true},
                {"type": "text", "text": "Hurry"},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "So far"}]},
        ])
    );
    request.messages = vec![user(vec![text(" ")])];
    assert_eq!(CODEC.write_request(&request).unwrap_err().status, 400);
}

#[test]
fn writes_media() {
    let media = |mime: &str, data: &str| Part::Media {
        mime: mime.into(),
        data: data.into(),
        name: Some(" file ".into()),
        detail: Some("high".into()),
    };
    let url = |mime: Option<&str>, url: &str| Part::MediaUrl {
        mime: mime.map(str::to_owned),
        url: url.into(),
        name: None,
        detail: None,
    };
    let mut request = request("claude-opus-5-6");
    request.messages = vec![user(vec![
        media("image/jpg", "aG\nk="),
        media("application/pdf", "aGk="),
        media("text/csv; charset=utf-8", "w6ksYg=="),
        url(None, "https://x.test/a.png"),
        url(None, "https://x.test/a.PDF?x=1"),
        url(None, "data:image/gif;base64,aGk="),
        result("t", vec![text("see"), media("image/webp", "aGk=")]),
    ])];
    assert_eq!(
        write(&request)["messages"][0]["content"],
        json!([
            {"type": "tool_result", "tool_use_id": "t", "content": [
                {"type": "text", "text": "see"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "aGk="}},
            ]},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "aGk="}},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGk="}, "title": "file"},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "é,b"}, "title": "file"},
            {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}},
            {"type": "document", "source": {"type": "url", "url": "https://x.test/a.PDF?x=1"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": "aGk="}},
        ])
    );
    for part in [
        media("audio/wav", "aGk="),
        media("text/plain", "!!"),
        url(None, "gs://bucket/a.png"),
        url(Some("video/mp4"), "https://x.test/a.mp4"),
    ] {
        request.messages = vec![user(vec![part])];
        assert_eq!(CODEC.write_request(&request).unwrap_err().status, 400);
    }
}

#[test]
fn thinking_goes_back_only_when_it_can_be_verified() {
    let thought = |signature: Option<&str>| Part::Reasoning {
        text: "hmm".into(),
        signature: signature.map(own),
    };
    let messages = vec![
        user(vec![text("Hi")]),
        assistant(vec![thought(None), thought(Some("c2ln")), text("Yes")]),
        user(vec![text("Go")]),
    ];
    let mut request = request("claude-opus-5-6");
    request.messages = messages;
    let signed = json!({"type": "thinking", "thinking": "hmm", "signature": "c2ln"});
    let yes = json!({"type": "text", "text": "Yes"});
    assert_eq!(
        write(&request)["messages"][1]["content"],
        json!([signed, yes])
    );
    request.model = "some-other-model".into();
    assert_eq!(
        write(&request)["messages"][1]["content"],
        json!([{"type": "thinking", "thinking": "hmm", "signature": ""}, signed, yes])
    );
}

#[test]
fn chooses_max_tokens_when_the_client_did_not() {
    for (model, expected) in [
        ("claude-opus-5-6", CLAUDE_MAX_TOKENS),
        ("claude-haiku-4-5-20251001", CLAUDE_MAX_TOKENS),
        ("claude-opus-4-20250514", OTHER_MAX_TOKENS),
        ("some-other-model", OTHER_MAX_TOKENS),
    ] {
        assert_eq!(write(&request(model))["max_tokens"], expected, "{model}");
    }
    let mut request = request("claude-opus-5-6");
    request.max_output_tokens = Some(7);
    assert_eq!(write(&request)["max_tokens"], 7);
}

#[test]
fn maps_effort_for_each_model() {
    let adaptive = json!({"type": "adaptive", "display": "summarized"});
    let budget = |tokens: u64| json!({"type": "enabled", "budget_tokens": tokens});
    let disabled = json!({"type": "disabled"});
    let none = Value::Null;
    for (model, effort, thinking, sent) in [
        ("claude-opus-5-6", "xhigh", &adaptive, json!("xhigh")),
        ("claude-opus-5-6", "minimal", &adaptive, json!("low")),
        ("claude-opus-5-6", "none", &none, json!("low")),
        ("claude-fable-5-2", "none", &none, json!("low")),
        ("claude-sonnet-5-6", "none", &none, json!("low")),
        ("claude-opus-9", "none", &none, json!("low")),
        (
            "claude-sonnet-5-5",
            "none",
            &json!({"type": "between_tools"}),
            none.clone(),
        ),
        ("claude-haiku-5-5", "none", &disabled, none.clone()),
        ("claude-opus-5", "none", &disabled, none.clone()),
        ("anthropic.claude-opus-4-8", "none", &disabled, none.clone()),
        ("claude-sonnet-4-6", "xhigh", &adaptive, json!("high")),
        (
            "anthropic/claude-sonnet-4.6",
            "max",
            &adaptive,
            json!("max"),
        ),
        ("claude-mythos-preview", "xhigh", &adaptive, json!("high")),
        (
            "claude-opus-4-5@20251101",
            "max",
            &budget(32_000),
            json!("high"),
        ),
        ("claude-haiku-4-5", "medium", &budget(8_192), none.clone()),
        ("claude-haiku-4-5", "none", &none, none.clone()),
        ("claude-3-5-haiku-20241022", "high", &none, none.clone()),
        ("some-other-model", "low", &budget(2_048), none.clone()),
        ("some-other-model", "none", &disabled, none.clone()),
    ] {
        let mut request = request(model);
        request.reasoning_effort = Some(effort.into());
        let body = write(&request);
        assert_eq!(&body["thinking"], thinking, "{model} {effort}");
        assert_eq!(body["output_config"]["effort"], sent, "{model} {effort}");
    }
    let mut request = request("claude-haiku-4-5");
    request.reasoning_effort = Some("high".into());
    request.max_output_tokens = Some(4_000);
    assert_eq!(write(&request)["thinking"], budget(2_000));
    request.max_output_tokens = Some(1_500);
    assert_eq!(write(&request)["thinking"], none);
    request.reasoning_effort = Some("extreme".into());
    assert_eq!(CODEC.write_request(&request).unwrap_err().status, 400);
}

#[test]
fn reads_effort_from_thinking_settings() {
    for (settings, expected) in [
        (json!({}), None),
        (json!({"thinking": {"type": "adaptive"}}), None),
        (json!({"thinking": {"type": "disabled"}}), Some("none")),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
            Some("low"),
        ),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 8192}}),
            Some("medium"),
        ),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 31999}}),
            Some("high"),
        ),
        (json!({"output_config": {"effort": "max"}}), Some("max")),
    ] {
        let mut body = settings.clone();
        body["model"] = json!("m");
        body["messages"] = json!([]);
        assert_eq!(
            read(body).reasoning_effort.as_deref(),
            expected,
            "{settings}"
        );
    }
}

#[test]
fn leaves_out_sampling_a_model_rejects() {
    let sampled = |model: &str, effort: Option<&str>, temperature: Option<f64>, top_p| {
        let mut request = request(model);
        request.reasoning_effort = effort.map(str::to_owned);
        request.temperature = temperature;
        request.top_p = top_p;
        request.top_k = Some(5);
        request.seed = Some(1);
        request.presence_penalty = Some(0.5);
        request.frequency_penalty = Some(0.5);
        let body = write(&request);
        for name in ["seed", "presence_penalty", "frequency_penalty"] {
            assert_eq!(body.get(name), None);
        }
        json!([body["temperature"], body["top_p"], body["top_k"]])
    };
    let (hot, p) = (Some(1.5), Some(0.5));
    assert_eq!(
        sampled("claude-opus-5-6", None, hot, p),
        json!([null, null, null])
    );
    assert_eq!(
        sampled("claude-sonnet-4-6", None, hot, p),
        json!([1.0, null, 5])
    );
    assert_eq!(
        sampled("claude-sonnet-4-6", None, None, p),
        json!([null, 0.5, 5])
    );
    assert_eq!(
        sampled("claude-sonnet-4-6", Some("low"), hot, p),
        json!([null, null, null])
    );
    assert_eq!(
        sampled("claude-haiku-4-5", Some("low"), hot, Some(0.96)),
        json!([null, 0.96, null])
    );
    assert_eq!(
        sampled("some-other-model", None, hot, p),
        json!([1.5, 0.5, 5])
    );
}

#[test]
fn writes_tools_and_choices() {
    let tool = |parameters: Value, strict: Option<bool>| Tool {
        name: "look".into(),
        description: None,
        parameters,
        strict,
    };
    let mut request = request("claude-haiku-4-5");
    request.tool_choice = Some(ToolChoice::Required);
    assert_eq!(write(&request).get("tool_choice"), None);

    request.tools = vec![
        tool(Value::Null, None),
        tool(
            json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}}),
            Some(true),
        ),
        tool(
            json!({"type": "object", "additionalProperties": true}),
            Some(true),
        ),
    ];
    request.reasoning_effort = Some("high".into());
    let body = write(&request);
    assert_eq!(
        body["tools"],
        json!([
            {"name": "look", "input_schema": {"type": "object", "properties": {}}},
            {"name": "look", "strict": true, "input_schema": {
                "type": "object",
                "properties": {"n": {"type": "integer", "description": "minimum: 1"}},
                "additionalProperties": false,
            }},
            {"name": "look", "input_schema": {"type": "object", "additionalProperties": true}},
        ])
    );
    assert_eq!(body["tool_choice"], json!({"type": "any"}));
    assert_eq!(body.get("thinking"), None);

    for (choice, parallel, expected) in [
        (None, None, Value::Null),
        (
            None,
            Some(false),
            json!({"type": "auto", "disable_parallel_tool_use": true}),
        ),
        (Some(ToolChoice::Auto), Some(true), json!({"type": "auto"})),
        (Some(ToolChoice::None), Some(false), json!({"type": "none"})),
        (
            Some(ToolChoice::Named("look".into())),
            Some(false),
            json!({"type": "tool", "name": "look", "disable_parallel_tool_use": true}),
        ),
    ] {
        request.tool_choice = choice;
        request.parallel_tool_calls = parallel;
        assert_eq!(write(&request)["tool_choice"], expected);
    }
}

#[test]
fn writes_output_schemas() {
    let mut request = request("claude-opus-5-6");
    let mut set = |schema: Option<Value>, strict: bool| {
        request.output_schema = Some(OutputSchema {
            name: "answer".into(),
            schema,
            strict,
        });
        CODEC.write_request(&request)
    };
    let body = set(
        Some(json!({
            "type": "object",
            "properties": {
                "tags": {"type": "array", "description": "Tags", "maxItems": 3, "minItems": 1,
                         "items": {"oneOf": [{"type": "string"}, {"type": "null"}]}},
                "minimum": {"$ref": "#/$defs/size"},
            },
            "required": ["tags", "minimum"],
            "$defs": {"size": {"type": "number", "maximum": 9}},
        })),
        true,
    )
    .expect("an enforceable schema");
    assert_eq!(
        body["output_config"],
        json!({"format": {"type": "json_schema", "schema": {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "description": "Tags (maxItems: 3)", "minItems": 1,
                         "items": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                "minimum": {"$ref": "#/$defs/size"},
            },
            "required": ["tags", "minimum"],
            "$defs": {"size": {"type": "number", "description": "maximum: 9"}},
            "additionalProperties": false,
        }}})
    );
    let open = json!({"type": "object"});
    assert_eq!(set(Some(open.clone()), true).unwrap_err().status, 400);
    let body = set(None, true).expect("JSON without a schema");
    assert_eq!(body.get("output_config"), None);
    assert!(
        body["system"]
            .as_str()
            .is_some_and(|text| text.contains("JSON object"))
    );
    let body = set(Some(open), false).expect("a best-effort schema");
    assert_eq!(body.get("output_config"), None);
    assert!(
        body["system"]
            .as_str()
            .is_some_and(|text| text.contains(r#"{"type":"object"}"#))
    );
}

#[test]
fn ignores_fields_of_other_formats() {
    let mut request = request("claude-opus-5-6");
    for (name, value) in [
        ("metadata", json!({"team": "a"})),
        ("service_tier", json!("flex")),
        ("thinking", json!({"type": "enabled"})),
        ("tools", json!([{"type": "web_search"}])),
        ("logprobs", json!(true)),
    ] {
        request.extra.insert(name.into(), value);
    }
    let body = write(&request);
    let names: Vec<&String> = body.as_object().expect("an object").keys().collect();
    assert_eq!(names, ["model", "max_tokens", "messages"]);
}

#[test]
fn answers_survive_a_round_trip_whole() {
    let body = CODEC.write_response(&request("asked"), &full_answer());
    assert_eq!(
        body,
        json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [
                {"type": "thinking", "thinking": "Consider \"both\".", "signature": "c2ln"},
                {"type": "redacted_thinking", "data": "ZGF0YQ=="},
                {"type": "text", "text": "Héllo\nthere"},
                {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"path": "a b", "n": 1}},
                {"type": "tool_use", "id": "toolu_2", "name": "look", "input": {}},
            ],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30,
                "output_tokens": 9,
                "output_tokens_details": {"thinking_tokens": 4},
            },
        })
    );
    assert_eq!(CODEC.read_response(&body), Ok(full_answer()));
}

#[test]
fn answers_survive_a_round_trip_streamed() {
    let pieces = in_pieces(&full_answer());
    let events = write_stream(&pieces);
    let mut open = None;
    let mut next = 0;
    for event in &events {
        match event["type"].as_str() {
            Some("content_block_start") => {
                assert_eq!((open, &event["index"]), (None, &json!(next)));
                open = Some(next);
            }
            Some("content_block_delta") => assert_eq!(event["index"], json!(open)),
            Some("content_block_stop") => {
                assert_eq!(event["index"], json!(open));
                open = None;
                next += 1;
            }
            _ => assert_eq!(open, None),
        }
    }
    assert_eq!(next, 5);
    assert_eq!(joined(read_stream(events)), full_answer());
}

#[test]
fn a_tool_signature_returns_with_its_call() {
    let events = [
        start(),
        Event::Reasoning("hmm".into()),
        Event::ReasoningSignature(foreign("dGhpbms=")),
        call_start(0, "a", Some(foreign("Z2VtaW5p"))),
        arguments(0, "{}"),
        finish(StopReason::ToolCalls),
    ];
    let expected = json!([
        {"type": "thinking", "thinking": "hmm",
         "signature": foreign("dGhpbms=").to_wire(Format::AnthropicMessages)},
        {"type": "redacted_thinking",
         "data": foreign("Z2VtaW5p").to_wire(Format::AnthropicMessages)},
        {"type": "tool_use", "id": "a", "name": "look", "input": {}},
    ]);
    let content = CODEC.write_response(&request("m"), &events)["content"].clone();
    assert_eq!(content, expected);
    assert_eq!(streamed_content(&in_pieces(&events)), expected);

    let mut request = read(json!({
        "model": "m",
        "messages": [{"role": "assistant", "content": content}],
    }));
    assert_eq!(
        request.messages[0].parts,
        [
            Part::Reasoning {
                text: "hmm".into(),
                signature: Some(foreign("dGhpbms=")),
            },
            Part::ToolCall {
                id: "a".into(),
                name: "look".into(),
                arguments: "{}".into(),
                signature: Some(foreign("Z2VtaW5p")),
            }
        ]
    );
    request.model = "claude-opus-5-6".into();
    let body = write(&request);
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type": "tool_use", "id": "a", "name": "look", "input": {}}])
    );
    request.model = "some-other-model".into();
    let body = write(&request);
    assert_eq!(body["messages"][1]["content"][0]["signature"], "");
    assert!(!body.to_string().contains("dGhpbms="));
    assert!(!body.to_string().contains("Z2VtaW5p"));
}

#[test]
fn own_signatures_survive_a_client_of_another_format() {
    let events = CODEC
        .read_response(&json!({
            "type": "message", "id": "msg_1", "model": "claude-opus-5-6",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "c2ln"},
                {"type": "redacted_thinking", "data": "ZGF0YQ=="},
                {"type": "text", "text": "Yes"},
            ],
            "stop_reason": "end_turn",
        }))
        .expect("an answer");
    for client in [Format::OpenaiChat, Format::OpenaiResponses, Format::Gemini] {
        let mut parts = Vec::new();
        for event in &events {
            match event {
                Event::ReasoningSignature(signature) => {
                    assert_eq!(signature.origin, Format::AnthropicMessages);
                    let wire = signature.to_wire(client);
                    parts.push(Part::Reasoning {
                        text: if parts.is_empty() { "hmm" } else { "" }.into(),
                        signature: Some(Signature::from_wire(client, &wire)),
                    });
                }
                Event::Text(words) => parts.push(text(words)),
                _ => {}
            }
        }
        let mut request = request("claude-opus-5-6");
        request.messages.push(assistant(parts));
        assert_eq!(
            write(&request)["messages"][1]["content"],
            json!([
                {"type": "thinking", "thinking": "hmm", "signature": "c2ln"},
                {"type": "redacted_thinking", "data": "ZGF0YQ=="},
                {"type": "text", "text": "Yes"},
            ])
        );
    }
}

#[test]
fn strips_foreign_thinking_from_a_passed_through_body() {
    let mark = |data: &str| foreign(data).to_wire(Format::AnthropicMessages);
    let own = json!([
        {"type": "thinking", "thinking": "own", "signature": "c2ln"},
        {"type": "redacted_thinking", "data": "ZGF0YQ=="},
    ]);
    let call = json!({"type": "tool_use", "id": "a", "name": "look", "input": {"signature": "x"},
                      "cache_control": {"type": "ephemeral"}});
    let unsigned = json!({"type": "thinking", "thinking": "bare", "signature": ""});
    let body = |model: &str, content: Value, emptied: Vec<Value>| {
        let mut messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": content}),
            json!({"role": "assistant", "content": []}),
        ];
        messages.extend(emptied);
        json!({"model": model, "a_new_field": [1], "messages": messages})
    };
    let gone = json!({"role": "assistant", "content": [
        {"type": "thinking", "thinking": "theirs", "signature": mark("eA==")},
    ]});
    for (model, kept) in [
        ("claude-opus-5-6", json!([own[0], own[1], call])),
        ("some-other-model", json!([own[0], unsigned, own[1], call])),
    ] {
        let mut dirty = body(
            model,
            json!([
                own[0],
                {"type": "thinking", "thinking": "theirs", "signature": mark("eA==")},
                unsigned,
                own[1],
                {"type": "redacted_thinking", "data": mark("eQ==")},
                call,
            ]),
            vec![gone.clone()],
        );
        CODEC.strip_foreign(&mut dirty);
        let clean = body(model, kept, vec![]);
        assert_eq!(dirty.to_string(), clean.to_string());
        CODEC.strip_foreign(&mut dirty);
        assert_eq!(dirty, clean);
    }
    for mut odd in [json!(null), json!([]), json!({"messages": [1, {}]})] {
        let before = odd.clone();
        CODEC.strip_foreign(&mut odd);
        assert_eq!(odd, before);
    }
}

#[test]
fn instructions_keep_their_place() {
    let developer = |words: &str| Message {
        role: Role::Developer,
        parts: vec![text(words)],
    };
    let block = |words: &str| json!([{"type": "text", "text": words}]);
    let mut request = request("claude-opus-5-6");
    request.system = vec!["One".into()];
    request.messages = vec![
        user(vec![text("Hi")]),
        assistant(vec![call("a", "{}")]),
        developer("Two"),
        user(vec![result("a", vec![text("found")])]),
        assistant(vec![text("Yes")]),
        developer("Three"),
        user(vec![text("Go")]),
        developer("Four"),
    ];
    for model in [
        "claude-opus-5-6",
        "claude-opus-4-8",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5",
    ] {
        request.model = model.into();
        let body = write(&request);
        assert_eq!(body["system"], "One");
        assert_eq!(
            body["messages"],
            json!([
                {"role": "user", "content": block("Hi")},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "a", "name": "look", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "found"}]},
                {"role": "system", "content": block("Two")},
                {"role": "assistant", "content": block("Yes")},
                {"role": "user", "content": block("Go")},
                {"role": "system", "content": [
                    {"type": "text", "text": "Three"}, {"type": "text", "text": "Four"}]},
            ]),
            "{model}"
        );
    }
    for model in [
        "claude-sonnet-5",
        "claude-opus-4-7",
        "claude-mythos-preview",
        "some-other-model",
    ] {
        request.model = model.into();
        let body = write(&request);
        assert_eq!(
            body["system"],
            json!([
                {"type": "text", "text": "One"}, {"type": "text", "text": "Two"},
                {"type": "text", "text": "Three"}, {"type": "text", "text": "Four"},
            ])
        );
        assert_eq!(body["messages"].as_array().map(Vec::len), Some(5));
    }
    request.model = "claude-opus-5-6".into();
    request.messages = vec![
        developer("Two"),
        user(vec![text("Hi")]),
        assistant(vec![text("Yes")]),
        developer("Go on"),
    ];
    assert_eq!(
        write(&request)["messages"],
        json!([
            {"role": "user", "content": block("Hi")},
            {"role": "system", "content": block("Two")},
            {"role": "assistant", "content": block("Yes")},
            {"role": "user", "content": block("Go on")},
        ])
    );
}

#[test]
fn a_summary_request_shows_the_thinking() {
    let summary = |display: &str| {
        read(json!({"model": "m", "messages": [], "thinking": {"type": "adaptive", "display": display}}))
            .reasoning_summary
    };
    assert_eq!(summary("summarized").as_deref(), Some("auto"));
    assert_eq!(summary("omitted"), None);
    let mut request = request("claude-opus-5-6");
    request.reasoning_summary = Some("detailed".into());
    assert_eq!(
        write(&request)["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    request.model = "claude-haiku-4-5".into();
    assert_eq!(write(&request).get("thinking"), None);
}

#[test]
fn the_end_carries_its_stop_sequence_and_reason() {
    let refusal = json!({"type": "refusal", "category": null, "explanation": "Not allowed"});
    for (reason, stop, sequence, details, detail) in [
        (
            "stop_sequence",
            StopReason::StopSequence,
            Some("END"),
            Value::Null,
            None,
        ),
        (
            "refusal",
            StopReason::ContentFilter,
            None,
            refusal,
            Some("Not allowed"),
        ),
    ] {
        let end = Event::Finish {
            reason: stop,
            stop_sequence: sequence.map(str::to_owned),
            detail: detail.map(str::to_owned),
            usage: Some(Usage::default()),
        };
        let body = CODEC.write_response(&request("asked"), std::slice::from_ref(&end));
        assert_eq!(body["model"], "asked");
        assert_eq!(body["stop_reason"], reason);
        assert_eq!(body["stop_sequence"], json!(sequence));
        assert_eq!(body["stop_details"], details);
        assert_eq!(
            CODEC.read_response(&body).expect("an answer").last(),
            Some(&end)
        );
        let streamed = write_stream(std::slice::from_ref(&end));
        assert_eq!(streamed[1]["delta"]["stop_details"], details);
        assert_eq!(read_stream(streamed).last(), Some(&end));
    }
}

#[test]
fn refuses_a_request_that_leaves_the_conversation_elsewhere() {
    let body = |name: &str, value: Value| {
        let mut body = json!({
            "model": "m", "max_tokens": 9,
            "messages": [{"role": "user", "content": "And?"}],
        });
        body[name] = value;
        body
    };
    for (name, value, code) in [
        (
            "thread",
            json!({"type": "continue", "previous_message_id": "msg_1"}),
            "thread_unsupported_request",
        ),
        (
            "thread",
            json!({"type": "a_new_kind"}),
            "thread_unsupported_request",
        ),
        (
            "resumption",
            json!({"type": "enabled", "token": "Er0B"}),
            "resumption_token_unusable",
        ),
    ] {
        let error = CODEC.read_request(&body(name, value)).expect_err(name);
        assert_eq!((error.status, error.code.as_str()), (400, code));
        let written = CODEC.write_error(&error);
        assert_eq!(written["error"]["type"], "invalid_request_error");
        assert_eq!(written["error"]["details"], json!({"error_code": code}));
        assert_eq!(CODEC.read_error(400, written.to_string().as_bytes()), error);
    }
    for (name, value) in [
        ("thread", Value::Null),
        ("thread", json!({"type": "create"})),
        ("resumption", json!({"type": "enabled"})),
        ("resumption", json!({"type": "enabled", "token": null})),
    ] {
        assert_eq!(read(body(name, value)).messages, [user(vec![text("And?")])]);
    }
}

#[test]
fn strict_is_kept_only_for_schemas_every_format_can_enforce() {
    let closed = |properties: Value, required: Value| {
        json!({"type": "object", "properties": properties, "required": required,
               "additionalProperties": false})
    };
    let one = |schema: Value| closed(json!({"a": schema}), json!(["a"]));
    let string = json!({"type": "string"});
    let mut shared = one(json!({"$ref": "#/$defs/size"}));
    shared["$defs"] = json!({"size": {"type": "number", "maximum": 9}});
    let mut loose = one(string.clone());
    loose["additionalProperties"] = json!(true);
    let mut choice = one(string.clone());
    choice["anyOf"] = json!([string]);
    for (schema, strict) in [
        (one(string.clone()), true),
        (closed(json!({}), json!([])), true),
        (shared, true),
        (
            one(json!({"anyOf": [closed(json!({"b": string}), json!(["b"])), {"type": "null"}]})),
            true,
        ),
        (one(json!({"type": "string", "format": "date"})), true),
        (
            closed(json!({"a": string, "b": string}), json!(["a"])),
            false,
        ),
        (closed(json!({"a": string}), Value::Null), false),
        (
            one(json!({"type": "array", "items": closed(json!({"b": string}), json!([]))})),
            false,
        ),
        (one(json!({"type": "string", "format": "uri"})), false),
        (one(json!({"type": "string", "default": "x"})), false),
        (one(json!({"$ref": "#", "description": "x"})), false),
        (one(json!({"oneOf": [string]})), false),
        (one(json!({"description": "anything"})), false),
        (loose, false),
        (choice, false),
        (json!({"type": "object"}), false),
        (json!({"type": "array", "items": string}), false),
    ] {
        let request = read(json!({
            "model": "m", "messages": [],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
            "tools": [
                {"name": "look", "strict": true, "input_schema": schema},
                {"name": "see", "strict": false, "input_schema": schema},
                {"name": "peek", "input_schema": schema},
            ],
        }));
        let output = request.output_schema.expect("an output schema");
        assert_eq!(output.strict, strict, "{schema}");
        assert_eq!(output.schema.as_ref(), Some(&schema));
        let tools: Vec<Option<bool>> = request.tools.iter().map(|tool| tool.strict).collect();
        assert_eq!(tools, [strict.then_some(true), Some(false), None]);
    }
}

#[test]
fn blank_text_survives_between_parts() {
    let split = || ["Hello", " ", "world", "\n\n", "- item"].map(text).to_vec();
    let block = |words: &str| json!({"type": "text", "text": words});
    let mut request = request("claude-opus-5-6");
    request.messages = vec![
        user(split()),
        assistant([vec![text("\n")], split(), vec![call("a", "{}")]].concat()),
        user(vec![result("a", split()), text(" ")]),
        assistant(vec![text(" "), text("\n")]),
        user(vec![text(" "), text("Go")]),
    ];
    assert_eq!(
        write(&request)["messages"],
        json!([
            {"role": "user", "content": [block("Hello "), block("world\n\n"), block("- item")]},
            {"role": "assistant", "content": [
                block("\nHello world\n\n- item"),
                {"type": "tool_use", "id": "a", "name": "look", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": [
                    block("Hello "), block("world\n\n"), block("- item")]},
                block(" Go"),
            ]},
        ])
    );
}

#[test]
fn a_late_foreign_signature_leaves_the_text_last() {
    let sign = |data: &str| Event::ReasoningSignature(foreign(data));
    let signed = |data: &str| {
        json!({"type": "thinking", "thinking": "",
               "signature": foreign(data).to_wire(Format::AnthropicMessages)})
    };
    let block = |words: &str| json!({"type": "text", "text": words});
    let tool = json!({"type": "tool_use", "id": "a", "name": "look", "input": {}});
    let words = |words: &str| Event::Text(words.into());
    for (middle, whole, streamed) in [
        (
            vec![words("Done"), sign("eA==")],
            json!([signed("eA=="), block("Done")]),
            json!([block("Done")]),
        ),
        (
            vec![words("Do"), sign("eA=="), words("ne")],
            json!([signed("eA=="), block("Done")]),
            json!([block("Done")]),
        ),
        (
            vec![sign("eA=="), words("Done")],
            json!([signed("eA=="), block("Done")]),
            json!([signed("eA=="), block("Done")]),
        ),
        (
            vec![
                words("Let me see"),
                sign("eA=="),
                call_start(0, "a", None),
                arguments(0, "{}"),
                sign("eQ=="),
                words("Done"),
            ],
            json!([
                block("Let me see"),
                signed("eA=="),
                tool,
                signed("eQ=="),
                block("Done")
            ]),
            json!([
                block("Let me see"),
                signed("eA=="),
                tool,
                signed("eQ=="),
                block("Done")
            ]),
        ),
        (
            vec![call_start(0, "a", None), arguments(0, "{}"), sign("eA==")],
            json!([signed("eA=="), tool]),
            json!([tool]),
        ),
    ] {
        let events = [vec![start()], middle, vec![finish(StopReason::End)]].concat();
        assert_eq!(
            CODEC.write_response(&request("m"), &events)["content"],
            whole
        );
        assert_eq!(streamed_content(&in_pieces(&events)), streamed);
    }
}

#[test]
fn a_file_in_an_answer_is_left_out() {
    let file = Event::Media {
        mime: "image/png".into(),
        data: "aGk=".into(),
    };
    let events = [
        start(),
        Event::Text("See".into()),
        file,
        Event::Text(" it".into()),
        finish(StopReason::End),
    ];
    let expected = json!([{"type": "text", "text": "See it"}]);
    assert_eq!(
        CODEC.write_response(&request("m"), &events)["content"],
        expected
    );
    assert_eq!(streamed_content(&events), expected);
}

#[test]
fn reads_a_provider_stream() {
    let events = read_stream(vec![
        json!({"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [],
            "model": "claude-opus-5-6", "stop_reason": null,
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 30,
                      "cache_creation_input_tokens": 20, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0,
               "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "ping"}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "thinking_delta", "thinking": ""}}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "signature_delta", "signature": "c2"}}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "signature_delta", "signature": "ln"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1,
               "content_block": {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1,
               "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2,
               "content_block": {"type": "tool_use", "id": "a", "name": "look", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2,
               "delta": {"type": "input_json_delta", "partial_json": ""}}),
        json!({"type": "content_block_delta", "index": 2,
               "delta": {"type": "input_json_delta", "partial_json": "{\"a\":"}}),
        json!({"type": "content_block_delta", "index": 2,
               "delta": {"type": "input_json_delta", "partial_json": "1}"}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "content_block_start", "index": 3,
               "content_block": {"type": "tool_use", "id": "b", "name": "look", "input": {}}}),
        json!({"type": "a_future_event"}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
               "usage": {"input_tokens": null, "output_tokens": 9,
                         "output_tokens_details": {"thinking_tokens": 4}}}),
        json!({"type": "message_stop"}),
        json!({"type": "ping"}),
    ]);
    assert_eq!(
        events,
        [
            start(),
            Event::ReasoningSignature(own("c2ln")),
            call_start(0, "a", None),
            arguments(0, "{\"a\":"),
            arguments(0, "1}"),
            call_start(1, "b", None),
            arguments(1, "{}"),
            finish(StopReason::ToolCalls),
        ]
    );
}

#[test]
fn a_cut_stream_is_an_error() {
    let begin =
        json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-opus-5-6"}});
    let stop = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}});
    for events in [vec![], vec![begin.clone()], vec![begin.clone(), stop]] {
        let out = read_stream(events);
        let Some(Event::Error(error)) = out.last() else {
            panic!("expected an error, got {out:?}");
        };
        assert_eq!((error.status, error.code.as_str()), (502, "stream_closed"));
    }
    let overloaded =
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
    let text = json!({"type": "content_block_delta", "index": 0,
                      "delta": {"type": "text_delta", "text": "He"}});
    assert_eq!(
        read_stream(vec![begin, text.clone(), overloaded, text]),
        [
            start(),
            Event::Text("He".into()),
            Event::Error(Error::new(529, "overloaded", "Overloaded")),
        ]
    );
    let mut reader = CODEC.stream_reader();
    let broken = Sse {
        event: Some("message_start".into()),
        data: "{\"type\":".into(),
    };
    assert!(matches!(reader.read(&broken)[..], [Event::Error(_)]));
    assert!(reader.end().is_empty());
}

#[test]
fn maps_stop_reasons_both_ways() {
    let answer = |reason: &str| {
        json!({"type": "message", "id": "msg_1", "model": "m", "stop_reason": reason,
               "content": [{"type": "text", "text": "x"}]})
    };
    for (name, reason, back) in [
        ("end_turn", StopReason::End, "end_turn"),
        ("pause_turn", StopReason::End, "end_turn"),
        ("stop_sequence", StopReason::StopSequence, "stop_sequence"),
        ("max_tokens", StopReason::Length, "max_tokens"),
        (
            "model_context_window_exceeded",
            StopReason::Length,
            "max_tokens",
        ),
        ("tool_use", StopReason::ToolCalls, "tool_use"),
        ("refusal", StopReason::ContentFilter, "refusal"),
        ("something_new", StopReason::End, "end_turn"),
    ] {
        let events = CODEC.read_response(&answer(name)).expect("an answer");
        assert_eq!(
            events.last(),
            Some(&Event::Finish {
                reason,
                stop_sequence: None,
                detail: None,
                usage: None
            })
        );
        let body = CODEC.write_response(&request("m"), &events);
        assert_eq!(body["stop_reason"], back);
        let streamed = write_stream(&events);
        assert_eq!(streamed[streamed.len() - 2]["delta"]["stop_reason"], back);
    }
    let failed = CODEC.read_response(&answer("schema_enforcement_failed"));
    assert_eq!(failed.unwrap_err().code, "schema_enforcement_failed");
    let streamed = read_stream(vec![
        json!({"type": "message_delta", "delta": {"stop_reason": "schema_enforcement_failed"}}),
        json!({"type": "message_stop"}),
    ]);
    assert!(matches!(streamed.last(), Some(Event::Error(_))));
}

#[test]
fn interleaved_calls_are_written_one_after_another() {
    let events = [
        start(),
        call_start(0, "a", None),
        call_start(1, "b", None),
        arguments(1, "{\"b\":"),
        arguments(0, "{\"a\":"),
        arguments(0, "1}"),
        arguments(1, "2}"),
        call_start(2, "c", None),
        Event::Text("Done".into()),
        Event::Finish {
            reason: StopReason::End,
            stop_sequence: None,
            detail: None,
            usage: None,
        },
    ];
    let whole = CODEC.write_response(&request("m"), &events);
    assert_eq!(whole["content"][0]["input"], json!({"a": 1}));
    assert_eq!(whole["content"][1]["input"], json!({"b": 2}));
    assert_eq!(whole["stop_reason"], "tool_use");
    let read_back = joined(read_stream(write_stream(&events)));
    assert_eq!(
        read_back,
        [
            start(),
            call_start(0, "a", None),
            arguments(0, "{\"a\":1}"),
            call_start(1, "b", None),
            arguments(1, "{\"b\":2}"),
            call_start(2, "c", None),
            arguments(2, "{}"),
            Event::Text("Done".into()),
            Event::Finish {
                reason: StopReason::ToolCalls,
                stop_sequence: None,
                detail: None,
                usage: Some(Usage::default()),
            },
        ]
    );
}

#[test]
fn a_stream_without_a_start_still_begins_properly() {
    let events = write_stream(&[Event::Text("Hi".into())]);
    assert_eq!(events[0]["type"], "message_start");
    assert_eq!(events[0]["message"]["model"], "asked");
    let events = read_stream(vec![json!({"type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "Hi"}})]);
    assert!(matches!(events[0], Event::Start { .. }));
    assert_eq!(events[1], Event::Text("Hi".into()));
}

#[test]
fn an_error_ends_the_answer() {
    let events = [
        start(),
        Event::Text("He".into()),
        Event::Error(Error::new(529, "overloaded", "Overloaded")),
        Event::Text("no".into()),
    ];
    let expected = json!({"type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"}});
    assert_eq!(CODEC.write_response(&request("m"), &events), expected);
    let streamed = write_stream(&events);
    assert_eq!(streamed.last(), Some(&expected));
    assert_eq!(streamed.len(), 4);
}

#[test]
fn reads_and_writes_error_bodies() {
    for (status, kind, code) in [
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
    ] {
        let body = json!({"type": "error", "error": {"type": kind, "message": "Why"}});
        let error = CODEC.read_error(status, body.to_string().as_bytes());
        assert_eq!(error, Error::new(status, code, "Why"));
        assert_eq!(CODEC.write_error(&error), body);
    }
    for (status, kind) in [
        (408, "timeout_error"),
        (422, "invalid_request_error"),
        (502, "api_error"),
        (503, "overloaded_error"),
    ] {
        let body = CODEC.write_error(&Error::new(status, "x", "Why"));
        assert_eq!(body["error"]["type"], kind);
    }
    let limit = br#"{"type":"error","error":{"type":"rate_limit_error","message":"Spent","details":{"error_code":"enforced_spend_limit_reached"}}}"#;
    assert_eq!(
        CODEC.read_error(429, limit).code,
        "enforced_spend_limit_reached"
    );
    for (body, message) in [
        (&br#"{"error":"Plain"}"#[..], "Plain"),
        (br#"{"message":"Top"}"#, "Top"),
        (b"Bad gateway", "Bad gateway"),
        (
            b"<html>",
            "The provider failed with status 502 and gave no reason.",
        ),
        (
            b"",
            "The provider failed with status 502 and gave no reason.",
        ),
    ] {
        let error = CODEC.read_error(502, body);
        assert_eq!((error.status, error.message.as_str()), (502, message));
    }
    let hidden = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}});
    assert_eq!(CODEC.read_response(&hidden).unwrap_err().status, 529);
    assert_eq!(CODEC.read_response(&json!({})).unwrap_err().status, 502);
}
