use provider_soup::config::Format;
use provider_soup::error::Error;
use provider_soup::format::anthropic::AnthropicMessages;
use provider_soup::format::gemini::Gemini;
use provider_soup::format::openai_chat::OpenaiChat;
use provider_soup::format::openai_responses::OpenaiResponses;
use provider_soup::format::{Codec, Sse};
use provider_soup::ir::{
    Event, Message, OutputSchema, Part, Request, Role, Signature, StopReason, Tool, ToolChoice,
    Usage,
};
use serde_json::{Value, json};

const STAND_IN: &str = "skip_thought_signature_validator";

fn own(data: &str) -> Signature {
    Signature {
        origin: Format::Gemini,
        data: data.into(),
    }
}

fn foreign(data: &str) -> Signature {
    Signature {
        origin: Format::AnthropicMessages,
        data: data.into(),
    }
}

fn text(text: &str) -> Part {
    Part::Text(text.into())
}

fn signed(signature: &str) -> Part {
    Part::Reasoning {
        text: String::new(),
        signature: Some(own(signature)),
    }
}

fn call(id: &str, name: &str, arguments: &str, signature: Option<&str>) -> Part {
    Part::ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: arguments.into(),
        signature: signature.map(own),
    }
}

fn result(id: &str, content: Vec<Part>) -> Part {
    Part::ToolResult {
        id: id.into(),
        content,
        is_error: false,
    }
}

fn user(parts: Vec<Part>) -> Message {
    Message {
        role: Role::User,
        parts,
    }
}

fn model(parts: Vec<Part>) -> Message {
    Message {
        role: Role::Assistant,
        parts,
    }
}

fn request(messages: Vec<Message>) -> Request {
    Request {
        model: "gemini-helium".into(),
        messages,
        ..Request::default()
    }
}

fn hello() -> Request {
    request(vec![user(vec![text("Hello")])])
}

fn tool(name: &str, parameters: Value) -> Tool {
    Tool {
        name: name.into(),
        description: Some("Does it.".into()),
        parameters,
        strict: None,
    }
}

fn write(request: &Request) -> Value {
    Gemini.write_request(request).unwrap()
}

fn read(body: Value) -> Request {
    Gemini.read_request(&body).unwrap()
}

fn refused(body: Value) -> String {
    let error = Gemini.read_request(&body).unwrap_err();
    assert_eq!(error.status, 400);
    error.message
}

fn sse(data: &Value) -> Sse {
    Sse {
        event: None,
        data: data.to_string(),
    }
}

fn read_stream(chunks: &[Value]) -> Vec<Event> {
    let mut reader = Gemini.stream_reader();
    let mut events: Vec<Event> = chunks.iter().flat_map(|c| reader.read(&sse(c))).collect();
    events.extend(reader.end());
    events
}

fn write_stream(events: &[Event]) -> Vec<Value> {
    let mut writer = Gemini.stream_writer(&hello());
    events
        .iter()
        .flat_map(|event| writer.write(event))
        .map(|sse| {
            assert_eq!(sse.event, None);
            serde_json::from_str(&sse.data).unwrap()
        })
        .collect()
}

fn answer(parts: Value, reason: &str) -> Value {
    json!({
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": reason,
            "index": 0,
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
        "modelVersion": "gemini-helium",
        "responseId": "resp1",
    })
}

fn chunk(parts: Value) -> Value {
    json!({
        "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}],
        "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 10},
        "modelVersion": "gemini-helium",
        "responseId": "resp1",
    })
}

fn start() -> Event {
    Event::Start {
        id: "resp1".into(),
        model: "gemini-helium".into(),
    }
}

fn finish(reason: StopReason) -> Event {
    Event::Finish {
        reason,
        stop_sequence: None,
        detail: None,
        usage: Some(Usage {
            input: 10,
            output: 5,
            ..Usage::default()
        }),
    }
}

fn call_start(index: usize, id: &str, name: &str, signature: Option<&str>) -> Event {
    Event::ToolCallStart {
        index,
        id: id.into(),
        name: name.into(),
        signature: signature.map(own),
    }
}

fn arguments(index: usize, delta: &str) -> Event {
    Event::ToolCallArguments {
        index,
        delta: delta.into(),
    }
}

fn parts_of(events: &[Event]) -> Vec<Part> {
    let mut parts: Vec<Part> = Vec::new();
    for event in events {
        match event {
            Event::Text(more) => match parts.last_mut() {
                Some(Part::Text(text)) => text.push_str(more),
                _ => parts.push(text(more)),
            },
            Event::Reasoning(more) => match parts.last_mut() {
                Some(Part::Reasoning {
                    text,
                    signature: None,
                }) => text.push_str(more),
                _ => parts.push(Part::Reasoning {
                    text: more.clone(),
                    signature: None,
                }),
            },
            Event::ReasoningSignature(more) => match parts.last_mut() {
                Some(Part::Reasoning {
                    signature: signature @ None,
                    ..
                }) => *signature = Some(more.clone()),
                _ => parts.push(signed(&more.data)),
            },
            Event::ToolCallStart {
                id,
                name,
                signature,
                ..
            } => parts.push(call(
                id,
                name,
                "",
                signature.as_ref().map(|s| s.data.as_str()),
            )),
            Event::ToolCallArguments { delta, .. } => {
                if let Some(Part::ToolCall { arguments, .. }) = parts.last_mut() {
                    arguments.push_str(delta);
                }
            }
            _ => {}
        }
    }
    parts
}

fn schema_for(schema: Value) -> Value {
    let mut request = hello();
    request.tools = vec![tool("f", schema)];
    write(&request)["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"].clone()
}

#[test]
fn the_model_goes_in_the_path_escaped() {
    let mut request = hello();
    assert_eq!(
        Gemini.path(&request),
        "/models/gemini-helium:generateContent"
    );
    request.stream = true;
    request.model = "models/gemini-helium".into();
    assert_eq!(
        Gemini.path(&request),
        "/models/gemini-helium:streamGenerateContent?alt=sse"
    );
    request.stream = false;
    request.model = "../a b?key=x#é:g".into();
    assert_eq!(
        Gemini.path(&request),
        "/models/..%2Fa%20b%3Fkey%3Dx%23%C3%A9%3Ag:generateContent"
    );
    request.model = "tunedModels/mine/x".into();
    assert_eq!(
        Gemini.path(&request),
        "/tunedModels/mine%2Fx:generateContent"
    );
}

#[test]
fn writes_a_whole_request() {
    let mut request = request(vec![
        user(vec![
            text("Look"),
            Part::Media {
                mime: "image/png".into(),
                data: "AAAA".into(),
                name: Some("a.png".into()),
                detail: Some("low".into()),
            },
            Part::MediaUrl {
                mime: None,
                url: "https://example.com/a.PDF?x=1".into(),
                name: None,
                detail: None,
            },
            Part::MediaUrl {
                mime: None,
                url: "data:image/jpeg;base64,BBBB".into(),
                name: None,
                detail: Some("auto".into()),
            },
        ]),
        model(vec![
            Part::Reasoning {
                text: "Hmm".into(),
                signature: Some(own("c2ln")),
            },
            call("a", "look_up", r#"{"q":"x"}"#, Some("Y2FsbA==")),
            call("b", "look_up", "", None),
        ]),
        user(vec![result("a", vec![text(r#"{"found":1}"#)])]),
        user(vec![result("b", vec![text("nothing")])]),
    ]);
    request.system = vec!["Be kind.".into(), "Be brief.".into()];
    request.tools = vec![tool(
        "look_up",
        json!({"type": "object", "properties": {"q": {"type": "string"}}}),
    )];
    request.tool_choice = Some(ToolChoice::Named("look_up".into()));
    request.max_output_tokens = Some(100);
    request.temperature = Some(0.5);
    request.top_p = Some(0.9);
    request.stop = vec!["END".into()];
    request.reasoning_effort = Some("high".into());
    request.output_schema = Some(OutputSchema {
        name: "x".into(),
        schema: Some(json!({"type": "array", "items": {"type": "string"}})),
        strict: true,
    });
    assert_eq!(
        write(&request),
        json!({
            "systemInstruction": {"parts": [{"text": "Be kind."}, {"text": "Be brief."}]},
            "contents": [
                {"role": "user", "parts": [
                    {"text": "Look"},
                    {
                        "inlineData": {"mimeType": "image/png", "data": "AAAA", "displayName": "a.png"},
                        "mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"},
                    },
                    {"fileData": {"fileUri": "https://example.com/a.PDF?x=1", "mimeType": "application/pdf"}},
                    {"inlineData": {"mimeType": "image/jpeg", "data": "BBBB"}},
                ]},
                {"role": "model", "parts": [
                    {"text": "Hmm", "thought": true, "thoughtSignature": "c2ln"},
                    {"functionCall": {"id": "a", "name": "look_up", "args": {"q": "x"}}, "thoughtSignature": "Y2FsbA=="},
                    {"functionCall": {"id": "b", "name": "look_up", "args": {}}},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"id": "a", "name": "look_up", "response": {"found": 1}}},
                    {"functionResponse": {"id": "b", "name": "look_up", "response": {"output": "nothing"}}},
                ]},
            ],
            "tools": [{"functionDeclarations": [{
                "name": "look_up",
                "description": "Does it.",
                "parametersJsonSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
            }]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["look_up"]}},
            "generationConfig": {
                "maxOutputTokens": 100,
                "temperature": 0.5,
                "topP": 0.9,
                "stopSequences": ["END"],
                "responseFormat": {"text": {
                    "mimeType": "APPLICATION_JSON",
                    "schema": {"type": "array", "items": {"type": "string"}},
                }},
                "thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": true},
            },
        })
    );
}

#[test]
fn reads_a_whole_request() {
    let request = read(json!({
        "systemInstruction": {"parts": {"text": "Be kind."}},
        "contents": [
            {"parts": [
                {"text": "Look"},
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                {
                    "file_data": {"mime_type": "video/mp4", "file_uri": "https://example.com/v", "display_name": "v"},
                    "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"},
                },
            ]},
            {"role": "model", "parts": [
                {"text": "Hmm", "thought": true},
                {"text": "", "thought": true, "thoughtSignature": "c2ln"},
                {"text": "I will look.", "thoughtSignature": "dGV4dA=="},
                {"functionCall": {"id": "a", "name": "look_up", "args": {"q": "x"}}, "thought_signature": "Y2FsbA=="},
            ]},
            {"role": "function", "parts": [
                {"functionResponse": {"id": "a", "name": "look_up", "response": {"error": "down"}}},
            ]},
        ],
        "tools": [{"functionDeclarations": [
            {"name": "look_up", "description": "Finds.", "parameters": {
                "type": "OBJECT",
                "properties": {
                    "n": {"type": "INTEGER", "nullable": true},
                    "q": {"type": "STRING", "minLength": "2", "enum": ["ab"], "format": "enum"},
                },
                "propertyOrdering": ["q", "n"],
                "required": ["q"],
            }},
            {"name": "other", "parametersJsonSchema": {"type": "object"}},
            {"name": "third"},
        ]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["look_up", "other"]}},
        "generationConfig": {
            "maxOutputTokens": "100",
            "temperature": 1,
            "topP": 0.5,
            "logprobs": 2,
            "stopSequences": ["END"],
            "responseMimeType": "application/json",
            "responseSchema": {"type": "ARRAY", "items": {"type": "STRING"}},
            "thinkingConfig": {"thinkingLevel": "LOW"},
            "candidateCount": 1,
        },
        "safetySettings": [],
    }));
    assert_eq!(request.system, ["Be kind."]);
    assert_eq!(
        request.messages,
        [
            user(vec![
                text("Look"),
                Part::Media {
                    mime: "image/png".into(),
                    data: "AAAA".into(),
                    name: None,
                    detail: None,
                },
                Part::MediaUrl {
                    mime: Some("video/mp4".into()),
                    url: "https://example.com/v".into(),
                    name: Some("v".into()),
                    detail: Some("high".into()),
                },
            ]),
            model(vec![
                Part::Reasoning {
                    text: "Hmm".into(),
                    signature: Some(own("c2ln"))
                },
                text("I will look."),
                signed("dGV4dA=="),
                call("a", "look_up", r#"{"q":"x"}"#, Some("Y2FsbA==")),
            ]),
            user(vec![Part::ToolResult {
                id: "a".into(),
                content: vec![text("down")],
                is_error: true,
            }]),
        ]
    );
    let names: Vec<&str> = request.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["look_up", "other"]);
    assert_eq!(
        request.tools[0].parameters.to_string(),
        json!({
            "type": "object",
            "properties": {
                "q": {"type": "string", "minLength": 2, "enum": ["ab"]},
                "n": {"type": ["integer", "null"]},
            },
            "required": ["q"],
        })
        .to_string()
    );
    assert_eq!(request.tool_choice, Some(ToolChoice::Required));
    assert_eq!(request.max_output_tokens, Some(100));
    assert_eq!(request.temperature, Some(1.0));
    assert_eq!(request.top_p, Some(0.5));
    assert_eq!(request.stop, ["END"]);
    assert_eq!(request.reasoning_effort.as_deref(), Some("low"));
    assert_eq!(
        request.output_schema.unwrap().schema,
        Some(json!({"type": "array", "items": {"type": "string"}}))
    );
    assert_eq!(request.extra["generationConfig"], json!({"logprobs": 2}));
    assert_eq!(request.extra["safetySettings"], json!([]));
}

#[test]
fn files_in_url_safe_base64_become_standard() {
    let read_back = |data: &str| {
        let blob = json!({"inlineData": {"mimeType": "image/png", "data": data}});
        let request = read(json!({"contents": [
            {"role": "user", "parts": [blob]},
            {"role": "model", "parts": [{"functionCall": {"id": "a", "name": "f"}}]},
            {"role": "user", "parts": [
                {"functionResponse": {"id": "a", "name": "f", "parts": [blob]}},
            ]},
        ]}));
        let Part::Media { data: sent, .. } = &request.messages[0].parts[0] else {
            panic!()
        };
        let Part::ToolResult { content, .. } = &request.messages[2].parts[0] else {
            panic!()
        };
        assert_eq!(content[0], request.messages[0].parts[0]);
        let events = Gemini
            .read_response(&answer(json!([blob]), "STOP"))
            .unwrap();
        assert!(events.contains(&Event::Media {
            mime: "image/png".into(),
            data: sent.clone(),
        }));
        sent.clone()
    };
    assert_eq!(read_back("-_-_"), "+/+/");
    assert_eq!(read_back("+/+/"), "+/+/");
    assert_eq!(read_back("-_8="), "+/8=");
    assert_eq!(read_back("-_8"), "+/8=");
    assert_eq!(read_back("_w"), "/w==");
    assert_eq!(read_back("AAAA\r\nBBB=\n"), "AAAABBB=");
    for data in ["A", "AA*A", "AAAA=A"] {
        let blob = json!({"inlineData": {"mimeType": "image/png", "data": data}});
        assert!(
            refused(json!({"contents": [{"parts": [blob]}]}))
                .contains("contents[0].parts[0].inlineData.data")
        );
        assert!(
            Gemini
                .read_response(&answer(json!([blob]), "STOP"))
                .is_err()
        );
    }
}

#[test]
fn streamed_history_becomes_one_message_again() {
    let piece = |part: Value| json!({"role": "model", "parts": [part]});
    let request = read(json!({"contents": [
        {"role": "user", "parts": [{"text": "Hi"}, {"text": "Go"}]},
        {"role": "user", "parts": [{"text": "Now"}]},
        piece(json!({"text": "Let me", "thought": true})),
        piece(json!({"text": " see\n", "thought": true})),
        piece(json!({"text": "", "thought": true, "thoughtSignature": "dGhpbms="})),
        piece(json!({"text": "Hello"})),
        piece(json!({"text": " "})),
        piece(json!({"text": ""})),
        {"role": "model", "parts": []},
        {"role": "model"},
        piece(json!({"text": "world"})),
        piece(json!({"text": "\n\n"})),
        piece(json!({"text": "- item"})),
        piece(json!({"text": "", "thoughtSignature": "dGV4dA=="})),
        piece(json!({"functionCall": {"name": "f"}, "thoughtSignature": "Y2FsbA=="})),
        piece(json!({"functionCall": {"name": "g"}})),
        piece(json!({"text": ""})),
        {"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {"output": "1"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "g", "response": {"output": "2"}}}]},
        piece(json!({"text": ""})),
        {"role": "user", "parts": [{"text": "And?"}]},
    ]}));
    assert_eq!(
        request.messages,
        [
            user(vec![text("Hi"), text("Go"), text("Now")]),
            model(vec![
                Part::Reasoning {
                    text: "Let me see\n".into(),
                    signature: Some(own("dGhpbms=")),
                },
                text("Hello world\n\n- item"),
                signed("dGV4dA=="),
                call("call_0", "f", "{}", Some("Y2FsbA==")),
                call("call_1", "g", "{}", None),
            ]),
            user(vec![
                result("call_0", vec![text("1")]),
                result("call_1", vec![text("2")]),
                text("And?"),
            ]),
        ]
    );
}

#[test]
fn a_signature_stays_with_its_own_text() {
    let request = read(json!({"contents": [
        {"role": "model", "parts": [{"text": "A"}]},
        {"role": "model", "parts": [{"text": "B", "thoughtSignature": "Yg=="}]},
        {"role": "model", "parts": [{"text": "C"}, {"text": "D"}]},
    ]}));
    assert_eq!(
        request.messages,
        [model(vec![
            text("A"),
            text("B"),
            signed("Yg=="),
            text("CD")
        ])]
    );
}

#[test]
fn a_failed_function_response_is_a_failed_tool_result() {
    let read_back = |response: Value| {
        let mut request = read(json!({"contents": [
            {"role": "user", "parts": [{"text": "Go"}]},
            {"role": "model", "parts": [{"functionCall": {"id": "a", "name": "f"}}]},
            {"role": "user", "parts": [
                {"functionResponse": {"id": "a", "name": "f", "response": response}},
            ]},
        ]}));
        request.model = "m".into();
        request.max_output_tokens = Some(10);
        let sent = AnthropicMessages.write_request(&request).unwrap();
        let told = sent["messages"][2]["content"][0]["is_error"] == json!(true);
        let Part::ToolResult {
            content, is_error, ..
        } = &request.messages[2].parts[0]
        else {
            panic!()
        };
        assert_eq!(told, *is_error);
        let [Part::Text(text)] = content.as_slice() else {
            panic!()
        };
        (text.clone(), *is_error)
    };
    let failed = |text: &str| (text.to_string(), true);
    assert_eq!(read_back(json!({"error": "down"})), failed("down"));
    assert_eq!(read_back(json!({"error": ""})), failed(""));
    assert_eq!(
        read_back(json!({"error": {"isError": true}})),
        failed(r#"{"isError":true}"#)
    );
    let both = json!({"error": "down", "code": 7});
    assert_eq!(read_back(both.clone()), failed(&both.to_string()));
    for fine in [
        json!({"error": null}),
        json!({"error": null, "result": 1}),
        json!({"error": "", "stdout": "ok"}),
        json!({"error": false, "result": 1}),
        json!({"result": "error"}),
    ] {
        assert_eq!(read_back(fine.clone()), (fine.to_string(), false));
    }
}

#[test]
fn reads_every_way_to_ask_for_json() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    for config in [
        json!({"responseMimeType": "application/json", "responseJsonSchema": schema}),
        json!({"response_mime_type": "application/json", "response_json_schema": schema}),
        json!({"responseMimeType": "application/json", "_responseJsonSchema": schema}),
        json!({"responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}}),
    ] {
        let request =
            read(json!({"contents": [{"parts": [{"text": "x"}]}], "generationConfig": config}));
        assert_eq!(request.output_schema.unwrap().schema, Some(schema.clone()));
    }
    let request = read(json!({
        "contents": [{"parts": [{"text": "x"}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }));
    assert_eq!(request.output_schema.as_ref().unwrap().schema, None);
    let mut again = hello();
    again.output_schema = request.output_schema;
    assert_eq!(
        write(&again)["generationConfig"],
        json!({"responseFormat": {"text": {"mimeType": "APPLICATION_JSON"}}})
    );
}

#[test]
fn refuses_what_only_gemini_can_do_and_names_the_field() {
    let with = |name: &str, value: Value| {
        let mut body = json!({"contents": [{"parts": [{"text": "x"}]}]});
        body[name] = value;
        refused(body)
    };
    assert!(with("tools", json!([{"googleSearch": {}}])).contains("tools[0].googleSearch"));
    assert!(with("cachedContent", json!("cachedContents/x")).contains("cachedContent"));
    assert!(with("generationConfig", json!({"candidateCount": 2})).contains("candidateCount"));
    assert!(
        with(
            "generationConfig",
            json!({"responseModalities": ["TEXT", "IMAGE"]})
        )
        .contains("responseModalities")
    );
    assert!(
        with(
            "generationConfig",
            json!({"responseMimeType": "text/x.enum"})
        )
        .contains("text/x.enum")
    );
    assert!(refused(json!({})).contains("contents"));
    assert!(refused(json!([])).contains("object"));
    let part = |part: Value| refused(json!({"contents": [{"role": "user", "parts": [part]}]}));
    assert!(part(json!({"executableCode": {}})).contains("contents[0].parts[0].executableCode"));
    assert!(part(json!({"text": 1})).contains("contents[0].parts[0].text"));
    assert!(part(json!({"functionResponse": {"name": "f"}})).contains("functionResponse"));
    assert!(refused(json!({"contents": [{"role": "robot"}]})).contains("contents[0].role"));
}

#[test]
fn a_request_survives_a_round_trip() {
    let body = json!({
        "systemInstruction": {"parts": [{"text": "Be kind."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Go"}]},
            {"role": "model", "parts": [
                {"text": "Plan", "thought": true, "thoughtSignature": "c2lnMQ=="},
                {"text": "Going"},
                {"text": "", "thoughtSignature": "c2lnMg=="},
                {"functionCall": {"id": "a", "name": "f", "args": {"n": 1}}, "thoughtSignature": "c2lnMw=="},
                {"functionCall": {"id": "b", "name": "f", "args": {"n": 2}}},
            ]},
            {"role": "user", "parts": [
                {"functionResponse": {"id": "b", "name": "f", "response": {"output": "two"}}},
                {"functionResponse": {"id": "a", "name": "f", "response": {"one": [1, null]}, "parts": [
                    {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                ]}},
            ]},
        ],
        "tools": [{"functionDeclarations": [{
            "name": "f",
            "description": "Does it.",
            "parametersJsonSchema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        }]}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"maxOutputTokens": 9},
    });
    let mut request = read(body.clone());
    request.model = "gemini-helium".into();
    assert_eq!(write(&request), body);
}

#[test]
fn calls_without_ids_get_the_same_ids_every_turn() {
    let mut contents = vec![
        json!({"role": "user", "parts": [{"text": "Go"}]}),
        json!({"role": "model", "parts": [
            {"functionCall": {"name": "f", "args": {"n": 1}}},
            {"functionCall": {"name": "g"}},
            {"functionCall": {"name": "f", "args": {"n": 2}}},
        ]}),
        json!({"role": "user", "parts": [
            {"functionResponse": {"name": "g", "response": {"output": "g"}}},
            {"functionResponse": {"name": "f", "response": {"output": "first"}}},
            {"functionResponse": {"name": "f", "response": {"output": "second"}}},
        ]}),
    ];
    let first = read(json!({"contents": contents}));
    let Part::ToolCall { id: one, .. } = &first.messages[1].parts[0] else {
        panic!()
    };
    let Part::ToolCall { id: g, .. } = &first.messages[1].parts[1] else {
        panic!()
    };
    let Part::ToolCall { id: two, .. } = &first.messages[1].parts[2] else {
        panic!()
    };
    assert!(one != two && one != g);
    assert_eq!(
        first.messages[2].parts,
        [
            result(g, vec![text("g")]),
            result(one, vec![text("first")]),
            result(two, vec![text("second")]),
        ]
    );
    contents.push(json!({"role": "model", "parts": [{"functionCall": {"name": "f"}}]}));
    let next = read(json!({"contents": contents}));
    assert_eq!(next.messages[..3], first.messages[..]);
    let Part::ToolCall { id, .. } = &next.messages[3].parts[0] else {
        panic!()
    };
    assert!(id != one && id != two);
}

#[test]
fn a_call_from_another_model_gets_googles_stand_in_signature() {
    let mut request = request(vec![
        user(vec![text("Go")]),
        model(vec![call("a", "f", "{}", None), call("b", "f", "{}", None)]),
    ]);
    let parts = |request: &Request| write(request)["contents"][1]["parts"].clone();
    assert_eq!(
        parts(&request)[0]["thoughtSignature"],
        "skip_thought_signature_validator"
    );
    assert_eq!(parts(&request)[1].get("thoughtSignature"), None);
    request.model = "gemini-2.5-flash-lite".into();
    assert_eq!(parts(&request)[0].get("thoughtSignature"), None);
}

#[test]
fn tool_results_keep_failures_files_and_reference_keys() {
    let failed = Part::ToolResult {
        id: "a".into(),
        content: vec![text("down")],
        is_error: true,
    };
    let messages = |part: Part| {
        request(vec![
            user(vec![text("Go")]),
            model(vec![call("a", "f", "{}", None)]),
            user(vec![part]),
        ])
    };
    let answer =
        |part: Part| write(&messages(part))["contents"][2]["parts"][0]["functionResponse"].clone();
    assert_eq!(answer(failed)["response"], json!({"error": "down"}));
    assert_eq!(answer(result("a", vec![]))["response"], json!({}));
    assert_eq!(
        answer(result("a", vec![text("[1]"), text("b")]))["response"],
        json!({"output": "[1]\nb"})
    );
    let reference = r##"{"schema":{"$ref":"#/x"}}"##;
    assert_eq!(
        answer(result("a", vec![text(reference)]))["response"],
        json!({"output": reference})
    );
    let file = answer(result(
        "a",
        vec![Part::MediaUrl {
            mime: Some("image/png".into()),
            url: "https://example.com/a".into(),
            name: None,
            detail: None,
        }],
    ));
    assert_eq!(
        file["parts"],
        json!([{"fileData": {"fileUri": "https://example.com/a", "mimeType": "image/png"}}])
    );
    let lost = messages(result("z", vec![]));
    assert_eq!(Gemini.write_request(&lost).unwrap_err().status, 400);
}

#[test]
fn bad_requests_are_refused_before_sending() {
    let broken = request(vec![model(vec![call("a", "f", "{\"x\":", None)])]);
    assert_eq!(Gemini.write_request(&broken).unwrap_err().status, 400);
    assert_eq!(
        Gemini.write_request(&request(vec![])).unwrap_err().status,
        400
    );
    let mut odd = hello();
    odd.reasoning_effort = Some("huge".into());
    assert_eq!(Gemini.write_request(&odd).unwrap_err().status, 400);
}

#[test]
fn tool_choice_uses_every_mode() {
    let mut request = hello();
    request.tool_choice = Some(ToolChoice::Required);
    assert_eq!(write(&request).get("toolConfig"), None);
    request.tools = vec![tool("f", json!({"type": "object", "properties": {}}))];
    assert_eq!(
        write(&request)["tools"],
        json!([{"functionDeclarations": [{"name": "f", "description": "Does it."}]}])
    );
    for (choice, mode) in [
        (Some(ToolChoice::Auto), json!("AUTO")),
        (Some(ToolChoice::None), json!("NONE")),
        (Some(ToolChoice::Required), json!("ANY")),
        (None, Value::Null),
    ] {
        request.tool_choice = choice;
        assert_eq!(
            write(&request)["toolConfig"]["functionCallingConfig"]["mode"],
            mode
        );
    }
    request.tools[0].strict = Some(true);
    assert_eq!(
        write(&request)["toolConfig"]["functionCallingConfig"]["mode"],
        "VALIDATED"
    );
    request.parallel_tool_calls = Some(false);
    assert!(
        write(&request)["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap()
            .contains("one function")
    );
    request.tool_choice = Some(ToolChoice::None);
    assert_eq!(write(&request).get("systemInstruction"), None);

    let read_choice = |config: Value| {
        read(json!({
            "contents": [{"parts": [{"text": "x"}]}],
            "tools": [{"functionDeclarations": [{"name": "f"}, {"name": "g"}]}],
            "toolConfig": {"functionCallingConfig": config},
        }))
    };
    let named = read_choice(json!({"mode": "ANY", "allowedFunctionNames": ["g"]}));
    assert_eq!(named.tool_choice, Some(ToolChoice::Named("g".into())));
    assert_eq!(named.tools.len(), 2);
    let validated = read_choice(json!({"mode": "VALIDATED", "allowedFunctionNames": ["g"]}));
    assert_eq!(validated.tool_choice, Some(ToolChoice::Auto));
    assert_eq!(validated.tools.len(), 1);
}

#[test]
fn effort_becomes_the_nearest_level_or_budget_the_model_has() {
    let thinking = |model: &str, effort: &str| {
        let mut request = hello();
        request.model = model.into();
        request.reasoning_effort = Some(effort.into());
        write(&request)["generationConfig"]["thinkingConfig"].clone()
    };
    for (model, effort, level) in [
        ("gemini-helium", "minimal", "MINIMAL"),
        ("gemini-helium", "max", "XHIGH"),
        ("gemini-4-carbon", "minimal", "LOW"),
        ("gemini-4-carbon", "xhigh", "HIGH"),
        ("gemini-4-neon", "xhigh", "XHIGH"),
        ("gemini-3.8-flash", "minimal", "LOW"),
        ("gemini-3.5-flash-lite", "medium", "MEDIUM"),
    ] {
        assert_eq!(
            thinking(model, effort),
            json!({"thinkingLevel": level, "includeThoughts": true}),
            "{model} {effort}"
        );
    }
    assert_eq!(
        thinking("gemini-4-carbon", "none"),
        json!({"thinkingLevel": "LOW"})
    );
    assert_eq!(
        thinking("gemini-2.5-flash-lite", "none"),
        json!({"thinkingBudget": 0})
    );
    assert_eq!(
        thinking("gemini-2.5-flash-lite", "medium"),
        json!({"thinkingBudget": 8192, "includeThoughts": true})
    );

    let effort = |budget: i64| {
        read(json!({
            "contents": [{"parts": [{"text": "x"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingBudget": budget}},
        }))
        .reasoning_effort
    };
    assert_eq!(effort(-1), None);
    assert_eq!(effort(0).as_deref(), Some("none"));
    assert_eq!(effort(1024).as_deref(), Some("low"));
    assert_eq!(effort(24576).as_deref(), Some("high"));
}

#[test]
fn supported_schemas_are_sent_unchanged() {
    let schema = json!({
        "type": "object",
        "properties": {
            "const": {"type": "string", "description": "A property may have any name."},
            "tree": {"$ref": "#/$defs/node"},
            "either": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Either"},
            "pair": {"type": "array", "prefixItems": [{"type": "integer", "minimum": 1}], "maxItems": 2},
        },
        "required": ["const"],
        "additionalProperties": false,
        "$defs": {"node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/node"}}}},
    });
    assert_eq!(schema_for(schema.clone()), schema);
}

#[test]
fn schemas_are_rewritten_with_the_same_meaning() {
    for (given, expected) in [
        (
            json!({"const": "a"}),
            json!({"enum": ["a"], "type": "string"}),
        ),
        (
            json!({"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10}),
            json!({"type": "integer", "minimum": 1, "maximum": 9}),
        ),
        (
            json!({"type": ["string", "null"], "enum": ["a", null], "description": "D"}),
            json!({"description": "D", "anyOf": [{"type": "string", "enum": ["a"]}, {"type": "null"}]}),
        ),
        (
            json!({"type": "string", "nullable": true}),
            json!({"type": ["string", "null"]}),
        ),
        (
            json!({"type": "array", "items": [{"type": "string"}], "additionalItems": false}),
            json!({"type": "array", "prefixItems": [{"type": "string"}], "maxItems": 1}),
        ),
        (
            json!({"allOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                {"properties": {"b": {"type": "string"}}, "required": ["b"]},
            ]}),
            json!({
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "required": ["a", "b"],
            }),
        ),
        (
            json!({
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
            }),
            json!({"anyOf": [
                {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a"]},
                {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b"]},
            ]}),
        ),
        (
            json!({
                "type": "object",
                "properties": {"x": {"allOf": [{"$ref": "#/definitions/X"}], "description": "An X"}},
                "definitions": {"X": {"type": "string"}},
            }),
            json!({
                "type": "object",
                "properties": {"x": {"description": "An X", "anyOf": [{"$ref": "#/$defs/X"}]}},
                "$defs": {"X": {"type": "string"}},
            }),
        ),
    ] {
        assert_eq!(schema_for(given.clone()), expected, "{given}");
    }
}

#[test]
fn rules_gemini_ignores_are_told_to_the_model() {
    assert_eq!(
        schema_for(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "string",
            "description": "A code.",
            "minLength": 3,
            "pattern": "^a",
            "default": "abc",
        })),
        json!({
            "type": "string",
            "description": "A code.\nDefault: \"abc\".\nMust also match this JSON Schema: {\"minLength\":3,\"pattern\":\"^a\"}",
        })
    );
    let conflict = schema_for(json!({"type": "string", "allOf": [{"type": "integer"}]}));
    assert!(
        conflict["description"]
            .as_str()
            .unwrap()
            .contains(r#"{"allOf":[{"type":"integer"}]}"#)
    );
    let only_true = schema_for(json!({"const": true}));
    assert_eq!(only_true["type"], "boolean");
    assert!(
        only_true["description"]
            .as_str()
            .unwrap()
            .contains("[true]")
    );
}

#[test]
fn a_recursive_schema_ends() {
    let converted = schema_for(json!({
        "type": "object",
        "anyOf": [{"$ref": "#/$defs/node"}],
        "$defs": {"node": {"type": "object", "properties": {
            "next": {"type": "object", "anyOf": [{"$ref": "#/$defs/node"}]},
            "same": {"$ref": "#/$defs/loop", "type": "object"},
        }}, "loop": {"$ref": "#/$defs/loop", "type": "object"}},
    }));
    assert!(converted.to_string().len() < 20_000);
}

#[test]
fn reads_a_whole_answer() {
    let mut body = answer(
        json!([
            {"text": "Plan", "thought": true},
            {"text": "Hi", "thoughtSignature": "c2ln"},
        ]),
        "STOP",
    );
    body["usageMetadata"] = json!({
        "promptTokenCount": 100,
        "cachedContentTokenCount": 60,
        "toolUsePromptTokenCount": 7,
        "candidatesTokenCount": 20,
        "thoughtsTokenCount": 30,
        "totalTokenCount": 157,
    });
    let events = Gemini.read_response(&body).unwrap();
    assert_eq!(
        events,
        [
            start(),
            Event::Reasoning("Plan".into()),
            Event::Text("Hi".into()),
            Event::ReasoningSignature(own("c2ln")),
            Event::Finish {
                reason: StopReason::End,
                stop_sequence: None,
                detail: None,
                usage: Some(Usage {
                    input: 107,
                    cache_read: 60,
                    cache_write: 0,
                    output: 50,
                    reasoning: 30,
                }),
            },
        ]
    );
    let written = Gemini.write_response(&hello(), &events);
    assert_eq!(written["candidates"], body["candidates"]);
    assert_eq!(
        written["usageMetadata"],
        json!({
            "promptTokenCount": 107,
            "candidatesTokenCount": 20,
            "totalTokenCount": 157,
            "cachedContentTokenCount": 60,
            "thoughtsTokenCount": 30,
        })
    );
    assert_eq!(written["responseId"], "resp1");
    assert_eq!(written["modelVersion"], "gemini-helium");
}

#[test]
fn reads_calls_and_reports_that_tools_were_called() {
    let body = answer(
        json!([
            {"functionCall": {"name": "f", "args": {"n": 1}}, "thoughtSignature": "c2ln"},
            {"functionCall": {"id": "given", "name": "f"}},
        ]),
        "STOP",
    );
    let events = Gemini.read_response(&body).unwrap();
    assert_eq!(
        events,
        [
            start(),
            call_start(0, "call_resp1_0", "f", Some("c2ln")),
            arguments(0, r#"{"n":1}"#),
            call_start(1, "given", "f", None),
            arguments(1, "{}"),
            finish(StopReason::ToolCalls),
        ]
    );
    let written = Gemini.write_response(&hello(), &events);
    assert_eq!(
        written["candidates"][0],
        json!({
            "content": {"role": "model", "parts": [
                {"functionCall": {"id": "call_resp1_0", "name": "f", "args": {"n": 1}}, "thoughtSignature": "c2ln"},
                {"functionCall": {"id": "given", "name": "f", "args": {}}},
            ]},
            "index": 0,
            "finishReason": "STOP",
        })
    );
}

#[test]
fn signatures_come_back_unchanged_on_the_next_turn() {
    let chunks = [
        chunk(json!([{"text": "Think", "thought": true}])),
        chunk(json!([{"text": "ing", "thought": true, "thoughtSignature": "dGhpbms="}])),
        chunk(json!([{"text": "Let me "}])),
        chunk(json!([{"text": "look."}])),
        chunk(json!([{"thoughtSignature": "dGV4dA=="}])),
        chunk(
            json!([{"functionCall": {"id": "a", "name": "f", "args": {"n": 1}}, "thoughtSignature": "Y2FsbA=="}]),
        ),
        answer(json!([{"text": ""}]), "STOP"),
    ];
    let expected = json!([
        {"text": "Thinking", "thought": true, "thoughtSignature": "dGhpbms="},
        {"text": "Let me look."},
        {"text": "", "thoughtSignature": "dGV4dA=="},
        {"functionCall": {"id": "a", "name": "f", "args": {"n": 1}}, "thoughtSignature": "Y2FsbA=="},
    ]);
    let events = read_stream(&chunks);
    let next = |parts: Vec<Part>| {
        write(&request(vec![
            user(vec![text("Go")]),
            model(parts),
            user(vec![result("a", vec![text("ok")])]),
        ]))["contents"][1]["parts"]
            .clone()
    };
    assert_eq!(next(parts_of(&events)), expected);

    let streamed: Vec<Value> = write_stream(&events)
        .iter()
        .flat_map(|chunk| {
            chunk["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .clone()
        })
        .collect();
    let back = read(json!({"contents": [{"role": "model", "parts": streamed}]}));
    let signatures = |parts: &[Part]| -> Vec<String> {
        parts
            .iter()
            .filter_map(|part| match part {
                Part::Reasoning { signature, .. } | Part::ToolCall { signature, .. } => {
                    signature.clone().map(|signature| signature.data)
                }
                _ => None,
            })
            .collect()
    };
    assert_eq!(
        signatures(&back.messages[0].parts),
        ["dGhpbms=", "dGV4dA==", "Y2FsbA=="]
    );
}

#[test]
fn finish_reasons_map_both_ways() {
    let reason = |name: &str| {
        let events = Gemini.read_response(&answer(json!([{"text": "x"}]), name))?;
        match events.last() {
            Some(Event::Finish { reason, .. }) => Ok::<_, Error>(*reason),
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(reason("STOP").unwrap(), StopReason::End);
    assert_eq!(reason("MAX_TOKENS").unwrap(), StopReason::Length);
    assert_eq!(reason("CONTINUATION").unwrap(), StopReason::Length);
    for name in ["SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII"] {
        assert_eq!(reason(name).unwrap(), StopReason::ContentFilter);
    }
    let error = reason("MALFORMED_FUNCTION_CALL").unwrap_err();
    assert_eq!((error.status, error.code.as_str()), (502, "bad_tool_call"));
    assert_eq!(reason("MISSING_THOUGHT_SIGNATURE").unwrap_err().status, 400);
    assert_eq!(reason("SOMETHING_NEW").unwrap_err().status, 502);

    for (reason, name) in [
        (StopReason::End, "STOP"),
        (StopReason::StopSequence, "STOP"),
        (StopReason::ToolCalls, "STOP"),
        (StopReason::Length, "MAX_TOKENS"),
        (StopReason::ContentFilter, "SAFETY"),
    ] {
        let events = [start(), Event::Text("x".into()), finish(reason)];
        let whole = Gemini.write_response(&hello(), &events);
        assert_eq!(whole["candidates"][0]["finishReason"], name);
        let streamed = write_stream(&events);
        assert_eq!(
            streamed.last().unwrap()["candidates"][0]["finishReason"],
            name
        );
    }
}

#[test]
fn a_blocked_prompt_is_a_withheld_answer() {
    let body = json!({
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        "modelVersion": "gemini-helium",
        "responseId": "resp1",
    });
    let events = Gemini.read_response(&body).unwrap();
    assert_eq!(read_stream(&[body]), events);
    let [first, Event::Finish { reason, detail, .. }] = events.as_slice() else {
        panic!("{events:?}")
    };
    assert_eq!(*first, start());
    assert_eq!(*reason, StopReason::ContentFilter);
    assert!(detail.as_ref().unwrap().contains("SAFETY"));
    let unnamed = json!({"promptFeedback": {"blockReason": "OTHER"}});
    assert!(matches!(
        Gemini.read_response(&unnamed).unwrap().as_slice(),
        [
            Event::Start { .. },
            Event::Finish {
                reason: StopReason::ContentFilter,
                usage: None,
                ..
            }
        ]
    ));
}

#[test]
fn the_reason_an_answer_was_withheld_is_passed_on() {
    let mut body = answer(json!([{"text": "x"}]), "RECITATION");
    body["candidates"][0]["finishMessage"] = "It quotes a book.".into();
    let events = Gemini.read_response(&body).unwrap();
    let Some(Event::Finish { detail, .. }) = events.last() else {
        panic!("{events:?}")
    };
    assert_eq!(detail.as_deref(), Some("It quotes a book."));
    let whole = Gemini.write_response(&hello(), &events);
    let streamed = write_stream(&events).pop().unwrap();
    for written in [whole, streamed] {
        assert_eq!(
            written["candidates"][0]["finishMessage"],
            "It quotes a book."
        );
    }
}

#[test]
fn answers_that_are_not_answers_are_errors() {
    assert_eq!(
        Gemini
            .read_response(&json!({"hello": 1}))
            .unwrap_err()
            .status,
        502
    );
    let unfinished = chunk(json!([{"text": "x"}]));
    assert_eq!(Gemini.read_response(&unfinished).unwrap_err().status, 502);
    let link = answer(
        json!([{"fileData": {"fileUri": "https://example.com/v"}}]),
        "STOP",
    );
    let error = Gemini.read_response(&link).unwrap_err();
    assert_eq!(error.code, "unsupported_output");
    assert!(!error.is_transient());
}

#[test]
fn files_the_model_makes_pass_both_ways() {
    let body = answer(
        json!([
            {"inlineData": {"mimeType": "image/png", "data": "draft"}, "thought": true},
            {"text": "Here:"},
            {"inlineData": {"mimeType": "image/png", "data": "AAAA"}, "thoughtSignature": "c2ln"},
        ]),
        "STOP",
    );
    let events = Gemini.read_response(&body).unwrap();
    assert_eq!(
        events,
        [
            start(),
            Event::Text("Here:".into()),
            Event::Media {
                mime: "image/png".into(),
                data: "AAAA".into()
            },
            Event::ReasoningSignature(own("c2ln")),
            finish(StopReason::End),
        ]
    );
    let sent = &body["candidates"][0]["content"]["parts"];
    let written = Gemini.write_response(&hello(), &events);
    let parts = &written["candidates"][0]["content"]["parts"];
    assert_eq!(*parts, json!([sent[1], sent[2]]));
    assert_eq!(read_stream(&write_stream(&events)), events);
}

fn next_turn(client: &dyn Codec, answer: &Value) -> Request {
    let body = match client.format() {
        Format::AnthropicMessages => json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "Go"},
                {"role": "assistant", "content": answer["content"]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "ok"},
                ]},
            ],
        }),
        Format::OpenaiChat => json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Go"},
                answer["choices"][0]["message"],
                {"role": "tool", "tool_call_id": "a", "content": "ok"},
            ],
        }),
        Format::OpenaiResponses => {
            let mut input = vec![json!({"role": "user", "content": "Go"})];
            input.extend(answer["output"].as_array().unwrap().iter().cloned());
            input.push(json!({"type": "function_call_output", "call_id": "a", "output": "ok"}));
            json!({"model": "m", "input": input})
        }
        Format::Gemini => json!({
            "contents": [
                {"role": "user", "parts": [{"text": "Go"}]},
                answer["candidates"][0]["content"],
                {"role": "user", "parts": [
                    {"functionResponse": {"id": "a", "name": "f", "response": {"output": "ok"}}},
                ]},
            ],
        }),
    };
    let mut request = client.read_request(&body).unwrap();
    request.model = "gemini-helium".into();
    request
}

fn thinking_answer(thought: Signature, tool: Option<Signature>) -> Vec<Event> {
    vec![
        start(),
        Event::Reasoning("Plan".into()),
        Event::ReasoningSignature(thought),
        Event::ToolCallStart {
            index: 0,
            id: "a".into(),
            name: "f".into(),
            signature: tool,
        },
        arguments(0, "{}"),
        finish(StopReason::ToolCalls),
    ]
}

#[test]
fn our_signatures_survive_a_client_of_every_format() {
    let clients: [&dyn Codec; 4] = [&AnthropicMessages, &OpenaiChat, &OpenaiResponses, &Gemini];
    let events = thinking_answer(own("dGhpbms="), Some(own("Y2FsbA==")));
    for client in clients {
        let answer = client.write_response(&hello(), &events);
        let next = write(&next_turn(client, &answer));
        assert_eq!(
            next["contents"][1]["parts"],
            json!([
                {"text": "Plan", "thought": true, "thoughtSignature": "dGhpbms="},
                {"functionCall": {"id": "a", "name": "f", "args": {}}, "thoughtSignature": "Y2FsbA=="},
            ]),
            "{:?}",
            client.format()
        );
    }
}

#[test]
fn a_foreign_signature_never_reaches_gemini() {
    let clean = json!([
        {"text": "Plan", "thought": true},
        {"functionCall": {"id": "a", "name": "f", "args": {}}, "thoughtSignature": STAND_IN},
    ]);
    for tool in [None, Some(foreign("other"))] {
        let events = thinking_answer(foreign("secret"), tool);
        let answer = Gemini.write_response(&hello(), &events);

        let converted = write(&next_turn(&Gemini, &answer));
        assert_eq!(converted["contents"][1]["parts"], clean);

        let mut passed = json!({"contents": [answer["candidates"][0]["content"]]});
        Gemini.strip_foreign(&mut passed);
        assert_eq!(passed["contents"][0]["parts"], clean);

        let streamed: Vec<Value> = write_stream(&events)
            .into_iter()
            .map(|chunk| chunk["candidates"][0]["content"].clone())
            .collect();
        let mut passed = json!({"contents": streamed});
        Gemini.strip_foreign(&mut passed);
        assert_eq!(
            passed["contents"],
            json!([
                {"role": "model", "parts": [clean[0]]},
                {"role": "model", "parts": [clean[1]]},
            ])
        );
    }
}

#[test]
fn a_foreign_signature_reaches_a_gemini_client_as_base64_and_returns_whole() {
    for data in ["", "a", "ab", "abc", "é/+=\"", "ErUB-_x=="] {
        let made = foreign(&format!("x{data}"));
        let events = thinking_answer(made.clone(), Some(made.clone()));
        let mut answer = Gemini.write_response(&hello(), &events);
        let parts = &mut answer["candidates"][0]["content"]["parts"];
        let wire = parts[0]["thoughtSignature"].as_str().unwrap().to_string();
        assert!(
            wire.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b))
        );
        assert_eq!(wire.len() % 4, 0);
        let url_safe = wire.replace('+', "-").replace('/', "_");
        parts[1]["thoughtSignature"] = url_safe.trim_end_matches('=').into();
        let back = next_turn(&Gemini, &answer);
        assert_eq!(
            back.messages[1].parts,
            [
                Part::Reasoning {
                    text: "Plan".into(),
                    signature: Some(made.clone())
                },
                Part::ToolCall {
                    id: "a".into(),
                    name: "f".into(),
                    arguments: "{}".into(),
                    signature: Some(made),
                },
            ]
        );
    }
}

#[test]
fn stripping_leaves_geminis_own_history_alone() {
    let body = json!({
        "contents": [
            {"role": "user", "parts": [{"text": "Go"}, {"text": ""}]},
            {"role": "model", "parts": [
                {"text": "", "thoughtSignature": "c2ln"},
                {"functionCall": {"name": "f"}, "thought_signature": "+/8="},
                {"functionCall": {"name": "g"}},
            ]},
            {"role": "model", "parts": [{"functionCall": {"name": "unsigned"}}]},
        ],
        "tools": [{"googleSearch": {}}],
        "safetySettings": [],
    });
    let mut passed = body.clone();
    Gemini.strip_foreign(&mut passed);
    assert_eq!(passed, body);
    for mut odd in [
        json!(null),
        json!({"contents": "x"}),
        json!({"contents": [1]}),
    ] {
        let before = odd.clone();
        Gemini.strip_foreign(&mut odd);
        assert_eq!(odd, before);
    }
}

#[test]
fn a_call_from_a_provider_without_signatures_is_signed_on_the_next_turn() {
    let events = [
        start(),
        call_start(0, "a", "f", None),
        arguments(0, "{}"),
        call_start(1, "b", "f", None),
        arguments(1, "{}"),
        finish(StopReason::ToolCalls),
    ];
    let answer = Gemini.write_response(&hello(), &events);
    let read_back = next_turn(&Gemini, &answer);
    assert_eq!(
        read_back.messages[1].parts,
        [call("a", "f", "{}", None), call("b", "f", "{}", None)]
    );
    let mut passed = json!({"contents": [answer["candidates"][0]["content"]]});
    Gemini.strip_foreign(&mut passed);
    let parts = &passed["contents"][0]["parts"];
    assert_eq!(parts[0]["thoughtSignature"], STAND_IN);
    assert_eq!(parts[1].get("thoughtSignature"), None);
}

#[test]
fn developer_messages_keep_their_place_after_tool_results() {
    let developer = |words: &str| Message {
        role: Role::Developer,
        parts: vec![text(words)],
    };
    let body = write(&request(vec![
        user(vec![text("Go")]),
        developer("Be brief."),
        model(vec![call("a", "f", "{}", Some("c2ln"))]),
        developer("Use metric."),
        user(vec![result("a", vec![text("ok")])]),
    ]));
    assert_eq!(body.get("systemInstruction"), None);
    assert_eq!(
        body["contents"][0]["parts"],
        json!([{"text": "Go"}, {"text": "Instructions from the developer:\nBe brief."}])
    );
    assert_eq!(
        body["contents"][2]["parts"],
        json!([
            {"functionResponse": {"id": "a", "name": "f", "response": {"output": "ok"}}},
            {"text": "Instructions from the developer:\nUse metric."},
        ])
    );
}

#[test]
fn sampling_and_shown_thinking_convert_both_ways() {
    let config = json!({
        "topK": 40,
        "seed": 7,
        "presencePenalty": 0.5,
        "frequencyPenalty": -0.5,
        "thinkingConfig": {"includeThoughts": true},
    });
    let mut request = read(json!({
        "contents": [{"parts": [{"text": "x"}]}],
        "generationConfig": config,
    }));
    assert_eq!(request.reasoning_summary.as_deref(), Some("auto"));
    assert!(request.extra.is_empty());
    assert_eq!(write(&request)["generationConfig"], config);

    request = hello();
    request.reasoning_effort = Some("low".into());
    request.reasoning_summary = Some("none".into());
    assert_eq!(
        write(&request)["generationConfig"],
        json!({"thinkingConfig": {"thinkingLevel": "LOW"}})
    );
    request = hello();
    request.seed = Some(i64::MAX);
    let seed = write(&request)["generationConfig"]["seed"]
        .as_i64()
        .unwrap();
    assert!(i32::try_from(seed).is_ok());
}

#[test]
fn reads_a_stream() {
    let events = read_stream(&[
        chunk(json!([{"text": "H"}])),
        json!({}),
        chunk(json!([{"text": "i"}])),
        chunk(json!([{"functionCall": {"name": "f", "args": {"n": 1}}}])),
        chunk(json!([{"functionCall": {"name": "f", "args": {"n": 2}}}])),
        answer(json!([{"text": ""}]), "STOP"),
        chunk(json!([{"text": "late"}])),
    ]);
    assert_eq!(
        events,
        [
            start(),
            Event::Text("H".into()),
            Event::Text("i".into()),
            call_start(0, "call_resp1_0", "f", None),
            arguments(0, r#"{"n":1}"#),
            call_start(1, "call_resp1_1", "f", None),
            arguments(1, r#"{"n":2}"#),
            finish(StopReason::ToolCalls),
        ]
    );
}

#[test]
fn a_stream_with_late_or_missing_usage_still_finishes() {
    let mut last = answer(json!([{"text": "x"}]), "STOP");
    last.as_object_mut().unwrap().remove("usageMetadata");
    let bare = read_stream(&[last.clone()]);
    assert_eq!(
        bare.last(),
        Some(&Event::Finish {
            reason: StopReason::End,
            stop_sequence: None,
            detail: None,
            usage: None,
        })
    );
    let late = json!({"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}});
    assert_eq!(
        read_stream(&[last, late]).last(),
        Some(&finish(StopReason::End))
    );
}

#[test]
fn a_stream_cut_short_or_broken_is_an_error() {
    let status = |events: &[Event]| match events.last() {
        Some(Event::Error(error)) => error.status,
        other => panic!("{other:?}"),
    };
    assert_eq!(status(&read_stream(&[])), 502);
    assert_eq!(status(&read_stream(&[chunk(json!([{"text": "x"}]))])), 502);
    let failed = read_stream(&[
        chunk(json!([{"text": "x"}])),
        json!({"error": {"code": 503, "message": "Busy", "status": "UNAVAILABLE"}}),
        chunk(json!([{"text": "y"}])),
    ]);
    assert_eq!(failed.len(), 3);
    assert_eq!(status(&failed), 503);
    let mut reader = Gemini.stream_reader();
    let broken = reader.read(&Sse {
        event: None,
        data: "{\"cand".into(),
    });
    assert_eq!(status(&broken), 502);
    assert!(reader.end().is_empty());
}

#[test]
fn writes_a_stream_fed_in_small_pieces() {
    let mut events = vec![start()];
    events.extend("Plan".chars().map(|c| Event::Reasoning(c.into())));
    events.push(Event::ReasoningSignature(own("c2ln")));
    events.extend("Hé!".chars().map(|c| Event::Text(c.into())));
    events.push(call_start(0, "a", "f", Some("Y2FsbA==")));
    events.push(call_start(1, "b", "g", None));
    for c in r#"{"n":"é"}"#.chars() {
        events.push(arguments(0, &c.to_string()));
        events.push(arguments(1, &c.to_string()));
    }
    events.push(finish(StopReason::ToolCalls));

    let chunks = write_stream(&events);
    for chunk in &chunks {
        assert_eq!(chunk["responseId"], "resp1");
        assert_eq!(chunk["modelVersion"], "gemini-helium");
    }
    let last = chunks.last().unwrap();
    assert_eq!(
        last["candidates"][0]["content"]["parts"],
        json!([
            {"functionCall": {"id": "a", "name": "f", "args": {"n": "é"}}, "thoughtSignature": "Y2FsbA=="},
            {"functionCall": {"id": "b", "name": "g", "args": {"n": "é"}}},
        ])
    );
    assert_eq!(last["usageMetadata"]["totalTokenCount"], 15);

    let back = read_stream(&chunks);
    assert_eq!(parts_of(&back), {
        let mut merged = vec![
            Part::Reasoning {
                text: "Plan".into(),
                signature: Some(own("c2ln")),
            },
            text("Hé!"),
        ];
        merged.push(call("a", "f", r#"{"n":"é"}"#, Some("Y2FsbA==")));
        merged.push(call("b", "g", r#"{"n":"é"}"#, None));
        merged
    });
    assert_eq!(back.last(), Some(&finish(StopReason::ToolCalls)));
}

#[test]
fn text_after_a_call_keeps_its_place() {
    let chunks = write_stream(&[
        start(),
        call_start(0, "a", "f", Some("c2ln")),
        arguments(0, "{}"),
        Event::Text("Done".into()),
        finish(StopReason::ToolCalls),
    ]);
    assert_eq!(
        chunks[0]["candidates"][0]["content"]["parts"],
        json!([
            {"functionCall": {"id": "a", "name": "f", "args": {}}, "thoughtSignature": "c2ln"},
            {"text": "Done"},
        ])
    );
}

#[test]
fn a_call_cut_off_by_the_limit_is_left_out() {
    let events = |reason| {
        [
            start(),
            Event::Text("x".into()),
            call_start(0, "a", "f", None),
            arguments(0, "{\"n\":"),
            finish(reason),
        ]
    };
    let cut = Gemini.write_response(&hello(), &events(StopReason::Length));
    assert_eq!(cut["candidates"][0]["finishReason"], "MAX_TOKENS");
    assert_eq!(
        cut["candidates"][0]["content"]["parts"],
        json!([{"text": "x"}])
    );
    let broken = write_stream(&events(StopReason::ToolCalls));
    assert_eq!(
        broken.last().unwrap()["candidates"][0]["finishReason"],
        "MALFORMED_FUNCTION_CALL"
    );
}

#[test]
fn errors_keep_status_message_and_wait_both_ways() {
    let body = json!({"error": {
        "code": 429,
        "message": "Quota exceeded.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7.2s"},
        ],
    }});
    let error = Gemini.read_error(429, body.to_string().as_bytes());
    assert_eq!(
        error,
        Error {
            status: 429,
            code: "rate_limited".into(),
            message: "Quota exceeded.".into(),
            retry_after: Some(8),
        }
    );
    let listed = Gemini.read_error(429, json!([body]).to_string().as_bytes());
    assert_eq!(listed, error);

    let written = json!({"error": {
        "code": 429,
        "message": "Quota exceeded.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "8s"}],
    }});
    assert_eq!(Gemini.write_error(&error), written);
    assert_eq!(
        Gemini.write_response(&hello(), &[Event::Error(error.clone())]),
        written
    );
    assert_eq!(write_stream(&[start(), Event::Error(error)]), [written]);

    let bad_key = json!({"error": {
        "code": 400,
        "message": "API key not valid.",
        "status": "INVALID_ARGUMENT",
        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
    }});
    let error = Gemini.read_error(400, bad_key.to_string().as_bytes());
    assert_eq!((error.status, error.code.as_str()), (400, "authentication"));
    let page = Gemini.read_error(503, b"<html>");
    assert_eq!((page.status, page.retry_after), (503, None));
    assert!(!page.message.contains("html"));
}
