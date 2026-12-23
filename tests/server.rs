use futures::StreamExt;
use provider_soup::config::ProviderConfig;
use provider_soup::credentials::Credentials;
use provider_soup::registry::Registry;
use provider_soup::server::{App, serve};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, oneshot};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};

const KEY: &str = "sk-very-secret";

#[derive(Clone)]
enum Step {
    Send(Vec<u8>),
    Sleep(u64),
    Hold,
}

fn send(text: impl Into<String>) -> Step {
    Step::Send(text.into().into_bytes())
}

#[derive(Clone, Debug)]
struct Seen {
    head: String,
    body: Vec<u8>,
}

impl Seen {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

#[derive(Clone)]
struct Mock {
    url: String,
    seen: Arc<Mutex<Vec<Seen>>>,
    dropped: Arc<Notify>,
}

impl Mock {
    async fn new(replies: Vec<Vec<Step>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock = Self {
            url: format!("http://{}", listener.local_addr().unwrap()),
            seen: Arc::default(),
            dropped: Arc::default(),
        };
        let replies = Arc::new(Mutex::new(VecDeque::from(replies)));
        let shared = mock.clone();
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let (mock, replies) = (shared.clone(), replies.clone());
                tokio::spawn(async move { mock.answer(socket, &replies).await });
            }
        });
        mock
    }

    async fn answer(&self, mut socket: TcpStream, replies: &Mutex<VecDeque<Vec<Step>>>) {
        let Some(seen) = read_request(&mut socket).await else {
            return;
        };
        self.seen.lock().unwrap().push(seen);
        let reply = replies.lock().unwrap().pop_front();
        let reply =
            reply.unwrap_or_else(|| whole(500, "", "{\"error\":{\"message\":\"no more\"}}"));
        for step in reply {
            match step {
                Step::Send(bytes) => {
                    if socket.write_all(&bytes).await.is_err() {
                        break;
                    }
                }
                Step::Sleep(ms) => sleep(Duration::from_millis(ms)).await,
                Step::Hold => {
                    let _ = socket.read(&mut [0; 16]).await;
                    self.dropped.notify_one();
                }
            }
        }
    }

    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

async fn read_request(socket: &mut TcpStream) -> Option<Seen> {
    let mut bytes = Vec::new();
    let mut chunk = vec![0; 65536];
    loop {
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..read]);
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8(bytes[..end].to_vec())
            .unwrap()
            .to_lowercase();
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .map_or(0, |n| n.parse().unwrap());
        while bytes.len() < end + 4 + length {
            let read = socket.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            bytes.extend_from_slice(&chunk[..read]);
        }
        let body = bytes[end + 4..].to_vec();
        return Some(Seen { head, body });
    }
}

fn whole(status: u16, headers: &str, body: &str) -> Vec<Step> {
    vec![send(format!(
        "HTTP/1.1 {status} X\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n{headers}\r\n{body}",
        body.len()
    ))]
}

fn events() -> Step {
    send(
        "HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/event-stream; charset=utf-8\r\n\r\n",
    )
}

fn chunked_events() -> Step {
    send("HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\ncontent-type: text/event-stream\r\n\r\n")
}

fn chunk(text: &str) -> Step {
    send(format!("{:x}\r\n{text}\r\n", text.len()))
}

fn chat_delta(text: &str) -> String {
    let data = json!({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": null}]});
    format!("data: {data}\n\n")
}

const CHAT_END: &str = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}\n\ndata: [DONE]\n\n";

const CHAT_ANSWER: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"m","odd":1.50,"choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#;

fn anthropic_stream(text: &str) -> String {
    let mut out = String::new();
    for data in [
        json!({"type": "message_start", "message": {"id": "a1", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 4}}),
        json!({"type": "message_stop"}),
    ] {
        let name = data["type"].as_str().unwrap();
        out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
    }
    out
}

struct Soup {
    app: App,
    url: String,
    client: reqwest::Client,
    folder: PathBuf,
    stop: Option<oneshot::Sender<()>>,
    running: JoinHandle<std::io::Result<()>>,
}

impl Drop for Soup {
    fn drop(&mut self) {
        self.running.abort();
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn provider(format: &str, url: &str, more: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = "Test"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "{format}"
base_url = "{url}/v1"
[auth]
type = "api_key"
{more}
[[models.known]]
id = "m"
max_output_tokens = 1234
"#
    );
    ProviderConfig::parse("test", &text).unwrap()
}

impl Soup {
    async fn with(
        providers: Vec<(&str, ProviderConfig)>,
        settings: &str,
        adjust: impl FnOnce(&mut App),
    ) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("server-{}-{next}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("config.toml"), settings).unwrap();
        let credentials = Credentials::open(folder.join("credentials.toml")).unwrap();
        let mut registry = Registry::default();
        for (id, config) in providers {
            credentials.set_key(id, KEY).unwrap();
            registry.insert(id, config);
        }
        let mut app = App::new(registry, credentials);
        app.limits.retry_wait = Duration::from_millis(10);
        adjust(&mut app);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = oneshot::channel::<()>();
        let serving = app.clone();
        let running = tokio::spawn(async move {
            serve(listener, serving, async {
                let _ = stopped.await;
            })
            .await
        });
        Self {
            app,
            url,
            client: reqwest::Client::new(),
            folder,
            stop: Some(stop),
            running,
        }
    }

    async fn one(format: &str, mock: &Mock) -> Self {
        Self::with(vec![("p", provider(format, &mock.url, ""))], "", |_| {}).await
    }

    async fn post(&self, path: &str, body: impl Into<reqwest::Body>) -> reqwest::Response {
        let request = self.client.post(format!("{}{path}", self.url));
        request.body(body).send().await.unwrap()
    }

    async fn chat(&self, model: &str, stream: bool) -> reqwest::Response {
        let body = json!({"model": model, "stream": stream, "messages": [{"role": "user", "content": "hi"}]});
        self.post("/v1/chat/completions", body.to_string()).await
    }

    async fn messages(&self, model: &str, stream: bool) -> reqwest::Response {
        let body = json!({"model": model, "stream": stream, "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]});
        self.post("/v1/messages", body.to_string()).await
    }

    fn address(&self) -> &str {
        self.url.trim_start_matches("http://")
    }

    async fn raw(&self, request: &str) -> String {
        let mut socket = TcpStream::connect(self.address()).await.unwrap();
        socket.write_all(request.as_bytes()).await.unwrap();
        let mut reply = Vec::new();
        let _ = timeout(Duration::from_secs(5), socket.read_to_end(&mut reply)).await;
        String::from_utf8_lossy(&reply).into_owned()
    }
}

#[tokio::test]
async fn the_same_format_passes_through_byte_for_byte() {
    let stream = format!(
        ": provider note\r\n\r\ndata: {{\"id\":\"c1\",\"odd\":  1.50,\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"\u{e9}\u{1f600}\"}}}}]}}\r\n\r\n{CHAT_END}"
    );
    let bytes = stream.as_bytes();
    let cut = stream.find('\u{1f600}').unwrap() + 2;
    let mock = Mock::new(vec![vec![
        events(),
        Step::Send(bytes[..cut].to_vec()),
        Step::Sleep(30),
        Step::Send(bytes[cut..].to_vec()),
    ]])
    .await;
    let soup = Soup::one("openai_chat", &mock).await;
    let body = "{ \"model\":\"p/m\",\"stream\" : true, \"unknown\": [1.0,  2e3],\n\"stream_options\": {\"include_usage\" :true},\"messages\":[{\"role\":\"user\",\"content\":\"\\u00e9\"}]}";
    let response = soup
        .client
        .post(format!("{}/v1/chat/completions", soup.url))
        .header("authorization", "Bearer from-the-client")
        .header("openai-beta", "x=1")
        .header("x-opencode-session", "s1")
        .header("cookie", "a=b")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert_eq!(response.text().await.unwrap(), stream);

    let seen = &mock.requests()[0];
    assert_eq!(
        String::from_utf8_lossy(&seen.body),
        body.replace("p/m", "m")
    );
    assert!(seen.head.starts_with("post /v1/chat/completions http/1.1"));
    for wanted in [
        &format!("authorization: bearer {KEY}"),
        "openai-beta: x=1",
        "x-opencode-session: s1",
        "user-agent: provider-soup/",
    ] {
        assert!(seen.head.contains(wanted), "{wanted}");
    }
    assert!(!seen.head.contains("from-the-client") && !seen.head.contains("cookie"));
    let stats = &soup.app.stats()["p"];
    assert_eq!((stats.requests, stats.failures), (1, 0));
    assert_eq!((stats.input_tokens, stats.output_tokens), (7, 3));
}

fn without_usage(text: &str) -> String {
    let events = text.split_inclusive("\n\n");
    events
        .filter(|event| !event.contains("\"usage\""))
        .collect()
}

#[tokio::test]
async fn usage_is_asked_for_and_hidden_from_a_client_that_did_not_ask() {
    let stream = format!("{}{CHAT_END}", chat_delta("one"));
    let split = stream.find("\"usage\"").unwrap();
    let reply = vec![
        events(),
        send(&stream[..split]),
        Step::Sleep(30),
        send(&stream[split..]),
    ];
    let mock = Mock::new(vec![reply.clone(), reply.clone(), reply]).await;
    let dropping = provider(
        "openai_chat",
        &mock.url,
        "[request]\ndrop = [\"stream_options\"]",
    );
    let soup = Soup::with(
        vec![
            ("p", provider("openai_chat", &mock.url, "")),
            ("d", dropping),
        ],
        "",
        |_| {},
    )
    .await;
    let text = soup.chat("p/m", true).await.text().await.unwrap();
    assert_eq!(text, without_usage(&stream));
    let body = r#"{"model":"p/m","stream":true,"stream_options":{"odd":1,"include_usage":false}}"#;
    let response = soup.post("/v1/chat/completions", body).await;
    assert_eq!(response.text().await.unwrap(), without_usage(&stream));
    let text = soup.chat("d/m", true).await.text().await.unwrap();
    assert_eq!(text, stream);

    let seen = mock.requests();
    assert_eq!(
        seen[0].json()["stream_options"],
        json!({"include_usage": true})
    );
    assert_eq!(
        seen[1].json()["stream_options"],
        json!({"odd": 1, "include_usage": true})
    );
    assert!(seen[2].json().get("stream_options").is_none());
    let stats = &soup.app.stats()["p"];
    assert_eq!((stats.input_tokens, stats.output_tokens), (14, 6));
}

fn refused(status: u16, message: &str) -> Vec<Step> {
    whole(
        status,
        "",
        &json!({"error": {"message": message}}).to_string(),
    )
}

fn asked_for_usage(mock: &Mock) -> Vec<bool> {
    let requests = mock.requests();
    requests
        .iter()
        .map(|seen| seen.json().get("stream_options").is_some())
        .collect()
}

#[tokio::test]
async fn a_provider_that_refuses_stream_options_is_asked_without_them() {
    let good = || vec![events(), send(chat_delta("one")), send(CHAT_END)];
    for (converted, status) in [(false, 400), (true, 422)] {
        let mock = Mock::new(vec![refused(status, "unknown field"), good(), good()]).await;
        let other = Mock::new(vec![]).await;
        let soup = Soup::with(
            vec![
                ("p", provider("openai_chat", &mock.url, "")),
                ("q", provider("openai_chat", &other.url, "")),
            ],
            "[aliases]\nfast = [\"p/m\", \"q/m\"]\n",
            |app| app.limits.retries = 0,
        )
        .await;
        for _ in 0..2 {
            let response = if converted {
                soup.messages("fast", true).await
            } else {
                soup.chat("fast", true).await
            };
            assert_eq!(response.status(), 200);
            assert!(response.text().await.unwrap().contains("one"));
        }
        assert_eq!(asked_for_usage(&mock), [true, false, false]);
        assert!(other.requests().is_empty());
        let stats = &soup.app.stats()["p"];
        assert_eq!((stats.requests, stats.failures), (3, 0));
        assert_eq!(stats.last_error, None);
    }
}

#[tokio::test]
async fn a_request_refused_for_another_reason_keeps_its_own_error() {
    let mock = Mock::new(vec![
        refused(400, "first"),
        refused(400, "second"),
        refused(400, "third"),
        refused(400, "fourth"),
        refused(400, "fifth"),
        refused(400, "sixth"),
    ])
    .await;
    let soup = Soup::one("openai_chat", &mock).await;
    for wanted in ["second", "fourth"] {
        let response = soup.chat("p/m", true).await;
        assert_eq!(response.status(), 400);
        assert!(response.text().await.unwrap().contains(wanted));
    }
    assert_eq!(asked_for_usage(&mock), [true, false, true, false]);
    assert_eq!(soup.app.stats()["p"].failures, 2);

    let body = r#"{"model":"p/m","stream":true,"stream_options":{"include_usage":false}}"#;
    let response = soup.post("/v1/chat/completions", body).await;
    assert!(response.text().await.unwrap().contains("fifth"));
    let response = soup.chat("p/m", false).await;
    assert!(response.text().await.unwrap().contains("sixth"));
    assert_eq!(mock.requests().len(), 6);
}

#[tokio::test]
async fn a_refusal_that_names_another_cause_is_not_sent_again() {
    for (message, sent) in [
        ("messages[0].content must be a string", 1),
        ("max_tokens is too large", 1),
        ("The model `m` does not exist", 1),
        ("This model's maximum context length is 10 tokens", 1),
        ("Your credit balance is too low", 1),
        ("Unsupported parameter: max_tokens", 2),
        ("stream_options cannot be used with messages", 2),
        ("Extra inputs are not permitted", 2),
        ("Bad Request", 2),
    ] {
        let mock = Mock::new(vec![refused(400, message), refused(400, message)]).await;
        let soup = Soup::one("openai_chat", &mock).await;
        let response = soup.chat("p/m", true).await;
        assert_eq!(response.status(), 400);
        assert!(response.text().await.unwrap().contains(message));
        assert_eq!(mock.requests().len(), sent, "{message}");
    }
}

#[tokio::test]
async fn a_cut_responses_stream_keeps_counting() {
    let event = |number: u64, data: Value| {
        let mut data = data;
        data["sequence_number"] = number.into();
        let kind = data["type"].as_str().unwrap().to_owned();
        format!("event: {kind}\ndata: {data}\n\n")
    };
    let response = json!({"id": "r1", "object": "response", "status": "in_progress", "model": "m", "output": []});
    let begun = event(9, json!({"type": "response.created", "response": response}))
        + &event(
            10,
            json!({"type": "response.in_progress", "response": response}),
        );
    let mock = Mock::new(vec![vec![events(), send(&begun)]]).await;
    let soup = Soup::one("openai_responses", &mock).await;
    let body = r#"{"model":"p/m","stream":true,"input":"x"}"#;
    let text = soup.post("/v1/responses", body).await.text().await.unwrap();
    let rest = text
        .strip_prefix(&begun)
        .unwrap_or_else(|| panic!("{text}"));
    let numbers: Vec<_> = rest
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| {
            let data: Value = serde_json::from_str(data).unwrap();
            data["sequence_number"].as_u64().unwrap()
        })
        .collect();
    assert!(rest.contains("event: response.failed"), "{rest}");
    let wanted: Vec<_> = (11..).take(numbers.len()).collect();
    assert_eq!(numbers, wanted, "{rest}");
}

#[tokio::test]
async fn gemini_calls_work_under_both_versions() {
    let answer = r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"hello"}]},"finishReason":"STOP","index":0}]}"#;
    for version in ["v1", "v1beta"] {
        let stream = vec![events(), send(format!("data: {answer}\n\n"))];
        let mock = Mock::new(vec![whole(200, "", answer), stream]).await;
        let soup = Soup::one("gemini", &mock).await;
        let models = format!("/{version}/models");
        let body = r#"{"contents":[{"parts":[{"text":"hi"}]}]}"#;
        let path = format!("{models}/p/org/deep:generateContent");
        let response = soup.post(&path, body).await;
        assert_eq!(response.text().await.unwrap(), answer);
        let path = format!("{models}/p/org/deep:streamGenerateContent?alt=sse");
        let response = soup.post(&path, body).await;
        assert_eq!(
            response.text().await.unwrap(),
            format!("data: {answer}\n\n")
        );
        let head = &mock.requests()[0].head;
        let wanted = "post /v1/models/org%2fdeep:generatecontent ";
        assert!(head.starts_with(wanted), "{head}");

        let send = async |method: &str, path: &str, google: bool| {
            let method = reqwest::Method::from_bytes(method.as_bytes()).unwrap();
            let mut request = soup.client.request(method, format!("{}{path}", soup.url));
            if google {
                request = request.header("x-goog-api-client", "google-genai-sdk/2.0");
            }
            let response = request.send().await.unwrap();
            let status = response.status().as_u16();
            (status, response.json::<Value>().await.unwrap())
        };
        for (method, path, google, status) in [
            ("POST", format!("{models}/p/m:countTokens"), false, 404),
            ("POST", format!("{models}/p/m"), false, 404),
            ("POST", format!("{models}/no/m:generateContent"), false, 400),
            ("PUT", format!("{models}/p/m:generateContent"), false, 405),
            ("GET", format!("{models}/p/m:generateContent"), false, 404),
            ("GET", format!("{models}/p/none"), true, 404),
            ("DELETE", format!("{models}/p/m"), true, 405),
            ("POST", models.clone(), true, 405),
            ("GET", format!("/{version}/files"), true, 404),
        ] {
            let (answered, body) = send(method, &path, google).await;
            assert_eq!(answered, status, "{method} {path}: {body}");
            assert_eq!(body["error"]["code"], status, "{method} {path}: {body}");
            assert!(body["error"]["status"].is_string(), "{method} {path}");
        }
        let (_, listed) = send("GET", &models, true).await;
        assert_eq!(listed["models"][0]["name"], "models/p/m");
        let (_, model) = send("GET", &format!("{models}/p/m"), true).await;
        assert_eq!(model["name"], "models/p/m");
    }
}

#[tokio::test]
async fn other_clients_keep_their_shape_of_models_and_errors() {
    let mock = Mock::new(vec![]).await;
    let soup = Soup::one("gemini", &mock).await;
    let get = async |path: &str| {
        let request = soup.client.get(format!("{}{path}", soup.url));
        let response = request.header("x-api-key", "x").send().await.unwrap();
        response.json::<Value>().await.unwrap()
    };
    assert_eq!(get("/v1/models").await["data"][0]["id"], "p/m");
    assert_eq!(get("/v1/models/p/m").await["object"], "model");
    let missing = get("/v1/models/p/none").await;
    assert_eq!(missing["error"]["code"], "unknown_model");
}

#[tokio::test]
async fn a_conversation_can_move_between_providers() {
    let responses = json!({
        "id": "r1", "object": "response", "status": "completed", "model": "m",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hmm"}], "encrypted_content": "SEALED"},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "hello", "annotations": []}]},
        ],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    })
    .to_string();
    let first = Mock::new(vec![whole(200, "", &responses), whole(200, "", &responses)]).await;
    let anthropic = r#"{"id":"a1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":4}}"#;
    let gemini = r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;
    let same = Mock::new(vec![whole(200, "", anthropic)]).await;
    let other = Mock::new(vec![whole(200, "", gemini)]).await;
    let soup = Soup::with(
        vec![
            ("r", provider("openai_responses", &first.url, "")),
            ("a", provider("anthropic_messages", &same.url, "")),
            ("g", provider("gemini", &other.url, "")),
        ],
        "",
        |_| {},
    )
    .await;
    let mut body = json!({"model": "r/m", "max_tokens": 2000, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 1024}});
    let answer: Value = soup
        .post("/v1/messages", body.to_string())
        .await
        .json()
        .await
        .unwrap();
    assert!(answer.to_string().contains("SEALED"), "{answer}");
    let messages = body["messages"].as_array_mut().unwrap();
    messages.push(json!({"role": "assistant", "content": answer["content"]}));
    messages.push(json!({"role": "user", "content": "go on"}));

    for (model, mock, kept) in [
        ("a/m", &same, false),
        ("g/m", &other, false),
        ("r/m", &first, true),
    ] {
        body["model"] = model.into();
        let response = soup.post("/v1/messages", body.to_string()).await;
        assert_eq!(response.status(), 200, "{model}");
        let seen = mock.requests().pop().unwrap();
        let sent = String::from_utf8(seen.body).unwrap();
        assert!(sent.contains("hello") && sent.contains("go on"), "{sent}");
        assert!(!sent.contains("soup-sig"), "{sent}");
        assert_eq!(sent.contains("SEALED"), kept, "{sent}");
    }
}

const FORMATS: [(&str, &str); 4] = [
    ("openai_chat", "gpt-x"),
    ("openai_responses", "gpt-x"),
    ("anthropic_messages", "claude-sonnet-4-5"),
    ("gemini", "gemini-3-pro"),
];

const SEAL: &str = "U0VBTEVE";

fn thinking_answer(format: &str) -> String {
    match format {
        "openai_chat" => json!({"id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "hello", "reasoning_content": "hmm",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}}]}),
        "openai_responses" => json!({"id": "r1", "object": "response", "status": "completed", "model": "m",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hmm"}], "encrypted_content": SEAL},
                {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "hello", "annotations": []}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "look", "arguments": "{}", "status": "completed"},
            ]}),
        "anthropic_messages" => json!({"id": "a1", "type": "message", "role": "assistant", "model": "m",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": SEAL},
                {"type": "text", "text": "hello"},
                {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}},
            ],
            "stop_reason": "tool_use", "stop_sequence": null, "usage": {"input_tokens": 5, "output_tokens": 4}}),
        _ => json!({"candidates": [{"index": 0, "finishReason": "STOP", "content": {"role": "model", "parts": [
            {"text": "hmm", "thought": true},
            {"text": "hello"},
            {"functionCall": {"id": "call_1", "name": "look", "args": {}}, "thoughtSignature": SEAL},
        ]}}]}),
    }
    .to_string()
}

fn next_turn(client: &str, first: Option<&Value>) -> Value {
    let mut turns = vec![match client {
        "gemini" => json!({"role": "user", "parts": [{"text": "hi"}]}),
        _ => json!({"role": "user", "content": "hi"}),
    }];
    if let Some(answer) = first {
        match client {
            "openai_chat" => {
                let message = &answer["choices"][0]["message"];
                turns.push(message.clone());
                turns.push(json!({"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "done"}));
            }
            "openai_responses" => {
                let output = answer["output"].as_array().unwrap();
                turns.extend(output.iter().cloned());
                let call = output.iter().find(|item| item["type"] == "function_call");
                turns.push(json!({"type": "function_call_output", "call_id": call.unwrap()["call_id"], "output": "done"}));
            }
            "anthropic_messages" => {
                let content = answer["content"].as_array().unwrap();
                turns.push(json!({"role": "assistant", "content": content}));
                let call = content.iter().find(|block| block["type"] == "tool_use");
                turns.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.unwrap()["id"], "content": "done"}]}));
            }
            _ => {
                turns.push(answer["candidates"][0]["content"].clone());
                turns.push(json!({"role": "user", "parts": [{"functionResponse": {"id": "call_1", "name": "look", "response": {"output": "done"}}}]}));
            }
        }
    }
    match client {
        "openai_chat" => json!({"messages": turns}),
        "openai_responses" => json!({"input": turns}),
        "anthropic_messages" => json!({"max_tokens": 5000, "messages": turns}),
        _ => json!({"contents": turns}),
    }
}

async fn turn(soup: &Soup, client: &str, model: &str, body: &Value) -> (String, Value) {
    let mut body = body.clone();
    let path = match client {
        "openai_chat" => "/v1/chat/completions".to_owned(),
        "openai_responses" => "/v1/responses".to_owned(),
        "anthropic_messages" => "/v1/messages".to_owned(),
        _ => format!("/v1beta/models/{model}:generateContent"),
    };
    if client != "gemini" {
        body["model"] = model.into();
    }
    let text = serde_json::to_string_pretty(&body).unwrap();
    let response = soup.post(&path, text.clone()).await;
    let status = response.status();
    let answer = response.text().await.unwrap();
    assert_eq!(status, 200, "{client} {model}: {answer}");
    (text, serde_json::from_str(&answer).unwrap())
}

#[tokio::test]
async fn no_provider_sees_a_signature_from_another_format() {
    let mut mocks = Vec::new();
    for (format, _) in FORMATS {
        let answer = whole(200, "", &thinking_answer(format));
        mocks.push(Mock::new(vec![answer; 40]).await);
    }
    let ids = ["chat", "responses", "anthropic", "google"];
    let providers = FORMATS
        .iter()
        .zip(ids)
        .zip(&mocks)
        .map(|(((format, _), id), mock)| (id, provider(format, &mock.url, "")))
        .collect();
    let soup = Soup::with(providers, "", |_| {}).await;
    let model = |index: usize| format!("{}/{}", ids[index], FORMATS[index].1);

    for (own, (client, own_model)) in FORMATS.iter().enumerate() {
        for (start, (origin, _)) in FORMATS.iter().enumerate() {
            let first = next_turn(client, None);
            let (_, answer) = turn(&soup, client, &model(start), &first).await;
            let second = next_turn(client, Some(&answer));
            let (sent, _) = turn(&soup, client, &model(own), &second).await;
            let seen = mocks[own].requests().pop().unwrap();
            let seen = String::from_utf8(seen.body).unwrap();
            let case = format!("{client} from {origin}: {seen}");
            assert!(seen.contains("hello") && seen.contains("done"), "{case}");
            assert!(seen.contains("look"), "{case}");
            if own == start {
                assert_eq!(seen, sent.replace(&model(own), own_model), "{case}");
                assert_eq!(seen.contains(SEAL), *client != "openai_chat", "{case}");
                continue;
            }
            for foreign in ["soup-sig", "c291cC1zaWc6", SEAL, "rs_soup"] {
                assert!(!seen.contains(foreign), "{foreign}: {case}");
            }
            let packed: String = seen.split_whitespace().collect();
            for empty in ["ignature\":\"\"", "\"encrypted_content\":\"\""] {
                assert!(!packed.contains(empty), "{case}");
            }
            assert!(!packed.contains("\"type\":\"thinking\""), "{case}");
        }
    }
}

#[test]
fn the_quick_look_misses_nothing_that_would_be_removed() {
    use provider_soup::format::{Codec, anthropic, gemini, openai_chat, openai_responses};
    let codecs: [&dyn Codec; 4] = [
        &openai_chat::OpenaiChat,
        &openai_responses::OpenaiResponses,
        &anthropic::AnthropicMessages,
        &gemini::Gemini,
    ];
    let thinking = |block: &str| {
        format!(
            r#"{{"model":"claude-sonnet-4-5","messages":[{{"role":"assistant","content":[{block},{{"type":"text","text":"x"}}]}}]}}"#
        )
    };
    let contents = |signature: &str| {
        format!(
            r#"{{"contents":[{{"role":"model","parts":[{{"text":"x","thoughtSignature":"{signature}"}}]}}]}}"#
        )
    };
    for (codec, body) in [
        (0, r#"{"messages":[{"role":"assistant","reasoning_details":[{"type":"reasoning.text","signature":"soup\u002dsig:gemini:x"}]}]}"#.to_owned()),
        (1, r#"{"input":[{"type" : "reasoning", "id" : "rs_soup_1", "summary":[]}]}"#.to_owned()),
        (1, r#"{"input":[{"type":"reasoning","id":"rs_\u0073oup_1","summary":[]}]}"#.to_owned()),
        (1, r#"{"input":[{"type":"reasoning","id":"rs_1","encrypted_content":"soup-sig\u003Agemini:x"}]}"#.to_owned()),
        (2, thinking(r#"{"type" : "thinking" , "thinking" : "a", "signature" :  ""}"#)),
        (2, thinking(r#"{"thinking":"a","type":"thinking"}"#)),
        (2, thinking(r#"{"thinking":"a","type":"\u0074hinking"}"#)),
        (2, thinking(r#"{"type":"redacted_thinking" }"#)),
        (2, thinking(r#"{"type":"thinking","thinking":"a","signature":"soup-sig:gemini:x"}"#)),
        (3, contents("soup-sig:openai_chat:x")),
        (3, contents("c291cC1zaWc6Z2VtaW5pOg").replace("Z2VtaW5pOg", "b3BlbmFpX2NoYXQ6")),
        (3, contents("c291cC1zaWc6b3BlbmFpX2NoYXQ6").replace("c29", "\\u006329")),
    ] {
        let codec = codecs[codec];
        let mut value: Value = serde_json::from_str(&body).unwrap();
        let before = value.clone();
        codec.strip_foreign(&mut value);
        assert_ne!(value, before, "{body}");
        assert!(codec.may_hold_foreign(&body), "{body}");
    }
    let plain = r#"{"model":"claude-sonnet-4-5","thinking" : {"type":"enabled"},"text":"caf\u00e9 \u003cb\u003e"}"#;
    for codec in codecs {
        assert!(!codec.may_hold_foreign(plain));
    }
}

#[tokio::test]
async fn images_in_an_answer_reach_the_client() {
    let answer = r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"look"},{"inlineData":{"mimeType":"image/png","data":"UElDVFVSRQ=="}}]},"finishReason":"STOP"}]}"#;
    let mock = Mock::new(vec![
        whole(200, "", answer),
        vec![events(), send(format!("data: {answer}\n\n"))],
    ])
    .await;
    let soup = Soup::one("gemini", &mock).await;
    for stream in [false, true] {
        let text = soup.chat("p/m", stream).await.text().await.unwrap();
        assert!(text.contains("look"), "{text}");
        assert!(text.contains("UElDVFVSRQ=="), "{text}");
    }
}

#[tokio::test]
async fn message_rules_apply_converted_or_not() {
    let mock = Mock::new(vec![
        whole(200, "", CHAT_ANSWER),
        whole(200, "", CHAT_ANSWER),
    ])
    .await;
    let more = "[request]\nmessage_drop = [\"name\"]\nmessage_rename = { content = \"text\" }";
    let config = provider("openai_chat", &mock.url, more);
    let soup = Soup::with(vec![("p", config)], "", |_| {}).await;
    let body = r#"{"model":"p/m","messages":[{"role":"user","name":"n","content":"hi"}]}"#;
    soup.post("/v1/chat/completions", body).await;
    soup.messages("p/m", false).await;
    let seen = mock.requests();
    assert_eq!(
        seen[0].json()["messages"],
        json!([{"role": "user", "text": "hi"}])
    );
    let converted = &seen[1].json()["messages"][0];
    assert!(converted.get("text").is_some(), "{converted}");
    assert!(converted.get("content").is_none(), "{converted}");
}

#[tokio::test]
async fn tokens_are_counted_only_by_the_anthropic_api() {
    let mock = Mock::new(vec![whole(200, "", "{\"input_tokens\":12}")]).await;
    let more = "[request.defaults]\nmax_tokens = 5";
    let soup = Soup::with(
        vec![
            ("a", provider("anthropic_messages", &mock.url, more)),
            ("p", provider("openai_chat", &mock.url, "")),
        ],
        "",
        |_| {},
    )
    .await;
    let path = "/v1/messages/count_tokens";
    let body = r#"{"model":"a/m","messages":[]}"#;
    let response = soup.post(path, body).await;
    assert_eq!(response.text().await.unwrap(), "{\"input_tokens\":12}");
    let seen = &mock.requests()[0];
    assert!(seen.head.starts_with("post /v1/messages/count_tokens "));
    assert_eq!(seen.body, body.replace("a/m", "m").as_bytes());

    let response = soup.post(path, body.replace("a/m", "p/m")).await;
    assert_eq!(response.status(), 404);
    let answer: Value = response.json().await.unwrap();
    assert_eq!(answer["type"], "error");
    let message = answer["error"]["message"].as_str().unwrap();
    assert!(message.contains("cannot count tokens"), "{message}");
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
async fn a_whole_answer_in_the_same_format_is_not_changed() {
    let mock = Mock::new(vec![whole(200, "x-request-id: r1\r\n", CHAT_ANSWER)]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let response = soup.chat("p/m", false).await;
    assert_eq!(response.headers()["x-request-id"], "r1");
    assert_eq!(response.text().await.unwrap(), CHAT_ANSWER);
    assert_eq!(soup.app.stats()["p"].output_tokens, 3);
}

#[tokio::test]
async fn provider_rules_and_headers_apply() {
    let mock = Mock::new(vec![whole(200, "", CHAT_ANSWER)]).await;
    let more = "[headers]\nuser-agent = \"own/1\"\n[request]\ndrop = [\"store\"]\n[request.defaults]\nextra = true";
    let config = provider("openai_chat", &mock.url, more);
    let soup = Soup::with(vec![("p", config)], "", |_| {}).await;
    let body = r#"{"model":"p/a/b","store":true,"messages":[]}"#;
    soup.post("/v1/chat/completions", body).await;
    let seen = &mock.requests()[0];
    assert_eq!(
        String::from_utf8_lossy(&seen.body),
        r#"{"model":"a/b","messages":[],"extra":true}"#
    );
    assert!(seen.head.contains("user-agent: own/1"));
}

#[tokio::test]
async fn the_first_event_is_not_held_back() {
    let mock = Mock::new(vec![vec![
        events(),
        send(chat_delta("one")),
        Step::Sleep(1500),
        send(CHAT_END),
    ]])
    .await;
    let soup = Soup::one("openai_chat", &mock).await;
    let begun = Instant::now();
    let mut stream = soup.chat("p/m", true).await.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("one"));
    assert!(begun.elapsed() < Duration::from_millis(1000));
    while let Some(chunk) = stream.next().await {
        chunk.unwrap();
    }
    assert!(begun.elapsed() >= Duration::from_millis(1500));
}

#[tokio::test]
async fn other_formats_are_converted_both_ways() {
    let mock = Mock::new(vec![
        vec![events(), send(anthropic_stream("hello"))],
        whole(
            200,
            "",
            r#"{"id":"a1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":4}}"#,
        ),
        vec![events(), send(anthropic_stream("collected"))],
    ])
    .await;
    let soup = Soup::one("anthropic_messages", &mock).await;

    let body = r#"{"model":"p/m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}"#;
    let text = soup
        .client
        .post(format!("{}/v1/chat/completions", soup.url))
        .header("openai-beta", "x")
        .header("x-opencode-session", "s1")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(text.contains("\"content\":\"hello\""), "{text}");
    assert!(text.contains("\"prompt_tokens\":5"), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    let seen = &mock.requests()[0];
    assert!(seen.head.starts_with("post /v1/messages "));
    assert!(seen.head.contains("x-opencode-session: s1"));
    assert!(!seen.head.contains("openai-beta"));
    assert_eq!(seen.json()["model"], "m");
    assert_eq!(seen.json()["max_tokens"], 1234);

    for wanted in ["hello", "collected"] {
        let answer: Value = soup.chat("p/m", false).await.json().await.unwrap();
        assert_eq!(answer["choices"][0]["message"]["content"], wanted);
        assert_eq!(answer["usage"]["completion_tokens"], 4);
    }
    assert_eq!(soup.app.stats()["p"].output_tokens, 12);
}

#[tokio::test]
async fn a_models_own_format_wins_over_the_providers() {
    let mock = Mock::new(vec![vec![events(), send(anthropic_stream("hello"))]]).await;
    let text = format!(
        "name = \"T\"\nkind = \"local\"\nwebsite = \"w\"\ndocs = \"d\"\nformat = \"openai_chat\"\nbase_url = \"{}\"\npath = \"/special\"\nauth = {{ type = \"none\" }}\n[[models.known]]\nid = \"m\"\nformat = \"anthropic_messages\"\n",
        mock.url
    );
    let config = ProviderConfig::parse("p", &text).unwrap();
    let soup = Soup::with(vec![("p", config)], "", |_| {}).await;
    let text = soup.messages("p/m", true).await.text().await.unwrap();
    assert_eq!(text, anthropic_stream("hello"));
    assert!(mock.requests()[0].head.starts_with("post /messages "));
}

#[tokio::test]
async fn a_whole_answer_to_a_stream_request_is_streamed() {
    let mock = Mock::new(vec![whole(200, "", CHAT_ANSWER)]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let text = soup.chat("p/m", true).await.text().await.unwrap();
    assert!(text.contains("\"content\":\"hello\""), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
}

#[tokio::test]
async fn gemini_requests_carry_the_model_in_the_address() {
    let one = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "one"}]}, "index": 0}]});
    let two = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "two"}]}, "finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5}});
    let stream = format!("data: {one}\r\n\r\ndata: {two}\r\n\r\n");
    let reply = vec![events(), send(stream.clone())];
    let chat = vec![events(), send(chat_delta("hello")), send(CHAT_END)];
    let mock = Mock::new(vec![reply.clone(), reply, whole(200, "", &two.to_string())]).await;
    let other = Mock::new(vec![chat]).await;
    let soup = Soup::with(
        vec![
            ("g", provider("gemini", &mock.url, "")),
            ("p", provider("openai_chat", &other.url, "")),
        ],
        "",
        |_| {},
    )
    .await;
    let body = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"odd":1.0}"#;
    let path = "/v1beta/models/g/m:streamGenerateContent";

    let passed = soup.post(&format!("{path}?alt=sse"), body).await;
    assert_eq!(passed.text().await.unwrap(), stream);
    let seen = &mock.requests()[0];
    assert!(
        seen.head
            .starts_with("post /v1/models/m:streamgeneratecontent?alt=sse"),
        "{}",
        seen.head
    );
    assert_eq!(seen.body, body.as_bytes());

    let array: Value = soup.post(path, body).await.json().await.unwrap();
    assert_eq!(array, json!([one, two]));
    let whole = soup.post("/v1beta/models/g/m:generateContent", body).await;
    assert_eq!(whole.json::<Value>().await.unwrap(), two);

    let plain = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
    let path = "/v1beta/models/p%2Fm:streamGenerateContent";
    let array: Value = soup.post(path, plain).await.json().await.unwrap();
    assert!(array.to_string().contains("hello"), "{array}");
    let unknown = soup.post("/v1beta/models/g/m:countTokens", body).await;
    assert_eq!(unknown.status(), 404);
}

#[tokio::test]
async fn silence_is_filled_with_comments_only_between_events() {
    let delta = chat_delta("one");
    let (left, right) = delta.split_at(20);
    let mock = Mock::new(vec![vec![
        Step::Sleep(250),
        events(),
        send(left),
        Step::Sleep(250),
        send(right),
        Step::Sleep(250),
        send(CHAT_END),
    ]])
    .await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.keep_alive = Duration::from_millis(100);
    })
    .await;
    let text = soup.chat("p/m", true).await.text().await.unwrap();
    let note = ": keep-alive\n\n";
    let wanted = without_usage(&format!("{delta}{CHAT_END}"));
    assert_eq!(text.replace(note, ""), wanted);
    let (before, after) = text.split_once(&delta).unwrap();
    assert!(before.matches(note).count() >= 2, "{text}");
    assert!(after.starts_with(note), "{text}");
}

#[tokio::test]
async fn a_failure_after_the_comments_began_is_sent_in_the_stream() {
    let refusal = whole(400, "", r#"{"error":{"message":"no such thing"}}"#);
    let slow: Vec<_> = [Step::Sleep(200)].into_iter().chain(refusal).collect();
    let mock = Mock::new(vec![slow; 4]).await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.keep_alive = Duration::from_millis(50);
    })
    .await;
    let text = soup.chat("p/m", true).await.text().await.unwrap();
    assert!(text.starts_with(": keep-alive\n\n"), "{text}");
    assert!(text.contains("no such thing"), "{text}");
    let text = soup.messages("p/m", true).await.text().await.unwrap();
    assert!(text.contains("event: error\n"), "{text}");
}

#[tokio::test]
async fn a_client_that_leaves_cancels_the_request() {
    let mock = Mock::new(vec![
        vec![Step::Hold],
        vec![events(), send(chat_delta("one")), Step::Hold],
    ])
    .await;
    let soup = Soup::one("openai_chat", &mock).await;
    let waiting = timeout(Duration::from_millis(300), soup.chat("p/m", false)).await;
    assert!(waiting.is_err());
    let dropped = || timeout(Duration::from_secs(3), mock.dropped.notified());
    dropped().await.expect("cancelled before the answer");

    let mut stream = soup.chat("p/m", true).await.bytes_stream();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    dropped().await.expect("cancelled during the answer");
    assert_eq!(soup.app.stats()["p"].failures, 0);
}

#[tokio::test]
async fn a_cut_answer_ends_with_an_error_in_the_clients_format() {
    let half = "data: {\"id\":\"c1\",\"cho";
    let cut = vec![chunked_events(), chunk(&chat_delta("one")), chunk(half)];
    let ended = vec![events(), send(chat_delta("one"))];
    let mock = Mock::new(vec![cut.clone(), cut, ended]).await;
    let soup = Soup::one("openai_chat", &mock).await;

    let text = soup.chat("p/m", true).await.text().await.unwrap();
    let rest = text
        .strip_prefix(&chat_delta("one"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(!rest.contains(half), "{text}");
    assert!(rest.contains("\"error\""), "{text}");

    let text = soup.messages("p/m", true).await.text().await.unwrap();
    assert!(text.contains("one"), "{text}");
    assert!(text.contains("event: error\n"), "{text}");

    let text = soup.chat("p/m", true).await.text().await.unwrap();
    assert!(text.contains("\"error\""), "{text}");
    let stats = &soup.app.stats()["p"];
    assert_eq!((stats.requests, stats.failures), (3, 3));
}

#[tokio::test]
async fn a_silent_provider_is_given_up() {
    let mock = Mock::new(vec![
        vec![events(), send(chat_delta("one")), Step::Hold],
        vec![Step::Hold],
    ])
    .await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.silence = Duration::from_millis(200);
        app.limits.answer = Duration::from_millis(200);
    })
    .await;
    let text = soup.chat("p/m", true).await.text().await.unwrap();
    assert!(text.contains("did not answer in time"), "{text}");
    let response = soup.chat("p/m", false).await;
    assert_eq!(response.status(), 504);
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn a_refusal_is_passed_on_and_not_repeated() {
    let own = format!(r#"{{"error":{{"message":"bad key {KEY}","type":"x","odd":1.50}}}}"#);
    let mock = Mock::new(vec![whole(401, "", &own), whole(422, "", &own)]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let response = soup.chat("p/m", true).await;
    assert_eq!(response.status(), 401);
    assert_eq!(response.text().await.unwrap(), own.replace(KEY, "[key]"));

    let response = soup.messages("p/m", false).await;
    assert_eq!(response.status(), 422);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["type"], "error");
    assert!(!body.to_string().contains(KEY), "{body}");
    assert_eq!(mock.requests().len(), 2);
    let last = soup.app.stats()["p"].last_error.clone().unwrap();
    assert!(last.starts_with("422: ") && !last.contains(KEY), "{last}");
}

#[tokio::test]
async fn transient_failures_are_retried_a_few_times() {
    let busy = |wait: &str| {
        let headers = format!("retry-after: {wait}\r\n");
        whole(429, &headers, r#"{"error":{"message":"slow down"}}"#)
    };
    let down = || whole(503, "", r#"{"error":{"message":"down"}}"#);
    let mock = Mock::new(vec![
        busy("1"),
        whole(200, "", CHAT_ANSWER),
        busy("60"),
        down(),
        down(),
        down(),
    ])
    .await;
    let soup = Soup::one("openai_chat", &mock).await;
    let begun = Instant::now();
    assert_eq!(soup.chat("p/m", false).await.status(), 200);
    assert!(begun.elapsed() >= Duration::from_secs(1));
    assert_eq!(mock.requests().len(), 2);

    let response = soup.chat("p/m", false).await;
    assert_eq!(response.status(), 429);
    assert_eq!(response.headers()["retry-after"], "60");
    assert_eq!(mock.requests().len(), 3);

    assert_eq!(soup.chat("p/m", true).await.status(), 503);
    assert_eq!(mock.requests().len(), 6);
}

#[tokio::test]
async fn a_fallback_is_used_only_for_transient_failures_before_output() {
    let overloaded = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n";
    let first = Mock::new(vec![
        whole(503, "", "{}"),
        vec![events(), send(overloaded)],
        whole(
            400,
            "",
            r#"{"type":"error","error":{"type":"x","message":"bad"}}"#,
        ),
        vec![
            events(),
            send(
                anthropic_stream("half")
                    .split("event: content_block_stop")
                    .next()
                    .unwrap(),
            ),
            send(overloaded),
        ],
    ])
    .await;
    let good = || vec![events(), send(chat_delta("second")), send(CHAT_END)];
    let second = Mock::new(vec![good(), good(), good(), good()]).await;
    let soup = Soup::with(
        vec![
            ("a", provider("anthropic_messages", &first.url, "")),
            ("b", provider("openai_chat", &second.url, "")),
        ],
        "[aliases]\nfast = [\"a/m\", \"b/m\"]\n",
        |_| {},
    )
    .await;
    for _ in 0..2 {
        let text = soup.chat("fast", true).await.text().await.unwrap();
        assert!(text.contains("second"), "{text}");
        assert!(!text.contains("error"), "{text}");
    }
    assert_eq!(first.requests().len(), 2);

    assert_eq!(soup.chat("fast", true).await.status(), 400);
    let text = soup.chat("fast", true).await.text().await.unwrap();
    assert!(
        text.contains("half") && text.contains("verloaded"),
        "{text}"
    );
    assert!(!text.contains("second"), "{text}");
    assert_eq!(second.requests().len(), 2);
}

#[tokio::test]
async fn a_provider_that_cannot_be_reached_is_reported() {
    let free = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", free.local_addr().unwrap());
    drop(free);
    let config = provider("openai_chat", &url, "");
    let soup = Soup::with(vec![("p", config)], "", |_| {}).await;
    let response = soup.chat("p/m", false).await;
    assert_eq!(response.status(), 502);
    let text = response.text().await.unwrap();
    assert!(text.contains("Could not reach Test"), "{text}");
    assert_eq!(soup.app.stats()["p"].requests, 3);
}

#[tokio::test]
async fn redirects_are_not_followed() {
    let other = Mock::new(vec![]).await;
    let headers = format!("location: {}/v1/chat/completions\r\n", other.url);
    let mock = Mock::new(vec![whole(307, &headers, "{}")]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    assert_eq!(soup.chat("p/m", false).await.status(), 400);
    assert!(other.requests().is_empty());
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
async fn bad_requests_are_explained_in_the_clients_format() {
    let mock = Mock::new(vec![]).await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "", |app| app.limits.body = 1000).await;
    for (path, body, status) in [
        ("/v1/messages", "{\"model\":", 400),
        ("/v1/messages", "[]", 400),
        ("/v1/messages", "{}", 400),
        ("/v1/messages", "{\"model\":7}", 400),
        ("/v1/messages", "{\"model\":\"nobody/m\"}", 404),
        ("/v1/messages", "{\"model\":\"p/\"}", 404),
        ("/v1/chat/completions", "nonsense", 400),
        ("/v1/responses", "nonsense", 400),
        ("/v1beta/models/p/m:generateContent", "nonsense", 400),
        ("/v1/other", "{}", 404),
        ("/health", "{}", 405),
    ] {
        let response = soup.post(path, body).await;
        assert_eq!(response.status(), status, "{path} {body}");
        let answer: Value = response.json().await.unwrap();
        assert!(answer["error"]["message"].is_string(), "{answer}");
        if path == "/v1/messages" {
            assert_eq!(answer["type"], "error");
        }
    }
    let large = format!("{{\"model\":\"p/m\",\"x\":\"{}\"}}", "a".repeat(1500));
    let response = soup.post("/v1/messages", large).await;
    assert_eq!(response.status(), 413);
    let packed = soup.client.post(format!("{}/v1/messages", soup.url));
    let packed = packed.header("content-encoding", "zstd").body("x");
    assert_eq!(packed.send().await.unwrap().status(), 415);
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn large_images_are_allowed() {
    let mock = Mock::new(vec![whole(200, "", CHAT_ANSWER)]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let image = "A".repeat(30 * 1024 * 1024);
    let body = format!("{{\"model\":\"p/m\",\"image\":\"{image}\"}}");
    let response = soup.post("/v1/chat/completions", body).await;
    assert_eq!(response.status(), 200);
    assert!(mock.requests()[0].body.len() > image.len());
}

#[tokio::test]
async fn only_local_names_and_our_own_page_are_let_in() {
    let mock = Mock::new(vec![]).await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "hosts = [\"soup.lan\"]", |_| {}).await;
    let get = async |headers: &str| {
        let reply = soup
            .raw(&format!(
                "GET /health HTTP/1.1\r\nconnection: close\r\n{headers}\r\n"
            ))
            .await;
        reply[9..12].to_owned()
    };
    for host in [
        "localhost",
        "LocalHost:8790",
        "127.0.0.1:8790",
        "192.168.1.4",
        "[::1]",
        "[::1]:8790",
        "soup.lan:8790",
        "SOUP.LAN",
    ] {
        let status = get(&format!("host: {host}\r\n")).await;
        assert_eq!(status, "200", "{host}");
    }
    for host in [
        "evil.com",
        "evil.com:8790",
        "localhost.evil.com",
        "127.0.0.1.evil.com",
        "127.0.0.1@evil.com",
        "soup.lan.evil.com",
        "[::1].evil.com",
        "[evil.com]",
        "::1",
        "",
    ] {
        let status = get(&format!("host: {host}\r\n")).await;
        assert!(status == "403" || status == "400", "{host}: {status}");
    }
    assert_eq!(get("host: localhost\r\nhost: evil.com\r\n").await, "403");
    assert_ne!(get("").await, "200");
    let absolute =
        "GET http://evil.com/health HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n";
    assert_eq!(&soup.raw(absolute).await[9..12], "403");

    let post = async |host: &str, origin: &str| {
        let reply = soup
            .raw(&format!(
                "POST /v1/messages HTTP/1.1\r\nhost: {host}\r\n{origin}connection: close\r\ncontent-length: 2\r\n\r\n{{}}"
            ))
            .await;
        assert!(!reply.to_lowercase().contains("access-control"), "{reply}");
        reply[9..12].to_owned()
    };
    for (host, origin) in [
        ("localhost:8790", ""),
        ("localhost:8790", "origin: http://localhost:8790\r\n"),
        ("[::1]:8790", "origin: http://[::1]:8790\r\n"),
        ("soup.lan", "origin: https://soup.lan\r\n"),
    ] {
        assert_eq!(post(host, origin).await, "400", "{host} {origin}");
    }
    for (host, origin) in [
        ("evil.com", "origin: http://evil.com\r\n"),
        ("localhost:8790", "origin: null\r\n"),
        ("localhost:8790", "origin: \r\n"),
        ("localhost:8790", "origin: https://evil.com\r\n"),
        ("localhost:8790", "origin: http://localhost:3000\r\n"),
        ("localhost:8790", "origin: http://localhost\r\n"),
        ("localhost:8790", "origin: http://127.0.0.1:8790\r\n"),
        (
            "localhost:8790",
            "origin: http://localhost:8790.evil.com\r\n",
        ),
        (
            "localhost:8790",
            "origin: http://localhost:8790\r\norigin: null\r\n",
        ),
    ] {
        assert_eq!(post(host, origin).await, "403", "{host} {origin}");
    }
    let preflight = "OPTIONS /v1/messages HTTP/1.1\r\nhost: localhost\r\norigin: https://evil.com\r\naccess-control-request-method: POST\r\nconnection: close\r\n\r\n";
    let reply = soup.raw(preflight).await.to_lowercase();
    assert!(reply.contains(" 403 ") && !reply.contains("access-control"));
}

#[tokio::test]
async fn one_connection_serves_several_requests() {
    let mock = Mock::new(vec![]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let one = "GET /health HTTP/1.1\r\nhost: localhost\r\n\r\n";
    let last = "GET /health HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n";
    let reply = soup.raw(&format!("{one}{one}{last}")).await;
    assert_eq!(reply.matches("\"status\":\"ok\"").count(), 3, "{reply}");
}

#[tokio::test]
async fn the_page_and_the_model_list_are_served() {
    let mock = Mock::new(vec![]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let get = async |path: &str| {
        let request = soup.client.get(format!("{}{path}", soup.url));
        request.send().await.unwrap()
    };
    let page = get("/").await;
    assert_eq!(page.status(), 200);
    assert!(!page.text().await.unwrap().contains(KEY));
    let models: Value = get("/v1/models").await.json().await.unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "p/m");
    assert_eq!(models["data"][0]["owned_by"], "p");
    assert_eq!(models["data"][0]["max_output_tokens"], 1234);
    assert!(models["data"][0].get("context_window").is_none());

    let slashes = "[[models.known]]\nid = \"org/deep\"\nname = \"Deep\"\ncontext_window = 9\n";
    let config = provider("openai_chat", &mock.url, slashes);
    let soup = Soup::with(vec![("p", config)], "", |_| {}).await;
    let get = async |path: &str| {
        let request = soup.client.get(format!("{}{path}", soup.url));
        request.send().await.unwrap()
    };
    for path in ["/v1/models/p/org/deep", "/v1/models/p%2Forg%2Fdeep"] {
        let model: Value = get(path).await.json().await.unwrap();
        assert_eq!(
            (&model["id"], &model["context_window"]),
            (&json!("p/org/deep"), &json!(9))
        );
    }
    assert_eq!(get("/v1/models/p/none").await.status(), 404);
    let deep = json!({
        "name": "models/p/org/deep",
        "displayName": "Deep",
        "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
        "inputTokenLimit": 9,
    });
    let models: Value = get("/v1beta/models").await.json().await.unwrap();
    assert_eq!(models["models"][1], deep);
    let model = get("/v1beta/models/p/org/deep").await;
    assert_eq!(model.json::<Value>().await.unwrap(), deep);
    assert_eq!(get("/v1beta/models/p/none").await.status(), 404);
}

const FORMATS_AND_PATHS: [(&str, &str); 4] = [
    ("openai_chat", "/v1/chat/completions"),
    ("openai_responses", "/v1/responses"),
    ("anthropic_messages", "/v1/messages"),
    ("gemini", "/v1beta/models/p/m:streamGenerateContent?alt=sse"),
];

const ESCAPED_KEYS: [&str; 4] = [
    "sk-very-secret",
    "sk\\u002dvery-secret",
    "\\u0073k-very\\u002Dsecret",
    "{\\\"key\\\":\\\"sk\\\\u002dvery-secret\\\"}",
];

fn plain(text: &str) -> String {
    let mut text = text.replace('\\', "");
    for (code, letter) in [("u002d", "-"), ("u002D", "-"), ("u0073", "s")] {
        text = text.replace(code, letter);
    }
    text
}

#[tokio::test]
async fn an_echoed_key_is_taken_out_of_every_refusal() {
    for (format, path) in FORMATS_AND_PATHS {
        for key in ESCAPED_KEYS {
            let body = format!(
                "{{\"error\":{{\"message\":\"bad {key}\",\"type\":\"{key}\",\"code\":\"{key}\",\"status\":\"{key}\",\"more\":[{{\"{key}\":\"{key}\"}}]}},\"odd\":  1.50}}"
            );
            let mock = Mock::new(vec![whole(401, "", &body), whole(401, "", &body)]).await;
            let soup = Soup::one(format, &mock).await;
            let ask = r#"{"model":"p/m","stream":true,"input":"x","messages":[],"contents":[]}"#;
            let same = soup.post(path, ask).await;
            assert_eq!(same.status(), 401, "{format}");
            let same = same.text().await.unwrap();
            assert!(serde_json::from_str::<Value>(&same).is_ok(), "{same}");
            assert!(same.ends_with("\"odd\":  1.50}"), "{same}");
            let other = if format == "anthropic_messages" {
                soup.chat("p/m", false).await
            } else {
                soup.messages("p/m", false).await
            };
            let other = other.text().await.unwrap();
            let last = soup.app.stats()["p"].last_error.clone().unwrap();
            for text in [same, other, last] {
                assert!(!plain(&text).contains(KEY), "{format} {key}: {text}");
                assert!(text.contains("[key]"), "{format} {key}: {text}");
            }
        }
    }
}

#[tokio::test]
async fn an_echoed_key_is_taken_out_of_a_failure_in_the_stream() {
    let anthropic = anthropic_stream("one sk-very-secret");
    let anthropic = &anthropic[..anthropic.find("event: content_block_stop").unwrap()];
    let begun = "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"r\",\"error\":null,\"note\":\"sk-very-secret\"}}\n\n";
    let part = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"sk-very-secret\"}]},\"index\":0}]}\n\n";
    let chat = chat_delta("one sk-very-secret");
    for key in ESCAPED_KEYS {
        let error = format!("{{\"message\":\"bad {key}\",\"type\":\"{key}\",\"code\":\"{key}\"}}");
        for ((format, path), (good, bad)) in FORMATS_AND_PATHS.into_iter().zip([
            (chat.as_str(), format!("data: {{\"error\":{error}}}\n\n")),
            (
                begun,
                format!("event: response.failed\ndata: {{\"type\":\"response.failed\",\"sequence_number\":1,\"response\":{{\"id\":\"r\",\"status\":\"failed\",\"error\":{error}}}}}\n\n"),
            ),
            (
                anthropic,
                format!(": note {key}\nevent: error\ndata: {{\"type\":\"error\",\"error\":{error}}}\n\n"),
            ),
            (part, format!("data: {{\"error\":{error}}}\n\n")),
        ]) {
            let mock = Mock::new(vec![vec![
                events(),
                send(good),
                Step::Sleep(20),
                send(&bad[..bad.len() / 2]),
                Step::Sleep(20),
                send(&bad[bad.len() / 2..]),
            ]])
            .await;
            let soup = Soup::one(format, &mock).await;
            let ask = r#"{"model":"p/m","stream":true,"input":"x","messages":[],"contents":[]}"#;
            let text = soup.post(path, ask).await.text().await.unwrap();
            let rest = text.strip_prefix(good).unwrap_or_else(|| panic!("{text}"));
            assert!(!plain(rest).contains(KEY), "{format} {key}: {rest}");
            assert!(rest.contains("[key]"), "{format} {key}: {rest}");
            let last = soup.app.stats()["p"].last_error.clone().unwrap();
            assert!(!plain(&last).contains(KEY), "{format} {key}: {last}");
        }
    }
}

#[tokio::test]
async fn a_provider_cannot_fill_the_memory() {
    let comments = ": x\n".repeat(50_000);
    let deltas = chat_delta("more").repeat(1000);
    let endless = |text: String| vec![events(), send(text), Step::Hold];
    let mock = Mock::new(vec![
        endless(format!("event: x\n{comments}")),
        endless(comments.clone()),
        endless(deltas.clone()),
        endless(format!("{}event: x\n{comments}", chat_delta("one"))),
    ])
    .await;
    let config = provider("openai_chat", &mock.url, "");
    let soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.body = 100_000;
        app.limits.retries = 0;
    })
    .await;
    for stream in [true, true, false] {
        let answer = timeout(Duration::from_secs(5), soup.chat("p/m", stream)).await;
        let answer = answer.expect("the answer is cut off");
        assert_eq!(answer.status(), 502);
        assert!(answer.text().await.unwrap().contains("too large"));
    }
    let text = soup.chat("p/m", true).await.text();
    let text = timeout(Duration::from_secs(5), text)
        .await
        .unwrap()
        .unwrap();
    assert!(text.contains("too large") && text.len() < 10_000, "{text}");
}

#[tokio::test]
async fn a_proxy_is_not_used_for_this_computer() {
    let proxy = Mock::new(vec![]).await;
    let mock = Mock::new(vec![whole(200, "", CHAT_ANSWER)]).await;
    let config = provider("openai_chat", &mock.url, "");
    let away = provider("openai_chat", "http://soup.invalid", "");
    let through = reqwest::Proxy::all(&proxy.url).unwrap();
    let soup = Soup::with(vec![("p", config), ("away", away)], "", |app| {
        app.client = reqwest::Client::builder().proxy(through).build().unwrap();
        app.limits.retries = 0;
    })
    .await;
    assert_eq!(soup.chat("p/m", false).await.status(), 200);
    assert!(proxy.requests().is_empty());
    soup.chat("away/m", false).await;
    assert_eq!(proxy.requests().len(), 1);
}

#[tokio::test]
async fn other_web_pages_can_only_open_the_page() {
    let mock = Mock::new(vec![]).await;
    let soup = Soup::one("openai_chat", &mock).await;
    let status = async |path: &str, sent: &[(&str, &str)]| {
        let mut request = soup.client.get(format!("{}{path}", soup.url));
        for (name, value) in sent {
            request = request.header(*name, *value);
        }
        request.send().await.unwrap().status().as_u16()
    };
    let opened = [
        ("sec-fetch-mode", "navigate"),
        ("sec-fetch-dest", "document"),
    ];
    for site in ["cross-site", "same-site"] {
        let site = ("sec-fetch-site", site);
        for path in [
            "/v1/models/p/m",
            "/v1/models/p/none",
            "/health",
            "/none",
            "/",
        ] {
            assert_eq!(status(path, &[site]).await, 403, "{path}");
            let object = [site, opened[0], ("sec-fetch-dest", "object")];
            assert_eq!(status(path, &object).await, 403, "{path}");
        }
        assert_eq!(status("/", &[site, opened[0], opened[1]]).await, 200);
        let model = status("/v1/models/p/m", &[site, opened[0], opened[1]]).await;
        assert_eq!(model, 403);
    }
    for site in ["same-origin", "none"] {
        assert_eq!(
            status("/v1/models/p/m", &[("sec-fetch-site", site)]).await,
            200
        );
    }
    assert_eq!(status("/v1/models/p/m", &[]).await, 200);
}

#[tokio::test]
async fn providers_that_cannot_list_their_models_are_named() {
    let good = Mock::new(vec![whole(200, "", r#"{"data":[{"id":"a"}]}"#)]).await;
    let bad = Mock::new(vec![whole(401, "", "{}")]).await;
    let lists = "[models]\nlist_path = \"/models\"";
    let soup = Soup::with(
        vec![
            ("good", provider("openai_chat", &good.url, lists)),
            ("p", provider("openai_chat", &bad.url, lists)),
        ],
        "",
        |_| {},
    )
    .await;
    let get = async || {
        let request = soup.client.get(format!("{}/v1/models", soup.url));
        let answer = request.send().await.unwrap();
        answer.json::<Value>().await.unwrap()
    };
    let listed = get().await;
    assert_eq!(listed["data"].as_array().unwrap().len(), 3);
    assert_eq!(
        listed["unavailable"],
        json!([{"provider": "p", "message": "Test refused the key (401)."}])
    );
    soup.app.credentials.remove("p").unwrap();
    assert!(get().await.get("unavailable").is_none());
}

#[tokio::test]
async fn the_page_does_not_wait_for_a_slow_provider() {
    let slow = Mock::new(vec![vec![Step::Sleep(4000)]]).await;
    let lists = "[models]\nlist_path = \"/models\"";
    let config = provider("openai_chat", &slow.url, lists);
    let soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.page = Duration::from_millis(200);
    })
    .await;
    let begun = Instant::now();
    let page = soup.client.get(&soup.url).send().await.unwrap();
    assert!(page.text().await.unwrap().contains("p/m"));
    assert!(begun.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn a_config_file_broken_later_stops_nothing() {
    let answers = (0..2).map(|_| whole(200, "", CHAT_ANSWER)).collect();
    let mock = Mock::new(answers).await;
    let config = provider("openai_chat", &mock.url, "");
    let settings = "hosts = [\"soup.lan\"]\n[aliases]\nfast = \"p/m\"\n";
    let soup = Soup::with(vec![("p", config)], settings, |_| {}).await;
    let named = "GET /health HTTP/1.1\r\nhost: soup.lan\r\nconnection: close\r\n\r\n";
    assert!(soup.raw(named).await.starts_with("HTTP/1.1 200"));
    fs::write(soup.folder.join("config.toml"), "hosts = 3").unwrap();
    assert_eq!(soup.chat("p/m", false).await.status(), 200);
    assert_eq!(soup.chat("fast", false).await.status(), 200);
    assert!(soup.raw(named).await.starts_with("HTTP/1.1 200"));
    let missing = soup.chat("slow", false).await;
    assert_eq!(missing.status(), 404);
    assert!(missing.text().await.unwrap().contains("config.toml"));
}

#[tokio::test]
async fn a_running_answer_finishes_during_shutdown() {
    let mock = Mock::new(vec![vec![
        events(),
        send(chat_delta("one")),
        Step::Sleep(500),
        send(CHAT_END),
    ]])
    .await;
    let mut soup = Soup::one("openai_chat", &mock).await;
    soup.client
        .get(format!("{}/health", soup.url))
        .send()
        .await
        .unwrap();
    let mut stream = soup.chat("p/m", true).await.bytes_stream();
    stream.next().await.unwrap().unwrap();
    soup.stop.take().unwrap().send(()).unwrap();
    let mut rest = Vec::new();
    while let Some(chunk) = stream.next().await {
        rest.extend_from_slice(&chunk.unwrap());
    }
    assert!(String::from_utf8(rest).unwrap().ends_with("[DONE]\n\n"));
    let result = timeout(Duration::from_secs(3), &mut soup.running).await;
    result.unwrap().unwrap().unwrap();
    assert!(TcpStream::connect(soup.address()).await.is_err());
}

#[tokio::test]
async fn an_endless_answer_is_ended_after_the_grace_time() {
    let mock = Mock::new(vec![vec![events(), send(chat_delta("one")), Step::Hold]]).await;
    let config = provider("openai_chat", &mock.url, "");
    let mut soup = Soup::with(vec![("p", config)], "", |app| {
        app.limits.shutdown = Duration::from_millis(200);
    })
    .await;
    let response = soup.chat("p/m", true).await;
    soup.stop.take().unwrap().send(()).unwrap();
    let text = response.text().await.unwrap();
    assert!(text.contains("stopping"), "{text}");
    let result = timeout(Duration::from_secs(3), &mut soup.running).await;
    result.unwrap().unwrap().unwrap();
}

#[tokio::test]
async fn a_broken_config_file_stops_the_start() {
    let mock = Mock::new(vec![]).await;
    let config = provider("openai_chat", &mock.url, "");
    let mut soup = Soup::with(vec![("p", config)], "[aliases]\nfast = 3\n", |_| {}).await;
    let error = (&mut soup.running).await.unwrap().unwrap_err();
    assert!(error.to_string().contains("config.toml"), "{error}");
}
