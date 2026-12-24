use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use provider_soup::config::ProviderConfig;
use provider_soup::credentials::Credentials;
use provider_soup::registry::Registry;
use provider_soup::server::{App, serve};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;

const FILES: [(&str, &str); 2] = [
    (
        "opencode-go",
        include_str!("../providers/opencode-go/provider.toml"),
    ),
    (
        "opencode-zen",
        include_str!("../providers/opencode-zen/provider.toml"),
    ),
];

#[derive(Clone, Default)]
struct OpenCode {
    seen: Arc<Mutex<Vec<Option<String>>>>,
    busy: Arc<AtomicUsize>,
}

async fn reply(State(mock): State<OpenCode>, request: Request) -> Response {
    let session = request.headers().get("x-opencode-session");
    let session = session.map(|id| id.to_str().unwrap().to_owned());
    mock.seen.lock().unwrap().push(session.clone());
    if session.is_none_or(|id| id.is_empty()) {
        let error = json!({"type": "error", "error": {
            "type": "MissingSessionID",
            "message": "Request is missing x-opencode-session and cannot be routed efficiently.",
        }});
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    let left = mock
        .busy
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
            left.checked_sub(1)
        });
    if left.is_ok() {
        let error = json!({"error": {"message": "overloaded"}});
        return (StatusCode::SERVICE_UNAVAILABLE, Json(error)).into_response();
    }
    Json(json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hello"}}],
    }))
    .into_response()
}

struct Soup {
    mock: OpenCode,
    url: String,
    folder: PathBuf,
}

impl Drop for Soup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

async fn listen() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    (listener, url)
}

impl Soup {
    async fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("session-{}-{next}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("config.toml"), "price_updates = false\n").unwrap();

        let mock = OpenCode::default();
        let (listener, provider) = listen().await;
        let routes = Router::new().fallback(reply).with_state(mock.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await });

        let credentials = Credentials::open(folder.join("credentials.toml")).unwrap();
        let mut registry = Registry::default();
        let plain = FILES[0].1.replace("session_header", "#");
        for (id, file) in FILES.into_iter().chain([("other", plain.as_str())]) {
            let file = file
                .replace("https://opencode.ai/inference", &provider)
                .replace("\"subscription\"", "\"local\"")
                .replace("\"gateway\"", "\"local\"");
            let config = ProviderConfig::parse(id, &file).unwrap();
            credentials.set_key(id, "sk-test").unwrap();
            registry.insert(id, config);
        }
        let mut app = App::new(registry, credentials);
        app.limits.retry_wait = Duration::from_millis(5);
        let (listener, url) = listen().await;
        tokio::spawn(async move { serve(listener, app, std::future::pending()).await });
        Self { mock, url, folder }
    }

    async fn send(&self, path: &str, headers: &[(&str, &str)], body: &Value) -> (u16, String) {
        let mut request = reqwest::Client::new().post(format!("{}{path}", self.url));
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let answer = request.body(body.to_string()).send().await.unwrap();
        (answer.status().as_u16(), answer.text().await.unwrap())
    }

    async fn session(&self, path: &str, headers: &[(&str, &str)], body: &Value) -> String {
        let (status, text) = self.send(path, headers, body).await;
        assert_eq!(status, 200, "{text}");
        let seen = self.mock.seen.lock().unwrap();
        seen.last().unwrap().clone().unwrap()
    }

    async fn chat(&self, headers: &[(&str, &str)], messages: Value) -> String {
        let body = json!({"model": "opencode-go/m", "messages": messages});
        self.session("/v1/chat/completions", headers, &body).await
    }
}

fn is_opaque(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn opening() -> Value {
    json!([
        {"role": "system", "content": "You help Ada."},
        {"role": "user", "content": "Plan my week"},
    ])
}

#[tokio::test]
async fn a_provider_that_needs_a_session_gets_one_from_a_client_without_any() {
    let soup = Soup::new().await;
    for (provider, _) in FILES {
        let body = json!({"model": format!("{provider}/m"), "messages": opening()});
        let id = soup.session("/v1/chat/completions", &[], &body).await;
        assert!(is_opaque(&id), "{id}");
    }
}

#[tokio::test]
async fn a_provider_that_did_not_ask_gets_no_session() {
    let soup = Soup::new().await;
    let body = json!({"model": "other/m", "messages": opening(), "prompt_cache_key": "k"});
    let headers = [("x-session-id", "s"), ("session-id", "s")];
    let (status, text) = soup.send("/v1/chat/completions", &headers, &body).await;
    assert_eq!(status, 400);
    assert!(text.contains("MissingSessionID"), "{text}");
}

#[tokio::test]
async fn the_id_stays_while_a_conversation_grows() {
    let soup = Soup::new().await;
    let first = soup.chat(&[], opening()).await;
    let mut longer = opening();
    let more = json!([
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "done"},
        {"role": "user", "content": [{"type": "text", "text": "Now next week"}]},
    ]);
    let turns = longer.as_array_mut().unwrap();
    turns.extend(more.as_array().unwrap().iter().cloned());
    assert_eq!(soup.chat(&[], longer.clone()).await, first);

    let mut elsewhere = opening();
    elsewhere[1]["content"] = "Plan my year".into();
    assert_ne!(soup.chat(&[], elsewhere).await, first);
    let mut instructed = opening();
    instructed[0]["content"] = "You help Grace.".into();
    assert_ne!(soup.chat(&[], instructed).await, first);
}

#[tokio::test]
async fn the_id_is_the_same_in_every_format() {
    let soup = Soup::new().await;
    let first = soup.chat(&[], opening()).await;
    let calls = [
        (
            "/v1/responses",
            json!({"model": "opencode-go/m", "instructions": "You help Ada.", "input": "Plan my week"}),
        ),
        (
            "/v1/responses",
            json!({"model": "opencode-go/m", "input": [
                {"role": "developer", "content": "You help Ada."},
                {"role": "user", "content": [{"type": "input_text", "text": "Plan my week"}]},
                {"type": "function_call", "call_id": "t1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "t1", "output": "done"},
            ]}),
        ),
        (
            "/v1/messages",
            json!({"model": "opencode-go/m", "max_tokens": 9,
            "system": [{"type": "text", "text": "You help Ada.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Plan my week"}]},
                {"role": "assistant", "content": "Sure."},
                {"role": "user", "content": "Go on"},
            ]}),
        ),
        (
            "/v1beta/models/opencode-go/m:generateContent",
            json!({"systemInstruction": {"parts": [{"text": "You help Ada."}]},
                "contents": [{"parts": [{"text": "Plan my week"}]}]}),
        ),
    ];
    for (path, body) in calls {
        assert_eq!(soup.session(path, &[], &body).await, first, "{path} {body}");
    }
}

#[tokio::test]
async fn what_a_client_says_of_its_session_comes_first() {
    let soup = Soup::new().await;
    let own = [("x-opencode-session", "ses_1"), ("session-id", "other")];
    assert_eq!(soup.chat(&own, opening()).await, "ses_1");

    let derived = soup.chat(&[], opening()).await;
    assert_eq!(
        soup.chat(&[("x-opencode-session", "")], opening()).await,
        derived
    );
    for name in [
        "x-claude-code-session-id",
        "thread-id",
        "session-id",
        "session_id",
        "x-deepseek-harness-session-id",
        "x-session-id",
        "x-session-affinity",
    ] {
        let id = soup.chat(&[(name, "ada@example.com")], opening()).await;
        assert!(is_opaque(&id) && id != derived, "{name}: {id}");
        let compacted = json!([{"role": "user", "content": "A summary"}]);
        let after = soup.chat(&[(name, "ada@example.com")], compacted).await;
        assert_eq!(after, id, "{name}");
        assert_ne!(soup.chat(&[(name, "grace")], opening()).await, id, "{name}");
    }
}

#[tokio::test]
async fn agents_within_one_session_are_told_apart() {
    let soup = Soup::new().await;
    let main = [("x-claude-code-session-id", "s")];
    let agent = [main[0], ("x-claude-code-agent-id", "a")];
    assert_ne!(
        soup.chat(&main, opening()).await,
        soup.chat(&agent, opening()).await
    );
    let root = [("session-id", "s"), ("thread-id", "s")];
    let thread = [("session-id", "s"), ("thread-id", "t")];
    assert_ne!(
        soup.chat(&root, opening()).await,
        soup.chat(&thread, opening()).await
    );
}

#[tokio::test]
async fn a_prompt_cache_key_names_the_conversation() {
    let soup = Soup::new().await;
    let body = |key: &str, text: &str| {
        json!({"model": "opencode-go/m", "prompt_cache_key": key,
            "messages": [{"role": "user", "content": text}]})
    };
    let path = "/v1/chat/completions";
    let id = soup.session(path, &[], &body("tutor:ada", "one")).await;
    assert!(is_opaque(&id));
    assert_eq!(soup.session(path, &[], &body("tutor:ada", "two")).await, id);
    assert_ne!(
        soup.session(path, &[], &body("tutor:grace", "one")).await,
        id
    );
}

#[tokio::test]
async fn a_retry_keeps_the_id() {
    let soup = Soup::new().await;
    soup.mock.busy.store(2, Ordering::SeqCst);
    let id = soup.chat(&[], opening()).await;
    let seen = soup.mock.seen.lock().unwrap();
    assert_eq!(*seen, vec![Some(id); 3]);
}

#[tokio::test]
async fn a_conversation_that_cannot_be_read_still_has_a_stable_id() {
    let soup = Soup::new().await;
    let odd = json!({"role": "user", "content": [{"type": "hologram", "data": "x"}]});
    let first = soup.chat(&[], json!([odd])).await;
    let answer = json!({"role": "assistant", "content": "I see."});
    let later = soup
        .chat(
            &[],
            json!([odd, answer, {"role": "user", "content": "And?"}]),
        )
        .await;
    assert!(is_opaque(&first));
    assert_eq!(first, later);
}

#[test]
fn a_session_header_must_be_a_headers_name() {
    let file = FILES[0].1.replace("x-opencode-session", "not a header");
    let error = ProviderConfig::parse("p", &file).unwrap_err();
    assert!(error.reason.contains("session_header"), "{error}");
}
