use axum::extract::{RawQuery, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::get};
use provider_soup::config::ProviderConfig;
use provider_soup::credentials::Credentials;
use provider_soup::models::{Model, failures, list, list_soon, output_limit, read_list};
use provider_soup::prices::PriceSource;
use provider_soup::registry::Registry;
use provider_soup::server::App;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

type Reply = fn(usize, String, HeaderMap) -> Response;

#[derive(Clone)]
struct Mock {
    url: String,
    count: Arc<AtomicUsize>,
}

impl Mock {
    async fn new(delay: u64, reply: Reply) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock = Self {
            url: format!("http://{}", listener.local_addr().unwrap()),
            count: Arc::default(),
        };
        let answer = async move |State(count): State<Arc<AtomicUsize>>,
                                 RawQuery(query): RawQuery,
                                 headers: HeaderMap| {
            let number = count.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            reply(number, query.unwrap_or_default(), headers)
        };
        let routes = Router::new()
            .route("/models", get(answer))
            .with_state(mock.count.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await });
        mock
    }

    fn asked(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }
}

struct Fixture {
    folder: PathBuf,
    app: App,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

impl Fixture {
    fn new(name: &str, providers: &[(&str, &Mock, &str)]) -> Self {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("models-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        let credentials = Credentials::open(folder.join("credentials.toml")).unwrap();
        let mut registry = Registry::default();
        for (id, mock, known) in providers {
            let text = format!(
                "name = \"T\"\nkind = \"local\"\nwebsite = \"w\"\ndocs = \"d\"\nformat = \"openai_chat\"\nbase_url = \"{}\"\nauth = {{ type = \"api_key\" }}\n[models]\nlist_path = \"/models\"\n{known}",
                mock.url
            );
            registry.insert(id, ProviderConfig::parse(id, &text).unwrap());
            credentials.set_key(id, "sk-one").unwrap();
        }
        let mut app = App::new(registry, credentials);
        app.limits.list = Duration::from_millis(500);
        Self { folder, app }
    }

    async fn ids(&self, refresh: bool) -> Vec<String> {
        let models = list(&self.app, refresh).await;
        models.into_iter().map(|model| model.id).collect()
    }
}

fn two(_: usize, _: String, headers: HeaderMap) -> Response {
    let allowed = headers["authorization"] != "Bearer sk-bad";
    let body = json!({"data": [{"id": "b", "context_length": 10, "max_output_tokens": 4}, {"id": "a"}, {"id": "a"}]});
    if allowed {
        body.to_string().into_response()
    } else {
        StatusCode::UNAUTHORIZED.into_response()
    }
}

fn broken(_: usize, _: String, _: HeaderMap) -> Response {
    "<html>".into_response()
}

fn once(number: usize, query: String, headers: HeaderMap) -> Response {
    if number == 0 {
        two(number, query, headers)
    } else {
        StatusCode::SERVICE_UNAVAILABLE.into_response()
    }
}

#[test]
fn lists_come_in_several_shapes() {
    let read = |answer| {
        let models = read_list(&answer, None)?;
        let short = |m: provider_soup::config::ModelConfig| {
            (m.id, m.name, m.context_window, m.max_output_tokens)
        };
        Some(models.into_iter().map(short).collect::<Vec<_>>())
    };
    let plain = |id: &str| (id.to_owned(), None, None, None);
    assert_eq!(read(json!({"data": [{"id": "a"}]})), Some(vec![plain("a")]));
    assert_eq!(
        read(json!([{"id": "a"}, "b", 3, {}])),
        Some(vec![plain("a"), plain("b")])
    );
    assert_eq!(
        read(json!({"models": [{"model": "a:7b", "name": "a:7b"}]})),
        Some(vec![plain("a:7b")])
    );
    assert_eq!(
        read(
            json!({"models": [{"name": "models/g", "displayName": "G", "inputTokenLimit": 9, "outputTokenLimit": 3}]})
        ),
        Some(vec![("g".into(), Some("G".into()), Some(9), Some(3))])
    );
    assert_eq!(
        read(
            json!({"data": [{"id": "o/r", "name": "R", "context_length": "8", "top_provider": {"max_completion_tokens": 2.0}}]})
        ),
        Some(vec![("o/r".into(), Some("R".into()), Some(8), Some(2))])
    );
    assert_eq!(
        read(json!({"data": [{"id": "a", "context_length": 0, "max_tokens": null}]})),
        Some(vec![plain("a")])
    );
    assert_eq!(read(json!({"data": []})), Some(vec![]));
    assert_eq!(read(json!({"message": "hello"})), None);
}

#[tokio::test]
async fn a_slow_or_broken_provider_hides_nothing() {
    let (fast, bad) = (Mock::new(0, two).await, Mock::new(0, broken).await);
    let slow = Mock::new(5000, two).await;
    let known = "[[models.known]]\nid = \"kept\"\n";
    let fixture = Fixture::new(
        "slow",
        &[
            ("fast", &fast, ""),
            ("bad", &bad, known),
            ("slow", &slow, known),
        ],
    );
    let begun = Instant::now();
    let wanted = ["bad/kept", "fast/a", "fast/b", "slow/kept"];
    assert_eq!(fixture.ids(false).await, wanted);
    assert!(begun.elapsed() < Duration::from_millis(1500));

    let begun = Instant::now();
    assert_eq!(fixture.ids(false).await, wanted);
    assert!(begun.elapsed() < Duration::from_millis(300));
    assert_eq!((fast.asked(), bad.asked(), slow.asked()), (1, 1, 1));
}

#[tokio::test]
async fn a_failure_is_kept_until_the_list_arrives() {
    let (good, bad) = (Mock::new(0, two).await, Mock::new(0, broken).await);
    let slow = Mock::new(5000, two).await;
    let providers = [("good", &good, ""), ("bad", &bad, ""), ("slow", &slow, "")];
    let fixture = Fixture::new("failures", &providers);
    assert!(failures(&fixture.app).is_empty());
    fixture.ids(false).await;
    let failed = failures(&fixture.app);
    let codes: Vec<_> = failed
        .iter()
        .map(|(id, error)| (id.as_str(), error.code.as_str()))
        .collect();
    assert_eq!(
        codes,
        [("bad", "invalid_answer"), ("slow", "provider_timeout")]
    );

    let credentials = &fixture.app.credentials;
    credentials.set_key("good", "sk-bad").unwrap();
    credentials.remove("slow").unwrap();
    fixture.ids(false).await;
    let failed = failures(&fixture.app);
    assert_eq!(failed.keys().collect::<Vec<_>>(), ["bad", "good"]);
    assert_eq!(failed["good"].message, "T refused the key (401).");
    credentials.set_key("good", "sk-one").unwrap();
    fixture.ids(false).await;
    assert!(!failures(&fixture.app).contains_key("good"));
}

#[tokio::test]
async fn a_quick_answer_leaves_slow_lists_loading() {
    let (fast, slow) = (Mock::new(0, two).await, Mock::new(700, two).await);
    let known = "[[models.known]]\nid = \"kept\"\n";
    let mut fixture = Fixture::new("soon", &[("fast", &fast, ""), ("slow", &slow, known)]);
    fixture.app.limits.list = Duration::from_secs(5);
    let begun = Instant::now();
    let models = list_soon(&fixture.app, Duration::from_millis(300)).await;
    assert!(begun.elapsed() < Duration::from_millis(600));
    let ids: Vec<_> = models.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(ids, ["fast/a", "fast/b", "slow/kept"]);

    let wanted = ["fast/a", "fast/b", "slow/a", "slow/b", "slow/kept"];
    assert_eq!(fixture.ids(false).await, wanted);
    assert_eq!((fast.asked(), slow.asked()), (1, 1));
}

#[tokio::test]
async fn known_models_complete_the_list() {
    let mock = Mock::new(0, two).await;
    let known = "[[models.known]]\nid = \"b\"\nname = \"Bee\"\nmax_output_tokens = 6\n[[models.known]]\nid = \"c\"\n";
    let fixture = Fixture::new("known", &[("p", &mock, known)]);
    let models = list(&fixture.app, false).await;
    assert_eq!(models.len(), 3);
    let wanted = Model {
        provider: "p".into(),
        id: "p/b".into(),
        name: "Bee".into(),
        context_window: Some(10),
        max_output_tokens: Some(6),
        price: models[1].price,
        price_source: Some(PriceSource::Local),
    };
    assert_eq!(models[1], wanted);
}

#[test]
fn models_that_cannot_answer_a_conversation_are_left_out() {
    let kept = |item: Value| {
        let models = read_list(&json!([item]), None).unwrap();
        models.len() == 1
    };
    for id in [
        "text-embedding-3-small",
        "gemini-embedding-2",
        "qwen3-embedding-8b",
        "nomic-embed-text:latest",
        "cohere/rerank-v5-pro",
        "BAAI/bge-reranker-v2-m3",
        "openai/whisper-large-v3",
        "gpt-4o-transcribe",
        "gemini-2.5-flash-preview-tts",
        "omni-moderation-latest",
        "dall-e-3",
        "openai/dall-e-2",
    ] {
        assert!(!kept(json!({"id": id, "object": "model"})), "{id}");
        assert!(kept(json!({"id": id, "type": "chat"})), "{id}");
    }
    for id in [
        "gemini-decision-1",
        "jev-1.16",
        "embedded-coder",
        "whisperer",
        "mistral-large",
        "attsu",
        "dall-easy",
        "gemini-3-pro-image",
    ] {
        assert!(kept(json!({"id": id, "object": "model"})), "{id}");
    }

    for item in [
        json!({"id": "a", "type": "embedding"}),
        json!({"id": "a", "type": "openai/embeddings"}),
        json!({"id": "a", "type": "internal/video-generations/submit"}),
        json!({"id": "a", "type": "image"}),
        json!({"id": "a", "type": "evaluation"}),
        json!({"id": "a", "task": {"id": "1", "name": "Text Embeddings"}}),
        json!({"id": "a", "task": {"name": "Automatic Speech Recognition"}}),
        json!({"id": "a", "task": "text-to-image"}),
        json!({"id": "a", "metadata": {"tags": ["embed"]}}),
        json!({"id": "a", "architecture": {"output_modalities": ["image"]}}),
        json!({"id": "a", "type": "language", "modalities": {"input": ["audio"], "output": ["text"]}}),
        json!({"id": "a", "capabilities": {"completion_chat": false}}),
        json!({"name": "models/a", "supportedGenerationMethods": ["embedContent"]}),
    ] {
        assert!(!kept(item.clone()), "{item}");
    }
    for item in [
        json!({"id": "a", "type": "language"}),
        json!({"id": "a", "type": "openai/chat-completions"}),
        json!({"id": "a", "type": "anthropic/messages"}),
        json!({"id": "a", "type": "code"}),
        json!({"id": "a", "task": {"name": "Text Generation"}}),
        json!({"id": "a", "task": "image-text-to-text"}),
        json!({"id": "a", "metadata": {"tags": ["vision", "chat"]}}),
        json!({"id": "a", "metadata": {"tags": []}}),
        json!({"id": "a", "architecture": {"output_modalities": ["image", "text"]}}),
        json!({"id": "a", "modalities": {"input": [], "output": []}}),
        json!({"id": "a", "capabilities": {"completion_chat": true}}),
        json!({"name": "models/a", "supportedGenerationMethods": ["generateContent", "countTokens"]}),
    ] {
        assert!(kept(item.clone()), "{item}");
    }
}

#[tokio::test]
async fn a_model_in_the_providers_file_is_always_listed() {
    let embeddings: Reply = |_, _, _| {
        let body =
            json!({"data": [{"id": "text-embedding-3-small"}, {"id": "embed-2"}, {"id": "a"}]});
        body.to_string().into_response()
    };
    let mock = Mock::new(0, embeddings).await;
    let known = "[[models.known]]\nid = \"embed-2\"\n";
    let fixture = Fixture::new("always", &[("p", &mock, known)]);
    assert_eq!(fixture.ids(false).await, ["p/a", "p/embed-2"]);
}

#[tokio::test]
async fn lists_are_kept_until_refreshed_or_the_key_changes() {
    let mock = Mock::new(50, two).await;
    let fixture = Fixture::new("kept", &[("p", &mock, "")]);
    let (first, second) = tokio::join!(fixture.ids(false), fixture.ids(false));
    assert_eq!(first, second);
    assert_eq!(mock.asked(), 1);
    fixture.ids(true).await;
    assert_eq!(mock.asked(), 2);

    fixture.app.credentials.set_key("p", "sk-bad").unwrap();
    assert!(fixture.ids(false).await.is_empty());
    fixture.app.credentials.set_key("p", "sk-two").unwrap();
    assert_eq!(fixture.ids(false).await, ["p/a", "p/b"]);
    fixture.app.credentials.remove("p").unwrap();
    assert!(fixture.ids(false).await.is_empty());
    assert_eq!(mock.asked(), 4);
}

#[tokio::test]
async fn an_old_list_outlives_a_failed_refresh() {
    let mock = Mock::new(0, once).await;
    let fixture = Fixture::new("old", &[("p", &mock, "")]);
    assert_eq!(fixture.ids(false).await, ["p/a", "p/b"]);
    assert_eq!(fixture.ids(true).await, ["p/a", "p/b"]);
    assert_eq!(mock.asked(), 2);
}

#[tokio::test]
async fn every_page_is_read() {
    let pages: Reply = |_, query, _| {
        let body = match query.as_str() {
            "" => json!({"data": [{"id": "a"}], "has_more": true, "last_id": "a/ 1"}),
            "after_id=a%2F%201" => json!({"data": [{"id": "b"}], "nextPageToken": "t"}),
            "pageToken=t" => json!({"data": [{"id": "c"}], "has_more": false}),
            other => panic!("{other}"),
        };
        body.to_string().into_response()
    };
    let mock = Mock::new(0, pages).await;
    let fixture = Fixture::new("pages", &[("p", &mock, "")]);
    assert_eq!(fixture.ids(false).await, ["p/a", "p/b", "p/c"]);
}

#[tokio::test]
async fn an_output_limit_leaves_room_for_input() {
    let mock = Mock::new(0, two).await;
    let known = "[[models.known]]\nid = \"whole\"\ncontext_window = 10\nmax_output_tokens = 10\n[[models.known]]\nid = \"k\"\nmax_output_tokens = 6\n";
    let fixture = Fixture::new("limit", &[("p", &mock, known)]);
    let config = fixture.app.registry.get("p").unwrap();
    let limit = |model: &str| output_limit(&fixture.app, "p", config, model);
    assert_eq!((limit("k"), limit("b")), (Some(6), None));
    fixture.ids(false).await;
    assert_eq!(
        (limit("b"), limit("a"), limit("whole")),
        (Some(4), None, None)
    );
}
