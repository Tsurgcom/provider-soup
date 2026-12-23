use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::any};
use provider_soup::config::{Kind, Price, PricePaths, ProviderConfig};
use provider_soup::credentials::Credentials;
use provider_soup::models::{Model, list, read_list};
use provider_soup::prices::{Catalog, Cost, PriceSource, costs, read_price};
use provider_soup::registry::Registry;
use provider_soup::server::{App, serve};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::sleep;

const KEY: &str = "sk-very-secret";
const DAY: u64 = 24 * 60 * 60;

type Seen = Arc<Mutex<Vec<(Uri, HeaderMap)>>>;
type Replies = Vec<(&'static str, Value)>;

struct Mock {
    url: String,
    seen: Seen,
}

impl Mock {
    async fn new(replies: Replies) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Seen::default();
        let answer = async |State((seen, replies)): State<(Seen, Arc<Replies>)>,
                            uri: Uri,
                            headers: HeaderMap|
               -> Response {
            seen.lock().unwrap().push((uri.clone(), headers));
            let reply = replies.iter().find(|(path, _)| *path == uri.path());
            reply.map_or(StatusCode::NOT_FOUND.into_response(), |(_, body)| {
                body.to_string().into_response()
            })
        };
        let routes = Router::new()
            .fallback(any(answer))
            .with_state((seen.clone(), Arc::new(replies)));
        tokio::spawn(async move { axum::serve(listener, routes).await });
        Self { url, seen }
    }

    fn asked(&self, path: &str) -> usize {
        let seen = self.seen.lock().unwrap();
        seen.iter().filter(|(uri, _)| uri.path() == path).count()
    }
}

struct Soup {
    app: App,
    url: String,
    folder: PathBuf,
    running: JoinHandle<std::io::Result<()>>,
}

impl Drop for Soup {
    fn drop(&mut self) {
        self.running.abort();
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn provider(kind: Kind, url: &str, models: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = "Test"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "{url}"
[auth]
type = "api_key"
[models]
list_path = "/models"
{models}
"#
    );
    let mut config = ProviderConfig::parse("test", &text).unwrap();
    config.kind = kind;
    config
}

impl Soup {
    async fn new(config: ProviderConfig, files: &[(&str, String)], catalog: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("prices-{}-{next}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        for (name, text) in files {
            fs::write(folder.join(name), text).unwrap();
        }
        let credentials = Credentials::open(folder.join("credentials.toml")).unwrap();
        credentials.set_key("p", KEY).unwrap();
        let mut registry = Registry::default();
        registry.insert("p", config);
        let mut app = App::new(registry, credentials);
        app.catalog_url = format!("{catalog}/api.json");
        app.limits.price_check = Duration::from_millis(10);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let running = tokio::spawn(serve(listener, app.clone(), std::future::pending()));
        Self {
            app,
            url,
            folder,
            running,
        }
    }

    async fn price(&self, model: &str) -> Option<(f64, PriceSource)> {
        let found = self.model(model).await?;
        Some((found.price?.input, found.price_source?))
    }

    async fn model(&self, model: &str) -> Option<Model> {
        let mut models = list(&self.app, false).await.into_iter();
        models.find(|found| found.id == format!("p/{model}"))
    }

    fn file(&self) -> Option<Value> {
        serde_json::from_slice(&fs::read(self.folder.join("prices.json")).ok()?).ok()
    }
}

fn price(input: f64, output: f64, read: Option<f64>, write: Option<f64>) -> Price {
    Price {
        input,
        output,
        cache_read: read,
        cache_write: write,
        long_context: false,
    }
}

fn long(price: Price) -> Price {
    Price {
        long_context: true,
        ..price
    }
}

fn paths(per_tokens: u64) -> PricePaths {
    PricePaths {
        per_tokens,
        input: "/in".into(),
        output: "/out".into(),
        cache_read: Some("/read".into()),
        cache_write: Some("/write".into()),
        long_context: vec!["/long".into()],
    }
}

fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    now.as_secs()
}

fn models_dev(models: Value) -> Value {
    json!({"dev": {"id": "dev", "models": models}})
}

fn cost(input: f64, output: f64) -> Value {
    json!({"cost": {"input": input, "output": output}})
}

#[test]
fn listed_prices_are_read() {
    let read = |per, item| read_price("m", &item, &paths(per));
    let forty = Some(price(40.0, 200.0, Some(2.0), Some(50.0)));
    let texts = json!({"in": "0.00004", "out": "0.0002", "read": "0.000002", "write": "0.00005"});
    assert_eq!(read(1, texts), forty);
    let numbers = json!({"in": 4e-5, "out": 0.0002, "read": 2e-6, "write": 0.00005});
    assert_eq!(read(1, numbers), forty);
    let thousands = json!({"in": "$0.04", "out": " 0.2 ", "read": 0.002, "write": 0.05});
    assert_eq!(read(1000, thousands), forty);
    let millions = json!({"in": 39.999_999_9, "out": 200.000_000_3, "read": 2, "write": 50});
    assert_eq!(read(1_000_000, millions), forty);

    for bad in [
        json!("-1"),
        json!(-1),
        json!("-0.000001"),
        json!("NaN"),
        json!("inf"),
        json!("1e400"),
        json!(""),
        json!("free"),
        json!(null),
        json!([1]),
        json!({"usd": 1}),
        json!(true),
    ] {
        assert_eq!(read(1, json!({"in": bad, "out": 1})), None, "{bad}");
        assert_eq!(read(1, json!({"in": 1, "out": bad})), None, "{bad}");
        let item = json!({"in": 1, "out": 2, "read": bad, "write": bad});
        assert_eq!(read(1_000_000, item), Some(price(1.0, 2.0, None, None)));
    }
    assert_eq!(read(1, json!({"in": 1})), None);
    assert_eq!(read(1, json!({"out": 1})), None);

    let unused = json!({"in": 1, "out": 2, "read": 0, "write": "0"});
    assert_eq!(
        read(1_000_000, unused),
        Some(price(1.0, 2.0, None, None)),
        "a zero filled in for a missing cache"
    );
    for (there, is_long) in [
        (json!(272_000), true),
        (json!([{"min": 1}]), true),
        (json!("0.1"), true),
        (json!(null), false),
        (json!(false), false),
        (json!(""), false),
        (json!(0), false),
        (json!("0"), false),
        (json!([]), false),
    ] {
        let found = read(1, json!({"in": 1, "out": 2, "long": there}));
        assert_eq!(found.unwrap().long_context, is_long, "{there}");
    }
}

#[test]
fn a_price_that_only_looks_free_is_unknown() {
    let free = json!({"pricing": {"prompt": "0", "completion": "0", "request": "0"}});
    let per_song = json!({"pricing": {"prompt": "0", "completion": "0", "request": "0.1"}});
    let paths = PricePaths {
        input: "/pricing/prompt".into(),
        output: "/pricing/completion".into(),
        ..paths(1)
    };
    let nothing = Some(price(0.0, 0.0, None, None));
    assert_eq!(read_price("a:free", &free, &paths), nothing);
    assert_eq!(read_price("auto/free", &free, &paths), nothing);
    assert_eq!(read_price("auto-model", &free, &paths), None);
    assert_eq!(read_price("lyria-3", &per_song, &paths), None);
}

#[test]
fn real_lists_are_read_as_their_files_say() {
    let registry = Registry::builtin().unwrap();
    let first = |provider: &str, item: Value| {
        let config = registry.get(provider).unwrap();
        let models = read_list(&json!({"data": [item]}), config.models.prices.as_ref());
        models.unwrap().remove(0).price
    };
    let gpt = json!({"id": "openai/gpt-6.2-cyber", "pricing": {"prompt": "0.00004", "completion": "0.0002", "input_cache_read": "0.000002", "input_cache_write": "0.00005", "overrides": [{"min_prompt_tokens": 272_000, "prompt": "0.00008", "completion": "0.0003"}]}});
    let wanted = price(40.0, 200.0, Some(2.0), Some(50.0));
    assert_eq!(first("openrouter", gpt), Some(long(wanted)));
    let varies = json!({"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}});
    assert_eq!(first("openrouter", varies.clone()), None);
    assert_eq!(first("kilo", varies), None);

    let opus = json!({"id": "anthropic/claude-opus-5-6", "input_price": 4e-6, "caching_price": 5e-6, "cached_price": 2e-7, "output_price": 2e-5, "pricing": [{"prompt_tokens_threshold": 0}]});
    let wanted = price(4.0, 20.0, Some(0.2), Some(5.0));
    assert_eq!(first("requesty", opus), Some(wanted));

    let qwen = json!({"id": "alibaba/qwen3.5-plus", "type": "language", "pricing": {"input": "0.0000004", "input_tiers": [{"cost": "0.0000004", "min": 0}, {"cost": "0.0000005", "min": 256_001}], "output": "0.0000024", "input_cache_read": "0.00000004", "input_cache_write": "0.0000005"}});
    let wanted = price(0.4, 2.4, Some(0.04), Some(0.5));
    assert_eq!(first("vercel-ai-gateway", qwen), Some(long(wanted)));

    let gemma = json!({"id": "google/gemma-4-26B-A4B-it-TEE", "price": {"input": {"tao": 0.0002, "usd": 0.04}, "output": {"usd": 0.146}, "input_cache_read": {"usd": 0.0108}}, "pricing": {"prompt": 0.04, "completion": 0.146, "input_cache_read": 0.0108}});
    let wanted = price(0.04, 0.146, Some(0.0108), None);
    assert_eq!(first("chutes", gemma), Some(wanted));

    let doubao = json!({"id": "bytedance/doubao-seed-character", "pricing": {"prompt": 0.15, "completion": 0.37, "cacheReadInputPer1kTokens": 3e-5, "highContextThresholdTokens": 32000, "unit": "per_million_tokens"}});
    let wanted = price(0.15, 0.37, None, None);
    assert_eq!(first("nano-gpt", doubao), Some(long(wanted)));

    let kimi = json!({"id": "moonshotai/kimi-k3.1-pro-highspeed", "pricing": {"prompt": {"price_per_m": 40000, "price_per_m_decimal": "4"}, "completion": {"price_per_m_decimal": "20"}, "input_cache_read": {"price_per_m_decimal": "0.2"}, "input_cache_write": {"price_per_m_decimal": "4"}}});
    let wanted = price(4.0, 20.0, Some(0.2), Some(4.0));
    assert_eq!(first("novita", kimi), Some(wanted));

    let max = json!({"id": "qwen-3-7-plus", "type": "text", "model_spec": {"pricing": {"input": {"usd": 0.5, "diem": 0.5}, "cache_input": {"usd": 0.05}, "cache_write": {"usd": 0.625}, "output": {"usd": 2}, "extended": {"context_token_threshold": 256_000}}}});
    let wanted = price(0.5, 2.0, Some(0.05), Some(0.625));
    assert_eq!(first("venice", max), Some(long(wanted)));

    let small = json!({"id": "hf:a", "pricing": {"prompt": "$0.0000005", "completion": "$0.000002", "input_cache_reads": "$0.0000001"}});
    let wanted = price(0.5, 2.0, Some(0.1), None);
    assert_eq!(first("synthetic", small), Some(wanted));
}

fn catalog() -> Value {
    json!({
        "dev": {"id": "dev", "models": {
            "plain": {"cost": {"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75, "reasoning": 0}},
            "Cased-Model": cost(1.0, 2.0),
            "twice": cost(1.0, 2.0),
            "Twice": cost(3.0, 4.0),
            "gpt-4o": cost(2.5, 10.0),
            "same": cost(1.0, 1.0),
            "same-20250101": cost(1.0, 1.0),
            "tiers": {"cost": {"input": 1, "output": 2, "tiers": [{"input": 2, "output": 2, "tier": {"type": "context", "size": 9}}]}},
            "over": {"cost": {"input": 1, "output": 2, "context_over_200k": {"input": 1, "output": 3}}},
            "flat": {"cost": {"input": 1, "output": 2, "tiers": [{"input": 1, "output": 2}]}},
            "no-cache": {"cost": {"input": 1, "output": 2, "cache_read": 0, "cache_write": 0}},
            "gift-free": {"cost": {"input": 0, "output": 0, "cache_read": 0}},
            "in-the-plan": cost(0.0, 0.0),
            "noisy": cost(0.300_000_000_000_000_04, 2.0),
            "negative": cost(-1.0, 2.0),
            "text": {"cost": {"input": "1", "output": 2}},
            "half": {"cost": {"input": 1}},
            "nothing": {},
            "vectors": {"type": "embedding", "modalities": {"input": ["text"], "output": ["text"]}, "cost": {"input": 1, "output": 0}},
            "hears": {"modalities": {"input": ["audio"], "output": ["text"]}, "cost": {"input": 1, "output": 1}},
            "paints": {"type": "image", "modalities": {"input": ["text"], "output": ["image"]}, "cost": {"input": 1, "output": 1}},
            "paints-and-talks": {"type": "image", "modalities": {"input": ["text"], "output": ["text", "image"]}, "cost": {"input": 1, "output": 1}},
        }},
        "shop": {"id": "shop", "models": {
            "openai/gpt-4o": cost(2.5, 10.0),
            "openai/gpt-4o-2024-05-13": cost(5.0, 15.0),
        }},
        "broken": {"id": "broken"},
    })
}

#[test]
fn the_catalog_never_gives_another_models_price() {
    let catalog = Catalog::from_models_dev(&catalog(), 7).unwrap();
    let kept = Catalog::from_json(&catalog.to_json()).unwrap();
    for catalog in [catalog, kept] {
        let input = |model: &str| catalog.price("dev", model).map(|price| price.input);
        let plain = price(3.0, 15.0, Some(0.3), Some(3.75));
        assert_eq!(catalog.price("dev", "plain"), Some(plain));
        assert_eq!(input("cased-model"), Some(1.0));
        assert_eq!((input("twice"), input("Twice")), (Some(1.0), Some(3.0)));
        assert_eq!(input("TWICE"), None);

        for dated in [
            "plain-20250929",
            "plain-2025-09-29",
            "plain@20250929",
            "same-20260101",
        ] {
            assert!(input(dated).is_some(), "{dated}");
        }
        for other in [
            "plain-20251399",
            "plain-19990101",
            "plain-2025-0929",
            "plain-0929",
            "plain-latest",
            "plain:free",
            "plain-mini",
            "plain-é0250929",
            "-20250929",
            "é",
            "",
            "gpt-4o-2024-05-13",
            "gpt-4o-2024-11-20",
        ] {
            assert_eq!(input(other), None, "{other}");
        }
        assert_eq!(catalog.price("shop", "openai/gpt-4o-2024-08-06"), None);
        assert_eq!(catalog.price("shop", "plain"), None);
        assert_eq!(catalog.price("none", "plain"), None);

        let long = |model: &str| catalog.price("dev", model).unwrap().long_context;
        assert!(long("tiers") && long("over") && !long("flat") && !long("plain"));
        let uncached = catalog.price("dev", "no-cache");
        assert_eq!(uncached, Some(price(1.0, 2.0, None, None)));
        let gift = catalog.price("dev", "gift-free");
        assert_eq!(gift, Some(price(0.0, 0.0, Some(0.0), None)));
        assert_eq!(input("noisy"), Some(0.3));
        for unknown in ["in-the-plan", "negative", "text", "half", "nothing"] {
            assert_eq!(input(unknown), None, "{unknown}");
            assert!(!catalog.cannot_chat("dev", unknown), "{unknown}");
        }
        for silent in ["vectors", "hears", "paints"] {
            assert!(catalog.cannot_chat("dev", silent), "{silent}");
        }
        assert!(!catalog.cannot_chat("dev", "paints-and-talks"));
        assert!(!catalog.cannot_chat("dev", "not-there"));
    }
    for empty in [json!({}), json!([]), json!({"error": "x"}), json!("x")] {
        assert!(Catalog::from_models_dev(&empty, 7).is_none());
    }
    assert!(Catalog::from_json("{\"providers\":").is_none());
}

#[test]
fn the_script_follows_the_same_rules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (from, to) = (folder.join("models-dev.json"), folder.join("snapshot.json"));
    let mut source = catalog();
    source.as_object_mut().unwrap().remove("broken");
    fs::write(&from, source.to_string()).unwrap();
    let done = std::process::Command::new("python3")
        .arg(root.join("scripts/update-prices.py"))
        .args(["--all", "--from"])
        .arg(&from)
        .arg("--output")
        .arg(&to)
        .status()
        .unwrap();
    assert!(done.success());
    let normal = |text: &str| {
        let mut value: Value = serde_json::from_str(text).unwrap();
        value["fetched"] = json!(0);
        value
    };
    let script = Catalog::from_json(&fs::read_to_string(&to).unwrap()).unwrap();
    let program = Catalog::from_models_dev(&source, 0).unwrap();
    assert_eq!(normal(&script.to_json()), normal(&program.to_json()));
}

#[test]
fn the_built_in_prices_cover_the_provider_files() {
    let text = include_str!("../data/prices.json");
    assert!(text.len() < 600_000);
    let stored: Value = serde_json::from_str(text).unwrap();
    assert!(Catalog::from_json(text).is_some());
    let named: std::collections::BTreeSet<_> = Registry::builtin()
        .unwrap()
        .iter()
        .filter_map(|(_, config)| config.models.models_dev.clone())
        .collect();
    let held: std::collections::BTreeSet<_> = stored["providers"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(named, held, "run scripts/update-prices.py");
}

const SOURCES: &str = r#"models_dev = "dev"
[models.prices]
per_tokens = 1000000
input = "/in"
output = "/out"
[[models.known]]
id = "in-file"
price = { input = 1, output = 1 }
[[models.known]]
id = "in-list"
"#;

fn stored(fetched: u64, asked: u64, models: Value) -> String {
    json!({"fetched": fetched, "asked": asked, "providers": {"dev": models}}).to_string()
}

#[tokio::test]
async fn the_first_source_wins() {
    let entry = |id: &str| json!({"id": id, "in": 2, "out": 2});
    let listed = json!({"data": [entry("in-file"), entry("in-list"), entry("agrees"), {"id": "in-catalog", "in": 2}, {"id": "nowhere"}, {"id": "vectors"}]});
    let mock = Mock::new(vec![("/models", listed)]).await;
    let models = json!({"in-file": [3, 3], "in-list": [3, 3, 0.3], "agrees": [2, 2, 0.2, 2.5, 1], "in-catalog": [3, 3], "vectors": null});
    let files = [("prices.json", stored(now(), now(), models))];
    let config = provider(Kind::Cloud, &mock.url, SOURCES);
    let soup = Soup::new(config, &files, &mock.url).await;
    assert_eq!(soup.price("in-file").await, Some((1.0, PriceSource::File)));
    let listed = Some((2.0, PriceSource::Provider));
    assert_eq!(soup.price("in-list").await, listed);
    let from_catalog = Some((3.0, PriceSource::ModelsDev));
    assert_eq!(soup.price("in-catalog").await, from_catalog);
    assert_eq!(soup.price("nowhere").await, None);
    assert!(soup.model("nowhere").await.is_some());
    assert!(soup.model("vectors").await.is_none());

    let price_of = async |model| soup.model(model).await.unwrap().price.unwrap();
    assert_eq!(price_of("in-list").await, price(2.0, 2.0, None, None));
    let filled = long(price(2.0, 2.0, Some(0.2), Some(2.5)));
    assert_eq!(price_of("agrees").await, filled);
    assert_eq!(mock.asked("/api.json"), 0);
}

#[tokio::test]
async fn local_models_cost_nothing() {
    let listed = json!({"data": [{"id": "llama"}, {"id": "big:cloud"}, {"id": "big:120b-cloud"}]});
    let mock = Mock::new(vec![("/models", listed)]).await;
    let soup = Soup::new(provider(Kind::Local, &mock.url, ""), &[], &mock.url).await;
    assert_eq!(soup.price("llama").await, Some((0.0, PriceSource::Local)));
    assert_eq!(soup.price("big:cloud").await, None);
    assert_eq!(soup.price("big:120b-cloud").await, None);
}

#[tokio::test]
async fn both_model_routes_show_prices() {
    let mock = Mock::new(vec![]).await;
    let known = r#"
[[models.known]]
id = "a"
price = { input = 1.5, output = 6, cache_read = 0.15, long_context = true }
[[models.known]]
id = "b"
"#;
    let soup = Soup::new(provider(Kind::Cloud, &mock.url, known), &[], &mock.url).await;
    let get = async |path: &str| -> Value {
        let answer = reqwest::get(format!("{}{path}", soup.url)).await.unwrap();
        answer.json().await.unwrap()
    };
    let wanted = json!({"input": 1.5, "output": 6.0, "cache_read": 0.15, "long_context": true, "source": "file"});
    let models = get("/v1/models").await;
    assert_eq!(models["data"][0]["pricing"], wanted);
    assert!(models["data"][1].get("pricing").is_none());
    assert_eq!(get("/v1/models/p/a").await["pricing"], wanted);
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..500 {
        if done() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("{what}");
}

#[tokio::test]
async fn prices_are_fetched_once_a_day() {
    let catalog = models_dev(json!({"m": cost(9.0, 9.0)}));
    let mock = Mock::new(vec![
        ("/api.json", catalog),
        ("/models", json!([{"id": "m"}])),
    ])
    .await;
    let old = stored(1, now() - DAY - 1, json!({"m": [5, 5]}));
    let config = || provider(Kind::Cloud, &mock.url, "models_dev = \"dev\"");
    let soup = Soup::new(config(), &[("prices.json", old)], &mock.url).await;
    let fetched = |soup: &Soup| soup.file().is_some_and(|file| file["fetched"] != 1);
    until("never fetched", || fetched(&soup)).await;
    sleep(Duration::from_millis(150)).await;
    assert_eq!(mock.asked("/api.json"), 1);
    let newest = Some((9.0, PriceSource::ModelsDev));
    assert_eq!(soup.price("m").await, newest);

    let (uri, headers) = {
        let seen = mock.seen.lock().unwrap();
        let mut seen = seen.iter();
        let found = seen.find(|(uri, _)| uri.path() == "/api.json");
        found.unwrap().clone()
    };
    assert_eq!(uri.query(), None);
    for (name, value) in &headers {
        assert!(["host", "accept", "user-agent"].contains(&name.as_str()));
        assert!(!value.to_str().unwrap().contains(KEY));
    }

    let kept = fs::read_to_string(soup.folder.join("prices.json")).unwrap();
    let again = Soup::new(config(), &[("prices.json", kept)], &mock.url).await;
    sleep(Duration::from_millis(150)).await;
    assert_eq!(again.price("m").await, newest);
    assert_eq!(mock.asked("/api.json"), 1);
}

#[tokio::test]
async fn a_failed_fetch_keeps_the_old_prices() {
    for body in [None, Some(json!({"error": "busy"})), Some(json!("<html>"))] {
        let mut replies = vec![("/models", json!([{"id": "m"}]))];
        replies.extend(body.map(|body| ("/api.json", body)));
        let mock = Mock::new(replies).await;
        let old = stored(now() - 2 * DAY, 0, json!({"m": [5, 5]}));
        let config = provider(Kind::Cloud, &mock.url, "models_dev = \"dev\"");
        let soup = Soup::new(config, &[("prices.json", old)], &mock.url).await;
        until("never asked", || mock.asked("/api.json") > 0).await;
        sleep(Duration::from_millis(100)).await;
        assert_eq!(mock.asked("/api.json"), 1);
        assert_eq!(soup.price("m").await, Some((5.0, PriceSource::ModelsDev)));
        let file = soup.file().unwrap();
        assert!(file["asked"].as_u64().unwrap() >= now() - 60);
        assert_eq!(file["providers"]["dev"]["m"], json!([5.0, 5.0]));
    }
}

#[tokio::test]
async fn prices_are_fetched_only_when_wanted() {
    let mock = Mock::new(vec![("/api.json", catalog())]).await;
    let off = [("config.toml", "price_updates = false\n".to_owned())];
    let named = provider(Kind::Cloud, &mock.url, "models_dev = \"dev\"");
    let turned_off = Soup::new(named.clone(), &off, &mock.url).await;
    let unnamed = Soup::new(provider(Kind::Cloud, &mock.url, ""), &[], &mock.url).await;
    let disconnected = Soup::new(named, &[], &mock.url).await;
    disconnected.app.credentials.remove("p").unwrap();
    sleep(Duration::from_millis(100)).await;
    let before = mock.asked("/api.json");
    sleep(Duration::from_millis(150)).await;
    assert!(before <= 1);
    assert_eq!(mock.asked("/api.json"), before);
    assert!(turned_off.file().is_none() && unnamed.file().is_none());
}

#[tokio::test]
async fn an_older_copy_does_not_replace_the_built_in_prices() {
    let mock = Mock::new(vec![]).await;
    let known = "models_dev = \"openai\"\n[[models.known]]\nid = \"gpt-4o\"";
    let files = |fetched: u64| {
        let models = json!({"gpt-4o": [77, 77]});
        let text = json!({"fetched": fetched, "asked": now(), "providers": {"openai": models}});
        [("prices.json", text.to_string())]
    };
    let config = provider(Kind::Cloud, &mock.url, known);
    let old = Soup::new(config.clone(), &files(1), &mock.url).await;
    let (input, source) = old.price("gpt-4o").await.unwrap();
    assert!(input != 77.0 && source == PriceSource::ModelsDev);
    let new = Soup::new(config, &files(now()), &mock.url).await;
    assert_eq!(new.price("gpt-4o").await.unwrap().0, 77.0);
}

#[tokio::test]
async fn costs_follow_the_usage() {
    let usage = json!({"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "total_tokens": 1_100_000, "prompt_tokens_details": {"cached_tokens": 400_000}});
    let answer = json!({"id": "c", "object": "chat.completion", "created": 1, "model": "x", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}], "usage": usage});
    let mock = Mock::new(vec![("/chat/completions", answer)]).await;
    let known = r#"
[[models.known]]
id = "cached"
price = { input = 2, output = 10, cache_read = 0.5 }
[[models.known]]
id = "uncached"
price = { input = 2, output = 10, long_context = true }
[[models.known]]
id = "gift"
price = { input = 0, output = 0 }
[[models.known]]
id = "unknown"
"#;
    let soup = Soup::new(provider(Kind::Cloud, &mock.url, known), &[], &mock.url).await;
    assert!(costs(&soup.app).is_empty());
    let client = reqwest::Client::new();
    let mut seen = Vec::new();
    for model in ["cached", "gift", "uncached", "unknown", "text-embedding-3"] {
        let body =
            json!({"model": format!("p/{model}"), "messages": [{"role": "user", "content": "hi"}]});
        let request = client.post(format!("{}/v1/chat/completions", soup.url));
        let answer = request.body(body.to_string()).send().await.unwrap();
        assert_eq!(answer.status(), 200, "{model}");
        answer.bytes().await.unwrap();
        seen.push(costs(&soup.app)["p"]);
    }
    let cost = |dollars, unpriced_tokens, starting_prices| Cost {
        dollars,
        unpriced_tokens,
        starting_prices,
    };
    assert_eq!(
        seen,
        [
            cost(2.4, 0, false),
            cost(2.4, 0, false),
            cost(4.6, 400_000, true),
            cost(4.6, 1_500_000, true),
            cost(4.6, 2_600_000, true),
        ]
    );
}

#[test]
fn bad_price_settings_are_refused() {
    let parse = |models: &str| {
        let text = format!(
            "name = \"T\"\nkind = \"cloud\"\nwebsite = \"w\"\ndocs = \"d\"\nformat = \"openai_chat\"\nbase_url = \"https://x\"\nauth = {{ type = \"api_key\" }}\n[models]\n{models}"
        );
        ProviderConfig::parse("t", &text).map(|_| ())
    };
    let list = "list_path = \"/models\"\n[models.prices]\n";
    let good = "per_tokens = 1\ninput = \"/a\"\noutput = \"/b\"\n";
    assert!(parse(&format!("{list}{good}")).is_ok());
    for bad in [
        format!("[models.prices]\n{good}"),
        format!("{list}{}", good.replace("= 1", "= 100")),
        format!("{list}{}", good.replace("/a", "a")),
        format!("{list}{good}long_context = [\"c\"]\n"),
        format!("{list}{good}other = 1\n"),
        "[[models.known]]\nid = \"m\"\nprice = { input = -1, output = 1 }".into(),
        "[[models.known]]\nid = \"m\"\nprice = { input = nan, output = 1 }".into(),
        "[[models.known]]\nid = \"m\"\nprice = { input = 1 }".into(),
    ] {
        assert!(parse(&bad).is_err(), "{bad}");
    }
}
