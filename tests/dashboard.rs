use provider_soup::config::{Price, ProviderConfig};
use provider_soup::credentials::Credentials;
use provider_soup::dashboard::page;
use provider_soup::models::Model;
use provider_soup::registry::Registry;
use provider_soup::server::App;
use std::path::PathBuf;

const KEY: &str = "sk-secret-0123456789";

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("soup-page-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn provider(name: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = {name:?}
kind = "cloud"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "https://example.com/v1"
[auth]
type = "api_key"
[models]
list_path = "/models"
"#
    );
    ProviderConfig::parse("acme", &text).unwrap()
}

fn app(folder: &Folder, name: &str) -> App {
    let mut registry = Registry::default();
    registry.insert("acme", provider(name));
    registry.insert("other", provider("Other"));
    let credentials = Credentials::open(folder.0.join("credentials.toml")).unwrap();
    credentials.set_key("acme", KEY).unwrap();
    App::new(registry, credentials)
}

fn model(id: &str) -> Model {
    Model {
        provider: "acme".into(),
        id: id.into(),
        name: id.into(),
        context_window: Some(200_000),
        ..Model::default()
    }
}

#[tokio::test]
async fn shows_what_models_cost() {
    let folder = Folder::new("prices");
    let priced = |id: &str, input: f64, output: f64, long_context: bool| Model {
        price: Some(Price {
            input,
            output,
            long_context,
            ..Price::default()
        }),
        ..model(id)
    };
    let app = app(&folder, "Acme");
    let html = page(
        &app,
        &[
            priced("acme/long", 1.25, 10.0, true),
            priced("acme/tiny", 0.0001, 0.0, false),
            model("acme/unknown"),
        ],
    );
    let row = |id: &str| {
        let from = html.find(&format!(r#"aria-label="Copy {id}""#)).unwrap();
        html[from..].split("</tr>").next().unwrap().to_owned()
    };
    let long = row("acme/long");
    assert!(long.contains(r#"data-label="Input price" data-value="1.25">from $1.25<"#));
    assert!(long.contains(">from $10.00<"));
    let tiny = row("acme/tiny");
    assert!(tiny.contains(">$0.0001<") && tiny.contains(">free<"));
    let unknown = row("acme/unknown");
    assert!(!unknown.contains('$') && !unknown.contains("free"));
    assert_eq!(html.matches("per million tokens").count(), 1);
    assert!(!page(&app, &[model("acme/unknown")]).contains("per million tokens"));
}

#[tokio::test]
async fn shows_what_is_connected_and_what_is_not() {
    let folder = Folder::new("shows");
    let html = page(&app(&folder, "Acme"), &[model("acme/big")]);
    assert!(html.contains("http://127.0.0.1:8790/v1"));
    assert!(html.contains("acme/big"));
    assert!(html.contains("200,000"));
    let connected = html
        .split(r#"<table id="providers">"#)
        .nth(1)
        .and_then(|rest| rest.split("</table>").next())
        .unwrap();
    assert!(connected.contains("Acme") && !connected.contains("Other"));
    let available = html
        .split("Connect a provider")
        .nth(1)
        .and_then(|rest| rest.split("</section>").next())
        .unwrap();
    assert!(html.contains("/v1/chat/completions \\\n  -H "));
    assert!(available.contains("Other") && !available.contains("Acme"));
}

#[tokio::test]
async fn with_nothing_connected_it_starts_with_connecting() {
    let folder = Folder::new("empty");
    let mut registry = Registry::default();
    registry.insert("acme", provider("Acme"));
    registry.insert("other", provider("Other"));
    let credentials = Credentials::open(folder.0.join("credentials.toml")).unwrap();
    let html = page(&App::new(registry, credentials), &[]);
    assert!(html.contains("2 providers"));
    assert!(!html.contains("role=\"tablist\"") && !html.contains("curl "));
    let connect = html.find("provider-soup connect").unwrap();
    assert!(connect < html.find("id=\"address\"").unwrap());
}

#[tokio::test]
async fn sorts_models_the_way_people_do() {
    let folder = Folder::new("sort");
    let models = ["acme/m-10", "acme/m-2", "acme/m-1"].map(model);
    let html = page(&app(&folder, "Acme"), &models);
    let at = |id: &str| html.find(&format!(r#"aria-label="Copy {id}""#)).unwrap();
    assert!(at("acme/m-1") < at("acme/m-2") && at("acme/m-2") < at("acme/m-10"));
}

#[tokio::test]
async fn names_what_is_wrong() {
    let folder = Folder::new("wrong");
    let providers = folder.0.join("providers");
    for (id, text) in [
        ("broken", "name = <b>"),
        (
            "mine",
            r#"
name = "Mine"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[auth]
type = "none"
[models]
list_path = "/models"
"#,
        ),
    ] {
        std::fs::create_dir_all(providers.join(id)).unwrap();
        std::fs::write(providers.join(id).join("provider.toml"), text).unwrap();
    }
    std::fs::write(folder.0.join("config.toml"), "speed = 1").unwrap();
    let mut registry = Registry::default();
    registry.add_dir(&providers);
    let credentials = Credentials::open(folder.0.join("credentials.toml"))
        .unwrap()
        .for_registry(&registry);
    credentials.connect("mine").unwrap();
    let app = App::new(registry, credentials);
    let models = provider_soup::models::list(&app, true).await;
    let html = page(&app, &models);
    assert!(html.contains("providers/broken/provider.toml"));
    assert!(html.contains("config.toml") && !html.contains("<b>"));
    assert!(html.contains("Could not list its models: Could not reach Mine"));
    assert!(html.contains(r#"<span class="custom">custom</span>"#));
}

#[tokio::test]
async fn never_shows_a_key() {
    let folder = Folder::new("key");
    assert!(!page(&app(&folder, "Acme"), &[model("acme/big")]).contains(KEY));
}

#[tokio::test]
async fn escapes_what_providers_say() {
    let folder = Folder::new("escape");
    let bad = r#"acme/<img src=x onerror=alert(1)>"'&"#;
    let html = page(&app(&folder, "<script>alert(2)</script>"), &[model(bad)]);
    assert!(!html.contains("<img"));
    assert!(!html.contains("<script>alert"));
    assert!(html.contains("acme/&lt;img src=x onerror=alert(1)&gt;&quot;&#39;&amp;"));
}

#[tokio::test]
async fn the_example_never_uses_a_model_name_a_shell_would_run() {
    let folder = Folder::new("shell");
    let html = page(&app(&folder, "Acme"), &[model("acme/x'$(reboot)")]);
    let example = html.split("<h2").next().unwrap();
    assert!(!example.contains("reboot"));
    assert!(example.contains("PROVIDER/MODEL"));
    let html = page(
        &app(&folder, "Acme"),
        &[model("acme/text-embedding"), model("acme/chat")],
    );
    let example = html.split("<h2").next().unwrap();
    assert!(example.contains("acme/chat") && !example.contains("embedding"));
}

#[tokio::test]
async fn loads_nothing_from_elsewhere() {
    let folder = Folder::new("outside");
    let html = page(&app(&folder, "Acme"), &[model("acme/big")]);
    for outside in ["src=", "@import", "url(", "fetch(", "https://"] {
        assert!(!html.contains(outside), "{outside}");
    }
    assert!(html.contains("default-src 'none'"));
    let again = page(&app(&folder, "Acme"), &[]);
    let nonce = |html: &str| {
        html.split("script-src 'nonce-")
            .nth(1)
            .and_then(|rest| rest.split('\'').next())
            .map(str::to_owned)
    };
    assert_ne!(nonce(&html), nonce(&again));
}
