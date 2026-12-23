use provider_soup::config::{Format, ProviderConfig};
use provider_soup::credentials::Credentials;
use provider_soup::error::Error;
use provider_soup::registry::Registry;
use provider_soup::router::{Alias, Settings, Target, resolve, settings_problem};
use provider_soup::server::App;
use std::fs;
use std::path::{Path, PathBuf};

struct Fixture {
    folder: PathBuf,
    app: App,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn provider(address: &str, models: &[&str]) -> ProviderConfig {
    let known: String = models
        .iter()
        .map(|id| format!("[[models.known]]\nid = \"{id}\"\n"))
        .collect();
    let text = format!(
        "name = \"T\"\nkind = \"local\"\nwebsite = \"w\"\ndocs = \"d\"\nformat = \"openai_chat\"\nbase_url = \"http://{address}/v1\"\nauth = {{ type = \"none\" }}\n{known}"
    );
    ProviderConfig::parse("test", &text).unwrap()
}

impl Fixture {
    fn new(name: &str, settings: &str) -> Self {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("router-{name}-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("config.toml"), settings).unwrap();
        let credentials = Credentials::open(folder.join("credentials.toml")).unwrap();
        let mut registry = Registry::default();
        for (id, address, models) in [
            ("groq", "a", &["x", "shared", "org/deep"][..]),
            ("cerebras", "b", &["y", "shared"]),
            ("off", "c", &["z", "x"]),
            ("vllm", "d", &["same"]),
            ("sglang", "d", &["same"]),
        ] {
            registry.insert(id, provider(address, models));
            if id != "off" {
                credentials.connect(id).unwrap();
            }
        }
        let app = App::new(registry, credentials);
        Self { folder, app }
    }

    async fn names(&self, model: &str) -> Result<Vec<String>, Error> {
        let targets = resolve(&self.app, model).await?;
        let name = |t: Target| format!("{}/{}", t.provider, t.model);
        Ok(targets.into_iter().map(name).collect())
    }
}

#[tokio::test]
async fn a_provider_and_model_need_not_be_listed() {
    let fixture = Fixture::new("explicit", "");
    for name in ["groq/x", "groq/new", "groq/org/deep", "off/z"] {
        assert_eq!(fixture.names(name).await.unwrap(), [name]);
    }
}

#[tokio::test]
async fn a_bare_name_works_when_one_connected_provider_has_it() {
    let fixture = Fixture::new("bare", "");
    assert_eq!(fixture.names("x").await.unwrap(), ["groq/x"]);
    assert_eq!(fixture.names("org/deep").await.unwrap(), ["groq/org/deep"]);
    let error = fixture.names("shared").await.unwrap_err();
    assert_eq!(error.status, 400);
    assert!(
        error.message.contains("cerebras/shared, groq/shared"),
        "{error}"
    );
    for name in ["z", "nobody/x", "", "groq/", "/x"] {
        assert_eq!(
            fixture.names(name).await.unwrap_err().status,
            404,
            "{name:?}"
        );
    }
}

#[tokio::test]
async fn providers_at_one_address_are_one_choice() {
    let fixture = Fixture::new("address", "");
    assert_eq!(fixture.names("same").await.unwrap().len(), 1);
}

#[tokio::test]
async fn aliases_give_the_order_to_try() {
    let settings = r#"
[aliases]
fast = ["cerebras/y", "groq/x"]
one = "x"
mixed = ["off/z", "groq/x"]
absent = ["off/z"]
"groq/x" = "cerebras/y"
broken = ["nowhere"]
"#;
    let fixture = Fixture::new("aliases", settings);
    for (name, wanted) in [
        ("fast", &["cerebras/y", "groq/x"][..]),
        ("one", &["groq/x"]),
        ("mixed", &["groq/x"]),
        ("absent", &["off/z"]),
        ("groq/x", &["cerebras/y"]),
    ] {
        assert_eq!(fixture.names(name).await.unwrap(), wanted, "{name}");
    }
    assert_eq!(fixture.names("broken").await.unwrap_err().status, 404);

    fs::write(
        fixture.folder.join("config.toml"),
        "[aliases]\nfast = \"groq/new\"",
    )
    .unwrap();
    assert_eq!(fixture.names("fast").await.unwrap(), ["groq/new"]);
}

#[tokio::test]
async fn a_mistake_in_the_settings_leaves_the_last_ones_in_use() {
    let fixture = Fixture::new("mistake", "[aliases]\nfast = \"groq/x\"\n");
    assert_eq!(fixture.names("fast").await.unwrap(), ["groq/x"]);
    assert_eq!(settings_problem(&fixture.app), None);
    fs::write(
        fixture.folder.join("config.toml"),
        "[aliases]\nfast = 3\nnew = \"groq/x\"\n",
    )
    .unwrap();
    assert_eq!(fixture.names("fast").await.unwrap(), ["groq/x"]);
    assert_eq!(fixture.names("groq/new").await.unwrap(), ["groq/new"]);
    let problem = settings_problem(&fixture.app).unwrap();
    let error = fixture.names("new").await.unwrap_err();
    assert_eq!(error.status, 404);
    assert!(error.message.contains(&problem.message), "{error}");

    fs::write(
        fixture.folder.join("config.toml"),
        "[aliases]\nnew = \"groq/x\"\n",
    )
    .unwrap();
    assert_eq!(settings_problem(&fixture.app), None);
    assert_eq!(fixture.names("new").await.unwrap(), ["groq/x"]);
}

#[test]
fn a_wrong_alias_is_named_with_what_it_may_be() {
    let fixture = Fixture::new("alias", "");
    for value in ["3", "[]", "[\"a/b\", 3]", "{ a = 1 }"] {
        let text = format!("[aliases]\nsmart = {value}");
        fs::write(fixture.folder.join("config.toml"), text).unwrap();
        let error = Settings::load(&fixture.folder).unwrap_err();
        let wanted = "the alias \"smart\" must be a model such as \"openai/gpt-5\", or a list";
        assert!(error.message.contains(wanted), "{error}");
    }
}

#[test]
fn settings_are_checked() {
    let fixture = Fixture::new(
        "settings",
        "hosts = [\"soup.lan\"]\n[aliases]\na = \"p/m\"\n",
    );
    let settings = Settings::load(&fixture.folder).unwrap();
    assert_eq!(settings.hosts, ["soup.lan"]);
    assert_eq!(settings.aliases["a"], Alias::One("p/m".into()));
    for text in [
        "alias = 1",
        "[aliases]\na = []",
        "[aliases]\na = 1",
        "hosts = \"x\"",
        "=",
    ] {
        fs::write(fixture.folder.join("config.toml"), text).unwrap();
        let error = Settings::load(&fixture.folder).unwrap_err();
        assert!(error.message.contains("config.toml"), "{error}");
        assert!(!error.is_transient());
    }
    fs::remove_file(fixture.folder.join("config.toml")).unwrap();
    let none = Settings::load(&fixture.folder).unwrap();
    assert_eq!(none, Settings::default());
}

#[test]
fn a_models_own_format_is_used() {
    let mut config = provider("a", &["x", "y"]);
    config.models.known[0].format = Some(Format::AnthropicMessages);
    let format = |model: &str| Target::new("p", &config, model).format;
    assert_eq!(format("x"), Format::AnthropicMessages);
    assert_eq!(format("y"), Format::OpenaiChat);
    assert_eq!(format("other"), Format::OpenaiChat);
}
