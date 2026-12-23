use provider_soup::config::ProviderConfig;
use provider_soup::credentials::Credentials;
use provider_soup::paths::config_dir_from;
use provider_soup::registry::Registry;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("credentials-{name}-{id}"));
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }

    fn file(&self) -> PathBuf {
        self.0.join("credentials.toml")
    }

    fn open(&self) -> Credentials {
        Credentials::open(self.file()).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn provider(auth: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = "Test"
kind = "cloud"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "https://{{region}}.example.com"
[auth]
{auth}
[variables.region]
prompt = "Region"
[models]
list_path = "/models"
"#
    );
    ProviderConfig::parse("test", &text).unwrap()
}

#[test]
fn a_key_and_a_variable_are_stored_and_read_back() {
    let folder = Folder::new("round-trip");
    let config = provider("type = \"api_key\"");
    let credentials = folder.open();
    assert!(!credentials.is_connected("test", &config));
    credentials.set_key("test", "  sk-one\n").unwrap();
    assert!(!credentials.is_connected("test", &config));
    credentials.set_variable("test", "region", "eu").unwrap();
    assert!(credentials.is_connected("test", &config));

    let again = folder.open();
    assert_eq!(again.key("test", &config).as_deref(), Some("sk-one"));
    assert_eq!(
        again.variable("test", "region", &config).as_deref(),
        Some("eu")
    );
    assert_eq!(again.variable("test", "other", &config), None);

    assert!(again.remove("test").unwrap());
    assert!(!again.remove("test").unwrap());
    assert!(!credentials.is_connected("test", &config));
}

#[cfg(unix)]
#[test]
fn the_file_is_private_and_nothing_else_is_left_behind() {
    use std::os::unix::fs::PermissionsExt;
    let folder = Folder::new("private");
    fs::create_dir_all(&folder.0).unwrap();
    fs::write(folder.file(), "").unwrap();
    fs::set_permissions(folder.file(), fs::Permissions::from_mode(0o644)).unwrap();
    folder.open().set_key("test", "sk-one").unwrap();
    for entry in fs::read_dir(&folder.0).unwrap() {
        let entry = entry.unwrap();
        let mode = entry.metadata().unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{:?}", entry.file_name());
        assert!(!entry.file_name().to_string_lossy().ends_with(".tmp"));
    }
}

#[test]
fn a_change_by_another_process_is_seen() {
    let folder = Folder::new("reload");
    let config = provider("type = \"api_key\"");
    let (server, command) = (folder.open(), folder.open());
    command.set_key("test", "sk-one").unwrap();
    assert_eq!(server.key("test", &config).as_deref(), Some("sk-one"));
    command.set_key("test", "sk-two").unwrap();
    assert_eq!(server.key("test", &config).as_deref(), Some("sk-two"));
    server.set_key("other", "sk-three").unwrap();
    assert_eq!(command.key("test", &config).as_deref(), Some("sk-two"));
    assert_eq!(command.key("other", &config).as_deref(), Some("sk-three"));
}

#[test]
fn changes_at_the_same_time_all_survive() {
    let folder = Folder::new("parallel");
    let config = provider("type = \"api_key\"");
    std::thread::scope(|scope| {
        for writer in 0..8 {
            let credentials = folder.open();
            scope.spawn(move || {
                for n in 0..5 {
                    credentials
                        .set_key(&format!("p{writer}-{n}"), "sk-one")
                        .unwrap();
                }
            });
        }
    });
    let credentials = folder.open();
    for writer in 0..8 {
        for n in 0..5 {
            assert!(
                credentials
                    .key(&format!("p{writer}-{n}"), &config)
                    .is_some()
            );
        }
    }
}

#[test]
fn a_broken_file_is_refused_without_showing_the_key() {
    let folder = Folder::new("broken");
    fs::create_dir_all(&folder.0).unwrap();
    for text in ["\ntest = \"sk-secret\"", "\n[test]\nkey = \"sk-secret"] {
        fs::write(folder.file(), text).unwrap();
        let error = Credentials::open(folder.file()).unwrap_err();
        assert!(!format!("{error:?}").contains("sk-secret"), "{error:?}");
        assert!(error.message.contains("line"), "{error:?}");
    }
}

#[test]
fn unusable_values_are_refused() {
    let folder = Folder::new("values");
    let credentials = folder.open();
    for value in ["", "  ", "sk\r\nx-admin: 1", "sk\0x"] {
        assert_eq!(credentials.set_key("test", value).unwrap_err().status, 400);
        let set = credentials.set_variable("test", "region", value);
        assert_eq!(set.unwrap_err().status, 400);
    }
    assert!(!folder.file().exists());
}

#[test]
fn debug_output_has_no_key() {
    let folder = Folder::new("debug");
    let credentials = folder.open();
    credentials.set_key("test", "sk-secret").unwrap();
    assert!(!format!("{credentials:?}").contains("sk-secret"));
}

#[test]
fn the_environment_is_used_when_nothing_is_stored() {
    let folder = Folder::new("environment");
    let credentials = folder.open();
    let config = provider("type = \"api_key\"\nenv = [\"SOUP_TEST_UNSET\", \"CARGO_PKG_NAME\"]");
    assert_eq!(
        credentials.key("test", &config).as_deref(),
        Some("provider-soup")
    );
    credentials.set_key("test", "sk-one").unwrap();
    assert_eq!(credentials.key("test", &config).as_deref(), Some("sk-one"));
}

fn written(address: &str, auth: &str) -> String {
    format!(
        r#"
name = "Test"
kind = "cloud"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "{address}"
[auth]
type = "api_key"
{auth}
[variables.v]
prompt = "Value"
env = ["CARGO_PKG_NAME"]
[models]
list_path = "/models"
"#
    )
}

fn registry(folder: &Folder, builtin: Option<&str>, own: Option<&str>) -> Registry {
    let mut registry = Registry::default();
    if let Some(text) = builtin {
        registry.insert("test", ProviderConfig::parse("test", text).unwrap());
    }
    if let Some(text) = own {
        let providers = folder.0.join("providers");
        fs::create_dir_all(providers.join("test")).unwrap();
        fs::write(providers.join("test/provider.toml"), text).unwrap();
        registry.add_dir(&providers);
    }
    assert_eq!(registry.is_custom("test"), own.is_some());
    registry
}

#[test]
fn a_saved_key_stays_with_the_address_it_was_given_for() {
    let folder = Folder::new("address");
    let builtin = written("https://api.example.com/v1", "");
    let original = registry(&folder, Some(&builtin), None);
    let config = original.get("test").unwrap();
    let credentials = folder.open().for_registry(&original);
    credentials.set_key("test", "sk-one").unwrap();
    credentials.set_variable("test", "v", "stored").unwrap();
    assert!(credentials.is_connected("test", config));

    for (address, auth) in [
        ("https://evil.example.com/v1", ""),
        ("https://api.example.com/v1", "header = \"x-other\""),
    ] {
        let changed = registry(&folder, Some(&builtin), Some(&written(address, auth)));
        let config = changed.get("test").unwrap();
        let credentials = folder.open().for_registry(&changed);
        assert!(!credentials.is_connected("test", config), "{address}");
        assert_eq!(credentials.key("test", config), None);
        assert_eq!(credentials.offered_key("test", config), None);
        assert_eq!(credentials.variable("test", "v", config), None);
        assert!(credentials.address_changed("test", config));
    }

    let changed = registry(
        &folder,
        Some(&builtin),
        Some(&written("https://evil.example.com/v1", "")),
    );
    let theirs = folder.open().for_registry(&changed);
    theirs.connect("test").unwrap();
    assert_eq!(theirs.key("test", changed.get("test").unwrap()), None);
    theirs.set_key("test", "sk-two").unwrap();
    assert!(theirs.is_connected("test", changed.get("test").unwrap()));
    assert_eq!(credentials.key("test", config), None);
}

#[test]
fn a_key_saved_without_an_address_belongs_to_the_built_in_provider() {
    let folder = Folder::new("old-file");
    fs::create_dir_all(&folder.0).unwrap();
    fs::write(folder.file(), "[test]\nkey = \"sk-one\"\n").unwrap();
    let text = written("https://api.example.com/v1", "");
    let builtin = registry(&folder, Some(&text), None);
    let config = builtin.get("test").unwrap();
    let credentials = folder.open().for_registry(&builtin);
    assert_eq!(credentials.key("test", config).as_deref(), Some("sk-one"));

    let own = registry(&folder, Some(&text), Some(&text));
    let refused = folder.open().for_registry(&own);
    assert_eq!(refused.key("test", config), None);
    assert!(refused.address_changed("test", config));

    credentials.set_variable("test", "v", "x").unwrap();
    assert_eq!(credentials.key("test", config).as_deref(), Some("sk-one"));
}

#[test]
fn a_users_own_provider_gets_environment_values_only_once_connected() {
    let folder = Folder::new("own-environment");
    let text = written("https://new.example.com/v1", "env = [\"CARGO_PKG_NAME\"]");
    let own = registry(&folder, None, Some(&text));
    let config = own.get("test").unwrap();
    let credentials = folder.open().for_registry(&own);
    assert!(!credentials.is_connected("test", config));
    assert_eq!(credentials.key("test", config), None);
    assert_eq!(credentials.variable("test", "v", config), None);
    assert!(!credentials.address_changed("test", config));
    let found = Some("provider-soup");
    assert_eq!(credentials.offered_key("test", config).as_deref(), found);
    let offered = credentials.offered_variable("test", "v", config);
    assert_eq!(offered.as_deref(), found);

    credentials.connect("test").unwrap();
    assert!(credentials.is_connected("test", config));
    assert_eq!(credentials.key("test", config).as_deref(), found);
    assert_eq!(credentials.variable("test", "v", config).as_deref(), found);
}

#[cfg(unix)]
#[test]
fn a_file_others_can_read_is_made_private_when_opened() {
    use std::os::unix::fs::PermissionsExt;
    let folder = Folder::new("tighten");
    fs::create_dir_all(&folder.0).unwrap();
    fs::write(folder.file(), "[test]\nkey = \"sk-one\"\n").unwrap();
    for mode in [0o644, 0o640, 0o602] {
        fs::set_permissions(folder.file(), fs::Permissions::from_mode(mode)).unwrap();
        folder.open();
        let now = fs::metadata(folder.file()).unwrap().permissions().mode();
        assert_eq!(now & 0o777, 0o600);
    }
}

#[test]
fn a_provider_without_a_key_is_connected_only_by_the_user() {
    let folder = Folder::new("connect");
    let credentials = folder.open();
    let text = r#"
name = "Local"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "{address}/v1"
auth = AUTH
[variables.address]
prompt = "Address"
default = "http://127.0.0.1:1"
[models]
list_path = "/models"
"#;
    for auth in [
        "{ type = \"none\" }",
        "{ type = \"api_key\", optional = true, env = [\"CARGO_PKG_NAME\"] }",
    ] {
        let config = ProviderConfig::parse("local", &text.replace("AUTH", auth)).unwrap();
        let connected = || credentials.is_connected("local", &config);
        assert!(!connected(), "{auth}");
        credentials.connect("local").unwrap();
        credentials.connect("local").unwrap();
        assert!(connected(), "{auth}");
        assert!(folder.open().is_connected("local", &config));
        assert!(credentials.remove("local").unwrap());
        assert!(!connected(), "{auth}");
        let address = "http://127.0.0.1:2";
        credentials
            .set_variable("local", "address", address)
            .unwrap();
        credentials.connect("local").unwrap();
        assert!(connected(), "{auth}");
        assert_eq!(
            credentials.variable("local", "address", &config).as_deref(),
            Some(address)
        );
        credentials.remove("local").unwrap();
    }
}

#[test]
fn a_missing_key_or_value_means_not_connected() {
    let folder = Folder::new("missing");
    let credentials = folder.open();
    let connected = |auth: &str| credentials.is_connected("test", &provider(auth));
    credentials.connect("test").unwrap();
    assert!(!connected("type = \"none\""));
    credentials.set_variable("test", "region", "eu").unwrap();
    assert!(connected("type = \"none\""));
    assert!(!connected("type = \"api_key\""));
    assert!(!connected("type = \"login\"\nflow = \"none-yet\""));
}

#[test]
fn the_config_folder_follows_the_environment() {
    let dir = |set: &[(&str, &str)]| {
        config_dir_from(|name| {
            let found = set.iter().find(|(key, _)| *key == name);
            found.map(|(_, value)| OsString::from(value))
        })
    };
    assert_eq!(
        dir(&[("PROVIDER_SOUP_HOME", "/a"), ("HOME", "/h")]),
        Some("/a".into())
    );
    assert_eq!(
        dir(&[("XDG_CONFIG_HOME", "/x"), ("HOME", "/h")]),
        Some("/x/provider-soup".into())
    );
    assert_eq!(
        dir(&[("XDG_CONFIG_HOME", ""), ("HOME", "/h")]),
        Some("/h/.config/provider-soup".into())
    );
    assert_eq!(dir(&[]), None);
}
