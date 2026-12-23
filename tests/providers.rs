use provider_soup::cli::{dollars, natural, search};
use provider_soup::config::Auth;
use provider_soup::registry::Registry;
use std::path::PathBuf;

const GOOD: &str = r#"
name = "Good"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[auth]
type = "none"
[models]
list_path = "/models"
"#;

struct Folder(PathBuf);

impl Folder {
    fn with(name: &str, files: &[(&str, &str)]) -> Self {
        let path = std::env::temp_dir().join(format!("soup-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        for (id, text) in files {
            std::fs::create_dir_all(path.join(id)).unwrap();
            std::fs::write(path.join(id).join("provider.toml"), text).unwrap();
        }
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn every_built_in_provider_is_valid() {
    let registry = Registry::builtin().unwrap_or_else(|e| panic!("{e}"));
    assert!(registry.iter().count() >= 3);
}

#[test]
fn a_model_id_may_contain_slashes() {
    let registry = Registry::builtin().unwrap();
    let (id, _, model) = registry.resolve("openai/org/model").unwrap();
    assert_eq!((id, model), ("openai", "org/model"));
    assert!(registry.resolve("nobody/model").is_none());
}

#[test]
fn one_environment_key_never_goes_to_two_services() {
    let registry = Registry::builtin().unwrap();
    let mut owners = std::collections::BTreeMap::new();
    for (id, config) in registry.iter() {
        let Auth::ApiKey { env, .. } = &config.auth else {
            continue;
        };
        let host = config.base_url.split('/').nth(2).unwrap_or_default();
        for name in env {
            let (owner, first) = owners.entry(name.clone()).or_insert((id, host));
            assert_eq!(*first, host, "{name} is read by both {owner} and {id}");
        }
    }
}

#[test]
fn a_bad_file_is_left_out_and_reported() {
    let folder = Folder::with(
        "bad",
        &[("good", GOOD), ("bad", "name = 1"), ("groq", "nonsense")],
    );
    let mut registry = Registry::builtin().unwrap();
    registry.add_dir(&folder.0);
    assert!(registry.get("good").is_some() && registry.get("openai").is_some());
    assert!(registry.get("bad").is_none() && registry.get("groq").is_none());
    let problems: Vec<&str> = registry.problems().iter().map(|p| p.id.as_str()).collect();
    assert_eq!(problems, ["bad", "groq"]);
}

#[test]
fn providers_from_the_users_folder_are_custom() {
    let folder = Folder::with("custom", &[("good", GOOD), ("openai", GOOD)]);
    let mut registry = Registry::builtin().unwrap();
    assert!(!registry.is_custom("openai"));
    registry.add_dir(&folder.0);
    assert!(registry.is_custom("good") && registry.is_custom("openai"));
    assert!(!registry.is_custom("anthropic") && !registry.is_custom("nobody"));
    assert!(Registry::is_builtin("openai") && !Registry::is_builtin("good"));
    registry.add_dir(&folder.0.join("missing"));
    assert!(registry.problems().is_empty());
}

#[test]
fn search_puts_the_best_match_first() {
    let registry = Registry::builtin().unwrap();
    for (query, first) in [
        ("OpenAI", "openai"),
        ("open ai", "openai"),
        ("anthropic", "anthropic"),
        ("claude", "anthropic"),
        ("grok", "xai"),
        ("lm studio", "lm-studio"),
        ("openr", "openrouter"),
    ] {
        let found = search(&registry, query);
        assert_eq!(found.first().map(|(id, _)| *id), Some(first), "{query}");
    }
    assert!(search(&registry, "zzzz").is_empty());
    assert!(search(&registry, " - ").is_empty());
}

#[test]
fn prices_are_readable_whatever_their_size() {
    for (price, text) in [
        (0.0001, "$0.0001"),
        (0.075, "$0.075"),
        (0.15000000000000002, "$0.15"),
        (0.12345, "$0.12345"),
        (2.5, "$2.50"),
        (59.99999999999999, "$60.00"),
        (600.0, "$600.00"),
    ] {
        assert_eq!(dollars(price, 6), text);
    }
    assert_eq!(dollars(0.0, 1), "$0.00");
    assert_eq!(dollars(0.000_42, 1), "$0.0004");
    assert_eq!(dollars(12.3456, 1), "$12.35");
}

#[test]
fn numbers_in_names_are_ordered_by_value() {
    let mut names = ["m-10", "m-2", "M-1", "m-2-x", "m-02", "m"];
    names.sort_by(|a, b| natural(a, b));
    assert_eq!(names, ["m", "M-1", "m-02", "m-2", "m-2-x", "m-10"]);
}
