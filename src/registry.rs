//! Every known provider: the built-in files, then the user's own.

use crate::config::{ConfigError, ProviderConfig};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const BUILTIN: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/builtin.rs"));

/// The providers by ID.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    providers: BTreeMap<String, ProviderConfig>,
    custom: BTreeSet<String>,
    problems: Vec<ConfigError>,
}

impl Registry {
    /// Loads the providers built into the program.
    ///
    /// # Errors
    ///
    /// Returns the first file that is not valid.
    pub fn builtin() -> Result<Self, ConfigError> {
        let mut registry = Self::default();
        for (id, text) in BUILTIN {
            registry.insert(id, ProviderConfig::parse(id, text)?);
        }
        Ok(registry)
    }

    /// Adds every `<id>/provider.toml` under the user's folder `dir`, replacing providers of
    /// the same ID. A file that cannot be used is left out and reported by
    /// [`Registry::problems`], and a built-in provider of that ID is left out with it. A
    /// missing `dir` adds nothing.
    pub fn add_dir(&mut self, dir: &Path) {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                self.problems.push(ConfigError {
                    id: String::new(),
                    reason: e.to_string(),
                });
                return;
            }
        };
        let mut folders: Vec<_> = entries.flatten().map(|entry| entry.path()).collect();
        folders.sort();
        for folder in folders {
            let file = folder.join("provider.toml");
            if std::fs::symlink_metadata(&file).is_err() {
                continue;
            }
            let id = folder
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let read = std::fs::read_to_string(&file)
                .map_err(|e| ConfigError {
                    id: id.clone(),
                    reason: e.to_string(),
                })
                .and_then(|text| ProviderConfig::parse(&id, &text));
            match read {
                Ok(config) => {
                    self.insert(&id, config);
                    self.custom.insert(id);
                }
                Err(problem) => {
                    self.providers.remove(&id);
                    self.problems.push(problem);
                }
            }
        }
    }

    /// The user's files that [`Registry::add_dir`] left out, and why.
    pub fn problems(&self) -> &[ConfigError] {
        &self.problems
    }

    /// Whether provider `id` was read from the user's folder, even when it replaces a built-in
    /// one.
    pub fn is_custom(&self, id: &str) -> bool {
        self.custom.contains(id)
    }

    /// Whether a provider called `id` is built into the program.
    pub fn is_builtin(id: &str) -> bool {
        BUILTIN.iter().any(|(builtin, _)| *builtin == id)
    }

    /// Adds or replaces one provider.
    pub fn insert(&mut self, id: &str, config: ProviderConfig) {
        self.providers.insert(id.into(), config);
    }

    /// The provider called `id`.
    pub fn get(&self, id: &str) -> Option<&ProviderConfig> {
        self.providers.get(id)
    }

    /// Every provider, ordered by ID.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ProviderConfig)> {
        self.providers
            .iter()
            .map(|(id, config)| (id.as_str(), config))
    }

    /// Splits `provider/model` into a known provider and its model ID, which may itself
    /// contain slashes.
    pub fn resolve<'a>(&'a self, model: &'a str) -> Option<(&'a str, &'a ProviderConfig, &'a str)> {
        let (id, model) = model.split_once('/')?;
        let (id, config) = self.providers.get_key_value(id)?;
        (!model.is_empty()).then_some((id.as_str(), config, model))
    }
}
