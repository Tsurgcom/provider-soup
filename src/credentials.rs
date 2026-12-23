//! The user's keys and per-provider values, kept in one private file.

use crate::config::{Auth, ProviderConfig};
use crate::error::Error;
use crate::registry::Registry;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::SystemTime;

/// The stored keys and values. Copies share one store, and changes another process makes to
/// the file are picked up.
#[derive(Clone)]
pub struct Credentials {
    path: Arc<PathBuf>,
    cache: Arc<RwLock<Cache>>,
    known: Arc<BTreeMap<String, Known>>,
}

struct Known {
    address: String,
    custom: bool,
}

#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct Entry {
    #[serde(skip_serializing_if = "Option::is_none")]
    address: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    variables: BTreeMap<String, String>,
}

type Entries = BTreeMap<String, Entry>;

#[derive(Default)]
struct Cache {
    stamp: Option<Stamp>,
    entries: Arc<Entries>,
}

#[derive(Clone, PartialEq, Eq)]
struct Stamp {
    modified: Option<SystemTime>,
    length: u64,
    file: u64,
}

impl Stamp {
    fn of(metadata: &Metadata) -> Self {
        #[cfg(unix)]
        let file = std::os::unix::fs::MetadataExt::ino(metadata);
        #[cfg(not(unix))]
        let file = 0;
        Self {
            modified: metadata.modified().ok(),
            length: metadata.len(),
            file,
        }
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl Credentials {
    /// Opens the file at `path`, usually `credentials.toml` in [`crate::paths::config_dir`].
    /// A missing file holds nothing and is created by the first change.
    ///
    /// # Errors
    ///
    /// Returns why the file cannot be read, without quoting it.
    pub fn open(path: PathBuf) -> Result<Self, Error> {
        let cache = read(&path)?;
        Ok(Self {
            path: Arc::new(path),
            cache: Arc::new(RwLock::new(cache)),
            known: Arc::default(),
        })
    }

    /// The same store, knowing the providers in `registry`. What is stored from then on is
    /// used only while a provider's file names the same address, and a provider from the
    /// user's folder gets values from the environment only once the user connected it.
    #[must_use]
    pub fn for_registry(mut self, registry: &Registry) -> Self {
        let known = registry.iter().map(|(id, config)| {
            let known = Known {
                address: address(config),
                custom: registry.is_custom(id),
            };
            (id.to_owned(), known)
        });
        self.known = Arc::new(known.collect());
        self
    }

    /// The file the credentials are kept in.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The key for provider `id`: the stored one, else the first one found in the environment.
    pub fn key(&self, id: &str, config: &ProviderConfig) -> Option<String> {
        let entry = self.entry(id, config);
        let environment = entry.is_some() || !self.is_custom(id);
        key(entry, config, environment)
    }

    /// The key provider `id` would use once connected, which may be one from the environment
    /// that [`Credentials::key`] holds back until then.
    pub fn offered_key(&self, id: &str, config: &ProviderConfig) -> Option<String> {
        key(self.entry(id, config), config, true)
    }

    /// The value of a provider's variable: the stored one, else the environment's, else the
    /// default.
    pub fn variable(&self, id: &str, name: &str, config: &ProviderConfig) -> Option<String> {
        let entry = self.entry(id, config);
        let environment = entry.is_some() || !self.is_custom(id);
        variable(entry, name, config, environment)
    }

    /// The value a provider's variable would have once connected, which may be one from the
    /// environment that [`Credentials::variable`] holds back until then.
    pub fn offered_variable(
        &self,
        id: &str,
        name: &str,
        config: &ProviderConfig,
    ) -> Option<String> {
        variable(self.entry(id, config), name, config, true)
    }

    /// Whether what is stored for provider `id` was given for another address than the one in
    /// its file, and is therefore not used.
    pub fn address_changed(&self, id: &str, config: &ProviderConfig) -> bool {
        self.entries().contains_key(id) && self.entry(id, config).is_none()
    }

    /// Stores the key for provider `id`.
    ///
    /// # Errors
    ///
    /// Returns a 400 when the key is empty or cannot be sent, or why saving failed.
    pub fn set_key(&self, id: &str, key: &str) -> Result<(), Error> {
        let key = usable("The key", key)?;
        self.change(|entries| {
            self.edit(entries, id).key = Some(key);
            true
        })
        .map(drop)
    }

    /// Stores the value of one of provider `id`'s variables.
    ///
    /// # Errors
    ///
    /// Returns a 400 when the value is empty or cannot be sent, or why saving failed.
    pub fn set_variable(&self, id: &str, name: &str, value: &str) -> Result<(), Error> {
        let value = usable("The value", value)?;
        self.change(|entries| {
            let variables = &mut self.edit(entries, id).variables;
            variables.insert(name.into(), value);
            true
        })
        .map(drop)
    }

    /// Forgets everything stored for provider `id`. Returns whether anything was.
    ///
    /// # Errors
    ///
    /// Returns why saving failed.
    pub fn remove(&self, id: &str) -> Result<bool, Error> {
        self.change(|entries| entries.remove(id).is_some())
    }

    /// Connects a provider that needs no key. Storing a key or a value connects one too.
    ///
    /// # Errors
    ///
    /// Returns why saving failed.
    pub fn connect(&self, id: &str) -> Result<(), Error> {
        self.change(|entries| {
            let before = entries.get(id).cloned();
            let after = self.edit(entries, id);
            before.as_ref() != Some(after)
        })
        .map(drop)
    }

    /// Whether the user connected provider `id` and everything needed to call it is there. A
    /// key in the environment connects a built-in provider that needs one; a provider that
    /// works without a key, or comes from the user's folder, is connected only once something
    /// is stored for it.
    pub fn is_connected(&self, id: &str, config: &ProviderConfig) -> bool {
        let authorised = match &config.auth {
            Auth::None | Auth::ApiKey { optional: true, .. } => self.entry(id, config).is_some(),
            Auth::ApiKey { .. } => self.key(id, config).is_some(),
            Auth::Login { .. } => false,
        };
        authorised
            && config
                .variables
                .keys()
                .all(|name| self.variable(id, name, config).is_some())
    }

    fn is_custom(&self, id: &str) -> bool {
        self.known.get(id).is_some_and(|known| known.custom)
    }

    fn entry(&self, id: &str, config: &ProviderConfig) -> Option<Entry> {
        let entries = self.entries();
        let entry = entries.get(id)?;
        let same = match &entry.address {
            Some(given) => *given == address(config),
            None => !self.is_custom(id),
        };
        same.then(|| entry.clone())
    }

    fn edit<'a>(&self, entries: &'a mut Entries, id: &str) -> &'a mut Entry {
        let entry = entries.entry(id.into()).or_default();
        if let Some(known) = self.known.get(id) {
            let same = match &entry.address {
                Some(given) => *given == known.address,
                None => !known.custom,
            };
            if !same {
                *entry = Entry::default();
            }
            entry.address = Some(known.address.clone());
        }
        entry
    }

    fn entries(&self) -> Arc<Entries> {
        let stamp = fs::metadata(self.path.as_path())
            .ok()
            .map(|m| Stamp::of(&m));
        {
            let cache = self.cache.read().unwrap_or_else(PoisonError::into_inner);
            if cache.stamp == stamp {
                return cache.entries.clone();
            }
        }
        let mut cache = self.cache.write().unwrap_or_else(PoisonError::into_inner);
        if let Ok(fresh) = read(&self.path) {
            *cache = fresh;
        }
        cache.entries.clone()
    }

    fn change(&self, edit: impl FnOnce(&mut Entries) -> bool) -> Result<bool, Error> {
        let path =
            fs::canonicalize(self.path.as_path()).unwrap_or_else(|_| self.path.to_path_buf());
        let folder = path.parent().unwrap_or(Path::new("."));
        let failed = |e: std::io::Error| unusable(&self.path, "could not be saved", &e);
        create_private_folder(folder).map_err(failed)?;
        let lock = private(OpenOptions::new().write(true).create(true).truncate(false))
            .open(folder.join(".credentials.lock"))
            .map_err(failed)?;
        lock.lock().map_err(failed)?;

        let mut entries = Entries::clone(&*read(&path)?.entries);
        if !edit(&mut entries) {
            return Ok(false);
        }
        let text = toml::to_string(&entries)
            .map_err(|_| Error::new(500, "credentials", "The credentials could not be saved."))?;
        let temporary = folder.join(format!(".credentials.{}.tmp", std::process::id()));
        let replaced = replace(&temporary, &path, &text);
        if replaced.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        replaced.map_err(failed)?;
        *self.cache.write().unwrap_or_else(PoisonError::into_inner) = read(&path)?;
        Ok(true)
    }
}

fn address(config: &ProviderConfig) -> String {
    let mut address = config.base_url.clone();
    for (name, variable) in &config.variables {
        if let Some(default) = &variable.default {
            address = address.replace(&format!("{{{name}}}"), &format!("{{{name}={default}}}"));
        }
    }
    if let Auth::ApiKey { header, .. } = &config.auth {
        address.push(' ');
        address.push_str(&header.to_ascii_lowercase());
    }
    address
}

fn key(entry: Option<Entry>, config: &ProviderConfig, environment: bool) -> Option<String> {
    let stored = entry.and_then(|entry| entry.key);
    match &config.auth {
        Auth::ApiKey { env, .. } => {
            stored.or_else(|| from_environment(env).filter(|_| environment))
        }
        Auth::Login { .. } => stored,
        Auth::None => None,
    }
}

fn variable(
    entry: Option<Entry>,
    name: &str,
    config: &ProviderConfig,
    environment: bool,
) -> Option<String> {
    let variable = config.variables.get(name)?;
    entry
        .and_then(|mut entry| entry.variables.remove(name))
        .or_else(|| from_environment(&variable.env).filter(|_| environment))
        .or_else(|| variable.default.clone())
}

#[cfg(unix)]
fn tighten(path: &Path, file: &File, metadata: &Metadata) {
    use std::os::unix::fs::PermissionsExt;
    if metadata.permissions().mode() & 0o077 != 0
        && let Err(e) = file.set_permissions(fs::Permissions::from_mode(0o600))
    {
        eprintln!(
            "Warning: others may be able to read the keys in {}, and that could not be changed: {e}",
            path.display()
        );
    }
}

#[cfg(not(unix))]
fn tighten(_: &Path, _: &File, _: &Metadata) {}

fn read(path: &Path) -> Result<Cache, Error> {
    let failed = |e: std::io::Error| unusable(path, "could not be read", &e);
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Cache::default()),
        Err(e) => return Err(failed(e)),
    };
    let metadata = file.metadata().map_err(failed)?;
    tighten(path, &file, &metadata);
    let stamp = Stamp::of(&metadata);
    let mut text = String::new();
    std::io::Read::read_to_string(&mut file, &mut text).map_err(failed)?;
    let entries = toml::from_str(&text).map_err(|e: toml::de::Error| {
        let line = e
            .span()
            .and_then(|span| text.get(..span.start))
            .map_or(1, |before| before.matches('\n').count() + 1);
        Error::new(
            500,
            "credentials",
            format!("{} is not valid near line {line}.", path.display()),
        )
    })?;
    Ok(Cache {
        stamp: Some(stamp),
        entries: Arc::new(entries),
    })
}

fn replace(temporary: &Path, path: &Path, text: &str) -> std::io::Result<()> {
    match fs::remove_file(temporary) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut file = private(OpenOptions::new().write(true).create_new(true)).open(temporary)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    fs::rename(temporary, path)
}

fn private(options: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(options, 0o600);
    options
}

fn create_private_folder(folder: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder)
}

fn unusable(path: &Path, problem: &str, error: &std::io::Error) -> Error {
    Error::new(
        500,
        "credentials",
        format!("{} {problem}: {error}", path.display()),
    )
}

fn usable(what: &str, value: &str) -> Result<String, Error> {
    let value = value.trim();
    if value.is_empty() {
        return Err(Error::new(
            400,
            "invalid_value",
            format!("{what} is empty."),
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(Error::new(
            400,
            "invalid_value",
            format!("{what} contains a line break or another control character."),
        ));
    }
    Ok(value.into())
}

fn from_environment(names: &[String]) -> Option<String> {
    names
        .iter()
        .filter_map(|name| std::env::var(name).ok())
        .map(|value| value.trim().to_owned())
        .find(|value| !value.is_empty())
}
