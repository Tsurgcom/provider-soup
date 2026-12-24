//! The user's keys and per-provider values: one private file, with the secrets in the OS keychain
//! where there is one.

use crate::config::{Auth, ProviderConfig};
use crate::error::Error;
use crate::keychain::{Keychain, Trouble};
use crate::registry::Registry;
use crate::upstream::is_secret;
use crate::vault::Vault;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The stored keys and values. Copies share one store, and changes another process makes to
/// the file are picked up.
#[derive(Clone)]
pub struct Credentials {
    path: Arc<PathBuf>,
    cache: Arc<RwLock<Cache>>,
    known: Arc<BTreeMap<String, Known>>,
    vault: Arc<Vault>,
    place: Place,
    chosen: bool,
}

/// Where secrets are saved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Place {
    /// The keychain of the operating system.
    Keychain,
    /// The credentials file, as plain text only the user can read.
    #[default]
    File,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    keychain_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_in: Option<Place>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    keychain_leftovers: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    variables: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    keychain_variables: BTreeMap<String, String>,
}

#[derive(Clone)]
enum Slot {
    Key,
    Variable(String),
}

impl Entry {
    fn in_keychain(&self) -> impl Iterator<Item = &String> {
        self.keychain_key
            .iter()
            .chain(self.keychain_variables.values())
    }

    fn is_forgotten(&self) -> bool {
        let left = Self {
            keychain_leftovers: self.keychain_leftovers.clone(),
            ..Self::default()
        };
        !self.keychain_leftovers.is_empty() && *self == left
    }

    fn forget(&mut self) {
        let mut old = std::mem::take(self);
        self.keychain_leftovers = std::mem::take(&mut old.keychain_leftovers);
        self.keychain_leftovers.extend(old.in_keychain().cloned());
    }

    fn save(&mut self, slot: Slot, place: Place, text: String) {
        let old = match slot {
            Slot::Key => {
                let old = self.keychain_key.take();
                self.key = None;
                match place {
                    Place::File => self.key = Some(text),
                    Place::Keychain => self.keychain_key = Some(text),
                }
                old
            }
            Slot::Variable(name) => {
                let old = self.keychain_variables.remove(&name);
                self.variables.remove(&name);
                match place {
                    Place::File => self.variables.insert(name, text),
                    Place::Keychain => self.keychain_variables.insert(name, text),
                };
                old
            }
        };
        self.keychain_leftovers.extend(old);
    }

    fn plain_secrets(&self) -> Vec<(Slot, String)> {
        let variables = self.variables.iter().filter(|(name, _)| is_secret(name));
        let variables =
            variables.map(|(name, value)| (Slot::Variable(name.clone()), value.clone()));
        let key = self.key.iter().map(|key| (Slot::Key, key.clone()));
        key.chain(variables).collect()
    }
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
    /// A missing file holds nothing and is created by the first change. Secrets are saved in the
    /// file, and those in a keychain cannot be read, until [`Credentials::with_keychain`].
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
            vault: Arc::default(),
            place: Place::File,
            chosen: false,
        })
    }

    /// The same store, able to read and delete secrets in `keychain`.
    #[must_use]
    pub fn with_keychain(mut self, keychain: Arc<dyn Keychain>) -> Self {
        self.vault = Arc::new(Vault::new(keychain));
        self
    }

    /// Where a new secret belongs when the user has not said: in the keychain, or in the file
    /// when no keychain can be found.
    ///
    /// # Errors
    ///
    /// Returns why the keychain that is there cannot be used.
    pub fn usual_place(&self) -> Result<Place, Trouble> {
        match self.vault.keychain().and_then(Keychain::probe) {
            Ok(()) => Ok(Place::Keychain),
            Err(trouble) if trouble.is_lasting() => Ok(Place::File),
            Err(trouble) => Err(trouble),
        }
    }

    /// The same store, saving secrets in `place` from now on. When the user `chose` the place,
    /// their secrets are never moved to another one. Otherwise a keychain that turns out to be
    /// unusable here leads to the file.
    #[must_use]
    pub fn saving_in(mut self, place: Place, chose: bool) -> Self {
        self.place = place;
        self.chosen = chose;
        self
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

    /// Reads what provider `id` keeps in the keychain, so that [`Credentials::key`] and
    /// [`Credentials::variable`] have it. The keychain is asked once for each secret. A locked
    /// one holds up nobody for longer than `wait`, and is asked again by a later call.
    ///
    /// # Errors
    ///
    /// Returns why a secret could not be read, and what the user can do.
    pub async fn load(
        &self,
        id: &str,
        config: &ProviderConfig,
        wait: Duration,
    ) -> Result<(), Error> {
        let Some(entry) = self.entry(id, config) else {
            return Ok(());
        };
        let names: Vec<String> = entry.in_keychain().cloned().collect();
        if names.is_empty() {
            return Ok(());
        }
        self.vault.load(&names, wait).await.map_err(|trouble| {
            let name = &config.name;
            let connect = format!("provider-soup connect {id}");
            let (status, advice) = match trouble {
                Trouble::Missing => (401, format!("Connect it again with: {connect}")),
                Trouble::Locked => (503, trouble.advice().into()),
                Trouble::Unattended => (
                    503,
                    format!("Unlock it, or save the key in a file with: {connect} --store file"),
                ),
                _ => (
                    503,
                    format!("Save the key in a file with: {connect} --store file"),
                ),
            };
            let text = format!("The key of {name} is in the keychain, but {trouble}. {advice}");
            Error::new(status, "keychain", text)
        })
    }

    /// Where the key of provider `id` is saved, or its secret values when it has no key. None
    /// when nothing secret is saved, or it is not used because the address changed.
    pub fn place(&self, id: &str, config: &ProviderConfig) -> Option<Place> {
        let entry = self.entry(id, config)?;
        if entry.in_keychain().next().is_some() {
            Some(Place::Keychain)
        } else {
            (!entry.plain_secrets().is_empty()).then_some(Place::File)
        }
    }

    /// A number that changes when what provider `id` is called with does.
    pub fn fingerprint(&self, id: &str, config: &ProviderConfig) -> u64 {
        let mut hasher = DefaultHasher::new();
        let entry = self.entry(id, config).unwrap_or_default();
        match &entry.keychain_key {
            Some(name) => name.hash(&mut hasher),
            None => self.key(id, config).hash(&mut hasher),
        }
        for name in config.variables.keys() {
            match entry.keychain_variables.get(name) {
                Some(name) => name.hash(&mut hasher),
                None => self.variable(id, name, config).hash(&mut hasher),
            }
        }
        hasher.finish()
    }

    /// The key for provider `id`: the stored one, else the first one found in the environment.
    /// One in the keychain is there once [`Credentials::load`] has read it.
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

    /// The environment variables that connected provider `id` takes its key and values from,
    /// because they are not saved.
    pub fn borrowed(&self, id: &str, config: &ProviderConfig) -> Vec<String> {
        if !self.is_connected(id, config) {
            return Vec::new();
        }
        let entry = self.entry(id, config).unwrap_or_default();
        let key = match &config.auth {
            Auth::ApiKey { env, .. } if entry.key.is_none() && entry.keychain_key.is_none() => {
                Some(env)
            }
            _ => None,
        };
        let unsaved = config.variables.iter().filter(|(name, _)| {
            !entry.variables.contains_key(*name) && !entry.keychain_variables.contains_key(*name)
        });
        key.into_iter()
            .chain(unsaved.map(|(_, variable)| &variable.env))
            .filter_map(|names| set_in_environment(names))
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Whether what is stored for provider `id` was given for another address than the one in
    /// its file, and is therefore not used.
    pub fn address_changed(&self, id: &str, config: &ProviderConfig) -> bool {
        let entries = self.entries();
        let stored = entries.get(id).is_some_and(|entry| !entry.is_forgotten());
        stored && self.entry(id, config).is_none()
    }

    /// Stores the key for provider `id`.
    ///
    /// # Errors
    ///
    /// Returns a 400 when the key is empty or cannot be sent, or why saving failed.
    pub fn set_key(&self, id: &str, key: &str) -> Result<(), Error> {
        let key = usable("The key", key)?;
        self.save(id, vec![(Slot::Key, key)])
    }

    /// Stores the value of one of provider `id`'s variables. A value whose name says it is
    /// secret is kept where the keys are, any other in the file.
    ///
    /// # Errors
    ///
    /// Returns a 400 when the value is empty or cannot be sent, or why saving failed.
    pub fn set_variable(&self, id: &str, name: &str, value: &str) -> Result<(), Error> {
        let value = usable("The value", value)?;
        let slot = Slot::Variable(name.into());
        if is_secret(name) {
            return self.save(id, vec![(slot, value)]);
        }
        self.change(|entries| {
            self.edit(entries, id).save(slot, Place::File, value);
            true
        })
        .map(drop)
    }

    /// Forgets everything stored for provider `id`. Returns whether anything was.
    ///
    /// # Errors
    ///
    /// Returns why saving failed, or that the provider is forgotten but the keychain kept its
    /// secrets. Calling this again tries to delete those again.
    pub fn remove(&self, id: &str) -> Result<bool, Error> {
        let lock = self.lock()?;
        let removed = self.write(&lock, |entries| {
            let Some(entry) = entries.get_mut(id) else {
                return false;
            };
            entry.forget();
            if entry.keychain_leftovers.is_empty() {
                entries.remove(id);
            }
            true
        })?;
        match self.clean_up(&lock) {
            Err(trouble) if self.entries().contains_key(id) => Err(Error::new(
                503,
                "keychain",
                format!(
                    "{id} is disconnected, but its key could not be deleted from the keychain: {trouble}. Try again with: provider-soup disconnect {id}"
                ),
            )),
            _ => Ok(removed),
        }
    }

    /// Moves the secrets in the file to the keychain, except those the user chose to keep
    /// there. Each is deleted from the file once the keychain has given it back unchanged.
    /// Returns how many were moved, which is none when no keychain can be found.
    ///
    /// # Errors
    ///
    /// Returns why some of them stay in the file, where they still work.
    pub fn move_to_keychain(&self) -> Result<usize, Error> {
        let lock = self.lock()?;
        let cleaned = self.clean_up(&lock);
        let entries = read(&lock.path)?.entries;
        let plain = entries
            .iter()
            .filter(|(_, entry)| entry.keep_in != Some(Place::File))
            .map(|(id, entry)| (id, entry.plain_secrets()))
            .filter(|(_, secrets)| !secrets.is_empty());
        let mut moved = 0;
        for (at, (id, secrets)) in plain.enumerate() {
            let stay = |trouble: Trouble| {
                let path = self.path.display();
                Error::new(
                    503,
                    "keychain",
                    format!("Keys stay in {path} for now: {trouble}."),
                )
            };
            if at == 0 {
                if self.usual_place().map_err(stay)? == Place::File {
                    return Ok(0);
                }
                if let Err(trouble) = &cleaned
                    && (*trouble == Trouble::Locked || trouble.is_lasting())
                {
                    return Err(stay(trouble.clone()));
                }
            }
            moved += secrets.len();
            let saved = self.save_in_keychain(&lock, id, secrets, |entries| {
                entries.entry(id.clone()).or_default()
            });
            saved?.map_err(stay)?;
        }
        Ok(moved)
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
            Auth::ApiKey { .. } => self.has(id, config, Slot::Key),
            Auth::Login { .. } => false,
        };
        authorised
            && config
                .variables
                .keys()
                .all(|name| self.has(id, config, Slot::Variable(name.clone())))
    }

    fn has(&self, id: &str, config: &ProviderConfig, slot: Slot) -> bool {
        let entry = self.entry(id, config).unwrap_or_default();
        match slot {
            Slot::Key => entry.keychain_key.is_some() || self.key(id, config).is_some(),
            Slot::Variable(name) => {
                entry.keychain_variables.contains_key(&name)
                    || self.variable(id, &name, config).is_some()
            }
        }
    }

    fn is_custom(&self, id: &str) -> bool {
        self.known.get(id).is_some_and(|known| known.custom)
    }

    fn entry(&self, id: &str, config: &ProviderConfig) -> Option<Entry> {
        let entries = self.entries();
        let entry = entries.get(id).filter(|entry| !entry.is_forgotten())?;
        let same = match &entry.address {
            Some(given) => *given == address(config),
            None => !self.is_custom(id),
        };
        if !same {
            return None;
        }
        let mut entry = entry.clone();
        if let Some(name) = &entry.keychain_key {
            entry.key = self.vault.known(name);
        }
        for (name, kept) in &entry.keychain_variables {
            if let Some(value) = self.vault.known(kept) {
                entry.variables.insert(name.clone(), value);
            }
        }
        Some(entry)
    }

    fn edit<'a>(&self, entries: &'a mut Entries, id: &str) -> &'a mut Entry {
        let entry = entries.entry(id.into()).or_default();
        if let Some(known) = self.known.get(id) {
            let same = match &entry.address {
                Some(given) => *given == known.address,
                None => !known.custom,
            };
            if !same {
                entry.forget();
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
            let used = fresh.entries.values().flat_map(Entry::in_keychain);
            let used: HashSet<&str> = used.map(String::as_str).collect();
            self.vault.keep_only(&used);
            *cache = fresh;
        }
        cache.entries.clone()
    }

    fn change(&self, edit: impl FnOnce(&mut Entries) -> bool) -> Result<bool, Error> {
        self.write(&self.lock()?, edit)
    }

    fn lock(&self) -> Result<Locked, Error> {
        let path =
            fs::canonicalize(self.path.as_path()).unwrap_or_else(|_| self.path.to_path_buf());
        let folder = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let failed = |e: std::io::Error| unusable(&self.path, "could not be saved", &e);
        create_private_folder(&folder).map_err(failed)?;
        let file = private(OpenOptions::new().write(true).create(true).truncate(false))
            .open(folder.join(".credentials.lock"))
            .map_err(failed)?;
        file.lock().map_err(failed)?;
        Ok(Locked {
            path,
            folder,
            _file: file,
        })
    }

    fn write(&self, lock: &Locked, edit: impl FnOnce(&mut Entries) -> bool) -> Result<bool, Error> {
        let mut entries = Entries::clone(&*read(&lock.path)?.entries);
        if !edit(&mut entries) {
            return Ok(false);
        }
        let text = toml::to_string(&entries)
            .map_err(|_| Error::new(500, "credentials", "The credentials could not be saved."))?;
        let name = format!(".credentials.{}.tmp", std::process::id());
        let temporary = lock.folder.join(name);
        let replaced = replace(&temporary, &lock.path, &text);
        if replaced.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        replaced.map_err(|e| unusable(&self.path, "could not be saved", &e))?;
        *self.cache.write().unwrap_or_else(PoisonError::into_inner) = read(&lock.path)?;
        Ok(true)
    }

    fn save(&self, id: &str, secrets: Vec<(Slot, String)>) -> Result<(), Error> {
        let lock = self.lock()?;
        let keep_in = self.chosen.then_some(self.place);
        let mut usable = true;
        if self.place == Place::Keychain {
            let saved = self.save_in_keychain(&lock, id, secrets.clone(), |entries| {
                let entry = self.edit(entries, id);
                entry.keep_in = keep_in;
                entry
            })?;
            match saved {
                Ok(()) => {
                    let _ = self.clean_up(&lock);
                    return Ok(());
                }
                Err(trouble) if self.chosen || !trouble.is_lasting() => {
                    let advice = trouble.advice();
                    let text =
                        format!("The key could not be saved in the keychain: {trouble}. {advice}");
                    return Err(Error::new(503, "keychain", text));
                }
                Err(_) => usable = false,
            }
        }
        self.write(&lock, |entries| {
            let entry = self.edit(entries, id);
            entry.keep_in = keep_in;
            for (slot, secret) in secrets {
                entry.save(slot, Place::File, secret);
            }
            true
        })?;
        if usable {
            let _ = self.clean_up(&lock);
        }
        Ok(())
    }

    fn save_in_keychain(
        &self,
        lock: &Locked,
        id: &str,
        secrets: Vec<(Slot, String)>,
        entry: impl for<'a> FnOnce(&'a mut Entries) -> &'a mut Entry,
    ) -> Result<Result<(), Trouble>, Error> {
        let named: Vec<(Slot, String, String)> = secrets
            .into_iter()
            .map(|(slot, secret)| (slot.clone(), keychain_name(id, &slot), secret))
            .collect();
        self.write(lock, |entries| {
            let leftovers = &mut entries.entry(id.into()).or_default().keychain_leftovers;
            leftovers.extend(named.iter().map(|(_, name, _)| name.clone()));
            true
        })?;
        let mut refused: HashSet<&String> = named.iter().map(|(_, name, _)| name).collect();
        let saved = self.vault.keychain().and_then(|keychain| {
            named.iter().try_for_each(|(_, name, secret)| {
                let set = keychain.set(name, secret);
                if !set.as_ref().is_err_and(Trouble::is_lasting) {
                    refused.remove(name);
                }
                set?;
                if keychain.get(name)? == *secret {
                    Ok(())
                } else {
                    Err(Trouble::Failed("it did not give the key back".into()))
                }
            })
        });
        if let Err(trouble) = saved {
            if trouble.is_lasting() {
                self.forget_leftovers(lock, &refused)?;
            } else if trouble != Trouble::Locked {
                let _ = self.clean_up(lock);
            }
            return Ok(Err(trouble));
        }
        self.write(lock, |entries| {
            let entry = entry(entries);
            for (slot, name, _) in &named {
                entry.save(slot.clone(), Place::Keychain, name.clone());
                entry.keychain_leftovers.retain(|left| left != name);
            }
            true
        })?;
        for (_, name, secret) in named {
            self.vault.learn(name, secret);
        }
        Ok(Ok(()))
    }

    fn clean_up(&self, lock: &Locked) -> Result<(), Trouble> {
        let failed = |e: Error| Trouble::Failed(e.message);
        let entries = read(&lock.path).map_err(failed)?.entries;
        let mut gone = HashSet::new();
        let left = entries.values().flat_map(|entry| &entry.keychain_leftovers);
        let result = left.into_iter().try_for_each(|name| {
            self.vault.keychain()?.delete(name)?;
            gone.insert(name);
            Ok(())
        });
        self.forget_leftovers(lock, &gone).map_err(failed)?;
        result
    }

    fn forget_leftovers(&self, lock: &Locked, gone: &HashSet<&String>) -> Result<(), Error> {
        if gone.is_empty() {
            return Ok(());
        }
        self.write(lock, |entries| {
            entries.retain(|_, entry| {
                let forgotten = entry.is_forgotten();
                entry.keychain_leftovers.retain(|name| !gone.contains(name));
                !forgotten || !entry.keychain_leftovers.is_empty()
            });
            true
        })
        .map(drop)
    }
}

struct Locked {
    path: PathBuf,
    folder: PathBuf,
    _file: File,
}

fn keychain_name(id: &str, slot: &Slot) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let unique = format!(
        "{} {} {}",
        std::process::id(),
        now.unwrap_or_default().as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let digest = Sha256::digest(unique);
    let tag: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    match slot {
        Slot::Key => format!("{id} {tag}"),
        Slot::Variable(name) => format!("{id} {name} {tag}"),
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
    let entry = entry.unwrap_or_default();
    let environment = environment && entry.keychain_key.is_none();
    let stored = entry.key;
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
    let mut entry = entry.unwrap_or_default();
    let stored = entry.variables.remove(name);
    if entry.keychain_variables.contains_key(name) {
        return stored;
    }
    stored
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
    set_in_environment(names).map(|(_, value)| value)
}

fn set_in_environment(names: &[String]) -> Option<(&String, String)> {
    names
        .iter()
        .filter_map(|name| Some((name, std::env::var(name).ok()?.trim().to_owned())))
        .find(|(_, value)| !value.is_empty())
}
