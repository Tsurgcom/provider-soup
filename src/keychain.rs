//! The OS keychain: the macOS Keychain, the Windows Credential Manager or the Secret Service on
//! Linux.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

/// The service the entries are filed under. Borril refuses agent commands that ask a keychain
/// for a service with its own name in it, so this name keeps the keys from its agents.
pub const SERVICE: &str = "borril-provider-soup";

const PROBE: &str = "probe";
const PROBE_WAIT: Duration = Duration::from_secs(5);
const WAIT: Duration = Duration::from_secs(60);
const NO_KEYRING: &str = "result not returned";
const IS_LOCKED: &str = "org.freedesktop.Secret.Error.IsLocked";

/// Why a keychain could not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// There is no keychain here.
    Absent,
    /// `PROVIDER_SOUP_KEY_STORE` says not to use it.
    Off,
    /// It is locked, or did not answer in time.
    Locked,
    /// It is locked, and there is no screen on which it could ask for its password.
    Unattended,
    /// It has no such entry.
    Missing,
    /// It failed for another reason.
    Failed(String),
}

impl Trouble {
    /// Whether there is no keychain that could be used here, not even after asking the user.
    pub fn is_lasting(&self) -> bool {
        matches!(self, Self::Absent | Self::Off | Self::Unattended)
    }

    /// What the user can do to use the keychain after all.
    pub fn advice(&self) -> &'static str {
        match self {
            Self::Absent => "Start one and try again.",
            Self::Off => "Unset it and try again.",
            Self::Locked | Self::Unattended => "Unlock it and try again.",
            Self::Missing | Self::Failed(_) => "Try again.",
        }
    }
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Absent => f.write_str("no keychain can be found"),
            Self::Off => f.write_str("PROVIDER_SOUP_KEY_STORE turns the keychain off"),
            Self::Locked => f.write_str("the keychain is locked or did not answer"),
            Self::Unattended => {
                f.write_str("the keychain is locked and could not ask for its password")
            }
            Self::Missing => f.write_str("the keychain no longer has it"),
            Self::Failed(why) => write!(f, "the keychain failed: {why}"),
        }
    }
}

/// A place that keeps secrets by name. Every call returns within about a minute.
pub trait Keychain: Send + Sync {
    /// Whether it can be used. This never asks the user to unlock it.
    ///
    /// # Errors
    ///
    /// Returns why not.
    fn probe(&self) -> Result<(), Trouble>;

    /// The secret called `name`. This may ask the user to unlock the keychain.
    ///
    /// # Errors
    ///
    /// Returns why it cannot be read, [`Trouble::Missing`] when there is none.
    fn get(&self, name: &str) -> Result<String, Trouble>;

    /// Saves a secret.
    ///
    /// # Errors
    ///
    /// Returns why it was not saved.
    fn set(&self, name: &str, secret: &str) -> Result<(), Trouble>;

    /// Deletes a secret. One that does not exist is not an error.
    ///
    /// # Errors
    ///
    /// Returns why it may still be there.
    fn delete(&self, name: &str) -> Result<(), Trouble>;
}

/// The keychain of the operating system.
pub struct SystemKeychain;

impl SystemKeychain {
    fn ask<T: Send + 'static>(
        name: &str,
        wait: Duration,
        ask: impl FnOnce(&keyring::Entry, &AtomicBool) -> Result<T, keyring::Error> + Send + 'static,
    ) -> Result<T, Trouble> {
        if !cfg!(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "windows"
        )) {
            return Err(Trouble::Absent);
        }
        let name = name.to_owned();
        let given_up = Arc::new(AtomicBool::new(false));
        let late = given_up.clone();
        let (sender, answer) = mpsc::channel();
        std::thread::spawn(move || {
            let answer = keyring::Entry::new(SERVICE, &name).and_then(|entry| ask(&entry, &late));
            let _ = sender.send(answer);
        });
        match answer.recv_timeout(wait) {
            Ok(answer) => answer.map_err(|error| trouble(error, has_screen())),
            Err(_) => {
                given_up.store(true, Ordering::SeqCst);
                Err(Trouble::Locked)
            }
        }
    }
}

fn has_screen() -> bool {
    let set = |name| std::env::var_os(name).is_some_and(|value| !value.is_empty());
    set("WAYLAND_DISPLAY") || set("DISPLAY")
}

/// What an error of the `keyring` crate means. `has_screen` says whether a Linux keychain can
/// ask the user to unlock it.
pub fn trouble(error: keyring::Error, has_screen: bool) -> Trouble {
    let linux = cfg!(target_os = "linux");
    let locked = if linux && !has_screen {
        Trouble::Unattended
    } else {
        Trouble::Locked
    };
    match error {
        keyring::Error::NoEntry => Trouble::Missing,
        keyring::Error::NoStorageAccess(why) if linux && why.to_string().contains(NO_KEYRING) => {
            Trouble::Absent
        }
        keyring::Error::NoStorageAccess(_) => locked,
        keyring::Error::PlatformFailure(why) if linux && why.to_string().contains(IS_LOCKED) => {
            locked
        }
        keyring::Error::PlatformFailure(_) if linux => Trouble::Absent,
        keyring::Error::Ambiguous(_) => Trouble::Failed("it has the entry twice".into()),
        keyring::Error::BadEncoding(_) => Trouble::Failed("the entry is not text".into()),
        other => Trouble::Failed(other.to_string()),
    }
}

impl Keychain for SystemKeychain {
    fn probe(&self) -> Result<(), Trouble> {
        match Self::ask(PROBE, PROBE_WAIT, |entry, _| entry.get_password()) {
            Ok(_) | Err(Trouble::Missing) => Ok(()),
            Err(trouble) => Err(trouble),
        }
    }

    fn get(&self, name: &str) -> Result<String, Trouble> {
        Self::ask(name, WAIT, |entry, _| entry.get_password())
    }

    fn set(&self, name: &str, secret: &str) -> Result<(), Trouble> {
        let secret = secret.to_owned();
        Self::ask(name, WAIT, move |entry, given_up| {
            entry.set_password(&secret)?;
            if given_up.load(Ordering::SeqCst) {
                let _ = entry.delete_credential();
            }
            Ok(())
        })
    }

    fn delete(&self, name: &str) -> Result<(), Trouble> {
        match Self::ask(name, WAIT, |entry, _| entry.delete_credential()) {
            Err(Trouble::Missing) => Ok(()),
            done => done,
        }
    }
}
