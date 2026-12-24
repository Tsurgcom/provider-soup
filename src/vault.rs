//! The secrets read from the keychain, each asked for once and kept in memory.

use crate::keychain::{Keychain, Trouble};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::watch;

const ASK_AGAIN: Duration = Duration::from_secs(2);

#[derive(Default)]
pub(crate) struct Vault {
    keychain: Option<Arc<dyn Keychain>>,
    asked: Mutex<Asked>,
    news: watch::Sender<()>,
}

#[derive(Default)]
struct Asked {
    known: HashMap<String, String>,
    missing: HashMap<String, Instant>,
    trouble: Option<(Instant, Trouble)>,
    wanted: VecDeque<String>,
    asking: bool,
}

impl Vault {
    pub(crate) fn new(keychain: Arc<dyn Keychain>) -> Self {
        Self {
            keychain: Some(keychain),
            ..Self::default()
        }
    }

    pub(crate) fn keychain(&self) -> Result<&dyn Keychain, Trouble> {
        self.keychain.as_deref().ok_or(Trouble::Off)
    }

    pub(crate) fn known(&self, name: &str) -> Option<String> {
        self.asked().known.get(name).cloned()
    }

    pub(crate) fn learn(&self, name: String, secret: String) {
        self.asked().known.insert(name, secret);
    }

    pub(crate) fn keep_only(&self, names: &HashSet<&str>) {
        let mut asked = self.asked();
        asked.known.retain(|name, _| names.contains(name.as_str()));
        asked
            .missing
            .retain(|name, _| names.contains(name.as_str()));
    }

    pub(crate) async fn load(
        self: &Arc<Self>,
        names: &[String],
        wait: Duration,
    ) -> Result<(), Trouble> {
        let mut news = self.news.subscribe();
        let waiting = async {
            loop {
                if let Some(answer) = self.answer(names) {
                    return answer;
                }
                if news.changed().await.is_err() {
                    return Err(Trouble::Locked);
                }
            }
        };
        tokio::time::timeout(wait, waiting)
            .await
            .unwrap_or(Err(Trouble::Locked))
    }

    fn asked(&self) -> MutexGuard<'_, Asked> {
        self.asked.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn answer(self: &Arc<Self>, names: &[String]) -> Option<Result<(), Trouble>> {
        let mut asked = self.asked();
        let unknown: Vec<&String> = names
            .iter()
            .filter(|name| !asked.known.contains_key(*name))
            .collect();
        if unknown.is_empty() {
            return Some(Ok(()));
        }
        let Some(keychain) = self.keychain.clone() else {
            return Some(Err(Trouble::Off));
        };
        let recent = |when: &Instant| when.elapsed() < ASK_AGAIN;
        if let Some((when, trouble)) = &asked.trouble
            && recent(when)
        {
            return Some(Err(trouble.clone()));
        }
        if unknown
            .iter()
            .any(|name| asked.missing.get(*name).is_some_and(recent))
        {
            return Some(Err(Trouble::Missing));
        }
        for name in unknown {
            if !asked.wanted.contains(name) {
                asked.wanted.push_back(name.clone());
            }
        }
        if !std::mem::replace(&mut asked.asking, true) {
            let vault = self.clone();
            std::thread::spawn(move || vault.ask(&*keychain));
        }
        None
    }

    fn ask(&self, keychain: &dyn Keychain) {
        loop {
            let name = {
                let mut asked = self.asked();
                let Some(name) = asked.wanted.front().cloned() else {
                    asked.asking = false;
                    return;
                };
                name
            };
            let answer = keychain.get(&name);
            let mut asked = self.asked();
            asked.wanted.pop_front();
            match answer {
                Ok(secret) => {
                    asked.trouble = None;
                    asked.missing.remove(&name);
                    asked.known.insert(name, secret);
                }
                Err(Trouble::Missing) => {
                    asked.missing.insert(name, Instant::now());
                }
                Err(trouble) => {
                    asked.trouble = Some((Instant::now(), trouble));
                    asked.wanted.clear();
                }
            }
            drop(asked);
            self.news.send_replace(());
        }
    }
}
