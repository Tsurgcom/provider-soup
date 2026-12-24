use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
#[cfg(target_os = "linux")]
use keyring::Error;
use provider_soup::config::ProviderConfig;
use provider_soup::credentials::{Credentials, Place};
#[cfg(target_os = "linux")]
use provider_soup::keychain::trouble;
use provider_soup::keychain::{Keychain, Trouble};
use provider_soup::registry::Registry;
use provider_soup::server::{App, serve};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

const KEY: &str = "sk-right-0123456789";
const WAIT: Duration = Duration::from_secs(5);
const UNTIL_ASKED_AGAIN: Duration = Duration::from_millis(2100);

#[derive(Default)]
struct Fake {
    entries: Mutex<BTreeMap<String, String>>,
    trouble: Mutex<Option<Trouble>>,
    stuck: AtomicBool,
    garbles: AtomicBool,
    reads: AtomicUsize,
    asks: AtomicUsize,
}

impl Fake {
    fn fail(&self, trouble: Trouble) {
        *self.trouble.lock().unwrap() = Some(trouble);
    }

    fn recover(&self) {
        *self.trouble.lock().unwrap() = None;
    }

    fn state(&self) -> Result<(), Trouble> {
        self.asks.fetch_add(1, Ordering::SeqCst);
        while self.stuck.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        match &*self.trouble.lock().unwrap() {
            Some(trouble) => Err(trouble.clone()),
            None => Ok(()),
        }
    }

    fn secrets(&self) -> Vec<String> {
        self.entries.lock().unwrap().values().cloned().collect()
    }

    fn names(&self) -> Vec<String> {
        self.entries.lock().unwrap().keys().cloned().collect()
    }
}

impl Keychain for Fake {
    fn probe(&self) -> Result<(), Trouble> {
        match &*self.trouble.lock().unwrap() {
            Some(Trouble::Absent) => Err(Trouble::Absent),
            _ => Ok(()),
        }
    }

    fn get(&self, name: &str) -> Result<String, Trouble> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.state()?;
        let entries = self.entries.lock().unwrap();
        let secret = entries.get(name).cloned().ok_or(Trouble::Missing)?;
        Ok(if self.garbles.load(Ordering::SeqCst) {
            secret + "?"
        } else {
            secret
        })
    }

    fn set(&self, name: &str, secret: &str) -> Result<(), Trouble> {
        self.state()?;
        let mut entries = self.entries.lock().unwrap();
        entries.insert(name.into(), secret.into());
        Ok(())
    }

    fn delete(&self, name: &str) -> Result<(), Trouble> {
        self.state()?;
        self.entries.lock().unwrap().remove(name);
        Ok(())
    }
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Folder {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("keychain-{}-{next}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("config.toml"), "price_updates = false\n").unwrap();
        Self(path)
    }

    fn plain(&self) -> Credentials {
        Credentials::open(self.0.join("credentials.toml")).unwrap()
    }

    fn open(&self, keychain: &Arc<Fake>) -> Credentials {
        let credentials = self.plain().with_keychain(keychain.clone());
        credentials.saving_in(Place::Keychain, false)
    }

    fn text(&self) -> String {
        fs::read_to_string(self.0.join("credentials.toml")).unwrap_or_default()
    }
}

fn provider(address: &str, more: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = "Acme"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "{address}"
[auth]
type = "api_key"
env = ["SOUP_KEYCHAIN_TEST_KEY"]
{more}
[models]
list_path = "/models"
"#
    );
    ProviderConfig::parse("acme", &text).unwrap()
}

fn acme() -> ProviderConfig {
    provider("http://127.0.0.1:1/v1", "")
}

async fn key(credentials: &Credentials) -> Option<String> {
    credentials.load("acme", &acme(), WAIT).await.unwrap();
    credentials.key("acme", &acme())
}

#[tokio::test]
async fn a_key_is_kept_in_the_keychain_and_only_its_place_in_the_file() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let credentials = folder.open(&keychain);
    assert_eq!(credentials.usual_place(), Ok(Place::Keychain));
    credentials.set_key("acme", KEY).unwrap();
    assert_eq!(keychain.secrets(), [KEY]);
    assert!(keychain.names()[0].starts_with("acme "));
    assert!(!folder.text().contains(KEY), "{}", folder.text());
    assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));

    let other = folder.open(&keychain);
    assert!(other.is_connected("acme", &acme()));
    assert_eq!(other.place("acme", &acme()), Some(Place::Keychain));
    assert_eq!(other.key("acme", &acme()), None);
    let reads = keychain.reads.load(Ordering::SeqCst);
    for _ in 0..5 {
        assert_eq!(key(&other).await.as_deref(), Some(KEY));
    }
    assert_eq!(keychain.reads.load(Ordering::SeqCst), reads + 1);
}

#[test]
fn only_a_missing_keychain_leads_to_the_file() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let credentials = folder.open(&keychain);
    keychain.fail(Trouble::Absent);
    assert_eq!(credentials.usual_place(), Ok(Place::File));

    keychain.fail(Trouble::Locked);
    let error = credentials.set_key("acme", KEY).unwrap_err();
    assert_eq!(error.code, "keychain");
    assert!(error.message.contains("locked"), "{error}");
    assert!(!folder.text().contains(KEY));
    assert!(!credentials.is_connected("acme", &acme()));
    assert!(!credentials.address_changed("acme", &acme()));

    keychain.recover();
    credentials.set_key("acme", KEY).unwrap();
    assert!(!folder.text().contains("leftovers"), "{}", folder.text());
    assert_eq!(keychain.secrets(), [KEY]);
}

#[test]
fn a_secret_value_goes_to_the_keychain_and_any_other_to_the_file() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let more = "[variables.account]\nprompt = \"Account\"\n[variables.api_token]\nprompt = \"T\"";
    let config = provider("http://127.0.0.1:1/{account}", more);
    let credentials = folder.open(&keychain);
    credentials.set_key("acme", KEY).unwrap();
    credentials.set_variable("acme", "account", "ada").unwrap();
    credentials
        .set_variable("acme", "api_token", "t-1234")
        .unwrap();
    assert!(folder.text().contains("ada"));
    assert!(!folder.text().contains("t-1234"));
    assert!(keychain.secrets().contains(&"t-1234".into()));
    let token = credentials.variable("acme", "api_token", &config);
    assert_eq!(token.as_deref(), Some("t-1234"));
    assert!(folder.open(&keychain).is_connected("acme", &config));
}

#[tokio::test]
async fn a_locked_keychain_is_named_and_works_again_once_unlocked() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", KEY).unwrap();
    let credentials = folder.open(&keychain);
    keychain.fail(Trouble::Locked);
    let error = credentials.load("acme", &acme(), WAIT).await.unwrap_err();
    assert_eq!((error.status, error.code.as_str()), (503, "keychain"));
    assert!(error.message.contains("locked"), "{error}");
    assert!(error.message.contains("Unlock it"), "{error}");
    assert!(credentials.is_connected("acme", &acme()));
    keychain.recover();
    tokio::time::sleep(UNTIL_ASKED_AGAIN).await;
    assert_eq!(key(&credentials).await.as_deref(), Some(KEY));
}

#[tokio::test]
async fn an_entry_deleted_by_hand_asks_to_connect_again() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", KEY).unwrap();
    keychain.entries.lock().unwrap().clear();
    let credentials = folder.open(&keychain);
    let error = credentials.load("acme", &acme(), WAIT).await.unwrap_err();
    assert_eq!(error.status, 401);
    let advice = "provider-soup connect acme";
    assert!(error.message.contains(advice), "{error}");
}

#[tokio::test]
async fn with_the_keychain_turned_off_the_error_says_so() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", KEY).unwrap();
    let credentials = folder.plain();
    let error = credentials.load("acme", &acme(), WAIT).await.unwrap_err();
    assert!(error.message.contains("PROVIDER_SOUP_KEY_STORE"), "{error}");
    assert!(error.message.contains("--store file"), "{error}");
}

#[tokio::test]
async fn a_key_is_not_asked_for_once_the_address_changed() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let mut registry = Registry::default();
    registry.insert("acme", acme());
    let credentials = folder.open(&keychain).for_registry(&registry);
    credentials.set_key("acme", KEY).unwrap();
    let elsewhere = provider("http://127.0.0.1:2/v1", "");
    let reads = keychain.reads.load(Ordering::SeqCst);
    let credentials = folder.open(&keychain).for_registry(&registry);
    credentials.load("acme", &elsewhere, WAIT).await.unwrap();
    assert_eq!(credentials.key("acme", &elsewhere), None);
    assert!(credentials.address_changed("acme", &elsewhere));
    assert_eq!(keychain.reads.load(Ordering::SeqCst), reads);

    let mut registry = Registry::default();
    registry.insert("acme", elsewhere.clone());
    let credentials = folder.open(&keychain).for_registry(&registry);
    credentials.set_key("acme", "sk-new").unwrap();
    assert_eq!(keychain.secrets(), ["sk-new"]);
}

#[tokio::test]
async fn a_change_in_another_process_is_seen_and_leaves_no_old_key() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", "sk-old").unwrap();
    let server = folder.open(&keychain);
    assert_eq!(key(&server).await.as_deref(), Some("sk-old"));
    let before = server.fingerprint("acme", &acme());

    folder.open(&keychain).set_key("acme", KEY).unwrap();
    assert_ne!(server.fingerprint("acme", &acme()), before);
    assert_eq!(key(&server).await.as_deref(), Some(KEY));
    assert_eq!(keychain.secrets(), [KEY]);

    assert!(folder.open(&keychain).remove("acme").unwrap());
    assert!(!server.is_connected("acme", &acme()));
    assert_eq!(server.key("acme", &acme()), None);
    assert!(keychain.secrets().is_empty());
    assert_eq!(folder.text(), "");
}

#[test]
fn a_key_the_keychain_keeps_is_reported_and_deleted_later() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let credentials = folder.open(&keychain);
    credentials.set_key("acme", KEY).unwrap();
    keychain.fail(Trouble::Locked);
    let error = credentials.remove("acme").unwrap_err();
    assert!(error.message.contains("could not be deleted"), "{error}");
    assert!(!credentials.is_connected("acme", &acme()));
    assert_eq!(keychain.secrets(), [KEY]);
    keychain.recover();
    assert!(credentials.remove("acme").unwrap());
    assert!(keychain.secrets().is_empty());
    assert!(!credentials.remove("acme").unwrap());
}

#[test]
fn keys_in_the_file_move_unless_the_user_chose_the_file() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let plain = folder.plain();
    plain.set_key("acme", KEY).unwrap();
    plain.set_key("other", "sk-other").unwrap();
    plain.set_variable("other", "region", "eu").unwrap();
    let chosen = plain.clone().saving_in(Place::File, true);
    chosen.set_key("stays", "sk-stays").unwrap();

    let credentials = folder.open(&keychain);
    assert_eq!(credentials.move_to_keychain().unwrap(), 2);
    let text = folder.text();
    assert!(!text.contains(KEY) && !text.contains("sk-other"), "{text}");
    assert!(text.contains("sk-stays") && text.contains("eu"), "{text}");
    assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));
    assert_eq!(credentials.move_to_keychain().unwrap(), 0);
    assert_eq!(keychain.secrets().len(), 2);
}

#[test]
fn a_key_leaves_the_file_only_once_the_keychain_has_it() {
    for trouble in [None, Some(Trouble::Locked), Some(Trouble::Absent)] {
        let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
        folder.plain().set_key("acme", KEY).unwrap();
        let credentials = folder.open(&keychain);
        keychain.garbles.store(trouble.is_none(), Ordering::SeqCst);
        if let Some(trouble) = &trouble {
            keychain.fail(trouble.clone());
        }
        let moved = credentials.move_to_keychain();
        assert_eq!(moved.ok(), (trouble == Some(Trouble::Absent)).then_some(0));
        assert!(folder.text().contains(KEY));
        assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));
        assert!(keychain.secrets().is_empty());

        keychain.garbles.store(false, Ordering::SeqCst);
        keychain.recover();
        assert_eq!(credentials.move_to_keychain().unwrap(), 1);
        assert_eq!(keychain.secrets(), [KEY]);
        assert!(!folder.text().contains(KEY));
        assert!(!folder.text().contains("leftovers"));
    }
}

#[test]
fn a_keychain_that_cannot_save_here_leads_to_the_file_unless_it_was_chosen() {
    for (trouble, advice) in [
        (Trouble::Absent, "Start one"),
        (Trouble::Unattended, "Unlock it"),
    ] {
        let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
        let credentials = folder.open(&keychain);
        keychain.fail(trouble);

        let chosen = credentials.clone().saving_in(Place::Keychain, true);
        let error = chosen.set_key("acme", KEY).unwrap_err();
        assert_eq!(error.code, "keychain");
        assert!(error.message.contains(advice), "{error}");
        assert!(!folder.text().contains(KEY));
        assert!(!credentials.is_connected("acme", &acme()));

        credentials.set_key("acme", KEY).unwrap();
        assert!(folder.text().contains(KEY));
        assert!(!folder.text().contains("keychain"), "{}", folder.text());
        assert_eq!(credentials.place("acme", &acme()), Some(Place::File));

        keychain.recover();
        assert_eq!(credentials.move_to_keychain().unwrap(), 1);
        assert_eq!(keychain.secrets(), [KEY]);
        assert!(!folder.text().contains(KEY));
        assert!(credentials.remove("acme").unwrap());
    }
}

#[test]
fn a_replaced_key_is_still_deleted_after_a_new_one_went_to_the_file() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let credentials = folder.open(&keychain);
    credentials.set_key("acme", "sk-old").unwrap();
    keychain.fail(Trouble::Unattended);
    credentials.set_key("acme", KEY).unwrap();
    assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));
    assert_eq!(keychain.secrets(), ["sk-old"]);
    keychain.recover();
    assert_eq!(credentials.move_to_keychain().unwrap(), 1);
    assert_eq!(keychain.secrets(), [KEY]);
}

#[test]
fn a_move_asks_a_locked_keychain_once_and_leaves_the_keys() {
    for trouble in [Trouble::Locked, Trouble::Unattended] {
        let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
        let plain = folder.plain();
        plain.set_key("acme", KEY).unwrap();
        plain.set_key("other", "sk-other").unwrap();
        keychain.fail(trouble);
        let credentials = folder.open(&keychain);
        for asked in 1..=3 {
            let error = credentials.move_to_keychain().unwrap_err();
            assert_eq!(error.code, "keychain");
            assert!(error.message.contains("Keys stay in"), "{error}");
            assert_eq!(keychain.asks.load(Ordering::SeqCst), asked);
        }
        assert!(folder.text().contains(KEY) && folder.text().contains("sk-other"));
        keychain.recover();
        assert_eq!(credentials.move_to_keychain().unwrap(), 2);
        assert!(!folder.text().contains("leftovers"), "{}", folder.text());
    }
}

#[tokio::test]
async fn a_keychain_that_cannot_ask_for_its_password_says_what_helps() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", KEY).unwrap();
    keychain.fail(Trouble::Unattended);
    let credentials = folder.open(&keychain);
    let error = credentials.load("acme", &acme(), WAIT).await.unwrap_err();
    assert!(error.message.contains("could not ask"), "{error}");
    assert!(error.message.contains("Unlock it, or save"), "{error}");
    assert!(error.message.contains("--store file"), "{error}");
}

#[cfg(target_os = "linux")]
#[test]
fn a_dismissed_prompt_is_not_taken_for_a_missing_keychain() {
    let locked = "zbus error: org.freedesktop.Secret.Error.IsLocked: Cannot create an item in a locked collection";
    let cases = [
        (Error::PlatformFailure(locked.into()), true, Trouble::Locked),
        (
            Error::PlatformFailure(locked.into()),
            false,
            Trouble::Unattended,
        ),
        (
            Error::NoStorageAccess("SS error: prompt dismissed".into()),
            true,
            Trouble::Locked,
        ),
        (
            Error::NoStorageAccess("SS error: prompt dismissed".into()),
            false,
            Trouble::Unattended,
        ),
        (
            Error::NoStorageAccess("SS error: result not returned from SS API".into()),
            true,
            Trouble::Absent,
        ),
        (
            Error::PlatformFailure("no secret service provider".into()),
            true,
            Trouble::Absent,
        ),
        (Error::NoEntry, true, Trouble::Missing),
    ];
    for (error, has_screen, expected) in cases {
        let text = format!("{error} {has_screen}");
        assert_eq!(trouble(error, has_screen), expected, "{text}");
    }
}

#[test]
fn a_move_that_was_cut_off_loses_nothing() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let text = format!("[acme]\nkey = \"{KEY}\"\nkeychain_leftovers = [\"acme 1\"]\n");
    fs::write(folder.0.join("credentials.toml"), text).unwrap();
    keychain.set("acme 1", KEY).unwrap();
    let credentials = folder.open(&keychain);
    assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));
    assert_eq!(credentials.move_to_keychain().unwrap(), 1);
    assert_eq!(keychain.secrets(), [KEY]);
    assert_ne!(keychain.names(), ["acme 1"]);
    assert_eq!(credentials.key("acme", &acme()).as_deref(), Some(KEY));
}

async fn answer(request: Request) -> Response {
    let sent = request.headers().get("authorization").cloned();
    let sent = sent.map(|value| value.to_str().unwrap().to_owned());
    let sent = sent.unwrap_or_default();
    if sent == format!("Bearer {KEY}") {
        return Json(json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"}}],
        }))
        .into_response();
    }
    let error = json!({"error": {"message": format!("bad key {sent}")}});
    (StatusCode::UNAUTHORIZED, Json(error)).into_response()
}

async fn listen() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    (listener, url)
}

async fn soup(folder: &Folder, keychain: &Arc<Fake>) -> String {
    let (listener, upstream) = listen().await;
    tokio::spawn(async move { axum::serve(listener, Router::new().fallback(answer)).await });
    let config = provider(&format!("{upstream}/v1"), "");
    let mut registry = Registry::default();
    for id in ["acme", "other", "wrong"] {
        registry.insert(id, config.clone());
    }
    let mut app = App::new(registry, folder.open(keychain));
    app.limits.keychain = Duration::from_millis(300);
    let (listener, url) = listen().await;
    tokio::spawn(async move { serve(listener, app, std::future::pending()).await });
    url
}

async fn ask(url: &str, provider: &str) -> (u16, String) {
    let body = json!({"model": format!("{provider}/m"),
        "messages": [{"role": "user", "content": "hi"}]});
    let request = reqwest::Client::new().post(format!("{url}/v1/chat/completions"));
    let answer = request.body(body.to_string()).send().await.unwrap();
    (answer.status().as_u16(), answer.text().await.unwrap())
}

#[tokio::test]
async fn a_stuck_keychain_holds_up_only_the_requests_that_need_it() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    folder.open(&keychain).set_key("acme", KEY).unwrap();
    folder.plain().set_key("other", KEY).unwrap();
    let url = soup(&folder, &keychain).await;
    keychain.stuck.store(true, Ordering::SeqCst);

    let finished = Mutex::new(Vec::new());
    let stuck = async {
        let answer = ask(&url, "acme").await;
        finished.lock().unwrap().push("acme");
        answer
    };
    let others = async {
        for _ in 0..3 {
            assert_eq!(ask(&url, "other").await.0, 200);
        }
        finished.lock().unwrap().push("other");
    };
    let started = Instant::now();
    let ((status, text), ()) = tokio::join!(stuck, others);
    assert_eq!(*finished.lock().unwrap(), ["other", "acme"]);
    assert_eq!(status, 503, "{text}");
    assert!(text.contains("keychain is locked"), "{text}");
    assert!(started.elapsed() < WAIT);

    keychain.stuck.store(false, Ordering::SeqCst);
    let (status, text) = ask(&url, "acme").await;
    assert_eq!(status, 200, "{text}");
}

#[tokio::test]
async fn a_key_from_the_keychain_is_never_shown_even_by_the_first_answer() {
    let (folder, keychain) = (Folder::new(), Arc::new(Fake::default()));
    let wrong = "sk-wrong-9876543210";
    folder.open(&keychain).set_key("wrong", wrong).unwrap();
    let url = soup(&folder, &keychain).await;
    let (status, text) = ask(&url, "wrong").await;
    assert_eq!(status, 401);
    assert!(text.contains("bad key"), "{text}");
    assert!(!text.contains(wrong), "{text}");
}
