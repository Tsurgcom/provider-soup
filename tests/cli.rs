use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KEY: &str = "sk-right-0123456789";
const UNUSED_PORT: u16 = 1;
const NO_PRICES: &str = "http://127.0.0.1:1/api.json";

struct Home {
    path: PathBuf,
}

impl Home {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "soup-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn provider(&self, id: &str, port: u16, auth: &str, rest: &str) {
        let folder = self.path.join("providers").join(id);
        std::fs::create_dir_all(&folder).unwrap();
        let text = format!(
            r#"
name = "Acme {id}"
kind = "local"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "http://127.0.0.1:{port}/v1"
[auth]
{auth}
[models]
list_path = "/models"
{rest}
"#
        );
        std::fs::write(folder.join("provider.toml"), text).unwrap();
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_provider-soup"));
        command
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HOME", &self.path)
            .env("PROVIDER_SOUP_HOME", &self.path)
            .env("PROVIDER_SOUP_KEY_STORE", "file")
            .env("PROVIDER_SOUP_PRICES_URL", NO_PRICES)
            .stdin(Stdio::null());
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn feed(&self, args: &[&str], input: &str) -> Output {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        child.wait_with_output().unwrap()
    }

    fn status(&self) -> Value {
        let output = self.run(&["status", "--json"]);
        assert_eq!(code(&output), 0, "{}", all(&output));
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn pid(&self, socket: &Path) -> String {
        let mut stream = UnixStream::connect(socket).unwrap();
        write!(
            stream,
            "GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n"
        )
        .unwrap();
        let mut text = String::new();
        stream.read_to_string(&mut text).unwrap();
        let body = text.split("\r\n\r\n").nth(1).unwrap();
        let health: Value = serde_json::from_str(body).unwrap();
        health["pid"].to_string()
    }

    fn connected(&self, id: &str) -> bool {
        self.status()["providers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] == id && p["connected"] == true)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = self.run(&["stop"]);
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn code(output: &Output) -> i32 {
    output.status.code().unwrap()
}

fn all(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

struct Provider {
    port: u16,
    requests: Arc<Mutex<Vec<String>>>,
}

impl Provider {
    fn start(needs_key: bool, refusal: u16) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                answer(stream, needs_key, refusal, &seen);
            }
        });
        Self { port, requests }
    }
}

fn answer(mut stream: TcpStream, needs_key: bool, refusal: u16, seen: &Mutex<Vec<String>>) {
    let mut head = String::new();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    while reader.read_line(&mut head).is_ok_and(|n| n > 2) {}
    let length = head
        .to_lowercase()
        .split("content-length: ")
        .nth(1)
        .and_then(|rest| rest.lines().next()?.trim().parse().ok())
        .unwrap_or(0);
    let _ = reader.read_exact(&mut vec![0; length]);
    let allowed = !needs_key || head.contains(&format!("Bearer {KEY}\r\n"));
    let asks = head.starts_with("POST ");
    seen.lock().unwrap().push(head);
    let (status, body) = if allowed && asks {
        (200, CHAT.to_owned())
    } else if allowed {
        (
            200,
            r#"{"data":[{"id":"small"},{"id":"large"}]}"#.to_owned(),
        )
    } else {
        (refusal, format!(r#"{{"error":"bad key {KEY}"}}"#))
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
}

const CHAT: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000000,"completion_tokens":200000,"total_tokens":1200000}}"#;
const BEARER: &str = "type = \"api_key\"\nkey_url = \"https://example.com/keys\"";

#[test]
fn wrong_usage_exits_with_2() {
    let home = Home::new();
    for args in [
        &["fly"] as &[&str],
        &["serve", "--port", "many"],
        &["connect", "nobody"],
        &["disconnect", "nobody"],
        &["connect"],
        &["connect", "openai", "--set", "x=y"],
    ] {
        assert_eq!(code(&home.run(args)), 2, "{args:?}");
    }
    assert_eq!(code(&home.run(&["--help"])), 0);
    let output = home.run(&["connect", "openai", "sk-on-the-command-line"]);
    assert_eq!(code(&output), 2);
}

#[test]
fn lists_providers_plainly_when_piped() {
    let home = Home::new();
    let output = home.run(&["providers"]);
    assert_eq!(code(&output), 0);
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("anthropic") && text.contains("OpenAI"));
    assert!(!text.contains('\x1b'));
    let json = home.run(&["providers", "--json"]);
    let list: Vec<Value> = serde_json::from_slice(&json.stdout).unwrap();
    assert!(
        list.iter()
            .any(|p| p["id"] == "openai" && p["connected"] == false && p["kind"] == "cloud")
    );
}

#[test]
fn connects_with_a_key_from_standard_input() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    assert!(!home.connected("acme"));

    let output = home.feed(&["connect", "acme"], &format!("{KEY}\n"));
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(all(&output).contains("2 models"));
    assert!(all(&output).contains("provider-soup start"));
    assert!(!all(&output).contains(KEY));
    let requests = provider.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].starts_with("GET /v1/models "));
    assert!(home.connected("acme"));

    let file = home.path.join("credentials.toml");
    let mode = std::fs::metadata(file).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);

    let output = home.run(&["disconnect", "acme"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(!home.connected("acme"));
}

#[cfg(target_os = "linux")]
#[test]
fn a_key_goes_to_the_file_when_there_is_no_keychain() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    let connect = |args: &[&str]| {
        let mut command = home.command(&["connect", "acme"]);
        let mut child = command
            .args(args)
            .env_remove("PROVIDER_SOUP_KEY_STORE")
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/bus")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        writeln!(input, "{KEY}").unwrap();
        drop(input);
        child.wait_with_output().unwrap()
    };
    let refused = connect(&["--store", "keychain"]);
    assert_eq!(code(&refused), 1);
    let said = all(&refused);
    assert!(said.contains("no keychain can be found"), "{said}");
    assert!(said.contains("--store file"), "{said}");
    assert!(!home.connected("acme"));

    let saved = connect(&[]);
    assert_eq!(code(&saved), 0, "{}", all(&saved));
    let said = all(&saved);
    assert!(said.contains("No keychain can be used here, so"), "{said}");
    assert!(said.contains("credentials.toml"), "{said}");
    let status = home.status();
    let providers = status["providers"].as_array().unwrap();
    let acme = providers.iter().find(|p| p["id"] == "acme").unwrap();
    assert_eq!(acme["key_in"], "file");
    assert!(all(&home.run(&["status"])).contains("key in a file"));

    let mut wrong = home.command(&["status"]);
    let wrong = wrong.env("PROVIDER_SOUP_KEY_STORE", "vault").output();
    let wrong = wrong.unwrap();
    assert_eq!(code(&wrong), 2);
    assert!(all(&wrong).contains("must be keychain or file"));
}

#[test]
fn completions_offer_commands_and_provider_names() {
    let home = Home::new();
    home.provider("mine", UNUSED_PORT, BEARER, "");
    home.provider("odd $(id)", UNUSED_PORT, BEARER, "");
    for shell in ["bash", "fish", "zsh", "elvish", "powershell"] {
        let output = home.run(&["completions", shell]);
        assert_eq!(code(&output), 0, "{}", all(&output));
        let script = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(script.contains("disconnect"), "{shell}");
        assert!(!script.contains("$(id)"), "{shell}");
        if matches!(shell, "bash" | "fish" | "zsh") {
            let names = script.lines().filter(|line| {
                let mut words = line.split(|c: char| !c.is_alphanumeric());
                line.contains("openrouter") && words.any(|word| word == "mine")
            });
            assert!(names.count() > 0, "{shell}: {script}");
        }
    }
    assert_eq!(code(&home.run(&["completions", "tcsh"])), 2);
}

#[test]
fn bash_completes_commands_options_and_provider_names() {
    let home = Home::new();
    home.provider("mine", UNUSED_PORT, BEARER, "");
    let script = home.run(&["completions", "bash"]).stdout;
    std::fs::write(home.path.join("script"), script).unwrap();
    let press_tab = r#"
        . "$HOME/script"
        COMP_WORDS=("$@")
        COMP_CWORD=$(($# - 1))
        _provider__soup provider-soup "${COMP_WORDS[COMP_CWORD]}" "${COMP_WORDS[COMP_CWORD - 1]}"
        echo "${COMPREPLY[*]}"
    "#;
    for (words, expected) in [
        (["provider-soup", "disc"].as_slice(), "disconnect"),
        (&["provider-soup", "connect", "min"], "mine"),
        (&["provider-soup", "disconnect", "openro"], "openrouter"),
        (&["provider-soup", "start", "--no"], "--no-web"),
    ] {
        let output = Command::new("bash")
            .args(["--norc", "--noprofile", "-c", press_tab, "bash"])
            .args(words)
            .env("HOME", &home.path)
            .output()
            .unwrap();
        let offered = String::from_utf8_lossy(&output.stdout);
        let offered: Vec<&str> = offered.split_whitespace().collect();
        assert!(offered.contains(&expected), "{words:?}: {}", all(&output));
    }
}

#[test]
fn a_refused_key_is_not_saved_or_shown() {
    for status in [401, 403] {
        let home = Home::new();
        let provider = Provider::start(true, status);
        home.provider("acme", provider.port, BEARER, "");
        let output = home.feed(&["connect", "acme"], "sk-wrong-987654321");
        assert_eq!(code(&output), 1);
        assert!(all(&output).contains(&status.to_string()));
        assert!(!all(&output).contains("sk-"));
        assert!(!home.connected("acme"));
        let output = home.feed(&["connect", "acme", "--no-check"], "sk-wrong-987654321");
        assert_eq!(code(&output), 0);
        assert!(home.connected("acme"));
    }
}

#[test]
fn a_key_that_cannot_be_checked_is_saved() {
    let home = Home::new();
    home.provider("acme", UNUSED_PORT, BEARER, "");
    let output = home.feed(&["connect", "acme"], KEY);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(all(&output).contains("saved but not checked"));
    assert!(home.connected("acme"));

    let provider = Provider::start(true, 503);
    home.provider("busy", provider.port, BEARER, "");
    let output = home.feed(&["connect", "busy"], "sk-other-55555555");
    assert_eq!(code(&output), 0);
    assert!(all(&output).contains("saved but not checked"));
}

#[test]
fn an_empty_or_broken_key_is_refused() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    let output = home.feed(&["connect", "acme"], "\n");
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("https://example.com/keys"));
    assert_eq!(code(&home.feed(&["connect", "acme"], "two words")), 1);
    assert!(provider.requests.lock().unwrap().is_empty());
}

#[test]
fn variables_are_set_without_a_terminal() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider(
        "acme",
        provider.port,
        BEARER,
        "[headers]\nx-team = \"{team}\"\n[variables.team]\nprompt = \"Team\"\n",
    );
    let output = home.feed(&["connect", "acme"], KEY);
    assert_eq!(code(&output), 2);
    assert!(all(&output).contains("--set team=VALUE"));
    let output = home.feed(&["connect", "acme", "--set", "team=blue"], KEY);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(provider.requests.lock().unwrap()[0].contains("x-team: blue"));
    assert!(home.connected("acme"));
}

#[test]
fn a_key_in_the_environment_counts_until_it_is_unset() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    let auth = format!("{BEARER}\nenv = [\"ACME_KEY\"]");
    home.provider("acme", provider.port, &auth, "");
    let with_key = |args: &[&str]| {
        let mut command = home.command(args);
        command.env("ACME_KEY", KEY).output().unwrap()
    };
    assert!(!all(&with_key(&["providers"])).contains("connected"));
    let output = with_key(&["connect", "acme"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(all(&output).contains("Using the key in ACME_KEY"));
    let output = with_key(&["status"]);
    assert!(
        all(&output).contains("key from ACME_KEY"),
        "{}",
        all(&output)
    );
    assert!(!all(&output).contains(KEY));
    assert!(!home.connected("acme"));
    assert_eq!(code(&with_key(&["disconnect", "acme"])), 0);
    assert!(!all(&with_key(&["providers"])).contains("connected"));

    let mut command = home.command(&["disconnect", "openai"]);
    let output = command.env("OPENAI_API_KEY", KEY).output().unwrap();
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("OPENAI_API_KEY") && !all(&output).contains(KEY));
}

#[test]
fn starts_once_and_stops() {
    let home = Home::new();
    assert_eq!(home.status()["running"], false);
    assert_eq!(home.status()["url"], Value::Null);
    assert_eq!(code(&home.run(&["stop"])), 0);
    assert_eq!(code(&home.run(&["close"])), 0);

    let output = home.run(&["start", "--port", "0"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let status = home.status();
    assert_eq!(status["running"], true);
    assert_eq!(status["version"], env!("CARGO_PKG_VERSION"));
    let url = status["url"].as_str().unwrap().to_owned();
    assert!(all(&output).contains(&url));
    let address = url
        .trim_start_matches("http://")
        .trim_end_matches("/v1")
        .to_owned();
    let page = get(&address, "/");
    assert!(page.contains("provider-soup") && page.contains("Connect a provider"));

    let again = home.run(&["start"]);
    assert_eq!(code(&again), 0, "{}", all(&again));
    assert!(all(&again).contains("already running"));
    assert_eq!(home.status()["url"], url.as_str());
    let elsewhere = home.run(&["start", "--port", "1"]);
    assert_eq!(code(&elsewhere), 1);

    let output = home.run(&["stop"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert_eq!(home.status()["running"], false);
    assert!(TcpStream::connect(&address).is_err());
}

#[test]
fn a_running_server_uses_new_keys_and_says_when_it_must_restart() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    assert_eq!(code(&home.run(&["start", "--port", "0"])), 0);
    let output = home.feed(&["connect", "acme"], KEY);
    assert!(all(&output).contains("Use it at"), "{}", all(&output));
    let status = all(&home.run(&["status"]));
    let line = "Acme acme (custom, 2 models, key in a file)";
    assert!(status.contains(line), "{status}");

    home.provider("later", provider.port, BEARER, "");
    let output = home.feed(&["connect", "later"], KEY);
    assert_eq!(code(&output), 0);
    assert!(all(&output).contains("Restart"), "{}", all(&output));
}

#[test]
fn starting_many_times_at_once_runs_one() {
    let home = Home::new();
    let port = free_port().to_string();
    let children: Vec<Child> = (0..6)
        .map(|number| {
            let web = ["start", "--port", &port];
            let no_web = ["start", "--no-web"];
            let args: &[&str] = if number % 2 == 0 { &web } else { &no_web };
            home.command(args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in children {
        let output = child.wait_with_output().unwrap();
        assert_eq!(code(&output), 0, "{}", all(&output));
    }
    let status = home.status();
    assert_eq!(status["running"], true);
    assert_eq!(status["url"], format!("http://127.0.0.1:{port}/v1"));
    let log = std::fs::read_to_string(home.path.join("server.log")).unwrap();
    assert_eq!(log.matches("is running").count(), 1, "{log}");
    assert_eq!(code(&home.run(&["stop"])), 0);
    assert_eq!(home.status()["running"], false);
}

#[test]
fn serve_and_start_at_once_end_up_as_one() {
    for _ in 0..5 {
        let home = Home::new();
        let port = free_port().to_string();
        let mut serve = home
            .command(&["serve", "--no-web"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let output = home.run(&["start", "--port", &port]);
        assert_eq!(code(&output), 0, "{}", all(&output));
        let status = home.status();
        assert_eq!(status["running"], true);
        assert_eq!(status["url"], format!("http://127.0.0.1:{port}/v1"));
        assert_eq!(code(&home.run(&["stop"])), 0);
        serve.wait().unwrap();
        assert_eq!(home.status()["running"], false);
    }
}

#[test]
fn one_server_opens_and_closes_its_web_address() {
    let home = Home::new();
    let output = home.run(&["start", "--no-web"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(all(&output).contains("without a web address"));
    let status = home.status();
    let socket = home.path.join("run/provider-soup.sock");
    assert_eq!(
        (&status["running"], &status["url"], &status["outdated"]),
        (&Value::Bool(true), &Value::Null, &Value::Bool(false))
    );
    assert_eq!(status["socket"], socket.to_str().unwrap());
    let pid = home.pid(&socket);
    let again = home.run(&["start", "--no-web"]);
    assert_eq!(code(&again), 0);
    assert!(all(&again).contains("already running"));

    let port = free_port().to_string();
    let output = home.run(&["start", "--port", &port]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let url = format!("http://127.0.0.1:{port}/v1");
    assert!(all(&output).contains(&url));
    assert_eq!(home.status()["url"], url);
    assert_eq!(home.pid(&socket), pid);
    let kept = home.run(&["start", "--no-web"]);
    assert!(all(&kept).contains(&url), "{}", all(&kept));
    let other = home.run(&["start", "--port", "1"]);
    assert_eq!(code(&other), 1);
    assert!(all(&other).contains("provider-soup close"));

    let output = home.run(&["close"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert_eq!(home.status()["url"], Value::Null);
    assert_eq!(home.pid(&socket), pid);
    assert!(all(&home.run(&["close"])).contains("No web address"));
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let output = home.run(&["start", "--port", &port]);
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("already in use"), "{}", all(&output));
    assert_eq!(home.pid(&socket), pid);
}

#[test]
fn a_server_that_died_is_replaced() {
    let home = Home::new();
    assert_eq!(code(&home.run(&["start", "--no-web"])), 0);
    let socket = home.path.join("run/provider-soup.sock");
    let pid = home.pid(&socket);
    let killed = Command::new("kill").args(["-9", &pid]).status().unwrap();
    assert!(killed.success());
    wait_for(|| home.status()["running"] == false);
    assert!(socket.exists());
    let output = home.run(&["start", "--no-web"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert_ne!(home.pid(&socket), pid);
    assert_eq!(code(&home.run(&["stop"])), 0);
    assert!(!socket.exists());

    std::fs::write(&socket, "mine").unwrap();
    let output = home.run(&["start", "--no-web"]);
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("not a socket"), "{}", all(&output));
}

#[test]
fn a_long_folder_name_works() {
    let home = Home::new();
    let folder = home.path.join("a".repeat(120));
    let run = |args: &[&str]| {
        let mut command = home.command(args);
        command.env("PROVIDER_SOUP_HOME", &folder).output().unwrap()
    };
    let output = run(&["start", "--no-web"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let status: Value = serde_json::from_slice(&run(&["status", "--json"]).stdout).unwrap();
    assert_eq!(status["running"], true);
    let socket = PathBuf::from(status["socket"].as_str().unwrap());
    assert!(socket.starts_with("/tmp") && socket.exists());
    assert_eq!(code(&run(&["stop"])), 0);
    assert!(!socket.exists());
}

const OLDER: &str = r#"
import fcntl, http.server, json, os, signal, socketserver, sys
folder, port = sys.argv[1], int(sys.argv[2])
record = open(f"{folder}/server-{port}.json", "w")
fcntl.flock(record, fcntl.LOCK_EX)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"name": "provider-soup", "version": "0.1.0", "pid": os.getpid(), "data": []}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
socketserver.TCPServer.allow_reuse_address = True
server = socketserver.TCPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
json.dump({"pid": os.getpid(), "port": port, "background": True}, record)
record.flush()
server.serve_forever()
"#;

#[test]
fn an_older_version_is_named_and_replaced() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    assert_eq!(code(&home.feed(&["connect", "acme"], KEY)), 0);
    let keys = std::fs::read(home.path.join("credentials.toml")).unwrap();
    let port = free_port().to_string();
    let older = || {
        let child = Command::new("python3")
            .args(["-I", "-c", OLDER, home.path.to_str().unwrap(), &port])
            .spawn()
            .unwrap();
        wait_for(|| home.status()["running"] == true);
        child
    };
    let mut child = older();
    let status = home.status();
    let url = format!("http://127.0.0.1:{port}/v1");
    assert_eq!(
        (&status["outdated"], &status["url"]),
        (&Value::Bool(true), &Value::String(url.clone()))
    );
    assert!(all(&home.run(&["status"])).contains("older version"));
    for args in [&["serve", "--no-web"] as &[&str], &["close"]] {
        let output = home.run(args);
        assert_eq!(code(&output), 1);
        assert!(all(&output).contains("older version"), "{}", all(&output));
    }
    assert!(child.try_wait().unwrap().is_none());

    let output = home.run(&["start", "--no-web"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert!(all(&output).contains("Replacing the older version"));
    assert_eq!(child.wait().unwrap().code(), Some(0));
    let status = home.status();
    assert_eq!(status["outdated"], false);
    assert_eq!(status["url"], url, "other programs still use this address");
    assert!(home.connected("acme"));
    let after = std::fs::read(home.path.join("credentials.toml")).unwrap();
    assert_eq!(after, keys);
    assert!(!home.path.join(format!("server-{port}.json")).exists());

    assert_eq!(code(&home.run(&["stop"])), 0);
    let mut child = older();
    assert_eq!(code(&home.run(&["stop"])), 0);
    assert_eq!(child.wait().unwrap().code(), Some(0));
    assert_eq!(home.status()["running"], false);
}

#[test]
fn a_port_in_use_is_explained() {
    let home = Home::new();
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    for command in ["serve", "start"] {
        let output = home.run(&[command, "--port", &port]);
        assert_eq!(code(&output), 1);
        let text = all(&output);
        assert!(
            text.contains(&format!("Port {port} is already in use")),
            "{text}"
        );
        assert!(text.contains("--port"));
    }
}

#[test]
fn stop_leaves_other_processes_alone() {
    let home = Home::new();
    let mut other = Command::new("sleep").arg("60").spawn().unwrap();
    let somebody = Provider::start(false, 401);
    let record = home.path.join(format!("server-{}.json", somebody.port));
    let state = format!(
        r#"{{"pid":{},"port":{},"background":true}}"#,
        other.id(),
        somebody.port
    );
    std::fs::write(&record, state).unwrap();
    let output = home.run(&["stop"]);
    assert_eq!(code(&output), 0);
    assert!(all(&output).contains("not running"));

    let held = std::fs::File::open(&record).unwrap();
    held.lock().unwrap();
    let output = home.run(&["stop"]);
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("left alone"), "{}", all(&output));
    assert_eq!(home.status()["running"], false);
    std::thread::sleep(Duration::from_millis(100));
    assert!(other.try_wait().unwrap().is_none());
    drop(held);
    other.kill().unwrap();
    other.wait().unwrap();
}

#[test]
fn finds_and_stops_servers_started_with_serve() {
    let home = Home::new();
    let port = free_port().to_string();
    let mut serve = home
        .command(&["serve", "--port", &port])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(serve.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(
        line.contains(&format!("http://127.0.0.1:{port}/v1")),
        "{line}"
    );
    wait_for(|| home.status()["running"] == true);
    let second = home.run(&["serve", "--port", &free_port().to_string()]);
    assert_eq!(code(&second), 1);
    let place = format!("already running at http://127.0.0.1:{port}/v1");
    assert!(all(&second).contains(&place), "{}", all(&second));
    let output = home.run(&["stop"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert_eq!(serve.wait().unwrap().code(), Some(0));
    assert_eq!(home.status()["running"], false);
}

#[test]
fn one_bad_file_does_not_stop_the_others() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    home.provider("bad", provider.port, "type = \"magic\"", "");
    let output = home.feed(&["connect", "acme"], KEY);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let warning = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(warning.contains("bad/provider.toml") && warning.contains("magic"));
    let output = home.feed(&["connect", "bad"], KEY);
    assert_eq!(code(&output), 1);
    assert!(all(&output).contains("cannot be used") && all(&output).contains("magic"));
    assert_eq!(home.status()["problems"].as_array().unwrap().len(), 1);
}

#[test]
fn names_providers_that_do_not_answer() {
    let home = Home::new();
    home.provider("acme", free_port(), BEARER, "");
    assert_eq!(code(&home.feed(&["connect", "acme"], KEY)), 0);
    std::fs::write(home.path.join("config.toml"), "speed = 1").unwrap();

    let output = home.run(&["models"]);
    assert_eq!(code(&output), 0);
    let text = all(&output);
    assert!(text.contains("Could not reach Acme acme"), "{text}");
    assert!(text.contains("config.toml") && !text.contains("Connect a provider"));
    assert!(text.contains("\n1 | speed = 1\n"), "{text}");
    assert!(all(&home.run(&["status"])).contains("Could not reach Acme acme"));
    let status = home.status();
    let acme = one(&status, "acme");
    assert!(
        acme["problem"]
            .as_str()
            .unwrap()
            .contains("Could not reach")
    );
    assert_eq!(
        (&acme["models"], &acme["custom"]),
        (&0.into(), &true.into())
    );
    assert!(one(&status, "openai")["problem"].is_null());
    assert_eq!(status["problems"].as_array().unwrap().len(), 1);

    std::fs::remove_file(home.path.join("config.toml")).unwrap();
    assert_eq!(code(&home.run(&["start", "--port", "0"])), 0);
    let acme = one(&home.status(), "acme").clone();
    assert!(
        acme["problem"]
            .as_str()
            .unwrap()
            .contains("Could not reach")
    );
}

fn one<'a>(status: &'a Value, id: &str) -> &'a Value {
    let providers = status["providers"].as_array().unwrap();
    providers.iter().find(|p| p["id"] == id).unwrap()
}

#[test]
fn finds_providers_by_name_and_suggests_close_ones() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme-cloud", provider.port, BEARER, "");
    let output = home.feed(&["connect", "Acme Acme Cloud"], KEY);
    assert_eq!(code(&output), 0, "{}", all(&output));
    assert_eq!(code(&home.run(&["disconnect", "ACMECLOUD"])), 0);
    assert!(!home.connected("acme-cloud"));
    let output = home.run(&["connect", "opnai"]);
    assert_eq!(code(&output), 2);
    assert!(
        all(&output).contains("Did you mean openai"),
        "{}",
        all(&output)
    );
}

#[test]
fn a_custom_provider_says_where_the_key_goes() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("openai", provider.port, BEARER, "");
    let output = home.feed(&["connect", "openai"], KEY);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let text = all(&output);
    assert!(text.contains(&format!("go to http://127.0.0.1:{}/v1", provider.port)));
    assert!(text.contains("replaces the built-in provider openai"));
    assert!(all(&home.run(&["providers"])).contains("custom, connected"));
    assert!(all(&home.run(&["status"])).contains("custom, 2 models"));
}

#[test]
fn a_key_stays_with_the_address_it_was_given_for() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    assert_eq!(code(&home.feed(&["connect", "acme"], KEY)), 0);
    let ask = || {
        assert_eq!(code(&home.run(&["start", "--port", "0"])), 0);
        let url = home.status()["url"].as_str().unwrap().to_owned();
        let address = url.trim_start_matches("http://").trim_end_matches("/v1");
        post(
            address,
            "/v1/chat/completions",
            r#"{"model":"acme/small","messages":[{"role":"user","content":"Hello"}]}"#,
        )
    };
    ask();
    assert_eq!(code(&home.run(&["stop"])), 0);
    provider.requests.lock().unwrap().clear();
    ask();
    let asked = provider.requests.lock().unwrap().clone();
    let chat = asked.iter().find(|r| r.starts_with("POST ")).unwrap();
    assert!(chat.contains(&format!("Bearer {KEY}")));
    assert_eq!(code(&home.run(&["stop"])), 0);

    let elsewhere = Provider::start(false, 401);
    home.provider("acme", elsewhere.port, BEARER, "");
    assert!(!home.connected("acme"));
    let answer = ask();
    assert!(answer.contains("connect acme"), "{answer}");
    let text = all(&home.run(&["status"]));
    assert!(text.contains("Its address changed"), "{text}");
    assert!(all(&home.run(&["providers"])).contains("address changed"));
    let asked = elsewhere.requests.lock().unwrap().clone();
    assert!(asked.iter().all(|request| !request.contains(KEY)));

    assert_eq!(code(&home.feed(&["connect", "acme"], KEY)), 0);
    assert!(home.connected("acme"));
}

const PRICED: &str = r#"
[[models.known]]
id = "tiny"
context_window = 128000
max_output_tokens = 16384
price = { input = 0.0001, output = 0.30000000000000004 }
[[models.known]]
id = "huge"
price = { input = 600.0, output = 0.0 }
[[models.known]]
id = "long"
price = { input = 1.25, output = 10.0, cache_read = 0.125, long_context = true }
[[models.known]]
id = "secret-cloud"
"#;

#[test]
fn shows_what_models_cost() {
    let home = Home::new();
    home.provider("acme", free_port(), "type = \"none\"", PRICED);
    assert_eq!(code(&home.run(&["connect", "acme"])), 0);
    let output = home.run(&["models"]);
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        text,
        "\
Prices are in US dollars per million tokens.

MODEL                   INPUT       OUTPUT  CONTEXT  MAX OUTPUT
acme/huge             $600.00         free
acme/long          from $1.25  from $10.00
acme/secret-cloud
acme/tiny             $0.0001        $0.30   128000       16384
"
    );

    let output = home.run(&["models", "--sort", "price", "--json"]);
    let models: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        ["acme/tiny", "acme/long", "acme/huge", "acme/secret-cloud"]
    );
    let expected = serde_json::json!({
        "input": 1.25, "output": 10.0, "cache_read": 0.125, "long_context": true, "source": "file"
    });
    assert_eq!(models[1]["pricing"], expected);
    assert!(models[3].get("pricing").is_none());

    assert_eq!(code(&home.run(&["start", "--port", "0"])), 0);
    let url = home.status()["url"].as_str().unwrap().to_owned();
    let address = url.trim_start_matches("http://").trim_end_matches("/v1");
    let answer = get(address, "/v1/models/acme/long");
    let body = answer.split("\r\n\r\n").nth(1).unwrap();
    let served: Value = serde_json::from_str(body).unwrap();
    assert_eq!(served["pricing"], expected);
}

#[test]
fn the_page_estimates_what_was_spent() {
    let home = Home::new();
    let provider = Provider::start(false, 401);
    for id in ["one", "two", "three"] {
        home.provider(id, provider.port, "type = \"none\"", PRICED);
        assert_eq!(code(&home.run(&["connect", id])), 0);
    }
    assert_eq!(code(&home.run(&["start", "--port", "0"])), 0);
    let url = home.status()["url"].as_str().unwrap().to_owned();
    let address = url.trim_start_matches("http://").trim_end_matches("/v1");
    for model in [
        "one/tiny",
        "two/long",
        "two/secret-cloud",
        "three/secret-cloud",
    ] {
        let body =
            format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"Hello"}}]}}"#);
        let answer = post(address, "/v1/chat/completions", &body);
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    }
    let page = get(address, "/");
    let cost = |id: &str| {
        let start = page
            .find(&format!(r#"<span class="id">{id}</span>"#))
            .unwrap();
        let row = page[start..].split("</tr>").next().unwrap().to_owned();
        let cell = row.split(r#"data-label="Estimated cost">"#).nth(1).unwrap();
        let cost = cell.split('<').next().unwrap().to_owned();
        (cost, row.contains("leaves out 1,200,000 tokens"))
    };
    assert_eq!(cost("one"), ("$0.06".into(), false));
    assert_eq!(cost("two"), ("at least $3.25".into(), true));
    assert_eq!(cost("three"), ("unknown".into(), true));
}

#[cfg(target_os = "linux")]
#[test]
fn a_narrow_terminal_keeps_ids_and_prices() {
    let home = Home::new();
    let long = "a-model-with-a-really-long-identifier";
    let known = format!(
        "{PRICED}\n[[models.known]]\nid = \"{long}\"\nprice = {{ input = 2.0, output = 8.0 }}\n"
    );
    home.provider("acme", free_port(), "type = \"none\"", &known);
    assert_eq!(code(&home.run(&["connect", "acme"])), 0);
    let (text, _) = in_terminal(&home, 40, "models", &[]);
    let lines: Vec<&str> = text.lines().map(str::trim_end).collect();
    let at = lines.iter().position(|line| line.contains(long)).unwrap();
    assert_eq!(lines[at], format!("acme/{long}"));
    assert_eq!(
        lines[at + 1].split_whitespace().collect::<Vec<_>>(),
        ["$2.00", "$8.00"]
    );
    assert_eq!(lines[at + 1].len(), 40);
    assert!(
        !text.contains("CONTEXT") && !text.contains("16384"),
        "{text}"
    );
    let (text, _) = in_terminal(&home, 100, "models", &[]);
    assert!(text.contains("CONTEXT") && text.contains("16384"), "{text}");
}

#[test]
fn warns_when_two_local_providers_share_an_address() {
    let home = Home::new();
    let provider = Provider::start(false, 401);
    for id in ["one", "two"] {
        home.provider(id, provider.port, "type = \"none\"", "");
    }
    assert!(!all(&home.run(&["connect", "one"])).contains("already uses"));
    let output = home.run(&["connect", "two"]);
    assert_eq!(code(&output), 0);
    assert!(all(&output).contains("Acme one (one) already uses this address"));
}

#[test]
fn json_has_no_raw_control_characters() {
    let home = Home::new();
    let known = "[[models.known]]\nid = \"a\\u009Bb\"\n";
    home.provider("acme", free_port(), "type = \"none\"", known);
    assert_eq!(code(&home.run(&["connect", "acme"])), 0);
    let output = home.run(&["models", "--json"]);
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains('\u{9b}') && text.contains("\\u009b"),
        "{text}"
    );
    let models: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(models[0]["id"], "acme/a\u{9b}b");
}

#[test]
fn lists_the_models_of_connected_providers() {
    let home = Home::new();
    let provider = Provider::start(false, 401);
    home.provider("acme", provider.port, "type = \"none\"", "");
    let output = home.run(&["models", "--json"]);
    assert_eq!(output.stdout, b"[]\n");
    assert_eq!(code(&home.run(&["connect", "acme"])), 0);
    assert!(home.connected("acme"));
    let output = home.run(&["models", "--json"]);
    assert_eq!(code(&output), 0, "{}", all(&output));
    let models: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    for id in ["acme/small", "acme/large"] {
        assert!(models.iter().any(|m| m["id"] == id));
    }
    let output = home.run(&["models"]);
    assert!(all(&output).contains("acme/small"));
    assert_eq!(code(&home.run(&["disconnect", "acme"])), 0);
    assert!(!home.connected("acme"));
}

#[cfg(target_os = "linux")]
#[test]
fn a_typed_key_is_not_echoed() {
    let home = Home::new();
    let provider = Provider::start(true, 401);
    home.provider("acme", provider.port, BEARER, "");
    let (text, _) = in_terminal(
        &home,
        100,
        "connect",
        &[
            ("Find a provider", "zzz"),
            ("No provider matches", "\x7f\x7f\x7facme"),
            ("Find a provider: acme", "\r"),
            ("key (hidden", "sk-wrong-1\r"),
            ("key (hidden", &format!("{KEY}\r")),
        ],
    );
    assert!(text.contains("did not accept this key"), "{text}");
    assert!(text.contains("No provider matches"), "{text}");
    assert!(text.contains("https://example.com/keys"), "{text}");
    assert!(text.contains("2 models"), "{text}");
    assert!(!text.contains(KEY) && !text.contains("sk-"));
    assert!(home.connected("acme"));

    for (args, wait, key) in [
        ("connect", "Find a provider", "\x03"),
        ("connect", "Find a provider", "\x1b"),
        ("connect acme", "key (hidden", "\x1b"),
    ] {
        let (text, code) = in_terminal(&home, 100, args, &[(wait, key)]);
        assert!(text.contains("Cancelled"), "{text}");
        assert_eq!(code, Some(130));
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_narrow_picker_shortens_long_ids() {
    let home = Home::new();
    let id = "a-provider-with-a-really-long-identifier";
    home.provider(id, 1, "type = \"none\"", "");
    let (text, _) = in_terminal(
        &home,
        40,
        "connect",
        &[("Find a provider", "really long"), ("really long_", "\x1b")],
    );
    assert!(text.contains('…'), "{text}");
    assert!(!text.contains(id));
}

#[cfg(target_os = "linux")]
fn in_terminal(
    home: &Home,
    columns: u16,
    args: &str,
    steps: &[(&str, &str)],
) -> (String, Option<i32>) {
    let program = env!("CARGO_BIN_EXE_provider-soup");
    let command = format!("stty rows 24 cols {columns}; exec {program} {args}");
    let mut child = Command::new("script")
        .args(["-qec", &command, "/dev/null"])
        .env("PROVIDER_SOUP_HOME", &home.path)
        .env("PROVIDER_SOUP_KEY_STORE", "file")
        .env("PROVIDER_SOUP_PRICES_URL", NO_PRICES)
        .env("TERM", "xterm")
        .env_remove("NO_COLOR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut keyboard = child.stdin.take().unwrap();
    let mut screen = child.stdout.take().unwrap();
    let text = Arc::new(Mutex::new(Vec::new()));
    let copy = text.clone();
    let reader = std::thread::spawn(move || {
        let mut chunk = [0; 4096];
        while let Ok(read @ 1..) = screen.read(&mut chunk) {
            copy.lock().unwrap().extend_from_slice(&chunk[..read]);
        }
    });
    let shown = || String::from_utf8_lossy(&text.lock().unwrap()).into_owned();
    let mut seen = 0;
    for (wait, keys) in steps {
        wait_for(|| shown().get(seen..).is_some_and(|new| new.contains(wait)));
        seen = shown().len();
        keyboard.write_all(keys.as_bytes()).unwrap();
        keyboard.flush().unwrap();
    }
    let code = child.wait().unwrap().code();
    reader.join().unwrap();
    (shown(), code)
}

fn wait_for(ready: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn free_port() -> u16 {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let start = std::process::id() as usize * 50;
    let mut ports = std::iter::repeat_with(|| {
        let next = start + NEXT.fetch_add(1, Ordering::Relaxed);
        20_000 + (next % 10_000) as u16
    });
    ports
        .find(|port| TcpListener::bind(("127.0.0.1", *port)).is_ok())
        .unwrap()
}

fn get(address: &str, path: &str) -> String {
    call(address, "GET", path, "")
}

fn post(address: &str, path: &str, body: &str) -> String {
    call(address, "POST", path, body)
}

fn call(address: &str, method: &str, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(address).unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nhost: {address}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    text
}
