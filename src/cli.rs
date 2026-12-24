//! The `provider-soup` commands.

use crate::config::{Auth, ConfigError, Kind, Price, ProviderConfig, Variable};
use crate::credentials::{Credentials, Place};
use crate::error::Error;
use crate::keychain::{SystemKeychain, Trouble};
use crate::models::Model;
use crate::registry::Registry;
use crate::router::settings_problem;
use crate::server::{self, App, Listening};
use crate::service::{Found, Job, Manager, Service};
use crate::socket::{self, Socket};
use crate::{models, paths, upstream};
use clap::builder::PossibleValuesParser;
use clap::{CommandFactory, Parser, Subcommand};
use clap_complete::Shell;
use futures::future::join_all;
use reqwest::Method;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, IsTerminal, Read, Seek, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitCode, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::signal::unix::{SignalKind, signal};

/// The port used when none is given.
pub const DEFAULT_PORT: u16 = 8790;

const START_LOCK: &str = ".start.lock";
const STATE_FILE: &str = "server.json";
const WEB: &str = "/control/web";
const LOG_FILE: &str = "server.log";
const KEY_STORE: &str = "PROVIDER_SOUP_KEY_STORE";
const IN_A_FILE: &str = "add --store file to save the key in a file only you can read.";
const UNSAVED_KEY: &str = "provider-soup-key";
const MAX_KEY_BYTES: u64 = 64 * 1024;
const KEYCHAIN_TIMEOUT: Duration = Duration::from_secs(60);
const CHECK_TIMEOUT: Duration = Duration::from_secs(15);
const START_TIMEOUT: Duration = Duration::from_secs(15);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const POLL: Duration = Duration::from_millis(50);
const ANSWER_TIMEOUT: Duration = Duration::from_secs(2);
const IDLE: Duration = Duration::from_secs(30 * 60);

#[derive(Parser)]
#[command(
    name = "provider-soup",
    version,
    about = "One local API for every model provider",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List every provider and whether it is connected
    Providers {
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Connect a provider; the key is typed in or read from standard input
    Connect {
        /// The provider's ID or name, or nothing to choose from a list
        provider: Option<String>,
        /// Set one of the provider's variables instead of being asked
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
        /// Save without checking the key first
        #[arg(long)]
        no_check: bool,
        /// Where to save the key [default: the keychain, or the file when there is none]
        #[arg(long, value_enum, value_name = "PLACE")]
        store: Option<Place>,
    },
    /// Forget a provider's key and variables
    Disconnect {
        /// The provider's ID or name
        provider: String,
    },
    /// List the models of the connected providers and what they cost
    Models {
        /// Print JSON
        #[arg(long)]
        json: bool,
        /// The order; by price puts the cheapest input first
        #[arg(long, value_enum, value_name = "ORDER", default_value_t = Sort::Name)]
        sort: Sort,
    },
    /// Run in this terminal until Ctrl-C
    Serve {
        #[command(flatten)]
        web: Web,
        #[arg(long, hide = true)]
        background: bool,
    },
    /// Run in the background, or open the web address of the one that runs
    Start {
        #[command(flatten)]
        web: Web,
    },
    /// Close the web address and keep running for programs that use the socket
    Close,
    /// Stop it, however it was started
    Stop,
    /// Start it now and whenever you log in
    Enable {
        #[command(flatten)]
        web: Web,
    },
    /// Stop it and no longer start it when you log in
    Disable,
    /// Show whether it is running and what is connected
    Status {
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Print a shell completion script
    #[command(long_about = "Print a completion script for SHELL to stdout.\n\n\
            For example: provider-soup completions bash > ~/.local/share/bash-completion/completions/provider-soup")]
    Completions {
        /// The shell to complete for.
        shell: Shell,
    },
}

#[derive(Clone, Copy, clap::Args)]
struct Web {
    /// The port of the web address [default: 8790]
    #[arg(long, value_name = "N")]
    port: Option<u16>,
    /// Open no web address, only the socket that programs such as Borril use
    #[arg(long, conflicts_with = "port")]
    no_web: bool,
}

impl Web {
    fn wanted(self) -> Option<u16> {
        (!self.no_web).then(|| self.port.unwrap_or(DEFAULT_PORT))
    }

    fn args(self) -> Vec<String> {
        match self.wanted() {
            Some(port) => vec!["--port".into(), port.to_string()],
            None => vec!["--no-web".into()],
        }
    }
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Sort {
    Name,
    Price,
}

struct Failure {
    code: u8,
    message: String,
}

type Outcome<T = ()> = Result<T, Failure>;

fn failed(message: impl Into<String>) -> Failure {
    Failure {
        code: 1,
        message: message.into(),
    }
}

fn misused(message: impl Into<String>) -> Failure {
    Failure {
        code: 2,
        message: message.into(),
    }
}

fn cancelled() -> Failure {
    Failure {
        code: 130,
        message: "Cancelled.".into(),
    }
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        failed(error.message)
    }
}

/// Runs one command and returns its exit code: 0 for success, 1 for failure, 2 for wrong usage
/// and 130 when the user cancels.
pub async fn run(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(error) => {
            let _ = error.print();
            return ExitCode::from(error.exit_code() as u8);
        }
    };
    match execute(cli.command).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            let _ = writeln!(
                std::io::stderr(),
                "{} {}",
                paint(std::io::stderr().is_terminal(), "31", "error:"),
                failure.message
            );
            ExitCode::from(failure.code)
        }
    }
}

async fn execute(command: Command) -> Outcome {
    let home = Home::open()?;
    match command {
        Command::Providers { json } => list_providers(&home, json),
        Command::Connect {
            provider,
            set,
            no_check,
            store,
        } => connect(&home, provider, &set, no_check, store).await,
        Command::Disconnect { provider } => disconnect(&home, &provider),
        Command::Models { json, sort } => list_models(&home, json, sort).await,
        Command::Serve { web, background } => serve(&home, web, background).await,
        Command::Start { web } => start(&home, web).await,
        Command::Close => close(&home).await,
        Command::Stop => stop(&home).await,
        Command::Enable { web } => enable(&home, web).await,
        Command::Disable => disable(&home).await,
        Command::Status { json } => status(&home, json).await,
        Command::Completions { shell } => completions(&home, shell),
    }
}

fn completions(home: &Home, shell: Shell) -> Outcome {
    let registry = home.quiet_registry()?;
    let plain = |id: &&str| {
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    let ids: Vec<String> = registry
        .iter()
        .map(|(id, _)| id)
        .filter(plain)
        .map(str::to_owned)
        .collect();
    let mut command = Cli::command();
    for name in ["connect", "disconnect"] {
        let known = PossibleValuesParser::new(ids.clone());
        command = command.mut_subcommand(name, |command| {
            command.mut_arg("provider", |provider| provider.value_parser(known))
        });
    }
    let mut script = Vec::new();
    clap_complete::generate(shell, &mut command, "provider-soup", &mut script);
    let mut script =
        String::from_utf8_lossy(&script).replace("provider__subcmd__soup", "provider__soup");
    if shell == Shell::Fish {
        script.push_str(&format!(
            "complete -c provider-soup -n \"__fish_seen_subcommand_from connect disconnect\" -f -a \"{}\"\n",
            ids.join(" ")
        ));
    }
    print(&script)
}

struct Home {
    dir: PathBuf,
}

impl Home {
    fn open() -> Outcome<Self> {
        let dir = paths::config_dir().ok_or_else(|| {
            failed("Set HOME or PROVIDER_SOUP_HOME to a folder for the settings.")
        })?;
        let dir =
            std::path::absolute(&dir).map_err(|e| failed(format!("{}: {e}", dir.display())))?;
        Ok(Self { dir })
    }

    fn create(&self) -> Outcome {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.dir)
            .map_err(|e| failed(format!("Could not create {}: {e}", self.dir.display())))
    }

    fn quiet_registry(&self) -> Outcome<Registry> {
        let mut registry = Registry::builtin().map_err(|e| failed(e.to_string()))?;
        registry.add_dir(&self.dir.join("providers"));
        Ok(registry)
    }

    fn registry(&self) -> Outcome<Registry> {
        let registry = self.quiet_registry()?;
        self.warn(&registry);
        Ok(registry)
    }

    fn warn(&self, registry: &Registry) {
        for problem in self.file_problems(registry) {
            warn(&format!("{problem}\nThis provider is left out."));
        }
    }

    fn file_problems(&self, registry: &Registry) -> Vec<String> {
        registry
            .problems()
            .iter()
            .map(|problem| self.file_problem(problem))
            .collect()
    }

    fn file_problem(&self, problem: &ConfigError) -> String {
        let folder = self.dir.join("providers").join(&problem.id);
        let file = if problem.id.is_empty() {
            folder
        } else {
            folder.join("provider.toml")
        };
        clean(&file.display().to_string()) + ": " + &clean_lines(&problem.reason)
    }

    fn credentials(&self, registry: &Registry) -> Outcome<Credentials> {
        let credentials = Credentials::open(self.dir.join("credentials.toml"))?;
        let credentials = match key_store()? {
            Some(Place::File) => credentials,
            _ => credentials.with_keychain(Arc::new(SystemKeychain)),
        };
        Ok(credentials.for_registry(registry))
    }

    fn app(&self) -> Outcome<App> {
        let registry = self.registry()?;
        let credentials = self.credentials(&registry)?;
        Ok(App::new(registry, credentials))
    }

    fn state_path(&self) -> PathBuf {
        self.dir.join(STATE_FILE)
    }

    fn socket(&self) -> Outcome<PathBuf> {
        socket::path(&self.dir).map_err(|e| failed(format!("Could not find the socket: {e}")))
    }

    fn log_path(&self) -> PathBuf {
        self.dir.join(LOG_FILE)
    }

    fn unwritable_log(&self, error: &std::io::Error) -> Failure {
        let log = self.log_path();
        failed(format!("Could not write {}: {error}", log.display()))
    }

    fn open_log(&self) -> Outcome<(File, u64)> {
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(self.log_path())
            .map_err(|e| self.unwritable_log(&e))?;
        let end = log.metadata().map_err(|e| self.unwritable_log(&e))?.len();
        Ok((log, end))
    }

    fn lock_start(&self) -> Outcome<File> {
        self.create()?;
        let path = self.dir.join(START_LOCK);
        let fail = |e: std::io::Error| failed(format!("Could not write {}: {e}", path.display()));
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(&path)
            .map_err(fail)?;
        lock.lock().map_err(fail)?;
        Ok(lock)
    }

    fn service(&self) -> Option<Service> {
        Service::here(&self.dir)
    }
}

fn key_store() -> Outcome<Option<Place>> {
    let Some(value) = std::env::var_os(KEY_STORE).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    match value.to_str() {
        Some("keychain") => Ok(Some(Place::Keychain)),
        Some("file") => Ok(Some(Place::File)),
        _ => Err(misused(format!("{KEY_STORE} must be keychain or file."))),
    }
}

fn place_for_key(credentials: Credentials, wanted: Option<Place>) -> Outcome<Credentials> {
    let wanted = match wanted {
        Some(place) => Some(place),
        None => key_store()?,
    };
    if wanted == Some(Place::File) {
        return Ok(credentials.saving_in(Place::File, true));
    }
    let not_saved = |trouble: Trouble, advice: &str| {
        failed(format!(
            "Nothing was saved, because {trouble}. {advice}{IN_A_FILE}"
        ))
    };
    match credentials.usual_place() {
        Ok(Place::File) if wanted.is_some() && key_store()? == Some(Place::File) => {
            Err(not_saved(Trouble::Off, "Unset it, or "))
        }
        Ok(Place::File) if wanted.is_some() => {
            Err(not_saved(Trouble::Absent, "Unlock or start one, or "))
        }
        Ok(place) => Ok(credentials.saving_in(place, wanted.is_some())),
        Err(trouble) => Err(not_saved(trouble, "Unlock it and try again, or ")),
    }
}

fn print(text: &str) -> Outcome {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(error) if error.kind() != ErrorKind::BrokenPipe => {
            Err(failed(format!("Could not write the output: {error}")))
        }
        _ => Ok(()),
    }
}

fn print_json(value: &impl Serialize) -> Outcome {
    let json = serde_json::to_string_pretty(value).map_err(|e| failed(e.to_string()))?;
    let mut text = String::with_capacity(json.len() + 1);
    for c in json.chars() {
        if c.is_control() && c != '\n' {
            text.push_str(&format!("\\u{:04x}", u32::from(c)));
        } else {
            text.push(c);
        }
    }
    text.push('\n');
    print(&text)
}

fn warn(text: &str) {
    let label = paint(std::io::stderr().is_terminal(), "33", "warning:");
    say(&format!("{label} {text}"));
}

fn say(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

fn paint(terminal: bool, code: &str, text: &str) -> String {
    let plain = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
        || std::env::var_os("TERM").is_some_and(|v| v == "dumb");
    if terminal && !plain {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.into()
    }
}

fn out(code: &str, text: &str) -> String {
    paint(std::io::stdout().is_terminal(), code, text)
}

fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn clean_lines(text: &str) -> String {
    let lines: Vec<String> = text.trim().lines().map(clean).collect();
    lines.join("\n")
}

fn table(head: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = head.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let line = |cells: &[String]| {
        let mut text = String::new();
        for (cell, width) in cells.iter().zip(&widths) {
            text.push_str(cell);
            let gap = width + 2 - cell.chars().count();
            text.extend(std::iter::repeat_n(' ', gap));
        }
        text.trim_end().to_owned()
    };
    let head: Vec<String> = head.iter().map(|h| (*h).to_owned()).collect();
    let mut text = out("2", &line(&head));
    text.push('\n');
    for row in rows {
        text.push_str(&line(row));
        text.push('\n');
    }
    text
}

/// The heading a kind of provider is listed under.
pub fn kind_title(kind: Kind) -> &'static str {
    match kind {
        Kind::Cloud => "Cloud",
        Kind::Gateway => "Gateways",
        Kind::Local => "On your machine or network",
        Kind::Subscription => "Subscriptions",
    }
}

/// Every provider, grouped by kind and ordered by name.
pub fn by_kind(registry: &Registry) -> Vec<(Kind, Vec<(&str, &ProviderConfig)>)> {
    [Kind::Cloud, Kind::Gateway, Kind::Local, Kind::Subscription]
        .into_iter()
        .filter_map(|kind| {
            let mut found: Vec<_> = registry
                .iter()
                .filter(|(_, config)| config.kind == kind)
                .collect();
            found.sort_by_key(|(_, config)| config.name.to_lowercase());
            (!found.is_empty()).then_some((kind, found))
        })
        .collect()
}

fn fold(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

const EXACT: u8 = 0;
const EXACT_WORD: u8 = 1;

fn rank(id: &str, config: &ProviderConfig, query: &str) -> Option<u8> {
    let whole = fold(query);
    let own = [fold(id), fold(&config.name)];
    let words: Vec<String> = config.search.iter().map(|word| fold(word)).collect();
    let everything = format!(
        "{} {} {} {} {:?}",
        own.join(" "),
        words.join(" "),
        config.name,
        kind_title(config.kind),
        config.kind
    )
    .to_lowercase();
    if own.contains(&whole) {
        Some(EXACT)
    } else if words.contains(&whole) {
        Some(EXACT_WORD)
    } else if own.iter().any(|text| text.starts_with(&whole)) {
        Some(2)
    } else if words.iter().any(|text| text.starts_with(&whole)) {
        Some(3)
    } else if own.iter().any(|text| text.contains(&whole)) {
        Some(4)
    } else {
        query
            .split_whitespace()
            .map(fold)
            .all(|word| everything.contains(&word))
            .then_some(5)
    }
}

/// The providers that match `query` by ID, name, search word or kind, best match first. Case,
/// spaces and punctuation do not matter.
pub fn search<'a>(registry: &'a Registry, query: &str) -> Vec<(&'a str, &'a ProviderConfig)> {
    ranked(registry, query)
        .into_iter()
        .map(|(_, id, config)| (id, config))
        .collect()
}

fn ranked<'a>(registry: &'a Registry, query: &str) -> Vec<(u8, &'a str, &'a ProviderConfig)> {
    if fold(query).is_empty() {
        return Vec::new();
    }
    let mut found: Vec<_> = registry
        .iter()
        .filter_map(|(id, config)| Some((rank(id, config, query)?, id, config)))
        .collect();
    found.sort_by_key(|(rank, _, config)| (*rank, config.name.to_lowercase()));
    found
}

fn typing_errors(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut rows = vec![vec![0; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            rows[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                let changed = usize::from(a[i - 1] != b[j - 1]);
                let mut least = (rows[i - 1][j] + 1)
                    .min(rows[i][j - 1] + 1)
                    .min(rows[i - 1][j - 1] + changed);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    least = least.min(rows[i - 2][j - 2] + 1);
                }
                least
            };
        }
    }
    rows[a.len()][b.len()]
}

fn close_ids<'a>(registry: &'a Registry, query: &str) -> Vec<&'a str> {
    let query: String = fold(query).chars().take(64).collect();
    let allowed = match query.chars().count() {
        0..=2 => return Vec::new(),
        3..=4 => 1,
        _ => 2,
    };
    let mut close: Vec<_> = registry
        .iter()
        .filter_map(|(id, config)| {
            let errors =
                typing_errors(&query, &fold(id)).min(typing_errors(&query, &fold(&config.name)));
            (errors <= allowed).then_some((errors, id))
        })
        .collect();
    close.sort_unstable();
    close.into_iter().map(|(_, id)| id).collect()
}

/// Orders text the way people do, with `model-2` before `model-10`.
pub fn natural(a: &str, b: &str) -> Ordering {
    let (mut left, mut right) = (a, b);
    while !left.is_empty() && !right.is_empty() {
        let digits = |text: &str| {
            text.find(|c: char| !c.is_ascii_digit())
                .unwrap_or(text.len())
        };
        let (l, r) = (digits(left), digits(right));
        let order = if l > 0 && r > 0 {
            let number = |text: &str, end: usize| text[..end].trim_start_matches('0').to_owned();
            let (x, y) = (number(left, l), number(right, r));
            left = &left[l..];
            right = &right[r..];
            x.len().cmp(&y.len()).then_with(|| x.cmp(&y))
        } else {
            let (Some(x), Some(y)) = (left.chars().next(), right.chars().next()) else {
                break;
            };
            left = &left[x.len_utf8()..];
            right = &right[y.len_utf8()..];
            x.to_lowercase().cmp(y.to_lowercase())
        };
        if order.is_ne() {
            return order;
        }
    }
    left.len().cmp(&right.len()).then_with(|| a.cmp(b))
}

fn counted(models: usize) -> String {
    match models {
        1 => "1 model".into(),
        n => format!("{n} models"),
    }
}

fn key_env<'a>(config: &'a ProviderConfig, key: Option<&str>) -> Option<&'a str> {
    let (Auth::ApiKey { env, .. }, Some(key)) = (&config.auth, key) else {
        return None;
    };
    env.iter()
        .find(|name| std::env::var(name).is_ok_and(|value| value.trim() == key))
        .map(String::as_str)
}

#[derive(Default)]
struct Report {
    models: BTreeMap<String, usize>,
    failures: BTreeMap<String, String>,
    from_server: bool,
}

impl Report {
    async fn from_providers(app: &App) -> Self {
        let mut report = Self::default();
        for model in models::list(app, false).await {
            *report.models.entry(model.provider).or_default() += 1;
        }
        report.add_failures(app);
        report
    }

    async fn from_server(server: &Server) -> Option<Self> {
        let list = server.ask("/v1/models", CHECK_TIMEOUT).await?;
        let mut report = Self {
            from_server: true,
            ..Self::default()
        };
        let entries = |name: &str| list[name].as_array().into_iter().flatten();
        for provider in entries("data").filter_map(|model| model["owned_by"].as_str()) {
            *report.models.entry(provider.to_owned()).or_default() += 1;
        }
        for item in entries("unavailable") {
            if let (Some(id), Some(why)) = (item["provider"].as_str(), item["message"].as_str()) {
                report.failures.insert(id.to_owned(), why.to_owned());
            }
        }
        Some(report)
    }

    fn add_failures(&mut self, app: &App) {
        let failures = models::failures(app).into_iter();
        self.failures
            .extend(failures.map(|(id, error)| (id, error.message)));
    }

    fn problem(&self, app: &App, id: &str, config: &ProviderConfig) -> Option<String> {
        if app.credentials.address_changed(id, config) {
            return Some(address_changed(id));
        }
        if !app.credentials.is_connected(id, config) {
            return None;
        }
        if let Some(why) = self.failures.get(id) {
            return Some(clean(why));
        }
        let key = app.credentials.key(id, config);
        let name = key_env(config, key.as_deref())?;
        (self.from_server && !self.models.contains_key(id)).then(|| {
            format!(
                "The running server may not have {name}. Save the key by typing it in: provider-soup connect {id}. Or start the server where {name} is set: provider-soup stop, then provider-soup start."
            )
        })
    }
}

/// What to say about a provider whose file names another address than the one the user
/// connected.
pub fn address_changed(id: &str) -> String {
    format!(
        "Its address changed, so its key is not used. Connect it again with: provider-soup connect {id}"
    )
}

fn list_providers(home: &Home, json: bool) -> Outcome {
    let registry = home.registry()?;
    let credentials = home.credentials(&registry)?;
    let mut rows = Vec::new();
    let mut list = Vec::new();
    for (kind, found) in by_kind(&registry) {
        for (id, config) in found {
            let connected = credentials.is_connected(id, config);
            list.push(json!({
                "id": id,
                "name": config.name,
                "kind": kind,
                "website": config.website,
                "connected": connected,
                "custom": registry.is_custom(id),
            }));
            let state = if credentials.address_changed(id, config) {
                Some("address changed, connect again")
            } else {
                connected.then_some("connected")
            };
            let custom = registry.is_custom(id).then_some("custom");
            let state: Vec<&str> = custom.into_iter().chain(state).collect();
            rows.push(vec![
                id.to_owned(),
                clean(&config.name),
                json!(kind).as_str().unwrap_or_default().to_owned(),
                state.join(", "),
            ]);
        }
    }
    if json {
        return print_json(&list);
    }
    print(&table(&["ID", "NAME", "KIND", "STATE"], &rows))
}

async fn list_models(home: &Home, json: bool, sort: Sort) -> Outcome {
    let app = home.app()?;
    if let Some(problem) = settings_problem(&app) {
        warn(&clean_lines(&problem.message));
    }
    let mut models = models::list(&app, true).await;
    match sort {
        Sort::Name => models.sort_by(|a, b| natural(&a.id, &b.id)),
        Sort::Price => models.sort_by(by_price),
    }
    let mut report = Report::default();
    report.add_failures(&app);
    let mut connected = false;
    for (id, config) in app.registry.iter() {
        connected |= app.credentials.is_connected(id, config);
        if let Some(problem) = report.problem(&app, id, config) {
            warn(&format!("{} ({id}): {problem}", clean(&config.name)));
        }
    }
    if json {
        let models: Vec<Value> = models.iter().map(describe_model).collect();
        return print_json(&models);
    }
    if models.is_empty() {
        say(if connected {
            "The connected providers list no models."
        } else {
            "No models. Connect a provider with: provider-soup connect"
        });
        return Ok(());
    }
    print(&model_table(&models, columns()))
}

fn describe_model(model: &Model) -> Value {
    let mut item = json!({
        "provider": model.provider,
        "id": model.id,
        "name": model.name,
        "context_window": model.context_window,
        "max_output_tokens": model.max_output_tokens,
    });
    if let (Some(price), Some(source)) = (model.price, model.price_source) {
        item["pricing"] = json!(price);
        item["pricing"]["source"] = json!(source);
    }
    item
}

/// One of a model's prices per million tokens: `$2.50`, `from $2.50` when long prompts cost
/// more, `free`, or nothing when it is unknown.
pub fn price_text(model: &Model, which: fn(&Price) -> f64) -> String {
    match model.price.as_ref() {
        None => String::new(),
        Some(price) if which(price) == 0.0 => "free".into(),
        Some(price) => {
            let from = if price.long_context { "from " } else { "" };
            format!("{from}{}", dollars(which(price), 6))
        }
    }
}

fn model_table(models: &[Model], columns: Option<usize>) -> String {
    let count = |n: Option<u64>| n.map(|n| n.to_string()).unwrap_or_default();
    let mut head = vec!["MODEL", "INPUT", "OUTPUT", "CONTEXT", "MAX OUTPUT"];
    let mut rows: Vec<Vec<String>> = models
        .iter()
        .map(|m| {
            vec![
                clean(&m.id),
                price_text(m, |price| price.input),
                price_text(m, |price| price.output),
                count(m.context_window),
                count(m.max_output_tokens),
            ]
        })
        .collect();
    let mut text = String::new();
    let mut prices = 2;
    if rows.iter().all(|row| row[1].is_empty()) {
        head.drain(1..3);
        for row in &mut rows {
            row.drain(1..3);
        }
        prices = 0;
    } else {
        text = "Prices are in US dollars per million tokens.\n\n".into();
    }
    let mut widths: Vec<usize> = (0..head.len())
        .map(|at| {
            let cells = rows.iter().map(|row| row[at].chars().count());
            cells.chain([head[at].len()]).max().unwrap_or(0)
        })
        .collect();
    if let Some(columns) = columns {
        while widths.len() > prices + 1 && widths.iter().map(|w| w + 2).sum::<usize>() > columns + 2
        {
            widths.pop();
        }
        let others: usize = widths[1..].iter().map(|w| w + 2).sum();
        widths[0] = widths[0].min(columns.saturating_sub(others).max(head[0].len()));
    }
    let line = |cells: &[String]| {
        let mut line = cells[0].clone();
        let mut end = widths[0];
        if line.chars().count() > end && cells[1..widths.len()].iter().any(|c| !c.is_empty()) {
            line.push('\n');
        }
        for (cell, width) in cells.iter().zip(&widths).skip(1) {
            end += 2 + width;
            let last = line.rsplit('\n').next().unwrap_or_default();
            let gap = end.saturating_sub(last.chars().count() + cell.chars().count());
            line.extend(std::iter::repeat_n(' ', gap));
            line.push_str(cell);
        }
        line.trim_end().to_owned()
    };
    let head: Vec<String> = head.into_iter().map(str::to_owned).collect();
    text.push_str(&out("2", &line(&head)));
    text.push('\n');
    for row in &rows {
        text.push_str(&line(row));
        text.push('\n');
    }
    text
}

fn columns() -> Option<usize> {
    let stdout = std::io::stdout();
    if !stdout.is_terminal() {
        return None;
    }
    let size = stty(&["size"], stdout)?;
    let columns = size.split(' ').nth(1)?.parse().ok()?;
    (columns > 0).then_some(columns)
}

/// An amount in US dollars with at least `digits` significant digits and two decimals, so that
/// small amounts stay readable: `$0.0001`, `$2.50`, `$600.00`.
pub fn dollars(amount: f64, digits: u8) -> String {
    let size = amount.abs().log10().floor();
    let decimals = if size.is_finite() {
        f64::from(digits) - 1.0 - size
    } else {
        2.0
    };
    let mut text = format!("{amount:.*}", decimals.clamp(2.0, 12.0) as usize);
    let shortest = text.find('.').map_or(text.len(), |point| point + 3);
    while text.len() > shortest && text.ends_with('0') {
        text.pop();
    }
    format!("${text}")
}

/// Orders models by input price, then output price, with unknown prices last.
fn by_price(a: &Model, b: &Model) -> Ordering {
    let key = |model: &Model| match &model.price {
        Some(price) => (price.input, price.output),
        None => (f64::INFINITY, f64::INFINITY),
    };
    let ((a_input, a_output), (b_input, b_output)) = (key(a), key(b));
    a_input
        .total_cmp(&b_input)
        .then(a_output.total_cmp(&b_output))
        .then_with(|| natural(&a.id, &b.id))
}

fn find_provider(registry: &Registry, name: &str) -> Outcome<String> {
    if registry.get(name).is_some() {
        return Ok(name.to_owned());
    }
    let found = ranked(registry, name);
    for wanted in [EXACT, EXACT_WORD] {
        let mut exact = found.iter().filter(|(rank, ..)| *rank == wanted);
        match (exact.next(), exact.next()) {
            (Some((_, id, _)), None) => return Ok((*id).to_owned()),
            (Some(_), Some(_)) => break,
            _ => {}
        }
    }
    Err(unknown_provider(registry, name))
}

fn unknown_provider(registry: &Registry, id: &str) -> Failure {
    let mut near: Vec<&str> = search(registry, id).into_iter().map(|(id, _)| id).collect();
    if near.is_empty() {
        near = close_ids(registry, id);
    }
    near.truncate(5);
    let hint = if near.is_empty() {
        "See them all with: provider-soup providers".to_owned()
    } else {
        format!("Did you mean {}?", near.join(", "))
    };
    misused(format!(
        "There is no provider called {:?}. {hint}",
        clean(id)
    ))
}

async fn connect(
    home: &Home,
    id: Option<String>,
    set: &[String],
    no_check: bool,
    store: Option<Place>,
) -> Outcome {
    let registry = home.quiet_registry()?;
    let wanted = id.as_deref();
    let problem = registry
        .problems()
        .iter()
        .find(|problem| Some(problem.id.as_str()) == wanted);
    if let Some(problem) = problem {
        return Err(failed(format!(
            "This provider file cannot be used.\n{}",
            home.file_problem(problem)
        )));
    }
    home.warn(&registry);
    let credentials = home.credentials(&registry)?;
    let terminal = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let id = match id {
        Some(name) => find_provider(&registry, &name)?,
        None if terminal => pick(&registry, &credentials)?,
        None => {
            return Err(misused(
                "Name the provider to connect. See them all with: provider-soup providers",
            ));
        }
    };
    let app = App::new(registry, credentials.clone());
    let config = app
        .registry
        .get(&id)
        .ok_or_else(|| unknown_provider(&app.registry, &id))?;
    if let Auth::Login { .. } = config.auth {
        return Err(failed(format!(
            "Signing in to {} is not supported yet.",
            config.name
        )));
    }

    let given = parse_set(&id, config, set)?;
    if let Err(problem) = credentials.load(&id, config, KEYCHAIN_TIMEOUT).await {
        warn(&problem.message);
    }
    let mut variables = BTreeMap::new();
    let mut changed = Vec::new();
    for (name, variable) in &config.variables {
        let current = credentials.offered_variable(&id, name, config);
        let value = match given.get(name) {
            Some(value) => value.clone(),
            None if terminal => ask_variable(variable, current.as_deref())?,
            None => current.clone().ok_or_else(|| {
                misused(format!(
                    "{} needs a value: {}. Give it with --set {name}=VALUE",
                    config.name, variable.prompt
                ))
            })?,
        };
        let value = check_text(&value)
            .ok_or_else(|| failed(format!("{name} must be one word without spaces.")))?;
        if current.as_deref() != Some(value) {
            changed.push(name.clone());
        }
        variables.insert(name.clone(), value.to_owned());
    }

    let address = upstream::base_url("", &candidate(config, None, &variables), &credentials)
        .map_err(|why| failed(format!("{} Nothing was saved.", why.message)))?;
    if app.registry.is_custom(&id) {
        introduce(home, &id, config, &address);
    }
    if config.kind == Kind::Local {
        warn_shared_address(&app, &id, config, &address);
    }

    let mut asked_before = false;
    let (key, new_key, verdict) = loop {
        let (key, new_key) = match read_key(&id, config, &credentials, terminal, asked_before) {
            Err(failure) if terminal && failure.code == 2 => {
                say(&failure.message);
                asked_before = true;
                continue;
            }
            Err(failure) if failure.code == 2 => return Err(failed(failure.message)),
            other => other?,
        };
        if !new_key && let Some(name) = key_env(config, key.as_deref()) {
            say(&format!("Using the key in {name}."));
        }
        if no_check {
            break (key, new_key, Check::Skipped);
        }
        if terminal {
            say("Checking...");
        }
        let verdict = check(&app, config, key.as_deref(), &variables).await;
        let failure = match &verdict {
            Check::Refused(status) => refused(&id, config, key.is_some(), *status),
            Check::Unusable(why) => return Err(failed(format!("{why} Nothing was saved."))),
            _ => break (key, new_key, verdict),
        };
        if !terminal || !matches!(config.auth, Auth::ApiKey { .. }) {
            return Err(failure);
        }
        say(&failure.message);
        asked_before = true;
    };

    let moves = store.is_some() && key.is_some() && key_env(config, key.as_deref()).is_none();
    let new_key = key.filter(|_| new_key || moves);
    let secret = new_key.is_some() || changed.iter().any(|name| upstream::is_secret(name));
    let credentials = if secret {
        place_for_key(credentials, store)?
    } else {
        credentials
    };
    let not_saved = |why: Error| match why.code.as_str() {
        "keychain" => failed(format!(
            "{} Unlock it and try again, or {IN_A_FILE}",
            why.message
        )),
        _ => why.into(),
    };
    if let Some(key) = &new_key {
        credentials.set_key(&id, key).map_err(not_saved)?;
    }
    for name in changed {
        let value = &variables[&name];
        credentials
            .set_variable(&id, &name, value)
            .map_err(not_saved)?;
    }
    if !credentials.is_connected(&id, config) {
        credentials.connect(&id)?;
    }
    let name = &config.name;
    let mut text = match &verdict {
        Check::Works(Some(count)) => format!("{name} is connected, with {}.\n", counted(*count)),
        Check::Works(None) => format!("{name} is connected.\n"),
        Check::Unsure(why) => format!("{name} is saved but not checked: {why}\n"),
        _ => format!("{name} is saved.\n"),
    };
    if let Some(name) = key_env(config, credentials.key(&id, config).as_deref()) {
        text.push_str(&format!("Its key is read from {name} and is not saved.\n"));
    } else if let Some(place) = credentials.place(&id, config) {
        let file = format!(
            "in {}, which only you can read",
            credentials.path().display()
        );
        text.push_str(&match place {
            Place::Keychain => "Its key is in the keychain.\n".to_owned(),
            Place::File if secret && store.is_none() && key_store()?.is_none() => {
                format!("No keychain can be found, so its key is {file}.\n")
            }
            Place::File => format!("Its key is {file}.\n"),
        });
    }
    let has_models = matches!(verdict, Check::Works(Some(1..)));
    let server = servers(home).await.into_iter().find(|s| s.answers);
    let report = match &server {
        Some(server) => Report::from_server(server).await,
        None => None,
    };
    match server {
        Some(_) if has_models && report.is_some_and(|report| !report.models.contains_key(&id)) => {
            text.push_str(
                "\nRestart provider-soup to use it:\n\n  provider-soup stop\n  provider-soup start\n",
            );
        }
        Some(server) => {
            let place = server.url.map_or_else(String::new, |url| format!(" at {url}"));
            text.push_str(&format!(
                "\nUse it{place} with models named {id}/MODEL. List them with:\n\n  provider-soup models\n"
            ));
        }
        None => text.push_str("\nNow start provider-soup and see the models:\n\n  provider-soup start\n  provider-soup models\n"),
    }
    print(&text)
}

fn introduce(home: &Home, id: &str, config: &ProviderConfig, address: &reqwest::Url) {
    let file = home.dir.join("providers").join(id).join("provider.toml");
    let replaces = if Registry::is_builtin(id) {
        format!(" It replaces the built-in provider {id}.")
    } else {
        String::new()
    };
    let sends = match config.auth {
        Auth::None => "Your requests go to",
        _ => "Your key and requests go to",
    };
    say(&format!(
        "{} comes from {}.{replaces}\n{sends} {address}",
        clean(&config.name),
        clean(&file.display().to_string())
    ));
}

fn place(address: &reqwest::Url) -> (String, Option<u16>) {
    let host = match address.host_str().unwrap_or_default() {
        "localhost" | "[::1]" => "127.0.0.1",
        host => host,
    };
    (host.to_owned(), address.port_or_known_default())
}

fn warn_shared_address(app: &App, id: &str, config: &ProviderConfig, address: &reqwest::Url) {
    let shared = app.registry.iter().find(|(other, other_config)| {
        *other != id
            && app.credentials.is_connected(other, other_config)
            && upstream::base_url(other, other_config, &app.credentials)
                .is_ok_and(|used| place(&used) == place(address))
    });
    if let Some((other, other_config)) = shared {
        warn(&format!(
            "{} ({other}) already uses this address, so {} may be the same server.",
            clean(&other_config.name),
            clean(&config.name)
        ));
    }
}

fn refused(id: &str, config: &ProviderConfig, had_key: bool, status: u16) -> Failure {
    if !had_key {
        return failed(format!(
            "{} needs a key (status {status}). Nothing was saved.",
            config.name
        ));
    }
    if status == 401 {
        return failed(format!(
            "{} did not accept this key (status 401). Nothing was saved.",
            config.name
        ));
    }
    failed(format!(
        "{} refused to list its models with this key (status {status}). Nothing was saved.\n\
         If the key is right but not allowed to list models, save it with: provider-soup connect {id} --no-check",
        config.name
    ))
}

fn parse_set(
    id: &str,
    config: &ProviderConfig,
    set: &[String],
) -> Outcome<BTreeMap<String, String>> {
    let mut given = BTreeMap::new();
    for item in set {
        let (name, value) = item
            .split_once('=')
            .ok_or_else(|| misused("--set takes NAME=VALUE."))?;
        if !config.variables.contains_key(name) {
            let names: Vec<&str> = config.variables.keys().map(String::as_str).collect();
            return Err(misused(if names.is_empty() {
                format!("{id} has nothing to set.")
            } else {
                format!("{id} takes --set with: {}", names.join(", "))
            }));
        }
        given.insert(name.to_owned(), value.to_owned());
    }
    Ok(given)
}

fn check_text(value: &str) -> Option<&str> {
    let mut value = value.trim();
    if value.starts_with("http://") || value.starts_with("https://") {
        value = value.trim_end_matches('/');
    }
    let good = !value.is_empty() && value.chars().all(|c| !c.is_whitespace() && !c.is_control());
    good.then_some(value)
}

fn ask_variable(variable: &Variable, current: Option<&str>) -> Outcome<String> {
    loop {
        let mut err = std::io::stderr();
        let shown = current
            .map(|c| format!(" [{}]", clean(c)))
            .unwrap_or_default();
        let _ = write!(err, "{}{shown}: ", variable.prompt);
        let _ = err.flush();
        let mut line = String::new();
        let read = std::io::stdin()
            .read_line(&mut line)
            .map_err(|e| failed(format!("Could not read the answer: {e}")))?;
        if read == 0 {
            say("");
            return Err(cancelled());
        }
        match (line.trim(), current) {
            ("", Some(current)) => return Ok(current.to_owned()),
            ("", None) => {}
            (value, _) => return Ok(value.to_owned()),
        }
    }
}

fn read_key(
    id: &str,
    config: &ProviderConfig,
    credentials: &Credentials,
    terminal: bool,
    asked_before: bool,
) -> Outcome<(Option<String>, bool)> {
    let Auth::ApiKey {
        key_url, optional, ..
    } = &config.auth
    else {
        return Ok((None, false));
    };
    let current = credentials.offered_key(id, config);
    let where_to = match key_url {
        Some(url) => format!("Create a key at {}", clean(url)),
        None => format!("Read about its keys at {}", clean(&config.docs)),
    };
    let typed = if terminal {
        if !asked_before {
            say(&where_to);
        }
        let empty = match (&current, key_env(config, current.as_deref()), optional) {
            (Some(_), Some(name), _) => format!(", Enter to use {name}"),
            (Some(_), None, _) => ", Enter to keep the current one".into(),
            (None, _, true) => ", Enter for none".into(),
            (None, _, false) => String::new(),
        };
        let name = clean(&config.name);
        ask_hidden(&format!("{name} key (hidden{empty}, Esc to cancel): "))?
    } else {
        let mut text = String::new();
        std::io::stdin()
            .take(MAX_KEY_BYTES)
            .read_to_string(&mut text)
            .map_err(|e| failed(format!("Could not read the key: {e}")))?;
        text
    };
    let typed = typed.trim();
    if typed.is_empty() {
        return if current.is_some() || *optional {
            Ok((current, false))
        } else {
            Err(misused(if terminal {
                "No key was given.".into()
            } else {
                format!("No key was given. {where_to}")
            }))
        };
    }
    if !typed.chars().all(|c| c.is_ascii_graphic()) {
        return Err(misused(
            "That does not look like one key: it has spaces or unusual characters.",
        ));
    }
    Ok((Some(typed.to_owned()), true))
}

enum Check {
    Works(Option<usize>),
    Refused(u16),
    Unusable(String),
    Unsure(String),
    Skipped,
}

fn candidate(
    config: &ProviderConfig,
    key: Option<&str>,
    variables: &BTreeMap<String, String>,
) -> ProviderConfig {
    let mut candidate = config.clone();
    for (name, variable) in &mut candidate.variables {
        variable.env.clear();
        variable.default = variables.get(name).cloned();
    }
    if let (Auth::ApiKey { header, prefix, .. }, Some(key)) = (&config.auth, key) {
        candidate
            .headers
            .insert(header.clone(), format!("{prefix}{{{UNSAVED_KEY}}}"));
        candidate.variables.insert(
            UNSAVED_KEY.into(),
            Variable {
                default: Some(key.into()),
                ..Variable::default()
            },
        );
    }
    candidate.auth = Auth::None;
    candidate
}

async fn check(
    app: &App,
    config: &ProviderConfig,
    key: Option<&str>,
    variables: &BTreeMap<String, String>,
) -> Check {
    let Some(list_path) = &config.models.list_path else {
        return Check::Unsure(format!("{} has no request to check it with.", config.name));
    };
    let candidate = candidate(config, key, variables);
    match upstream::get_json(app, "", &candidate, list_path, CHECK_TIMEOUT).await {
        Ok(body) => Check::Works(
            ["data", "models"]
                .iter()
                .find_map(|field| body.get(field))
                .unwrap_or(&body)
                .as_array()
                .map(Vec::len),
        ),
        Err(error) if error.code == "provider_refused" => match error.status {
            400 | 401 | 403 => Check::Refused(error.status),
            _ => Check::Unsure(error.message),
        },
        Err(error) if error.status < 500 => Check::Unusable(error.message),
        Err(error) if config.kind == Kind::Local => Check::Unsure(format!(
            "{} Start {} before using it.",
            error.message, config.name
        )),
        Err(error) => Check::Unsure(error.message),
    }
}

fn disconnect(home: &Home, name: &str) -> Outcome {
    let registry = home.registry()?;
    let credentials = home.credentials(&registry)?;
    let found = find_provider(&registry, name).ok();
    let id = found.as_deref().unwrap_or(name);
    let config = registry.get(id);
    let removed = credentials.remove(id)?;
    let Some(config) = config else {
        return if removed {
            print(&format!("{} is disconnected.\n", clean(id)))
        } else {
            Err(unknown_provider(&registry, id))
        };
    };
    let key = credentials.key(id, config);
    if credentials.is_connected(id, config)
        && let Some(name) = key_env(config, key.as_deref())
    {
        return Err(failed(format!(
            "{} is still connected through {name} in the environment. Unset it to disconnect.",
            config.name
        )));
    }
    print(&if removed {
        format!("{} is disconnected.\n", config.name)
    } else {
        format!("{} was not connected.\n", config.name)
    })
}

#[derive(Serialize, Deserialize)]
struct State {
    pid: u32,
    socket: PathBuf,
}

#[derive(Deserialize)]
struct OlderState {
    pid: u32,
    port: u16,
}

struct StateLock {
    file: File,
}

impl StateLock {
    async fn take(home: &Home, state: &State) -> Outcome<Option<Self>> {
        home.create()?;
        let path = home.state_path();
        let fail = |e: std::io::Error| failed(format!("Could not write {}: {e}", path.display()));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .map_err(fail)?;
        for _ in 0..10 {
            match file.try_lock() {
                Ok(()) => {
                    let text = serde_json::to_string(state).map_err(|e| failed(e.to_string()))?;
                    file.set_len(0).map_err(fail)?;
                    file.write_all(text.as_bytes()).map_err(fail)?;
                    return Ok(Some(Self { file }));
                }
                Err(TryLockError::WouldBlock) if held::<State>(&path).is_some() => return Ok(None),
                Err(TryLockError::WouldBlock) => tokio::time::sleep(POLL).await,
                Err(TryLockError::Error(e)) => return Err(fail(e)),
            }
        }
        Ok(None)
    }
}

impl Drop for StateLock {
    fn drop(&mut self) {
        let _ = self.file.set_len(0);
    }
}

fn held<T: DeserializeOwned>(path: &Path) -> Option<T> {
    let mut file = File::open(path).ok()?;
    match file.try_lock_shared() {
        Err(TryLockError::WouldBlock) => {}
        _ => return None,
    }
    let mut text = String::new();
    file.read_to_string(&mut text).ok()?;
    serde_json::from_str(&text).ok()
}

fn older_records(home: &Home) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(&home.dir).into_iter().flatten().flatten();
    let is_record = |name: &str| {
        name.strip_prefix("server-")
            .and_then(|rest| rest.strip_suffix(".json"))
            .is_some_and(|port| port.parse::<u16>().is_ok())
    };
    let mut records: Vec<PathBuf> = entries
        .filter(|entry| entry.file_name().to_str().is_some_and(is_record))
        .map(|entry| entry.path())
        .collect();
    records.sort();
    records
}

fn remove_older_records(home: &Home) {
    for path in older_records(home) {
        if File::open(&path).is_ok_and(|file| file.try_lock().is_ok()) {
            let _ = std::fs::remove_file(path);
        }
    }
}

enum Reach {
    Socket(PathBuf),
    Port(u16),
}

struct Server {
    pid: u32,
    record: PathBuf,
    reach: Reach,
    url: Option<String>,
    answers: bool,
}

impl Server {
    fn new(pid: u32, record: PathBuf, reach: Reach) -> Self {
        let url = match reach {
            Reach::Port(port) => Some(format!("http://127.0.0.1:{port}/v1")),
            Reach::Socket(_) => None,
        };
        Self {
            pid,
            record,
            reach,
            url,
            answers: false,
        }
    }

    fn is_older(&self) -> bool {
        matches!(self.reach, Reach::Port(_))
    }

    fn port(&self) -> Option<u16> {
        let (_, port) = self.url.as_deref()?.strip_suffix("/v1")?.rsplit_once(':')?;
        port.parse().ok()
    }

    fn is_recorded(&self) -> bool {
        if self.is_older() {
            held(&self.record).is_some_and(|state: OlderState| state.pid == self.pid)
        } else {
            held(&self.record).is_some_and(|state: State| state.pid == self.pid)
        }
    }

    async fn send(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
        wait: Duration,
    ) -> reqwest::Result<reqwest::Response> {
        let client = reqwest::Client::builder().no_proxy().timeout(wait);
        let (client, origin) = match &self.reach {
            Reach::Socket(path) => (
                client.unix_socket(path.as_path()),
                "http://localhost".to_owned(),
            ),
            Reach::Port(port) => (client, format!("http://127.0.0.1:{port}")),
        };
        let mut request = client.build()?.request(method, format!("{origin}{path}"));
        if let Some(body) = body {
            request = request.json(&body);
        }
        request.send().await
    }

    async fn ask(&self, path: &str, wait: Duration) -> Option<Value> {
        let response = self.send(Method::GET, path, None, wait).await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.json().await.ok()
    }

    async fn change_web(&self, method: Method, body: Option<Value>) -> Outcome<Value> {
        let fail = |e: reqwest::Error| failed(format!("The server did not answer: {e}"));
        let sent = self.send(method, WEB, body, CHECK_TIMEOUT).await;
        let answer: Value = sent.map_err(fail)?.json().await.map_err(fail)?;
        match answer["error"]["message"].as_str() {
            Some(message) => Err(failed(clean_lines(message))),
            None => Ok(answer),
        }
    }

    async fn look(mut self) -> Self {
        self.answers = self
            .ask("/health", ANSWER_TIMEOUT)
            .await
            .is_some_and(|health| {
                health["name"] == "provider-soup" && health["pid"].as_u64() == Some(self.pid.into())
            });
        if self.answers && !self.is_older() {
            let web = self.ask(WEB, ANSWER_TIMEOUT).await;
            self.url = web.and_then(|web| Some(web["url"].as_str()?.to_owned()));
        }
        self
    }
}

async fn servers(home: &Home) -> Vec<Server> {
    let record = home.state_path();
    let current = held(&record)
        .map(|state: State| Server::new(state.pid, record, Reach::Socket(state.socket)));
    let older = older_records(home).into_iter().filter_map(|record| {
        let state: OlderState = held(&record)?;
        Some(Server::new(state.pid, record, Reach::Port(state.port)))
    });
    join_all(current.into_iter().chain(older).map(Server::look)).await
}

fn running_at(url: Option<&str>) -> String {
    match url {
        Some(url) => format!("provider-soup is running at {url}"),
        None => "provider-soup is running without a web address.".into(),
    }
}

async fn serve(home: &Home, web: Web, background: bool) -> Outcome {
    let mut app = home.app()?;
    app.settings()?;
    app.limits.idle = background.then_some(IDLE);
    if let Some(older) = servers(home).await.into_iter().find(Server::is_older) {
        return Err(failed(format!(
            "An older version of provider-soup is running at {}. Replace it with: provider-soup start",
            older.url.unwrap_or_default()
        )));
    }
    let state = State {
        pid: std::process::id(),
        socket: home.socket()?,
    };
    let watch = |kind| signal(kind).map_err(|e| failed(format!("Could not watch signals: {e}")));
    let mut interrupt = watch(SignalKind::interrupt())?;
    let mut terminate = watch(SignalKind::terminate())?;
    let mut hangup = watch(SignalKind::hangup())?;
    let Some(lock) = StateLock::take(home, &state).await? else {
        let other = servers(home).await.into_iter().next();
        let place = other
            .and_then(|other| other.url)
            .map_or_else(String::new, |url| format!(" at {url}"));
        return Err(failed(format!(
            "provider-soup is already running{place}. Stop it with: provider-soup stop"
        )));
    };
    remove_older_records(home);
    let wanted = web.wanted();
    let web = wanted
        .map(|port| server::listen(port).map_err(|e| failed(server::port_problem(port, &e))))
        .transpose()?;
    let address = web.as_ref().and_then(|web| web.local_addr().ok());
    let url = address.map(|address| format!("http://{address}/v1"));
    let socket = Socket::bind(&state.socket).await.map_err(|e| {
        let socket = state.socket.display();
        failed(format!("Could not open the socket {socket}: {e}"))
    })?;
    print(&format!("{}\n", running_at(url.as_deref())))?;
    if !background && std::io::stderr().is_terminal() {
        say("Press Ctrl-C to stop.");
    }
    let shutdown = async move {
        loop {
            tokio::select! {
                _ = interrupt.recv() => break,
                _ = terminate.recv() => break,
                _ = hangup.recv() => if !background { break },
            }
        }
        tokio::spawn(async move {
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = terminate.recv() => {}
            }
            std::process::exit(1);
        });
    };
    let credentials = app.credentials.clone();
    std::thread::spawn(move || match credentials.move_to_keychain() {
        Ok(0) => {}
        Ok(1) => say("Moved 1 key from the file to the keychain."),
        Ok(moved) => say(&format!(
            "Moved {moved} keys from the file to the keychain."
        )),
        Err(problem) => warn(&problem.message),
    });
    let on = Listening {
        socket: Some(socket),
        web,
    };
    let result = server::serve(on, app, shutdown).await;
    drop(lock);
    result.map_err(|e| failed(format!("The server stopped: {e}")))
}

async fn use_running(server: &Server, web: Web) -> Outcome {
    let already = |url: Option<&str>| {
        let place = url.map_or_else(|| ".".into(), |url| format!(" at {url}"));
        format!("provider-soup is already running{place}")
    };
    let Some(port) = web.wanted() else {
        return print(&format!("{}\n", already(server.url.as_deref())));
    };
    let answer = server
        .change_web(Method::PUT, Some(json!({"port": port})))
        .await?;
    let url = answer["url"].as_str().unwrap_or_default();
    if answer["opened"] == true {
        return print(&format!("{}\n", running_at(Some(url))));
    }
    match web.port {
        Some(port) if port != 0 && !url.ends_with(&format!(":{port}/v1")) => Err(failed(format!(
            "{}. To use another port, first run: provider-soup close",
            already(Some(url))
        ))),
        _ => print(&format!("{}\n", already(Some(url)))),
    }
}

async fn settled(home: &Home) -> Outcome<Vec<Server>> {
    let deadline = Instant::now() + STOP_TIMEOUT;
    loop {
        let servers = servers(home).await;
        let Some(silent) = servers.iter().find(|server| !server.answers) else {
            return Ok(servers);
        };
        if Instant::now() > deadline {
            return Err(failed(format!(
                "Process {} runs provider-soup but does not answer. Try again, or see {}",
                silent.pid,
                home.log_path().display()
            )));
        }
        tokio::time::sleep(POLL).await;
    }
}

async fn start(home: &Home, mut web: Web) -> Outcome {
    home.app()?.settings()?;
    let _one_at_a_time = home.lock_start()?;
    let (older, current): (Vec<_>, Vec<_>) =
        settled(home).await?.into_iter().partition(Server::is_older);
    if let Some(current) = current.first() {
        return use_running(current, web).await;
    }
    if let Some(Reach::Port(port)) = older.first().map(|older| &older.reach) {
        say("Replacing the older version of provider-soup that is running.");
        web = Web {
            port: web.port.or(Some(*port)),
            no_web: false,
        };
        stop_all(&older).await?;
    }
    let started = |server: &Server| {
        let running = running_at(server.url.as_deref());
        print(&format!("{running}\nStop it with: provider-soup stop\n"))
    };
    let (log, from) = home.open_log()?;
    let service = home.service().filter(Service::is_on);
    if let Some(service) = service.filter(|service| service.check().is_ok()) {
        service.start().map_err(failed)?;
        let server = wait_for_service(home, from).await?;
        let other_web = web.port.is_some() || server.url.is_none();
        return if web.wanted().is_some() && other_web {
            use_running(&server, web).await
        } else {
            started(&server)
        };
    }
    let log_path = home.log_path();
    let program = std::env::current_exe()
        .map_err(|e| failed(format!("Could not find this program's own file: {e}")))?;
    let mut child = std::process::Command::new(program)
        .arg("serve")
        .arg("--background")
        .args(web.args())
        .env("PROVIDER_SOUP_HOME", &home.dir)
        .current_dir(&home.dir)
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| home.unwritable_log(&e))?)
        .stderr(log)
        .process_group(0)
        .spawn()
        .map_err(|e| failed(format!("Could not start: {e}")))?;
    let Some(server) = wait_until_ready(home, &mut child).await? else {
        let why = last_words(&log_path, from);
        let mut servers = settled(home).await?.into_iter();
        return match servers.find(|server| !server.is_older()) {
            Some(server) => use_running(&server, web).await,
            None => Err(failed(why)),
        };
    };
    started(&server)
}

async fn stop_all(servers: &[Server]) -> Outcome {
    for server in servers {
        ask_to_stop(server.pid)?;
    }
    match still_running(servers).await.first() {
        Some(server) => Err(failed(format!(
            "Process {} is still stopping. Try again.",
            server.pid
        ))),
        None => Ok(()),
    }
}

async fn wait_for_service(home: &Home, from: u64) -> Outcome<Server> {
    let deadline = Instant::now() + START_TIMEOUT;
    let log = home.log_path();
    while Instant::now() < deadline {
        let mut servers = servers(home).await.into_iter();
        if let Some(server) = servers.find(|server| server.answers && !server.is_older()) {
            return Ok(server);
        }
        if written_since(&log, from).contains("error: ") {
            return Err(failed(last_words(&log, from)));
        }
        tokio::time::sleep(POLL).await;
    }
    Err(failed(format!(
        "It did not answer within {} seconds. See {}",
        START_TIMEOUT.as_secs(),
        log.display()
    )))
}

fn own_program() -> Outcome<PathBuf> {
    let running = std::env::current_exe()
        .map_err(|e| failed(format!("Could not find this program's own file: {e}")))?;
    let real = running.canonicalize().ok();
    let name = std::env::args_os().next().map(PathBuf::from);
    let named = name.into_iter().flat_map(|name| {
        if name.components().count() > 1 {
            vec![name]
        } else {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let folders = std::env::split_paths(&path);
            folders.map(|folder| folder.join(&name)).collect()
        }
    });
    let mut same = named
        .filter(|file| real.is_some() && file.canonicalize().ok() == real)
        .filter_map(|file| std::path::absolute(file).ok());
    Ok(same.next().unwrap_or(running))
}

fn service_left_alone(service: &Service) -> Failure {
    let file = service.file().display();
    failed(match service.found() {
        Found::OtherFolder => format!(
            "The service in {file} is for another settings folder. First run provider-soup disable with the PROVIDER_SOUP_HOME of that folder. Nothing was changed."
        ),
        _ => format!(
            "provider-soup did not write {file}, so it was left alone. Nothing was changed."
        ),
    })
}

async fn enable(home: &Home, web: Web) -> Outcome {
    let app = home.app()?;
    app.settings()?;
    let unchanged = |why: String| failed(format!("{why} Nothing was changed."));
    let service = home.service().ok_or_else(|| {
        unchanged("Starting at login works only on Linux with systemd and on macOS.".into())
    })?;
    service.check().map_err(|why| {
        failed(format!(
            "{why}\nNothing was changed. To run it now, use: provider-soup start"
        ))
    })?;
    let previous = match service.found() {
        Found::Nothing => None,
        Found::Ours(text) => Some(text),
        _ => return Err(service_left_alone(&service)),
    };
    let mut env = Vec::new();
    if let Some(place) = key_store()? {
        let place = json!(place).as_str().unwrap_or_default().to_owned();
        env.push((KEY_STORE.to_owned(), place));
    }

    let _one_at_a_time = home.lock_start()?;
    let (_, from) = home.open_log()?;
    let servers = settled(home).await?;
    let lasting = Web {
        port: match web.wanted() {
            Some(_) => web.port.or_else(|| servers.iter().find_map(Server::port)),
            None => None,
        },
        ..web
    };
    let job = Job {
        program: own_program()?,
        args: std::iter::once("serve".to_owned())
            .chain(lasting.args())
            .collect(),
        env,
        log: home.log_path(),
    };
    let text = service.text(&job).map_err(unchanged)?;
    let own = service.pid();
    let current = servers.iter().find(|server| own == Some(server.pid));
    let same = previous.as_ref() == Some(&text) && service.is_on();
    if let Some(current) = current.filter(|_| same) {
        use_running(current, web).await?;
    } else {
        let others = servers.into_iter().filter(|server| own != Some(server.pid));
        let others: Vec<Server> = others.collect();
        let server = match hand_over(home, &service, &text, &others, from).await {
            Ok(server) => server,
            Err(failure) => {
                let undone = match &previous {
                    Some(text) => {
                        let (_, from) = home.open_log()?;
                        hand_over(home, &service, text, &[], from).await.map(drop)
                    }
                    None => service.remove().map_err(failed),
                };
                let mut end = match (undone, previous) {
                    (Err(why), _) => format!("Undoing the change failed too: {}", why.message),
                    (Ok(()), Some(_)) => "The service runs with its earlier settings again.".into(),
                    (Ok(()), None) => "It was not set to start at login.".into(),
                };
                if others.iter().any(|server| !server.is_recorded()) {
                    end.push_str("\nThe provider-soup that was running is stopped. Start it with: provider-soup start");
                }
                return Err(failed(format!("{}\n{end}", failure.message)));
            }
        };
        print(&format!("{}\n", running_at(server.url.as_deref())))?;
    }
    let mut text =
        "It starts when you log in. Turn that off with: provider-soup disable\n".to_owned();
    if service.manager() == Manager::Systemd {
        text.push_str("It stops when you log out. To run it from startup and after you log out, use: loginctl enable-linger\n");
    }
    print(&text)?;
    for (id, config) in app.registry.iter() {
        for name in app.credentials.borrowed(id, config) {
            if !service.sees(&name) {
                warn(&format!(
                    "The service cannot see {name}, which is set in this terminal for {}. Save the value by typing it in: provider-soup connect {id}",
                    clean(&config.name)
                ));
            }
        }
    }
    Ok(())
}

async fn hand_over(
    home: &Home,
    service: &Service,
    text: &str,
    others: &[Server],
    from: u64,
) -> Outcome<Server> {
    service.install(text).map_err(failed)?;
    stop_all(others).await?;
    service.restart().map_err(failed)?;
    wait_for_service(home, from).await
}

async fn disable(home: &Home) -> Outcome {
    let service = match home.service() {
        Some(service) if service.found() != Found::Nothing => service,
        _ => return print("provider-soup does not start at login.\n"),
    };
    if !matches!(service.found(), Found::Ours(_)) {
        return Err(service_left_alone(&service));
    }
    service
        .check()
        .map_err(|why| failed(format!("{why} Nothing was changed.")))?;
    let _one_at_a_time = home.lock_start()?;
    let own = service.pid();
    service.remove().map_err(failed)?;
    let (own, others): (Vec<_>, Vec<_>) = servers(home)
        .await
        .into_iter()
        .partition(|server| own == Some(server.pid));
    if let Some(server) = still_running(&own).await.first() {
        let pid = server.pid;
        return Err(failed(format!(
            "provider-soup no longer starts at login, but process {pid} is still stopping."
        )));
    }
    print(if others.is_empty() {
        "provider-soup is stopped and no longer starts at login.\n"
    } else {
        "provider-soup no longer starts at login. The one you started yourself keeps running. Stop it with: provider-soup stop\n"
    })
}

async fn wait_until_ready(home: &Home, child: &mut Child) -> Outcome<Option<Server>> {
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        let exited = child
            .try_wait()
            .map_err(|e| failed(format!("Could not watch the new process: {e}")))?
            .is_some();
        if exited {
            return Ok(None);
        }
        let mut servers = servers(home).await.into_iter();
        let ours = servers.find(|server| server.pid == child.id() && server.answers);
        if ours.is_some() {
            return Ok(ours);
        }
        tokio::time::sleep(POLL).await;
    }
    let _ = child.kill();
    let _ = child.wait();
    Err(failed(format!(
        "It did not answer within {} seconds and was stopped. See {}",
        START_TIMEOUT.as_secs(),
        home.log_path().display()
    )))
}

fn written_since(log: &Path, from: u64) -> String {
    let mut text = Vec::new();
    if let Ok(mut file) = File::open(log) {
        let _ = file.seek(std::io::SeekFrom::Start(from));
        let _ = file.read_to_end(&mut text);
    }
    String::from_utf8_lossy(&text).into_owned()
}

fn last_words(log: &Path, from: u64) -> String {
    let text = written_since(log, from);
    let text = text.rsplit("error: ").next().unwrap_or_default().trim();
    if text.is_empty() {
        format!("It stopped right after starting. See {}", log.display())
    } else {
        text.to_owned()
    }
}

const AT_LOGIN: &str =
    "It starts again when you log in. Turn that off with: provider-soup disable\n";

async fn stop(home: &Home) -> Outcome {
    let service = home.service().filter(Service::is_on);
    let own = service.as_ref().and_then(Service::pid);
    let is_own = |server: &Server| own == Some(server.pid);
    let (confirmed, silent): (Vec<_>, Vec<_>) = servers(home)
        .await
        .into_iter()
        .partition(|server| server.answers || is_own(server));
    let after = service.as_ref().map_or("", |_| AT_LOGIN);
    if let Some(service) = &service
        && let Err(why) = service.stop()
        && own.is_some()
    {
        return Err(failed(why));
    }
    if confirmed.is_empty() && silent.is_empty() {
        return print(&format!("provider-soup is not running.\n{after}"));
    }
    for server in confirmed.iter().filter(|server| !is_own(server)) {
        ask_to_stop(server.pid)?;
    }
    let still = still_running(&confirmed).await;
    if still.len() < confirmed.len() {
        print(&format!("provider-soup is stopped.\n{after}"))?;
    }
    let left_alone = silent.iter().map(|server| {
        format!(
            "Nothing confirmed that process {} is provider-soup, so it was left alone.",
            server.pid
        )
    });
    let stopping = still
        .iter()
        .map(|server| format!("Process {} is still stopping.", server.pid));
    let problems: Vec<String> = left_alone.chain(stopping).collect();
    if problems.is_empty() {
        Ok(())
    } else {
        Err(failed(problems.join("\n")))
    }
}

async fn still_running(servers: &[Server]) -> Vec<&Server> {
    let deadline = Instant::now() + STOP_TIMEOUT;
    loop {
        let still: Vec<_> = servers.iter().filter(|s| s.is_recorded()).collect();
        if still.is_empty() || Instant::now() > deadline {
            return still;
        }
        tokio::time::sleep(POLL).await;
    }
}

async fn close(home: &Home) -> Outcome {
    let servers = servers(home).await;
    let Some(server) = servers.iter().find(|server| server.answers) else {
        return print("provider-soup is not running.\n");
    };
    if server.is_older() {
        return Err(failed(
            "An older version is running, which needs its web address. Replace it with: provider-soup start",
        ));
    }
    let answer = server.change_web(Method::DELETE, None).await?;
    print(if answer["closed"] == true {
        "The web address is closed. provider-soup keeps running.\n"
    } else {
        "No web address is open.\n"
    })?;
    let service = home.service().filter(Service::is_on);
    match service.map(|service| service.found()) {
        Some(Found::Ours(text)) if !text.contains("--no-web") => print(
            "It opens again when you log in. To keep it closed, use: provider-soup enable --no-web\n",
        ),
        _ => Ok(()),
    }
}

fn ask_to_stop(pid: u32) -> Outcome {
    let sent = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if sent {
        Ok(())
    } else {
        Err(failed(format!("Could not stop process {pid}.")))
    }
}

async fn status(home: &Home, json: bool) -> Outcome {
    let app = home.app()?;
    let credentials = &app.credentials;
    let servers = servers(home).await;
    let answering = servers.iter().find(|server| server.answers);
    let from_server = match answering {
        Some(server) => Report::from_server(server).await,
        None => None,
    };
    let report = match from_server {
        Some(report) => report,
        None => Report::from_providers(&app).await,
    };
    let settings = settings_problem(&app).map(|problem| clean_lines(&problem.message));
    let at_login = home.service().is_some_and(|service| service.is_on());
    if json {
        let providers: Vec<Value> = app
            .registry
            .iter()
            .map(|(id, config)| {
                let key = credentials.key(id, config);
                json!({
                    "id": id,
                    "name": config.name,
                    "connected": credentials.is_connected(id, config),
                    "custom": app.registry.is_custom(id),
                    "models": report.models.get(id).copied().unwrap_or(0),
                    "key_from": key_env(config, key.as_deref()),
                    "key_in": credentials.place(id, config),
                    "problem": report.problem(&app, id, config),
                })
            })
            .collect();
        let problems: Vec<String> = settings
            .into_iter()
            .chain(home.file_problems(&app.registry))
            .collect();
        let socket = match answering.map(|server| &server.reach) {
            Some(Reach::Socket(path)) => path.clone(),
            _ => home.socket()?,
        };
        return print_json(&json!({
            "running": answering.is_some(),
            "at_login": at_login,
            "outdated": answering.is_some_and(Server::is_older),
            "socket": socket,
            "url": answering.and_then(|server| server.url.as_deref()),
            "version": env!("CARGO_PKG_VERSION"),
            "providers": providers,
            "problems": problems,
        }));
    }
    let mut text = String::new();
    for server in &servers {
        let running = out("32", "Running");
        text.push_str(&match (&server.reach, &server.url) {
            _ if !server.answers => format!(
                "Process {} is recorded but not answering. See {}\n",
                server.pid,
                home.log_path().display()
            ),
            (Reach::Port(_), url) => format!(
                "{running} at {}\nThis is an older version. Replace it with: provider-soup start\n",
                url.as_deref().unwrap_or_default()
            ),
            (Reach::Socket(socket), Some(url)) => {
                format!("{running} at {url}\nSocket: {}\n", socket.display())
            }
            (Reach::Socket(socket), None) => format!(
                "{running} without a web address. Open one with: provider-soup start\nSocket: {}\n",
                socket.display()
            ),
        });
    }
    if servers.is_empty() {
        text.push_str("Not running. Start it with: provider-soup start\n");
    }
    if at_login {
        text.push_str("Starts when you log in. Turn that off with: provider-soup disable\n");
    }
    if let Some(problem) = settings {
        text.push_str(&format!("{} {problem}\n", out("31", "Problem:")));
    }
    let mut lines = String::new();
    for (id, config) in app.registry.iter() {
        let problem = report.problem(&app, id, config);
        if problem.is_none() && !credentials.is_connected(id, config) {
            continue;
        }
        let mut facts = Vec::new();
        if app.registry.is_custom(id) {
            facts.push("custom".to_owned());
        }
        if let Some(count) = report.models.get(id) {
            facts.push(counted(*count));
        }
        if let Some(name) = key_env(config, credentials.key(id, config).as_deref()) {
            facts.push(format!("key from {name}"));
        } else {
            facts.extend(credentials.place(id, config).map(|place| match place {
                Place::Keychain => "key in the keychain".to_owned(),
                Place::File => "key in a file".to_owned(),
            }));
        }
        let facts = if facts.is_empty() {
            String::new()
        } else {
            format!(" ({})", facts.join(", "))
        };
        lines.push_str(&format!("  {}{facts}\n", clean(&config.name)));
        if let Some(problem) = problem {
            lines.push_str(&format!("    {} {problem}\n", out("31", "Problem:")));
        }
    }
    if lines.is_empty() {
        text.push_str("No providers connected. Connect one with: provider-soup connect\n");
    } else {
        text.push_str(&format!("Providers:\n{lines}"));
    }
    print(&text)
}

struct RawTerminal {
    saved: String,
}

impl RawTerminal {
    fn enter() -> Outcome<Self> {
        let fail =
            || failed("This terminal cannot hide typing. Send the key on standard input instead.");
        let saved = stty(&["-g"], Stdio::inherit()).ok_or_else(fail)?;
        let raw = Self { saved };
        let modes = ["-icanon", "-echo", "-isig", "min", "1", "time", "0"];
        stty(&modes, Stdio::inherit()).ok_or_else(fail)?;
        Ok(raw)
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        stty(&[&self.saved], Stdio::inherit());
    }
}

fn stty(args: &[&str], terminal: impl Into<Stdio>) -> Option<String> {
    let output = std::process::Command::new("stty")
        .args(args)
        .stdin(terminal)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn read_chunk() -> Outcome<Vec<u8>> {
    let mut buffer = [0; 1024];
    let read = std::io::stdin()
        .lock()
        .read(&mut buffer)
        .map_err(|e| failed(format!("Could not read the keyboard: {e}")))?;
    if read == 0 {
        return Err(cancelled());
    }
    Ok(buffer[..read].to_vec())
}

fn ask_hidden(prompt: &str) -> Outcome<String> {
    let raw = RawTerminal::enter()?;
    let mut err = std::io::stderr();
    let _ = write!(err, "{prompt}");
    let _ = err.flush();
    let mut typed: Vec<u8> = Vec::new();
    let result = 'read: loop {
        let chunk = match read_chunk() {
            Ok(chunk) => chunk,
            Err(failure) => break Err(failure),
        };
        if chunk == [0x1b] {
            break Err(cancelled());
        }
        if chunk.first() == Some(&0x1b) && !chunk.starts_with(b"\x1b[200~") {
            continue;
        }
        for byte in chunk {
            match byte {
                b'\r' | b'\n' => break 'read Ok(()),
                0x03 | 0x04 => break 'read Err(cancelled()),
                0x08 | 0x7f => {
                    typed.pop();
                }
                0x15 => typed.clear(),
                _ => typed.push(byte),
            }
        }
    };
    drop(raw);
    say("");
    result?;
    let typed = String::from_utf8_lossy(&typed);
    Ok(typed.replace("\x1b[200~", "").replace("\x1b[201~", ""))
}

fn pick(registry: &Registry, credentials: &Credentials) -> Outcome<String> {
    let raw = RawTerminal::enter()?;
    let mut filter = String::new();
    let mut selected = 0;
    let mut drawn = 0;
    let result = 'choose: loop {
        let groups = choices(registry, &filter);
        let count: usize = groups.iter().map(|(_, found)| found.len()).sum();
        selected = selected.min(count.saturating_sub(1));
        drawn = draw_picker(registry, &groups, credentials, &filter, selected, drawn);
        let chunk = match read_chunk() {
            Ok(chunk) => chunk,
            Err(failure) => break Err(failure),
        };
        match chunk.as_slice() {
            b"\x1b[A" | b"\x1bOA" => selected = selected.saturating_sub(1),
            b"\x1b[B" | b"\x1bOB" => selected += 1,
            b"\x1b[5~" => selected = selected.saturating_sub(10),
            b"\x1b[6~" => selected += 10,
            b"\x1b" => break Err(cancelled()),
            [0x1b, ..] => {}
            bytes => {
                for c in String::from_utf8_lossy(bytes).chars() {
                    match c {
                        '\r' | '\n' => {
                            let groups = choices(registry, &filter);
                            let id = groups
                                .iter()
                                .flat_map(|(_, found)| found.iter().map(|(id, _)| *id))
                                .nth(selected);
                            if let Some(id) = id {
                                break 'choose Ok(id.to_owned());
                            }
                        }
                        '\x03' | '\x04' => break 'choose Err(cancelled()),
                        '\x08' | '\x7f' => {
                            filter.pop();
                            selected = 0;
                        }
                        '\x15' => filter.clear(),
                        c if !c.is_control() => {
                            filter.push(c);
                            selected = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
    };
    let mut err = std::io::stderr();
    let _ = write!(err, "\r\x1b[{}A\x1b[J", drawn.max(1));
    let _ = err.flush();
    drop(raw);
    result
}

type Choices<'a> = Vec<(Option<Kind>, Vec<(&'a str, &'a ProviderConfig)>)>;

fn choices<'a>(registry: &'a Registry, filter: &str) -> Choices<'a> {
    if filter.trim().is_empty() {
        let groups = by_kind(registry).into_iter();
        return groups.map(|(kind, found)| (Some(kind), found)).collect();
    }
    let found = search(registry, filter);
    if found.is_empty() {
        Vec::new()
    } else {
        vec![(None, found)]
    }
}

fn shorten(text: &str, room: usize) -> String {
    if text.chars().count() <= room {
        return text.to_owned();
    }
    let kept: String = text.chars().take(room.saturating_sub(1)).collect();
    if room == 0 { kept } else { kept + "…" }
}

fn picker_line(mark: &str, name: &str, id: &str, state: &str, width: usize, room: usize) -> String {
    let left = room.saturating_sub(mark.chars().count() + 3);
    let wanted = id.chars().count() + state.chars().count();
    let width = width.min(left.saturating_sub(wanted).max(left / 2));
    let id = shorten(id, left.saturating_sub(width + state.chars().count()));
    let name = shorten(name, width);
    shorten(&format!("{mark} {name:width$}  {id}{state}"), room)
}

fn draw_picker(
    registry: &Registry,
    groups: &Choices,
    credentials: &Credentials,
    filter: &str,
    selected: usize,
    drawn: usize,
) -> usize {
    let size = stty(&["size"], Stdio::inherit()).unwrap_or_default();
    let mut size = size.split(' ').filter_map(|n| n.parse::<usize>().ok());
    let rows = size.next().filter(|n| *n > 0).unwrap_or(24);
    let columns = size.next().filter(|n| *n > 0).unwrap_or(80);
    let room = columns.saturating_sub(1);
    let fit = |text: &str| shorten(text, room);
    let width = groups
        .iter()
        .flat_map(|(_, found)| found.iter().map(|(_, config)| config.name.chars().count()))
        .max()
        .unwrap_or(0);
    let mut lines = Vec::new();
    let mut at = 0;
    let mut item = 0;
    for (kind, found) in groups {
        if let Some(kind) = kind {
            lines.push(paint(true, "1", &fit(kind_title(*kind))));
        }
        for (id, config) in found {
            let mark = if item == selected { ">" } else { " " };
            let mut state = String::new();
            if registry.is_custom(id) {
                state.push_str("  custom");
            }
            if credentials.is_connected(id, config) {
                state.push_str("  connected");
            }
            let line = picker_line(mark, &clean(&config.name), id, &state, width, room);
            if item == selected {
                at = lines.len();
                lines.push(paint(true, "7", &line));
            } else {
                lines.push(line);
            }
            item += 1;
        }
    }
    if lines.is_empty() {
        lines.push(fit("No provider matches. Backspace to change the filter."));
    }
    let room = rows.saturating_sub(4).max(3);
    let from = (at + 2)
        .saturating_sub(room)
        .min(lines.len().saturating_sub(room));
    let mut text = String::new();
    if drawn > 0 {
        text.push_str(&format!("\r\x1b[{drawn}A\x1b[J"));
    }
    text.push_str(&fit(&format!("Find a provider: {filter}_")));
    text.push('\n');
    let shown = &lines[from..lines.len().min(from + room)];
    for line in shown {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str(&paint(
        true,
        "2",
        &fit("Type to filter, arrows to move, Enter to choose, Esc to cancel"),
    ));
    text.push('\n');
    let mut err = std::io::stderr();
    let _ = err.write_all(text.as_bytes());
    let _ = err.flush();
    shown.len() + 2
}
