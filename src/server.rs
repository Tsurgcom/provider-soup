//! The local HTTP API.

use crate::config::Format;
use crate::credentials::Credentials;
use crate::dashboard;
use crate::error::Error;
use crate::format::{Codec, Sse, StreamReader, StreamWriter};
use crate::ir::{Event, Request, Usage};
use crate::models::{self, Model};
use crate::prices::{self, CATALOG_URL, Prices};
use crate::registry::Registry;
use crate::router::{self, Settings, Target};
use crate::session;
use crate::socket::Socket;
use crate::upstream::{self, RawObject, SseDecoder};
use axum::body::Body;
use axum::extract::connect_info::Connected;
use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, HeaderName, Method, StatusCode, Uri, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::{IncomingStream, Listener};
use axum::{Json, Router};
use bytes::Bytes;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::{self, BoxStream};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, SystemTime};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep, sleep_until, timeout};

const CONNECT_WAIT: Duration = Duration::from_secs(10);
const AFTER_FINISH_WAIT: Duration = Duration::from_secs(1);
const LAST_WORDS_WAIT: Duration = Duration::from_secs(1);
const LAST_ERROR_LENGTH: usize = 300;
const DONE: &str = "[DONE]";
const FORMAT_HEADERS: [&str; 2] = ["anthropic-beta", "openai-beta"];
const SESSION_HEADERS: [&str; 1] = ["x-opencode-session"];
const GEMINI_CLIENT_HEADERS: [&str; 2] = ["x-goog-api-client", "x-goog-api-key"];
const FIELD_REFUSALS: [&str; 11] = [
    "stream_options",
    "include_usage",
    "unknown",
    "unsupported",
    "not support",
    "unrecognized",
    "unrecognised",
    "unexpected",
    "not permitted",
    "not allowed",
    "additional propert",
];
const OTHER_CAUSES: [&str; 22] = [
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "tool",
    "response_format",
    "reasoning_effort",
    "image",
    "context length",
    "context window",
    "maximum context",
    "too long",
    "too many tokens",
    "does not exist",
    "invalid model",
    "api key",
    "credit",
    "billing",
    "quota",
    "content policy",
    "safety",
];

type UsageByModel = BTreeMap<String, BTreeMap<String, Usage>>;

/// Everything a request needs. Copies share the same state.
#[derive(Clone)]
pub struct App {
    /// The known providers.
    pub registry: Arc<Registry>,
    /// The user's keys and values.
    pub credentials: Credentials,
    /// The client for calling providers elsewhere. It never follows redirects.
    pub client: reqwest::Client,
    /// Sizes and waiting times.
    pub limits: Limits,
    /// Where prices are fetched from once a day: models.dev, or what the environment variable
    /// `PROVIDER_SOUP_PRICES_URL` says.
    pub catalog_url: String,
    pub(crate) lists: Arc<models::Lists>,
    pub(crate) prices: Arc<Prices>,
    usage: Arc<Mutex<UsageByModel>>,
    direct: reqwest::Client,
    settings: Arc<Mutex<Settings>>,
    codecs: Arc<HashMap<Format, Arc<dyn Codec>>>,
    stats: Arc<Mutex<BTreeMap<String, Stats>>>,
    refuse_stream_options: Arc<Mutex<HashSet<String>>>,
    stopping: Arc<watch::Sender<bool>>,
}

/// Sizes and waiting times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The largest request or answer body, in bytes.
    pub body: usize,
    /// How long a provider may take to begin an answer.
    pub answer: Duration,
    /// How long a provider may be silent once an answer began.
    pub silence: Duration,
    /// How often a waiting client is sent a comment.
    pub keep_alive: Duration,
    /// How often a failed request is sent again.
    pub retries: u32,
    /// The wait before the first retry; it doubles each time.
    pub retry_wait: Duration,
    /// The longest a provider may ask to wait before a retry is left to the client.
    pub longest_retry_wait: Duration,
    /// How long a request waits for the user to unlock the keychain.
    pub keychain: Duration,
    /// How long a provider may take to list its models.
    pub list: Duration,
    /// How long the web page waits for lists of models before it shows what is known.
    pub page: Duration,
    /// How often a running server checks whether its prices are a day old.
    pub price_check: Duration,
    /// How long running answers may continue after shutdown begins.
    pub shutdown: Duration,
    /// How long a server without a web address runs on without a connection, or forever.
    pub idle: Option<Duration>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            body: 256 * 1024 * 1024,
            answer: Duration::from_secs(600),
            silence: Duration::from_secs(300),
            keep_alive: Duration::from_secs(15),
            retries: 2,
            retry_wait: Duration::from_millis(500),
            longest_retry_wait: Duration::from_secs(10),
            keychain: Duration::from_secs(30),
            list: Duration::from_secs(5),
            page: Duration::from_secs(1),
            price_check: Duration::from_secs(60),
            shutdown: Duration::from_secs(10),
            idle: None,
        }
    }
}

/// What one provider did since the program started.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Stats {
    /// Requests sent to it, counting retries.
    pub requests: u64,
    /// Requests it failed.
    pub failures: u64,
    /// Input tokens it reported.
    pub input_tokens: u64,
    /// Output tokens it reported.
    pub output_tokens: u64,
    /// Its last failure, without any key.
    pub last_error: Option<String>,
}

impl App {
    /// Puts the parts together. The user's `config.toml` is read from the folder the
    /// credentials are in.
    pub fn new(registry: Registry, credentials: Credentials) -> Self {
        let client = || {
            reqwest::Client::builder()
                .user_agent(concat!("provider-soup/", env!("CARGO_PKG_VERSION")))
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(CONNECT_WAIT)
        };
        let built =
            |client: reqwest::ClientBuilder| client.build().expect("a client with fixed settings");
        let credentials = credentials.for_registry(&registry);
        let codecs: [Arc<dyn Codec>; 4] = [
            Arc::new(crate::format::openai_chat::OpenaiChat),
            Arc::new(crate::format::openai_responses::OpenaiResponses),
            Arc::new(crate::format::anthropic::AnthropicMessages),
            Arc::new(crate::format::gemini::Gemini),
        ];
        Self {
            registry: Arc::new(registry),
            credentials,
            client: built(client()),
            direct: built(client().no_proxy()),
            limits: Limits::default(),
            catalog_url: std::env::var("PROVIDER_SOUP_PRICES_URL")
                .unwrap_or_else(|_| CATALOG_URL.into()),
            lists: Arc::default(),
            prices: Arc::default(),
            usage: Arc::default(),
            settings: Arc::default(),
            codecs: Arc::new(codecs.into_iter().map(|c| (c.format(), c)).collect()),
            stats: Arc::default(),
            refuse_stream_options: Arc::default(),
            stopping: Arc::new(watch::Sender::new(false)),
        }
    }

    pub(crate) fn client_for(&self, url: &reqwest::Url) -> &reqwest::Client {
        if upstream::is_loopback(url) {
            &self.direct
        } else {
            &self.client
        }
    }

    /// Uses `codec` for its format instead of the built-in one.
    #[must_use]
    pub fn with_codec(mut self, codec: Arc<dyn Codec>) -> Self {
        Arc::make_mut(&mut self.codecs).insert(codec.format(), codec);
        self
    }

    /// The user's `config.toml` as it is now.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with the file.
    pub fn settings(&self) -> Result<Settings, Error> {
        let settings = match self.credentials.path().parent() {
            Some(dir) => Settings::load(dir)?,
            None => Settings::default(),
        };
        let mut last = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
        last.clone_from(&settings);
        Ok(settings)
    }

    /// The user's `config.toml`, or what it said before a mistake was made in it.
    pub fn last_settings(&self) -> Settings {
        self.settings().unwrap_or_else(|_| {
            let last = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
            last.clone()
        })
    }

    /// The counters of every provider used so far, by provider ID.
    pub fn stats(&self) -> BTreeMap<String, Stats> {
        self.stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn count(&self, provider: &str, change: impl FnOnce(&mut Stats)) {
        let mut stats = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        match stats.get_mut(provider) {
            Some(stats) => change(stats),
            None => change(stats.entry(provider.into()).or_default()),
        }
    }

    fn count_failure(&self, provider: &str, error: &Error) {
        let message: String = error.message.chars().take(LAST_ERROR_LENGTH).collect();
        self.count(provider, |stats| {
            stats.failures += 1;
            stats.last_error = Some(format!("{}: {message}", error.status));
        });
    }

    /// The tokens counted so far, by provider ID and then by the provider's own model ID.
    pub fn usage(&self) -> BTreeMap<String, BTreeMap<String, Usage>> {
        self.usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn count_usage(&self, target: &Target, usage: &Usage) {
        self.count(&target.provider, |stats| {
            stats.input_tokens += usage.input;
            stats.output_tokens += usage.output;
        });
        let mut all = self.usage.lock().unwrap_or_else(PoisonError::into_inner);
        let models = all.entry(target.provider.clone()).or_default();
        let total = models.entry(target.model.clone()).or_default();
        total.input += usage.input;
        total.cache_read += usage.cache_read;
        total.cache_write += usage.cache_write;
        total.output += usage.output;
        total.reasoning += usage.reasoning;
    }

    fn refuse_stream_options(&self) -> MutexGuard<'_, HashSet<String>> {
        self.refuse_stream_options
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn codec(&self, format: Format) -> Result<Arc<dyn Codec>, Error> {
        self.codecs
            .get(&format)
            .cloned()
            .ok_or_else(|| Error::new(501, "unsupported_format", "This API is not supported."))
    }

    async fn stopped(&self) {
        let _ = self.stopping.subscribe().wait_for(|stopped| *stopped).await;
    }
}

/// Where a server listens when it starts.
#[derive(Debug, Default)]
pub struct Listening {
    /// The private socket. Only through it can a web address be opened or closed later.
    pub socket: Option<Socket>,
    /// The web address.
    pub web: Option<TcpListener>,
}

impl From<TcpListener> for Listening {
    fn from(web: TcpListener) -> Self {
        Self {
            socket: None,
            web: Some(web),
        }
    }
}

impl From<Socket> for Listening {
    fn from(socket: Socket) -> Self {
        Self {
            socket: Some(socket),
            web: None,
        }
    }
}

/// Serves the API until `shutdown` resolves or [`Limits::idle`] has passed, then lets running
/// answers finish for a short time.
///
/// # Errors
///
/// Returns what is wrong with a listener or with `config.toml`.
pub async fn serve(
    on: impl Into<Listening>,
    app: App,
    shutdown: impl Future<Output = ()>,
) -> std::io::Result<()> {
    app.settings()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.message))?;
    let Listening { socket, web } = on.into();
    let (opened, mut to_serve) = mpsc::unbounded_channel();
    let control = Control {
        app: app.clone(),
        web: Arc::default(),
        opened,
        connections: Arc::default(),
    };
    let mut running = JoinSet::new();
    if let Some(web) = web {
        control.serve_web(&mut control.web(), web)?;
    }
    let (stop, stopped) = oneshot::channel();
    if let Some(socket) = socket {
        let routes = routes(app.clone()).merge(control_routes(control.clone()));
        running.spawn(run(socket, routes, control.connections.clone(), stopped));
    }
    let mut shutdown = pin!(shutdown);
    let mut prices = pin!(prices::keep_fresh(app.clone()));
    let mut unused = pin!(control.unused());
    loop {
        tokio::select! {
            Some(Opened { web, closed }) = to_serve.recv() => {
                let routes = guarded_routes(app.clone());
                running.spawn(run(web, routes, control.connections.clone(), closed));
            }
            Some(_) = running.join_next() => {}
            () = &mut prices => {}
            () = &mut unused => break,
            () = &mut shutdown => break,
        }
    }
    drop(stop);
    to_serve.close();
    control.web().take();
    let mut finished = pin!(async { while running.join_next().await.is_some() {} });
    if timeout(app.limits.shutdown, &mut finished).await.is_err() {
        app.stopping.send_replace(true);
        let _ = timeout(LAST_WORDS_WAIT, finished).await;
    }
    Ok(())
}

async fn run<L>(
    listener: L,
    routes: Router,
    connections: Arc<Connections>,
    stop: oneshot::Receiver<()>,
) where
    L: Listener,
{
    let counted = Counted {
        listener,
        connections,
    };
    let service = routes.into_make_service_with_connect_info::<Connection>();
    let _ = axum::serve(counted, service)
        .with_graceful_shutdown(async {
            let _ = stop.await;
        })
        .await;
}

#[derive(Debug)]
struct Connections(Mutex<(usize, Instant)>);

impl Default for Connections {
    fn default() -> Self {
        Self(Mutex::new((0, Instant::now())))
    }
}

impl Connections {
    fn change(&self, change: impl FnOnce(usize) -> usize) {
        let mut open = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *open = (change(open.0), Instant::now());
    }

    fn none_for(&self, time: Duration) -> bool {
        let (open, since) = *self.0.lock().unwrap_or_else(PoisonError::into_inner);
        open == 0 && since.elapsed() >= time
    }
}

#[derive(Debug)]
struct Counting(Arc<Connections>);

impl Drop for Counting {
    fn drop(&mut self) {
        self.0.change(|open| open - 1);
    }
}

#[derive(Clone, Debug)]
struct Connection(#[expect(dead_code, reason = "held while the connection is open")] Arc<Counting>);

impl<L: Listener> Connected<IncomingStream<'_, Counted<L>>> for Connection {
    fn connect_info(stream: IncomingStream<'_, Counted<L>>) -> Self {
        stream.remote_addr().clone()
    }
}

struct Counted<L> {
    listener: L,
    connections: Arc<Connections>,
}

impl<L> Counted<L> {
    fn count(&self) -> Connection {
        self.connections.change(|open| open + 1);
        Connection(Arc::new(Counting(self.connections.clone())))
    }
}

impl<L: Listener> Listener for Counted<L> {
    type Io = L::Io;
    type Addr = Connection;

    async fn accept(&mut self) -> (L::Io, Connection) {
        let (stream, _) = self.listener.accept().await;
        (stream, self.count())
    }

    fn local_addr(&self) -> std::io::Result<Connection> {
        self.listener.local_addr().map(|_| self.count())
    }
}

struct Web {
    url: String,
    _close: oneshot::Sender<()>,
}

struct Opened {
    web: TcpListener,
    closed: oneshot::Receiver<()>,
}

#[derive(Clone)]
struct Control {
    app: App,
    web: Arc<Mutex<Option<Web>>>,
    opened: mpsc::UnboundedSender<Opened>,
    connections: Arc<Connections>,
}

#[derive(Deserialize)]
struct Port {
    port: u16,
}

impl Control {
    fn web(&self) -> MutexGuard<'_, Option<Web>> {
        self.web.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn serve_web(&self, open: &mut Option<Web>, web: TcpListener) -> std::io::Result<String> {
        let url = format!("http://{}/v1", web.local_addr()?);
        let (close, closed) = oneshot::channel();
        self.opened
            .send(Opened { web, closed })
            .map_err(|_| std::io::Error::other("provider-soup is stopping"))?;
        *open = Some(Web {
            url: url.clone(),
            _close: close,
        });
        Ok(url)
    }

    fn open(&self, port: u16) -> Result<Value, Error> {
        let mut open = self.web();
        if let Some(web) = &*open {
            return Ok(json!({"url": web.url, "opened": false}));
        }
        listen(port)
            .and_then(|web| self.serve_web(&mut open, web))
            .map(|url| json!({"url": url, "opened": true}))
            .map_err(|error| Error::new(409, "address_unavailable", port_problem(port, &error)))
    }

    async fn unused(&self) {
        let Some(time) = self.app.limits.idle else {
            return std::future::pending().await;
        };
        loop {
            sleep(time / 20).await;
            if self.web().is_none() && self.connections.none_for(time) {
                return;
            }
        }
    }
}

/// Listens on a port of this computer's own address.
///
/// # Errors
///
/// Returns why it cannot; [`port_problem`] puts that in words.
pub fn listen(port: u16) -> std::io::Result<TcpListener> {
    let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    listener.set_nonblocking(true)?;
    TcpListener::from_std(listener)
}

/// What to tell a user whose port could not be opened.
pub fn port_problem(port: u16, error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::AddrInUse {
        format!("Port {port} is already in use by another program. Choose another with --port.")
    } else {
        format!("Could not listen on port {port}: {error}")
    }
}

fn control_routes(control: Control) -> Router {
    let show = async |State(control): State<Control>| {
        let url = control.web().as_ref().map(|web| web.url.clone());
        Json(json!({"url": url}))
    };
    let open = async |State(control): State<Control>, Json(Port { port }): Json<Port>| {
        control.open(port).map_or_else(
            |error| own_error(false, &error),
            |web| Json(web).into_response(),
        )
    };
    let close = async |State(control): State<Control>| {
        let closed = control.web().take().is_some();
        Json(json!({"closed": closed}))
    };
    Router::new()
        .route("/control/web", get(show).put(open).delete(close))
        .with_state(control)
}

fn guarded_routes(app: App) -> Router {
    routes(app.clone()).layer(middleware::from_fn_with_state(app, guard))
}

fn routes(app: App) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*id}", get(one_model).post(gemini))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/responses", post(responses))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1beta/models", get(list_gemini_models))
        .route("/v1beta/models/{*call}", get(one_model).post(gemini))
        .fallback(unknown_route)
        .method_not_allowed_fallback(wrong_method)
        .with_state(app)
}

async fn page(State(app): State<App>) -> Response {
    let models = models::list_soon(&app, app.limits.page).await;
    let headers = [
        (header::CACHE_CONTROL, "no-store"),
        (header::X_FRAME_OPTIONS, "DENY"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
    ];
    (headers, Html(dashboard::page(&app, &models))).into_response()
}

async fn health() -> Json<Value> {
    Json(json!({
        "name": "provider-soup",
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "pid": std::process::id(),
    }))
}

fn is_gemini_client(headers: &HeaderMap) -> bool {
    GEMINI_CLIENT_HEADERS
        .iter()
        .any(|name| headers.contains_key(*name))
}

fn wants_gemini(method: &Method, uri: &Uri, headers: &HeaderMap) -> bool {
    let path = uri.path();
    let is_call = path.ends_with(":generateContent") || path.ends_with(":streamGenerateContent");
    path.starts_with("/v1beta/")
        || path.starts_with("/v1/models/") && (is_call || method == Method::POST)
        || is_gemini_client(headers)
}

async fn list_models(State(app): State<App>, headers: HeaderMap) -> Json<Value> {
    if is_gemini_client(&headers) {
        return list_gemini_models(State(app)).await;
    }
    let models = models::list(&app, false).await;
    let data: Vec<_> = models.iter().map(describe).collect();
    let mut answer = json!({"object": "list", "data": data, "has_more": false});
    let unavailable: Vec<_> = models::failures(&app)
        .into_iter()
        .map(|(provider, error)| json!({"provider": provider, "message": error.message}))
        .collect();
    if !unavailable.is_empty() {
        answer["unavailable"] = unavailable.into();
    }
    Json(answer)
}

async fn one_model(
    State(app): State<App>,
    Path(id): Path<String>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let gemini = wants_gemini(&method, &uri, &headers);
    let models = models::list(&app, false).await;
    match models.iter().find(|model| model.id == id) {
        Some(model) if gemini => Json(describe_for_gemini(model)).into_response(),
        Some(model) => Json(describe(model)).into_response(),
        None => {
            let message =
                format!("No connected provider lists the model {id:?}. GET /v1/models lists them.");
            own_error(gemini, &Error::new(404, "unknown_model", message))
        }
    }
}

fn describe(model: &Model) -> Value {
    let item = json!({
        "id": model.id,
        "object": "model",
        "type": "model",
        "created": 0,
        "owned_by": model.provider,
        "display_name": model.name,
    });
    let mut item = with_limits(item, model, ["context_window", "max_output_tokens"]);
    if let (Some(price), Some(source)) = (model.price, model.price_source) {
        item["pricing"] = json!(price);
        item["pricing"]["source"] = json!(source);
    }
    item
}

async fn list_gemini_models(State(app): State<App>) -> Json<Value> {
    let models = models::list(&app, false).await;
    let models: Vec<_> = models.iter().map(describe_for_gemini).collect();
    Json(json!({"models": models}))
}

fn describe_for_gemini(model: &Model) -> Value {
    let item = json!({
        "name": format!("models/{}", model.id),
        "displayName": model.name,
        "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
    });
    with_limits(item, model, ["inputTokenLimit", "outputTokenLimit"])
}

fn with_limits(mut item: Value, model: &Model, names: [&str; 2]) -> Value {
    for (name, limit) in names
        .into_iter()
        .zip([model.context_window, model.max_output_tokens])
    {
        if let Some(limit) = limit {
            item[name] = limit.into();
        }
    }
    item
}

async fn unknown_route(method: Method, uri: Uri, headers: HeaderMap) -> Response {
    let message = format!("There is no {method} {}.", uri.path());
    let error = Error::new(404, "not_found", message);
    own_error(wants_gemini(&method, &uri, &headers), &error)
}

async fn wrong_method(method: Method, uri: Uri, headers: HeaderMap) -> Response {
    let message = format!("{} does not take {method}.", uri.path());
    let error = Error::new(405, "method_not_allowed", message);
    own_error(wants_gemini(&method, &uri, &headers), &error)
}

fn own_error(gemini: bool, error: &Error) -> Response {
    if gemini {
        let body = crate::format::gemini::Gemini.write_error(error);
        (status(error), Json(body)).into_response()
    } else {
        plain_error(error)
    }
}

fn plain_error(error: &Error) -> Response {
    let body = json!({"error": {
        "message": error.message,
        "type": error.code,
        "code": error.code,
    }});
    (status(error), Json(body)).into_response()
}

fn status(error: &Error) -> StatusCode {
    StatusCode::from_u16(error.status)
        .ok()
        .filter(|status| status.is_client_error() || status.is_server_error())
        .unwrap_or(StatusCode::BAD_GATEWAY)
}

async fn guard(State(app): State<App>, request: axum::extract::Request, next: Next) -> Response {
    match admit(&app, &request) {
        Ok(()) => next.run(request).await,
        Err(error) => {
            let gemini = wants_gemini(request.method(), request.uri(), request.headers());
            own_error(gemini, &error)
        }
    }
}

fn admit(app: &App, request: &axum::extract::Request) -> Result<(), Error> {
    let refuse = |message: &str| Err(Error::new(403, "forbidden", message));
    let mut hosts = request.headers().get_all(header::HOST).iter();
    let host = match (hosts.next().map(|host| host.to_str()), hosts.next()) {
        (Some(Ok(host)), None) => host,
        _ => return refuse("The request must have one Host header."),
    };
    let in_address = request.uri().authority().map(|a| a.as_str());
    if !host_allowed(app, host) || in_address.is_some_and(|host| !host_allowed(app, host)) {
        return refuse(
            "This host name is not allowed. Use localhost, or add the name to hosts in config.toml.",
        );
    }
    let has = |name: &str, wanted: &[&str]| {
        let mut values = request.headers().get_all(name).iter();
        values.any(|value| wanted.iter().any(|wanted| value == wanted))
    };
    let opens_the_page = request.method() == Method::GET
        && request.uri().path() == "/"
        && has("sec-fetch-mode", &["navigate"])
        && has("sec-fetch-dest", &["document"]);
    if has("sec-fetch-site", &["cross-site", "same-site"]) && !opens_the_page {
        return refuse("Web pages may not use this API.");
    }
    if matches!(*request.method(), Method::GET | Method::HEAD) {
        return Ok(());
    }
    let ours = |origin: &str| {
        origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .is_some_and(|origin| origin.eq_ignore_ascii_case(host))
    };
    let mut origins = request.headers().get_all(header::ORIGIN).iter();
    if origins.all(|origin| origin.to_str().is_ok_and(ours)) {
        Ok(())
    } else {
        refuse("Web pages may not use this API.")
    }
}

fn host_allowed(app: &App, host: &str) -> bool {
    let is_port = |port: &str| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit());
    if let Some(rest) = host.strip_prefix('[') {
        return rest.split_once(']').is_some_and(|(address, port)| {
            address.parse::<Ipv6Addr>().is_ok()
                && (port.is_empty() || port.strip_prefix(':').is_some_and(is_port))
        });
    }
    let name = match host.split_once(':') {
        Some((name, port)) if is_port(port) => name,
        Some(_) => return false,
        None => host,
    };
    name.eq_ignore_ascii_case("localhost")
        || name.parse::<Ipv4Addr>().is_ok()
        || app
            .last_settings()
            .hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(name))
}

async fn chat(State(app): State<App>, request: axum::extract::Request) -> Response {
    respond(app, Format::OpenaiChat, Route::default(), request).await
}

async fn responses(State(app): State<App>, request: axum::extract::Request) -> Response {
    respond(app, Format::OpenaiResponses, Route::default(), request).await
}

async fn messages(State(app): State<App>, request: axum::extract::Request) -> Response {
    respond(app, Format::AnthropicMessages, Route::default(), request).await
}

async fn count_tokens(State(app): State<App>, request: axum::extract::Request) -> Response {
    let route = Route {
        counting: true,
        ..Route::default()
    };
    respond(app, Format::AnthropicMessages, route, request).await
}

async fn gemini(
    State(app): State<App>,
    Path(call): Path<String>,
    RawQuery(query): RawQuery,
    request: axum::extract::Request,
) -> Response {
    let (model, stream) = match call.rsplit_once(':') {
        Some((model, "generateContent")) => (model, false),
        Some((model, "streamGenerateContent")) => (model, true),
        _ => {
            let (parts, _) = request.into_parts();
            return unknown_route(parts.method, parts.uri, parts.headers).await;
        }
    };
    let events = query.is_some_and(|query| query.split('&').any(|pair| pair == "alt=sse"));
    let route = Route {
        model: Some((model.into(), stream)),
        array: stream && !events,
        ..Route::default()
    };
    respond(app, Format::Gemini, route, request).await
}

#[derive(Default)]
struct Route {
    model: Option<(String, bool)>,
    array: bool,
    counting: bool,
}

struct Call {
    codec: Arc<dyn Codec>,
    body: Bytes,
    model: String,
    model_in_body: bool,
    stream: bool,
    stream_options: Option<Map<String, Value>>,
    array: bool,
    counting: bool,
    headers: HeaderMap,
    session: OnceLock<String>,
}

impl Call {
    fn wants_usage(&self) -> bool {
        let options = self.stream_options.as_ref();
        options.and_then(|options| options.get("include_usage")) == Some(&Value::Bool(true))
    }

    fn passed_body(&self, codec: &dyn Codec, model: &str) -> Result<Bytes, Error> {
        if !codec.may_hold_foreign(&String::from_utf8_lossy(&self.body)) {
            return Ok(self.body.clone());
        }
        let mut body = self.value()?;
        let own_model = body.get("model").cloned();
        body["model"] = model.into();
        let whole = body.clone();
        codec.strip_foreign(&mut body);
        if body == whole {
            return Ok(self.body.clone());
        }
        if !self.model_in_body
            && let Some(fields) = body.as_object_mut()
        {
            match own_model {
                Some(own) => fields.insert("model".into(), own),
                None => fields.shift_remove("model"),
            };
        }
        Ok(body.to_string().into())
    }

    fn read(&self, target: &Target) -> Result<Request, Error> {
        let mut request = self.codec.read_request(&self.value()?)?;
        request.model.clone_from(&target.model);
        request.stream = self.stream;
        Ok(request)
    }

    fn add_session(&self, name: &str, headers: &mut HeaderMap) {
        let given = headers.get(name);
        if given.is_some_and(|id| !id.as_bytes().trim_ascii().is_empty()) {
            return;
        }
        let session = self.session.get_or_init(|| {
            let body = self.value().unwrap_or_default();
            session::from_opening(&*self.codec, &body)
        });
        if let (Ok(name), Ok(session)) = (name.parse::<HeaderName>(), session.parse()) {
            headers.insert(name, session);
        }
    }

    fn value(&self) -> Result<Value, Error> {
        serde_json::from_slice(&self.body).map_err(|e| {
            let message = format!("The request body is not valid: {e}");
            Error::new(400, "invalid_request", message)
        })
    }
}

struct Failure {
    error: Error,
    body: Option<Bytes>,
    again: bool,
    answered: bool,
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self {
            again: error.is_transient() && error.code != "keychain",
            error,
            body: None,
            answered: false,
        }
    }
}

enum Answer {
    Whole(HeaderMap, Bytes),
    Stream(HeaderMap, Box<Relay>),
}

async fn respond(
    app: App,
    format: Format,
    route: Route,
    request: axum::extract::Request,
) -> Response {
    let codec = match app.codec(format) {
        Ok(codec) => codec,
        Err(error) => return plain_error(&error),
    };
    let call = match read_call(&app, codec.clone(), route, request).await {
        Ok(call) => Arc::new(call),
        Err(error) => return refusal(&*codec, error.into()),
    };
    let mut work: BoxFuture<'static, _> = Box::pin(answer(app.clone(), call.clone()));
    let patience = if call.stream {
        app.limits.keep_alive
    } else {
        Duration::MAX
    };
    let result = tokio::select! {
        result = &mut work => result,
        () = app.stopped() => Err(stopping().into()),
        () = sleep(patience) => {
            let outlet = Outlet {
                app,
                framing: Framing::new(call.array),
                call,
                stage: Stage::Waiting(work),
            };
            return stream_response(HeaderMap::new(), outlet);
        }
    };
    match result {
        Ok(Answer::Whole(mut headers, body)) => {
            headers.insert(header::CONTENT_TYPE, JSON);
            (headers, body).into_response()
        }
        Ok(Answer::Stream(headers, relay)) => {
            let outlet = Outlet {
                app,
                framing: Framing::new(call.array),
                call,
                stage: Stage::Relaying(relay),
            };
            stream_response(headers, outlet)
        }
        Err(failure) => refusal(&*codec, failure),
    }
}

const JSON: header::HeaderValue = header::HeaderValue::from_static("application/json");
const EVENTS: header::HeaderValue = header::HeaderValue::from_static("text/event-stream");
const NO_CACHE: header::HeaderValue = header::HeaderValue::from_static("no-cache");

fn stream_response(mut headers: HeaderMap, outlet: Outlet) -> Response {
    let kind = if outlet.call.array { JSON } else { EVENTS };
    headers.insert(header::CONTENT_TYPE, kind);
    headers.insert(header::CACHE_CONTROL, NO_CACHE);
    let body = stream::unfold(outlet, |mut outlet| async move {
        let bytes = outlet.next().await?;
        Some((Ok::<_, std::convert::Infallible>(bytes), outlet))
    });
    (headers, Body::from_stream(body)).into_response()
}

fn refusal(codec: &dyn Codec, failure: Failure) -> Response {
    let body = failure.body.unwrap_or_else(|| {
        let body = codec.write_error(&failure.error);
        body.to_string().into()
    });
    let mut response = (status(&failure.error), body).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, JSON);
    if let Some(seconds) = failure.error.retry_after {
        headers.insert(header::RETRY_AFTER, seconds.into());
    }
    response
}

fn stopping() -> Error {
    Error::new(503, "stopping", "provider-soup is stopping.")
}

async fn read_call(
    app: &App,
    codec: Arc<dyn Codec>,
    route: Route,
    request: axum::extract::Request,
) -> Result<Call, Error> {
    let invalid = |message: &str| Error::new(400, "invalid_request", message);
    let (parts, body) = request.into_parts();
    let encoding = parts.headers.get(header::CONTENT_ENCODING);
    if encoding.is_some_and(|encoding| encoding != "identity") {
        return Err(Error::new(
            415,
            "compressed_body",
            "Send the request body without compression.",
        ));
    }
    let body = read_body(body, app.limits.body).await?;
    let object = RawObject::parse(&body)?;
    let model_in_body = route.model.is_none();
    let (model, stream) = match route.model {
        Some(model) => model,
        None => (
            object
                .get::<String>("model")
                .ok_or_else(|| invalid("model must be a string such as \"provider/model\"."))?,
            !route.counting && object.get::<bool>("stream").unwrap_or(false),
        ),
    };
    let stream_options = object.get("stream_options");
    let session = session::from_client(&parts.headers, &object);
    let mut headers = HeaderMap::new();
    for name in FORMAT_HEADERS.into_iter().chain(SESSION_HEADERS) {
        for value in parts.headers.get_all(name) {
            headers.append(name, value.clone());
        }
    }
    Ok(Call {
        codec,
        model,
        model_in_body,
        stream,
        stream_options,
        array: route.array,
        counting: route.counting,
        headers,
        session: session.map_or_else(OnceLock::new, OnceLock::from),
        body,
    })
}

async fn read_body(body: Body, limit: usize) -> Result<Bytes, Error> {
    let mut chunks = body.into_data_stream();
    let mut read = Vec::new();
    let mut size = 0_usize;
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk
            .map_err(|_| Error::new(400, "invalid_request", "The request body was cut short."))?;
        size += chunk.len();
        if size <= limit {
            read.extend_from_slice(&chunk);
        } else {
            read = Vec::new();
            if size > limit.saturating_mul(2) {
                break;
            }
        }
    }
    if size > limit {
        return Err(Error::new(
            413,
            "request_too_large",
            format!("The request body is larger than {limit} bytes."),
        ));
    }
    Ok(read.into())
}

async fn answer(app: App, call: Arc<Call>) -> Result<Answer, Failure> {
    let targets = router::resolve(&app, &call.model).await?;
    let mut targets = targets.iter().peekable();
    while let Some(target) = targets.next() {
        let mut wait = app.limits.retry_wait;
        let mut retries = app.limits.retries;
        loop {
            let failure = match attempt(&app, &call, target).await {
                Ok(answer) => return Ok(answer),
                Err(failure) => failure,
            };
            if !failure.error.is_transient() {
                return Err(failure);
            }
            if targets.peek().is_some() {
                break;
            }
            let asked = failure.error.retry_after.map(Duration::from_secs);
            let pause = asked.unwrap_or(wait);
            if !failure.again || retries == 0 || pause > app.limits.longest_retry_wait {
                return Err(failure);
            }
            sleep(pause).await;
            wait *= 2;
            retries -= 1;
        }
    }
    Err(Error::new(
        404,
        "unknown_model",
        "No provider could be asked for this model.",
    )
    .into())
}

async fn attempt(app: &App, call: &Call, target: &Target) -> Result<Answer, Failure> {
    let provider = &target.provider;
    let same = call.codec.format() == target.format;
    let drops = &target.config.request.drop;
    let ask_usage = call.stream
        && target.format == Format::OpenaiChat
        && !drops.iter().any(|field| field == "stream_options")
        && !app.refuse_stream_options().contains(provider);
    let loading = app
        .credentials
        .load(provider, &target.config, app.limits.keychain);
    loading.await?;
    let secrets = upstream::secrets(provider, &target.config, &app.credentials);

    let exchange = prepare(app, call, target, ask_usage, &secrets)?;
    let mut result = exchange.run().await;
    let added = ask_usage && !(same && call.stream_options.is_some());
    if let Err(failure) = &result
        && added
        && failure.answered
        && matches!(failure.error.status, 400 | 422)
        && may_be_about_stream_options(&failure.error)
    {
        let exchange = prepare(app, call, target, false, &secrets)?;
        result = exchange.run().await;
        if result.is_ok() {
            app.refuse_stream_options().insert(provider.clone());
        }
    }
    result.map_err(|mut failure| {
        redact_error(&mut failure.error, &secrets);
        failure.body = failure.body.and_then(|body| {
            let text = std::str::from_utf8(&body).ok()?;
            let safe = upstream::redact(text, &secrets);
            serde_json::from_str::<&RawValue>(&safe).ok()?;
            Some(safe.into())
        });
        if failure.error.code == "provider_timeout" || failure.error.code.contains("quota") {
            failure.again = false;
        }
        app.count_failure(provider, &failure.error);
        failure
    })
}

fn may_be_about_stream_options(error: &Error) -> bool {
    let text = format!("{} {}", error.code, error.message).to_lowercase();
    let says = |words: &[&str]| words.iter().any(|word| text.contains(word));
    says(&FIELD_REFUSALS) || !says(&OTHER_CAUSES)
}

fn redact_error(error: &mut Error, secrets: &[String]) {
    error.message = upstream::redact(&error.message, secrets);
    error.code = upstream::redact(&error.code, secrets);
}

fn prepare<'a>(
    app: &'a App,
    call: &'a Call,
    target: &'a Target,
    ask_usage: bool,
    secrets: &'a [String],
) -> Result<Exchange<'a>, Failure> {
    let codec = app.codec(target.format)?;
    let same = call.codec.format() == target.format;
    let mut rules = target.config.request.clone();
    if call.counting {
        if !same {
            let name = &target.config.name;
            return Err(Error::new(
                404,
                "not_supported",
                format!("{name} cannot count tokens. Only providers with the Anthropic API can."),
            )
            .into());
        }
        rules.defaults.clear();
    }
    let hide_usage = same && ask_usage && !call.wants_usage();
    let (request, body) = if same {
        let request = Request {
            model: target.model.clone(),
            stream: call.stream,
            ..Request::default()
        };
        let mut set = Vec::new();
        if call.model_in_body {
            set.push(("model", Value::from(target.model.as_str()).to_string()));
        }
        if hide_usage {
            let mut options = call.stream_options.clone().unwrap_or_default();
            options.insert("include_usage".into(), true.into());
            set.push(("stream_options", Value::Object(options).to_string()));
        }
        let body = call.passed_body(&*codec, &target.model)?;
        (request, RawObject::parse(&body)?.rewrite(&set, &rules))
    } else {
        let mut request = call.read(target)?;
        if request.max_output_tokens.is_none() {
            request.max_output_tokens =
                models::output_limit(app, &target.provider, &target.config, &target.model);
        }
        let extra = std::mem::take(&mut request.extra);
        let body = codec.write_request(&request)?.to_string();
        request.extra = extra;
        if target.format == Format::OpenaiChat && !ask_usage {
            rules.drop.push("stream_options".into());
        }
        (
            request,
            RawObject::parse(body.as_bytes())?.rewrite(&[], &rules),
        )
    };
    let own_path = target.config.path.as_ref();
    let mut path = own_path
        .filter(|_| target.format == target.config.format)
        .cloned()
        .unwrap_or_else(|| codec.path(&request));
    if call.counting {
        path.push_str("/count_tokens");
    }
    Ok(Exchange {
        app,
        call,
        target,
        codec,
        request,
        path,
        body,
        same,
        hide_usage,
        secrets,
    })
}

struct Exchange<'a> {
    app: &'a App,
    call: &'a Call,
    target: &'a Target,
    codec: Arc<dyn Codec>,
    request: Request,
    path: String,
    body: Vec<u8>,
    same: bool,
    hide_usage: bool,
    secrets: &'a [String],
}

impl Exchange<'_> {
    async fn run(mut self) -> Result<Answer, Failure> {
        let app = self.app;
        app.count(&self.target.provider, |stats| stats.requests += 1);
        let mut extra = self.call.headers.clone();
        if !self.same {
            for name in FORMAT_HEADERS {
                extra.remove(name);
            }
        }
        if let Some(name) = &self.target.config.session_header {
            self.call.add_session(name, &mut extra);
        }
        let response = upstream::send(
            app,
            &self.target.provider,
            &self.target.config,
            &self.path,
            &extra,
            Some(std::mem::take(&mut self.body)),
            app.limits.answer,
        )
        .await?;
        if !response.status().is_success() {
            return Err(self.refused(response).await);
        }
        self.receive(response).await.map_err(|mut failure| {
            failure.answered = true;
            failure
        })
    }

    async fn receive(mut self, response: reqwest::Response) -> Result<Answer, Failure> {
        let Self { app, call, .. } = self;
        let headers = if self.same {
            passed_headers(response.headers())
        } else {
            HeaderMap::new()
        };
        let kind = response.headers().get(header::CONTENT_TYPE);
        let kind = kind.and_then(|kind| kind.to_str().ok()).unwrap_or_default();
        let is_events = kind.starts_with("text/event-stream")
            || call.stream && !kind.starts_with("application/json");
        if self.same
            && is_events != call.stream
            && let Ok(request) = call.read(self.target)
        {
            self.request = request;
        }
        match (is_events, call.stream) {
            (true, true) => {
                let relay = self.relay(Some(response)).await?;
                Ok(Answer::Stream(headers, relay))
            }
            (true, false) => {
                let events = self.collect(response).await?;
                let body = call.codec.write_response(&self.request, &events);
                Ok(Answer::Whole(headers, body.to_string().into()))
            }
            (false, true) => {
                let (_, events) = self.whole(response).await?;
                let mut relay = self.relay(None).await?;
                relay.replay(events);
                Ok(Answer::Stream(headers, relay))
            }
            (false, false) => {
                let (body, events) = self.whole(response).await?;
                if let Some(usage) = usage_of(&events) {
                    app.count_usage(self.target, usage);
                }
                let body = if self.same {
                    body
                } else {
                    let body = call.codec.write_response(&self.request, &events);
                    body.to_string().into()
                };
                Ok(Answer::Whole(headers, body))
            }
        }
    }

    async fn refused(&self, response: reqwest::Response) -> Failure {
        let code = response.status().as_u16();
        let retry_after = upstream::retry_after(response.headers(), SystemTime::now());
        let body = upstream::read_refusal(response).await;
        let mut error = self.codec.read_error(code, &body);
        error.status = code;
        error.retry_after = retry_after.or(error.retry_after);
        let is_object = serde_json::from_slice::<Value>(&body).is_ok_and(|v| v.is_object());
        Failure {
            again: error.is_transient(),
            error,
            body: (self.same && is_object).then(|| body.into()),
            answered: true,
        }
    }

    async fn whole(&self, response: reqwest::Response) -> Result<(Bytes, Vec<Event>), Failure> {
        let config = &self.target.config;
        let limits = &self.app.limits;
        let body = upstream::read_whole(config, response, limits.body, limits.silence).await?;
        let value: Value = serde_json::from_slice(&body).map_err(|_| {
            let message = format!("{} did not answer with JSON.", config.name);
            Error::new(502, "invalid_answer", message)
        })?;
        if let Some(error) = value.get("error").filter(|error| !error.is_null()) {
            let own = error.get("code").and_then(Value::as_u64);
            let code = own
                .and_then(|code| u16::try_from(code).ok())
                .filter(|code| (400..600).contains(code))
                .unwrap_or(502);
            let mut error = self.codec.read_error(code, &body);
            error.status = code;
            return Err(error.into());
        }
        let events = match self.codec.read_response(&value) {
            Ok(events) => events,
            Err(_) if self.same && !self.call.stream => Vec::new(),
            Err(error) => return Err(error.into()),
        };
        if let Some(Event::Error(error)) = events.last() {
            return Err(error.clone().into());
        }
        Ok((body, events))
    }

    async fn collect(&self, response: reqwest::Response) -> Result<Vec<Event>, Failure> {
        let mut relay = self.new_relay(Some(response));
        relay.collected = Some(Vec::new());
        relay.passing = false;
        while !relay.closed {
            relay.wait().await;
        }
        match relay.failed_early {
            Some(error) => Err(error.into()),
            None => Ok(relay.collected.unwrap_or_default()),
        }
    }

    async fn relay(&self, response: Option<reqwest::Response>) -> Result<Box<Relay>, Failure> {
        let mut relay = self.new_relay(response);
        while relay.chunks.is_some() && !relay.begun {
            relay.wait().await;
        }
        match relay.failed_early.take() {
            Some(error) => Err(error.into()),
            None => Ok(Box::new(relay)),
        }
    }

    fn new_relay(&self, response: Option<reqwest::Response>) -> Relay {
        Relay {
            app: self.app.clone(),
            target: self.target.clone(),
            secrets: self.secrets.to_vec(),
            chunks: response.map(|response| chunks(response, self.target.clone())),
            decoder: SseDecoder::new(self.app.limits.body),
            reader: self.codec.stream_reader(),
            writer: self.call.codec.stream_writer(&self.request),
            passing: self.same,
            hide_usage: self.hide_usage,
            framing: Framing::new(self.call.array),
            held: Vec::new(),
            kept: 0,
            last_number: None,
            out: VecDeque::new(),
            last_chunk: Instant::now(),
            begun: false,
            done: false,
            finished: false,
            closed: false,
            failed_early: None,
            collected: None,
        }
    }
}

fn usage_of(events: &[Event]) -> Option<&Usage> {
    events.iter().rev().find_map(|event| match event {
        Event::Finish { usage, .. } => usage.as_ref(),
        _ => None,
    })
}

fn is_only_usage(sse: &Sse) -> bool {
    sse.data.contains("\"usage\"")
        && serde_json::from_str::<Value>(&sse.data).is_ok_and(|chunk| {
            let choices = chunk.get("choices").and_then(Value::as_array);
            choices.is_some_and(Vec::is_empty) && chunk["usage"].is_object()
        })
}

fn number_of(sse: &Sse) -> Option<u64> {
    #[derive(serde::Deserialize)]
    struct Numbered {
        sequence_number: u64,
    }
    let numbered: Numbered = serde_json::from_str(&sse.data).ok()?;
    Some(numbered.sequence_number)
}

fn names_error(sse: &Sse) -> bool {
    let is_error = |name: &str| name == "error" || name.ends_with(".failed");
    if sse.event.as_deref().is_some_and(is_error) {
        return true;
    }
    if !sse.data.contains("error") && !sse.data.contains(".failed") {
        return false;
    }
    serde_json::from_str::<Value>(&sse.data).is_ok_and(|data| {
        let fails = |at: &str| data.pointer(at).is_some_and(|error| !error.is_null());
        fails("/error") || fails("/response/error") || data["type"].as_str().is_some_and(is_error)
    })
}

fn passed_headers(headers: &HeaderMap) -> HeaderMap {
    headers
        .iter()
        .filter(|(name, _)| {
            let name = name.as_str();
            matches!(name, "request-id" | "x-request-id")
                || name.starts_with("x-ratelimit-")
                || name.starts_with("anthropic-ratelimit-")
        })
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

fn chunks(response: reqwest::Response, target: Target) -> BoxStream<'static, Result<Bytes, Error>> {
    response
        .bytes_stream()
        .map(move |chunk| chunk.map_err(|e| upstream::unreachable(&target.config, &e)))
        .boxed()
}

struct Framing {
    array: bool,
    begun: bool,
}

impl Framing {
    fn new(array: bool) -> Self {
        Self {
            array,
            begun: false,
        }
    }

    fn frame(&mut self, sse: &Sse) -> Bytes {
        if !self.array {
            return upstream::encode_sse(sse);
        }
        let joint = if std::mem::replace(&mut self.begun, true) {
            ",\n"
        } else {
            "["
        };
        format!("{joint}{}", sse.data).into()
    }

    fn end(&self) -> Option<Bytes> {
        self.array
            .then(|| if self.begun { "]" } else { "[]" }.into())
    }

    fn keep_alive(&self) -> Bytes {
        Bytes::from_static(if self.array {
            b"\n"
        } else {
            b": keep-alive\n\n"
        })
    }
}

struct Relay {
    app: App,
    target: Target,
    secrets: Vec<String>,
    chunks: Option<BoxStream<'static, Result<Bytes, Error>>>,
    decoder: SseDecoder,
    reader: Box<dyn StreamReader>,
    writer: Box<dyn StreamWriter>,
    passing: bool,
    hide_usage: bool,
    framing: Framing,
    held: Vec<u8>,
    kept: usize,
    last_number: Option<u64>,
    out: VecDeque<Bytes>,
    last_chunk: Instant,
    begun: bool,
    done: bool,
    finished: bool,
    closed: bool,
    failed_early: Option<Error>,
    collected: Option<Vec<Event>>,
}

impl Relay {
    async fn next(&mut self) -> Option<Bytes> {
        loop {
            if let Some(bytes) = self.out.pop_front() {
                return Some(bytes);
            }
            if self.closed {
                return None;
            }
            let quiet = self.app.limits.keep_alive;
            if timeout(quiet, self.wait()).await.is_err() {
                return Some(self.framing.keep_alive());
            }
        }
    }

    async fn wait(&mut self) {
        let Some(chunks) = &mut self.chunks else {
            self.close();
            return;
        };
        let patience = if self.finished {
            AFTER_FINISH_WAIT
        } else {
            self.app.limits.silence
        };
        let step = tokio::select! {
            biased;
            chunk = chunks.next() => chunk,
            () = self.app.stopped() => Some(Err(stopping())),
            () = sleep_until(self.last_chunk + patience) => {
                Some(Err(upstream::silent(&self.target.config)))
            }
        };
        self.last_chunk = Instant::now();
        match step {
            Some(Ok(bytes)) => self.take(bytes),
            Some(Err(error)) => {
                self.fail(error);
                self.close();
            }
            None => {
                if let Some(sse) = self.decoder.finish() {
                    self.read(&sse, Bytes::from_static(b"\n\n"));
                }
                self.conclude();
                self.close();
            }
        }
    }

    fn take(&mut self, mut bytes: Bytes) {
        if !self.begun || !self.passing {
            self.kept += bytes.len();
            if self.kept > self.app.limits.body {
                let message = format!("The answer from {} is too large.", self.target.config.name);
                self.fail(Error::new(502, "answer_too_large", message));
                self.close();
                return;
            }
        }
        loop {
            match self.decoder.next(&bytes) {
                Ok(Some((sse, used))) => {
                    let raw = bytes.split_to(used);
                    self.read(&sse, raw);
                }
                Ok(None) => break,
                Err(error) => {
                    self.fail(error);
                    self.close();
                }
            }
            if self.closed {
                return;
            }
        }
        if !self.passing || self.framing.array {
            return;
        }
        if self.decoder.at_boundary() {
            let bytes = self.release(bytes);
            self.out
                .extend(Some(bytes).filter(|bytes| !bytes.is_empty()));
        } else {
            self.held.extend_from_slice(&bytes);
        }
    }

    fn release(&mut self, bytes: Bytes) -> Bytes {
        if self.held.is_empty() {
            return bytes;
        }
        let mut held = std::mem::take(&mut self.held);
        held.extend_from_slice(&bytes);
        held.into()
    }

    fn read(&mut self, sse: &Sse, raw: Bytes) {
        let raw = self.release(raw);
        let events = self.reader.read(sse);
        if self.passing && self.target.format == Format::OpenaiResponses {
            self.last_number = number_of(sse).or(self.last_number);
        }
        if self.passing && !(self.hide_usage && is_only_usage(sse)) {
            let bytes = if self.framing.array {
                self.framing.frame(sse)
            } else {
                raw
            };
            let failed = events.iter().any(|event| matches!(event, Event::Error(_)));
            self.out.push_back(if failed || names_error(sse) {
                let text = String::from_utf8_lossy(&bytes);
                upstream::redact(&text, &self.secrets).into()
            } else {
                bytes
            });
        }
        for event in events {
            self.observe(event);
        }
        if sse.data == DONE {
            self.done = true;
            self.conclude();
        }
        self.begun = true;
    }

    fn replay(&mut self, events: Vec<Event>) {
        self.passing = false;
        self.begun = true;
        for event in events {
            self.observe(event);
        }
        self.conclude();
        self.close();
    }

    fn observe(&mut self, event: Event) {
        if self.finished {
            return;
        }
        match event {
            Event::Error(error) if self.passing && self.begun => {
                self.finished = true;
                self.count_failure(error);
            }
            Event::Error(error) => self.fail(error),
            event => {
                if let Event::Finish { usage, .. } = &event {
                    self.finished = true;
                    if let Some(usage) = usage {
                        self.app.count_usage(&self.target, usage);
                    }
                }
                if let Some(collected) = &mut self.collected {
                    collected.push(event);
                } else if !self.passing {
                    self.write(&event);
                } else if matches!(event, Event::Start { .. }) {
                    self.writer.write(&event);
                }
            }
        }
    }

    fn conclude(&mut self) {
        let complete = self.done && self.passing;
        for event in self.reader.end() {
            match event {
                Event::Error(_) if complete => {}
                Event::Error(error) => self.fail(error),
                event => self.observe(event),
            }
        }
        if complete {
            self.finished = true;
        }
        let message = format!("{} ended its answer early.", self.target.config.name);
        self.fail(Error::new(502, "answer_cut_short", message));
    }

    fn write(&mut self, event: &Event) {
        for mut sse in self.writer.write(event) {
            if let Some(last) = self.last_number.take()
                && let Ok(mut data) = serde_json::from_str::<Value>(&sse.data)
            {
                let number = last.saturating_add(1);
                data["sequence_number"] = number.into();
                self.last_number = Some(number);
                sse.data = data.to_string();
            }
            let bytes = self.framing.frame(&sse);
            self.out.push_back(bytes);
        }
    }

    fn fail(&mut self, error: Error) {
        if self.finished {
            return;
        }
        self.finished = true;
        if !self.begun || self.collected.is_some() {
            self.failed_early = Some(error);
            self.close();
            return;
        }
        let error = self.count_failure(error);
        self.write(&Event::Error(error));
    }

    fn count_failure(&mut self, mut error: Error) -> Error {
        redact_error(&mut error, &self.secrets);
        self.app.count_failure(&self.target.provider, &error);
        error
    }

    fn close(&mut self) {
        self.chunks = None;
        if !std::mem::replace(&mut self.closed, true) {
            self.out.extend(self.framing.end());
        }
    }
}

enum Stage {
    Waiting(BoxFuture<'static, Result<Answer, Failure>>),
    Relaying(Box<Relay>),
    Closing(VecDeque<Bytes>),
}

struct Outlet {
    app: App,
    call: Arc<Call>,
    framing: Framing,
    stage: Stage,
}

impl Outlet {
    async fn next(&mut self) -> Option<Bytes> {
        loop {
            let work = match &mut self.stage {
                Stage::Relaying(relay) => return relay.next().await,
                Stage::Closing(rest) => return rest.pop_front(),
                Stage::Waiting(work) => work,
            };
            let result = tokio::select! {
                result = work => result,
                () = self.app.stopped() => Err(stopping().into()),
                () = sleep(self.app.limits.keep_alive) => return Some(self.framing.keep_alive()),
            };
            self.stage = match result {
                Ok(Answer::Stream(_, relay)) => Stage::Relaying(relay),
                Ok(Answer::Whole(_, body)) => Stage::Closing([body].into()),
                Err(failure) => {
                    let request = Request {
                        model: self.call.model.clone(),
                        stream: true,
                        ..Request::default()
                    };
                    let mut writer = self.call.codec.stream_writer(&request);
                    let events = writer.write(&Event::Error(failure.error));
                    let frames = events.iter().map(|sse| self.framing.frame(sse));
                    let mut frames: VecDeque<_> = frames.collect();
                    frames.extend(self.framing.end());
                    Stage::Closing(frames)
                }
            };
        }
    }
}
