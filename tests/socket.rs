use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::post};
use futures::StreamExt;
use provider_soup::config::ProviderConfig;
use provider_soup::credentials::Credentials;
use provider_soup::registry::Registry;
use provider_soup::server::{App, serve};
use provider_soup::socket::{self, Socket};
use reqwest::Method;
use serde_json::{Value, json};
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream, UnixListener, UnixStream};
use tokio::sync::{Mutex, Notify, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};

const CHUNK: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
const END: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("soup-sock-{}-{next}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn socket(&self) -> PathBuf {
        socket::path(&self.0).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type Answers = Arc<Mutex<mpsc::UnboundedReceiver<Bytes>>>;

struct Provider {
    url: String,
    say: mpsc::UnboundedSender<Bytes>,
    left: Arc<Notify>,
}

struct Leaving(Arc<Notify>);

impl Drop for Leaving {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

impl Provider {
    async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (say, heard) = mpsc::unbounded_channel();
        let left = Arc::new(Notify::new());
        let answer = async |State((heard, left)): State<(Answers, Arc<Notify>)>| -> Response {
            let heard = heard.lock_owned().await;
            let start = (heard, Leaving(left));
            let chunks = futures::stream::unfold(start, |(mut heard, leaving)| async {
                let chunk = heard.recv().await?;
                Some((Ok::<_, std::io::Error>(chunk), (heard, leaving)))
            });
            let headers = [(CONTENT_TYPE, "text/event-stream")];
            (headers, Body::from_stream(chunks)).into_response()
        };
        let routes = Router::new()
            .route("/chat/completions", post(answer))
            .with_state((Arc::new(Mutex::new(heard)), left.clone()));
        tokio::spawn(async move { axum::serve(listener, routes).await });
        Self { url, say, left }
    }

    fn say(&self, text: &'static str) {
        self.say.send(Bytes::from_static(text.as_bytes())).unwrap();
    }
}

struct Soup {
    folder: Folder,
    client: reqwest::Client,
    stop: Option<oneshot::Sender<()>>,
    running: JoinHandle<std::io::Result<()>>,
}

impl Drop for Soup {
    fn drop(&mut self) {
        self.running.abort();
    }
}

impl Soup {
    async fn new(provider: &Provider, idle: Option<Duration>) -> Self {
        let folder = Folder::new();
        let text = format!(
            "name = \"T\"\nkind = \"local\"\nwebsite = \"w\"\ndocs = \"d\"\nformat = \"openai_chat\"\nbase_url = \"{}\"\nauth = {{ type = \"none\" }}\n[[models.known]]\nid = \"m\"\n",
            provider.url
        );
        let mut registry = Registry::default();
        registry.insert("p", ProviderConfig::parse("p", &text).unwrap());
        let credentials = Credentials::open(folder.0.join("credentials.toml")).unwrap();
        let mut app = App::new(registry, credentials);
        app.limits.idle = idle;
        let socket = Socket::bind(&folder.socket()).await.unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let running = tokio::spawn(serve(socket, app, async {
            let _ = stopped.await;
        }));
        let client = reqwest::Client::builder().unix_socket(folder.socket());
        Self {
            client: client.build().unwrap(),
            folder,
            stop: Some(stop),
            running,
        }
    }

    async fn call(&self, method: Method, path: &str, body: Value) -> reqwest::Response {
        let request = self
            .client
            .request(method, format!("http://localhost{path}"))
            .json(&body);
        request.send().await.unwrap()
    }

    async fn web(&self, method: Method, port: u16) -> Value {
        let body = json!({"port": port});
        let answer = self.call(method, "/control/web", body).await;
        answer.json().await.unwrap()
    }

    async fn chat(&self) -> reqwest::Response {
        let body = json!({"model": "p/m", "stream": true, "messages": [{"role": "user", "content": "hi"}]});
        self.call(Method::POST, "/v1/chat/completions", body).await
    }
}

fn mode(path: &Path) -> u32 {
    fs::symlink_metadata(path).unwrap().mode() & 0o777
}

async fn error(path: &Path) -> std::io::Error {
    Socket::bind(path).await.unwrap_err()
}

#[tokio::test]
async fn the_socket_is_private_and_removed() {
    let folder = Folder::new();
    let path = folder.socket();
    assert_eq!(path, folder.0.join("run/provider-soup.sock"));
    let run = path.parent().unwrap();
    fs::create_dir(run).unwrap();
    fs::set_permissions(run, fs::Permissions::from_mode(0o755)).unwrap();
    let socket = Socket::bind(&path).await.unwrap();
    assert_eq!((mode(run), mode(&path)), (0o700, 0o600));
    drop(socket);
    assert!(!path.exists());

    fs::remove_dir(run).unwrap();
    let socket = Socket::bind(&path).await.unwrap();
    assert_eq!(mode(run), 0o700);
    fs::remove_file(&path).unwrap();
    let newer = UnixListener::bind(&path).unwrap();
    drop(socket);
    assert!(path.exists(), "a newer socket was removed");
    drop(newer);
}

#[tokio::test]
async fn only_a_stale_socket_is_replaced() {
    let folder = Folder::new();
    let path = folder.socket();
    let live = Socket::bind(&path).await.unwrap();
    assert_eq!(error(&path).await.kind(), ErrorKind::AddrInUse);
    UnixStream::connect(&path).await.unwrap();
    drop(live);

    drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
    assert!(path.exists());
    drop(Socket::bind(&path).await.unwrap());

    fs::write(&path, "mine").unwrap();
    assert_eq!(error(&path).await.kind(), ErrorKind::AlreadyExists);
    assert_eq!(fs::read_to_string(&path).unwrap(), "mine");
    fs::remove_file(&path).unwrap();

    let run = path.parent().unwrap();
    fs::remove_dir(run).unwrap();
    let elsewhere = folder.0.join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    symlink(&elsewhere, run).unwrap();
    assert_eq!(error(&path).await.kind(), ErrorKind::PermissionDenied);
    assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
}

#[tokio::test]
async fn a_long_path_moves_to_a_short_one() {
    let folder = Folder::new();
    let user = fs::metadata(&folder.0).unwrap().uid();
    let limit = 100 - "/run/provider-soup.sock".len();
    let fits = PathBuf::from(format!("/{}", "a".repeat(limit - 1)));
    assert_eq!(
        socket::path(&fits).unwrap(),
        fits.join("run/provider-soup.sock")
    );
    let long = |letter: &str| PathBuf::from(format!("/{}", letter.repeat(limit)));
    let short = socket::path(&long("a")).unwrap();
    assert_eq!(
        short.parent().unwrap(),
        Path::new(&format!("/tmp/provider-soup-{user}"))
    );
    assert_eq!(short, socket::path(&long("a")).unwrap());
    assert_ne!(short, socket::path(&long("b")).unwrap());
    let name = short.file_stem().unwrap().to_str().unwrap();
    let hash = format!("{}/run/provider-soup.sock", long("a").display())
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    assert_eq!(name, format!("{hash:016x}"));
}

#[tokio::test]
async fn another_user_is_turned_away() {
    let folder = Folder::new();
    let path = folder.socket();
    let socket = Socket::bind(&path).await.unwrap().for_user(u32::MAX - 7);
    let credentials = Credentials::open(folder.0.join("credentials.toml")).unwrap();
    let app = App::new(Registry::default(), credentials);
    let running = tokio::spawn(serve(socket, app, std::future::pending()));
    let client = reqwest::Client::builder().unix_socket(path.as_path());
    let request = client.build().unwrap().get("http://localhost/health");
    let answer = timeout(Duration::from_secs(5), request.send()).await;
    assert!(answer.unwrap().is_err());
    running.abort();
}

#[tokio::test]
async fn answers_stream_and_cancel_over_the_socket() {
    let provider = Provider::new().await;
    let soup = Soup::new(&provider, None).await;
    provider.say(CHUNK);
    let answer = soup.chat().await;
    assert_eq!(answer.status(), 200);
    let mut stream = answer.bytes_stream();
    let first = timeout(Duration::from_secs(5), stream.next()).await;
    assert_eq!(first.unwrap().unwrap().unwrap(), CHUNK.as_bytes());
    let left = provider.left.notified();
    drop(stream);
    timeout(Duration::from_secs(5), left).await.unwrap();
}

#[tokio::test]
async fn a_web_address_opens_and_closes_while_an_answer_runs() {
    let provider = Provider::new().await;
    let soup = Soup::new(&provider, None).await;
    assert_eq!(soup.web(Method::GET, 0).await, json!({"url": null}));
    provider.say(CHUNK);
    let mut stream = soup.chat().await.bytes_stream();
    stream.next().await.unwrap().unwrap();

    let opened = soup.web(Method::PUT, 0).await;
    assert_eq!(opened["opened"], true);
    let url = opened["url"].as_str().unwrap().to_owned();
    let address = url.trim_start_matches("http://").trim_end_matches("/v1");
    let again = soup.web(Method::PUT, 1).await;
    assert_eq!(again, json!({"url": url, "opened": false}));
    let web = reqwest::Client::new();
    let get = async |path: &str, host: &str| {
        let request = web.get(format!("http://{address}{path}"));
        let answer = request.header("host", host).send().await.unwrap();
        answer.status().as_u16()
    };
    assert_eq!(get("/health", address).await, 200);
    assert_eq!(get("/health", "evil.example").await, 403);
    assert_eq!(get("/control/web", address).await, 404);
    assert_eq!(
        soup.web(Method::DELETE, 0).await,
        json!({"closed": true}),
        "while a connection to it is still open"
    );
    assert_eq!(soup.web(Method::DELETE, 0).await, json!({"closed": false}));
    let begun = Instant::now();
    while TcpStream::connect(address).await.is_ok() {
        assert!(begun.elapsed() < Duration::from_secs(5));
        sleep(Duration::from_millis(10)).await;
    }

    let reopened = soup.web(Method::PUT, 0).await;
    assert_eq!(reopened["opened"], true);
    provider.say(END);
    let mut rest = Vec::new();
    while let Some(chunk) = stream.next().await {
        rest.extend_from_slice(&chunk.unwrap());
        if rest.ends_with(b"[DONE]\n\n") {
            break;
        }
    }
    assert_eq!(rest, END.as_bytes());
}

#[tokio::test]
async fn a_taken_port_is_explained_and_changes_nothing() {
    let provider = Provider::new().await;
    let soup = Soup::new(&provider, None).await;
    let taken = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = taken.local_addr().unwrap().port();
    let body = json!({"port": port});
    let answer = soup.call(Method::PUT, "/control/web", body).await;
    assert_eq!(answer.status(), 409);
    let answer: Value = answer.json().await.unwrap();
    let message = answer["error"]["message"].as_str().unwrap();
    assert!(message.contains(&format!("Port {port} is already in use")));
    assert_eq!(soup.web(Method::GET, 0).await, json!({"url": null}));
}

#[tokio::test]
async fn the_socket_does_not_ask_where_a_request_comes_from() {
    let provider = Provider::new().await;
    let soup = Soup::new(&provider, None).await;
    for host in ["localhost", "provider-soup", "x.example:99"] {
        let request = soup
            .client
            .post("http://localhost/v1/chat/completions")
            .header("host", host)
            .header("origin", "https://x.example")
            .header("sec-fetch-site", "cross-site");
        let answer = request.body("{}").send().await.unwrap();
        assert_eq!(answer.status(), 400, "{host}");
    }
}

#[tokio::test]
async fn an_unused_server_stops_but_never_while_it_is_needed() {
    let provider = Provider::new().await;
    let limit = Duration::from_millis(200);
    let mut soup = Soup::new(&provider, Some(limit)).await;
    provider.say(CHUNK);
    let mut stream = soup.chat().await.bytes_stream();
    stream.next().await.unwrap().unwrap();
    sleep(limit * 3).await;
    assert!(!soup.running.is_finished(), "an answer was running");
    provider.say(END);
    drop(stream);

    let opened = soup.web(Method::PUT, 0).await;
    assert_eq!(opened["opened"], true);
    soup.client = reqwest::Client::builder()
        .unix_socket(soup.folder.socket())
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    sleep(limit * 3).await;
    assert!(!soup.running.is_finished(), "a web address was open");

    assert_eq!(soup.web(Method::DELETE, 0).await, json!({"closed": true}));
    let stopped = timeout(Duration::from_secs(5), &mut soup.running).await;
    stopped.unwrap().unwrap().unwrap();
    assert!(!soup.folder.socket().exists());
}

#[tokio::test]
async fn a_running_answer_finishes_when_the_server_stops() {
    let provider = Provider::new().await;
    let mut soup = Soup::new(&provider, None).await;
    provider.say(CHUNK);
    let mut stream = soup.chat().await.bytes_stream();
    stream.next().await.unwrap().unwrap();
    soup.stop.take().unwrap().send(()).unwrap();
    let begun = Instant::now();
    while soup.folder.socket().exists() {
        assert!(begun.elapsed() < Duration::from_secs(5));
        sleep(Duration::from_millis(10)).await;
    }
    provider.say(END);
    let mut rest = Vec::new();
    while !rest.ends_with(b"[DONE]\n\n") {
        rest.extend_from_slice(&stream.next().await.unwrap().unwrap());
    }
    drop(stream);
    let stopped = timeout(Duration::from_secs(5), &mut soup.running).await;
    stopped.unwrap().unwrap().unwrap();
}
