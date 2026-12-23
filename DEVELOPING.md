# Developing provider-soup

provider-soup is one local program that gives a client a single API for every model provider. A client asks for `provider/model`, in the API format it already speaks, and gets the answer in that format. It is a separate program: it does not depend on Borril's crates, and Borril does not link it.

## How a request flows

1. `server.rs` accepts it on `127.0.0.1:8790` and picks the client's `Codec` from the path.
2. `router.rs` turns the model name into one or more targets, in the order to try them.
3. `upstream.rs` adds credentials and the provider's rules, sends it, and reads the answer.
4. The client's codec writes the answer back, streamed or whole.

When the client and the provider speak the same format, the body and the stream pass through without conversion, apart from the model name, the provider's `[request]` rules and usage counting, so no field is lost. Two things may be taken out: signatures from another format, and the usage chunk of a chat stream when the client did not ask for one. Otherwise both sides go through `ir.rs`.

## Providers are data

Each provider is one folder, `providers/<id>/`, holding one `provider.toml`. `src/config.rs` defines the format and is the reference for it. Users add or replace providers with the same layout in `~/.config/provider-soup/providers/`. A provider never needs Rust code unless it has its own API format or sign-in.

## The user's files

Both are in the folder `paths::config_dir()` returns, next to `providers/`.

- `credentials.toml` holds keys and values. Change it only through `Credentials`. A provider that needs no key, or whose key is optional, is connected only once the user connects it: `connect` stores an empty entry for it, `set_key` and `set_variable` count too, and `remove` undoes all of them. A request that names an unconnected local provider is still tried.
  - Each entry records the address it was given for: `base_url` with its placeholders and their defaults, plus the name of the key's header. It is used only while the provider's file says the same; otherwise the provider is not connected and the error asks the user to connect again. An entry without an address, from an older version, belongs to the built-in file.
  - A provider from the user's folder gets values from the environment only once the user connected it, so a new file cannot pick up a key by naming its variable.
  - The file is made private (0600) whenever it is read.
- `config.toml` is written by hand and optional. `router::Settings` reads it for every request, so edits need no restart. A mistake in it stops `serve` from starting. A mistake made later leaves the last settings in use, and `settings_problem` says what is wrong.

```toml
hosts = ["soup.lan"]                     # names clients may use besides localhost and IP addresses

[aliases]
fast = ["groq/x", "cerebras/y"]          # tried in order
smart = "anthropic/z"
```

An alias moves on to its next model only after an error worth retrying, and only before any output was sent. Entries whose provider is not connected are skipped while another one is.

## Who owns what

| Files | Contents |
| --- | --- |
| `src/config.rs`, `registry.rs`, `ir.rs`, `error.rs`, `format.rs`, `lib.rs`, `build.rs`, `Cargo.toml` | Shared foundation. Ask before changing it. |
| `src/format/openai_chat.rs` | `pub struct OpenaiChat;` and its `Codec` |
| `src/format/openai_responses.rs` | `pub struct OpenaiResponses;` and its `Codec` |
| `src/format/anthropic.rs` | `pub struct AnthropicMessages;` and its `Codec` |
| `src/format/gemini.rs` | `pub struct Gemini;` and its `Codec` |
| `src/paths.rs`, `credentials.rs`, `upstream.rs`, `router.rs`, `models.rs`, `server.rs` | The running proxy |
| `src/cli.rs`, `main.rs`, `dashboard.rs` | Commands and the web page |
| `providers/` | Provider files |

Each file has tests in `tests/<name>.rs`.

## Interfaces between the parts

```rust
// credentials.rs: one TOML file, created with mode 0600 and replaced atomically
Credentials::open(path: PathBuf) -> Result<Credentials, Error>   // Clone + Send + Sync
fn for_registry(self, registry: &Registry) -> Credentials                // needed before storing anything; App::new does it too
fn offered_key(&self, id: &str, config: &ProviderConfig) -> Option<String>   // what connecting would use; offered_variable likewise
fn address_changed(&self, id: &str, config: &ProviderConfig) -> bool     // stored for another address, so not used
fn key(&self, id: &str, config: &ProviderConfig) -> Option<String>       // stored key, else env
fn variable(&self, id: &str, name: &str, config: &ProviderConfig) -> Option<String>
fn set_key(&self, id: &str, key: &str) -> Result<(), Error>
fn set_variable(&self, id: &str, name: &str, value: &str) -> Result<(), Error>
fn connect(&self, id: &str) -> Result<(), Error>                         // for providers that need no key
fn remove(&self, id: &str) -> Result<bool, Error>
fn is_connected(&self, id: &str, config: &ProviderConfig) -> bool        // connected by the user, and nothing is missing

// paths.rs
fn config_dir() -> Option<PathBuf>   // PROVIDER_SOUP_HOME, else XDG_CONFIG_HOME/provider-soup, else ~/.config/provider-soup

// models.rs: cached lists of the connected providers' models
struct Model { provider, id, name, context_window, max_output_tokens }   // Serialize; id is "provider/model"
async fn list(state: &App, refresh: bool) -> Vec<Model>
async fn list_soon(app: &App, wait: Duration) -> Vec<Model>              // what is known after `wait`; the rest keeps loading
fn failures(app: &App) -> BTreeMap<String, Error>                        // providers whose last list failed

// router.rs
fn settings_problem(app: &App) -> Option<Error>                          // what is wrong with config.toml now

// server.rs
struct App { registry, credentials, client, .. }                         // Clone, cheap
fn App::new(registry: Registry, credentials: Credentials) -> App
async fn serve(listener: tokio::net::TcpListener, app: App, shutdown: impl Future<Output = ()>) -> std::io::Result<()>

// dashboard.rs
fn page(app: &App, models: &[Model]) -> String                           // HTML for GET /
```

HTTP API: `POST /v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` (only for providers with the Anthropic API), `/v1beta/models/{model}:generateContent` and `:streamGenerateContent`; `GET /v1/models`, `/v1/models/{id}`, `/v1beta/models`, `/v1beta/models/{id}`, `/health`, `/`. `GET /v1/models` also has `"unavailable": [{"provider", "message"}]` when a provider could not list its models. The Gemini calls also work under `/v1`. A client that sends `x-goog-api-client` or `x-goog-api-key` gets models and errors in Gemini's shape there.

Commands: `provider-soup providers [--json]`, `connect [PROVIDER]`, `disconnect PROVIDER`, `models [--json]`, `serve [--port N]`, `start`, `stop`, `status [--json]`. `status --json` prints `{"running": bool, "url": "http://127.0.0.1:8790/v1", "version": "0.1.0", "providers": [{"id", "name", "connected"}]}`.

## Rules

- Never call a model with a real key, and never read or change the user's real credentials or config. Test with local mock servers on port 0 and with `PROVIDER_SOUP_HOME` pointing at a temporary folder. Do not touch ports 8787 and 8788.
- A key never appears in a log, an error, a page or a command's output.
- Requests carry only the user's own credentials, through a provider's documented API. No shared keys, no posing as another client, no getting around a provider's limits.
- Refuse any request whose `Host` is not localhost, an IP address or the configured name, and any `POST` whose `Origin` is a web page other than our own. Refuse any request whose `Sec-Fetch-Site` is `cross-site` or `same-site`, except opening `/` as a page. Never send permissive CORS headers. Listen on loopback by default.
- Pass a provider's status, message and `Retry-After` through. Never turn a permanent error into one clients retry.
- No `unsafe`, no `unwrap` on input from outside, no implementation comments. Public items get a `///` line saying what they do for the caller.
- Do not name or compare with other proxy or router projects anywhere in the project.
- Plain, short wording in everything a user reads.

## Working in parallel

Several agents share this folder and its `target/`. Edit only the files you own, with your edit tools rather than shell scripts. Someone else's half-finished file can break the build for a moment: wait and try again, and do not fix it. Build with `-j 2`. Run your own tests with `cargo test -j 2 --test <name>`. Do not commit, push, stash, reset, clean or switch branches. Stop only processes you started. The disk is nearly full, so make no extra build folders.
