# Developing provider-soup

How the program works inside. [AGENTS.md](AGENTS.md) has the rules for changing it.

provider-soup is one local program that gives a client a single API for every model provider. A client asks for `provider/model`, in the API format it already speaks, and gets the answer in that format. It is a separate program: it does not depend on Borril's crates, and Borril does not link it.

## How a request flows

1. `server.rs` accepts it on the socket or the web address and picks the client's `Codec` from the path.
2. `router.rs` turns the model name into one or more targets, in the order to try them.
3. `upstream.rs` adds credentials and the provider's rules, sends it, and reads the answer.
4. The client's codec writes the answer back, streamed or whole.

When the client and the provider speak the same format, the body and the stream pass through without conversion, apart from the model name, the provider's `[request]` rules and usage counting, so no field is lost. Two things may be taken out: signatures from another format, and the usage chunk of a chat stream when the client did not ask for one. Otherwise both sides go through `ir.rs`.

## Session IDs

Some providers route the requests of one conversation to the same place, and OpenCode Go refuses a request that doesn't say which conversation it belongs to. `session_header` in a provider's file names the header it wants this in. `session.rs` fills it in, and no other provider gets it:

1. `x-opencode-session` from the client is passed on as it is, to every provider.
2. Else the client's own session: the headers of Claude Code, Codex, DeepSeek Harness, OpenCode and Borril (`x-session-id`), then `prompt_cache_key` in the body.
3. Else how the conversation begins: its instructions and everything before the first answer. This is the same for every turn, retry and API format. It changes when a client shortens the beginning of a conversation, and two conversations that begin alike share it.

What comes from 2 and 3 is sent as a hash, because a client's ID can hold a name.

## The socket and the web address

Exactly one server runs for each settings folder: it holds a lock on `server.json` there, which records its process and its socket. It always listens on a Unix socket and, when asked, on a web address, `127.0.0.1:8790` or another port. Both serve the same HTTP API.

- The socket is `run/provider-soup.sock` in the settings folder. When that path is longer than 100 bytes, it is `/tmp/provider-soup-<user ID>/<hash>.sock` instead, where the hash is the FNV-1a 64 of the long path in 16 hexadecimal digits. Nothing in the environment but the settings folder changes it.
- Its folder is 0700 and belongs to the user, the socket is 0600, and every connection must come from the same user ID. So the Host, Origin and Sec-Fetch checks apply only to the web address.
- A socket file is replaced only by the server that holds the lock, and only when nobody accepts connections on it.
- `/control/web` exists only on the socket: `GET` gives `{"url"}`, `PUT` with `{"port"}` opens the web address and gives `{"url", "opened"}`, and `DELETE` closes it and gives `{"closed"}`. Running answers continue. An address that is already open stays as it is.
- `start --no-web`, which Borril runs, opens no web address and leaves an open one alone. It returns once the socket answers. Starting twice at once leaves one server, and both succeed.
- A background server without a web address stops after 30 minutes without an open connection (`Limits::idle`). Its counters are lost then. A client starts it again when the socket is missing, refuses the connection or closes it before any answer.
- Servers from before the socket hold a lock on `server-<port>.json`. `status` calls them outdated, and `start` stops them, lets running answers finish, and takes over their port.

## The service

`enable` writes a systemd user unit, `~/.config/systemd/user/provider-soup.service`, or a launchd agent, `~/Library/LaunchAgents/com.borril.provider-soup.plist`, which runs `serve`. `service.rs` writes the file and calls `systemctl --user` or `launchctl`; `cli.rs` decides when.

- **Whose file it is.** A file without provider-soup's first comment is never changed or deleted. Nor is one with another `PROVIDER_SOUP_HOME`: that service belongs to another settings folder, and to this one it is off.
- **One server.** `enable` holds the same lock as `start`, writes the file, stops the running server, starts the service and waits until its socket answers. If that fails it puts the previous file back, or removes the new one.
- **Restarts.** The manager starts it again only after it exits with a failure. SIGTERM makes `serve` exit with 0, so `stop` holds until the next login or `start`. systemd gives up after 5 failures within a minute. When it stops the service, running answers have 30 seconds to finish.
- **`start` with the service on** starts the service. Only when the manager can't be reached does it start a background server.
- **The program's path** is the one the user ran, with its symbolic links, so that it survives an update.
- **No key is ever written to the file.** It holds `PROVIDER_SOUP_HOME`, and `PROVIDER_SOUP_KEY_STORE` when that is set.
- The service has no idle limit, because it runs `serve` without `--background`.

The tests put a fake `systemctl` or `launchctl` first in `PATH`. Never run `enable` from a build with your own home folder.

## Providers are data

Each provider is one folder, `providers/<id>/`, holding one `provider.toml`. `src/config.rs` defines the format and is the reference for it. Users add or replace providers with the same layout in `~/.config/provider-soup/providers/`. A provider never needs Rust code unless it has its own API format or sign-in.

## Model lists

A list leaves out models that cannot answer a conversation, such as those for embeddings, speech or images. The provider's own list decides by type, task, tags, input and output kinds, or methods; then models.dev; then a clear word in the name, such as `embedding` or `whisper`. When none of them says so, the model stays. A model in the provider's file is always listed, and `provider/model` is sent whether the model is listed or not.

## Prices

Prices are US dollars per million tokens. The first source that gives both an input and an output price wins, and its name is the `source` clients see:

1. `file`: `price` of a model in the provider's file.
2. `provider`: the provider's own list, read as `[models.prices]` says. When models.dev has the same input and output price, it fills in the cache prices the list lacks.
3. `models.dev`: the entry for the provider named by `models_dev`.
4. `local`: zero for `kind = "local"`, except for models that a local server runs in the cloud.

Without any of these the price is unknown and left out. Never guess one, and never show an unknown price as zero.

```toml
[models]
list_path = "/models"
models_dev = "openrouter"                # the provider's ID on models.dev

[models.prices]                          # JSON pointers into one entry of the list
per_tokens = 1                           # what a listed price is for: 1, 1000 or 1000000 tokens
input = "/pricing/prompt"
output = "/pricing/completion"
cache_read = "/pricing/input_cache_read"           # optional, like the two below
cache_write = "/pricing/input_cache_write"
long_context = ["/pricing/overrides/0/min_prompt_tokens"]   # hold something only when long prompts cost more

[[models.known]]
id = "example"
price = { input = 0.25, output = 2.0, cache_read = 0.025, long_context = true }
```

Listed prices may be numbers or text, with or without `$`. Negative and unreadable ones are unknown, and so is a cache price of zero next to a paid input price. Describe only lists in US dollars, and only prices that all use the same unit.

A model ID must match models.dev exactly, apart from upper and lower case. An ID that ends in a date also matches the same ID without it, unless some provider on models.dev sells that model at another price under a dated ID.

`data/prices.json` is the part of models.dev built into the program. After adding a `models_dev`, and before a release, update it with `scripts/update-prices.py`. The script and `Catalog::from_models_dev` follow the same rules; change both.

While the server runs and a connected provider has a `models_dev`, it fetches `https://models.dev/api.json` at most once a day and keeps the result in `prices.json` next to the user's files. The request says nothing about the user or their providers, nothing waits for it, and a failure keeps the old prices. `price_updates = false` in `config.toml` turns it off. `PROVIDER_SOUP_PRICES_URL` replaces the address; tests must set it, or `App::catalog_url`, to a local one.

## The user's files

Both are in the folder `paths::config_dir()` returns, next to `providers/`.

- `credentials.toml` holds keys and values. Change it only through `Credentials`. A provider that needs no key, or whose key is optional, is connected only once the user connects it: `connect` stores an empty entry for it, `set_key` and `set_variable` count too, and `remove` undoes all of them. A request that names an unconnected local provider is still tried.
  - Each entry records the address it was given for: `base_url` with its placeholders and their defaults, plus the name of the key's header. It is used only while the provider's file says the same; otherwise the provider is not connected and the error asks the user to connect again. An entry without an address, from an older version, belongs to the built-in file.
  - A provider from the user's folder gets values from the environment only once the user connected it, so a new file cannot pick up a key by naming its variable.
  - The file is made private (0600) whenever it is read.
  - Secrets, which are keys and the variables whose name says so (`upstream::is_secret`), are in the keychain where there is one. See [The keychain](#the-keychain).
- `config.toml` is written by hand and optional. `router::Settings` reads it for every request, so edits need no restart. A mistake in it stops `serve` from starting. A mistake made later leaves the last settings in use, and `settings_problem` says what is wrong.

```toml
hosts = ["soup.lan"]                     # names clients may use besides localhost and IP addresses
price_updates = false                    # do not fetch prices from models.dev; true when left out

[aliases]
fast = ["groq/x", "cerebras/y"]          # tried in order
smart = "anthropic/z"
```

An alias moves on to its next model only after an error worth retrying, and only before any output was sent. Entries whose provider is not connected are skipped while another one is.

### The keychain

`keychain.rs` reaches the keychain through the `keyring` crate, one thread per call with a time limit. `credentials.toml` holds only the name of an entry: `keychain_key`, and `keychain_variables` for secret variables.

- **A new name for every save.** An entry is `<provider> <random>` and never changes, so a running server that sees another name in the file knows that the key is new.
- **Nothing is lost or left behind.** A new name is first noted in `keychain_leftovers`, then the entry is written and read back, and only then does the file use it, without the plain key if there was one. Everything in `keychain_leftovers` is deleted from the keychain by the next change. An entry that could not be deleted stays there, and `disconnect` says so.
- **The file is the fallback only when no keychain can be used here** (`Trouble::is_lasting`). One that is locked or slow is an error, so that a key never lands in plain text because the user dismissed a prompt. On Linux the Secret Service reports a dismissed prompt like one it could not show, so `keychain.rs` tells them apart by whether `WAYLAND_DISPLAY` or `DISPLAY` is set. A Secret Service without a default keyring counts as no keychain, because `keyring` can't create one.
- **Moving is quiet.** A locked keychain is asked once per start of the server. The keys stay in the file, and the log gets one line. `keep_in` records that the user chose a place, and `move_to_keychain`, which `serve` runs in the background, leaves those keys alone.
- **Reading.** `Credentials::load` asks for each entry once, on one thread, and keeps it in memory. A request loads its provider's key before anything else, and waits for `Limits::keychain` at most. `is_connected` doesn't need the key itself, so a locked keychain is reported as locked and not as a provider that isn't connected. After a failure the keychain is asked again two seconds later at the earliest.
- **The service name** is `borril-provider-soup`. Borril refuses agent commands that ask a keychain for a service with `borril` in its name, also in versions that don't know about these entries. Keep `borril` in it.

`Credentials::open` alone never touches a keychain, so tests of the library are safe. A test that runs the program must set `PROVIDER_SOUP_KEY_STORE=file`.

## Interfaces between the parts

```rust
// credentials.rs: one TOML file, created with mode 0600 and replaced atomically
Credentials::open(path: PathBuf) -> Result<Credentials, Error>   // Clone + Send + Sync
fn for_registry(self, registry: &Registry) -> Credentials                // needed before storing anything; App::new does it too
fn offered_key(&self, id: &str, config: &ProviderConfig) -> Option<String>   // what connecting would use; offered_variable likewise
fn address_changed(&self, id: &str, config: &ProviderConfig) -> bool     // stored for another address, so not used
fn with_keychain(self, keychain: Arc<dyn Keychain>) -> Credentials       // without it, the keychain is never touched
fn usual_place(&self) -> Result<Place, Trouble>                          // keychain, or file when there is none
fn saving_in(self, place: Place, chose: bool) -> Credentials             // where set_key and set_variable save secrets
fn move_to_keychain(&self) -> Result<usize, Error>
async fn load(&self, id: &str, config: &ProviderConfig, wait: Duration) -> Result<(), Error>   // before key and variable
fn place(&self, id: &str, config: &ProviderConfig) -> Option<Place>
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
struct Model { provider, id, name, context_window, max_output_tokens, price, price_source }   // Serialize; id is "provider/model"
async fn list(state: &App, refresh: bool) -> Vec<Model>
async fn list_soon(app: &App, wait: Duration) -> Vec<Model>              // what is known after `wait`; the rest keeps loading
fn failures(app: &App) -> BTreeMap<String, Error>                        // providers whose last list failed

// prices.rs
fn costs(app: &App) -> BTreeMap<String, Cost>                            // estimated cost so far, by provider ID
struct Cost { dollars, unpriced_tokens, starting_prices }                // tokens without a price, and whether long prompts may cost more

// router.rs
fn settings_problem(app: &App) -> Option<Error>                          // what is wrong with config.toml now

// server.rs
struct App { registry, credentials, client, .. }                         // Clone, cheap
fn App::new(registry: Registry, credentials: Credentials) -> App
struct Listening { socket: Option<Socket>, web: Option<TcpListener> }    // made from either one with into()
async fn serve(on: impl Into<Listening>, app: App, shutdown: impl Future<Output = ()>) -> std::io::Result<()>

// socket.rs
fn path(home: &Path) -> std::io::Result<PathBuf>                         // where the server of a settings folder listens
async fn Socket::bind(path: &Path) -> std::io::Result<Socket>

// dashboard.rs
fn page(app: &App, models: &[Model]) -> String                           // HTML for GET /
```

HTTP API: `POST /v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` (only for providers with the Anthropic API), `/v1beta/models/{model}:generateContent` and `:streamGenerateContent`; `GET /v1/models`, `/v1/models/{id}`, `/v1beta/models`, `/v1beta/models/{id}`, `/health`, `/`. `GET /v1/models` also has `"unavailable": [{"provider", "message"}]` when a provider could not list its models. It and `GET /v1/models/{id}` give a model with a known price `"pricing": {"input", "output", "cache_read", "cache_write", "long_context", "source"}`, without the parts that are unknown; `long_context` is there only when true. The Gemini calls also work under `/v1`. A client that sends `x-goog-api-client` or `x-goog-api-key` gets models and errors in Gemini's shape there.

Commands: `provider-soup providers [--json]`, `connect [PROVIDER]`, `disconnect PROVIDER`, `models [--json]`, `serve [--port N | --no-web]`, `start [--port N | --no-web]`, `enable [--port N | --no-web]`, `disable`, `close`, `stop`, `status [--json]`, `completions SHELL`. The completion scripts hold the providers' IDs of the moment they were printed. `status --json` prints `{"running": bool, "at_login": bool, "outdated": bool, "socket": "/home/ada/.config/provider-soup/run/provider-soup.sock", "url": "http://127.0.0.1:8790/v1", "version": "0.1.0", "providers": [{"id", "name", "connected", "key_from", "key_in"}]}`. `key_from` names the environment variable the key comes from, and `key_in` is `keychain`, `file` or null. `at_login` is true when the service of this settings folder is on.
