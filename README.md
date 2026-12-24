# provider-soup

provider-soup runs on your computer and gives your apps one address for every model provider you use. An app asks for `provider/model` in the API format it already speaks, and gets the answer in that format.

## Install

On Linux or macOS:

```sh
curl -fsSL https://github.com/Tsurgcom/provider-soup/releases/latest/download/install.sh | sh
```

It checks the download and puts `provider-soup` in `~/.local/bin`. Run it again to update. `PROVIDER_SOUP_PREFIX` names another folder and `PROVIDER_SOUP_VERSION` a version. The [releases](https://github.com/Tsurgcom/provider-soup/releases) also have the archives.

To build it instead, with a current [Rust toolchain](https://rustup.rs):

```sh
cargo install --locked --git https://github.com/Tsurgcom/provider-soup
```

The installer sets up Tab completion in bash and fish, also for the providers' names. After building it yourself, `provider-soup completions SHELL` prints the script for `bash`, `elvish`, `fish`, `powershell` or `zsh`:

```sh
provider-soup completions bash > ~/.local/share/bash-completion/completions/provider-soup
provider-soup completions fish > ~/.config/fish/completions/provider-soup.fish
```

zsh has no folder of your own that it reads by itself. Make one:

```sh
mkdir -p ~/.zfunc
provider-soup completions zsh > ~/.zfunc/_provider-soup
```

Then add these lines to `~/.zshrc`, or only the first one, above `compinit`, if it is already there:

```sh
fpath=(~/.zfunc $fpath)
autoload -Uz compinit && compinit
```

## Quick start

Connect a provider. Without a name, `connect` shows a list to choose from.

```sh
provider-soup connect openai
```

It says where to create a key, reads the key without showing it, and checks it by asking for the provider's list of models, which costs nothing. Then start the server and see what you can use:

```sh
provider-soup start
provider-soup models
```

The API is at `http://127.0.0.1:8790/v1`. Open <http://127.0.0.1:8790/> for a page with your providers, their models and an example.

| Command | What it does |
| --- | --- |
| `provider-soup providers` | Lists every provider and whether it is connected |
| `provider-soup connect [PROVIDER]` | Saves a provider's key |
| `provider-soup disconnect PROVIDER` | Forgets it |
| `provider-soup models` | Lists the models of the connected providers and what they cost |
| `provider-soup start`, `stop` | Runs it in the background, and stops it |
| `provider-soup enable`, `disable` | Starts it now and whenever you log in, and undoes both |
| `provider-soup close` | Closes the web address and keeps running for Borril |
| `provider-soup serve` | Runs it in this terminal |
| `provider-soup status` | Shows whether it is running, what is connected and what is wrong |
| `provider-soup completions SHELL` | Prints a script that completes commands with Tab |

`connect` and `disconnect` also take a provider's name. `start`, `enable` and `serve` take `--port N`, or `--no-web` to open no web address. `providers`, `models` and `status` take `--json`. `models --sort price` lists the cheapest input first. Commands exit with 0 for success, 1 for failure, 2 for wrong usage and 130 when you cancel.

In a script, send the key on standard input:

```sh
provider-soup connect openai < key.txt
```

Some providers also need a value such as a server address. Give it with `--set`:

```sh
provider-soup connect ollama --set address=http://127.0.0.1:11434
```

A built-in provider that needs a key also counts as connected when its usual environment variable, such as `OPENAI_API_KEY`, is set where provider-soup runs. `status` names the variable.

### Start it when you log in

```sh
provider-soup enable
```

This sets up a service for your user, without `sudo`: a systemd user unit on Linux, a launchd agent on macOS. It starts provider-soup now and at every login, and again after a crash. It replaces one you started yourself and keeps its port. `provider-soup disable` stops it and removes the service.

- `provider-soup stop` stops it until the next login, or until something starts it. Borril starts it when it needs it.
- On Linux it runs while you are logged in. `loginctl enable-linger` makes it run from startup and after you log out.
- The service doesn't see the variables of your terminal, such as `OPENAI_API_KEY` or `HTTPS_PROXY`. `enable` names each provider whose key comes from one: save that key with `provider-soup connect`.
- There is one service per user. It uses the settings folder that `PROVIDER_SOUP_HOME` named when you ran `enable`.
- Where systemd doesn't run for your user, as in most containers, `enable` changes nothing and says so. Use `provider-soup start` there.

### Where keys are kept

`connect` saves keys in the keychain: the macOS Keychain, or the Secret Service on Linux, which GNOME Keyring, KWallet and KeePassXC provide. When there is no keychain, or it is locked and can't show its password prompt, as on most servers, it saves them in `~/.config/provider-soup/credentials.toml`, which only your user can read, and says so. `status` shows where each key is.

- To choose, add `--store keychain` or `--store file` to `connect`, or set `PROVIDER_SOUP_KEY_STORE` to `keychain` or `file` where provider-soup runs.
- When you don't unlock a locked keychain, `connect` saves nothing and says why. Requests that need a key wait up to 30 seconds for you to unlock it and then fail with an error that says so. The next request after you unlock it works without a restart.
- Keys in the file move to the keychain the next time provider-soup starts and can use it, except those you saved with `--store file`. Version 0.1 can't read them there: if you go back to it, connect your providers again.

## Use it from Borril

[Borril](https://borril.com) starts provider-soup when it needs it and reaches it through a private socket that only your user can open, so no web address is open. To open the page or connect other apps, run `provider-soup start`: the same server opens the address, and running answers continue. `provider-soup close` closes it again.

Only one server runs for each settings folder. In the background and without a web address, it stops after 30 minutes without use, and Borril starts it again. `start` replaces a server of the older version that had no socket, and keeps its address and your keys.

## Connect an app

Set the app's base URL. If it insists on a key, type anything: provider-soup ignores it and uses the one you saved.

| The app speaks | Base URL |
| --- | --- |
| OpenAI Chat Completions or Responses | `http://127.0.0.1:8790/v1` |
| Anthropic Messages | `http://127.0.0.1:8790` |
| Google Gemini | `http://127.0.0.1:8790` |

Any format reaches any provider. Replace the model with one from `provider-soup models`.

Chat Completions:

```sh
curl http://127.0.0.1:8790/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "openai/gpt-5-mini", "messages": [{"role": "user", "content": "Hello"}]}'
```

Responses:

```sh
curl http://127.0.0.1:8790/v1/responses \
  -H 'content-type: application/json' \
  -d '{"model": "openai/gpt-5-mini", "input": "Hello"}'
```

Messages:

```sh
curl http://127.0.0.1:8790/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model": "openai/gpt-5-mini", "max_tokens": 1024, "messages": [{"role": "user", "content": "Hello"}]}'
```

Gemini:

```sh
curl http://127.0.0.1:8790/v1beta/models/openai/gpt-5-mini:generateContent \
  -H 'content-type: application/json' \
  -d '{"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}'
```

`GET /v1/models` lists the models. The provider's name can be left out when only one connected provider has the model.

## Aliases and fallbacks

Name your own models in `~/.config/provider-soup/config.toml`:

```toml
[aliases]
smart = "anthropic/claude-sonnet-4-5"
fast = ["groq/openai/gpt-oss-20b", "cerebras/gpt-oss-120b"]
```

Apps can then ask for `smart` or `fast`. With a list, the next model is tried when a provider cannot be reached, is overloaded or limits your requests. A refusal such as a wrong key or an invalid request is returned at once. Providers you have not connected are skipped. Changes apply to the next request.

## Add a provider

Each provider is one file, `~/.config/provider-soup/providers/<id>/provider.toml`. This one describes a server on your own machine:

```toml
name = "My server"
kind = "local"
website = "https://example.com"
docs = "https://example.com/docs"
format = "openai_chat"
base_url = "http://127.0.0.1:9000/v1"

[auth]
type = "api_key"
env = ["MY_SERVER_KEY"]
optional = true

[models]
list_path = "/models"
```

Save it as `my-server/provider.toml`, run `provider-soup connect my-server`, and restart provider-soup with `stop` and `start`. Leave out `optional = true` when the server always needs a key.

`connect` shows the address your key will be sent to before it asks for the key. A file with the ID of a built-in provider replaces it, and `connect` says so. Your own providers are marked `custom` in `providers`, `status` and the web page, and are used only after you connect them, even when their environment variable is set. If you later change the address in the file, connect the provider again: the saved key is not sent to the new address.

If the provider wants an ID for each conversation, name the header it expects with `session_header = "x-opencode-session"` above `[auth]`. provider-soup fills it in.

A file that cannot be used is left out, with a warning that says why. `format` is `openai_chat`, `openai_responses`, `anthropic_messages` or `gemini`. [`src/config.rs`](src/config.rs) describes every field, and [`providers/`](providers/) has the built-in files to copy from.

## Prices

`provider-soup models`, the web page and `GET /v1/models` show what models cost in US dollars per million tokens. The first of these that has a price is used:

1. the provider's file
2. the provider's own list of models
3. [models.dev](https://models.dev), a public list of model prices

A model on your own machine is free unless its file says otherwise. An unknown price is left blank. `from $1.25` means that long prompts cost more.

To set a price yourself, add the model to the provider's file. For a built-in provider, first copy its file from [`providers/`](providers/) to `~/.config/provider-soup/providers/<id>/provider.toml`, then connect it again.

```toml
[[models.known]]
id = "my-model"
price = { input = 0.25, output = 2.0, cache_read = 0.025 }
```

`cache_read` and `cache_write` are optional. Restart provider-soup to use the change.

While it runs, provider-soup fetches the models.dev list once a day, if a connected provider uses it. The request says nothing about your providers, keys or use. To turn it off, add this to `config.toml` above any `[section]`:

```toml
price_updates = false
```

The web page also estimates what each provider has cost since provider-soup started, from the tokens it reported. It says "at least" when part of the use had no known price or long prompts may have cost more. These are estimates: the provider's bill decides.

## Update and uninstall

To update, run the [installer](#install) again. It restarts the service if you use it. Otherwise run `provider-soup stop` and `provider-soup start`.

To uninstall, first turn off the service, stop the server and remove your keys from the keychain:

```sh
provider-soup disable
provider-soup stop
provider-soup disconnect openai
```

Repeat the last command for every provider that `provider-soup status` shows. Then delete the program, the completion scripts and the settings:

```sh
rm -f ~/.local/bin/provider-soup
rm -f ~/.local/share/bash-completion/completions/provider-soup ~/.config/fish/completions/provider-soup.fish
rm -r ~/.config/provider-soup
```

## Security

- Only programs run by your user can use the socket. While the web address is open, every program and user on your computer can use it, and so spend with your keys: it does not ask apps for a password. It listens only on `127.0.0.1`, and `provider-soup close` closes it.
- Keys are saved in your system's keychain, or as plain text in a file only your user can read when there is none ([Where keys are kept](#where-keys-are-kept)). They are sent only to their own provider, and are left out of pages, logs and errors.
- A provider file decides where your key and your requests go. Read a file from someone else before you use it, above all its `base_url`, and check the address `connect` shows. A saved key is used only for the address it was given for.
- Web pages cannot use the API, and requests by an unknown host name are refused. If you reach it by another name, for example through your own reverse proxy, add the name to `config.toml` above any `[section]`: `hosts = ["soup.lan"]`.
- Set `PROVIDER_SOUP_HOME` to keep the settings in another folder.

[DEVELOPING.md](DEVELOPING.md) explains how it is built.
