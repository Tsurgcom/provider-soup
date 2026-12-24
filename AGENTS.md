# AGENTS.md

## What provider-soup is

provider-soup is one local program that gives apps a single API for every model provider. An app asks for `provider/model` in the API format it already speaks (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages or Google Gemini) and gets the answer in that format. [Borril](https://borril.com) starts it when needed and reaches it through a private socket; other apps use its optional web address.

The core idea is that providers are data. Each one is a folder with a `provider.toml`, and Rust code exists only for the four API formats and the proxy around them. A request in the provider's own format passes through unchanged; any other goes through one shared representation, `src/ir.rs`.

```
providers/       One folder per provider, each with a provider.toml, built into the program
src/format/      The four API formats, each with one `Codec`
src/             The proxy: configuration, credentials, routing, model lists, prices, server, commands, web page
data/            prices.json, generated from models.dev
scripts/         install.sh and update-prices.py
tests/           One file per module, named after it
```

[`DEVELOPING.md`](DEVELOPING.md) explains how a request flows, the file formats, the socket and the interfaces between the modules.

This code is developed in the `provider-soup/` folder of [Tsurgcom/borril](https://github.com/Tsurgcom/borril), and [Tsurgcom/provider-soup](https://github.com/Tsurgcom/provider-soup) is a copy of that folder with its history. Make changes in the Borril repository. It is not part of Borril's Cargo workspace, and neither depends on the other's crates.

## Hard rules

- No implementation comments. Public items get a `///` line that says what they do for the caller.
- No `unsafe`, and no `unwrap` or `expect` on input from outside.
- A key never appears in a log, an error, a page or a command's output. Redact it in everything a provider sends back.
- A saved key goes only to the address it was given for. Change `credentials.toml` only through `Credentials`.
- Requests carry only the user's own credentials, through a provider's documented API. No shared keys, no posing as another client, no getting around a provider's limits.
- Two providers never share an environment variable unless they are the same service, so that one key is never sent to two companies.
- Exactly one server runs per settings folder. Its socket is open to its user only.
- On the web address, refuse any request whose `Host` is not localhost, an IP address or a configured name, any `POST` whose `Origin` is another page, and any request whose `Sec-Fetch-Site` is `cross-site` or `same-site`, except opening `/` as a page. Never send permissive CORS headers. Listen on loopback by default.
- Loopback addresses never go through a proxy.
- Pass a provider's status, message and `Retry-After` through. Never turn a permanent error into one that clients retry.
- Refuse a request that cannot be converted without losing meaning. Never drop part of a conversation silently.
- Never guess a price, and never show an unknown price as zero.
- Tests never call a real provider or models.dev, and never read or change the user's real settings or keychain. Use local mock servers on port 0, a temporary `PROVIDER_SOUP_HOME`, `PROVIDER_SOUP_KEY_STORE=file`, and `PROVIDER_SOUP_PRICES_URL` or `price_updates = false`.
- Do not name or compare with similar projects.
- Licensing: the entire repository is MIT licensed.

## Workflow

1. **Read before you change.** Read the part of `DEVELOPING.md` for what you are touching and the code around the change.
2. **Edit single files with your edit tools.** A script is fine for the same change across many files, such as provider files: review the whole diff afterwards.
3. **Remove dead code you find** in the same task. Do not just report it.
4. **Update everything the change spans** (see below).
5. **Check what you touched**: the test file of the module while you work, and the full list before a commit.

## Checking a change

| You changed | Run |
| --- | --- |
| A module | `cargo test --locked --test <module>` |
| A provider file | `cargo test --locked --test providers` |
| `models_dev` in a provider file | `python3 scripts/update-prices.py`, then `cargo test --locked --test prices` |
| `scripts/install.sh` | `uvx --from shellcheck-py==0.12.0.1 shellcheck -s sh scripts/install.sh` |
| A workflow | `uvx --from actionlint-py==1.7.12.25 actionlint .github/workflows/*.yml` |
| The web page | open it at 1200 and 390 pixels, in the light and the dark theme |

Before a commit, push or release, run what CI runs:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The price script and its test need Python 3.11 or later.

## Changes that span files

- **A provider**: `providers/<id>/provider.toml`. `src/config.rs` is the reference for the format. Take the address, key header and list path from the provider's own documentation. Add `search` words people would type, `key_url` when there is a page for keys, and a price source only when it is the provider's own pay-as-you-go price. No Rust code, unless the provider has its own API format or sign-in.
- **The provider file format**: `src/config.rs`, `DEVELOPING.md`, and "Add a provider" in `README.md`.
- **An API format**: the `Codec` in `src/format/<name>.rs`. What one format can say and another cannot belongs in `src/ir.rs` and in all four codecs. Check the provider's current documentation, not memory.
- **The HTTP API, a command or `status --json`**: `src/server.rs` or `src/cli.rs`, `DEVELOPING.md` and `README.md`. Borril depends on `/health`, `/v1/models`, `/v1/chat/completions`, `start --no-web`, `connect` and `status --json`: also run `sdk/python/tests/test_cli_soup.py` in the Borril repository.
- **Where the socket is**: `src/socket.rs`, and `socket_path` in Borril's `crates/borril-cli/src/soup.rs`.
- **Prices**: `Catalog::from_models_dev` in `src/prices.rs` and `scripts/update-prices.py` follow the same rules. Change both.
- **What users read**: plain, short wording, in the program and in `README.md`.

## Releasing

1. Run `python3 scripts/update-prices.py` and review the diff.
2. Set the version in `Cargo.toml`, run `cargo check` to update `Cargo.lock`, and commit.
3. Update the copy, and wait until its CI passes.
4. Push the tag `v<version>` to the copy. `release.yml` checks that the tag matches `Cargo.toml`, builds every archive and publishes the release. A published version is never replaced: fix it with the next one.

From the Borril repository, the copy is updated with:

```sh
git push https://github.com/Tsurgcom/provider-soup.git "$(git subtree split --prefix=provider-soup)":refs/heads/main
```

## Git

- Commit subjects are imperative, in sentence case, with no prefix. Stage explicit paths only.
- **Off limits unless the user asks.** Pushing, force-pushing, tags, releases, pull requests, `reset --hard`, `clean`, `stash` and `--no-verify`.
- When several agents work at once, each edits only its own files, waits when someone else's half-finished file breaks the build, and limits build concurrency (for example `-j 2`).
