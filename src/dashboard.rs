//! The web page at `/`.

use crate::cli::{
    DEFAULT_PORT, address_changed, by_kind, dollars, kind_title, natural, price_text,
};
use crate::config::{Price, ProviderConfig};
use crate::models::{self, Model};
use crate::prices::{self, Cost};
use crate::router::settings_problem;
use crate::server::{App, Stats};
use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{BuildHasher, RandomState};

const STYLE: &str = r#"
:root {
  color-scheme: light dark;
  --page: light-dark(#f3f6f3, #131916);
  --raised: light-dark(#ffffff, #1b231f);
  --ink: light-dark(#17211b, #e5ece7);
  --soft: light-dark(#536159, #a2b0a7);
  --line: light-dark(#d3dbd5, #313c35);
  --leek: light-dark(#17683f, #86d1a5);
  --bad: light-dark(#a3241b, #ffa196);
  --mono: ui-monospace, "SF Mono", "Cascadia Mono", "JetBrains Mono", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font: 1rem/1.5 system-ui, sans-serif;
}
main { max-width: 62rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }
h1 { margin: 0; font-size: 1rem; font-weight: 600; }
h1 span { color: var(--soft); font-weight: 400; }
h2 { margin: 3rem 0 .75rem; font-size: 1.25rem; font-weight: 600; line-height: 1.3; }
h3 { margin: 0 0 .25rem; font-size: 1rem; font-weight: 600; }
p { margin: 0 0 .75rem; max-width: 65ch; }
code, pre, .id { font-family: var(--mono); }
a { color: var(--leek); }
button, input { font: inherit; color: inherit; }
button { cursor: pointer; }
:focus-visible { outline: 2px solid var(--leek); outline-offset: 2px; }
.copy {
  min-height: 2.25rem;
  min-width: 5.5rem;
  padding: .25rem .75rem;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--raised);
}
.copy:hover { border-color: var(--leek); }
.address { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; margin: 1rem 0 1.5rem; }
.address code {
  color: var(--leek);
  font-size: clamp(1.15rem, 5.2vw, 2.125rem);
  letter-spacing: -.02em;
  overflow-wrap: anywhere;
}
.example { border: 1px solid var(--line); border-radius: 10px; background: var(--raised); overflow: hidden; }
.tabs { display: flex; flex-wrap: wrap; padding: 0 .5rem; border-bottom: 1px solid var(--line); }
.tabs button {
  min-height: 2.75rem;
  padding: 0 .75rem;
  border: 0;
  border-bottom: 2px solid transparent;
  background: none;
  color: var(--soft);
}
.tabs button:hover { color: var(--ink); }
.tabs button:focus-visible { outline-offset: -3px; }
.tabs [aria-selected="true"] { color: var(--ink); border-bottom-color: var(--leek); }
.panel { position: relative; }
.panel pre { margin: 0; padding: 1rem; font-size: .875rem; line-height: 1.6; white-space: pre-wrap; overflow-wrap: anywhere; }
.panel .copy { margin: 0 1rem 1rem; }
[hidden] { display: none !important; }
table { width: 100%; border-collapse: collapse; }
th { color: var(--soft); font-weight: 400; font-size: .875rem; text-align: left; vertical-align: bottom; }
th, td { padding: .5rem 1rem .5rem 0; border-bottom: 1px solid var(--line); }
td { vertical-align: top; }
th:last-child, td:last-child { padding-right: 0; }
.number { text-align: right; font-variant-numeric: tabular-nums; }
td.number { white-space: nowrap; }
.id { font-size: .875rem; overflow-wrap: anywhere; }
td > .id, li > .id { color: var(--soft); }
.failed { color: var(--bad); }
.why { display: block; color: var(--bad); font-size: .875rem; overflow-wrap: anywhere; }
.note { display: block; color: var(--soft); font-size: .875rem; }
.filter { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; margin-bottom: .5rem; }
.filter input {
  flex: 1 1 16rem;
  max-width: 26rem;
  min-height: 2.5rem;
  padding: .25rem .75rem;
  border: 1px solid var(--soft);
  border-radius: 6px;
  background: var(--raised);
}
.filter output { color: var(--soft); }
.filter label { display: none; }
.filter select {
  min-height: 2.5rem;
  margin-left: .25rem;
  padding: .25rem .5rem;
  border: 1px solid var(--soft);
  border-radius: 6px;
  background: var(--raised);
  color: inherit;
  font: inherit;
}
.unit { margin: 0 0 .5rem; color: var(--soft); font-size: .875rem; }
.sort { min-height: 2rem; padding: 0; border: 0; background: none; text-align: inherit; }
.sort:hover, [aria-sort] .sort { color: var(--ink); }
.number .sort::before, th:not(.number) .sort::after { content: "↕"; opacity: .6; }
.number .sort::before { margin-right: .25rem; }
th:not(.number) .sort::after { margin-left: .25rem; }
[aria-sort] .sort::before, [aria-sort] .sort::after { opacity: 1 !important; }
[aria-sort="ascending"].number .sort::before, [aria-sort="ascending"]:not(.number) .sort::after { content: "↑"; }
[aria-sort="descending"].number .sort::before, [aria-sort="descending"]:not(.number) .sort::after { content: "↓"; }
.model { padding: 0; border: 0; background: none; color: var(--ink); text-align: left; }
.model:hover { color: var(--leek); }
.model small { margin-left: .75rem; color: var(--leek); font: .875rem/1.5 system-ui, sans-serif; opacity: 0; }
.model:hover small, .model:focus-visible small, .model.done small { opacity: 1; }
.custom { margin-left: .25rem; padding: 0 .375rem; border: 1px solid var(--line); border-radius: 4px; color: var(--soft); font-size: .875rem; }
.problem { margin: 0 0 1rem; color: var(--bad); font: .875rem/1.5 ui-monospace, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.command { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; margin-bottom: .5rem; }
summary { padding: .5rem 0; cursor: pointer; color: var(--leek); }
details h3 { margin-top: .5rem; }
.available { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 15rem), 1fr)); gap: 0 1.5rem; margin: 0 0 1.5rem; padding: 0; list-style: none; }
.available li { padding: .25rem 0; }
.status { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
@media (max-width: 40rem) {
  main { padding: 1.25rem 1rem 3rem; }
  .tabs { padding: 0; }
  thead { display: none; }
  .filter label { display: block; }
  tbody, tr, td { display: block; }
  tr { padding: .75rem 0; border-bottom: 1px solid var(--line); }
  td { padding: 0; border: 0; }
  td[data-label] { display: inline-flex; gap: .5rem; margin-right: 1.25rem; }
  td[data-label]::before { content: attr(data-label); color: var(--soft); }
  td.empty { display: none; }
  .model { min-height: 2rem; }
}
@media (hover: none) {
  .model small { opacity: 1; }
}
"#;

const SCRIPT: &str = r##"
const spoken = document.querySelector(".status");
const origin = location.origin;
const known = document.body.dataset.origin;
for (const part of document.querySelectorAll("[data-address]")) {
  part.textContent = part.textContent.replaceAll(known, origin);
}
function select(element) {
  const range = document.createRange();
  range.selectNodeContents(element);
  getSelection().removeAllRanges();
  getSelection().addRange(range);
}
async function copy(button, source, label) {
  let done = "Copied";
  try {
    await navigator.clipboard.writeText(source.textContent);
  } catch {
    select(source);
    done = document.execCommand("copy") ? "Copied" : "Selected";
  }
  spoken.textContent = done;
  label.textContent = done;
  button.classList.add("done");
  clearTimeout(button.timer);
  button.timer = setTimeout(() => {
    label.textContent = "Copy";
    button.classList.remove("done");
    spoken.textContent = "";
  }, 1500);
}
document.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.copy) copy(button, document.getElementById(button.dataset.copy), button);
  if (button.classList.contains("model")) {
    copy(button, button.querySelector("span"), button.querySelector("small"));
  }
});
const tabs = [...document.querySelectorAll("[role=tab]")];
function show(tab) {
  for (const other of tabs) {
    const on = other === tab;
    other.setAttribute("aria-selected", on);
    other.tabIndex = on ? 0 : -1;
    document.getElementById(other.getAttribute("aria-controls")).hidden = !on;
  }
}
if (tabs.length) {
  document.querySelector("[role=tablist]").hidden = false;
  show(tabs[0]);
}
for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => show(tab));
  tab.addEventListener("keydown", (event) => {
    const to = {
      ArrowRight: (index + 1) % tabs.length,
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    show(tabs[to]);
    tabs[to].focus();
  });
}
const filter = document.getElementById("filter");
if (filter) {
  const rows = [...document.querySelectorAll("#models tbody tr")];
  const texts = rows.map((row) => `${row.querySelector("span").textContent} ${row.dataset.name}`.toLowerCase());
  const count = document.getElementById("count");
  const table = document.getElementById("models");
  const apply = () => {
    const words = filter.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    rows.forEach((row, index) => {
      row.hidden = !words.every((word) => texts[index].includes(word));
      if (!row.hidden) shown += 1;
    });
    table.hidden = shown === 0;
    count.textContent = words.length ? `${shown} of ${rows.length}` : `${rows.length}`;
  };
  const heads = [...table.querySelectorAll("th")];
  const order = document.getElementById("order");
  const values = (row, column) => parseFloat(row.cells[column].dataset.value);
  const sort = (column, down) => {
    const sorted = rows.map((row, index) => [row, column ? values(row, column) : index, index]);
    sorted.sort(([, a, first], [, b, second]) => {
      if (isNaN(a) || isNaN(b)) return isNaN(a) - isNaN(b) || first - second;
      return (down ? b - a : a - b) || first - second;
    });
    table.tBodies[0].append(...sorted.map(([row]) => row));
    heads.forEach((head, index) => {
      if (index === column) head.setAttribute("aria-sort", down ? "descending" : "ascending");
      else head.removeAttribute("aria-sort");
    });
    order.value = `${column}${down ? "-" : ""}`;
  };
  heads.forEach((head, column) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sort";
    button.append(...head.childNodes);
    head.append(button);
    const name = button.textContent;
    order.append(new Option(name, column), new Option(`${name}, descending`, `${column}-`));
    button.addEventListener("click", () => sort(column, head.getAttribute("aria-sort") === "ascending"));
  });
  order.addEventListener("change", () => sort(parseInt(order.value), order.value.endsWith("-")));
  sort(0, false);
  filter.closest(".filter").hidden = false;
  filter.addEventListener("input", apply);
  filter.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      filter.value = "";
      apply();
    }
  });
  apply();
}
"##;

/// The page for `GET /`: the address, the connected providers and their counters, `models`, and
/// how to connect more. It loads nothing from anywhere else.
pub fn page(app: &App, models: &[Model]) -> String {
    let nonce = nonce();
    let connected = connected(app, models);
    let origin = format!("http://127.0.0.1:{DEFAULT_PORT}");
    let mut models: Vec<&Model> = models.iter().collect();
    models.sort_by(|a, b| natural(&a.id, &b.id));
    let address = format!(
        r#"<div class="address"><code id="address" data-address>{origin}/v1</code><button class="copy" type="button" data-copy="address" aria-label="Copy the address">Copy</button></div>"#
    );
    let available = available(app, &connected);
    let problems = problems(app);
    let content = if connected.is_empty() {
        format!("{problems}{available}\n{address}")
    } else {
        let example = match example_model(&models, &connected) {
            Some(model) => examples(&origin, model),
            None => String::new(),
        };
        let providers = providers(&connected);
        let models = model_table(&models);
        format!("{address}\n{problems}{example}\n{providers}\n{available}\n{models}")
    };
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<title>provider-soup</title>
<link rel="icon" href="data:,">
<style nonce="{nonce}">{STYLE}</style>
</head>
<body data-origin="{origin}">
<main>
<h1>provider-soup <span>{version}</span></h1>
{content}
<div class="status" role="status"></div>
</main>
<script nonce="{nonce}">{SCRIPT}</script>
</body>
</html>
"#,
        version = env!("CARGO_PKG_VERSION"),
    )
}

fn problems(app: &App) -> String {
    let settings = settings_problem(app).map(|problem| problem.message);
    let files = app.registry.problems().iter().map(ToString::to_string);
    let list: Vec<String> = settings.into_iter().chain(files).collect();
    list.iter()
        .map(|problem| {
            let lines: Vec<String> = problem.trim().lines().map(escape).collect();
            format!(r#"<p class="problem">{}</p>"#, lines.join("\n"))
        })
        .collect()
}

fn nonce() -> String {
    let word = || RandomState::new().hash_one(0_u8);
    format!("{:016x}{:016x}", word(), word())
}

fn escape(text: &str) -> String {
    let mut safe = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => safe.push_str("&amp;"),
            '<' => safe.push_str("&lt;"),
            '>' => safe.push_str("&gt;"),
            '"' => safe.push_str("&quot;"),
            '\'' => safe.push_str("&#39;"),
            c if c.is_control() => safe.push(' '),
            c => safe.push(c),
        }
    }
    safe
}

fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

fn example_model<'a>(models: &[&'a Model], connected: &[Connected]) -> Option<&'a str> {
    let failing = |model: &Model| {
        let mut providers = connected.iter();
        providers.any(|p| p.id == model.provider && (p.problem.is_some() || p.is_failing()))
    };
    let safe = |id: &str| {
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || "/._:@-".contains(c))
    };
    let other = |id: &str| {
        let id = id.to_lowercase();
        [
            "embed",
            "tts",
            "whisper",
            "image",
            "audio",
            "moderation",
            "dall-e",
            "realtime",
            "transcribe",
            "rerank",
            "babbage",
            "davinci",
            "sora",
            "guard",
        ]
        .iter()
        .any(|word| id.contains(word))
    };
    let mut usable: Vec<&&Model> = models
        .iter()
        .filter(|model| safe(&model.id) && !other(&model.id))
        .collect();
    usable.sort_by_key(|model| failing(model));
    match usable.first() {
        Some(model) => Some(&model.id),
        None if models.is_empty() => None,
        None => Some("PROVIDER/MODEL"),
    }
}

fn examples(origin: &str, model: &str) -> String {
    let requests = [
        (
            "Chat Completions",
            "/v1/chat/completions".to_owned(),
            format!(
                r#"{{"model": "{model}", "messages": [{{"role": "user", "content": "Hello"}}]}}"#
            ),
        ),
        (
            "Responses",
            "/v1/responses".to_owned(),
            format!(r#"{{"model": "{model}", "input": "Hello"}}"#),
        ),
        (
            "Messages",
            "/v1/messages".to_owned(),
            format!(
                r#"{{"model": "{model}", "max_tokens": 1024, "messages": [{{"role": "user", "content": "Hello"}}]}}"#
            ),
        ),
        (
            "Gemini",
            format!("/v1beta/models/{model}:generateContent"),
            r#"{"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}"#.to_owned(),
        ),
    ];
    let mut tabs = String::new();
    let mut panels = String::new();
    for (index, (name, path, body)) in requests.iter().enumerate() {
        let command = format!(
            "curl {origin}{path} \\\n  -H 'content-type: application/json' \\\n  -d '{body}'"
        );
        let _ = write!(
            tabs,
            r#"<button type="button" role="tab" id="tab-{index}" aria-controls="panel-{index}">{name}</button>"#
        );
        let _ = write!(
            panels,
            r#"<div class="panel" role="tabpanel" id="panel-{index}" aria-label="{name}"><pre tabindex="0"><code id="example-{index}" data-address>{}</code></pre><button class="copy" type="button" data-copy="example-{index}" aria-label="Copy the {name} example">Copy</button></div>"#,
            command.lines().map(escape).collect::<Vec<_>>().join("\n")
        );
    }
    format!(
        r#"<div class="example"><div class="tabs" role="tablist" aria-label="API format" hidden>{tabs}</div>{panels}</div>"#
    )
}

struct Connected<'a> {
    id: &'a str,
    config: &'a ProviderConfig,
    custom: bool,
    changed: bool,
    problem: Option<String>,
    models: u64,
    stats: Stats,
    cost: Cost,
}

impl Connected<'_> {
    fn is_failing(&self) -> bool {
        self.stats.requests > 0 && self.stats.failures >= self.stats.requests
    }
}

fn connected<'a>(app: &'a App, models: &[Model]) -> Vec<Connected<'a>> {
    let mut stats = app.stats();
    let mut costs = prices::costs(app);
    let mut failures = models::failures(app);
    let mut counts: HashMap<&str, u64> = HashMap::new();
    for model in models {
        *counts.entry(&model.provider).or_default() += 1;
    }
    app.registry
        .iter()
        .filter_map(|(id, config)| {
            let changed = app.credentials.address_changed(id, config);
            let problem = if changed {
                Some(address_changed(id))
            } else {
                let failure = failures.remove(id);
                failure.map(|e| format!("Could not list its models: {}", e.message))
            };
            (changed || app.credentials.is_connected(id, config)).then(|| Connected {
                id,
                config,
                custom: app.registry.is_custom(id),
                changed,
                problem,
                models: counts.get(id).copied().unwrap_or(0),
                stats: stats.remove(id).unwrap_or_default(),
                cost: costs.remove(id).unwrap_or_default(),
            })
        })
        .collect()
}

fn providers(connected: &[Connected]) -> String {
    let mut rows = String::new();
    for provider in connected {
        let Connected {
            id, config, stats, ..
        } = provider;
        let last_error = stats.last_error.as_ref();
        let why: String = provider
            .problem
            .iter()
            .cloned()
            .chain(last_error.map(|why| format!("Last error: {why}")))
            .map(|why| format!(r#"<span class="why">{}</span>"#, escape(&why)))
            .collect();
        let unpriced = match provider.cost.unpriced_tokens {
            0 => String::new(),
            1 => r#"<span class="note">The cost leaves out 1 token with no known price.</span>"#
                .into(),
            tokens => format!(
                r#"<span class="note">The cost leaves out {} tokens with no known price.</span>"#,
                grouped(tokens)
            ),
        };
        let _ = write!(
            rows,
            r#"<tr><td>{} <span class="id">{}</span>{}{why}{unpriced}</td><td data-label="State">{}</td>{}{}{}{}{}<td class="number" data-label="Estimated cost">{}</td></tr>"#,
            escape(&config.name),
            escape(id),
            custom_mark(provider.custom),
            state(provider),
            number("Models", provider.models, false),
            number("Requests", stats.requests, false),
            number("Failed", stats.failures, stats.failures > 0),
            number("Input tokens", stats.input_tokens, false),
            number("Output tokens", stats.output_tokens, false),
            cost_text(&provider.cost),
        );
    }
    format!(
        r#"<section aria-labelledby="providers-title"><h2 id="providers-title">Providers</h2>
<table id="providers"><thead><tr><th scope="col">Provider</th><th scope="col">State</th><th scope="col" class="number">Models</th><th scope="col" class="number">Requests</th><th scope="col" class="number">Failed</th><th scope="col" class="number">Input tokens</th><th scope="col" class="number">Output tokens</th><th scope="col" class="number">Estimated cost</th></tr></thead><tbody>{rows}</tbody></table></section>"#
    )
}

fn cost_text(cost: &Cost) -> String {
    if cost.unpriced_tokens > 0 && cost.dollars == 0.0 {
        "unknown".into()
    } else if cost.unpriced_tokens > 0 || cost.starting_prices {
        format!("at least {}", dollars(cost.dollars, 1))
    } else {
        dollars(cost.dollars, 1)
    }
}

fn state(provider: &Connected) -> &'static str {
    if provider.changed {
        r#"<span class="failed">Not connected</span>"#
    } else if provider.is_failing() || provider.problem.is_some() && provider.stats.requests == 0 {
        r#"<span class="failed">Failing</span>"#
    } else {
        "Connected"
    }
}

fn custom_mark(custom: bool) -> &'static str {
    if custom {
        r#" <span class="custom">custom</span>"#
    } else {
        ""
    }
}

fn number(label: &str, value: u64, bad: bool) -> String {
    let class = if bad { "number failed" } else { "number" };
    format!(
        r#"<td class="{class}" data-label="{label}">{}</td>"#,
        grouped(value)
    )
}

fn model_table(models: &[&Model]) -> String {
    if models.is_empty() {
        return String::new();
    }
    let cell = |label: &str, value: Option<(f64, String)>| match value {
        Some((value, text)) => {
            format!(r#"<td class="number" data-label="{label}" data-value="{value}">{text}</td>"#)
        }
        None => r#"<td class="number empty"></td>"#.into(),
    };
    let limit = |label: &str, value: Option<u64>| {
        cell(label, value.map(|value| (value as f64, grouped(value))))
    };
    let price = |label: &str, model: &Model, which: fn(&Price) -> f64| {
        let value = model.price.as_ref().map(which);
        cell(label, value.map(|value| (value, price_text(model, which))))
    };
    let unit = if models.iter().any(|model| model.price.is_some()) {
        r#"<p class="unit">Prices are in US dollars per million tokens.</p>"#
    } else {
        ""
    };
    let mut rows = String::new();
    for model in models {
        let id = escape(&model.id);
        let _ = write!(
            rows,
            r#"<tr data-name="{}"><td><button class="model" type="button" aria-label="Copy {id}"><span class="id">{id}</span><small>Copy</small></button></td>{}{}{}{}</tr>"#,
            escape(&model.name),
            price("Input price", model, |price| price.input),
            price("Output price", model, |price| price.output),
            limit("Context", model.context_window),
            limit("Max output", model.max_output_tokens),
        );
    }
    format!(
        r#"<section aria-labelledby="models-title"><h2 id="models-title">Models</h2>
<div class="filter" hidden><input id="filter" type="search" placeholder="Filter" aria-label="Filter models" autocomplete="off" spellcheck="false"><output id="count" for="filter"></output><label>Sort by <select id="order"></select></label></div>
{unit}<table id="models"><thead><tr><th scope="col">Model</th><th scope="col" class="number">Input price</th><th scope="col" class="number">Output price</th><th scope="col" class="number">Context</th><th scope="col" class="number">Max output</th></tr></thead><tbody>{rows}</tbody></table></section>"#
    )
}

fn available(app: &App, connected: &[Connected]) -> String {
    let mut groups = String::new();
    let mut count = 0;
    for (kind, found) in by_kind(&app.registry) {
        let mut items = String::new();
        for (id, config) in found {
            if connected.iter().all(|provider| provider.id != id) {
                count += 1;
                let _ = write!(
                    items,
                    r#"<li>{} <span class="id">{}</span>{}</li>"#,
                    escape(&config.name),
                    escape(id),
                    custom_mark(app.registry.is_custom(id))
                );
            }
        }
        if !items.is_empty() {
            let _ = write!(
                groups,
                r#"<h3>{}</h3><ul class="available">{items}</ul>"#,
                kind_title(kind)
            );
        }
    }
    if count > 0 {
        let (open, more) = if connected.is_empty() {
            (" open", "")
        } else {
            ("", " more")
        };
        let noun = if count == 1 { "provider" } else { "providers" };
        groups =
            format!("<details{open}><summary>{count}{more} {noun}</summary>{groups}</details>");
    }
    format!(
        r#"<section aria-labelledby="connect-title"><h2 id="connect-title">Connect a provider</h2>
<div class="command"><code id="connect">provider-soup connect</code><button class="copy" type="button" data-copy="connect" aria-label="Copy the command">Copy</button></div>
{groups}</section>"#
    )
}
