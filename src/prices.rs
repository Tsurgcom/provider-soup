//! What models cost, in US dollars per million tokens, and what was spent so far.
//!
//! A price comes from the provider's file, the provider's own list of models or models.dev, in
//! that order. A price none of them gives stays unknown.

use crate::config::{Kind, Price, PricePaths, ProviderConfig};
use crate::ir::Usage;
use crate::models;
use crate::server::App;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The catalog of prices that is fetched once a day.
pub const CATALOG_URL: &str = "https://models.dev/api.json";

const SNAPSHOT: &str = include_str!("../data/prices.json");
const MILLION: f64 = 1_000_000.0;
const DAY: u64 = 24 * 60 * 60;
const FETCH_WAIT: Duration = Duration::from_secs(120);
const LARGEST_CATALOG: usize = 64 * 1024 * 1024;
const OTHER_TYPES: [&str; 5] = [
    "embedding",
    "realtime",
    "reranking",
    "speech",
    "transcription",
];
const OTHER_UNITS: [&str; 6] = ["request", "image", "second", "video", "audio", "character"];

/// Where a price is known from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum PriceSource {
    /// The provider's file.
    #[serde(rename = "file")]
    File,
    /// The provider's own list of models.
    #[serde(rename = "provider")]
    Provider,
    /// The models.dev catalog.
    #[serde(rename = "models.dev")]
    ModelsDev,
    /// The model runs on the user's own machine, which charges nothing.
    #[serde(rename = "local")]
    Local,
}

/// An estimate of what one provider charged since the program started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Cost {
    /// US dollars for the tokens whose price is known.
    pub dollars: f64,
    /// Tokens whose price is unknown, which `dollars` leaves out.
    pub unpriced_tokens: u64,
    /// Whether a model used costs more for long prompts, so that `dollars` may be too low.
    pub starting_prices: bool,
}

/// What every provider used so far charged, by provider ID, estimated from the tokens it
/// reported.
pub fn costs(app: &App) -> BTreeMap<String, Cost> {
    app.usage()
        .into_iter()
        .map(|(provider, used)| {
            let mut total = Cost::default();
            for (model, usage) in used {
                let price = app
                    .registry
                    .get(&provider)
                    .and_then(|config| models::price(app, &provider, config, &model));
                total.add(&usage, price.map(|(price, _)| price));
            }
            total.dollars = tidy(total.dollars);
            (provider, total)
        })
        .collect()
}

impl Cost {
    fn add(&mut self, usage: &Usage, price: Option<Price>) {
        let cached = usage.cache_read.saturating_add(usage.cache_write);
        let fresh = usage.input.saturating_sub(cached);
        let long = price.is_some_and(|price| price.long_context);
        self.starting_prices |= long;
        let cache = |cached: fn(Price) -> Option<f64>| {
            price.and_then(|price| cached(price).or((price.input == 0.0).then_some(0.0)))
        };
        for (tokens, price) in [
            (fresh, price.map(|price| price.input)),
            (usage.output, price.map(|price| price.output)),
            (usage.cache_read, cache(|price| price.cache_read)),
            (usage.cache_write, cache(|price| price.cache_write)),
        ] {
            match price {
                Some(price) => self.dollars += tokens as f64 * price / MILLION,
                None => self.unpriced_tokens = self.unpriced_tokens.saturating_add(tokens),
            }
        }
    }
}

/// Reads the price in one entry of a provider's list of models. A price that is missing,
/// negative or not a number is unknown, and one without both input and output is no price. A
/// cache price of zero next to a paid input price is unknown too: some lists fill it in when
/// there is no cache.
pub fn read_price(id: &str, item: &Value, paths: &PricePaths) -> Option<Price> {
    let number = |path: &str| {
        let listed = read_number(item.pointer(path)?)?;
        let price = tidy(listed * MILLION / paths.per_tokens as f64);
        price.is_finite().then_some(price)
    };
    let input = number(&paths.input)?;
    let cache = |path: &Option<String>| cache_price(number(path.as_deref()?), input);
    let mut long = paths.long_context.iter();
    let price = Price {
        input,
        output: number(&paths.output)?,
        cache_read: cache(&paths.cache_read),
        cache_write: cache(&paths.cache_write),
        long_context: long.any(|path| item.pointer(path).is_some_and(holds_something)),
    };
    let is_free = price.input == 0.0 && price.output == 0.0;
    let varies = has_word(id, "auto") && !has_word(id, "free");
    let misleads = is_free && (varies || charges_otherwise(item, &paths.input));
    (!misleads).then_some(price)
}

fn cache_price(listed: Option<f64>, input: f64) -> Option<f64> {
    listed.filter(|price| *price > 0.0 || input == 0.0)
}

fn holds_something(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(text) => !text.trim().is_empty() && read_number(value) != Some(0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        _ => read_number(value) != Some(0.0),
    }
}

fn charges_otherwise(item: &Value, input: &str) -> bool {
    let parent = input.rsplit_once('/').map_or("", |(parent, _)| parent);
    let Some(Value::Object(prices)) = item.pointer(parent) else {
        return false;
    };
    prices.iter().any(|(name, price)| {
        OTHER_UNITS.iter().any(|unit| name.contains(unit))
            && read_number(price).is_some_and(|price| price > 0.0)
    })
}

fn read_number(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => {
            let text = text.trim();
            text.strip_prefix('$').unwrap_or(text).parse().ok()?
        }
        _ => return None,
    };
    (number.is_finite() && number >= 0.0).then_some(number + 0.0)
}

fn tidy(number: f64) -> f64 {
    format!("{number:.6e}").parse().unwrap_or(number)
}

pub(crate) fn has_word(id: &str, wanted: &str) -> bool {
    id.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word.eq_ignore_ascii_case(wanted))
}

/// The price of a provider's model and where it is from. `listed` is what the provider's own
/// list says. What the list leaves out is taken from models.dev when both agree on the rest.
pub(crate) fn find(
    app: &App,
    config: &ProviderConfig,
    model: &str,
    listed: Option<Price>,
) -> Option<(Price, PriceSource)> {
    let known = config.models.known.iter().find(|known| known.id == model);
    if let Some(price) = known.and_then(|known| known.price) {
        return Some((price, PriceSource::File));
    }
    let catalog = config.models.models_dev.as_ref().and_then(|provider| {
        let catalog = app.prices.with(app, provider);
        catalog.get().price(provider, model)
    });
    if let Some(mut price) = listed {
        if let Some(other) = catalog
            && (other.input, other.output) == (price.input, price.output)
        {
            price.cache_read = price.cache_read.or(other.cache_read);
            price.cache_write = price.cache_write.or(other.cache_write);
            price.long_context |= other.long_context;
        }
        return Some((price, PriceSource::Provider));
    }
    if let Some(price) = catalog {
        return Some((price, PriceSource::ModelsDev));
    }
    let local = config.kind == Kind::Local && !has_word(model, "cloud");
    local.then(|| {
        let free = Price {
            cache_read: Some(0.0),
            cache_write: Some(0.0),
            ..Price::default()
        };
        (free, PriceSource::Local)
    })
}

/// Whether models.dev says that a provider's model cannot answer a conversation.
pub(crate) fn cannot_chat(app: &App, config: &ProviderConfig, model: &str) -> bool {
    config.models.models_dev.as_ref().is_some_and(|provider| {
        let catalog = app.prices.with(app, provider);
        catalog.get().cannot_chat(provider, model)
    })
}

type Row = Option<Vec<Option<f64>>>;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Stored {
    fetched: u64,
    #[serde(skip_serializing_if = "is_zero")]
    asked: u64,
    dated_differently: BTreeSet<String>,
    providers: BTreeMap<String, BTreeMap<String, Row>>,
}

fn is_zero(number: &u64) -> bool {
    *number == 0
}

/// Prices from models.dev, by its own IDs of providers and models.
#[derive(Default)]
pub struct Catalog {
    stored: Stored,
    any_case: HashMap<String, HashMap<String, Option<Price>>>,
}

impl Catalog {
    /// Reads what models.dev answers with, `fetched` seconds after 1970. Returns nothing when
    /// it holds no prices.
    pub fn from_models_dev(answer: &Value, fetched: u64) -> Option<Self> {
        let mut providers = BTreeMap::new();
        for (id, provider) in answer.as_object()? {
            let Some(models) = provider.get("models").and_then(Value::as_object) else {
                continue;
            };
            let rows = models
                .iter()
                .map(|(id, model)| (id.clone(), row(id, model)));
            providers.insert(id.clone(), rows.collect());
        }
        Self::new(Stored {
            fetched,
            providers,
            ..Stored::default()
        })
    }

    /// Reads a catalog written by [`Catalog::to_json`]. Returns nothing when it holds no
    /// prices.
    pub fn from_json(text: &str) -> Option<Self> {
        Self::new(serde_json::from_str(text).ok()?)
    }

    /// The catalog as it is kept on disk.
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.stored).unwrap_or_default()
    }

    fn new(mut stored: Stored) -> Option<Self> {
        let mut any_case = HashMap::new();
        for (provider, models) in &stored.providers {
            let mut prices: HashMap<String, Option<Price>> = HashMap::new();
            for (id, row) in models {
                let price = price_in(row);
                prices
                    .entry(id.to_lowercase())
                    .and_modify(|other| *other = other.filter(|other| Some(*other) == price))
                    .or_insert(price);
                if let Some(base) = without_date(id)
                    && let Some(undated) = models.get(base)
                    && (price.is_none() || price_in(undated) != price)
                {
                    let name = last_part(base).to_lowercase();
                    stored.dated_differently.insert(name);
                }
            }
            any_case.insert(provider.clone(), prices);
        }
        let priced = |row: &Row| price_in(row).is_some();
        let mut models = stored.providers.values().flat_map(BTreeMap::values);
        models.any(priced).then_some(Self { any_case, stored })
    }

    /// Whether the catalog says that a provider's model cannot answer a conversation.
    pub fn cannot_chat(&self, provider: &str, model: &str) -> bool {
        let models = self.stored.providers.get(provider);
        models.is_some_and(|models| models.get(model) == Some(&None))
    }

    /// The price of a provider's model. An ID matches whatever its case, or without its date
    /// when the catalog has only the undated ID and dates are not known to change that model's
    /// price.
    pub fn price(&self, provider: &str, model: &str) -> Option<Price> {
        if let Some(row) = self.stored.providers.get(provider)?.get(model) {
            return price_in(row);
        }
        let prices = self.any_case.get(provider)?;
        if let Some(price) = prices.get(&model.to_lowercase()) {
            return *price;
        }
        let base = without_date(model)?.to_lowercase();
        if self.stored.dated_differently.contains(last_part(&base)) {
            return None;
        }
        *prices.get(&base)?
    }

    fn has(&self, provider: &str) -> bool {
        self.stored.providers.contains_key(provider)
    }
}

fn row(id: &str, model: &Value) -> Row {
    let lacks_text = |side: &str| {
        let kinds = model.pointer(&format!("/modalities/{side}"));
        let kinds = kinds.and_then(Value::as_array);
        kinds.is_some_and(|kinds| !kinds.is_empty() && !kinds.iter().any(|kind| kind == "text"))
    };
    let kind = model.get("type").and_then(Value::as_str);
    if kind.is_some_and(|kind| OTHER_TYPES.contains(&kind))
        || lacks_text("input")
        || lacks_text("output")
    {
        return None;
    }
    let unknown = Some(Vec::new());
    let Some(cost) = model.get("cost") else {
        return unknown;
    };
    let number = |of: &Value, name: &str| {
        let number = of.get(name).filter(|number| number.is_number())?;
        read_number(number).map(tidy)
    };
    let (Some(input), Some(output)) = (number(cost, "input"), number(cost, "output")) else {
        return unknown;
    };
    if input == 0.0 && output == 0.0 && !has_word(id, "free") {
        return unknown;
    }
    let costs_more = |tier: &Value| {
        number(tier, "input").is_some_and(|price| price > input)
            || number(tier, "output").is_some_and(|price| price > output)
    };
    let tiers = cost.get("tiers").and_then(Value::as_array);
    let long = tiers.is_some_and(|tiers| tiers.iter().any(costs_more))
        || cost.get("context_over_200k").is_some_and(costs_more);
    let mut row = vec![
        Some(input),
        Some(output),
        cache_price(number(cost, "cache_read"), input),
        cache_price(number(cost, "cache_write"), input),
        long.then_some(1.0),
    ];
    while row.last() == Some(&None) {
        row.pop();
    }
    Some(row)
}

fn price_in(row: &Row) -> Option<Price> {
    let row = row.as_ref()?;
    let at = |index: usize| row.get(index).copied().flatten();
    let price = Price {
        input: at(0)?,
        output: at(1)?,
        cache_read: at(2),
        cache_write: at(3),
        long_context: at(4).is_some(),
    };
    price.valid()
}

fn last_part(id: &str) -> &str {
    id.rsplit('/').next().unwrap_or(id)
}

fn without_date(id: &str) -> Option<&str> {
    let is_date = |text: &str| {
        let part = |range: std::ops::Range<usize>| text.get(range)?.parse::<u32>().ok();
        let digits = text.bytes().all(|b| b.is_ascii_digit());
        digits
            && text.len() == 8
            && text.starts_with("20")
            && part(4..6).is_some_and(|month| (1..=12).contains(&month))
            && part(6..8).is_some_and(|day| (1..=31).contains(&day))
    };
    let split = |length: usize| {
        let (base, date) = id.split_at_checked(id.len().checked_sub(length)?)?;
        let date = date.strip_prefix(['-', '@'])?;
        (!base.is_empty()).then_some((base, date))
    };
    if let Some((base, date)) = split(9)
        && is_date(date)
    {
        return Some(base);
    }
    let (base, date) = split(11)?;
    let dashes = date.as_bytes().get(4) == Some(&b'-') && date.as_bytes().get(7) == Some(&b'-');
    (dashes && is_date(&date.replace('-', ""))).then_some(base)
}

/// The catalog built into the program and the newer one fetched since.
#[derive(Default)]
pub struct Prices {
    built_in: OnceLock<Catalog>,
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    opened: bool,
    asked: u64,
    catalog: Option<Arc<Catalog>>,
}

impl Prices {
    fn built_in(&self) -> &Catalog {
        self.built_in
            .get_or_init(|| Catalog::from_json(SNAPSHOT).unwrap_or_default())
    }

    fn kept(&self, app: &App) -> MutexGuard<'_, Kept> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if !std::mem::replace(&mut kept.opened, true)
            && let Some(text) = file(app).and_then(|file| std::fs::read_to_string(file).ok())
            && let Ok(stored) = serde_json::from_str::<Stored>(&text)
        {
            kept.asked = stored.asked.max(stored.fetched);
            kept.catalog = Catalog::new(stored).map(Arc::new);
        }
        kept
    }

    fn with(&self, app: &App, provider: &str) -> Newest<'_> {
        let built_in = self.built_in();
        let kept = self.kept(app).catalog.clone();
        let newer = |kept: &Arc<Catalog>| {
            kept.has(provider)
                && (kept.stored.fetched >= built_in.stored.fetched || !built_in.has(provider))
        };
        kept.filter(newer)
            .map_or(Newest::BuiltIn(built_in), Newest::Kept)
    }
}

enum Newest<'a> {
    BuiltIn(&'a Catalog),
    Kept(Arc<Catalog>),
}

impl Newest<'_> {
    fn get(&self) -> &Catalog {
        match self {
            Self::BuiltIn(catalog) => catalog,
            Self::Kept(catalog) => catalog,
        }
    }
}

fn file(app: &App) -> Option<PathBuf> {
    Some(app.credentials.path().parent()?.join("prices.json"))
}

fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.unwrap_or_default().as_secs()
}

fn is_due(app: &App) -> bool {
    let (asked, now) = (app.prices.kept(app).asked, now());
    let waited = asked > now.saturating_add(DAY) || now.saturating_sub(asked) >= DAY;
    waited
        && app.last_settings().price_updates
        && models::connected(app).any(|(_, config)| config.models.models_dev.is_some())
}

/// Fetches the catalog when it is a day old and a connected provider needs it, for as long as
/// it is awaited.
pub(crate) async fn keep_fresh(app: App) {
    loop {
        tokio::time::sleep(app.limits.price_check).await;
        if is_due(&app) {
            refresh(&app).await;
        }
    }
}

async fn refresh(app: &App) {
    let asked = now();
    let catalog = {
        let mut kept = app.prices.kept(app);
        kept.asked = asked;
        kept.catalog.clone()
    };
    let file = file(app);
    let keep = file.clone();
    let _ = tokio::task::spawn_blocking(move || {
        let empty = Catalog::default();
        let catalog = catalog.as_deref().unwrap_or(&empty);
        save(keep.as_deref(), &catalog.stored, asked);
    })
    .await;
    let answer = tokio::time::timeout(FETCH_WAIT, download(app)).await;
    let Ok(Some(answer)) = answer else {
        return;
    };
    let read = tokio::task::spawn_blocking(move || {
        let answer = serde_json::from_slice(&answer).ok()?;
        let catalog = Catalog::from_models_dev(&answer, asked)?;
        save(file.as_deref(), &catalog.stored, asked);
        Some(Arc::new(catalog))
    });
    if let Ok(Some(catalog)) = read.await {
        app.prices.kept(app).catalog = Some(catalog);
    }
}

async fn download(app: &App) -> Option<Vec<u8>> {
    let url = reqwest::Url::parse(&app.catalog_url).ok()?;
    let request = app.client_for(&url).get(url);
    let mut response = request.send().await.ok()?;
    if response.status() != reqwest::StatusCode::OK {
        return None;
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        body.extend_from_slice(&chunk);
        if body.len() > LARGEST_CATALOG {
            return None;
        }
    }
    Some(body)
}

fn save(file: Option<&Path>, stored: &Stored, asked: u64) {
    #[derive(Serialize)]
    struct Saved<'a> {
        fetched: u64,
        asked: u64,
        dated_differently: &'a BTreeSet<String>,
        providers: &'a BTreeMap<String, BTreeMap<String, Row>>,
    }
    let Some(file) = file else { return };
    let saved = Saved {
        fetched: stored.fetched,
        asked,
        dated_differently: &stored.dated_differently,
        providers: &stored.providers,
    };
    let temporary = file.with_extension(format!("{}.tmp", std::process::id()));
    let written = serde_json::to_vec(&saved)
        .ok()
        .and_then(|text| std::fs::write(&temporary, text).ok())
        .and_then(|()| std::fs::rename(&temporary, file).ok());
    if written.is_none() {
        let _ = std::fs::remove_file(&temporary);
    }
}
