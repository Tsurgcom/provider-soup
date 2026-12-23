#!/usr/bin/env python3
"""Update data/prices.json, the prices built into provider-soup, from models.dev.

It holds the providers that a provider file names in models.models_dev. Each model has a list:
input, output, cache read, cache write, and 1 when long prompts cost more. Missing values are
null or left off the end. An empty list is a model whose price is unknown, and null instead of
a list is a model that cannot answer a conversation. dated_differently names the models that
some provider sells at another price under a dated ID.

The rules here must match Catalog::from_models_dev in src/prices.rs; a test compares them.
"""

import argparse
import json
import math
import pathlib
import re
import sys
import time
import tomllib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data/prices.json"
URL = "https://models.dev/api.json"
MONTH, DAY = "(?:0[1-9]|1[0-2])", "(?:0[1-9]|[12][0-9]|3[01])"
DATED = re.compile(f"(.+)[-@]20[0-9]{{2}}(?:{MONTH}{DAY}|-{MONTH}-{DAY})")
OTHER_TYPES = {"embedding", "realtime", "reranking", "speech", "transcription"}


def download() -> dict:
    request = urllib.request.Request(URL, headers={"User-Agent": "price-update"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def named_ids() -> set[str]:
    ids = set()
    for file in sorted((ROOT / "providers").glob("*/provider.toml")):
        models = tomllib.loads(file.read_text()).get("models", {})
        if "models_dev" in models:
            ids.add(models["models_dev"])
    return ids


def number(value) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    tidy = float(f"{value:.6e}")
    return int(tidy) if tidy.is_integer() else tidy


def row(model_id: str, model: dict) -> list | None:
    modalities = model.get("modalities") or {}
    sides = [modalities.get(side) or ["text"] for side in ("input", "output")]
    if model.get("type") in OTHER_TYPES or any("text" not in side for side in sides):
        return None
    cost = model.get("cost") or {}
    price, output = number(cost.get("input")), number(cost.get("output"))
    if price is None or output is None:
        return []
    words = re.split(r"[^a-z0-9]+", model_id.lower())
    if price == 0 and output == 0 and "free" not in words:
        return []

    def costs_more(tier: dict) -> bool:
        more_in = (number(tier.get("input")) or 0) > price
        return more_in or (number(tier.get("output")) or 0) > output

    tiers = [*(cost.get("tiers") or []), cost.get("context_over_200k") or {}]
    caches = [number(cost.get("cache_read")), number(cost.get("cache_write"))]
    values = [
        price,
        output,
        *(None if cache == 0 and price > 0 else cache for cache in caches),
        1 if any(map(costs_more, tiers)) else None,
    ]
    while values[-1] is None:
        values.pop()
    return values


def dated_differently(providers: dict[str, dict]) -> list[str]:
    names = set()
    for models in providers.values():
        for model_id, values in models.items():
            dated = DATED.fullmatch(model_id)
            base = dated[1] if dated else None
            if base in models and (not values or models[base] != values):
                names.add(base.rsplit("/", 1)[-1].lower())
    return sorted(names)


def render(fetched: int, dated: list[str], providers: dict[str, dict]) -> str:
    def compact(value) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    blocks = []
    for provider_id, models in providers.items():
        lines = ",\n".join(f"{compact(m)}:{compact(r)}" for m, r in models.items())
        blocks.append(f"{compact(provider_id)}:{{\n{lines}\n}}")
    joined = ",\n".join(blocks)
    head = f'"fetched":{fetched},"dated_differently":{compact(dated)}'
    return f'{{{head},"providers":{{\n{joined}\n}}}}\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--from", dest="source", type=pathlib.Path, help="a saved copy of the catalog"
    )
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT)
    parser.add_argument(
        "--all", action="store_true", help="keep providers that no file names"
    )
    args = parser.parse_args()
    if args.source:
        catalog = json.loads(args.source.read_text())
        fetched = int(args.source.stat().st_mtime)
    else:
        catalog, fetched = download(), int(time.time())
    everything = {
        provider_id: {
            model_id: row(model_id, model)
            for model_id, model in sorted(provider["models"].items())
        }
        for provider_id, provider in sorted(catalog.items())
    }
    ids = set(everything) if args.all else named_ids()
    for missing in sorted(ids - set(everything)):
        print(f"models.dev has no provider {missing!r}", file=sys.stderr)
    providers = {key: models for key, models in everything.items() if key in ids}
    text = render(fetched, dated_differently(everything), providers)
    args.output.write_text(text)
    count = sum(map(len, providers.values()))
    print(f"{len(providers)} providers, {count} models, {len(text.encode())} bytes")


if __name__ == "__main__":
    main()
