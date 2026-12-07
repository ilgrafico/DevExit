from __future__ import annotations
import os, re, json, time
from pathlib import Path
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from .common import VERSION, UTC, sha, load, dump, log, iso
from protezione_rete import retry_disconnect
class GitHub:

    def __init__(self, cache, max_pages=0, request_budget=4500):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_pages = max_pages
        self.request_budget = request_budget
        self.requests = 0
        self.hits = 0
        self.truncated = []
        self.headers = {"User-Agent": "ragequit-thesis/" + VERSION,
                        "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2026-03-10"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            self.headers["Authorization"] = "Bearer " + token

    @retry_disconnect
    def get(self, path, params=None, use_cache=True):
        url = path if path.startswith("https://") else "https://api.github.com" + path
        if params:
            url += "?" + urlencode(params)
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != "api.github.com":
            raise ValueError("Link di paginazione esterno a api.github.com rifiutato")
        target = self.cache / (sha(url.encode()) + ".json")
        if use_cache and target.exists():
            self.hits += 1
            saved = load(target)
            return saved["data"], saved["next"]
        for attempt in range(4):
            if self.requests >= self.request_budget:
                raise RuntimeError("Budget richieste raggiunto. Nessuna classificazione prodotta. "
                                   "Ripeti il comando con la stessa cartella --output per riprendere.")
            self.requests += 1
            try:
                with urlopen(Request(url, headers=self.headers), timeout=60) as response:
                    data = json.load(response)
                    link = response.headers.get("Link", "")
                    match = re.search(r'<([^>]+)>;\s*rel="next"', link)
                    next_url = match.group(1) if match else None
                if use_cache:
                    dump(target, {"url": url, "fetched_at": iso(datetime.now(UTC)),
                                  "data": data, "next": next_url})
                time.sleep(0.15)
                return data, next_url
            except HTTPError as exc:
                if exc.code in (403, 429):
                    reset = exc.headers.get("X-RateLimit-Reset")
                    when = iso(datetime.fromtimestamp(int(reset), UTC)) if reset and reset.isdigit() else "non indicato"
                    raise RuntimeError(f"GitHub HTTP {exc.code}: limite API o permessi. Reset UTC: {when}. "
                                       "Cache conservata; ripeti il comando con la stessa cartella esperimento. Usa un token di sola lettura.") from exc
                if exc.code < 500 or attempt == 3:
                    raise RuntimeError(f"GitHub HTTP {exc.code}: {url}. Raccolta interrotta.") from exc
            except (URLError, TimeoutError) as exc:
                if attempt == 3:
                    raise RuntimeError("Rete non disponibile; cache conservata.") from exc
            time.sleep(2 ** attempt)
        raise RuntimeError("Richiesta non completata")

    def pages(self, path, params=None):
        params = dict(params or {}, per_page=100)
        items, next_url = self.get(path, params)
        if not isinstance(items, list):
            raise RuntimeError("Risposta GitHub inattesa: " + path)
        yield from items
        page = 1
        total = len(items)
        if next_url:
            log(f"Raccolta {path}: pagina 1, {total} elementi; continuo...")
        while next_url:
            if self.max_pages and page >= self.max_pages:
                self.truncated.append(path)
                break
            items, next_url = self.get(next_url)
            yield from items
            page += 1
            total += len(items)
            if page % 10 == 0 or not next_url:
                log(f"Raccolta {path}: {page} pagine, {total} elementi")
