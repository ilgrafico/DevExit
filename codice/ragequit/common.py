from __future__ import annotations
import json, hashlib, re, html, os, sys, csv
from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
VERSION = "1.5.0"
UTC = timezone.utc
DAY = timedelta(days=1)
LOG_FILE = None
def log(message):
    print(message, file=sys.stderr, flush=True)
    if LOG_FILE is not None:
        with Path(LOG_FILE).open("a", encoding="utf-8") as stream:
            stream.write(iso(datetime.now(UTC)) + " | " + str(message) + "\n")

def iso(dt):
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

def dt(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp senza fuso orario: " + value)
    return parsed.astimezone(UTC)

def cutoff(value=None):
    now = datetime.now(UTC)
    if not value:
        return now.replace(microsecond=0)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        parsed = datetime.fromisoformat(value).replace(tzinfo=UTC) + DAY - timedelta(seconds=1)
        if parsed.date() == now.date():
            return now.replace(microsecond=0)
    else:
        parsed = dt(value)
    if parsed > now:
        raise ValueError("La data di osservazione non puo' essere nel futuro.")
    return parsed

def sha(data):
    return hashlib.sha256(data).hexdigest()

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def repo_name(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('\"', "'"):
        value = value[1:-1].strip()
    if '://' in value:
        parsed = urlsplit(value)
        if (parsed.scheme != 'https' or parsed.netloc.lower() != 'github.com'
                or parsed.username or parsed.password):
            raise ValueError('Incolla il link principale https://github.com/proprietario/repository, senza credenziali.')
        value = parsed.path.lstrip('/')
    value = value.rstrip('/').removesuffix('.git')
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Usa proprietario/repository oppure il link principale https://github.com/proprietario/repository.")
    return value

def clean_text(text):
    """Conserva negazioni e punteggiatura; rimuove codice e citazioni Markdown."""
    text = re.sub(r"```.*?```|~~~.*?~~~", " ", text or "", flags=re.S)
    text = "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith(">") and not line.startswith("    "))
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+|@[A-Za-z0-9_-]+", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()

def user_key(user):
    return "gh:" + str(user["id"]) if user and user.get("id") is not None else None

def bot(user):
    return bool(user and (user.get("type") == "Bot" or user.get("login", "").endswith("[bot]")))

def csv_write(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {}
            for key in columns:
                value = row.get(key, "")
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    value = "'" + value
                safe[key] = value
            writer.writerow(safe)


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())
