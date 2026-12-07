from __future__ import annotations
import collections
import csv
import io
from pathlib import Path
import re
from urllib.request import urlopen

from .common import DAY, dt, iso, sha, clean_text, log

GOLD_URL = "https://ndownloader.figshare.com/files/21001260"
GOLD_SHA256 = "7ab82cbabfba7d213a8d5b2676bd9755cf458ee389d24599888fd7158bd5c79e"
GOLD_DOI = "https://doi.org/10.6084/m9.figshare.11604597"
LABELS = ("negative", "neutral", "positive")


class Sentiment:

    def __init__(self, cache, training_csv=None):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import classification_report, confusion_matrix
            from langid.langid import LanguageIdentifier, model
        except ImportError as exc:
            raise RuntimeError("Installa le dipendenze: python -m pip install -r requirements.txt") from exc
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        if training_csv:
            source = Path(training_csv)
        else:
            source = cache / "github_gold.csv"
            if not source.exists():
                log("Download del gold standard GitHub citato da SA4SE (CC BY 4.0)...")
                with urlopen(GOLD_URL, timeout=60) as response:
                    raw = response.read()
                if sha(raw) != GOLD_SHA256:
                    raise ValueError("Checksum del dataset di sentiment diverso da quello atteso.")
                source.write_bytes(raw)
            if sha(source.read_bytes()) != GOLD_SHA256:
                raise ValueError("Il gold standard in cache e' stato modificato.")
        raw = source.read_bytes()
        sample = raw.decode("utf-8-sig")
        delimiter = ";" if sample.splitlines()[0].startswith("ID;Polarity;") else ","
        rows = list(csv.DictReader(io.StringIO(sample), delimiter=delimiter))
        unique = {}
        conflicts = set()
        for row in rows:
            text = clean_text(row.get("Text", row.get("text", "")))
            label = row.get("Polarity", row.get("label", "")).strip().lower()
            if label not in LABELS:
                raise ValueError("Etichette del dataset: negative, neutral, positive; colonne text,label")
            if not text:
                continue
            key = text.casefold()
            if key in unique and unique[key][1] != label:
                conflicts.add(key)
            unique[key] = (text, label)
        pairs = [value for key, value in unique.items() if key not in conflicts]
        counts = collections.Counter(y for _, y in pairs)
        if any(counts[label] < 10 for label in LABELS):
            raise ValueError("Servono almeno 10 testi distinti per ciascuna delle tre classi.")
        texts, labels = zip(*pairs)
        # Nessun duplicato normalizzato puo' attraversare training/test.
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels)
        def pipeline():
            return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                                sublinear_tf=True, max_features=60000),
                                 LogisticRegression(C=4.0, max_iter=1500, random_state=42))
        log(f"Sentiment: addestramento baseline su {len(x_train)} testi; test separato su {len(x_test)}...")
        self.pipeline = pipeline()
        self.pipeline.fit(x_train, y_train)
        predictions = self.pipeline.predict(x_test)
        report = classification_report(y_test, predictions, labels=list(LABELS), output_dict=True, zero_division=0)
        self.meta = {"backend": "tfidf_logistic_baseline", "dataset": GOLD_DOI if not training_csv else str(source),
                     "dataset_sha256": sha(raw), "license": "CC BY 4.0" if not training_csv else "user supplied",
                     "split_seed": 42, "training_n": len(x_train), "test_n": len(x_test),
                     "conflicting_texts_removed": len(conflicts), "class_counts": dict(counts),
                     "test_report": report,
                     "confusion_matrix_order": list(LABELS),
                     "confusion_matrix": confusion_matrix(y_test, predictions, labels=list(LABELS)).tolist(),
                     "limitations": "Internal random text split, not cross-project validation; probabilities uncalibrated. "
                                    "This is not BERT-CP and not a reproduction of SA4SE experiments."}
        # Mantiene il modello addestrato SOLO sul training set, senza riaddestrarlo sui test.
        self.classes = list(self.pipeline.classes_)
        self.language = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self.known_training = {t.casefold() for t in x_train}
        self.memo = {}

    def score(self, raw_text):
        text = clean_text(raw_text)
        if len(re.findall(r"\b\w+\b", text)) < 5:
            return {"sentiment_status": "too_short", "clean_text": text}
        if text.casefold() in self.known_training:
            return {"sentiment_status": "training_overlap", "clean_text": text}
        if text in self.memo:
            return dict(self.memo[text])
        lang, confidence = self.language.classify(text)
        if lang != "en" or confidence < 0.8:
            result = {"sentiment_status": "language_uncertain_or_non_en", "language": lang,
                      "language_confidence": round(float(confidence), 4), "clean_text": text}
        else:
            probs = self.pipeline.predict_proba([text])[0]
            result = {"sentiment_status": "ok", "language": lang, "clean_text": text,
                      "label": self.classes[int(probs.argmax())],
                      "p_negative": float(probs[self.classes.index("negative")])}
        self.memo[text] = result
        return dict(result)


def prepare_messages(data, until, scorer):
    messages = []
    pending = []
    def flush():
        if not pending:
            return
        raw = [m.get("text", "") for m in pending]
        values = scorer.score_many(raw) if callable(getattr(scorer, "score_many", None)) else [scorer.score(text) for text in raw]
        if len(values) != len(pending):
            raise RuntimeError("Il provider di sentiment non ha restituito un esito per ciascun messaggio.")
        for message, value in zip(pending, values):
            message.update(value)
        pending.clear()
    historical = until + DAY < dt(data["meta"].get("collected_at", iso(until)))
    for i, original in enumerate(data["messages"]):
        if dt(original["at"]) > until:
            continue
        m = dict(original)
        # Anche in una rianalisi retrospettiva, non usare versioni del testo modificate dopo T.
        if m.get("updated_at") and dt(m["updated_at"]) > until:
            m.update(sentiment_status="edited_after_cutoff", clean_text="")
        elif historical and m.get("kind") == "review" and not m.get("updated_at"):
            m.update(sentiment_status="review_edit_history_unknown", clean_text="")
        elif data["actors"].get(m["actor"], {}).get("bot"):
            m.update(sentiment_status="bot", clean_text="")
        else:
            pending.append(m)
        messages.append(m)
        if len(pending) >= 64:
            flush()
        if i and i % 1000 == 0:
            log(f"Analisi del sentiment: {i}/{len(data['messages'])}")
    flush()
    return messages

