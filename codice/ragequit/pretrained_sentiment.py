"""CodeBERT per il sentiment SE: checkpoint pubblico fissato, inferenza locale.

Non addestra un modello, non esegue codice remoto e non ripiega su un modello
diverso. La mappa delle etichette viene dal replication kit degli autori: il
config del checkpoint contiene soltanto LABEL_0, LABEL_1 e LABEL_2.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import math
from pathlib import Path
import re

from .common import clean_text, dump, fingerprint, load, log

MODEL_ID = "aieng-lab/codebert-base_sentiment"
MODEL_REVISION = "247c47235beeb79b7cdcf8cd991215d39acf938c"
MODEL_URL = "https://huggingface.co/" + MODEL_ID + "/tree/" + MODEL_REVISION
LABEL_MAPPING_SOURCE = ("https://github.com/aieng-lab/senlp-benchmark/blob/"
                        "e68fdc77c2a6ec301586fb9cb5bb5dd790832929/"
                        "datasets/evaluation/sentiment/sentiment.ipynb")
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "codebert_sentiment"
MAX_TOKENS = 512
MICRO_BATCH_SIZE = 4
MIN_WORDS = 5
MIN_LANGUAGE_CONFIDENCE = .8
MANIFEST_NAME = "checkpoint_manifest.json"
CHECKPOINT_FILES = (
    "README.md", "config.json", "merges.txt", "model.safetensors",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
PREPROCESSING_VERSION = "clean_markdown_english_min5_skip_over512_v1"
SENTIMENT_PACKAGES = ('torch', 'transformers', 'tokenizers', 'safetensors', 'huggingface-hub', 'langid')


def compatible_versions(previous, current):
    """Consente solo varianti CPU/CUDA della stessa release, mai upgrade impliciti."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if set(previous) != set(current):
        return False
    for key in previous:
        if previous[key] == current[key]:
            continue
        if key != 'torch':
            return False
        values = [str(previous[key]), str(current[key])]
        if (any(not re.fullmatch(r'\d+\.\d+\.\d+(?:\+(?:cpu|cu\d+))?', value) for value in values)
                or values[0].split('+')[0] != values[1].split('+')[0]):
            return False
    return True


def execution_options(device='cpu', batch_size=None):
    if device not in ('cpu', 'gpu', 'auto'):
        raise ValueError('Dispositivo non valido: scegli cpu, gpu oppure auto.')
    if batch_size is not None and (type(batch_size) is not int or not 1 <= batch_size <= 256):
        raise ValueError('batch-size deve essere un intero fra 1 e 256.')
    return {'device': device, 'batch_size': batch_size}


def select_device(torch, requested):
    execution_options(requested)
    available = requested != 'cpu' and torch.cuda.is_available()
    if requested == 'gpu' and not available:
        raise RuntimeError('GPU CUDA non disponibile in questo ambiente Python. Installa PyTorch con supporto CUDA '
                           'e un driver NVIDIA compatibile, oppure usa --device cpu. '
                           'La scelta esplicita gpu non viene sostituita silenziosamente con CPU.')
    return torch.device('cuda:0' if available else 'cpu')


def file_sha256(path):
    """Impronta streaming: non duplica in RAM l'intero checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_config(config):
    if config.get("model_type") != "roberta" or config.get("architectures") != ["RobertaForSequenceClassification"]:
        raise ValueError("Architettura del checkpoint diversa dal CodeBERT SE verificato.")
    if config.get("id2label") != {str(i): f"LABEL_{i}" for i in range(3)}:
        raise ValueError("Mappa delle etichette del checkpoint diversa dalla revisione verificata.")
    if config.get("label2id") != {f"LABEL_{i}": i for i in range(3)}:
        raise ValueError("Mappa inversa delle etichette del checkpoint non valida.")
    if config.get("max_position_embeddings") != 514:
        raise ValueError("Lunghezza massima del checkpoint diversa da quella verificata.")


def validate_checkpoint(directory):
    """Conferma provenienza dichiarata e integrita' di tutti i file utilizzati."""
    directory = Path(directory)
    manifest = load(directory / MANIFEST_NAME)
    if (manifest.get("schema") != 1 or manifest.get("model_id") != MODEL_ID
            or manifest.get("revision") != MODEL_REVISION
            or manifest.get("id2label") != {str(k): v for k, v in ID2LABEL.items()}
            or manifest.get("label_mapping_source") != LABEL_MAPPING_SOURCE
            or set(manifest.get("files", {})) != set(CHECKPOINT_FILES)):
        raise ValueError("Manifest del modello incompatibile con il checkpoint fissato per questa tesi.")
    # Questi file aggiuntivi potrebbero modificare tokenizer o caricamento.
    if any((directory / name).exists() for name in ("added_tokens.json", "model.safetensors.index.json")):
        raise ValueError("La cartella del modello contiene file aggiuntivi non appartenenti al checkpoint verificato.")
    for name in CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file() or file_sha256(path) != manifest["files"][name]:
            raise ValueError(f"File del modello mancante o modificato: {name}. Ripristina una copia integra della cartella del modello.")
    _validate_config(load(directory / "config.json"))
    return manifest


def prepare_checkpoint(model_dir=None):
    """Scarica una sola volta i file pubblici; nessun token viene inviato."""
    directory = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    directory = directory.resolve()
    if (directory / MANIFEST_NAME).is_file():
        return directory, validate_checkpoint(directory)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Mancano le librerie CodeBERT. Installa le dipendenze del progetto da requirements.txt.") from exc
    directory.mkdir(parents=True, exist_ok=True)
    log("Preparazione CodeBERT SE: primo download del checkpoint pubblico; le esecuzioni successive lo riutilizzano.")
    try:
        snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                          local_dir=str(directory), allow_patterns=list(CHECKPOINT_FILES),
                          token=False, max_workers=2)
    except Exception as exc:
        raise RuntimeError("Download CodeBERT non completato. I file parziali sono conservati; ripeti lo stesso comando. "
                           + str(exc)) from exc
    for name in CHECKPOINT_FILES:
        if not (directory / name).is_file():
            raise RuntimeError("Il download del modello non contiene il file richiesto: " + name)
    _validate_config(load(directory / "config.json"))
    manifest = {"schema": 1, "model_id": MODEL_ID, "revision": MODEL_REVISION,
                "model_url": MODEL_URL, "license": "MIT",
                "id2label": {str(k): v for k, v in ID2LABEL.items()},
                "label_mapping_source": LABEL_MAPPING_SOURCE,
                "files": {name: file_sha256(directory / name) for name in CHECKPOINT_FILES}}
    dump(directory / MANIFEST_NAME, manifest)
    return directory, validate_checkpoint(directory)


def _validate_cached_result(value):
    allowed = {"ok", "too_short", "too_long", "language_uncertain_or_non_en"}
    if not isinstance(value, dict) or value.get("sentiment_status") not in allowed:
        raise ValueError("Risultato di sentiment in cache non valido.")
    if value["sentiment_status"] == "ok":
        probs = [value.get("p_" + label) for label in ID2LABEL.values()]
        if (value.get("label") not in ID2LABEL.values()
                or any(isinstance(p, bool) or not isinstance(p, (float, int))
                       or not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
                or abs(sum(probs) - 1) > 1e-5):
            raise ValueError("Punteggi di sentiment in cache non validi.")
    elif any("p_" + label in value for label in ID2LABEL.values()):
        raise ValueError("Un testo non valutabile non deve avere punteggi di sentiment.")


class PretrainedSentiment:
    """Provider compatibile con prepare_messages: score e score_many.

    Il modello e' condivisibile tra repository. Le cache dei punteggi, invece,
    sono nella directory cache passata dall'esperimento e non nel modello.
    """

    def __init__(self, cache, model_dir=None, device='cpu', batch_size=None, legacy_versions=None):
        execution_options(device, batch_size)
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            from langid.langid import LanguageIdentifier, model as lang_model
        except ImportError as exc:
            raise RuntimeError("Mancano le librerie CodeBERT. Installa le dipendenze del progetto da requirements.txt.") from exc
        self.torch = torch
        self.device = select_device(torch, device)
        self.batch_size = batch_size or (16 if self.device.type == 'cuda' else MICRO_BATCH_SIZE)
        device_name = torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'CPU'
        if self.device.type == 'cuda':
            # Mantiene FP32: nessuna quantizzazione, autocast o TF32 implicita.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        directory, manifest = prepare_checkpoint(model_dir)
        log(f"Carico CodeBERT SE in memoria ({device_name}, float32, batch {self.batch_size}); nessun addestramento.")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                          trust_remote_code=False, token=False)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(directory), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, torch_dtype=torch.float32, token=False)
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError("Impossibile caricare il checkpoint CodeBERT verificato. " + str(exc)) from exc
        self.language = LanguageIdentifier.from_modelstring(lang_model, norm_probs=True)
        versions = {}
        for name in SENTIMENT_PACKAGES:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "unknown"
        self.model_fingerprint = fingerprint(manifest)
        self.meta = {"backend": "codebert_pretrained_se", "model_id": MODEL_ID,
                     "model_revision": MODEL_REVISION, "model_url": MODEL_URL,
                     "model_manifest_sha256": self.model_fingerprint,
                     "label_mapping_source": LABEL_MAPPING_SOURCE,
                     "label_mapping": {str(k): v for k, v in ID2LABEL.items()},
                     "license": "MIT", "authors": ["Fabian C. Peña", "Steffen Herbold"],
                     "architecture": "RobertaForSequenceClassification (CodeBERT)",
                     "source_weights_dtype": "bfloat16", "inference_dtype": "float32",
                     "device": str(self.device), "device_name": device_name, "requested_device": device,
                     "batch_size": self.batch_size, "maximum_tokens": MAX_TOKENS,
                     "cuda_runtime": torch.version.cuda, "tf32": False,
                     "inference_sources": {}, "source_message_counts": {}, "cache_hits": 0, "new_forward_texts": 0,
                     "cache_reuse_policy": "Reuse verified scores for the same model/preprocessing and package releases, "
                                           "including CPU/CUDA variants. Each result records its source; mixed execution is explicit. "
                                           "Floating-point results may differ slightly across devices or batch sizes.",
                     "preprocessing": PREPROCESSING_VERSION, "minimum_words": MIN_WORDS,
                     "language": "en", "minimum_language_confidence": MIN_LANGUAGE_CONFIDENCE,
                     "oversized_text_policy": "not_scored; never silently truncate",
                     "local_training": False, "training_overlap_check": "unknown_for_external_checkpoint",
                     "test_report": None, "dataset": "External pretrained SE sentiment checkpoint; see authors' replication kit",
                     "versions": versions,
                     "limitations": "This is a published CodeBERT SE sentiment checkpoint, not SA4SE/BERT-CP. "
                                    "Training overlap with the target repository has not been verified. "
                                    "No held-out performance on the target project or probability calibration is claimed. "
                                    "Softmax scores describe text sentiment, never the probability of rage quitting."}
        identity = {"schema": 2, "model": self.model_fingerprint, "preprocessing": PREPROCESSING_VERSION,
                    "versions": versions, "device": str(self.device), "device_name": device_name,
                    "dtype": "float32", "batch_size": self.batch_size, "tf32": False}
        self.cache_identity = fingerprint(identity)
        self.cache = Path(cache) / ("codebert_" + self.cache_identity)
        self.cache.mkdir(parents=True, exist_ok=True)
        manifest_path = self.cache / 'inference_manifest.json'
        if manifest_path.exists() and load(manifest_path) != identity:
            raise ValueError('Manifest di esecuzione della cache incompatibile.')
        if not manifest_path.exists():
            dump(manifest_path, identity)
        self.cache_sources = [(self.cache, self.cache_identity, identity, False)]
        # Le cache nuove hanno un manifest verificabile; non si indovina il
        # dispositivo di una cache preesistente priva di metadati.
        for source_path in sorted(Path(cache).glob('codebert_*/inference_manifest.json')):
            if source_path == manifest_path:
                continue
            source = load(source_path)
            if (source.get('schema') == 2 and source.get('model') == self.model_fingerprint
                    and source.get('preprocessing') == PREPROCESSING_VERSION
                    and source.get('dtype') == 'float32'
                    and compatible_versions(source.get('versions', {}), versions)):
                digest = fingerprint(source)
                if source_path.parent.name != 'codebert_' + digest:
                    raise ValueError('Identità della cache di sentiment modificata.')
                self.cache_sources.append((source_path.parent, digest, source, False))
        for prior_versions in [versions] + list(legacy_versions or []):
            if not compatible_versions(prior_versions, versions):
                continue
            legacy = {'model': self.model_fingerprint, 'preprocessing': PREPROCESSING_VERSION,
                      'versions': prior_versions, 'device': 'cpu', 'dtype': 'float32'}
            digest = fingerprint(legacy)
            directory = Path(cache) / ('codebert_' + digest)
            if directory.is_dir() and not any(item[1] == digest for item in self.cache_sources):
                self.cache_sources.append((directory, digest, dict(legacy, batch_size=MICRO_BATCH_SIZE,
                                           legacy_cpu_cache=True), True))
        self.memo = {}
        self.processed = 0

    def _cache_key(self, text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get_cached(self, text):
        key = self._cache_key(text)
        if key in self.memo:
            self.meta['cache_hits'] += 1
            return dict(self.memo[key], clean_text=text)
        for directory, source_id, source, legacy in self.cache_sources:
            path = directory / (key + '.json')
            if not path.is_file():
                continue
            saved = load(path)
            if (saved.get('schema') != (1 if legacy else 2) or saved.get('text_sha256') != key
                    or (not legacy and saved.get('source') != source_id)):
                raise ValueError('Cache di sentiment incompatibile: ' + str(path))
            value = saved.get('result')
            _validate_cached_result(value)
            value = dict(value, sentiment_source=source_id)
            self.meta['inference_sources'][source_id] = source
            self.meta['cache_hits'] += 1
            self.memo[key] = value
            return dict(value, clean_text=text)
        return None

    def _save_cached(self, text, result):
        value = {k: v for k, v in result.items() if k not in ('clean_text', 'sentiment_source')}
        _validate_cached_result(value)
        key = self._cache_key(text)
        dump(self.cache / (key + ".json"), {"schema": 2, "text_sha256": key,
                                            "source": self.cache_identity, "result": value})
        self.meta['inference_sources'][self.cache_identity] = self.cache_sources[0][2]
        value['sentiment_source'] = self.cache_identity
        # Il file locale conserva i punteggi senza ripetere il testo privato.
        if len(self.memo) >= 10000:
            self.memo.clear()
        self.memo[key] = value
        return dict(value, clean_text=text)

    def score(self, raw_text):
        return self.score_many([raw_text])[0]

    def score_many(self, raw_texts):
        raw_texts = list(raw_texts)
        results = [None] * len(raw_texts)
        pending = {}
        for i, raw in enumerate(raw_texts):
            text = clean_text(raw)
            if len(re.findall(r"\b\w+\b", text)) < MIN_WORDS:
                results[i] = {"sentiment_status": "too_short", "clean_text": text}
                continue
            cached = self._get_cached(text)
            if cached is not None:
                results[i] = cached
            else:
                pending.setdefault(text, []).append(i)
        eligible = []
        base_results = {}
        for text, indices in pending.items():
            language, confidence = self.language.classify(text)
            confidence = float(confidence)
            base = {"language": language, "language_confidence": round(confidence, 6)}
            if language != "en" or confidence < MIN_LANGUAGE_CONFIDENCE:
                result = self._save_cached(text, dict(base, sentiment_status="language_uncertain_or_non_en"))
                for index in indices:
                    results[index] = dict(result)
            else:
                eligible.append(text)
                base_results[text] = base
        for start in range(0, len(eligible), self.batch_size):
            texts = eligible[start:start + self.batch_size]
            encoded = self.tokenizer(texts, add_special_tokens=True, truncation=False,
                                     padding=False, return_attention_mask=True, verbose=False)
            valid_texts, features = [], []
            for index, text in enumerate(texts):
                length = len(encoded["input_ids"][index])
                if length > MAX_TOKENS:
                    result = self._save_cached(text, dict(base_results[text], sentiment_status="too_long",
                                                         token_count=length, maximum_tokens=MAX_TOKENS))
                    for result_index in pending[text]:
                        results[result_index] = dict(result)
                else:
                    valid_texts.append(text)
                    features.append({key: values[index] for key, values in encoded.items()})
                    base_results[text]["token_count"] = length
            if valid_texts:
                batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                try:
                    with self.torch.inference_mode():
                        logits = self.model(**batch).logits
                        probabilities = self.torch.softmax(logits.float(), dim=-1).cpu().tolist()
                except self.torch.cuda.OutOfMemoryError as exc:
                    raise RuntimeError('Memoria GPU insufficiente. Ripeti con --device gpu --batch-size '
                                       + str(max(1, self.batch_size // 2))
                                       + '; i punteggi già salvati vengono riutilizzati.') from exc
                self.meta['new_forward_texts'] += len(valid_texts)
                for text, probs in zip(valid_texts, probabilities):
                    if len(probs) != len(ID2LABEL):
                        raise RuntimeError("Il modello non restituisce le tre classi verificate.")
                    result = dict(base_results[text], sentiment_status="ok",
                                  label=ID2LABEL[max(range(len(probs)), key=lambda i: probs[i])],
                                  **{"p_" + label: float(probs[index]) for index, label in ID2LABEL.items()})
                    result = self._save_cached(text, result)
                    for result_index in pending[text]:
                        results[result_index] = dict(result)
        previous = self.processed
        self.processed += len(raw_texts)
        if self.processed // 64 > previous // 64:
            log(f"Sentiment CodeBERT: {self.processed} testi elaborati (cache inclusa).")
        if any(value is None for value in results):
            raise RuntimeError("Il modello non ha prodotto un esito per tutti i testi richiesti.")
        for result in results:
            source = result.get('sentiment_source')
            if source:
                counts = self.meta['source_message_counts']
                counts[source] = counts.get(source, 0) + 1
        return results
