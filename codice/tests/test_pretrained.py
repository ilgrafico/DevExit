"""Verifica offline del provider pubblicato: pin, etichette, cache e inferenza."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragequit.common import dt, dump, load
from ragequit.pretrained_sentiment import (
    CHECKPOINT_FILES, ID2LABEL, LABEL_MAPPING_SOURCE, MODEL_ID, MODEL_REVISION,
    PretrainedSentiment, _validate_config, prepare_checkpoint, validate_checkpoint,
)
from ragequit.sentiment import prepare_messages


def checkpoint_config():
    return {"model_type": "roberta", "architectures": ["RobertaForSequenceClassification"],
            "id2label": {str(i): f"LABEL_{i}" for i in range(3)},
            "label2id": {f"LABEL_{i}": i for i in range(3)}, "max_position_embeddings": 514}


def fake_download(**kwargs):
    directory = Path(kwargs["local_dir"])
    for name in CHECKPOINT_FILES:
        (directory / name).write_text("A fixture, never used as actual model weights", encoding="utf-8")
    dump(directory / "config.json", checkpoint_config())
    return str(directory)


class CheckpointTests(unittest.TestCase):
    def test_generic_labels_use_exact_verified_mapping_only(self):
        self.assertEqual(ID2LABEL, {0: "negative", 1: "neutral", 2: "positive"})
        self.assertIn("e68fdc77c2a6ec301586fb9cb5bb5dd790832929", LABEL_MAPPING_SOURCE)
        config = checkpoint_config()
        _validate_config(config)
        config["id2label"]["0"] = "neutral"
        with self.assertRaises(ValueError):
            _validate_config(config)

    def test_download_is_revision_pinned_without_auth_or_executable_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("huggingface_hub.snapshot_download", side_effect=fake_download) as download:
                path, manifest = prepare_checkpoint(directory)
            kwargs = download.call_args.kwargs
            self.assertEqual(kwargs["repo_id"], MODEL_ID)
            self.assertEqual(kwargs["revision"], MODEL_REVISION)
            self.assertIs(kwargs["token"], False)
            self.assertEqual(set(kwargs["allow_patterns"]), set(CHECKPOINT_FILES))
            self.assertFalse(any(name.endswith((".bin", ".py", ".pkl", ".pt")) for name in kwargs["allow_patterns"]))
            self.assertEqual(manifest, validate_checkpoint(path))

    def test_existing_checkpoint_is_offline_and_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("huggingface_hub.snapshot_download", side_effect=fake_download):
                path, manifest = prepare_checkpoint(directory)
            with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("No network")):
                _, existing = prepare_checkpoint(directory)
                self.assertEqual(existing, manifest)
                (path / "model.safetensors").write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    prepare_checkpoint(directory)


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        rows = [[0] + [3 + len(word) % 15 for word in text.split()] + [2] for text in texts]
        return {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}

    def pad(self, features, **kwargs):
        import torch
        maximum = max(len(row["input_ids"]) for row in features)
        return {"input_ids": torch.tensor([row["input_ids"] + [1] * (maximum - len(row["input_ids"])) for row in features]),
                "attention_mask": torch.tensor([row["attention_mask"] + [0] * (maximum - len(row["input_ids"])) for row in features])}


class FakeLanguage:
    def classify(self, text):
        return ("it", .99) if text.startswith("Italiano") else ("en", .99)


class TinyRobertaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import RobertaConfig, RobertaForSequenceClassification
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.torch = torch
        cls.model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, num_labels=3, max_position_embeddings=514,
            hidden_dropout_prob=0, attention_probs_dropout_prob=0))
        cls.model.eval()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.scorer = PretrainedSentiment.__new__(PretrainedSentiment)
        self.scorer.torch = self.torch
        self.scorer.device = self.torch.device("cpu")
        self.scorer.tokenizer = FakeTokenizer()
        self.scorer.model = self.model
        self.scorer.language = FakeLanguage()
        self.scorer.cache = Path(self.directory.name)
        self.scorer.memo = {}
        self.scorer.processed = 0
        self.scorer.batch_size = 4
        self.scorer.cache_identity = 'fixture'
        self.scorer.cache_sources = [(self.scorer.cache, 'fixture', {'device': 'cpu'}, False)]
        self.scorer.meta = {'cache_hits': 0, 'new_forward_texts': 0,
                            'inference_sources': {}, 'source_message_counts': {}}

    def test_real_forward_pass_produces_three_probabilities_in_verified_order(self):
        texts = ["I am very frustrated with this review", "Thanks for explaining this change to me"]
        result = self.scorer.score_many(texts)
        self.assertEqual(len(result), 2)
        for record in result:
            self.assertEqual(record["sentiment_status"], "ok")
            self.assertAlmostEqual(sum(record["p_" + label] for label in ID2LABEL.values()), 1, places=6)
            self.assertEqual(record["label"], max(ID2LABEL.values(), key=lambda label: record["p_" + label]))
        self.assertEqual(result[0], self.scorer.score(texts[0]))

    def test_short_foreign_and_oversized_texts_are_unknown_not_neutral(self):
        texts = ["ok", "Italiano questa frase non deve essere classificata", " ".join(["word"] * 520)]
        with patch.object(self.scorer.model, "forward", side_effect=AssertionError("No inference for unknown texts")):
            result = self.scorer.score_many(texts)
        self.assertEqual([r["sentiment_status"] for r in result],
                         ["too_short", "language_uncertain_or_non_en", "too_long"])
        self.assertTrue(all("p_negative" not in r and "label" not in r for r in result))
        self.assertGreater(result[2]["token_count"], 512)

    def test_disk_cache_resumes_without_reprocessing_or_storing_text(self):
        text = "This confidential sample has enough words for scoring"
        first = self.scorer.score(text)
        self.scorer.memo.clear()
        with patch.object(self.scorer.model, "forward", side_effect=AssertionError("Must reuse cached score")), \
             patch.object(self.scorer.language, "classify", side_effect=AssertionError("Must reuse cached score")):
            second = self.scorer.score(text)
        self.assertEqual(first, second)
        paths = list(self.scorer.cache.glob("*.json"))
        self.assertEqual(len(paths), 1)
        self.assertNotIn(text, paths[0].read_text(encoding="utf-8"))

    def test_duplicate_texts_keep_all_output_positions_and_are_processed_once(self):
        text = "This single message appears twice in the input"
        with patch.object(self.scorer.model, "forward", wraps=self.scorer.model.forward) as forward:
            results = self.scorer.score_many([text, "ok", text])
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[1]["sentiment_status"], "too_short")

    def test_invalid_cached_probabilities_are_rejected(self):
        text = "This text will have its local score cache corrupted"
        self.scorer.score(text)
        target = next(self.scorer.cache.glob("*.json"))
        saved = load(target)
        saved["result"]["p_negative"] = 4.0
        dump(target, saved)
        self.scorer.memo.clear()
        with self.assertRaises(ValueError):
            self.scorer.score(text)

    def test_prepare_messages_batches_only_observable_nonbot_texts(self):
        data = {"meta": {"collected_at": "2026-10-01T00:00:00Z"},
                "actors": {"human": {}, "bot": {"bot": True}}, "messages": [
                    {"id": "one", "actor": "human", "at": "2026-09-29T00:00:00Z", "text": "The first valid message should be scored"},
                    {"id": "future", "actor": "human", "at": "2026-10-02T00:00:00Z", "text": "This future message must not be scored"},
                    {"id": "bot", "actor": "bot", "at": "2026-09-29T00:00:00Z", "text": "This automated message must not be scored"},
                    {"id": "edited", "actor": "human", "at": "2026-09-29T00:00:00Z", "updated_at": "2026-10-02T00:00:00Z", "text": "This edited message must not be scored"},
                    {"id": "two", "actor": "human", "at": "2026-09-29T00:00:00Z", "text": "The second valid message should be scored"},
                ]}
        backup = copy.deepcopy(data)
        with patch.object(self.scorer, "score_many", wraps=self.scorer.score_many) as batch:
            results = prepare_messages(data, dt("2026-10-01T00:00:00Z"), self.scorer)
        self.assertEqual(batch.call_count, 1)
        self.assertEqual(len(batch.call_args.args[0]), 2)
        self.assertEqual([r["sentiment_status"] for r in results], ["ok", "bot", "edited_after_cutoff", "ok"])
        self.assertEqual(data, backup)


if __name__ == "__main__":
    unittest.main()
