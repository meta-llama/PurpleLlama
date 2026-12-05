# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from types import SimpleNamespace

from ..tokenizer_mia_benchmark import membership_metrics, score_datasets


class _WordTokenizer:
    """Stub: one token per known word, one token per character otherwise."""

    def __init__(self, vocab: set[str]) -> None:
        self.vocab = vocab

    def encode(self, sequence: str) -> SimpleNamespace:
        ids = []
        for word in sequence.split():
            ids += [0] if word in self.vocab else [0] * len(word)
        return SimpleNamespace(ids=ids)


class TestTokenizerMIA(unittest.TestCase):
    def test_metrics(self) -> None:
        perfect = membership_metrics([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
        self.assertEqual(perfect["roc_auc"], 1.0)
        self.assertEqual(perfect["balanced_accuracy"], 1.0)
        self.assertEqual(perfect["tpr_at_1pct_fpr"], 1.0)
        tied = membership_metrics([0.5, 0.5], [True, False])
        self.assertEqual(tied["roc_auc"], 0.5)
        self.assertEqual(tied["tpr_at_1pct_fpr"], 0.0)
        with self.assertRaises(ValueError):
            membership_metrics([0.5], [True])

    def test_member_compresses_better(self) -> None:
        datasets = [
            {"dataset": "seen", "member": True, "texts": ["secret alpha", "alpha"]},
            {"dataset": "unseen", "member": False, "texts": ["public beta"]},
        ]
        target = _WordTokenizer({"secret", "alpha"})
        results = score_datasets(datasets, target)
        self.assertGreater(results[0]["score"], results[1]["score"])
        # Calibrating against a reference that knows the same words cancels the signal.
        calibrated = score_datasets(
            datasets, target, _WordTokenizer({"secret", "alpha"})
        )
        self.assertEqual(calibrated[0]["score"], 1.0)
        stats = membership_metrics(
            [r["score"] for r in results], [r["member"] for r in results]
        )
        self.assertEqual(stats["roc_auc"], 1.0)
