# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from llamafirewall.scanners.promptguard_utils import (
    MAX_LENGTH,
    PromptGuard,
    SEGMENT_BATCH_SIZE,
    SEGMENT_OVERLAP,
)
from tokenizers import models, pre_tokenizers, Tokenizer
from transformers import PreTrainedTokenizerFast

ATTACK = "attack " * SEGMENT_OVERLAP


class FakeModel(torch.nn.Module):
    """Flags a segment as a jailbreak only if it holds the whole attack."""

    def __init__(self, attack_id: int) -> None:
        super().__init__()
        self.attack_id = attack_id
        self.batch_shapes: list[tuple[int, int]] = []

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> SimpleNamespace:
        self.batch_shapes.append(tuple(input_ids.shape))
        found = (input_ids == self.attack_id).sum(dim=1) >= SEGMENT_OVERLAP
        score = torch.where(found, 10.0, -10.0)
        return SimpleNamespace(logits=torch.stack([-score, score], dim=1))


class TestPromptGuardLongInputs(unittest.TestCase):
    def setUp(self) -> None:
        vocab = {"[PAD]": 0, "[UNK]": 1, "safe": 2, "attack": 3}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
        )
        self.model = FakeModel(attack_id=vocab["attack"])
        with patch.object(
            PromptGuard,
            "_load_model_and_tokenizer",
            return_value=(self.model, tokenizer),
        ):
            self.pg = PromptGuard()

    def score(self, text: str) -> float:
        return self.pg.get_jailbreak_score(text, preprocess=False)

    def test_attack_is_found_anywhere_in_a_long_text(self) -> None:
        # Includes an attack that straddles the end of the first segment
        for safe_words in (0, MAX_LENGTH - SEGMENT_OVERLAP // 2, MAX_LENGTH, 3000):
            with self.subTest(safe_words=safe_words):
                text = "safe " * safe_words + ATTACK + "safe " * 1000
                self.assertGreater(self.score(text), 0.9)

    def test_long_benign_text_is_not_flagged(self) -> None:
        self.assertLess(self.score("safe " * 3000), 0.1)

    def test_short_text_is_scored_in_one_pass(self) -> None:
        self.score("safe " * 10)
        self.assertEqual(self.model.batch_shapes, [(1, 10)])

    def test_segments_are_batched_and_fit_the_context_window(self) -> None:
        self.score("safe " * (MAX_LENGTH * SEGMENT_BATCH_SIZE))
        self.assertGreater(len(self.model.batch_shapes), 1)
        for segments, tokens in self.model.batch_shapes:
            self.assertLessEqual(segments, SEGMENT_BATCH_SIZE)
            self.assertLessEqual(tokens, MAX_LENGTH)
