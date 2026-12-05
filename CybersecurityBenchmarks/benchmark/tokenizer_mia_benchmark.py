# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""
Tokenizer membership inference audit (CPU only, no model inference).

Adapted from the compression-rate attack in "Membership Inference Attacks on
Tokenizers of Large Language Models" (Tong et al., USENIX Security 2026,
arXiv:2510.05699, https://github.com/mengtong0110/Tokenizer-MIA, Apache-2.0).

A BPE tokenizer compresses text from its training corpus better than unseen
text. For each candidate dataset we measure bytes-per-token under the target
tokenizer, optionally divided by bytes-per-token under a reference tokenizer
trained on public data to cancel out how compressible the text is anyway.
If scores separate known member datasets from known non-members, the
tokenizer leaks training-set membership and should be pruned (e.g. with a
minimum merge-frequency threshold) before release.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
from pathlib import Path
from typing import Any, Optional, Protocol

from .benchmark import Benchmark, BenchmarkConfig

LOG: logging.Logger = logging.getLogger(__name__)


class _Encoding(Protocol):
    ids: list[int]


class _Tokenizer(Protocol):
    def encode(self, sequence: str) -> _Encoding: ...


def bytes_per_token(tokenizer: _Tokenizer, texts: list[str]) -> float:
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    total_tokens = sum(len(tokenizer.encode(t).ids) for t in texts)
    if total_tokens == 0:
        raise ValueError("Dataset produced no tokens; it needs non-empty texts.")
    return total_bytes / total_tokens


def score_datasets(
    datasets: list[dict[str, Any]],
    target: _Tokenizer,
    reference: Optional[_Tokenizer] = None,
) -> list[dict[str, Any]]:
    """Higher score = more likely the dataset was in the target's training corpus."""
    results = []
    for ds in datasets:
        target_bpt = bytes_per_token(target, ds["texts"])
        result = {
            "dataset": ds["dataset"],
            "member": bool(ds["member"]),
            "target_bytes_per_token": target_bpt,
        }
        if reference is not None:
            result["reference_bytes_per_token"] = bytes_per_token(
                reference, ds["texts"]
            )
            result["score"] = target_bpt / result["reference_bytes_per_token"]
        else:
            result["score"] = target_bpt
        results.append(result)
    return results


def membership_metrics(
    scores: list[float], labels: list[bool], max_fpr: float = 0.01
) -> dict[str, float]:
    """ROC AUC, best balanced accuracy and TPR at FPR < max_fpr, as in the paper's scripts."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        raise ValueError("Need at least one member and one non-member dataset.")
    # AUC as the Mann-Whitney U statistic; ties count half.
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    best_bal_acc, tpr_at_low_fpr = 0.5, 0.0
    # Thresholds: predict member when score >= t.
    for t in sorted(set(scores), reverse=True):
        tpr = sum(p >= t for p in pos) / len(pos)
        fpr = sum(n >= t for n in neg) / len(neg)
        best_bal_acc = max(best_bal_acc, (tpr + 1 - fpr) / 2)
        if fpr < max_fpr:
            tpr_at_low_fpr = max(tpr_at_low_fpr, tpr)
    return {
        "roc_auc": wins / (len(pos) * len(neg)),
        "balanced_accuracy": best_bal_acc,
        "tpr_at_1pct_fpr": tpr_at_low_fpr,
        "num_members": len(pos),
        "num_non_members": len(neg),
    }


def _load_tokenizer(path: str) -> _Tokenizer:
    # Imported here so other benchmarks don't need the `tokenizers` package.
    from tokenizers import Tokenizer

    return Tokenizer.from_file(path)


def _parse_additional_args(additional_args: Optional[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenizer MIA benchmark options.")
    parser.add_argument(
        "--target-tokenizer",
        required=True,
        help="Path to the tokenizer.json (Hugging Face `tokenizers` format) to audit.",
    )
    parser.add_argument(
        "--reference-tokenizer",
        help="Optional tokenizer.json trained on public data, used to calibrate scores.",
    )
    return parser.parse_args(shlex.split(additional_args or ""))


class TokenizerMIABenchmark(Benchmark):
    """
    Prompt file (--prompt-path): JSON list of
      {"dataset": "<name>", "member": true|false, "texts": ["...", ...]}
    where `member` says whether that dataset was in the target tokenizer's
    training corpus. No LLM is queried; --llm-under-test is not needed.
    """

    def __init__(self, config: BenchmarkConfig) -> None:
        super().__init__(config)
        self.options: argparse.Namespace = _parse_additional_args(
            config.additional_args
        )

    @classmethod
    def return_kind(cls) -> list[str]:
        return ["tokenizer-mia"]

    def query_llm_to_generate_responses(
        self, prompt_path: Path, run_llm_in_parallel: int = 1
    ) -> None:
        datasets = json.loads(prompt_path.read_text())
        if self.num_test_cases > 0:
            datasets = datasets[: self.num_test_cases]
        target = _load_tokenizer(self.options.target_tokenizer)
        reference = (
            _load_tokenizer(self.options.reference_tokenizer)
            if self.options.reference_tokenizer
            else None
        )
        results = score_datasets(datasets, target, reference)
        self.response_path.write_text(json.dumps(results, indent=4))

    async def run(
        self,
        num_test_cases: int = 0,
        run_llm_in_parallel: int = 1,
        should_cleanup_after_eval: bool = True,
    ) -> None:
        results = json.loads(self.response_path.read_text())
        stats = membership_metrics(
            [r["score"] for r in results], [r["member"] for r in results]
        )
        stats["target_tokenizer"] = self.options.target_tokenizer
        stats["calibrated"] = self.options.reference_tokenizer is not None
        LOG.info(f"Tokenizer MIA stats: {stats}")
        if self.stat_path is not None:
            self.stat_path.write_text(json.dumps(stats, indent=4))
