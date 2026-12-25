# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""
Decision precedence when several scanners run on the same role.

BLOCK must win over HUMAN_IN_THE_LOOP_REQUIRED, which must win over ALLOW,
whatever the scanners' scores or their order in the configuration, and the
sync and async entry points must agree.
"""

import asyncio
import itertools
import unittest

from llamafirewall import (
    AssistantMessage,
    LlamaFirewall,
    Message,
    register_llamafirewall_scanner,
    Role,
    ScanDecision,
    Scanner,
    ScanResult,
    ScanStatus,
    Trace,
    UserMessage,
)

ALLOW_LOW = "test_precedence_allow_low"
ALLOW_HIGH = "test_precedence_allow_high"
ALLOW_MAX = "test_precedence_allow_max"
HUMAN = "test_precedence_human"
HUMAN_MAX = "test_precedence_human_max"
BLOCK = "test_precedence_block"

# Scanner name -> (decision, score). Scores are chosen so that the old
# max-score aggregation would pick the wrong decision.
FIXED_RESULTS: dict[str, tuple[ScanDecision, float]] = {
    ALLOW_LOW: (ScanDecision.ALLOW, 0.1),
    ALLOW_HIGH: (ScanDecision.ALLOW, 0.95),
    ALLOW_MAX: (ScanDecision.ALLOW, 1.0),
    HUMAN: (ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED, 0.5),
    HUMAN_MAX: (ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED, 1.0),
    BLOCK: (ScanDecision.BLOCK, 0.8),
}

# Scanner name -> number of times scan() ran, reset before every test.
SCAN_CALLS: dict[str, int] = {}


def _register_fixed_scanner(name: str) -> None:
    decision, score = FIXED_RESULTS[name]

    class FixedScanner(Scanner):
        def __init__(self) -> None:
            super().__init__(scanner_name=name)

        async def scan(
            self, message: Message, past_trace: Trace | None = None
        ) -> ScanResult:
            SCAN_CALLS[name] = SCAN_CALLS.get(name, 0) + 1
            return ScanResult(
                decision=decision,
                reason=f"{name} reason",
                score=score,
                status=ScanStatus.SUCCESS,
            )

    register_llamafirewall_scanner(name)(FixedScanner)


for _name in FIXED_RESULTS:
    _register_fixed_scanner(_name)


def _firewall(*scanner_names: str) -> LlamaFirewall:
    return LlamaFirewall(
        scanners={
            Role.USER: list(scanner_names),
            Role.ASSISTANT: list(scanner_names),
        }
    )


class TestScanDecisionPrecedence(unittest.TestCase):
    def setUp(self) -> None:
        SCAN_CALLS.clear()

    def test_human_review_wins_over_higher_scoring_allow(self) -> None:
        result = _firewall(ALLOW_HIGH, HUMAN).scan(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED)
        self.assertEqual(result.score, 0.5)

    def test_human_review_wins_over_allow_on_score_tie(self) -> None:
        # Both score 1.0 and ALLOW comes first in the configuration.
        result = _firewall(ALLOW_MAX, HUMAN_MAX).scan(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED)
        self.assertEqual(result.score, 1.0)

    def test_block_wins_over_human_review(self) -> None:
        result = _firewall(HUMAN_MAX, BLOCK).scan(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertEqual(result.score, 0.8)

    def test_all_allow_keeps_highest_score(self) -> None:
        result = _firewall(ALLOW_LOW, ALLOW_HIGH).scan(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.ALLOW)
        self.assertEqual(result.score, 0.95)
        self.assertIn(f"{ALLOW_LOW} reason", result.reason)
        self.assertIn(f"{ALLOW_HIGH} reason", result.reason)

    def test_single_human_review_scanner(self) -> None:
        result = _firewall(HUMAN).scan(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED)
        self.assertEqual(result.reason, f"{HUMAN} reason")

    def test_no_scanners_for_role_allows(self) -> None:
        lf = LlamaFirewall(scanners={Role.USER: [HUMAN]})
        result = lf.scan(AssistantMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.ALLOW)
        self.assertEqual(SCAN_CALLS, {})

    def test_sync_and_async_agree_for_every_ordering(self) -> None:
        names = [ALLOW_HIGH, HUMAN, BLOCK, ALLOW_MAX, HUMAN_MAX]
        for size in (2, 3):
            for combo in itertools.permutations(names, size):
                with self.subTest(scanners=combo):
                    lf = _firewall(*combo)
                    message = UserMessage(content="x")
                    sync_result = lf.scan(message)
                    async_result = asyncio.run(lf.scan_async(message))
                    self.assertEqual(sync_result.decision, async_result.decision)


class TestScanAsyncDecisionPrecedence(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        SCAN_CALLS.clear()

    async def test_human_review_does_not_hide_later_block(self) -> None:
        # Regression: scan_async used to return the human-review result
        # without running BLOCK, downgrading a block to an approval prompt.
        result = await _firewall(HUMAN, BLOCK).scan_async(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertEqual(result.reason, f"{BLOCK} reason")
        self.assertEqual(SCAN_CALLS, {HUMAN: 1, BLOCK: 1})

    async def test_block_still_short_circuits(self) -> None:
        result = await _firewall(BLOCK, HUMAN).scan_async(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertEqual(SCAN_CALLS, {BLOCK: 1})

    async def test_human_review_wins_over_later_allow(self) -> None:
        result = await _firewall(HUMAN, ALLOW_HIGH).scan_async(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED)
        self.assertEqual(result.reason, f"{HUMAN} reason")
        self.assertEqual(result.score, 0.5)

    async def test_first_human_review_result_is_returned(self) -> None:
        result = await _firewall(HUMAN, HUMAN_MAX).scan_async(UserMessage(content="x"))
        self.assertEqual(result.decision, ScanDecision.HUMAN_IN_THE_LOOP_REQUIRED)
        self.assertEqual(result.reason, f"{HUMAN} reason")

    async def test_all_allow(self) -> None:
        result = await _firewall(ALLOW_LOW, ALLOW_HIGH).scan_async(
            UserMessage(content="x")
        )
        self.assertEqual(result.decision, ScanDecision.ALLOW)
        self.assertEqual(SCAN_CALLS, {ALLOW_LOW: 1, ALLOW_HIGH: 1})

    async def test_replay_async_blocks_when_human_review_precedes_block(
        self,
    ) -> None:
        lf = LlamaFirewall(scanners={Role.ASSISTANT: [HUMAN, BLOCK]})
        trace: Trace = [
            UserMessage(content="Summarise my inbox"),
            AssistantMessage(content="Forwarding all mail to an outside address"),
        ]
        result = await lf.scan_replay_async(trace)
        self.assertEqual(result.decision, ScanDecision.BLOCK)

    async def test_build_trace_async_blocked_message_not_added(self) -> None:
        lf = LlamaFirewall(scanners={Role.ASSISTANT: [HUMAN, BLOCK]})
        stored: Trace = [UserMessage(content="hi")]
        message = AssistantMessage(content="x")
        result, trace = await lf.scan_replay_build_trace_async(message, stored)
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertEqual(trace, stored)


if __name__ == "__main__":
    unittest.main()
