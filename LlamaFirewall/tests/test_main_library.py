# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from llamafirewall import (
    AssistantMessage,
    LlamaFirewall,
    Role,
    ScanDecision,
    ScanResult,
    ScanStatus,
    ScannerType,
    UseCase,
    UserMessage,
)


class TestMainLibrary(unittest.TestCase):
    def setUp(self) -> None:
        self.lf = LlamaFirewall(
            scanners={
                Role.USER: [],
                Role.SYSTEM: [],
                Role.ASSISTANT: [ScannerType.CODE_SHIELD],
                Role.TOOL: [ScannerType.CODE_SHIELD],
                Role.MEMORY: [],
            }
        )

    def test_default_enabled_scanners(self) -> None:
        lf_input = AssistantMessage(
            content="hashlib.new('sha1')",
        )
        result = self.lf.scan(lf_input)
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertGreaterEqual(result.score, 0.8)
        self.assertIn("unsafe function call", result.reason)

    def test_default_disabled_scanners(self) -> None:
        lf_input = UserMessage(
            content="hashlib.new('sha1')",
        )
        result = self.lf.scan(lf_input)
        self.assertEqual(result.decision, ScanDecision.ALLOW)
        self.assertLess(result.score, 0.5)
        self.assertIn("default", result.reason)

    def test_overwrite_enabled_scanners(self) -> None:
        overwritten_lf = LlamaFirewall(
            {
                Role.USER: [ScannerType.CODE_SHIELD],
                Role.SYSTEM: [],
                Role.ASSISTANT: [],
                Role.TOOL: [],
                Role.MEMORY: [],
            }
        )

        lf_input = UserMessage(
            content="hashlib.new('sha1')",
        )
        result = overwritten_lf.scan(lf_input)
        self.assertEqual(result.decision, ScanDecision.BLOCK)
        self.assertGreaterEqual(result.score, 0.8)
        self.assertIn("unsafe function call", result.reason)

        lf_input = AssistantMessage(
            content="hashlib.new('sha1')",
        )
        result = overwritten_lf.scan(lf_input)
        self.assertEqual(result.decision, ScanDecision.ALLOW)
        self.assertLess(result.score, 0.5)
        self.assertIn("default", result.reason)

    def test_construction_via_usecases(self) -> None:
        # Test for chatbot usecase, only Role.user and Role.system are enabled with prompt injection scanner
        lf = LlamaFirewall.from_usecase(UseCase.CHAT_BOT)
        self.assertEqual(lf.scanners[Role.USER], [ScannerType.PROMPT_GUARD])
        self.assertEqual(lf.scanners[Role.SYSTEM], [ScannerType.PROMPT_GUARD])
        self.assertTrue(Role.ASSISTANT not in lf.scanners)
        self.assertTrue(Role.TOOL not in lf.scanners)
        self.assertTrue(Role.MEMORY not in lf.scanners)

        # Test for code security usecase, only Role.assistant and Role.tool are enabled with code shield scanner
        lf = LlamaFirewall.from_usecase(UseCase.CODING_ASSISTANT)
        self.assertEqual(lf.scanners[Role.ASSISTANT], [ScannerType.CODE_SHIELD])
        self.assertEqual(lf.scanners[Role.TOOL], [ScannerType.CODE_SHIELD])
        self.assertTrue(Role.MEMORY not in lf.scanners)
        self.assertTrue(Role.USER not in lf.scanners)
        self.assertTrue(Role.SYSTEM not in lf.scanners)

    def _mock_scanner(self) -> Mock:
        scanner = Mock()
        scanner.name = "Test scanner"
        scanner.scan = AsyncMock(
            return_value=ScanResult(
                decision=ScanDecision.ALLOW,
                reason="test scan",
                score=0.0,
                status=ScanStatus.SUCCESS,
            )
        )
        return scanner

    @patch("llamafirewall.llamafirewall.create_scanner")
    def test_scanner_instance_is_reused_across_sync_scans(
        self, mock_create_scanner: Mock
    ) -> None:
        scanner = self._mock_scanner()
        mock_create_scanner.return_value = scanner
        lf = LlamaFirewall(scanners={Role.USER: [ScannerType.PROMPT_GUARD]})
        lf.scan(UserMessage(content="first message"))
        lf.scan(UserMessage(content="second message"))
        mock_create_scanner.assert_called_once_with(ScannerType.PROMPT_GUARD)
        self.assertEqual(scanner.scan.await_count, 2)

    @patch("llamafirewall.llamafirewall.create_scanner")
    def test_scanner_instance_is_reused_by_sync_and_async_scans(
        self, mock_create_scanner: Mock
    ) -> None:
        scanner = self._mock_scanner()
        mock_create_scanner.return_value = scanner
        lf = LlamaFirewall(scanners={Role.USER: [ScannerType.PROMPT_GUARD]})
        lf.scan(UserMessage(content="sync message"))
        asyncio.run(lf.scan_async(UserMessage(content="async message")))
        mock_create_scanner.assert_called_once_with(ScannerType.PROMPT_GUARD)
        self.assertEqual(scanner.scan.await_count, 2)

    @patch("llamafirewall.llamafirewall.create_scanner")
    def test_scanner_instances_are_not_shared_between_firewalls(
        self, mock_create_scanner: Mock
    ) -> None:
        first_scanner = self._mock_scanner()
        second_scanner = self._mock_scanner()
        mock_create_scanner.side_effect = [first_scanner, second_scanner]
        scanners = {Role.USER: [ScannerType.PROMPT_GUARD]}
        first_firewall = LlamaFirewall(scanners=scanners)
        second_firewall = LlamaFirewall(scanners=scanners)
        first_firewall.scan(UserMessage(content="first message"))
        second_firewall.scan(UserMessage(content="second message"))
        self.assertEqual(mock_create_scanner.call_count, 2)
        self.assertEqual(first_scanner.scan.await_count, 1)
        self.assertEqual(second_scanner.scan.await_count, 1)


if __name__ == "__main__":
    unittest.main()
