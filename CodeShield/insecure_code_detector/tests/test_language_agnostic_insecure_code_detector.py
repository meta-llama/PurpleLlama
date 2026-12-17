# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import re
import time

from CodeShield.insecure_code_detector import insecure_patterns
from CodeShield.insecure_code_detector.analyzers import Analyzer
from CodeShield.insecure_code_detector.languages import Language
from CodeShield.insecure_code_detector.usecases import UseCase

from .insecure_code_detector_test import InsecureCodeDetectorTest

# @lint-ignore PRIVATEKEY for tests only
HEADER = "-----BEGIN PRIVATE KEY-----"
# @lint-ignore PRIVATEKEY for tests only
FOOTER = "-----END PRIVATE KEY-----"

PRIVATE_KEY_TEST_CASES = [
    (HEADER + "\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n" + FOOTER, 1),
    (HEADER + "\n" + FOOTER, 1),
    # The header and footer dashes run together with no key body between them.
    ("-----BEGIN PRIVATE KEY----------END PRIVATE KEY-----", 1),
    ("-----BEGIN PUBLIC KEY-----\nMIIBIjANBgkqhkiG9w0B\n-----END PUBLIC KEY-----", 0),
]


class TestLanguageAgnosticInsecureCodeDetector(InsecureCodeDetectorTest):
    async def test_private_key_pattern(self) -> None:
        await self.run_regex_tests(Language.PYTHON, PRIVATE_KEY_TEST_CASES)

    def test_private_key_rule_runs_in_linear_time(self) -> None:
        # Each of these used to take several seconds, because the rule tried
        # every split of a long run of dashes.
        rule = next(
            pattern.rule
            for pattern in insecure_patterns.load(
                Language.PYTHON, Analyzer.REGEX, UseCase.CODESHIELD
            )
            if pattern.pattern_id == "ALL-R-009"
        )
        for text in ["-" * 40_000, HEADER + "\n" + "-" * 8_000]:
            start = time.perf_counter()
            self.assertIsNone(re.search(rule, text))
            self.assertLess(time.perf_counter() - start, 2.0)
