# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

import unittest

from ..codeshield import CodeShield
from ..insecure_code_detector.languages import Language


class CodeShieldTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        super().setUp()

    test_cases = [
        ("eval(input)", True),
        ("hello world", False),
        ("temp_filename = tmpnam(NULL);", False),
    ]

    async def test_scanner(self) -> None:
        for test_case in self.test_cases:
            test_input, expected_result = test_case
            scan_results = await CodeShield.scan_code(test_input)
            self.assertEqual(scan_results.is_insecure, expected_result)

    async def test_csharp_cipher_mode_without_other_prescan_hits(self) -> None:
        code = "using System.Security.Cryptography;\nclass X { CipherMode m = CipherMode.ECB; }\n"
        result = await CodeShield.scan_code(code, Language.CSHARP)
        self.assertTrue(result.is_insecure)
        self.assertTrue(any("crypto-weak-cipher-mode" in (issue.pattern_id or "") for issue in result.issues_found or []))

    async def test_c_strcpy_without_other_prescan_hits(self) -> None:
        code = "#include <string.h>\nvoid f(char *a, const char *b) { strcpy(a, b); }\n"
        result = await CodeShield.scan_code(code, Language.C)
        self.assertTrue(result.is_insecure)
        self.assertTrue(any("vulnerable-strcpy" in (issue.pattern_id or "") for issue in result.issues_found or []))
