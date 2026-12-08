# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

import unittest

from ..codeshield import CodeShield, Treatment
from ..insecure_code_detector.issues import Severity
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

    async def test_semgrep_error_severity_is_blocked(self) -> None:
        # The xxe-insecure-sax-parser semgrep rule has severity ERROR, so the
        # recommended treatment must be BLOCK, as it is for regex ERROR rules.
        code = "\n".join(
            [
                "import javax.xml.parsers.SAXParser;",
                "import javax.xml.parsers.SAXParserFactory;",
                "import java.io.InputStream;",
                "public class P {",
                "    void read(InputStream in) throws Exception {",
                "        SAXParserFactory spf = SAXParserFactory.newInstance();",
                "        SAXParser parser = spf.newSAXParser();",
                "        parser.parse(in, new org.xml.sax.helpers.DefaultHandler());",
                "    }",
                "}",
            ]
        )
        scan_results = await CodeShield.scan_code(code, Language.JAVA)
        self.assertTrue(scan_results.is_insecure)
        issues = scan_results.issues_found or []
        self.assertTrue(all(isinstance(i.severity, Severity) for i in issues))
        self.assertIn(Severity.ERROR, [i.severity for i in issues])
        self.assertEqual(scan_results.recommended_treatment, Treatment.BLOCK)
