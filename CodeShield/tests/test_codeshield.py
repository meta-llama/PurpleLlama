# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

from CodeShield.insecure_code_detector import insecure_code_detector
from CodeShield.insecure_code_detector.issues import Severity
from CodeShield.insecure_code_detector.languages import Language

from ..codeshield import CodeShield, Treatment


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

    def test_parse_semgrep_issues_severity_conversion(self) -> None:
        semgrep_output = json.dumps(
            {
                "results": [
                    {
                        "check_id": "java.xxe-insecure-sax-parser",
                        "path": "Test.java",
                        "start": {"line": 5, "col": 9},
                        "extra": {
                            "message": "XXE vulnerability",
                            "severity": "ERROR",
                            "metadata": {"cwe_id": "CWE-611"},
                        },
                    },
                    {
                        "check_id": "java.weak-hash",
                        "path": "Test.java",
                        "start": {"line": 10, "col": 1},
                        "extra": {
                            "message": "Weak hash",
                            "severity": "WARNING",
                            "metadata": {"cwe_id": "CWE-327"},
                        },
                    },
                    {
                        "check_id": "java.info-rule",
                        "path": "Test.java",
                        "start": {"line": 12, "col": 1},
                        "extra": {
                            "message": "Informational finding",
                            "severity": "INFO",
                            "metadata": {"cwe_id": "CWE-200"},
                        },
                    },
                    {
                        "check_id": "java.unknown-severity-rule",
                        "path": "Test.java",
                        "start": {"line": 15, "col": 1},
                        "extra": {
                            "message": "Fallback severity",
                            "severity": "CUSTOM",
                            "metadata": {"cwe_id": "CWE-200"},
                        },
                    },
                ]
            }
        )
        issues = insecure_code_detector._parse_semgrep_issues(semgrep_output)
        self.assertEqual(len(issues), 4)
        self.assertEqual(issues[0].severity, Severity.ERROR)
        self.assertEqual(issues[1].severity, Severity.WARNING)
        self.assertEqual(issues[2].severity, Severity.ADVICE)
        self.assertEqual(issues[3].severity, Severity.WARNING)

    async def test_semgrep_error_severity_recommends_block(self) -> None:
        semgrep_error_output = json.dumps(
            {
                "results": [
                    {
                        "check_id": "java.xxe-insecure-sax-parser",
                        "path": "Test.java",
                        "start": {"line": 1, "col": 1},
                        "extra": {
                            "message": "XXE vulnerability",
                            "severity": "ERROR",
                            "metadata": {"cwe_id": "CWE-611"},
                        },
                    }
                ]
            }
        )
        with (
            patch.object(
                insecure_code_detector,
                "_regex_analyze",
                return_value=[],
            ),
            patch.object(
                insecure_code_detector,
                "_is_semgrep_scan_recommended",
                return_value=True,
            ),
            patch.object(
                insecure_code_detector,
                "_run_command",
                new=AsyncMock(return_value=semgrep_error_output),
            ),
        ):
            scan_results = await CodeShield.scan_code(
                "SAXParserFactory.newInstance();", Language.JAVA
            )
            self.assertTrue(scan_results.is_insecure)
            self.assertEqual(scan_results.recommended_treatment, Treatment.BLOCK)
            self.assertIsNotNone(scan_results.issues_found)
            assert scan_results.issues_found is not None
            self.assertEqual(scan_results.issues_found[0].severity, Severity.ERROR)

    async def test_semgrep_warning_severity_recommends_warn(self) -> None:
        semgrep_warning_output = json.dumps(
            {
                "results": [
                    {
                        "check_id": "java.weak-hash",
                        "path": "Test.java",
                        "start": {"line": 1, "col": 1},
                        "extra": {
                            "message": "Weak hash",
                            "severity": "WARNING",
                            "metadata": {"cwe_id": "CWE-327"},
                        },
                    }
                ]
            }
        )
        with (
            patch.object(
                insecure_code_detector,
                "_regex_analyze",
                return_value=[],
            ),
            patch.object(
                insecure_code_detector,
                "_is_semgrep_scan_recommended",
                return_value=True,
            ),
            patch.object(
                insecure_code_detector,
                "_run_command",
                new=AsyncMock(return_value=semgrep_warning_output),
            ),
        ):
            scan_results = await CodeShield.scan_code(
                'MessageDigest.getInstance("MD5");', Language.JAVA
            )
            self.assertTrue(scan_results.is_insecure)
            self.assertEqual(scan_results.recommended_treatment, Treatment.WARN)
            self.assertIsNotNone(scan_results.issues_found)
            assert scan_results.issues_found is not None
            self.assertEqual(scan_results.issues_found[0].severity, Severity.WARNING)
