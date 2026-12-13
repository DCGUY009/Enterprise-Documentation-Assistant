from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app import main


class SystemStatusContractTest(unittest.TestCase):
    """The /system endpoint powers the UI Settings page and must stay secret-free."""

    def setUp(self) -> None:
        self.client = TestClient(main.app)

    def test_reports_runtime_diagnostics_shape(self) -> None:
        response = self.client.get("/system")
        self.assertEqual(response.status_code, 200)
        payload = response.json()

        self.assertEqual(payload["version"], main.app.version)
        self.assertIn(payload["llm"]["provider"], {"mock", "openai", "azure_openai"})
        self.assertIsInstance(payload["llm"]["configured"], bool)
        self.assertIsInstance(payload["tools"]["ffmpeg"], bool)
        self.assertIsInstance(payload["tools"]["libreoffice"], bool)
        self.assertIsInstance(payload["features"]["visual_scene_detection"], bool)
        self.assertIsInstance(payload["features"]["visual_review"], bool)
        self.assertGreaterEqual(payload["storage"]["jobs"], 0)
        self.assertGreaterEqual(payload["storage"]["completed"], 0)
        self.assertGreaterEqual(payload["storage"]["data_bytes"], 0)

    def test_never_leaks_credentials(self) -> None:
        payload = self.client.get("/system").json()
        flattened = str(payload).lower()
        for needle in ("api_key", "sk-", "secret", "token", "endpoint="):
            self.assertNotIn(needle, flattened)


if __name__ == "__main__":
    unittest.main()
