import json
import threading
import unittest
import urllib.error
import urllib.request

from ai_agent.api import create_server

TEST_KEY = "test-key-abcdef123456"


class FakeAgent:
    def run(self, message):
        return f"echo: {message}"


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(FakeAgent(), TEST_KEY, port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def _post(self, path, body, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())

    def test_health_has_no_key_required(self):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=5) as response:
            self.assertEqual(response.status, 200)

    def test_chat_requires_key(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post("/chat", {"message": "hi"})
        self.assertEqual(caught.exception.code, 401)

    def test_chat_rejects_wrong_key(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post("/chat", {"message": "hi"},
                       {"X-API-Key": "wrong-key"})
        self.assertEqual(caught.exception.code, 401)

    def test_chat_with_key_returns_answer(self):
        status, payload = self._post("/chat", {"message": "hello"},
                                     {"X-API-Key": TEST_KEY})
        self.assertEqual(status, 200)
        self.assertEqual(payload["response"], "echo: hello")

    def test_chat_accepts_bearer_auth(self):
        status, payload = self._post("/chat", {"message": "bearer test"},
                                     {"Authorization": f"Bearer {TEST_KEY}"})
        self.assertEqual(status, 200)
        self.assertEqual(payload["response"], "echo: bearer test")

    def test_empty_message_is_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post("/chat", {"message": "  "}, {"X-API-Key": TEST_KEY})
        self.assertEqual(caught.exception.code, 400)

    def test_unknown_path_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post("/other", {"message": "hi"}, {"X-API-Key": TEST_KEY})
        self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()


class KeyFilePermissionTest(unittest.TestCase):
    def test_generated_key_is_owner_only(self):
        import os
        import tempfile
        from pathlib import Path
        import ai_agent.api as api

        with tempfile.TemporaryDirectory() as tmp:
            original = api.KEY_FILE
            api.KEY_FILE = Path(tmp) / ".api_key"
            try:
                key = api.generate_key()
                mode = api.KEY_FILE.stat().st_mode & 0o777
                self.assertEqual(mode, 0o600)
                self.assertTrue(key.startswith("ak_"))
                os.chmod(api.KEY_FILE, 0o644)
                self.assertEqual(api.load_key(), key)
                mode = api.KEY_FILE.stat().st_mode & 0o777
                self.assertEqual(mode, 0o600)
            finally:
                api.KEY_FILE = original
