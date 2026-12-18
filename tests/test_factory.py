import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_agent import factory


class LoadEnvFileTest(unittest.TestCase):
    def test_loads_key_value_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# comment\nAGENT_API_KEY=test-key-123\nAGENT_MODEL='my-model'\n\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with patch.object(factory.Path, "cwd", return_value=Path(tmp)):
                    factory._load_env_file()
                    self.assertEqual(os.environ["AGENT_API_KEY"], "test-key-123")
                    self.assertEqual(os.environ["AGENT_MODEL"], "my-model")

    def test_existing_environment_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("AGENT_API_KEY=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {"AGENT_API_KEY": "from-env"}, clear=True):
                with patch.object(factory.Path, "cwd", return_value=Path(tmp)):
                    factory._load_env_file()
                    self.assertEqual(os.environ["AGENT_API_KEY"], "from-env")

    def test_missing_file_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                with patch.object(factory.Path, "cwd", return_value=Path(tmp)):
                    factory._load_env_file()
                    self.assertNotIn("AGENT_API_KEY", os.environ)


if __name__ == "__main__":
    unittest.main()
