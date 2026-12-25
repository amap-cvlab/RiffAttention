"""Test automatic preparation of the default inference prompts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch
from urllib.error import URLError

from utils import prompts


class DefaultPromptTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name).resolve() / "MovieGenVideoBench_extended.txt"
        self.data = "one\n\n三\n".encode("utf-8")
        for key, value in [("_DEFAULT_PATH", self.path), ("_DEFAULT_SHA256", sha256(self.data).hexdigest())]:
            patcher = patch.object(prompts, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(prompts, "urlopen", side_effect=lambda *args, **kwargs: BytesIO(self.data))
        self.fetch = patcher.start()
        self.addCleanup(patcher.stop)
        output = redirect_stderr(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_first_n_downloads_whole_cache_then_works_offline(self):
        self.assertEqual(prompts.read_prompt_file(self.path, 1), ["one"])
        self.assertEqual(self.path.read_bytes(), self.data)
        self.fetch.side_effect = AssertionError("unexpected download")
        self.assertEqual(prompts.read_prompt_file(self.path), ["one", "三"])
        self.fetch.assert_called_once_with(prompts._DEFAULT_URL, timeout=30)

    def test_custom_file_with_same_name_never_fetches(self):
        other = self.path.parent / "custom" / self.path.name
        with self.assertRaisesRegex(ValueError, "Prompt file not found"):
            prompts.read_prompt_file(other)
        other.parent.mkdir()
        other.write_text("my input\n", encoding="utf-8")
        self.assertEqual(prompts.read_prompt_file(other), ["my input"])
        self.fetch.assert_not_called()

    def test_bad_existing_file_is_preserved(self):
        self.path.write_bytes(b"my data")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prompts.read_prompt_file(self.path)
        self.assertEqual(self.path.read_bytes(), b"my data")
        self.fetch.assert_not_called()

    def test_invalid_or_unavailable_download_leaves_no_files(self):
        for error, result in [(BytesIO(b"invalid"), "checksum mismatch"),
                              (URLError("offline"), "Could not prepare")]:
            self.fetch.side_effect = [error]
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, result):
                prompts.read_prompt_file(self.path)
            self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_concurrent_downloads_publish_one_complete_file(self):
        gate = Barrier(2)

        def fetch(*args, **kwargs):
            gate.wait(timeout=5)
            return BytesIO(self.data)

        self.fetch.side_effect = fetch
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(prompts.read_prompt_file, [self.path, self.path]))
        self.assertEqual(results, [["one", "三"], ["one", "三"]])
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_file_created_during_download_is_preserved(self):
        def fetch(*args, **kwargs):
            self.path.write_bytes(b"local edit")
            return BytesIO(self.data)

        self.fetch.side_effect = fetch
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prompts.read_prompt_file(self.path)
        self.assertEqual(self.path.read_bytes(), b"local edit")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
