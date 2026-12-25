"""Exercise real line selections and checksum validation without any network access."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import URLError

from calibration import config, prompts


class PublicPromptTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.movie = [f"movie {i}" for i in range(1, 1004)]
        self.vid = [f"clip {i}" for i in range(1, 81)]
        self.a = [self.movie[i-1] for i in (21, 22, 886, 867, 892, 23, 24, 25, 26, 868)]
        self.b = self.movie[:20] + self.vid
        self.data = {}
        spec = deepcopy(prompts.MANIFEST)
        for name, lines, key in (("moviegen", self.movie, "bytes"), ("vidprom", self.vid, "prefix_bytes")):
            source = spec["sources"][name]
            raw = ("\n".join(lines) + "\n").encode()
            self.data[source["url"]] = raw
            source.update({key: len(raw), "sha256": sha256(raw).hexdigest()})
        for name, texts in (("calibration", self.a), ("profiling", self.b)):
            spec["groups"][name]["sha256"] = config.prompt_digest(texts)
        self.spec = spec
        self.inference = self.root / "inference.txt"
        for key, value in (("CACHE", self.cache), ("INFERENCE_LIST", self.inference), ("MANIFEST", spec)):
            ctx = patch.object(prompts, key, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        ctx = patch.object(prompts, "urlopen", side_effect=self.download)
        self.fetch = ctx.start()
        self.addCleanup(ctx.stop)
        stderr = redirect_stderr(StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def download(self, request, timeout):
        data = self.data[request.full_url]
        if request.full_url == self.spec["sources"]["vidprom"]["url"]:
            self.assertEqual(request.get_header("Range"), f"bytes=0-{len(data)-1}")
            data += b"ignored rest of a large file"
        return BytesIO(data)

    def parse(self, *extra):
        return config.parse_config(["--model-root", str(self.root),
                                    "--calibration-prompt-file", str(prompts.default_file("calibration")),
                                    "--profiling-prompt-file", str(prompts.default_file("profiling")), *extra])

    def test_public_order_fingerprints_and_offline_reuse(self):
        cfg = self.parse()
        self.assertEqual((cfg.calibration, cfg.profiling), (self.a, self.b))
        self.assertEqual(len(set(cfg.calibration + cfg.profiling)), 110)
        self.assertEqual(cfg.prompt_set, "public")
        self.assertFalse(cfg.published_recipe)
        self.assertEqual(self.fetch.call_count, 2)
        self.fetch.side_effect = AssertionError("offline")
        self.assertEqual(self.parse().profiling, self.b)
        self.assertEqual(self.parse("--calibration-prompt-limit", "1").prompt_set, "custom")
        with patch.object(config, "RELEASE_PROMPTS", (config.prompt_digest(self.a), config.prompt_digest(self.b))):
            self.assertTrue(self.parse().published_recipe)

    def test_yaml_defaults_are_managed_and_not_the_paper_inputs(self):
        settings = config.yaml.safe_load(config.DEFAULT_CONFIG.read_bytes())["prompts"]
        for group, name, count in (("calibration", "calibration_10.txt", 10),
                                   ("profiling", "profiling_100.txt", 100)):
            path = config.DEFAULT_CONFIG.parent / settings[group]["prompt_file"]
            self.assertEqual(path.resolve(), prompts.ROOT / "prompts/cache" / name)
            self.assertEqual(settings[group]["prompt_limit"], count)
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit) as stop:
            self.parse("--prepare-prompts-only")
        self.assertEqual(stop.exception.code, 0)
        self.assertIn("Prompt set: public", out.getvalue())

    def test_reuse_inference_file_and_skip_overridden_group(self):
        self.inference.write_bytes(self.data[self.spec["sources"]["moviegen"]["url"]])
        custom = self.root / "profiling_100.txt"
        custom.write_text("my own prompt\n", encoding="utf-8")
        cfg = self.parse("--profiling-prompt-file", str(custom))
        self.assertEqual((cfg.calibration, cfg.profiling), (self.a, ["my own prompt"]))
        self.fetch.assert_not_called()

    def test_reuse_both_local_upstreams_without_network(self):
        self.inference.write_bytes(self.data[self.spec["sources"]["moviegen"]["url"]])
        local = self.root / prompts.VIDPROM_RELATIVE
        local.parent.mkdir(parents=True)
        local.write_bytes(self.data[self.spec["sources"]["vidprom"]["url"]] + b"another line\n")
        cfg = self.parse()
        self.assertEqual((cfg.calibration, cfg.profiling), (self.a, self.b))
        self.fetch.assert_not_called()

    def test_invalid_cache_is_not_replaced(self):
        self.cache.mkdir()
        path = prompts.default_file("calibration")
        path.write_bytes(b"local edit")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prompts.public_list("calibration", {}, self.root)
        self.assertEqual(path.read_bytes(), b"local edit")
        self.fetch.assert_not_called()

    def test_bad_source_bad_selection_or_network_failure_never_caches_group(self):
        self.fetch.side_effect = [BytesIO(b"truncated"), URLError("offline")]
        for message in ("checksum mismatch", "Could not download"):
            with self.assertRaisesRegex(ValueError, message):
                prompts.public_list("calibration", {}, self.root)
        self.fetch.side_effect = self.download
        self.spec["groups"]["calibration"]["parts"][0]["lines"][0] = 42
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prompts.public_list("calibration", {}, self.root)
        self.assertFalse(prompts.default_file("calibration").exists())

    def test_concurrent_preparation(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            lists = list(pool.map(lambda _: prompts.public_list("calibration", {}, self.root), range(2)))
        self.assertEqual(lists, [self.a, self.a])
        self.assertEqual(list(self.cache.iterdir()), [prompts.default_file("calibration")])
