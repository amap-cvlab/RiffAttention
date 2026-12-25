from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

import generate
from sparse_attn import assets, profile_output


DEFAULT_CONFIG = Path(generate.__file__).resolve().parent / "configs" / "longlive.yaml"
DEFAULT_PRESET = (
    "tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.90__tau_iou_0.70"
    "__lut_prompts_10__profiling_prompts_100"
)


def write_inference_config(path, **updates):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config.pop("prompts", None)
    config.pop("prompt_file", None)
    config.update(updates)
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock()
        self.controller = Mock()
        self.load = self.patch("load_pipeline", return_value=(self.pipeline, self.controller))
        self.run = self.patch("run_prompt", side_effect=self.fake_inference)
        self.encode = self.patch("save_video")
        self.profile = self.patch("print_profile", target=profile_output)
        self.outputs = []

    def patch(self, name, target=generate, **options):
        replacement = patch.object(target, name, **options)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def fake_inference(self, pipeline, controller, blocks, prompt, latent_frames, seed, profile):
        video = SimpleNamespace(shape=(1, 4 * latent_frames - 3, 3, 480, 832))
        report = {"seconds": 1.0,
                  "routing": {"dense_attention_calls": 450, "sparse_attention_calls": 300}}
        self.outputs.append((video, report))
        return video, report

    def test_relative_user_paths_start_at_invocation_directory(self):
        previous = Path.cwd()
        with TemporaryDirectory(prefix="video paths ") as folder:
            root = Path(folder).resolve()
            os.chdir(root)
            try:
                output = StringIO()
                with redirect_stdout(output):
                    generate.main(["--config", str(DEFAULT_CONFIG), "--model-root", "my models",
                                   "--output", "my results/test.mp4", "--prompt", "A paper boat."])
                self.load.assert_called_once_with(root / "my models", 120, DEFAULT_CONFIG, asset_preset=DEFAULT_PRESET)
                self.assertEqual(self.run.call_count, 3)
                self.encode.assert_called_once_with(root / "my results/test.mp4", self.outputs[2][0])
                self.assertIs(self.encode.call_args.args[1], self.outputs[2][0])
                self.profile.assert_called_once_with("diffusion", self.outputs[2][1])
                self.assertIs(self.profile.call_args.args[1], self.outputs[2][1])
                self.assertIn("Warmup 1/2", output.getvalue())
                self.assertIn("Warmup 2/2", output.getvalue())
                self.assertIn(f"Config: {DEFAULT_CONFIG}", output.getvalue().splitlines())
                self.assertLess(output.getvalue().index(f"Config: {DEFAULT_CONFIG}"),
                                output.getvalue().index("Warmup 1/2"))
                self.controller.close.assert_called_once_with()
            finally:
                os.chdir(previous)

    def test_repeated_prompts_share_one_model_and_encode_only_measured_runs(self):
        prompts = ["A paper boat.", "Fog at dusk.", "A paper boat."]
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            args = ["--config", str(DEFAULT_CONFIG), "--model-root", str(root), "--latent-frames", "12",
                    "--seed", "8", "--profile", "detailed", "--output", str(root / "clip.v1.mp4")]
            for prompt in prompts:
                args.extend(["--prompt", prompt])
            with redirect_stdout(StringIO()):
                generate.main(args)
            self.load.assert_called_once_with(root, 12, DEFAULT_CONFIG, asset_preset=DEFAULT_PRESET)
            actual = [c.args for c in self.run.call_args_list]
            expected = [(self.pipeline, self.controller, 4, prompt, 12, 8, "detailed")
                        for prompt in [prompts[0], prompts[0], *prompts]]
            self.assertEqual(actual, expected)
            self.assertEqual([c.args[0] for c in self.encode.call_args_list],
                             [root / f"clip.v1_{i:03d}.mp4" for i in (1, 2, 3)])
            self.assertEqual(self.profile.call_count, len(prompts))
            for offset, (video, report) in enumerate(self.outputs[2:]):
                self.assertIs(self.encode.call_args_list[offset].args[1], video)
                self.assertEqual(self.profile.call_args_list[offset].args[0], "detailed")
                self.assertIs(self.profile.call_args_list[offset].args[1], report)
            self.controller.close.assert_called_once_with()

    def test_yaml_prompts_share_warmup_and_keep_output_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            config = root / "inference.yaml"
            write_inference_config(config, prompts=["A red boat.", "夜色中的湖泊。"],
                                   model_root="weights", output="clips", latent_frames=24,
                                   seed=19, profile="e2e")
            output = StringIO()

            def check_startup_summary(model_root, latent_frames, config_path, *, asset_preset):
                lines = output.getvalue().splitlines()
                self.assertIn(f"Config: {config}", lines)
                self.assertIn(f"Model root: {model_root}", lines)
                self.assertIn(f"Asset directory: {assets.BUNDLED_ASSET_DIR.resolve()}", lines)
                self.assertIn("Prompts: 2", lines)
                self.assertNotIn("Warmup 1/2", output.getvalue())
                self.run.assert_not_called()
                return self.pipeline, self.controller

            self.load.side_effect = check_startup_summary
            with redirect_stdout(output):
                generate.main(["--config", str(config)])
            self.assertEqual([call.args[2:] for call in self.run.call_args_list],
                             [(8, prompt, 24, 19, "e2e") for prompt in
                              ["A red boat.", "A red boat.", "A red boat.", "夜色中的湖泊。"]])
            self.assertEqual([call.args[0] for call in self.encode.call_args_list],
                             [root / "clips" / f"video_{i:03d}.mp4" for i in (1, 2)])
            self.load.assert_called_once_with(root / "weights", 24, config, asset_preset=DEFAULT_PRESET)
            override = generate.parse_args(["--config", str(config), "--seed", "0"])
            self.assertEqual((override.seed, override.latent_frames, override.profile), (0, 24, "e2e"))

    def test_single_yaml_prompt_and_explicit_cli_override(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "inference.yaml"
            write_inference_config(config, prompts="A red boat.")
            args = ["--config", str(config)]
            self.assertEqual(generate.parse_args(args).prompt, ["A red boat."])
            overrides = ["--prompt", "Footprints in snow.", "--prompt", "The sky at dawn."]
            self.assertEqual(generate.parse_args(args + overrides).prompt,
                             ["Footprints in snow.", "The sky at dawn."])
            write_inference_config(config)
            self.assertEqual(generate.parse_args(args + overrides).prompt,
                             ["Footprints in snow.", "The sky at dawn."])

    def test_asset_preset_from_yaml_or_cli_reaches_generator(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "inference.yaml"
            lut = assets.asset_directory("lut_prompts_100")
            dyn = assets.asset_directory("tau_dyn_0.85")
            cases = [
                ("lut_prompts_100", [], lut),
                (lut.name, [], lut),
                (lut.name, ["--asset-preset", "tau_dyn_0.85"], dyn),
                (lut.name, ["--asset-preset", dyn.name], dyn),
            ]
            for configured, flags, directory in cases:
                with self.subTest(configured=configured, flags=flags), redirect_stdout(StringIO()) as log:
                    write_inference_config(config, asset_preset=configured, prompts="A sailboat.",
                                           output=str(root / "out"))
                    generate.main(["--config", str(config), *flags])
                    self.assertEqual(self.load.call_args.kwargs["asset_preset"], directory.name)
                    self.assertIn(f"Asset preset: {directory.name}", log.getvalue().splitlines())
                    self.assertIn(f"Asset directory: {directory}", log.getvalue().splitlines())
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                generate.main(["--config", str(config), "--asset-preset", "unknown"])
            self.assertEqual(self.load.call_count, len(cases))

    def test_asset_directory_overrides_yaml_and_resolves_from_invocation_directory(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as log:
            root = Path(folder).resolve()
            directory = root / "my run" / "bundle"
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text("{}")
            config = root / "inference.yaml"
            write_inference_config(config, prompts="A sailboat.", asset_preset="unused", output="clips")
            generate.main(["--config", str(config), "--asset-dir", os.path.relpath(directory)])
            self.assertEqual(self.load.call_args.kwargs, {"asset_dir": directory})
            self.assertIn(f"Asset directory: {directory}", log.getvalue())
            self.assertNotIn("Asset preset:", log.getvalue())

    def test_invalid_asset_options_stop_before_downloading_prompts(self):
        with TemporaryDirectory() as folder, patch.object(generate, "read_prompt_file") as read:
            args = ["--config", str(DEFAULT_CONFIG), "--asset-dir", folder]
            for extra, expected in [([], "manifest.json"), (["--asset-preset", "default"], "--asset-preset")]:
                with self.subTest(extra=extra), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    generate.main(args + extra)
                self.assertIn(expected, err.getvalue())
            read.assert_not_called()
            self.load.assert_not_called()

    def test_default_experiment_and_same_second_launches(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            config = root / "configs" / "longlive.yaml"
            config.parent.mkdir()
            config.write_bytes(DEFAULT_CONFIG.read_bytes())
            fields = yaml.safe_load(config.read_text(encoding="utf-8"))
            self.assertNotIn("prompts", fields)
            self.assertEqual(fields["asset_preset"], DEFAULT_PRESET)
            self.assertEqual(fields["prompt_file"], "../prompts/MovieGenVideoBench_extended.txt")
            self.assertEqual(fields["prompt_limit"], 0)
            prompt_file = config.parent / fields["prompt_file"]
            (root / "prompts").mkdir()
            prompts = [f"Test scene {i}" for i in range(1, 1004)]
            prompt_file.write_text("\n".join(prompts), encoding="utf-8")
            first_dir = root / "results" / "20261201_161718"
            with patch.object(generate, "datetime", wraps=datetime) as clock, redirect_stdout(StringIO()):
                clock.now.return_value = datetime(2026, 12, 1, 16, 17, 18)
                generate.main(["--config", str(config)])
                self.load.assert_called_once_with(root / "models", 120, config, asset_preset=DEFAULT_PRESET)
                self.assertEqual([c.args[2:] for c in self.run.call_args_list],
                                 [(40, p, 120, 0, "diffusion") for p in [prompts[0], prompts[0], *prompts]])
                self.assertTrue(first_dir.is_dir())
                self.assertEqual([c.args[0] for c in self.encode.call_args_list],
                                 [first_dir / f"video_{i:03d}.mp4" for i in range(1, len(prompts) + 1)])
                self.assertEqual(self.profile.call_count, len(prompts))
                generate.main(["--config", str(config), "--prompt", "Another launch."])
            second_dir = root / "results" / "20261201_161718_01"
            self.assertTrue(second_dir.is_dir())
            self.assertEqual(self.encode.call_args.args[0], second_dir / "video_001.mp4")

    def test_old_yaml_inherits_bundled_run_settings_and_allows_overrides(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "old.yaml"
            values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            for key in ("model_root", "latent_frames", "seed", "profile", "output", "prompt_file", "prompt_limit"):
                values.pop(key)
            values["prompts"] = ["A lighthouse."]
            config.write_text(yaml.safe_dump(values), encoding="utf-8")
            command = ["--config", str(config)]
            args = generate.parse_args(command)
            self.assertEqual((args.latent_frames, args.seed, args.profile), (120, 0, "diffusion"))
            self.assertEqual(args.model_root, (DEFAULT_CONFIG.parent / "../models").resolve())
            self.assertEqual(args.output, (DEFAULT_CONFIG.parent / "../results/{timestamp}").resolve())
            self.assertEqual(args.prompt, ["A lighthouse."])

            values.update(seed=27, output="legacy-clips")
            config.write_text(yaml.safe_dump(values), encoding="utf-8")
            self.assertEqual(generate.parse_args(command).seed, 27)
            overridden = generate.parse_args(command + ["--seed", "0"])
            self.assertEqual(overridden.seed, 0)
            self.assertEqual(overridden.output, config.parent.resolve() / "legacy-clips")
            self.assertEqual(overridden.model_root, args.model_root)

    def test_invalid_yaml_run_settings_fail_before_loading(self):
        cases = [("latent_frames", 121), ("latent_frames", 9.0), ("seed", True),
                 ("seed", 2 ** 32), ("profile", "fast"), ("model_root", []), ("output", " ")]
        with TemporaryDirectory() as folder:
            config = Path(folder) / "inference.yaml"
            for field, value in cases:
                with self.subTest(field=field, value=value):
                    write_inference_config(config, prompts=["A boat."], **{field: value})
                    error = StringIO()
                    with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                        generate.main(["--config", str(config)])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(field, error.getvalue().replace("-", "_"))
            write_inference_config(config, prompts=["A boat."], latent_frames=121)
            args = generate.parse_args(["--config", str(config), "--latent-frames", "12"])
            self.assertEqual(args.latent_frames, 12)
            self.load.assert_not_called()
            self.encode.assert_not_called()

    def test_invalid_yaml_prompts_fail_before_loading(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "inference.yaml"
            for fields in ({}, {"prompts": []}, {"prompts": "   "},
                           {"prompts": None}, {"prompts": ["A red boat.", 7]}):
                with self.subTest(fields=fields):
                    write_inference_config(config, **fields)
                    stderr = StringIO()
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                        generate.main(["--config", str(config)])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("prompt", stderr.getvalue().lower())
            self.load.assert_not_called()
            self.run.assert_not_called()

    def test_txt_sources_and_first_n_prompts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "experiment.yaml"
            (root / "list.txt").write_text("\ufeffOne\n\n Two \nOne\nFour", encoding="utf-8")
            write_inference_config(config, prompts=["Inline"], prompt_file="list.txt", prompt_limit=2)
            args = ["--config", str(config)]
            self.assertEqual(generate.parse_args(args).prompt, ["One", "Two"])
            self.assertEqual(generate.parse_args(args + ["--prompt-limit", "0"]).prompt,
                             ["One", "Two", "One", "Four"])
            self.assertEqual(generate.parse_args(args + ["--prompt-limit", "50"]).prompt,
                             ["One", "Two", "One", "Four"])
            self.assertEqual(generate.parse_args(args + ["--prompt", "Manual"]).prompt, ["Manual"])
            other = root / "override.txt"
            other.write_text("三\n四\n五", encoding="utf-8")
            self.assertEqual(generate.parse_args(args + ["--prompt-file", os.path.relpath(other),
                                                        "--prompt-limit", "1"]).prompt, ["三"])
            write_inference_config(config, prompt_file=other.name, prompt_limit=0)
            self.assertEqual(generate.parse_args(args).prompt, ["三", "四", "五"])
            write_inference_config(config, prompts=["A", "B", "C"], prompt_limit=2)
            self.assertEqual(generate.parse_args(args).prompt, ["A", "B"])
            write_inference_config(config, prompts=["A"], prompt_file="missing.txt")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                generate.main(args)
            for limit in (-1, False, True, 0.0, "three"):
                write_inference_config(config, prompt_file="list.txt", prompt_limit=limit)
                with self.subTest(limit=limit), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    generate.main(args)
            self.load.assert_not_called()

    def test_incompatible_calibration_fields_are_rejected_before_model_load(self):
        cases = [
            ("denoising_step_list", [1000, 701, 500, 250], "750", "701"),
            ("num_frame_per_block", 2, "3", "2"),
            ("model_kwargs.sink_size", 5, "3", "5"),
            ("model_kwargs.token_order", "hilbert", "raster", "hilbert"),
            ("warp_denoising_step", 1, "True", "1"),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "changed.yaml"
            for field, new_value, expected_text, actual_text in cases:
                with self.subTest(field=field):
                    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
                    parts = field.split(".")
                    target = values if len(parts) == 1 else values[parts[0]]
                    target[parts[-1]] = new_value
                    path.write_text(yaml.safe_dump(values), encoding="utf-8")
                    stderr = StringIO()
                    with redirect_stdout(StringIO()), redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                        generate.main(["--config", str(path), "--prompt", "A valid override."])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(field, stderr.getvalue())
                    self.assertIn(expected_text, stderr.getvalue())
                    self.assertIn(actual_text, stderr.getvalue())
                    self.load.assert_not_called()
                    self.run.assert_not_called()

    def test_config_interpolations_preserve_calibrated_values_and_literal_prompts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "interpolated.yaml"
            write_inference_config(path, block_frames=3, num_frame_per_block="${block_frames}",
                                   prompts=["A sign reading ${price}."])
            self.assertEqual(generate.parse_args(["--config", str(path)]).prompt,
                             ["A sign reading ${price}."])

    def test_explicit_config_resolves_relative_to_invocation_directory(self):
        previous = Path.cwd()
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            relative = Path("config files") / "long video.yaml"
            config = root / relative
            config.parent.mkdir()
            config.write_bytes(DEFAULT_CONFIG.read_bytes())
            output = StringIO()
            os.chdir(root)
            try:
                with redirect_stdout(output):
                    generate.main(["--prompt", "A paper boat.", "--config", str(relative)])
            finally:
                os.chdir(previous)
            self.load.assert_called_once_with(root / "models", 120, config, asset_preset=DEFAULT_PRESET)
            self.assertIn(f"Config: {config}", output.getvalue().splitlines())
            self.assertLess(output.getvalue().index(f"Config: {config}"),
                            output.getvalue().index("Warmup 1/2"))

    def test_missing_config_is_an_argument_error_before_loading(self):
        with TemporaryDirectory() as folder:
            missing = Path(folder) / "missing config.yaml"
            stderr = StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                generate.main(["--prompt", "A paper boat.", "--config", str(missing)])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(missing.name, stderr.getvalue())
            self.assertNotIn("unrecognized arguments", stderr.getvalue())
            self.load.assert_not_called()
            self.run.assert_not_called()

    def test_config_option_is_required(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            generate.main([])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--config", stderr.getvalue())
        self.load.assert_not_called()
        self.run.assert_not_called()

    def test_failed_warmup_closes_controller_without_writing_a_video(self):
        self.run.side_effect = RuntimeError("inference failed")
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                self.assertRaisesRegex(RuntimeError, "inference failed"):
            generate.main(["--config", str(DEFAULT_CONFIG), "--profile", "e2e", "--prompt", "A paper boat.",
                           "--output", folder])
        self.encode.assert_not_called()
        self.profile.assert_not_called()
        self.controller.close.assert_called_once_with()
        self.pipeline.vae.model.clear_cache.assert_called_once_with()


class EntryTests(unittest.TestCase):
    def test_custom_assets_are_checked_before_model_loading_without_preset_fallback(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                patch.object(assets, "load_assets") as preset, patch("sparse_attn.model.load_model") as model:
            directory = Path(folder) / DEFAULT_PRESET
            directory.mkdir()
            (directory / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(SystemExit, "Invalid calibration bundle"):
                generate.main(["--config", str(DEFAULT_CONFIG), "--prompt", "A sailboat.",
                               "--output", folder, "--asset-dir", str(directory)])
            preset.assert_not_called()
            model.assert_not_called()

    def test_loading_stage_is_visible_before_each_expensive_call(self):
        output = StringIO()
        pipeline = Mock()
        controller = Mock()

        def load_model(*args, **kwargs):
            self.assertIn("Loading model weights", output.getvalue())
            return pipeline

        def make_controller(*args, **kwargs):
            log = output.getvalue()
            self.assertIn("Initializing sparse attention", log)
            self.assertLess(log.index("Loading model weights"), log.index("Initializing sparse attention"))
            return controller

        runtime = SimpleNamespace(Controller=make_controller)
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"sparse_attn.runtime": runtime}), \
                patch.object(assets, "load_assets") as load_assets, \
                patch("sparse_attn.model.load_model", side_effect=load_model), redirect_stdout(output):
            config = Path(folder) / "inference.yaml"
            preset = assets.asset_directory("tau_iou_0.60").name
            write_inference_config(config, asset_preset=preset)
            self.assertEqual(generate.load_pipeline(Path("models"), 12, config), (pipeline, controller))
            load_assets.assert_called_once_with(preset)

    def test_shell_entry_can_show_help_outside_repository(self):
        root = Path(generate.__file__).resolve().parent
        with TemporaryDirectory() as folder:
            run = subprocess.run(["bash", os.path.relpath(root / "run.sh", Path(folder).resolve()), "--help"],
                                 cwd=folder, env=dict(os.environ, PYTHON=sys.executable),
                                 check=True, text=True, capture_output=True)
        self.assertIn("--model-root", run.stdout)
        self.assertIn("--profile", run.stdout)
        self.assertIn("--config", run.stdout)
        self.assertIn("--asset-dir", run.stdout)
