"""Host-only XLA configuration contracts; no JAX import or GPU initialization."""
import os
import unittest
from unittest.mock import patch

from hsp_gpu.execution import configure_execution


ENABLED = {"execution": {"deterministic_kernels": True}}


class ExecutionConfigurationTests(unittest.TestCase):
    def test_absent_or_false_preserves_existing_environment_exactly(self):
        original = "  --another_flag=true --xla_gpu_deterministic_ops=false  "
        for config in ({}, {"execution": {}}, {"execution": {"deterministic_kernels": False}}):
            with self.subTest(config=config), patch.dict(os.environ, {"XLA_FLAGS": original}):
                self.assertEqual(configure_execution(config), original)
                self.assertEqual(os.environ["XLA_FLAGS"], original)

    def test_absent_flags_remain_absent_when_not_requested(self):
        with patch.dict(os.environ):
            os.environ.pop("XLA_FLAGS", None)
            self.assertEqual(configure_execution({}), "")
            self.assertNotIn("XLA_FLAGS", os.environ)

    def test_enabling_preserves_unrelated_flag_text_and_is_idempotent(self):
        original = '--some_flag="a quoted value" --another_flag=false '
        with patch.dict(os.environ, {"XLA_FLAGS": original}):
            expected = original + "--xla_gpu_deterministic_ops=true"
            self.assertEqual(configure_execution(ENABLED), expected)
            self.assertEqual(configure_execution(ENABLED), expected)
            self.assertEqual(os.environ["XLA_FLAGS"], expected)

    def test_enabling_empty_environment_sets_explicit_true(self):
        with patch.dict(os.environ):
            os.environ.pop("XLA_FLAGS", None)
            self.assertEqual(configure_execution(ENABLED), "--xla_gpu_deterministic_ops=true")
            self.assertEqual(os.environ["XLA_FLAGS"], "--xla_gpu_deterministic_ops=true")

    def test_existing_true_does_not_duplicate_or_rewrite_flags(self):
        for original in ("--xla_gpu_deterministic_ops=true", "--xla_gpu_deterministic_ops true",
                         "--xla_gpu_deterministic_ops --other=true"):
            with self.subTest(original=original), patch.dict(os.environ, {"XLA_FLAGS": original}):
                self.assertEqual(configure_execution(ENABLED), original)
                self.assertEqual(os.environ["XLA_FLAGS"], original)

    def test_conflicting_false_is_rejected_without_mutating_environment(self):
        for original in ("--xla_gpu_deterministic_ops=false", "--xla_gpu_deterministic_ops false",
                         "--xla_gpu_deterministic_ops=0", "--noxla_gpu_deterministic_ops",
                         "--xla_gpu_deterministic_ops=false --xla_gpu_deterministic_ops=true"):
            with self.subTest(original=original), patch.dict(os.environ, {"XLA_FLAGS": original}):
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    configure_execution(ENABLED)
                self.assertEqual(os.environ["XLA_FLAGS"], original)

    def test_invalid_setting_or_flag_is_not_silently_accepted(self):
        for value in ("true", "false", 1, 0, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be boolean"):
                    configure_execution({"execution": {"deterministic_kernels": value}})
        with patch.dict(os.environ, {"XLA_FLAGS": "--xla_gpu_deterministic_ops=unknown"}):
            with self.assertRaisesRegex(ValueError, "Invalid existing"):
                configure_execution(ENABLED)


if __name__ == "__main__":
    unittest.main()
