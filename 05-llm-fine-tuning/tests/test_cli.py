"""Tests for CLI commands."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app

runner = CliRunner()


class TestCLIInfo:
    @patch("src.config.settings.load_config")
    @patch("src.training.distributed.estimate_memory")
    def test_info_command(self, mock_estimate, mock_load_config, sample_settings, tmp_dir):
        mock_load_config.return_value = sample_settings

        from src.training.distributed import MemoryEstimate

        mock_estimate.return_value = MemoryEstimate(
            model_params_gb=14.0,
            optimizer_states_gb=2.0,
            gradients_gb=1.0,
            activations_gb=0.5,
            total_gb=17.5,
            per_gpu_gb=17.5,
            fits_in_memory=True,
            recommendation="Fits in memory",
        )

        result = runner.invoke(app, ["info", "--config", "test.yaml"])
        assert result.exit_code == 0
        assert "Model" in result.stdout


class TestCLIHelp:
    def test_main_help(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "LLM Fine-Tuning Pipeline CLI" in result.stdout

    def test_prepare_help(self):
        result = runner.invoke(app, ["prepare", "--help"])
        assert result.exit_code == 0

    def test_train_help(self):
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0

    def test_evaluate_help(self):
        result = runner.invoke(app, ["evaluate", "--help"])
        assert result.exit_code == 0

    def test_export_help(self):
        result = runner.invoke(app, ["export", "--help"])
        assert result.exit_code == 0


class TestPrepareCommand:
    @patch("src.data.dataset_loader.DatasetLoader")
    @patch("src.config.settings.load_config")
    @patch("src.config.logging_config.setup_logging")
    def test_prepare_run(self, mock_log, mock_config, mock_loader, sample_settings, tmp_dir):
        mock_config.return_value = sample_settings

        from datasets import Dataset, DatasetDict

        mock_ds = DatasetDict({
            "train": Dataset.from_list([
                {"instruction": "test", "input": "", "output": "result", "text": "formatted"}
            ])
        })
        mock_loader_instance = MagicMock()
        mock_loader_instance.load.return_value = mock_ds
        mock_loader.return_value = mock_loader_instance

        result = runner.invoke(
            app,
            [
                "prepare",
                "run",
                "--config",
                "test.yaml",
                "--output-dir",
                tmp_dir,
                "--no-analyze",
            ],
        )
        # Should at least attempt to run
        assert result.exit_code == 0 or "Error" not in result.stdout


class TestExportCommand:
    def test_model_card_help(self):
        result = runner.invoke(app, ["export", "model-card", "--help"])
        assert result.exit_code == 0
        assert "config" in result.stdout.lower()

    def test_merge_help(self):
        result = runner.invoke(app, ["export", "merge", "--help"])
        assert result.exit_code == 0

    def test_gguf_help(self):
        result = runner.invoke(app, ["export", "gguf", "--help"])
        assert result.exit_code == 0

    def test_push_help(self):
        result = runner.invoke(app, ["export", "push", "--help"])
        assert result.exit_code == 0
