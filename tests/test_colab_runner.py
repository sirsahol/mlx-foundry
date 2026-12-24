"""Hermetic mocked unit tests for the Colab batch conversion runner and CLI."""

from __future__ import annotations

import ast
import importlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import mlx_foundry.colab_runner as colab_runner_mod
from mlx_foundry.cli import app
from mlx_foundry.colab_runner import (
    ColabBatchConfig,
    ColabBatchRunner,
    ColabReserveFloorExceeded,
    export_notebook,
)


def test_build_remote_script_cpu_installs_mlx_cpu():
    """CPU accelerator generates script installing mlx[cpu] + mlx-lm and purging cache."""
    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@main"],
        quants=[4, 8],
        accelerator="cpu",
    )
    script = ColabBatchRunner.build_remote_script(config)

    ast.parse(script)
    assert "mlx[cpu]" in script
    assert "mlx[cuda13]" not in script
    assert "mlx-lm" in script
    assert "ai-edge-torch" not in script
    assert "models--*" in script
    assert "HF_TOKEN" in script
    assert "Qwen/Qwen2.5-0.5B-Instruct@main" in script


def test_build_remote_script_gpu_installs_mlx_cuda13():
    """GPU accelerator generates script installing mlx[cuda13] + mlx-lm without hardcoded token."""
    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-1.5B-Instruct@rev123"],
        quants=[4],
        accelerator="L4",
    )
    script = ColabBatchRunner.build_remote_script(config)

    ast.parse(script)
    assert "mlx[cuda13]" in script
    assert "mlx[cpu]" not in script
    assert "mlx-lm" in script
    assert "hf_secret_should_not_exist" not in script
    assert "snapshot_download" in script


def test_build_remote_script_litert_installs_ai_edge_torch():
    """LiteRT backend includes ai-edge-torch and converter invocation."""
    config = ColabBatchConfig(
        models=["google/gemma-2b-it@abc999"],
        quants=[4],
        accelerator="T4",
        backend="litert",
    )
    script = ColabBatchRunner.build_remote_script(config)

    ast.parse(script)
    assert "mlx[cuda13]" in script
    assert "ai-edge-torch" in script
    assert "ai_edge_torch.generative.tools.converter" in script


def test_config_validation_rejects_invalid_accelerator_and_backend():
    """Invalid accelerator or backend raises ValueError; benchmark defaults to False."""
    cfg = ColabBatchConfig(models=["org/model"], quants=[4])
    assert cfg.accelerator == "L4"
    assert cfg.benchmark is False

    with pytest.raises(ValueError, match="Invalid accelerator"):
        ColabBatchConfig(models=["org/model"], quants=[4], accelerator="H100")

    with pytest.raises(ValueError, match="Invalid backend"):
        ColabBatchConfig(models=["org/model"], quants=[4], backend="unknown")


def test_reserve_floor_refuses_below_floor():
    """Runner refuses execution before allocating a session when balance <= cu_reserve_floor."""
    calls: list[list[str]] = []

    def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
        calls.append(args)
        if "usage" in args:
            return "Current balance: 15.5 compute units\nEligible GPUs: T4, L4\n"
        return ""

    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@main"],
        quants=[4],
        accelerator="L4",
        cu_reserve_floor=20.0,
        allow_usd_spillover=False,
    )

    with pytest.raises(ColabReserveFloorExceeded):
        ColabBatchRunner().run(config, runner=fake_runner)

    assert len(calls) == 1
    assert calls[0][-1] == "usage"


def test_allow_usd_spillover_bypasses_reserve_floor():
    """allow_usd_spillover=True permits execution even when CU balance <= reserve floor."""
    calls: list[list[str]] = []
    usage_responses = iter(
        [
            "Current balance: 10.0 compute units\nEligible GPUs: L4\n",
            "Current balance: 7.5 compute units\nEligible GPUs: L4\n",
        ]
    )

    def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
        calls.append(args)
        if "usage" in args:
            return next(usage_responses)
        return "ok"

    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@main"],
        quants=[4],
        accelerator="L4",
        cu_reserve_floor=20.0,
        allow_usd_spillover=True,
    )
    res = ColabBatchRunner().run(config, runner=fake_runner)
    assert res["cu_delta"] == pytest.approx(2.5)
    assert any("new" in c for c in calls)
    assert any("stop" in c for c in calls)


def test_guaranteed_colab_stop_on_exec_failure():
    """colab stop -s <session> is always called in finally even if colab exec fails."""
    calls: list[list[str]] = []
    captured_scripts: list[str] = []

    def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
        calls.append(args)
        if "usage" in args:
            return "Current balance: 50.0 compute units\nEligible GPUs: T4, L4\n"
        if "exec" in args:
            file_idx = args.index("--file") + 1
            captured_scripts.append(Path(args[file_idx]).read_text(encoding="utf-8"))
            raise RuntimeError("remote conversion crashed")
        return ""

    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@main"],
        quants=[4],
        accelerator="cpu",
        high_mem=True,
    )

    with pytest.raises(RuntimeError, match="remote conversion crashed"):
        ColabBatchRunner().run(config, runner=fake_runner)

    new_calls = [c for c in calls if "new" in c]
    stop_calls = [c for c in calls if "stop" in c]
    assert len(new_calls) == 1
    assert "--gpu" not in new_calls[0]
    assert "--high-mem" in new_calls[0]
    assert len(stop_calls) == 1
    session_idx = new_calls[0].index("-s") + 1
    stop_session_idx = stop_calls[0].index("-s") + 1
    assert new_calls[0][session_idx] == stop_calls[0][stop_session_idx]
    assert len(captured_scripts) == 1
    assert "mlx[cpu]" in captured_scripts[0]


def test_isolated_google_application_credentials_env(tmp_path: Path, monkeypatch):
    """GOOGLE_APPLICATION_CREDENTIALS is isolated per runner call without mutating os.environ."""
    original_adc = str(tmp_path / "original-adc.json")
    isolated_adc = str(tmp_path / "isolated-colab-adc.json")
    colab_cfg = str(tmp_path / "colab_sessions.json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", original_adc)
    monkeypatch.setenv("HF_TOKEN", "hf_mock_env_token_value")

    seen_envs: list[dict[str, str] | None] = []
    seen_args: list[list[str]] = []
    usage_responses = iter(
        [
            json.dumps({"currentBalance": 80.0, "eligibleGpus": ["L4", "A100"]}),
            json.dumps({"currentBalance": 76.25, "eligibleGpus": ["L4", "A100"]}),
        ]
    )

    def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
        seen_args.append(args)
        seen_envs.append(env)
        if "usage" in args:
            return next(usage_responses)
        return "done"

    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@main"],
        quants=[4],
        accelerator="L4",
        colab_auth_mode="adc",
        colab_config_path=colab_cfg,
        adc_path=isolated_adc,
    )

    ColabBatchRunner().run(config, runner=fake_runner)

    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == original_adc
    assert all(env is not None for env in seen_envs)
    assert all(env["GOOGLE_APPLICATION_CREDENTIALS"] == isolated_adc for env in seen_envs if env)
    assert all("--config" in args and colab_cfg in args for args in seen_args)
    exec_call = next(a for a in seen_args if "exec" in a)
    assert "--env" in exec_call
    assert "HF_TOKEN=hf_mock_env_token_value" in exec_call


def test_telemetry_jsonl_output(tmp_path: Path):
    """Runner appends a JSONL telemetry row with provider='colab' and CU delta."""
    telemetry_file = tmp_path / "logs" / "colab_telemetry.jsonl"
    usage_responses = iter(
        [
            ")]}',\n" + json.dumps({"currentBalance": 100.0, "eligibleGpus": ["A100"]}),
            ")]}',\n" + json.dumps({"currentBalance": 91.5, "eligibleGpus": ["A100"]}),
        ]
    )

    def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
        if "usage" in args:
            return next(usage_responses)
        return "ok"

    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-3B-Instruct@main", "Qwen/Qwen2.5-1.5B-Instruct@rev2"],
        quants=[4, 8],
        accelerator="A100",
        high_mem=True,
        backend="mlx_lm",
        account_profile="research-profile",
        author="test-author",
        telemetry_path=telemetry_file,
    )

    res = ColabBatchRunner().run(config, runner=fake_runner)

    assert res["provider"] == "colab"
    assert res["cu_delta"] == pytest.approx(8.5)
    assert telemetry_file.is_file()

    lines = telemetry_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["provider"] == "colab"
    assert row["accelerator"] == "A100"
    assert row["backend"] == "mlx_lm"
    assert row["models"] == ["Qwen/Qwen2.5-3B-Instruct@main", "Qwen/Qwen2.5-1.5B-Instruct@rev2"]
    assert row["quants"] == [4, 8]
    assert isinstance(row["duration_seconds"], float)
    assert row["cu_delta"] == pytest.approx(8.5)
    assert row["account_profile"] == "research-profile"


def test_pure_stdlib_fallback_without_wardstone(tmp_path: Path, monkeypatch):
    """colab_runner operates standalone when wardstone.colab_guard is unavailable."""
    with patch.dict(sys.modules, {"wardstone.colab_guard": None}):
        fallback_mod = importlib.reload(colab_runner_mod)
        try:
            assert fallback_mod._HAS_WARDSTONE_COLAB is False
            adc_file = str(tmp_path / "fallback-adc.json")
            telemetry_file = tmp_path / "fallback_telemetry.jsonl"
            monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

            usage_iter = iter(
                [
                    "Current balance: 42.0 compute units\nEligible GPUs: T4, L4\n",
                    "Current balance: 39.0 compute units\nEligible GPUs: T4, L4\n",
                ]
            )

            def fake_runner(args: list[str], env: dict[str, str] | None) -> str:
                assert env is not None
                assert env["GOOGLE_APPLICATION_CREDENTIALS"] == adc_file
                if "usage" in args:
                    return next(usage_iter)
                return "ok"

            cfg = fallback_mod.ColabBatchConfig(
                models=["org/model@v1"],
                quants=[4],
                accelerator="T4",
                adc_path=adc_file,
                cu_reserve_floor=20.0,
                telemetry_path=telemetry_file,
            )
            res = fallback_mod.ColabBatchRunner().run(cfg, runner=fake_runner)
            assert res["cu_delta"] == pytest.approx(3.0)
            assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ

            # Also verify reserve floor refusal in fallback mode
            low_cfg = fallback_mod.ColabBatchConfig(
                models=["org/model@v1"],
                quants=[4],
                accelerator="T4",
                cu_reserve_floor=20.0,
            )
            with pytest.raises(fallback_mod.ColabReserveFloorExceeded):
                fallback_mod.ColabBatchRunner().run(
                    low_cfg,
                    runner=lambda _args, _env: "Current balance: 12.0 compute units\n",
                )
        finally:
            importlib.reload(colab_runner_mod)


def test_cli_colab_dry_run_and_flags(tmp_path: Path):
    """Typer `colab` command supports repeatable --model, --dry-run, and default --no-benchmark."""
    cli_runner = CliRunner()
    telemetry_file = tmp_path / "cli_telemetry.jsonl"

    result = cli_runner.invoke(
        app,
        [
            "colab",
            "--model",
            "org/model-a@rev1",
            "--model",
            "org/model-b@rev2",
            "--quants",
            "4,8",
            "--accelerator",
            "cpu",
            "--high-mem",
            "--backend",
            "litert",
            "--account",
            "acct-a",
            "--cu-reserve-floor",
            "25",
            "--allow-usd-spillover",
            "--no-benchmark",
            "--author",
            "test-user",
            "--telemetry-path",
            str(telemetry_file),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "accelerator=cpu" in result.output
    assert "backend=litert" in result.output
    assert "mlx[cpu]" in result.output
    assert "ai-edge-torch" in result.output
    assert "org/model-a@rev1" in result.output
    assert "org/model-b@rev2" in result.output
    assert not telemetry_file.exists()


def test_cli_colab_invokes_runner_with_default_no_benchmark(tmp_path: Path):
    """CLI colab command passes benchmark=False by default and preserves existing commands."""
    cli_runner = CliRunner()

    help_res = cli_runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd_name in ("convert", "benchmark", "card", "publish", "social", "pipeline", "colab"):
        assert cmd_name in help_res.output

    with patch("mlx_foundry.colab_runner.ColabBatchRunner.run") as mock_run:
        mock_run.return_value = {
            "session": "mlx-foundry-test",
            "accelerator": "L4",
            "cu_delta": 1.25,
            "duration_seconds": 12.5,
        }
        res = cli_runner.invoke(
            app,
            [
                "colab",
                "-m",
                "org/model@main",
                "--telemetry-path",
                str(tmp_path / "t.jsonl"),
            ],
        )

    assert res.exit_code == 0, res.output
    mock_run.assert_called_once()
    passed_cfg = mock_run.call_args[0][0]
    assert passed_cfg.accelerator == "L4"
    assert passed_cfg.benchmark is False
    assert passed_cfg.models == ["org/model@main"]
    assert passed_cfg.quants == [4, 8, 16]


def _cell_text(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else str(src)


def test_export_notebook_gpu_and_litert_nbformat4(tmp_path: Path, monkeypatch):
    """export_notebook writes valid nbformat-4 JSON with expected cells and zero hardcoded secrets."""
    secret_sentinel = "hf_do_not_leak_this_secret_value"
    monkeypatch.setenv("HF_TOKEN", secret_sentinel)

    out_path = tmp_path / "notebooks" / "convert_litert.ipynb"
    config = ColabBatchConfig(
        models=["Qwen/Qwen2.5-0.5B-Instruct@rev42", "google/gemma-2b-it@main"],
        quants=[4, 8],
        accelerator="L4",
        high_mem=True,
        backend="litert",
        author="test-author",
    )

    returned = export_notebook(config, out_path)
    assert returned == out_path
    assert out_path.is_file()

    raw_text = out_path.read_text(encoding="utf-8")
    assert secret_sentinel not in raw_text

    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    assert isinstance(nb["nbformat_minor"], int)
    assert nb["metadata"]["kernelspec"]["language"] == "python"
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "L4"

    cells = nb["cells"]
    assert len(cells) == 4

    # Markdown title/metadata cell
    assert cells[0]["cell_type"] == "markdown"
    md_text = _cell_text(cells[0])
    assert "Qwen/Qwen2.5-0.5B-Instruct@rev42" in md_text
    assert "google/gemma-2b-it@main" in md_text
    assert "4, 8" in md_text
    assert "L4" in md_text
    assert "litert" in md_text

    # Code cell 1: pip install
    for code_cell in cells[1:]:
        assert code_cell["cell_type"] == "code"
        assert code_cell["execution_count"] is None
        assert code_cell["outputs"] == []

    install_text = _cell_text(cells[1])
    assert "pip install" in install_text
    assert "mlx[cuda13]" in install_text
    assert "mlx[cpu]" not in install_text
    assert "mlx-lm" in install_text
    assert "ai-edge-torch" in install_text

    # Code cell 2: HF_TOKEN from Colab userdata / env
    auth_text = _cell_text(cells[2])
    ast.parse(auth_text)
    assert 'userdata.get("HF_TOKEN")' in auth_text
    assert 'os.environ.get("HF_TOKEN")' in auth_text

    # Code cell 3: build_remote_script(config)
    script_text = _cell_text(cells[3])
    ast.parse(script_text)
    assert script_text == ColabBatchRunner.build_remote_script(config)


def test_export_notebook_cpu_uses_mlx_cpu(tmp_path: Path):
    """export_notebook for CPU selects mlx[cpu] + mlx-lm and omits GPU metadata."""
    out_path = tmp_path / "cpu.ipynb"
    config = ColabBatchConfig(
        models=["org/model@main"],
        quants=[4],
        accelerator="cpu",
        backend="mlx_lm",
    )

    export_notebook(config, out_path)
    nb = json.loads(out_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert "accelerator" not in nb["metadata"]
    assert "gpuType" not in nb["metadata"]["colab"]

    install_text = _cell_text(nb["cells"][1])
    assert "pip install" in install_text
    assert "mlx[cpu]" in install_text
    assert "mlx[cuda13]" not in install_text
    assert "mlx-lm" in install_text
    assert "ai-edge-torch" not in install_text


def test_cli_colab_export_notebook_skips_vm_launch(tmp_path: Path):
    """CLI `colab --export-notebook` writes .ipynb and exits cleanly without calling runner.run."""
    cli_runner = CliRunner()
    nb_path = tmp_path / "out" / "batch.ipynb"

    with patch("mlx_foundry.colab_runner.ColabBatchRunner.run") as mock_run:
        res = cli_runner.invoke(
            app,
            [
                "colab",
                "--model",
                "org/model@v1",
                "--quants",
                "4,8",
                "--accelerator",
                "T4",
                "--backend",
                "litert",
                "--export-notebook",
                str(nb_path),
            ],
        )

    assert res.exit_code == 0, res.output
    assert "[OK]" in res.output
    mock_run.assert_not_called()
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    assert "mlx[cuda13]" in _cell_text(nb["cells"][1])
    assert "ai-edge-torch" in _cell_text(nb["cells"][1])
