"""Tests for batch conversion and post-conversion cache cleanup."""

from pathlib import Path
from unittest.mock import patch

from mlx_foundry.batch_convert import cleanup_model_cache, run_batch


def test_cleanup_model_cache_direct_dir(tmp_path: Path):
    """Test cleanup_model_cache removes models--* directory directly."""
    cache_dir = tmp_path / "hub"
    cache_dir.mkdir(parents=True)
    model_cache = cache_dir / "models--IFM--K2-Horizon-7B"
    model_cache.mkdir()
    (model_cache / "snapshots").mkdir()
    (model_cache / "snapshots" / "dummy_weights.bin").write_bytes(b"12345")

    assert model_cache.exists()
    cleaned = cleanup_model_cache("IFM/K2-Horizon-7B", cache_dir=cache_dir)
    assert cleaned is True
    assert not model_cache.exists()


def test_cleanup_model_cache_nonexistent(tmp_path: Path):
    """Test cleanup_model_cache handles non-existent model cache without error."""
    cache_dir = tmp_path / "hub"
    cache_dir.mkdir(parents=True)
    cleaned = cleanup_model_cache("nonexistent/model", cache_dir=cache_dir)
    assert cleaned is False


@patch("mlx_foundry.batch_convert.cleanup_model_cache")
@patch("mlx_foundry.batch_convert.check_architecture_support", return_value=(True, "qwen2"))
@patch("mlx_foundry.batch_convert.run_pipeline")
def test_run_batch_cleans_up_on_success(mock_pipeline, mock_arch, mock_cleanup, tmp_path: Path):
    """Test run_batch triggers cleanup_model_cache when conversion succeeds."""
    progress_file = tmp_path / "batch_progress.json"

    res = run_batch(
        models=["TokenRhythm/NeoHorse-1-9B"],
        dry_run=False,
        progress_file=progress_file,
    )

    assert "TokenRhythm/NeoHorse-1-9B" in res["completed"]
    mock_pipeline.assert_called_once()
    mock_cleanup.assert_called_once_with("TokenRhythm/NeoHorse-1-9B", cache_dir=None)


@patch("mlx_foundry.batch_convert.cleanup_model_cache")
@patch("mlx_foundry.batch_convert.check_architecture_support", return_value=(True, "qwen2"))
@patch("mlx_foundry.batch_convert.run_pipeline", side_effect=RuntimeError("GPU OOM"))
def test_run_batch_cleans_up_on_failure(mock_pipeline, mock_arch, mock_cleanup, tmp_path: Path):
    """Test run_batch triggers cleanup_model_cache even when conversion fails."""
    progress_file = tmp_path / "batch_progress.json"

    res = run_batch(
        models=["IFM/K2-Horizon-7B"],
        dry_run=False,
        progress_file=progress_file,
    )

    assert len(res["failed"]) == 1
    assert res["failed"][0]["model"] == "IFM/K2-Horizon-7B"
    mock_pipeline.assert_called_once()
    mock_cleanup.assert_called_once_with("IFM/K2-Horizon-7B", cache_dir=None)


@patch("mlx_foundry.batch_convert.cleanup_model_cache")
@patch("mlx_foundry.batch_convert.run_pipeline")
def test_run_batch_dry_run(mock_pipeline, mock_cleanup, tmp_path: Path):
    """Test run_batch dry run does not trigger pipeline or cleanup."""
    progress_file = tmp_path / "batch_progress.json"

    res = run_batch(
        models=["IFM/K2-Horizon-7B"],
        dry_run=True,
        progress_file=progress_file,
    )

    assert "IFM/K2-Horizon-7B" in res["completed"]
    mock_pipeline.assert_not_called()
    mock_cleanup.assert_not_called()


def test_pinned_batch_preserves_revision_identity(tmp_path, monkeypatch):
    """A completed or unpinned variant cannot suppress a different pinned revision."""
    from unittest.mock import Mock

    from mlx_foundry import batch_convert

    model = "example/model"
    first, second, done = "a" * 40, "b" * 40, "c" * 40
    progress_file = tmp_path / "batch_progress.json"
    batch_convert.save_progress(
        {"completed": [model, f"{model}@{done}"], "failed": [], "skipped": []},
        progress_file,
    )
    convert = Mock()
    arch = Mock(return_value=(True, "qwen2"))
    prefetch = Mock()
    cleanup = Mock()
    monkeypatch.setattr(batch_convert, "run_pipeline", convert)
    monkeypatch.setattr(batch_convert, "check_architecture_support", arch)
    monkeypatch.setattr(batch_convert, "start_prefetch", prefetch)
    monkeypatch.setattr(batch_convert, "cleanup_model_cache", cleanup)
    monkeypatch.setattr(batch_convert, "get_disk_free_gb", lambda _: 100.0)

    progress = run_batch(
        [f"{model}@{first}", {"model": model, "revision": second}, f"{model}@{done}"],
        progress_file=progress_file,
    )

    assert progress["completed"][-2:] == [f"{model}@{first}", f"{model}@{second}"]
    assert [call.kwargs["revision"] for call in arch.call_args_list] == [first, second]
    assert [call.kwargs["revision"] for call in convert.call_args_list] == [first, second]
    assert len({call.kwargs["output_dir"] for call in convert.call_args_list}) == 2
    prefetch.assert_called_once_with(model, cache_dir=None, revision=second)
    cleanup.assert_not_called()


def test_batch_rejects_invalid_revision_before_prefetch(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import pytest

    from mlx_foundry import batch_convert

    start = Mock()
    monkeypatch.setattr(batch_convert, "start_prefetch", start)
    monkeypatch.setattr(batch_convert, "run_pipeline", Mock())
    monkeypatch.setattr(batch_convert, "check_architecture_support", Mock(return_value=(True, "qwen2")))
    monkeypatch.setattr(batch_convert, "cleanup_model_cache", Mock())
    monkeypatch.setattr(batch_convert, "get_disk_free_gb", lambda _: 100.0)

    with pytest.raises(ValueError, match="revision"):
        run_batch(["example/ok", "example/bad@main"], progress_file=tmp_path / "progress.json")

    start.assert_not_called()


def test_pinned_prefetches_track_separate_commits_and_skip_process_lookup(monkeypatch):
    from threading import Event
    from unittest.mock import Mock

    from mlx_foundry import batch_convert, downloader

    release = Event()
    download = Mock(side_effect=lambda *a, **kw: release.wait(timeout=2))
    lookup = Mock(side_effect=AssertionError("unpinned process lookup"))
    monkeypatch.setattr(downloader, "download_model_snapshot", download)
    monkeypatch.setattr("subprocess.run", lookup)
    monkeypatch.setattr(batch_convert, "_active_prefetches", {})

    model = "example/model"
    first, second = "a" * 40, "b" * 40
    threads = []
    try:
        for revision in (first, second, first):
            threads.append(batch_convert.start_prefetch(model, revision=revision))
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=2)

    assert threads[0] is threads[2]
    assert threads[0] is not threads[1]
    assert {call.kwargs["revision"] for call in download.call_args_list} == {first, second}
    lookup.assert_not_called()
