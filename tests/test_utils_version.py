from importlib import metadata
import sys

from mlx_foundry.utils import get_mlx_lm_version


def test_mlx_version_does_not_import_gpu_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    monkeypatch.setattr(metadata, "version", lambda name: {"mlx-lm": "1.2.3"}[name])
    assert get_mlx_lm_version() == "1.2.3"
