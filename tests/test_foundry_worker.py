from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

REVISION = "a" * 40
COMMIT = "c" * 40
BASE = "d" * 40
REPO = "example/artifacts"


def worker():
    from mlx_foundry import foundry_worker

    return foundry_worker


def intent(*, backend="mlx_lm", benchmark=False):
    return {
        "version": 1,
        "deployment_id": "test-deployment",
        "operation_id": "operation",
        "lease_id": "lease",
        "profile_id": "mlx-batch",
        "profile_revision": "review-1",
        "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        "workload": {
            "kind": "mlx-foundry",
            "model": {"repository": "example/model", "revision": REVISION},
            "mlx": {
                "backend": backend,
                "quant_bits": [4, 8],
                "output": f"hf://{REPO}",
                "benchmark": benchmark,
            },
        },
    }


class FakeHub:
    def __init__(self, directory):
        self.directory = directory
        self.files = {}
        self.uploads = 0
        self.fail_upload = False
        self.corrupt = False

    def repo_info(self, repo_id, **kwargs):
        assert repo_id == REPO
        return SimpleNamespace(sha=COMMIT if self.files else BASE)

    def get_paths_info(self, repo_id, paths, *, revision, expand=False):
        assert repo_id == REPO
        assert revision == (COMMIT if self.files else BASE)
        return [
            SimpleNamespace(
                path=name, size=len(self.files[name]), lfs=None,
                last_commit=SimpleNamespace(oid=COMMIT)
            )
            for name in paths
            if name in self.files
        ]

    def hf_hub_download(self, repo_id, name, *, revision):
        assert repo_id == REPO
        assert revision == COMMIT
        file = self.directory / sha256(name.encode()).hexdigest()
        file.write_bytes(b"tampered" if self.corrupt and name.endswith(".safetensors") else self.files[name])
        return file

    def create_commit(self, repo_id, operations, *, commit_message, parent_commit):
        assert repo_id == REPO
        assert parent_commit == BASE
        self.uploads += 1
        for operation in operations:
            with operation.as_file() as stream:
                self.files[operation.path_in_repo] = stream.read()
        if self.fail_upload:
            raise OSError("response lost")
        return SimpleNamespace(oid=COMMIT)


def converter(*, counts=(4, 8), mismatch=False):
    from safetensors.numpy import save_file
    import numpy as np

    def convert(*, model_id, revision, quants, backend, output_dir):
        assert model_id == "example/model" and revision == REVISION
        assert quants == [4, 8] and backend == "mlx_lm"
        results = []
        for bits in counts:
            path = output_dir / f"q{bits}"
            path.mkdir()
            (path / "config.json").write_text('{"model_type":"qwen2"}')
            save_file({"weight": np.ones(12)}, path / "model.safetensors")
            (path / "conversion_metadata.json").write_text(json.dumps({
                "source_model": model_id,
                "source_revision": "b" * 40 if mismatch else revision,
                "quant_bits": bits,
                "backend": backend,
            }))
            results.append(SimpleNamespace(
                quant_bits=bits, output_path=path, source_model=model_id, source_revision=revision,
            ))
        return results

    return convert


def test_verified_publication_commits_one_receipt(tmp_path):
    module = worker()
    api = FakeHub(tmp_path)
    receipt = module.run_conversion(intent(), tmp_path, tmp_path, api, convert=converter())
    saved = json.loads(receipt.read_text())

    assert saved["operation_id"] == "operation"
    assert saved["lease_id"] == "lease"
    assert saved["profile_id"] == "mlx-batch"
    assert saved["profile_revision"] == "review-1"
    assert saved["source_revision"] == REVISION
    assert saved["artifact_commit"] == COMMIT
    assert set(saved["quant_bits"]) == {4, 8}
    assert len(saved["files"]) == 6
    for entry in saved["files"]:
        data = api.files[entry["path"]]
        assert entry["sha256"] == sha256(data).hexdigest()
        assert entry["size"] == len(data)
    assert module.run_conversion(intent(), tmp_path, tmp_path, api, convert=None) == receipt
    assert api.uploads == 1


@pytest.mark.parametrize("mode", ["partial", "provenance", "corrupt", "unsupported", "simulated-benchmark"])
def test_failed_work_cannot_issue_receipt(tmp_path, mode):
    module = worker()
    api = FakeHub(tmp_path)
    api.corrupt = mode == "corrupt"
    work = intent(
        backend={"unsupported": "mflux", "simulated-benchmark": "mlx_vlm"}.get(mode, "mlx_lm"),
        benchmark=mode == "simulated-benchmark",
    )
    fake_convert = converter(counts=(4,) if mode == "partial" else (4, 8), mismatch=mode == "provenance")

    with pytest.raises((ValueError, RuntimeError, OSError)):
        module.run_conversion(work, tmp_path, tmp_path, api, convert=fake_convert)

    assert not list(tmp_path.glob("*.json"))
    assert api.uploads == (1 if mode == "corrupt" else 0)


def test_remote_manifest_recovers_after_lost_commit_response(tmp_path):
    module = worker()
    api = FakeHub(tmp_path)
    api.fail_upload = True

    with pytest.raises(OSError):
        module.run_conversion(intent(), tmp_path, tmp_path, api, convert=converter())

    receipt = module.run_conversion(intent(), tmp_path, tmp_path, api, convert=None)
    assert json.loads(receipt.read_text())["artifact_commit"] == COMMIT
    assert api.uploads == 1


def test_existing_receipt_is_checked_against_immutable_manifest(tmp_path):
    module = worker()
    api = FakeHub(tmp_path)
    receipt = module.run_conversion(intent(), tmp_path, tmp_path, api, convert=converter())
    modified = json.loads(receipt.read_text())
    modified["files"][0]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(modified))

    with pytest.raises(ValueError, match="receipt.*manifest"):
        module.run_conversion(intent(), tmp_path, tmp_path, api, convert=None)


def test_corrupt_safetensors_do_not_reach_publication(tmp_path):
    module = worker()
    api = FakeHub(tmp_path)

    def convert(**kwargs):
        outputs = converter()(**kwargs)
        for output in outputs:
            header = b'{"weight":{"dtype":"NOT_A_DTYPE","shape":[1],"data_offsets":[0,1]}}'
            (output.output_path / "model.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + b"x"
            )
        return outputs

    with pytest.raises(ValueError, match="weight shard"):
        module.run_conversion(intent(), tmp_path, tmp_path, api, convert=convert)
    assert api.uploads == 0


def test_reviewed_benchmark_is_captured_for_each_variant(tmp_path):
    module = worker()
    api = FakeHub(tmp_path)

    def benchmark(path):
        bits = int(path.name[1:])
        return SimpleNamespace(
            quant_bits=bits, tokens_per_second=bits + 0.5, time_to_first_token_ms=4,
            peak_memory_mb=123, num_runs=5,
        )

    receipt = module.run_conversion(
        intent(benchmark=True), tmp_path, tmp_path, api, convert=converter(), benchmark=benchmark,
    )
    saved = json.loads(receipt.read_text())
    assert saved["benchmarks"]["4"]["tokens_per_second"] == 4.5
    assert saved["benchmarks"]["8"]["tokens_per_second"] == 8.5
    assert saved["benchmarks"]["4"]["num_runs"] == 5
