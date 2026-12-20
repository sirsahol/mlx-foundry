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


def test_gcs_workload_requires_reviewed_private_prefix():
    work = intent()
    work["workload"]["mlx"]["output"] = "gs://gpu-worker-foundry-28471-mlx-test/mlx-foundry/test"
    binding, _ = worker()._workload(work)
    assert binding["version"] == 2
    assert binding["artifact_repo"] == work["workload"]["mlx"]["output"]
    work["workload"]["mlx"]["output"] += "/../other"
    with pytest.raises(ValueError):
        worker()._workload(work)


@pytest.mark.parametrize("failure", [None, "partial", "lost-finalize", "transient-read"])
def test_gcs_worker_publishes_manifest_last_and_verifies_pinned_bytes(tmp_path, failure):
    from http.client import RemoteDisconnected
    from io import BytesIO
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, unquote, urlsplit

    from mlx_foundry.foundry_gcs import GCS

    location = "gs://gpu-worker-foundry-28471-mlx-test/mlx-foundry/test"
    bucket = "gpu-worker-foundry-28471-mlx-test"
    work = intent()
    work["workload"]["mlx"]["output"] = location
    objects = {}
    uploads = []
    reads = []
    fail = failure

    def open_request(request, timeout):
        nonlocal fail
        address = urlsplit(request.full_url)
        query = parse_qs(address.query)
        assert address.netloc == "storage.googleapis.com"
        assert request.get_header("Authorization") == "Bearer test-token"
        assert timeout > 0
        if request.get_method() == "POST":
            assert address.path == f"/upload/storage/v1/b/{bucket}/o"
            assert query["ifGenerationMatch"] == ["0"]
            assert query["uploadType"] == ["media"]
            name = query["name"][0]
            if name in objects:
                raise HTTPError(request.full_url, 412, "", {}, None)
            if fail == "partial" and uploads:
                fail = None
                raise OSError("mid-upload interruption")
            if name.endswith("/manifest.json"):
                assert all(upload in reads for upload in uploads)
            data = request.data.read() if hasattr(request.data, "read") else request.data
            assert int(request.get_header("Content-length")) == len(data)
            generation = str(len(uploads) + 100)
            objects[name] = (generation, data)
            uploads.append(name)
            if fail == "lost-finalize" and name.endswith("/manifest.json"):
                fail = None
                raise OSError("final response lost")
        else:
            name = unquote(address.path.removeprefix(f"/storage/v1/b/{bucket}/o/"))
            if fail == "transient-read":
                fail = None
                raise RemoteDisconnected("response interrupted")
            if name not in objects:
                raise HTTPError(request.full_url, 404, "", {}, None)
            generation, data = objects[name]
            if query.get("alt") == ["media"]:
                assert query["generation"] == query["ifGenerationMatch"] == [generation]
                reads.append(name)
                return BytesIO(data)
        return BytesIO(json.dumps({
            "bucket": bucket, "name": name, "generation": generation, "size": str(len(data)),
        }).encode())

    storage = GCS(location, "test-token", open_request)
    if failure in {"partial", "lost-finalize"}:
        with pytest.raises(OSError):
            worker().run_conversion(work, tmp_path, tmp_path, None, convert=converter(), gcs=storage)
        assert not list(tmp_path.glob("*.json"))
    receipt = worker().run_conversion(work, tmp_path, tmp_path, None, convert=converter(), gcs=storage)
    saved = json.loads(receipt.read_text())
    assert uploads[-1].endswith("/manifest.json")
    assert len(uploads) == len({entry["sha256"] for entry in saved["files"]}) + 1
    assert saved["artifact_generation"] == objects[uploads[-1]][0]
    assert all(name in reads for name in uploads)
    assert worker().run_conversion(work, tmp_path, tmp_path, None, gcs=storage) == receipt
    assert len(uploads) == len(objects)

    shard = next(entry for entry in saved["files"] if entry["path"].endswith(".safetensors"))
    name = next(name for name in objects if name.endswith("/" + shard["sha256"]))
    generation, data = objects[name]
    objects[name] = generation, b"x" * len(data)
    with pytest.raises(ValueError, match="digest"):
        worker().run_conversion(work, tmp_path, tmp_path, None, gcs=storage)
