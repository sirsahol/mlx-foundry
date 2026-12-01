"""Execute an MLX workload handed off by the trusted Foundry worker runner."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from typing import Any

from mlx_foundry.config import VALID_QUANTS
from mlx_foundry.downloader import validate_revision
from mlx_foundry.foundry_control import _expiry, _write_once
from mlx_foundry.foundry_gcs import GCS, PATH_PART, location_parts, mounted_token, valid_generation
from mlx_foundry.utils import read_conversion_metadata

_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_SHA = re.compile(r"[0-9a-f]{64}")
_MAX_MANIFEST = 512 * 1024
_CHUNK = 1024 * 1024
_IDENTITY = ("deployment_id", "operation_id", "lease_id", "profile_id", "profile_revision")


def _read_document(path: Path, maximum: int = _MAX_MANIFEST) -> dict[str, Any]:
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("MLX artifact metadata exceeds its size limit")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("invalid MLX artifact metadata")
    return value


def _workload(intent: dict[str, Any]) -> tuple[dict[str, Any], datetime]:
    try:
        identity = {key: intent[key] for key in _IDENTITY}
        workload = intent["workload"]
        model = workload["model"]
        conversion = workload["mlx"]
        source = model["repository"]
        revision = model["revision"]
        backend = conversion["backend"]
        bits = conversion["quant_bits"]
        location = conversion["output"]
        benchmark = conversion["benchmark"]
        expires = _expiry(intent["expires_at"])
        gcs = location.startswith("gs://")
        if gcs:
            location_parts(location)
        if (
            intent["version"] != 1 or workload["kind"] != "mlx-foundry"
            or any(
                not isinstance(value, str) or not value.strip() or len(value) > 512
                for value in identity.values()
            )
            or not _REPO.fullmatch(source) or model.get("file")
            or (not gcs and (not location.startswith("hf://") or not _REPO.fullmatch(location[5:])))
            or (gcs and (benchmark or 16 in bits))
            or not isinstance(bits, list) or not bits
            or any(type(bit) is not int or bit not in VALID_QUANTS for bit in bits)
            or len(set(bits)) != len(bits)
            or type(benchmark) is not bool
        ):
            raise ValueError
        validate_revision(revision)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("invalid MLX Foundry worker intent") from None

    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(source)
    if not gcs:
        validate_repo_id(location[5:])
    if backend not in {"mlx_lm", "mlx_vlm"}:
        raise ValueError("Foundry worker requires a backend that supports immutable source revisions")
    if benchmark and backend != "mlx_lm":
        raise ValueError("Foundry worker benchmark requires mlx_lm")

    return {
        "version": 2 if gcs else 1, **identity, "source_model": source, "source_revision": revision,
        "backend": backend, "quant_bits": sorted(bits), "artifact_repo": location if gcs else location[5:],
        "benchmark_requested": benchmark,
    }, expires


def _ensure_active(expires: datetime) -> None:
    if datetime.now(timezone.utc) >= expires:
        raise TimeoutError("MLX worker lease has expired")


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(_CHUNK):
            digest.update(block)
            size += len(block)
    return size, digest.hexdigest()


def _check_weight_shard(path: Path) -> None:
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="numpy") as shard:
            if not any(all(shard.get_slice(name).get_shape()) for name in shard.keys()):
                raise ValueError("converted weight shard contains no tensor data")
    except SafetensorError:
        raise ValueError("converted weight shard is invalid") from None


def _artifact_files(
    result: Any, conversion_dir: Path, binding: dict[str, Any], prefix: str
) -> dict[str, Path]:
    path = Path(result.output_path)
    if path.is_symlink() or path.parent != conversion_dir or not path.is_dir():
        raise ValueError("MLX conversion produced an invalid output directory")
    if result.source_model != binding["source_model"] or result.source_revision != binding["source_revision"]:
        raise ValueError("MLX conversion provenance does not match the worker intent")
    quant = result.quant_bits
    read_conversion_metadata(
        path, model_id=binding["source_model"], revision=binding["source_revision"],
        backend=binding["backend"], quant_bits=quant,
    )
    files = {}
    for entry in sorted(path.rglob("*")):
        relative = entry.relative_to(path)
        if entry.is_symlink() or any(part.startswith(".") for part in relative.parts):
            raise ValueError("MLX output contains an unsupported artifact path")
        if entry.is_file():
            files[relative.as_posix()] = entry
        elif not entry.is_dir():
            raise ValueError("MLX output contains a special file")
    if "config.json" not in files or not _read_document(files["config.json"]):
        raise ValueError("MLX output has no model configuration")
    weights = {name for name in files if name.endswith(".safetensors")}
    if not weights:
        raise ValueError("MLX output has no safetensors weights")
    for name in weights:
        _check_weight_shard(files[name])
    index = files.get("model.safetensors.index.json")
    if index is not None:
        weight_map = _read_document(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or set(weight_map.values()) != weights:
            raise ValueError("MLX output is missing an indexed weight shard")
    return {f"{prefix}/{quant}bit/{name}": entry for name, entry in files.items()}


def _verify_remote(
    hf: Any, binding: dict[str, Any], prefix: str, manifest: dict[str, Any],
    commit: str, expires: datetime,
) -> None:
    validate_revision(commit)
    repo = binding["artifact_repo"]
    if hf.repo_info(repo, revision=commit).sha != commit:
        raise ValueError("Hugging Face did not confirm the immutable artifact commit")
    files = _manifest_entries(binding, prefix, manifest)
    paths = list(files)
    for start in range(0, len(paths), 50):
        _ensure_active(expires)
        batch = paths[start : start + 50]
        found = {entry.path: entry for entry in hf.get_paths_info(repo, batch, revision=commit)}
        for name in batch:
            _ensure_active(expires)
            size, digest, _ = files[name]
            remote = found.get(name)
            if remote is None or remote.size != size:
                raise ValueError("published MLX file is missing or a different size")
            if remote.lfs is not None:
                verified = remote.lfs.sha256 == digest
            else:
                output = Path(hf.hf_hub_download(repo, name, revision=commit))
                verified = _file_digest(output) == (size, digest)
            if not verified:
                raise ValueError("published MLX file digest does not match")


def _manifest_entries(
    binding: dict[str, Any], prefix: str, manifest: dict[str, Any],
) -> dict[str, tuple[int, str, str]]:
    if any(manifest.get(key) != value for key, value in binding.items()):
        raise ValueError("remote MLX artifact manifest does not match the worker intent")
    gcs = binding["version"] == 2
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries or (gcs and len(entries) > 500):
        raise ValueError("remote MLX artifact manifest has no files")
    files = {}
    variants = {f"{bit}bit" for bit in binding["quant_bits"]}
    fields = {"path", "size", "sha256", "generation"} if gcs else {"path", "size", "sha256"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ValueError("remote MLX artifact manifest has an invalid file entry")
        name, size, digest = entry["path"], entry["size"], entry["sha256"]
        if not isinstance(name, str) or not isinstance(digest, str):
            raise ValueError("remote MLX artifact manifest has an invalid file entry")
        generation = entry.get("generation", "")
        relative = PurePosixPath(name)
        if (
            not name.startswith(prefix + "/") or len(relative.parts) < 4
            or relative.parts[2] not in variants or name != relative.as_posix()
            or any(part.startswith(".") for part in relative.parts)
            or name in files or type(size) is not int or size < 0 or not _SHA.fullmatch(digest)
            or (gcs and (len(name) > 512 or not valid_generation(generation)
                        or any(not PATH_PART.fullmatch(part) for part in relative.parts)))
        ):
            raise ValueError("remote MLX artifact manifest has an invalid file entry")
        files[name] = size, digest, generation
    for bit in binding["quant_bits"]:
        variant = f"{prefix}/{bit}bit/"
        if (
            not {variant + "config.json", variant + "conversion_metadata.json"}.issubset(files)
            or not any(
                name.startswith(variant) and name.endswith(".safetensors") and size > 8
                for name, (size, _, _) in files.items()
            )
        ):
            raise ValueError("remote MLX artifact manifest is missing a reviewed variant")
    benchmarks = manifest.get("benchmarks")
    expected = {str(bit) for bit in binding["quant_bits"]} if binding["benchmark_requested"] else set()
    if not isinstance(benchmarks, dict) or set(benchmarks) != expected:
        raise ValueError("remote MLX artifact manifest is missing a reviewed benchmark")
    for benchmark in benchmarks.values():
        _check_benchmark(benchmark)

    return files


def _check_benchmark(value: dict[str, Any]) -> None:
    if not isinstance(value, dict):
        raise ValueError("MLX benchmark did not produce valid metrics")
    for name in ("tokens_per_second", "time_to_first_token_ms", "peak_memory_mb", "num_runs"):
        metric = value.get(name)
        if type(metric) not in {int, float} or not math.isfinite(metric) or metric <= 0:
            raise ValueError("MLX benchmark did not produce valid metrics")


@contextmanager
def _converted_files(
    binding: dict[str, Any], prefix: str, expires: datetime, work_dir: Path,
    convert: Callable[..., list[Any]] | None, benchmark: Callable[..., Any] | None,
) -> Iterator[tuple[dict[str, Any], dict[str, Path]]]:
    if convert is None:
        from mlx_foundry.convert import convert_model as convert
    if benchmark is None and binding["benchmark_requested"]:
        from mlx_foundry.benchmark import run_benchmark as benchmark
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="mlx-foundry-") as directory:
        output = Path(directory)
        conversions = convert(
            model_id=binding["source_model"], revision=binding["source_revision"],
            quants=list(binding["quant_bits"]), backend=binding["backend"], output_dir=output,
        )
        actual_bits = [result.quant_bits for result in conversions]
        if any(type(bit) is not int for bit in actual_bits) or sorted(actual_bits) != binding["quant_bits"]:
            raise RuntimeError("MLX conversion did not produce all reviewed variants")
        files = {}
        benchmarks = {}
        for result in conversions:
            _ensure_active(expires)
            variant = _artifact_files(result, output, binding, prefix)
            if benchmark is not None and binding["benchmark_requested"]:
                if Path(result.output_path, "benchmark_results.json").exists():
                    raise ValueError("MLX output contains unverified benchmark data")
                metrics = benchmark(result.output_path)
                summary = {
                    name: getattr(metrics, name)
                    for name in ("tokens_per_second", "time_to_first_token_ms", "peak_memory_mb", "num_runs")
                }
                _check_benchmark(summary)
                if metrics.quant_bits != result.quant_bits:
                    raise ValueError("MLX benchmark does not match the reviewed variant")
                benchmarks[str(result.quant_bits)] = summary
                variant = _artifact_files(result, output, binding, prefix)
            files.update(variant)
        yield {**binding, "files": [], "benchmarks": benchmarks}, files


def _run_gcs(
    storage: GCS, binding: dict[str, Any], prefix: str, receipt: Path,
    work_dir: Path, expires: datetime, convert: Callable[..., list[Any]] | None,
) -> Path:
    manifest_path = f"{prefix}/manifest.json"
    saved = _read_document(receipt) if receipt.exists() else None
    if saved is not None:
        generation = saved.pop("artifact_generation", "")
    else:
        existing = storage.current(manifest_path, expires)
        generation = existing[0] if existing is not None else ""
        if not generation:
            with _converted_files(binding, prefix, expires, work_dir, convert, None) as (manifest, files):
                for name, path in sorted(files.items()):
                    _ensure_active(expires)
                    size, digest = _file_digest(path)
                    object_path = f"{prefix}/blobs/{digest}"
                    with path.open("rb") as stream:
                        pin = storage.create(object_path, stream, size, expires)
                    if pin is None:
                        existing = storage.current(object_path, expires)
                        if existing is None or existing[1] != size:
                            raise ValueError("existing Cloud Storage artifact conflicts with MLX output")
                        pin = existing[0]
                    storage.verify(object_path, pin, size, digest, expires)
                    manifest["files"].append({"path": name, "size": size, "sha256": digest, "generation": pin})
                _manifest_entries(binding, prefix, manifest)
                data = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
                if len(data) > _MAX_MANIFEST - 256:
                    raise ValueError("MLX artifact manifest exceeds its size limit")
                generation = storage.create(manifest_path, data, len(data), expires)
                if generation is None:
                    existing = storage.current(manifest_path, expires)
                    if existing is None:
                        raise ValueError("Cloud Storage did not confirm the finalized MLX manifest")
                    generation = existing[0]

    manifest = storage.document(manifest_path, generation, expires)
    if saved is not None and saved != manifest:
        raise ValueError("existing MLX receipt conflicts with the published manifest")
    checked = set()
    for size, digest, pin in _manifest_entries(binding, prefix, manifest).values():
        if (size, digest, pin) not in checked:
            storage.verify(f"{prefix}/blobs/{digest}", pin, size, digest, expires)
            checked.add((size, digest, pin))
    _ensure_active(expires)
    value = {**manifest, "artifact_generation": generation}
    if saved is None and not _write_once(receipt, value) and _read_document(receipt) != value:
        raise RuntimeError("existing MLX receipt conflicts with the verified publication")
    return receipt


def run_conversion(
    intent: dict[str, Any],
    receipt_dir: Path,
    work_dir: Path,
    hf: Any,
    *,
    convert: Callable[..., list[Any]] | None = None,
    benchmark: Callable[..., Any] | None = None,
    gcs: GCS | None = None,
) -> Path:
    """Publish the exact reviewed variants and commit a durable receipt."""
    from huggingface_hub import CommitOperationAdd

    binding, expires = _workload(intent)
    _ensure_active(expires)
    key = hashlib.sha256(json.dumps([binding[name] for name in _IDENTITY]).encode()).hexdigest()
    prefix = f"foundry/{key}"
    repo = binding["artifact_repo"]
    manifest_name = f"{prefix}/manifest.json"
    receipt = receipt_dir / f"{key}.json"
    if binding["version"] == 2:
        storage = gcs if gcs is not None else GCS(repo, mounted_token(os.environ["MLX_GCS_TOKEN_FILE"]))
        if (storage.bucket, storage.prefix) != location_parts(repo):
            raise ValueError("Cloud Storage client does not match the worker intent")
        return _run_gcs(storage, binding, prefix, receipt, work_dir, expires, convert)
    if receipt.exists():
        saved = _read_document(receipt)
        commit = saved.pop("artifact_commit", "")
        validate_revision(commit)
        published = _read_document(Path(hf.hf_hub_download(repo, manifest_name, revision=commit)))
        if published != saved:
            raise ValueError("existing MLX receipt conflicts with the published manifest")
        _verify_remote(hf, binding, prefix, saved, commit, expires)
        return receipt

    parent = hf.repo_info(repo).sha
    validate_revision(parent)
    matches = hf.get_paths_info(repo, [manifest_name], revision=parent, expand=True)
    if matches:
        commit = matches[0].last_commit.oid
        validate_revision(commit)
        manifest = _read_document(Path(hf.hf_hub_download(repo, manifest_name, revision=commit)))
    else:
        with _converted_files(binding, prefix, expires, work_dir, convert, benchmark) as (manifest, files):
            operations = []
            for name, path in sorted(files.items()):
                _ensure_active(expires)
                size, digest = _file_digest(path)
                manifest["files"].append({"path": name, "size": size, "sha256": digest})
                operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=path))
            data = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
            if len(data) > _MAX_MANIFEST - 256:
                raise ValueError("MLX artifact manifest exceeds its size limit")
            operations.append(CommitOperationAdd(path_in_repo=manifest_name, path_or_fileobj=data))
            _ensure_active(expires)
            commit = hf.create_commit(
                repo, operations, commit_message=f"Foundry MLX artifacts {key}", parent_commit=parent,
            ).oid
        validate_revision(commit)
        published = _read_document(Path(hf.hf_hub_download(repo, manifest_name, revision=commit)))
        if published != manifest:
            raise ValueError("published MLX manifest does not match the committed artifacts")

    _verify_remote(hf, binding, prefix, manifest, commit, expires)
    _ensure_active(expires)
    value = {**manifest, "artifact_commit": commit}
    if not _write_once(receipt, value) and _read_document(receipt) != value:
        raise RuntimeError("existing MLX receipt conflicts with the verified publication")
    return receipt


def main() -> None:
    from huggingface_hub import HfApi

    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m mlx_foundry.foundry_worker RECEIPT_DIR WORK_DIR")
    try:
        data = sys.stdin.buffer.read(100 * 1024 + 1)
        if len(data) > 100 * 1024:
            raise ValueError
        intent = json.loads(data)
        if not isinstance(intent, dict):
            raise ValueError
        binding, _ = _workload(intent)
        hf = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"]) if binding["version"] == 1 else None
        run_conversion(intent, Path(sys.argv[1]), Path(sys.argv[2]), hf)
    except Exception:
        raise SystemExit("Foundry MLX conversion or verified publication failed") from None


if __name__ == "__main__":
    main()
