"""Google Colab compute-unit governed batch conversion runner for MLX Foundry."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlx_foundry.config import DEFAULT_QUANTS
from mlx_foundry.utils import now_iso

_log = logging.getLogger(__name__)

VALID_COLAB_ACCELERATORS: tuple[str, ...] = ("cpu", "T4", "L4", "G4", "A100")
_ACCELERATOR_CANONICAL: dict[str, str] = {
    "cpu": "cpu",
    "t4": "T4",
    "l4": "L4",
    "g4": "G4",
    "a100": "A100",
}
VALID_COLAB_BACKENDS: tuple[str, ...] = ("auto", "mlx_lm", "mlx_vlm", "mflux", "litert")

_COLAB_USAGE_BALANCE_RE = re.compile(
    r"(?:Current\s+balance|Balance)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:compute\s+units?|ccu)?",
    re.IGNORECASE,
)
_COLAB_USAGE_RATE_RE = re.compile(
    r"Usage\s+rate\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:/hr|/h|per\s+hour)?",
    re.IGNORECASE,
)
_COLAB_USAGE_ASSIGNMENTS_RE = re.compile(
    r"Active\s+assignments\s*:\s*(\d+)",
    re.IGNORECASE,
)
_COLAB_USAGE_GPUS_RE = re.compile(r"Eligible\s+GPUs\s*:\s*(.+)", re.IGNORECASE)
_COLAB_USAGE_TPUS_RE = re.compile(r"Eligible\s+TPUs\s*:\s*(.+)", re.IGNORECASE)

_BALANCE_JSON_KEYS = (
    "currentBalance",
    "balance",
    "remainingCcu",
    "ccuBalance",
    "computeUnits",
    "remaining_ccu",
    "current_balance",
)
_RATE_JSON_KEYS = (
    "consumptionRateHourly",
    "rateHourly",
    "rate_hourly",
    "usageRate",
    "usage_rate",
    "hourlyRate",
    "hourly_rate",
)
_ASSIGNMENTS_JSON_KEYS = (
    "assignmentsCount",
    "activeAssignments",
    "active_assignments",
    "assignments_count",
    "assignments",
)
_GPUS_JSON_KEYS = ("eligibleGpus", "eligible_gpus")
_TPUS_JSON_KEYS = ("eligibleTpus", "eligible_tpus")

try:
    from wardstone.colab_guard import (
        AcceleratorSpec,
        AccountProfile,
        AccountRegistry,
        ColabReserveFloorExceeded,
        ColabUsageLedger,
        ColabUsageSnapshot,
        SpilloverApprovalRequired,
        build_colab_base_args,
        parse_colab_usage,
    )

    _HAS_WARDSTONE_COLAB = True
except ImportError:  # pragma: no cover - optional hardware governance extension
    _HAS_WARDSTONE_COLAB = False

    class ColabReserveFloorExceeded(RuntimeError):
        """Raised when Colab compute-unit balance is at or below the reserve floor."""

    class SpilloverApprovalRequired(RuntimeError):
        """Raised when an accelerator or budget spillover requires explicit approval."""

    @dataclass(frozen=True)
    class AcceleratorSpec:  # type: ignore[no-redef]
        """Validated hardware accelerator specification with Colab CLI flag mapping."""

        kind: str
        backend: str
        model: str
        count: int = 1
        memory_gib: int = 16
        high_mem_host: bool = False
        fallback_models: tuple[str, ...] = ()

        def to_colab_cli_flags(self) -> list[str]:
            if self.kind == "gpu":
                flags = ["--gpu", self.model]
            elif self.kind == "cpu":
                flags = []
            else:
                raise ValueError(f"Unsupported Colab accelerator kind: {self.kind!r}")
            if self.high_mem_host:
                flags.append("--high-mem")
            return flags

    @dataclass(frozen=True)
    class AccountProfile:  # type: ignore[no-redef]
        """Isolated account profile for Colab CLI execution."""

        profile_id: str
        provider: str
        auth_mode: str = "adc"
        adc_path: str | None = None
        quota_project: str | None = None
        colab_sessions_file: str | None = None
        credential_ref: str | None = None
        cu_reserve_floor: float = 20.0
        allowed_scopes: tuple[str, ...] = ("mirror", "dev", "research")

    class AccountRegistry:  # type: ignore[no-redef]
        """Pure-stdlib fallback account registry."""

        DEFAULT_ACCOUNTS_FILE = "~/.config/foundry/accounts.json"

        def __init__(
            self,
            profiles: dict[str, AccountProfile] | None = None,
            default_mirror_account: str | None = None,
        ) -> None:
            self._profiles = dict(profiles or {})
            self.default_mirror_account = default_mirror_account

        @classmethod
        def from_file(cls, path: str | Path | None = None) -> AccountRegistry:
            raw_path = (
                str(path)
                if path is not None
                else (os.environ.get("FOUNDRY_ACCOUNTS_FILE") or cls.DEFAULT_ACCOUNTS_FILE)
            )
            resolved = Path(os.path.expanduser(raw_path))
            if not resolved.is_file():
                raise FileNotFoundError(f"Accounts registry file not found: {resolved}")
            data = json.loads(resolved.read_text(encoding="utf-8"))
            default_mirror = data.get("default_mirror_account")
            raw_accounts = data.get("accounts") if "accounts" in data else data.get("profiles", {})
            valid_fields = {
                "profile_id",
                "provider",
                "auth_mode",
                "adc_path",
                "quota_project",
                "colab_sessions_file",
                "credential_ref",
                "cu_reserve_floor",
                "allowed_scopes",
            }
            parsed: dict[str, AccountProfile] = {}
            if isinstance(raw_accounts, dict):
                for key, item in raw_accounts.items():
                    filtered = {k: v for k, v in item.items() if k in valid_fields}
                    filtered.setdefault("profile_id", str(key))
                    filtered.setdefault("provider", "colab")
                    if "allowed_scopes" in filtered and isinstance(filtered["allowed_scopes"], list):
                        filtered["allowed_scopes"] = tuple(filtered["allowed_scopes"])
                    prof = AccountProfile(**filtered)
                    parsed[prof.profile_id] = prof
            elif isinstance(raw_accounts, list):
                for item in raw_accounts:
                    filtered = {k: v for k, v in item.items() if k in valid_fields}
                    filtered.setdefault("provider", "colab")
                    if "allowed_scopes" in filtered and isinstance(filtered["allowed_scopes"], list):
                        filtered["allowed_scopes"] = tuple(filtered["allowed_scopes"])
                    prof = AccountProfile(**filtered)
                    parsed[prof.profile_id] = prof
            return cls(profiles=parsed, default_mirror_account=default_mirror)

        def get(self, profile_id: str | None = None, *, required_scope: str | None = None) -> AccountProfile:
            target = self.default_mirror_account if profile_id is None else profile_id
            if not target or target not in self._profiles:
                raise KeyError(f"Unknown account profile: {target!r}")
            prof = self._profiles[target]
            if required_scope is not None and required_scope not in prof.allowed_scopes:
                raise ValueError(
                    f"Account profile {prof.profile_id!r} does not allow scope {required_scope!r}"
                )
            return prof

        @staticmethod
        def resolve_env(
            profile: AccountProfile,
            base_env: dict[str, str] | None = None,
        ) -> dict[str, str]:
            env = dict(os.environ if base_env is None else base_env)
            if profile.adc_path:
                env["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.expanduser(profile.adc_path)
            return env

    def build_colab_base_args(  # type: ignore[no-redef]
        profile: AccountProfile | None = None,
        colab_binary: str = "colab",
    ) -> list[str]:
        auth_mode = profile.auth_mode if profile is not None else "adc"
        args = [colab_binary, "--auth", auth_mode]
        if profile is not None and profile.colab_sessions_file:
            args.extend(["--config", os.path.expanduser(profile.colab_sessions_file)])
        return args

    @dataclass(frozen=True)
    class ColabUsageSnapshot:  # type: ignore[no-redef]
        """Parsed Colab compute-unit balance and accelerator eligibility snapshot."""

        balance: float
        rate_hourly: float = 0.0
        active_assignments: int = 0
        eligible_gpus: tuple[str, ...] = ()
        eligible_tpus: tuple[str, ...] = ()

    def _first_numeric(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
        for key in keys:
            val = data.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        return None

    def _extract_str_tuple(data: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, ...]:
        for key in keys:
            val = data.get(key)
            if isinstance(val, (list, tuple)):
                return tuple(str(item).strip() for item in val if str(item).strip())
        return ()

    def _parse_text_list(raw: str) -> tuple[str, ...]:
        cleaned = raw.strip().strip("[]")
        if not cleaned or cleaned.lower() in {"none", "n/a", "null", "-"}:
            return ()
        items = []
        for part in cleaned.split(","):
            token = part.strip().strip("'\"")
            if token and token.lower() not in {"none", "n/a", "null"}:
                items.append(token)
        return tuple(items)

    def parse_colab_usage(text: str) -> ColabUsageSnapshot:  # type: ignore[no-redef]
        """Parse `colab usage` JSON or plain-text output."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty Colab usage output")

        cleaned = text.strip()
        if cleaned.startswith(")]}'"):
            cleaned = cleaned[4:].lstrip()
            if cleaned.startswith(","):
                cleaned = cleaned[1:].lstrip()

        if cleaned.startswith("{"):
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise ValueError("Colab usage JSON root must be an object")
            balance = _first_numeric(parsed, _BALANCE_JSON_KEYS)
            if balance is None:
                raise ValueError("Colab usage JSON is missing a compute-unit balance field")
            rate = _first_numeric(parsed, _RATE_JSON_KEYS)
            assignments = 0
            for key in _ASSIGNMENTS_JSON_KEYS:
                val = parsed.get(key)
                if isinstance(val, list):
                    assignments = len(val)
                    break
                if isinstance(val, int) and not isinstance(val, bool):
                    assignments = val
                    break
            return ColabUsageSnapshot(
                balance=balance,
                rate_hourly=rate if rate is not None else 0.0,
                active_assignments=assignments,
                eligible_gpus=_extract_str_tuple(parsed, _GPUS_JSON_KEYS),
                eligible_tpus=_extract_str_tuple(parsed, _TPUS_JSON_KEYS),
            )

        bal_match = _COLAB_USAGE_BALANCE_RE.search(cleaned)
        if not bal_match:
            raise ValueError("Unable to parse Colab usage output as JSON or plain text")

        balance = float(bal_match.group(1))
        rate_match = _COLAB_USAGE_RATE_RE.search(cleaned)
        assign_match = _COLAB_USAGE_ASSIGNMENTS_RE.search(cleaned)
        gpus_match = _COLAB_USAGE_GPUS_RE.search(cleaned)
        tpus_match = _COLAB_USAGE_TPUS_RE.search(cleaned)

        return ColabUsageSnapshot(
            balance=balance,
            rate_hourly=float(rate_match.group(1)) if rate_match else 0.0,
            active_assignments=int(assign_match.group(1)) if assign_match else 0,
            eligible_gpus=_parse_text_list(gpus_match.group(1)) if gpus_match else (),
            eligible_tpus=_parse_text_list(tpus_match.group(1)) if tpus_match else (),
        )

    class ColabUsageLedger:  # type: ignore[no-redef]
        """Pure-stdlib fallback preflight compute-unit floor checker."""

        def __init__(
            self,
            runner: Callable[[list[str], dict[str, str] | None], str] | None = None,
            log_path: str | Path | None = None,
        ) -> None:
            self._runner = runner if runner is not None else self._default_runner
            self.log_path = Path(os.path.expanduser(str(log_path))) if log_path is not None else None

        @staticmethod
        def _default_runner(args: list[str], env: dict[str, str] | None) -> str:
            completed = subprocess.run(
                args,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            return completed.stdout

        def fetch_usage(
            self,
            profile: AccountProfile | None = None,
            colab_binary: str = "colab",
        ) -> ColabUsageSnapshot:
            args = build_colab_base_args(profile, colab_binary=colab_binary) + ["usage"]
            env = AccountRegistry.resolve_env(profile) if profile is not None else dict(os.environ)
            raw = self._runner(args, env)
            return parse_colab_usage(raw)

        def check_preflight(
            self,
            profile: AccountProfile | None = None,
            *,
            reserve_floor: float | None = None,
            requested_accelerator: AcceleratorSpec | None = None,
            allow_usd_spillover: bool = False,
            colab_binary: str = "colab",
        ) -> ColabUsageSnapshot:
            floor = (
                float(reserve_floor)
                if reserve_floor is not None
                else (float(profile.cu_reserve_floor) if profile is not None else 20.0)
            )
            snapshot = self.fetch_usage(profile=profile, colab_binary=colab_binary)
            if snapshot.balance <= floor:
                msg = (
                    f"Colab compute-unit balance {snapshot.balance:.2f} is at or below "
                    f"reserve floor {floor:.2f}"
                )
                if not allow_usd_spillover:
                    raise ColabReserveFloorExceeded(msg)
                _log.warning("%s (bypassed with allow_usd_spillover=True)", msg)

            if requested_accelerator is not None and requested_accelerator.kind == "gpu":
                if snapshot.eligible_gpus:
                    eligible = {g.strip().upper() for g in snapshot.eligible_gpus}
                    if requested_accelerator.model.strip().upper() not in eligible:
                        msg = (
                            f"Requested GPU {requested_accelerator.model!r} is not in "
                            f"eligible GPUs {snapshot.eligible_gpus}"
                        )
                        if not allow_usd_spillover:
                            raise SpilloverApprovalRequired(msg)
                        _log.warning("USD spillover approved: %s", msg)
            return snapshot


RunnerCallable = Callable[[list[str], dict[str, str] | None], str]


@dataclass
class ColabBatchConfig:
    """Configuration for executing model conversions on Google Colab."""

    models: list[str]
    quants: list[int] = field(default_factory=lambda: list(DEFAULT_QUANTS))
    accelerator: str = "L4"
    high_mem: bool = False
    backend: str = "auto"
    account_profile: str | None = None
    colab_binary: str = "colab"
    colab_auth_mode: str = "adc"
    colab_config_path: str | None = None
    adc_path: str | None = None
    cu_reserve_floor: float = 20.0
    allow_usd_spillover: bool = False
    benchmark: bool = False
    author: str | None = None
    telemetry_path: Path | None = None

    def __post_init__(self) -> None:
        acc_key = str(self.accelerator).strip().lower()
        if acc_key not in _ACCELERATOR_CANONICAL:
            raise ValueError(
                f"Invalid accelerator {self.accelerator!r}; valid options: {VALID_COLAB_ACCELERATORS}"
            )
        self.accelerator = _ACCELERATOR_CANONICAL[acc_key]

        backend_key = str(self.backend).strip().lower()
        if backend_key not in VALID_COLAB_BACKENDS:
            raise ValueError(
                f"Invalid backend {self.backend!r}; valid options: {VALID_COLAB_BACKENDS}"
            )
        self.backend = backend_key

        if isinstance(self.cu_reserve_floor, bool) or float(self.cu_reserve_floor) < 0.0:
            raise ValueError("cu_reserve_floor must be >= 0.0")
        self.cu_reserve_floor = float(self.cu_reserve_floor)

        self.models = [str(m).strip() for m in self.models if str(m).strip()]
        self.quants = [int(q) for q in self.quants]
        if not self.quants:
            raise ValueError("quants must contain at least one quantization bit width")

        if self.telemetry_path is not None and not isinstance(self.telemetry_path, Path):
            self.telemetry_path = Path(self.telemetry_path)


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Split a model spec such as 'org/model@rev' into (model_id, revision)."""
    if "@" in spec:
        model_id, revision = spec.split("@", 1)
        return model_id.strip(), revision.strip() or None
    return spec.strip(), None


class ColabBatchRunner:
    """Executes MLX/LiteRT batch conversions inside an ephemeral Colab runtime."""

    def __init__(self, runner: RunnerCallable | None = None) -> None:
        self._runner = runner

    @staticmethod
    def _default_runner(args: list[str], env: dict[str, str] | None) -> str:
        completed = subprocess.run(
            args,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout

    @staticmethod
    def _resolve_profile(config: ColabBatchConfig) -> AccountProfile:
        """Resolve an isolated AccountProfile from registry (if present) and config overrides."""
        reg_profile: AccountProfile | None = None
        if config.account_profile:
            accounts_env = os.environ.get("FOUNDRY_ACCOUNTS_FILE")
            default_accounts = Path(os.path.expanduser("~/.config/foundry/accounts.json"))
            if accounts_env:
                registry = AccountRegistry.from_file(accounts_env)
                reg_profile = registry.get(config.account_profile)
            elif default_accounts.is_file():
                try:
                    registry = AccountRegistry.from_file(default_accounts)
                    reg_profile = registry.get(config.account_profile)
                except KeyError:
                    _log.debug(
                        "Account profile %r not found in default accounts registry; using inline config.",
                        config.account_profile,
                    )

        effective_adc = config.adc_path or (reg_profile.adc_path if reg_profile else None)
        effective_cfg = config.colab_config_path or (
            reg_profile.colab_sessions_file if reg_profile else None
        )
        effective_auth = (
            config.colab_auth_mode
            if config.colab_auth_mode
            else (reg_profile.auth_mode if reg_profile else "adc")
        )
        return AccountProfile(
            profile_id=config.account_profile or "inline",
            provider="colab",
            auth_mode=effective_auth,
            adc_path=effective_adc,
            colab_sessions_file=effective_cfg,
            cu_reserve_floor=config.cu_reserve_floor,
        )

    @classmethod
    def resolve_env(
        cls,
        config: ColabBatchConfig,
        base_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Return a copied environment dict with isolated GOOGLE_APPLICATION_CREDENTIALS."""
        profile = cls._resolve_profile(config)
        return AccountRegistry.resolve_env(profile, base_env=base_env)

    @staticmethod
    def _build_accelerator_spec(config: ColabBatchConfig) -> AcceleratorSpec:
        if config.accelerator == "cpu":
            return AcceleratorSpec(
                kind="cpu",
                backend="cpu",
                model="cpu",
                high_mem_host=config.high_mem,
            )
        return AcceleratorSpec(
            kind="gpu",
            backend="cuda",
            model=config.accelerator,
            high_mem_host=config.high_mem,
        )

    @staticmethod
    def _resolve_remote_packages(config: ColabBatchConfig) -> list[str]:
        """Return pip package requirements for the target Colab accelerator and backend."""
        mlx_pkg = "mlx[cpu]" if config.accelerator == "cpu" else "mlx[cuda13]"
        packages = [mlx_pkg, "mlx-lm", "huggingface-hub"]
        if config.backend == "litert":
            packages.append("ai-edge-torch")
        elif config.backend == "mlx_vlm":
            packages.append("mlx-vlm")
        elif config.backend == "mflux":
            packages.append("mflux")
        return packages

    @staticmethod
    def build_remote_script(config: ColabBatchConfig) -> str:
        """Build a self-contained Python conversion script to execute on Colab."""
        packages = ColabBatchRunner._resolve_remote_packages(config)

        models_literal = json.dumps(list(config.models))
        quants_literal = json.dumps(list(config.quants))
        backend_literal = json.dumps(config.backend)
        accelerator_literal = json.dumps(config.accelerator)
        benchmark_literal = repr(bool(config.benchmark))
        author_literal = json.dumps(config.author)
        packages_literal = json.dumps(packages)

        return f'''#!/usr/bin/env python3
"""Self-contained Colab conversion runner generated by mlx-foundry."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = {packages_literal}
MODELS = {models_literal}
QUANTS = {quants_literal}
BACKEND = {backend_literal}
ACCELERATOR = {accelerator_literal}
RUN_BENCHMARK = {benchmark_literal}
AUTHOR = {author_literal}


def ensure_dependencies() -> None:
    """Install required conversion packages in the remote Colab runtime."""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PACKAGES])


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse pinned 'org/model@revision' specifications."""
    if "@" in spec:
        model_id, revision = spec.split("@", 1)
        return model_id.strip(), revision.strip() or None
    return spec.strip(), None


def purge_hf_cache() -> None:
    """Purge ~/.cache/huggingface/hub/models--* between models/quants."""
    hub_env = os.environ.get("HF_HUB_CACHE")
    if hub_env:
        hub_dir = Path(hub_env)
    else:
        hf_home = os.environ.get("HF_HOME")
        hub_dir = Path(hf_home) / "hub" if hf_home else Path.home() / ".cache" / "huggingface" / "hub"
    if hub_dir.is_dir():
        for entry in hub_dir.glob("models--*"):
            shutil.rmtree(entry, ignore_errors=True)


def forward_hf_token() -> str | None:
    """Read HF_TOKEN from environment without hardcoding credentials."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    return token


def convert_one(source_path: str, model_id: str, quant: int, out_dir: Path) -> None:
    """Run backend-specific conversion for a single model and quantization width."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if BACKEND == "litert":
        quant_label = f"int{{quant}}" if quant in (4, 8) else "fp16"
        model_name = model_id.split("/")[-1]
        out_file = out_dir / f"{{model_name}}.litertlm"
        cmd = [
            sys.executable,
            "-m",
            "ai_edge_torch.generative.tools.converter",
            f"--model={{source_path}}",
            f"--quant={{quant_label}}",
            f"--output_file={{out_file}}",
        ]
    elif BACKEND == "mlx_vlm":
        cmd = [
            sys.executable,
            "-m",
            "mlx_vlm.convert",
            "--hf-path",
            source_path,
            "--mlx-path",
            str(out_dir),
        ]
        if quant < 16:
            cmd.extend(["-q", "--q-bits", str(quant)])
    elif BACKEND == "mflux":
        cmd = [
            "mflux-save",
            "--model",
            source_path,
            "--path",
            str(out_dir),
            "--quantize",
            str(quant),
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            source_path,
            "--mlx-path",
            str(out_dir),
        ]
        if quant < 16:
            cmd.extend(["-q", "--q-bits", str(quant)])
    subprocess.check_call(cmd)


def main() -> None:
    hf_token = forward_hf_token()
    ensure_dependencies()
    from huggingface_hub import snapshot_download

    output_root = Path("./output")
    output_root.mkdir(parents=True, exist_ok=True)

    for spec in MODELS:
        model_id, revision = parse_model_spec(spec)
        model_name = model_id.split("/")[-1]
        try:
            for quant in QUANTS:
                try:
                    source_path = snapshot_download(
                        repo_id=model_id,
                        revision=revision,
                        token=hf_token,
                    )
                    out_dir = output_root / f"{{model_name}}-mlx-{{quant}}bit"
                    convert_one(source_path, model_id, quant, out_dir)
                finally:
                    purge_hf_cache()
        finally:
            purge_hf_cache()


if __name__ == "__main__":
    main()
'''

    def _append_telemetry(self, telemetry_path: Path, row: dict[str, Any]) -> None:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(telemetry_path, flags, 0o600)
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def run(
        self,
        config: ColabBatchConfig,
        runner: RunnerCallable | None = None,
    ) -> dict[str, Any]:
        """Allocate a Colab session, run remote conversions, stop session, and record telemetry."""
        if not config.models:
            raise ValueError("ColabBatchConfig.models must contain at least one model spec")

        exec_runner = runner or self._runner or self._default_runner
        profile = self._resolve_profile(config)
        env = AccountRegistry.resolve_env(profile)
        base_args = build_colab_base_args(profile, colab_binary=config.colab_binary)
        acc_spec = self._build_accelerator_spec(config)

        # 1. Pre-flight CU reserve floor & eligibility check
        ledger = ColabUsageLedger(runner=exec_runner)
        pre_snapshot = ledger.check_preflight(
            profile=profile,
            reserve_floor=config.cu_reserve_floor,
            requested_accelerator=acc_spec,
            allow_usd_spillover=config.allow_usd_spillover,
            colab_binary=config.colab_binary,
        )

        # 2. Allocate ephemeral Colab session
        session_name = f"mlx-foundry-{uuid.uuid4().hex[:8]}"
        new_args = [*base_args, "new", "-s", session_name, *acc_spec.to_colab_cli_flags()]
        exec_runner(new_args, env)

        script_text = self.build_remote_script(config)
        tmp_path: Path | None = None
        t0 = time.monotonic()
        exec_output = ""
        exec_error: BaseException | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                prefix="mlx_foundry_colab_",
                delete=False,
                encoding="utf-8",
            ) as tmp_file:
                tmp_file.write(script_text)
                tmp_path = Path(tmp_file.name)

            exec_args = [
                *base_args,
                "exec",
                "-s",
                session_name,
                "--file",
                str(tmp_path),
                "--timeout",
                "0",
            ]
            hf_token = env.get("HF_TOKEN")
            if hf_token:
                exec_args.extend(["--env", f"HF_TOKEN={hf_token}"])
            exec_output = exec_runner(exec_args, env)
        except BaseException as exc:
            exec_error = exc
            raise
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            stop_args = [*base_args, "stop", "-s", session_name]
            try:
                exec_runner(stop_args, env)
            except Exception as stop_exc:  # noqa: BLE001
                if exec_error is None:
                    raise stop_exc
                _log.warning("Failed to stop Colab session %s after error: %s", session_name, stop_exc)

        duration_seconds = round(time.monotonic() - t0, 3)

        # 3. Post-run usage measurement
        post_snapshot = ledger.fetch_usage(profile=profile, colab_binary=config.colab_binary)
        cu_delta = round(pre_snapshot.balance - post_snapshot.balance, 6)

        result: dict[str, Any] = {
            "provider": "colab",
            "session": session_name,
            "accelerator": config.accelerator,
            "high_mem": config.high_mem,
            "backend": config.backend,
            "models": list(config.models),
            "quants": list(config.quants),
            "benchmark": config.benchmark,
            "duration_seconds": duration_seconds,
            "cu_before": pre_snapshot.balance,
            "cu_after": post_snapshot.balance,
            "cu_delta": cu_delta,
            "account_profile": config.account_profile,
            "output": exec_output,
            "telemetry_path": str(config.telemetry_path) if config.telemetry_path else None,
        }

        if config.telemetry_path is not None:
            telemetry_row = {
                "timestamp": now_iso(),
                "provider": "colab",
                "accelerator": config.accelerator,
                "high_mem": config.high_mem,
                "backend": config.backend,
                "models": list(config.models),
                "quants": list(config.quants),
                "benchmark": config.benchmark,
                "duration_seconds": duration_seconds,
                "cu_before": pre_snapshot.balance,
                "cu_after": post_snapshot.balance,
                "cu_delta": cu_delta,
                "account_profile": config.account_profile,
                "session": session_name,
            }
            self._append_telemetry(config.telemetry_path, telemetry_row)

        return result


def _notebook_cell(cell_type: str, cell_id: str, source: str) -> dict[str, Any]:
    """Construct a valid nbformat-4 cell dictionary."""
    cell: dict[str, Any] = {
        "cell_type": cell_type,
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def export_notebook(config: ColabBatchConfig, output_path: Path) -> Path:
    """Export an nbformat-4 Google Colab .ipynb notebook for the batch conversion config."""
    if not config.models:
        raise ValueError("ColabBatchConfig.models must contain at least one model spec")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packages = ColabBatchRunner._resolve_remote_packages(config)
    models_md = "\n".join(f"  - `{m}`" for m in config.models)
    quants_md = ", ".join(str(q) for q in config.quants)
    author_line = f"\n- **Author:** `{config.author}`" if config.author else ""

    title_markdown = (
        "# MLX Foundry Colab Batch Conversion\n\n"
        f"- **Models:**\n{models_md}\n"
        f"- **Quantization (bits):** `{quants_md}`\n"
        f"- **Recommended Accelerator:** `{config.accelerator}` (high-mem: `{config.high_mem}`)\n"
        f"- **Backend:** `{config.backend}`"
        f"{author_line}\n"
    )

    install_code = f"%pip install -q {' '.join(packages)}\n"

    auth_code = (
        "import os\n\n"
        '_hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")\n'
        "if not _hf_token:\n"
        "    try:\n"
        "        from google.colab import userdata\n\n"
        '        _hf_token = userdata.get("HF_TOKEN")\n'
        "    except Exception:\n"
        "        _hf_token = None\n\n"
        "if _hf_token:\n"
        '    os.environ["HF_TOKEN"] = _hf_token\n'
        '    os.environ["HUGGING_FACE_HUB_TOKEN"] = _hf_token\n'
        '    print("[OK] HF_TOKEN loaded.")\n'
        "else:\n"
        '    print("[WARN] HF_TOKEN not found in Colab userdata or environment.")\n'
    )

    convert_code = ColabBatchRunner.build_remote_script(config)

    colab_meta: dict[str, Any] = {"provenance": []}
    if config.accelerator != "cpu":
        colab_meta["gpuType"] = config.accelerator

    metadata: dict[str, Any] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
        "colab": colab_meta,
    }
    if config.accelerator != "cpu":
        metadata["accelerator"] = "GPU"

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": metadata,
        "cells": [
            _notebook_cell("markdown", "metadata", title_markdown),
            _notebook_cell("code", "install", install_code),
            _notebook_cell("code", "auth", auth_code),
            _notebook_cell("code", "convert", convert_code),
        ],
    }

    out_path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    return out_path
