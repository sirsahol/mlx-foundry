"""Journaled MLX batch submission to the Foundry lifecycle API."""

from collections.abc import Callable, Mapping
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_SCOPE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_BEARER = re.compile(r"[A-Za-z0-9._~+/-]+=*")
_TIME = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,9}))?(Z|[+-][0-9]{2}:[0-9]{2})")
_PHASES = {"uncertain", "provisioned", "stopping", "stopped", "resuming", "cleaning", "clean"}
_ID_FIELDS = ("operation_id", "lease_id", "profile_id")
_LAUNCH_FIELDS = {*_ID_FIELDS, "placement_index", "run_seconds", "cleanup_seconds"}
_RESPONSE_FIELDS = {*_ID_FIELDS, "phase", "generation", "expires_at"}
_MAX_RESPONSE = 16 * 1024


class FoundryError(RuntimeError):
    """A sanitized lifecycle failure without credentials or response bodies."""

    def __init__(self, message: str, status: int | None = None, *, ambiguous: bool = False):
        super().__init__(message)
        self.status = status
        self.ambiguous = ambiguous


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _check_launch(launch: Mapping[str, Any]) -> None:
    if (
        set(launch) != _LAUNCH_FIELDS
        or any(
            not isinstance(launch[key], str) or _ID.fullmatch(launch[key]) is None
            for key in _ID_FIELDS
        )
        or any(
            type(launch[key]) is not int or not minimum <= launch[key] < 2**63
            for key, minimum in (("placement_index", 0), ("run_seconds", 1), ("cleanup_seconds", 1))
        )
    ):
        raise ValueError("invalid Foundry launch request")


def _expiry(value: str) -> datetime:
    match = _TIME.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError("invalid lease expiry")
    seconds, fraction, offset = match.groups()
    fraction = (fraction or "").ljust(6, "0")[:6]
    return datetime.fromisoformat(f"{seconds}.{fraction}{'+00:00' if offset == 'Z' else offset}")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("rb") as source:
        data = source.read(_MAX_RESPONSE + 1)
    if len(data) > _MAX_RESPONSE:
        raise ValueError("Foundry job state exceeds the maximum size")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("invalid Foundry job state")
    return result


def _write_once(path: Path, value: dict[str, Any]) -> bool:
    """Durably create a record without replacing a concurrent writer's record."""
    data = json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
            try:
                os.link(pending, path)
            except FileExistsError:
                return False
            parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            pending.unlink(missing_ok=True)
    return True


class FoundryClient:
    """Submit reviewed MLX conversion profiles and recover using stable job IDs."""

    def __init__(
        self,
        origin: str,
        project: str,
        environment: str,
        credential: Callable[[], str],
        *,
        timeout: float = 60,
        open_request: Callable[..., Any] | None = None,
    ):
        try:
            address = urlsplit(origin)
            valid_origin = (
                address.scheme == "https"
                and address.hostname
                and "@" not in address.netloc
                and address.path in {"", "/"}
                and not any(char in origin for char in "?#\\")
                and not any(char.isspace() or ord(char) < 32 for char in origin)
                and (address.port is None or address.port > 0)
            )
        except ValueError:
            valid_origin = False
        if not valid_origin:
            raise ValueError("Foundry requires a fixed HTTPS origin")
        if not _SCOPE.fullmatch(project) or not _SCOPE.fullmatch(environment):
            raise ValueError("invalid Foundry project or environment")
        if not 0 < timeout <= 60:
            raise ValueError("Foundry timeout must be between 0 and 60 seconds")
        self._endpoint = (
            f"https://{address.netloc}/api/foundry/control/projects/{project}/{environment}/operations"
        )
        self._credential = credential
        self._timeout = timeout
        self._open = open_request or build_opener(_NoRedirect()).open

    def submit(self, journal: Path, launch: Mapping[str, Any]) -> dict[str, Any]:
        original = dict(launch)
        _check_launch(original)
        entry = {"version": 1, "endpoint": self._endpoint, "launch": original}
        if not _write_once(journal, entry):
            saved = self._load(journal)
            if saved != original:
                raise ValueError("Foundry retries require the original launch request")
            try:
                return self._send(saved, post=False)
            except FoundryError as error:
                if error.status != 404:
                    raise

        try:
            return self._send(original, post=True)
        except FoundryError as error:
            if not error.ambiguous:
                raise
            try:
                return self._send(original, post=False)
            except FoundryError:
                raise error from None

    def status(self, journal: Path) -> dict[str, Any]:
        return self._send(self._load(journal), post=False)

    def _load(self, journal: Path) -> dict[str, Any]:
        saved = _read_json(journal)
        if saved.get("version") != 1 or saved.get("endpoint") != self._endpoint:
            raise ValueError("Foundry job state does not match the requested scope")
        launch = saved.get("launch")
        if not isinstance(launch, dict):
            raise ValueError("invalid Foundry job state")
        _check_launch(launch)
        return launch

    def _send(self, launch: Mapping[str, Any], *, post: bool) -> dict[str, Any]:
        try:
            token = self._credential()
        except Exception:
            raise FoundryError("Foundry service credential is unavailable") from None
        if not isinstance(token, str) or len(token) > 8192 or not _BEARER.fullmatch(token):
            raise FoundryError("Foundry service credential is unavailable")
        url = self._endpoint if post else self._endpoint + "/" + quote(launch["operation_id"], safe="")
        headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
        payload = None
        if post:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(dict(launch)).encode()
        request = Request(url, data=payload, headers=headers)
        try:
            with self._open(request, timeout=self._timeout) as response:
                if response.status != (202 if post else 200):
                    raise _http_failure(response.status, response.headers)
                if response.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                    raise FoundryError("invalid Foundry response", ambiguous=True)
                body = response.read(_MAX_RESPONSE + 1)
        except HTTPError as error:
            error.close()
            raise _http_failure(error.code, error.headers) from None
        except OSError:
            raise FoundryError("Foundry lifecycle request could not complete", ambiguous=True) from None

        try:
            if len(body) > _MAX_RESPONSE:
                raise ValueError
            status = json.loads(body)
            if not isinstance(status, dict) or set(status) != _RESPONSE_FIELDS:
                raise ValueError
            _expiry(status["expires_at"])
            if (
                not isinstance(status["phase"], str)
                or status["phase"] not in _PHASES
                or type(status["generation"]) is not int
                or not 0 < status["generation"] < 2**64
            ):
                raise ValueError
        except (ValueError, RecursionError):
            raise FoundryError("invalid Foundry response", ambiguous=True) from None
        if any(status[key] != launch[key] for key in _ID_FIELDS):
            raise FoundryError("Foundry response identity mismatch", ambiguous=True)
        return status


def _http_failure(status: int, headers: Any) -> FoundryError:
    request_id = headers.get("X-Request-ID", "") if headers else ""
    detail = f" (request {request_id})" if re.fullmatch(r"[0-9a-f]{32}", request_id) else ""
    return FoundryError(
        f"Foundry lifecycle returned HTTP {status}{detail}",
        status,
        ambiguous=status in {409, 503} or 200 <= status < 300,
    )
