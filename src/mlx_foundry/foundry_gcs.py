"""Private create-only storage for Foundry MLX artifacts."""

from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
from http.client import RemoteDisconnected
import json
import os
from pathlib import Path
import re
import stat
from time import sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener

from mlx_foundry.foundry_control import _BEARER, _NoRedirect

_ORIGIN = "https://storage.googleapis.com"
_BUCKET = re.compile(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")
PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_GENERATION = re.compile(r"[1-9][0-9]{0,19}")
_MAX_DOCUMENT = 512 * 1024
_MAX_OBJECT = 5 << 40


def location_parts(location: str) -> tuple[str, str]:
    value = location.removeprefix("gs://")
    bucket, separator, prefix = value.partition("/")
    if (
        value == location or not separator or not _BUCKET.fullmatch(bucket)
        or len(prefix) > 256 or any(not PATH_PART.fullmatch(part) for part in prefix.split("/"))
    ):
        raise ValueError("Cloud Storage destination requires a bucket and bounded object prefix")
    return bucket, prefix


def valid_generation(value: Any) -> bool:
    return isinstance(value, str) and bool(_GENERATION.fullmatch(value)) and int(value) < 2**64


def mounted_token(path: str) -> str:
    file = Path(path)
    if not file.is_absolute():
        raise ValueError("Cloud Storage credential path must be absolute")
    descriptor = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
            raise ValueError("Cloud Storage credential requires an owner-only regular file")
        data = stream.read(8193)
    token = data.decode("ascii").removesuffix("\n").removesuffix("\r")
    if len(data) > 8192 or not _BEARER.fullmatch(token):
        raise ValueError("invalid mounted Cloud Storage credential")
    return token


class GCS:
    def __init__(self, location: str, token: str, opener: Callable[..., Any] | None = None):
        self.bucket, self.prefix = location_parts(location)
        if not _BEARER.fullmatch(token):
            raise ValueError("invalid Cloud Storage access token")
        self.token = token
        self.open = opener or build_opener(_NoRedirect()).open

    def _call(self, endpoint: str, expires: datetime, *, data=None, size=None):
        headers = {"Authorization": f"Bearer {self.token}", "Accept-Encoding": "identity"}
        if data is not None:
            headers.update({"Content-Type": "application/octet-stream", "Content-Length": str(size)})
        request = Request(f"{_ORIGIN}{endpoint}", data=data, headers=headers)
        # Upload responses can be ambiguous. The worker reconciles them by
        # checking the create-only object and its generation on restart.
        delays = (0,) if data is not None else (0, 0.25, 1)
        for delay in delays:
            seconds = (expires - datetime.now(timezone.utc)).total_seconds()
            if seconds <= delay:
                raise TimeoutError("MLX worker lease has expired")
            if delay:
                sleep(delay)
            try:
                return self.open(request, timeout=min(60, seconds - delay))
            except HTTPError as error:
                code = error.code
                error.close()
                if code in {404, 412}:
                    raise FileNotFoundError if code == 404 else FileExistsError from None
                if data is not None or code not in {408, 429, 500, 502, 503, 504}:
                    raise OSError("Cloud Storage rejected the MLX artifact request") from None
            except (URLError, RemoteDisconnected, TimeoutError, ConnectionError):
                if data is not None:
                    break
        raise OSError("Cloud Storage MLX artifact request failed")

    def _object(self, path: str) -> str:
        return f"/storage/v1/b/{self.bucket}/o/{quote(self.prefix + '/' + path, safe='')}"

    def _metadata(self, response, path: str) -> tuple[str, int]:
        data = response.read(16385)
        if len(data) > 16384:
            raise ValueError("Cloud Storage object metadata exceeds its size limit")
        value = json.loads(data)
        if (
            not isinstance(value, dict) or value.get("bucket") != self.bucket
            or value.get("name") != f"{self.prefix}/{path}" or not valid_generation(value.get("generation"))
            or not isinstance(value.get("size"), str) or not re.fullmatch(r"[0-9]{1,13}", value["size"])
            or int(value["size"]) > _MAX_OBJECT
        ):
            raise ValueError("Cloud Storage did not confirm the uploaded object")
        return value["generation"], int(value["size"])

    def current(self, path: str, expires: datetime) -> tuple[str, int] | None:
        try:
            with self._call(self._object(path) + "?fields=bucket,name,generation,size", expires) as response:
                return self._metadata(response, path)
        except FileNotFoundError:
            return None

    def create(self, path: str, data, size: int, expires: datetime) -> str | None:
        query = urlencode({
            "uploadType": "media", "name": f"{self.prefix}/{path}", "ifGenerationMatch": "0",
            "fields": "bucket,name,generation,size",
        })
        try:
            with self._call(f"/upload/storage/v1/b/{self.bucket}/o?{query}", expires, data=data, size=size) as response:
                generation, uploaded = self._metadata(response, path)
        except FileExistsError:
            return None
        if uploaded != size:
            raise ValueError("Cloud Storage uploaded object size differs from the MLX artifact")
        return generation

    def _pinned(self, path: str, generation: str, expires: datetime):
        if not valid_generation(generation):
            raise ValueError("invalid Cloud Storage artifact generation")
        query = urlencode({"alt": "media", "generation": generation, "ifGenerationMatch": generation})
        return self._call(f"{self._object(path)}?{query}", expires)

    def document(self, path: str, generation: str, expires: datetime) -> dict[str, Any]:
        with self._pinned(path, generation, expires) as response:
            data = response.read(_MAX_DOCUMENT + 1)
        if len(data) > _MAX_DOCUMENT:
            raise ValueError("Cloud Storage MLX manifest exceeds its size limit")
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("invalid Cloud Storage MLX manifest")
        return value

    def verify(self, path: str, generation: str, size: int, digest: str, expires: datetime) -> None:
        if not 0 <= size <= _MAX_OBJECT:
            raise ValueError("invalid Cloud Storage MLX artifact size")
        actual = sha256()
        remaining = size
        with self._pinned(path, generation, expires) as response:
            while data := response.read(min(1024 * 1024, remaining + 1)):
                remaining -= len(data)
                if remaining < 0 or datetime.now(timezone.utc) >= expires:
                    raise ValueError("Cloud Storage artifact size or verification deadline exceeded")
                actual.update(data)
        if remaining != 0 or actual.hexdigest() != digest:
            raise ValueError("Cloud Storage MLX artifact digest or size differs from the manifest")
