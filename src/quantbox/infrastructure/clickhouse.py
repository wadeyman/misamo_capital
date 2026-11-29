"""Minimal ClickHouse HTTP client built on the standard library."""

import base64
import json
import shutil
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from quantbox.config import DatabaseSettings
from quantbox.domain.ports import QueryParam

DEFAULT_TIMEOUT_SECONDS = 600.0
COPY_CHUNK_BYTES = 1024 * 1024
ERROR_BODY_LIMIT = 500

Opener = Callable[[urllib.request.Request, float], IO[bytes]]


class ClickHouseError(RuntimeError):
    """A query or connection failure."""


def _open_url(request: urllib.request.Request, timeout: float) -> IO[bytes]:
    """Send the request and return the streaming response."""
    response: IO[bytes] = urllib.request.urlopen(request, timeout=timeout)
    return response


def _escape(text: str) -> str:
    """Escape a string for ClickHouse's parameter format."""
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def format_param(value: QueryParam) -> str:
    """Return the text ClickHouse expects for a ``{name:Type}`` parameter."""
    if isinstance(value, str):
        return _escape(value)
    if isinstance(value, (int, float)):
        return str(value)
    quoted = ("'" + _escape(item).replace("'", "\\'") + "'" for item in value)
    return "[" + ",".join(quoted) + "]"


class ClickHouseClient:
    """Run read queries against ClickHouse."""

    def __init__(
        self,
        settings: DatabaseSettings,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        opener: Opener = _open_url,
    ) -> None:
        """Store connection settings.

        Args:
            settings: Server URL and credentials.
            timeout_seconds: Socket timeout for each request.
            opener: Transport, replaceable in tests.
        """
        self._settings = settings
        self._timeout = timeout_seconds
        self._opener = opener

    def _request(
        self, sql: str, output_format: str, params: Mapping[str, QueryParam] | None
    ) -> urllib.request.Request:
        """Build an authenticated POST for one query."""
        query = {f"param_{name}": format_param(value) for name, value in (params or {}).items()}
        url = self._settings.url
        if query:
            url = f"{url.rstrip('/')}/?{urllib.parse.urlencode(query)}"
        credentials = f"{self._settings.user}:{self._settings.password}".encode()
        body = f"{sql.rstrip().rstrip(';')} FORMAT {output_format}"
        return urllib.request.Request(
            url,
            data=body.encode(),
            headers={"Authorization": f"Basic {base64.b64encode(credentials).decode()}"},
        )

    @contextmanager
    def _send(self, request: urllib.request.Request) -> Iterator[IO[bytes]]:
        """Yield the response, converting transport failures to ``ClickHouseError``."""
        try:
            with self._opener(request, self._timeout) as response:
                yield response
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:ERROR_BODY_LIMIT]
            raise ClickHouseError(f"HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            raise ClickHouseError(f"cannot reach {self._settings.url}: {err}") from err

    def rows(
        self, sql: str, params: Mapping[str, QueryParam] | None = None
    ) -> list[dict[str, object]]:
        """Return query results as one dictionary per row.

        Raises:
            ClickHouseError: If the query fails or the reply is not valid JSON.
        """
        with self._send(self._request(sql, "JSON", params)) as response:
            payload = response.read()
        try:
            data: list[dict[str, object]] = json.loads(payload)["data"]
        except (json.JSONDecodeError, KeyError) as err:
            raise ClickHouseError("server returned an incomplete or invalid reply") from err
        return data

    def download_parquet(
        self, sql: str, destination: Path, params: Mapping[str, QueryParam] | None = None
    ) -> None:
        """Stream query results to a parquet file, removing it if the transfer fails.

        Raises:
            ClickHouseError: If the query or connection fails.
        """
        request = self._request(sql, "Parquet", params)
        completed = False
        try:
            with self._send(request) as response, destination.open("wb") as target:
                shutil.copyfileobj(response, target, COPY_CHUNK_BYTES)
            completed = True
        finally:
            if not completed:
                destination.unlink(missing_ok=True)
