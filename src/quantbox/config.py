"""Typed configuration loaded from an env file and the process environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ENV_FILE = Path(".env.local")
URL_KEY = "DBHOST"
USER_KEY = "DBUSER"
PASSWORD_KEY = "DBPASSWORD"


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    """Connection settings for the market-data database."""

    url: str
    user: str
    password: str = field(repr=False)

    def __post_init__(self) -> None:
        """Reject settings that could never connect.

        Raises:
            ValueError: If the URL has no HTTP scheme or a credential is empty.
        """
        if not self.url.startswith(("http://", "https://")):
            raise ValueError(f"{URL_KEY} must start with http:// or https://")
        if not self.user or not self.password:
            raise ValueError(f"{USER_KEY} and {PASSWORD_KEY} must not be empty")


def parse_env_file(path: Path) -> dict[str, str]:
    """Return the KEY=VALUE pairs of an env file, ignoring blanks and comments."""
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


def load_database_settings(
    env_file: Path = DEFAULT_ENV_FILE, environ: Mapping[str, str] | None = None
) -> DatabaseSettings:
    """Load database settings, letting process variables override the env file.

    Args:
        env_file: File of KEY=VALUE lines. It may be absent if the environment is complete.
        environ: Environment mapping; defaults to ``os.environ``.

    Raises:
        ValueError: If a required key is missing or invalid.
    """
    values = parse_env_file(env_file) if env_file.is_file() else {}
    values.update(os.environ if environ is None else environ)
    missing = [key for key in (URL_KEY, USER_KEY, PASSWORD_KEY) if not values.get(key)]
    if missing:
        raise ValueError(f"missing settings {', '.join(missing)} (looked in {env_file})")
    return DatabaseSettings(
        url=values[URL_KEY], user=values[USER_KEY], password=values[PASSWORD_KEY]
    )
