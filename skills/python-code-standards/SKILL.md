---
name: "python-code-standards"
description: "Use whenever writing, editing, reviewing or refactoring any Python code, including scripts, notebooks and tests."
---

# Python code standards

Apply to all Python written or changed. In existing projects, follow their configured Python version and tools first, and do not reformat unrelated code.

## Type declarations (required)
- Annotate every parameter and every return type, including `-> None`, private helpers, methods and tests.
- Use modern syntax: `list[str]`, `dict[str, int]`, `X | None`.
- Accept broad types (`Sequence`, `Mapping`, `Iterable` from `collections.abc`) and return concrete ones.
- Return a defined object for structured results: `@dataclass(frozen=True, slots=True)`, `NamedTuple`, `TypedDict`, or a Pydantic model for external input. No loose tuples or untyped dicts.
- Avoid `Any`. If unavoidable, comment why. Never add a bare `# type: ignore`; name the error code and reason.

## Docstrings (required)
Every module, class, method and function (nested and test functions too) has a `"""docstring"""` that says what it does. Add `Args`, `Returns` and `Raises` when not obvious from the signature. State units and shapes for numeric data. Keep it true when the code changes.

## Hygiene
- One responsibility per function; split when it needs "and" to describe it.
- Clear names; constants instead of magic numbers.
- No mutable default arguments, wildcard imports, dead or commented-out code.
- Catch specific exceptions; never swallow errors silently. Chain with `raise ... from err`.
- `logging` for diagnostics; `print` only for intended CLI output.
- `pathlib` for paths, context managers for resources.
- Secrets and environment-specific values come from configuration, never source.
- Keep I/O separate from business logic. Guard entry points with `if __name__ == "__main__":`.

## Example
```python
"""Summarise trade profit and loss."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PnlSummary:
    """Aggregate profit and loss for a set of trades."""

    total: float
    average: float
    count: int


def summarise_pnl(pnls: Sequence[float]) -> PnlSummary:
    """Return total, average and count of per-trade PnL.

    Raises:
        ValueError: If no trades are given.
    """
    if not pnls:
        raise ValueError("pnls must contain at least one trade")
    total = sum(pnls)
    return PnlSummary(total=total, average=total / len(pnls), count=len(pnls))
```

## Verify before finishing
Run, where available:
```bash
ruff format <paths>
ruff check --select E,F,I,B,UP,SIM,D --ignore D203,D213,D413 <paths>
mypy --strict <paths>
pytest
```
Report what ran, what failed and what could not be run. Never claim a check passed without running it.