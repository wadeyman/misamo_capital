---
name: "app-building-standards"
description: "Use when designing, scaffolding, extending or refactoring an application, especially for class design, inheritance, reactive components and project structure."
---

# App building standards

Use with `python-code-standards` for Python and `docker-image-builder` for deployment, when available.

## Workflow
1. Confirm purpose, users, inputs, outputs and where it runs. Ask only what changes the design.
2. List the domain objects and group those sharing behaviour.
3. Sketch modules and class relationships briefly before coding.
4. Build one thin end-to-end slice, then extend.
5. Test and review.

In an existing codebase, follow its conventions.

## Structure
Dependencies point inward: `interface (UI/API/CLI) -> services -> domain`. `infrastructure` (database, HTTP, files) implements interfaces the inner layers define. Domain code imports no framework or I/O.

## Object design
- Similar objects sharing identity and behaviour ("is a") get an abstract base class: shared logic in the base, differences in overrides.
- Subclasses must be substitutable for the base (Liskov). No overrides that only raise "not supported".
- Keep hierarchies shallow (about two levels).
- For "has a" or interchangeable behaviour, inject a collaborator and type it as a `Protocol` (composition).
- Do not create a base class for one implementation; wait until the common shape is clear.
- Data objects: immutable dataclasses. Validate in constructors so invalid objects cannot exist.
- Inject dependencies through constructors; no hidden globals or singletons.
- Prefer a plain function when there is no state or variation.

```python
"""Instrument hierarchy."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument(ABC):
    """A tradable instrument held in some quantity."""

    symbol: str
    quantity: float

    @property
    @abstractmethod
    def unit_value(self) -> float:
        """Return the value of one unit."""

    def market_value(self) -> float:
        """Return the value of the whole position."""
        return self.quantity * self.unit_value


@dataclass(frozen=True)
class Equity(Instrument):
    """A share position."""

    price: float

    @property
    def unit_value(self) -> float:
        """Return the share price."""
        return self.price
```

## Reactive / UI code
- One source of truth for each piece of state; derive the rest.
- State flows down, events flow up; do not mutate shared state in place.
- Small components; business logic lives in services, not view handlers.
- Handle loading, empty and error states.
- Release subscriptions, timers and tasks when a component is destroyed.
- Follow the chosen framework's idioms; prefer its composition model over component inheritance.

## Industry basics
- Layout: `src/`, `tests/`, `README.md`, dependency file, `.env.example`, `.gitignore`.
- Typed configuration loaded once, failing fast on missing values.
- Validate external input at the boundary; parameterised queries; never commit secrets.
- Consistent error handling and structured logging without sensitive data.
- Timeouts on network calls; retries only for safe-to-repeat operations.
- Unit tests for domain logic, a few integration tests at boundaries.
- Small focused commits.

## Done means
Runs from a clean checkout using the README, tests and linters pass (or gaps are stated), and no duplicated logic across sibling classes.

## Further reference
`python-design-patterns` in the public `wshobson/agents` repository (KISS, single responsibility, composition over inheritance). Read it for ideas; check its licence before copying text.