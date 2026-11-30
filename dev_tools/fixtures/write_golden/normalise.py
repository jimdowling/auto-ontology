# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What makes two runs of the write scenario comparable, and nothing more.

The read golden's normaliser maps every unknown uuid to one token, sorts every
list and redacts timestamps, so it cannot tell a relationship to the wrong
object, a paging-order bug or a missing timestamp update from a correct write.
This one is stricter on each count:

* **Ids.** :class:`Binder` gives every id its own token the first time the
  observer sees the object, and the token stays with the id through renames and
  after deletion. A uuid nobody bound raises :class:`UnboundIdError`.
* **Order.** A list is a multiset unless the read that produced it promised an
  order, in which case it is wrapped by :func:`ordered` and compared in order.
* **Timestamps.** :class:`Timestamps` replaces each value by how many times
  that field has changed, and checks every change against :class:`Clock`.
* **Errors.** :func:`describe_error` reduces an exception to its type and a
  message without driver text.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

#: MySQL error numbers, as the store-neutral reason an integrity error is
#: recorded under. A port to another store maps its own errors onto these.
_INTEGRITY_REASONS = {
    1062: "duplicate_key",
    1451: "still_referenced",
    1452: "missing_reference",
    1048: "missing_value",
    3819: "check_violated",
}

#: relate's refusals of a schema constraint, as the same reasons: a uniqueness
#: constraint or a node key that two nodes would share, and a node key or an
#: existence constraint missing a property (relate 1.4.0's wording).
_RELATE_CONSTRAINT = re.compile(
    r"ConstraintValidationFailed: `[^`]+` (uniqueness|requires properties)"
)
_RELATE_REASONS = {
    "uniqueness": "duplicate_key",
    "requires properties": "missing_value",
}


class OracleError(AssertionError):
    """A rule of the oracle was broken while a result was being normalised."""


class UnboundIdError(OracleError):
    """A uuid appeared that no object observed so far carries."""


class AmbiguousBindingError(OracleError):
    """Two objects created by one step share a kind and a natural key."""


class OrderError(OracleError):
    """A read returned rows out of the order it promises."""


class TimestampError(OracleError):
    """A timestamp changed in a way neither clock explains."""


class Binder:
    """The stable token of every id the scenario has seen."""

    def __init__(self) -> None:
        self._tokens: dict[str, str] = {}
        self._issued: Counter[str] = Counter()

    def reserve(self, raw_id: str, token: str) -> None:
        """Bind a constant the scenario passes on purpose, such as a missing id."""
        self._tokens[raw_id] = token

    def bind_new(self, found: Iterable[tuple[str, str, str]]) -> dict[str, str]:
        """Bind the ids in *found* that have no token yet.

        *found* is ``(kind, natural key, raw id)`` for every object in the
        store. Returns ``{raw id: token}`` for the new ones. The ordinal after
        ``#`` counts objects of that kind and key over the whole run, so a term
        deleted and created again under one name is ``#2``.

        Raises :class:`AmbiguousBindingError` when two new ids share a kind and
        key, since nothing reproducible would say which gets which ordinal.
        """
        fresh = [
            (f"{kind}:{key}", raw_id)
            for kind, key, raw_id in found
            if raw_id not in self._tokens
        ]
        repeated = [name for name, n in Counter(n for n, _ in fresh).items() if n > 1]
        if repeated:
            raise AmbiguousBindingError(
                f"one step created several objects named {sorted(repeated)}"
            )
        bound: dict[str, str] = {}
        for name, raw_id in sorted(fresh):
            self._issued[name] += 1
            bound[raw_id] = f"<{name}#{self._issued[name]}>"
        self._tokens.update(bound)
        return bound

    def token(self, raw_id: str) -> str:
        try:
            return self._tokens[raw_id]
        except KeyError:
            raise UnboundIdError(f"id {raw_id!r} is not bound to any object") from None

    def text(self, value: str) -> str:
        """*value* with every id in it replaced by its token.

        Raises :class:`UnboundIdError` for a uuid that is not bound.
        """
        token = self._tokens.get(value)
        if token is not None:
            return token

        def swap(match: re.Match[str]) -> str:
            return self.token(match.group(0))

        return UUID_RE.sub(swap, value)


class Clock:
    """Python time for the scenario: one instant per step, a lifetime ahead.

    The DAL takes Python time from ``auto_ontology.dal.types.utcnow``, which
    the runner points here. A value at or after :data:`EPOCH` therefore came
    from Python during a known step, and anything earlier came from the store's
    own clock (a column default) or from wall-clock code outside the DAL.
    Ahead of wall-clock time, so a field the store stamps on insert and Python
    stamps on update still only moves forward.
    """

    EPOCH = datetime(2100, 1, 1, tzinfo=UTC)

    def __init__(self) -> None:
        self.step = 0

    def advance(self) -> None:
        self.step += 1

    def now(self, tz: Any = None) -> datetime:
        return self.EPOCH + timedelta(minutes=self.step)

    def owns(self, value: datetime) -> bool:
        return value >= self.EPOCH


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class Timestamps:
    """Timestamps as rule tokens: set on create, changed on update, else unchanged.

    Each field is a *slot*. A slot's token is ``<ts:N>`` where ``N`` counts the
    values the slot has held, so two runs agree exactly when the same writes
    touched the same fields, whatever the clocks said. A value the scenario
    passed in itself (a *literal*) is kept verbatim.
    """

    def __init__(self, clock: Clock, literals: Iterable[datetime] = ()) -> None:
        self._clock = clock
        self._literals = {_aware(value) for value in literals}
        self._slots: dict[str, tuple[datetime, int]] = {}

    def token(self, slot: str, value: datetime) -> str:
        """The token for *value* in *slot*.

        Raises :class:`TimestampError` when a value from Python's clock is not
        this step's instant, or a value from the store's clock went backwards,
        and :class:`OracleError` when *slot* lies in an unordered list with no
        ``id`` to anchor it, where two runs could not agree on which slot it is.
        """
        value = _aware(value)
        if value in self._literals:
            return f"<at:{value.isoformat()}>"
        if "[]" in slot:
            raise OracleError(
                f"{slot}: a timestamp in an unordered list needs an id to anchor it"
            )
        held = self._slots.get(slot)
        if held is not None and held[0] == value:
            return f"<ts:{held[1]}>"
        if self._clock.owns(value):
            if value != self._clock.now():
                raise TimestampError(
                    f"{slot}: {value.isoformat()} is Python time, but not this "
                    f"step's ({self._clock.now().isoformat()})"
                )
        elif held is not None and value <= held[0]:
            raise TimestampError(
                f"{slot}: changed from {held[0].isoformat()} back to {value.isoformat()}"
            )
        version = 1 if held is None else held[1] + 1
        self._slots[slot] = (value, version)
        return f"<ts:{version}>"

    def echo(self, slot: str | None, value: datetime) -> str:
        """The token of a timestamp a write handed back, which sets no slot.

        Raises :class:`TimestampError` when *slot* holds another value.
        """
        value = _aware(value)
        if value in self._literals:
            return f"<at:{value.isoformat()}>"
        held = self._slots.get(slot) if slot is not None else None
        if held is None:
            return "<ts>"
        if held[0] != value:
            raise TimestampError(
                f"{slot}: the write returned {value.isoformat()} and the store "
                f"holds {held[0].isoformat()}"
            )
        return f"<ts:{held[1]}>"


@dataclasses.dataclass(frozen=True)
class Ordered:
    """Rows in the order a read promised, grouped where the promise runs out."""

    groups: tuple[tuple[Any, ...], ...]


def ordered(
    rows: Sequence[Any],
    *,
    key: Callable[[Any], Any],
    tie: Callable[[Any], Any] | None = None,
    what: str,
) -> Ordered:
    """Hold *rows* to the order their read promises.

    *key* is the reproducible part of the read's ``ORDER BY``; rows with equal
    keys form one group, compared as a multiset. *tie* is a tie-break that is
    total but not reproducible, in practice the random id: it is checked on the
    raw rows here and then dropped. Without *tie* the read's order is not total
    and nothing is claimed inside a group.

    Raises :class:`OrderError` when *rows* are not in that order.
    """
    groups: list[list[Any]] = []
    previous: Any = None
    for position, row in enumerate(rows):
        current = key(row)
        if position and current == previous:
            if tie is not None and not tie(groups[-1][-1]) < tie(row):
                raise OrderError(
                    f"{what}: rows {position - 1} and {position} tie on "
                    f"{current!r} and are not in tie-break order"
                )
            groups[-1].append(row)
        else:
            if position and current < previous:
                raise OrderError(
                    f"{what}: row {position} ({current!r}) sorts before row "
                    f"{position - 1} ({previous!r})"
                )
            groups.append([row])
        previous = current
    return Ordered(tuple(tuple(group) for group in groups))


@dataclasses.dataclass(frozen=True)
class MaybeUnstored:
    """An id a write hands back that may name nothing in the store.

    The one exception to an unbound id being an error, and never applied by
    default: a step wraps the value itself, where today's code is known to
    return such an id, and the oracle then records which of the two it was.
    """

    raw_id: str


def exact(rows: Sequence[Any]) -> Ordered:
    """*rows* in exactly the order given, for a read whose order is reproducible."""
    return Ordered(tuple((row,) for row in rows))


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


class Normaliser:
    """Turns raw results into the JSON the oracle stores."""

    def __init__(self, binder: Binder, timestamps: Timestamps) -> None:
        self.binder = binder
        self.timestamps = timestamps

    def value(self, value: Any, slot: str) -> Any:
        """*value* as JSON, with ids, timestamps and order under the oracle's rules.

        *slot* names where the value sits, and anchors every timestamp below it.
        A dict's own ``id`` re-anchors the slot, so a row keeps its timestamp
        history wherever it lands in a list.

        Raises :class:`OracleError` for an unbound id, a timestamp that breaks
        its rule, or a timestamp in a list with no ``id`` to anchor it.
        """
        return self._walk(value, slot, echo=False)

    def returned(self, value: Any) -> Any:
        """What a write returned, as JSON.

        A timestamp in a row that names a stored object is not a new fact: it
        is read against that object's field in the graph and takes its token,
        and raises :class:`TimestampError` when the two differ. Any other
        timestamp is recorded as present.
        """
        return self._walk(value, None, echo=True)

    def _walk(self, value: Any, slot: str | None, *, echo: bool) -> Any:
        if isinstance(value, Ordered):
            out: list[Any] = []
            for group in value.groups:
                items = [
                    self._item(item, slot, len(group) == 1, echo) for item in group
                ]
                out.extend(sorted(items, key=canonical))
            return out
        if hasattr(value, "to_dict") and hasattr(value, "columns"):
            value = value.to_dict(orient="records")
        if dataclasses.is_dataclass(value) and not isinstance(
            value, (type, MaybeUnstored)
        ):
            value = dataclasses.asdict(value)
        if isinstance(value, dict):
            anchor = value.get("id")
            if isinstance(anchor, str) and anchor:
                token = self.binder.text(anchor)
                if echo:
                    slot = _graph_slot(token)
                else:
                    slot = f"{slot}|{token}"
            return {
                self._key(key): self._walk(
                    item, None if slot is None else f"{slot}.{key}", echo=echo
                )
                for key, item in value.items()
            }
        if isinstance(value, tuple):
            return [
                self._walk(
                    item, None if slot is None else f"{slot}.{position}", echo=echo
                )
                for position, item in enumerate(value)
            ]
        if isinstance(value, (list, set, frozenset)):
            items = [self._item(item, slot, False, echo) for item in value]
            return sorted(items, key=canonical)
        if isinstance(value, datetime):
            if echo:
                return self.timestamps.echo(slot, value)
            return self.timestamps.token(str(slot), value)
        if isinstance(value, enum.Enum):
            return value.value
        if isinstance(value, MaybeUnstored):
            try:
                return self.binder.token(value.raw_id)
            except UnboundIdError:
                return "<never stored>"
        if isinstance(value, str):
            return self.binder.text(value)
        if isinstance(value, Decimal):
            return float(value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        raise OracleError(f"{slot}: cannot normalise a {type(value).__name__}")

    def _key(self, key: Any) -> str:
        return self.binder.text(key) if isinstance(key, str) else str(key)

    def _item(self, item: Any, slot: str | None, positional: bool, echo: bool) -> Any:
        if echo or (isinstance(item, dict) and isinstance(item.get("id"), str)):
            return self._walk(item, slot, echo=echo)
        # Only a row alone in its place in a promised order has a position that
        # two runs share; any other id-less row has no stable slot.
        return self._walk(item, slot if positional else f"{slot}[]", echo=echo)


def graph_slot(kind: str, key: str) -> str:
    """The slot of an object's or a link's properties in the graph view."""
    return f"graph|{kind}|{key}"


def _graph_slot(token: str) -> str | None:
    kind = token[1:].split(":", 1)[0] if token.startswith("<") else ""
    return graph_slot(kind, token) if kind else None


def make_normaliser(
    binder: Binder, clock: Clock, literals: Iterable[datetime] = ()
) -> Normaliser:
    return Normaliser(binder, Timestamps(clock, literals))


def _relate_reason(exc: BaseException) -> str | None:
    """The store-neutral reason of a constraint relate refused, or ``None``
    for an error a port raised itself, whose message is its own."""
    found = _RELATE_CONSTRAINT.search(str(exc))
    return None if found is None else _RELATE_REASONS[found.group(1)]


def describe_error(exc: BaseException, binder: Binder) -> dict[str, Any]:
    """*exc* as the oracle records it: a type and a normalised message.

    A store error keeps the wrapper's class and a store-neutral reason, never
    the driver's text, which names tables, constraints and key values: on
    relate, a constraint it refused (:data:`_RELATE_REASONS`). Any other
    exception keeps its class name and its message with ids replaced.
    """
    import relate
    from sqlalchemy.exc import DBAPIError

    if isinstance(exc, DBAPIError):
        args = getattr(exc.orig, "args", ())
        errno = args[0] if args and isinstance(args[0], int) else None
        return {
            "type": type(exc).__name__,
            "reason": _INTEGRITY_REASONS.get(errno, f"store error {errno}"),
        }
    if isinstance(exc, relate.IntegrityError):
        reason = _relate_reason(exc)
        if reason is not None:
            return {"type": type(exc).__name__, "reason": reason}
    described: dict[str, Any] = {"type": type(exc).__name__}
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        described["status"] = status
    message = getattr(exc, "detail", None) or str(exc)
    described["message"] = " ".join(binder.text(str(message)).split())
    return described
