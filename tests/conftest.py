# pyright: reportAny=false,reportExplicitAny=false


import functools
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Protocol

import pytest
from _pytest.mark import ParameterSet


class HasName(Protocol):
    @property
    def name(self) -> str: ...


def raises(exc: type[Exception]) -> Callable[..., AbstractContextManager[Any]]:
    def _(msg: str) -> AbstractContextManager[Any]:
        return pytest.raises(exc, match=msg)

    return _


def scenario(
    *cases: Callable[..., ParameterSet] | ParameterSet,
) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("case", [c() if callable(c) else c for c in cases])


@dataclass(frozen=True, slots=True)
class Case[T: HasName]:
    subject: T

    args: tuple[Any, ...] = ()
    expected: Any = None
    group: str | None = None
    label: str | None = None 
    raises: AbstractContextManager[Any] = field(default_factory=nullcontext)

    def __call__(self) -> ParameterSet:
        case_id: str = self.label or getattr(self.subject, "name", "case")
        if self.group:
            case_id = f"{self.group}/{case_id}"
        return pytest.param(self, id=case_id)


def category[T: HasName](cls: type[Case[T]], name: str) -> Callable[..., Case[T]]:
    return functools.partial(cls, group=name)
