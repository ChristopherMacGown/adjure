# pyright: reportAny=false,reportExplicitAny=false


import enum
import functools
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol

import pytest
from _pytest.mark import ParameterSet

from adjure.context import Context
from adjure.core.command_spec import Opt

type A = Annotated[int, Opt(short="A")]
type B = Annotated[A, Opt(short="B")]


class Color(enum.Enum):
    red = enum.auto()
    green = enum.auto()
    blue = enum.auto()


class HasName(Protocol):
    @property
    def name(self) -> str: ...


class TestContext(Context): ...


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
    extra: dict[str, Any] = field(default_factory=dict)

    def __call__(self) -> ParameterSet:
        case_id: str = self.label or getattr(self.subject, "name", "case")
        if self.group:
            case_id = f"{self.group}/{case_id}"
        return pytest.param(self, id=case_id)


def category[T: HasName](cls: type[Case[T]], name: str) -> Callable[..., Case[T]]:
    return functools.partial(cls, group=name)
