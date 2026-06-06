# pyright: reportAny=false,reportExplicitAny=false

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import Parameter
from types import MappingProxyType, UnionType
from typing import Annotated, Any, cast, final

from annotated_types import Predicate

from adjure.core.error import ResolveError

from .policy import Unset, unspecified


def is_kebab_case(s: str) -> bool:
    return s == s.lower() and "_" not in s


type ParamShape = Arg | Opt | Flag
type CommandTree = Command | Group
type KebabCase = Annotated[str, Predicate(is_kebab_case)]
type Kind = inspect._ParameterKind  # pyright: ignore[reportPrivateUsage]


@final
@dataclass(frozen=True, slots=True)
class Arg:
    help: str | None = None


@final
@dataclass(frozen=True, slots=True)
class Opt:
    long: KebabCase | None = None
    short: str | None = None
    count: bool = False
    help: str | None = None

    def __post_init__(self):
        long, short = self.long, self.short

        if long and long.startswith("-"):
            if not long.startswith("--"):
                if short is None:
                    short = long
                else:
                    raise ResolveError(f"ambiguous long '{long}'")
            long = long[2:]
        if short and short.startswith("-"):
            if short.startswith("--"):
                raise ResolveError(f"ambiguous short '{short}'")
            short = short[1:]

        object.__setattr__(self, "long", long)
        object.__setattr__(self, "short", short)


@final
@dataclass(frozen=True, slots=True)
class Flag:
    long: KebabCase | None = None
    short: str | None = None
    tri_state: bool = False  # True when base_type is `T | bool`
    negation: Unset | str | None = unspecified
    help: str | None = None

    __post_init__ = Opt.__post_init__


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    kind: Kind
    shape: Arg | Opt | Flag
    typ: UnionType | type
    default: Any
    constraints: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class CommandSpec:
    name: str
    fn: Callable[..., Any]
    params: tuple[ParameterSpec, ...]
    injected: tuple[ParameterSpec, ...]
    location: tuple[str, int]
    help: str | None = None

    # INFO(christopher): These are derived and computed in __post_init__.
    variadic: ParameterSpec | None = field(init=False)
    positionals: tuple[ParameterSpec, ...] = field(init=False)
    by_long: Mapping[str, ParameterSpec] = field(init=False)
    by_short: Mapping[str, ParameterSpec] = field(init=False)
    by_negation: Mapping[str, ParameterSpec] = field(init=False)

    def __post_init__(self) -> None:
        by_long: dict[str, ParameterSpec] = {}
        by_short: dict[str, ParameterSpec] = {}
        by_negation: dict[str, ParameterSpec] = {}
        positionals: list[ParameterSpec] = []
        variadic: ParameterSpec | None = None

        for param in self.params:
            match shape := param.shape:
                case Arg() if param.kind is Parameter.VAR_POSITIONAL:
                    variadic = param
                case Arg():
                    positionals.append(param)
                case Opt(long=long) | Flag(long=long) if long and long in by_long:
                    raise ResolveError(f"duplicate long option: --{long}")
                case Opt(short=short) | Flag(short=short) if (
                    short and short in by_short
                ):
                    raise ResolveError(f"duplicate long option: -{short}")
                case Opt(long=long, short=short) | Flag(long=long, short=short):
                    if long:
                        by_long[long] = param
                    if short:
                        by_short[short] = param
                    if isinstance(shape, Flag) and isinstance(shape.negation, str):
                        if shape.negation in by_negation:
                            raise ResolveError(
                                f"duplicate negation: --{shape.negation}"
                            )
                        by_negation[shape.negation] = param

        def set_(key: str, value: Any) -> None:
            if isinstance(value, dict):
                value = MappingProxyType(cast(dict[str, Any], value))
            return object.__setattr__(self, key, value)

        set_("by_long", by_long)
        set_("by_short", by_short)
        set_("by_negation", by_negation)
        set_("positionals", tuple(positionals))
        set_("variadic", variadic)


@dataclass(frozen=True, slots=True)
class Command:
    spec: CommandSpec
    children: Mapping[str, CommandTree] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def name(self) -> str:
        return self.spec.name


@dataclass(frozen=True, slots=True)
class Group:
    name: str
    children: Mapping[str, CommandTree]

    def __post_init__(self):
        if not self.children:
            raise ValueError("Group requires at least one child.")
