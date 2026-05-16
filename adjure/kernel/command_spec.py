# pyright: reportAny=false,reportExplicitAny=false

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import Parameter, _ParameterKind  # pyright: ignore[reportPrivateUsage]
from types import MappingProxyType
from typing import Any, cast

type ParamShape = Arg | Opt | Flag
type CommandTree = Command | Group

@dataclass(frozen=True, slots=True)
class Arg:
    help: str | None = None


@dataclass(frozen=True, slots=True)
class Opt:
    long: str
    short: str | None = None
    count: bool = False
    help: str | None = None


@dataclass(frozen=True, slots=True)
class Flag:
    long: str
    short: str | None = None
    tri_state: bool = False  # True when base_type is `T | bool`
    negation: str | None = None
    help: str | None = None


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    kind: _ParameterKind
    shape: Arg | Opt | Flag
    typ: type
    default: Any
    constraints: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class CommandSpec:
    name: str
    fn: Callable[..., Any]
    params: tuple[ParameterSpec, ...]
    injected: tuple[ParameterSpec, ...]
    source_location: tuple[str, int]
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
                case Opt(long=long, short=short) | Flag(long=long, short=short):
                    by_long[long] = param
                    if short is not None:
                        by_short[short] = param
                    if isinstance(shape, Flag) and shape.negation is not None:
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
