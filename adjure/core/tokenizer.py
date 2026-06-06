from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeIs

type Token = LongOpt | LongOptWithValue | Positional | Separator | ShortRun


def is_positional(t: Token) -> TypeIs["Positional"]:
    return isinstance(t, Positional)


@dataclass(frozen=True, slots=True)
class Positional:
    value: str


@dataclass(frozen=True, slots=True)
class LongOpt:
    name: str


@dataclass(frozen=True, slots=True)
class LongOptWithValue:
    name: str
    value: str


@dataclass(frozen=True, slots=True)
class ShortRun:
    chars: str


@dataclass(frozen=True, slots=True)
class Separator: ...


def tokenize(args: Sequence[str]) -> list[Token]:
    tokens: list[Token] = []
    positional: bool = False

    for arg in args:
        if positional:
            tokens.append(Positional(arg))
            continue

        match arg:
            case "--":
                tokens.append(Separator())
                positional = True
            case long if long.startswith("--") and "=" in long:
                name, value = long[2:].split("=", 1)
                tokens.append(LongOptWithValue(name, value))
            case long if long.startswith("--"):
                tokens.append(LongOpt(long[2:]))
            case short if (
                short.startswith("-") and len(short) > 1 and short[1].isalpha()
            ):
                tokens.append(ShortRun(short[1:]))
            case _:
                tokens.append(Positional(arg))
    return tokens
