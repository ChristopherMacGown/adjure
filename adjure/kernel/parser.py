# pyright: reportAny=false,reportExplicitAny=false

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from inspect import Parameter
from itertools import takewhile
from this import s
from typing import Self, cast, final

from .command_spec import (
    Arg,
    Command,
    CommandSpec,
    CommandTree,
    Flag,
    Group,
    Opt,
    ParamShape,
)
from .tokenizer import (
    LongOpt,
    LongOptWithValue,
    Positional,
    Separator,
    ShortRun,
    Token,
    is_positional,
)

empty = Parameter.empty
type Binding = tuple[str, ...] | str | bool | int


class RouteError(Exception): ...


@final
class ParseError(Exception):
    def __init__(self, message: str, token_index: int | None = None):
        super().__init__(message)

        self.message = message
        self.token_index = token_index


@dataclass(frozen=True, slots=True)
class Bound:
    spec: CommandSpec
    by_param: dict[str, Binding]


@dataclass(frozen=True, slots=True)
class MatchConfig:
    max_short_stack: int | None = 8


@dataclass(slots=True)
class _Cursor[T]:
    inner: Sequence[T]
    idx: int = 0

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> T:
        if self.idx >= len(self.inner):
            raise StopIteration

        token, self.idx = self.inner[self.idx], self.idx + 1
        return token

    def peek(self) -> T | None:
        if self.idx < len(self.inner):
            return self.inner[self.idx]
        return None

    def peek_all(self) -> Sequence[T]:
        return self.inner[self.idx :]

    def peek_n(self, n: int) -> Sequence[T]:
        if self.idx + n > len(self.inner):
            return self.inner[0:0]
        return self.inner[self.idx : self.idx + n]

    def advance(self, n: int) -> None:
        assert n >= 0

        self.idx = self.idx + n


@dataclass(frozen=True, slots=True)
class ParseContext:
    spec: CommandSpec
    by_param: dict[str, Binding]
    cursor: _Cursor[Token]
    config: MatchConfig | None = field(default_factory=MatchConfig)

    def parse_error(self, msg: str) -> ParseError:
        return ParseError(msg, token_index=self.cursor.idx - 1)

    def finalize(self) -> Bound:
        if len(self.cursor.peek_all()) > 0:
            raise self.parse_error("cannot bind with remainder")

        for p in (*self.spec.positionals, *self.spec.by_long.values()):
            if p.name in self.by_param:
                continue

            value = empty
            match p.shape, p.default:
                case _, d if d is not empty:
                    value = d
                case Flag(), _:
                    value = False
                case Opt(count=True), _:
                    value = 0
                case Arg(), _:
                    raise self.parse_error(f"missing required positional: {p.name}")
                case Opt(), _:
                    raise self.parse_error(f"missing required option: {p.name}")
            self.by_param[p.name] = value

        if (
            self.spec.variadic is not None
            and self.spec.variadic.name not in self.by_param
        ):
            self.by_param[self.spec.variadic.name] = ()

        return Bound(self.spec, self.by_param)


def walk(node: CommandTree, segments: Iterable[str]) -> tuple[CommandSpec, int]:
    deepest, at = None, 0
    if isinstance(node, Command):
        deepest = node.spec

    idx, segment = 0, ""
    for idx, segment in enumerate(segments):
        if (child := node.children.get(segment)) is None:
            if deepest is None:
                raise RouteError(f"Unknown segment '{segment}' at position {idx}")
            break

        node = child
        if isinstance(node, Command):
            deepest, at = node.spec, idx + 1

    if deepest is None:
        raise RouteError(f"'{segment}' terminated on a group at position {idx}")
    return deepest, at


def _produce(
    shape: ParamShape,
    value: str | bool | None,
    prior: Binding | None,
    *,
    negated: bool = False,
) -> Binding:
    match shape, negated:
        case Flag(tri_state=True), False if value is not None:
            return value
        case Flag(), _:
            return not negated
        case Opt(count=True), _:
            if isinstance(prior, int) and not isinstance(prior, bool):
                return prior + 1
            return 1
        case Opt(), _:
            assert value is not None
            return value
        case Arg(), _:
            assert value is not None
            if isinstance(prior, tuple):
                return prior + (value,)
            return value


def _consume_long(ctx: ParseContext, token: LongOpt | LongOptWithValue):
    negated = False
    if (param := ctx.spec.by_long.get(token.name)) is None:
        param, negated = ctx.spec.by_negation.get(token.name), True
        if param is None:
            raise ctx.parse_error(f"unknown option: {token.name}")

    value: str | bool | None = None

    match param.shape, token:
        case Flag(tri_state=False), LongOptWithValue(name, value):
            raise ctx.parse_error(
                f"invalid flag: {name} is a flag and doesn't take a value"
            )
        case _, LongOptWithValue(name, value) if negated:
            raise ctx.parse_error(f"invalid negation: {name} does not take a value")
        case (Opt(count=False), LongOpt(_)):
            if not isinstance(lookahead := ctx.cursor.peek(), Positional):
                raise ctx.parse_error("missing value")
            value = lookahead.value
            _ = next(ctx.cursor)

        case Flag(tri_state=True), LongOpt(_):
            value = True
            if isinstance(lookahead := ctx.cursor.peek(), Positional):
                value = lookahead.value
                _ = next(ctx.cursor)
        case (Opt(count=False), LongOptWithValue(_, value)) | (
            Flag(tri_state=True),
            LongOptWithValue(_, value),
        ):
            ...
        case (Opt(count=True), LongOpt(_)) | (Flag(tri_state=False), LongOpt(_)):
            ...
        case _:
            raise ctx.parse_error(f"unreachable: {param.shape}, {token}")
    ctx.by_param[param.name] = _produce(
        param.shape, value, ctx.by_param.get(param.name), negated=negated
    )


def _consume_short(ctx: ParseContext, chars: _Cursor[str]):
    for ch in chars:
        if (param := ctx.spec.by_short.get(ch)) is None:
            raise ctx.parse_error(f"unknown short option: {ch}")

        value: str | None = None
        if isinstance(param.shape, Opt) and not param.shape.count:
            rest: Sequence[str] = chars.peek_all()
            value = str.join("", rest) or None
            chars.advance(len(rest))

            if not value:
                if not isinstance(peeked := ctx.cursor.peek(), Positional):
                    raise ctx.parse_error("missing value")
                value = peeked.value
                _ = next(ctx.cursor)
        ctx.by_param[param.name] = _produce(
            param.shape, value, ctx.by_param.get(param.name), negated=False
        )


def _consume_positional(
    ctx: ParseContext,
    value: str,
    *,
    count: int,
) -> int:
    variadic = ctx.spec.variadic
    positionals = ctx.spec.positionals

    if count < len(positionals):
        param = positionals[count]
        ctx.by_param[param.name] = _produce(
            param.shape, value, ctx.by_param.get(param.name), negated=False
        )

        return count + 1
    elif variadic is not None:
        v = ctx.by_param.setdefault(variadic.name, tuple())
        ctx.by_param[variadic.name] = _produce(variadic.shape, value, v, negated=False)
        return count
    raise ctx.parse_error("unexpected positional")


def bind(tokens: list[Token], spec: CommandSpec) -> Bound:
    context = ParseContext(spec, dict(), _Cursor(tokens))

    pos_idx = 0
    positional = False
    for token in context.cursor:
        match token:
            case Separator():
                positional = True
            case LongOpt() | LongOptWithValue() if not positional:
                _consume_long(context, token)
            case ShortRun(chars) if not positional:
                _consume_short(context, _Cursor(chars))
            case Positional(value):
                pos_idx = _consume_positional(context, value, count=pos_idx)
            case _ if positional:
                raise context.parse_error(f"expected a positional, got a {type(token)}")
            case _:
                raise context.parse_error(f"unknown token {type(token)}")
    return context.finalize()


def parse(tokens: list[Token], tree: CommandTree) -> Bound:
    leading: list[Positional] = cast(
        list[Positional], list(takewhile(is_positional, tokens))
    )
    spec, n = walk(tree, (token.value for token in leading))
    print(spec, n)

    return bind(tokens[n:], spec)
