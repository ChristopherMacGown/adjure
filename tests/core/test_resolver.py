# pyright: reportAny=false,reportExplicitAny=false

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from ipaddress import IPv4Address
from pathlib import Path
from textwrap import dedent
from types import FunctionType
from typing import Any
from unittest.mock import MagicMock

import pytest
from annotated_types import Ge, Le, MaxLen, MinLen

from adjure.context import Context
from adjure.core.command_spec import (
    Arg,
    CommandSpec,
    Flag,
    Kind,
    Opt,
    ParameterSpec,
    ParamShape,
)
from adjure.core.error import ResolveError
from adjure.core.resolver import Constraint, resolve, to_kebab_case
from tests.conftest import A, Case, Color, category, raises, scenario

SPEC_MOCK = MagicMock()


def to_snake_case(s: str) -> str:
    return s.replace("-", "_")


@dataclass
class Spec:
    arguments: str
    name: str


def spec(
    kind: Kind,
    *,
    default: Any = inspect._empty,  # pyright: ignore[reportPrivateUsage]
) -> Callable[..., ParameterSpec]:
    def _(
        name: str,
        shape: ParamShape,
        typ: Any,
        *,
        default: Any = default,
        constraints: tuple[Constraint, ...] | None = None,
    ):
        return ParameterSpec(name, kind, shape, typ, default, constraints or tuple())

    return _


resolve_error = raises(ResolveError)


def untyped(s: str):
    return resolve_error(f"untyped parameter '{s}'")


kw = category(Case[Spec], name="keyword")
po = category(Case[Spec], name="positional")
pk = category(Case[Spec], name="positional-kw")
var = category(Case[Spec], name="variadic")
combined = category(Case[Spec], name="combined")

kw_only = spec(inspect.Parameter.KEYWORD_ONLY)
pos_only = spec(inspect.Parameter.POSITIONAL_ONLY)
pos = spec(inspect.Parameter.POSITIONAL_OR_KEYWORD)
variadic = spec(inspect.Parameter.VAR_POSITIONAL, default=())


def inject(spec: tuple[str, str], params: list[str], injected: list[str]) -> Case[Spec]:
    return Case(Spec(*spec), expected=[params, injected])


@pytest.fixture
def compile():
    def _compile(spec: Spec) -> Callable[..., Any]:
        namespace: dict[str, Callable[..., Any]] = {}
        name = to_snake_case(spec.name or "f")
        source = f"""
        import enum

        from decimal import Decimal
        from ipaddress import IPv4Address
        from pathlib import Path
        from typing import Annotated
        from annotated_types import Ge, Le, MinLen, MaxLen, Interval

        from adjure.context import Context
        from adjure.core.command_spec import Arg, Flag, Opt

        from tests.conftest import B, Color, TestContext
        
        
        def {name}({spec.arguments}): ...
        """

        exec(dedent(source), {}, namespace)
        if not isinstance((fn := namespace[name]), FunctionType):
            raise TypeError("not a function")
        return fn

    return _compile


@scenario(
    # Keyword only
    kw(Spec("*, x: str", "is-opt"), expected=(kw_only("x", Opt(long="x"), str),)),
    kw(
        Spec('*, verbose: Annotated[bool, Flag(short="v")]', "meta-annotation-merged"),
        expected=(kw_only("verbose", Flag(short="v", negation=None), bool),),
    ),
    kw(
        Spec("*, out: str | bool", "tri-state-is-flag"),
        expected=(
            kw_only("out", Flag("out", tri_state=True, negation=None), str | bool),
        ),
    ),
    kw(Spec("*, n: int", "int"), expected=(kw_only("n", Opt(long="n"), int),)),
    kw(
        Spec("*, ratio: float", "float"),
        expected=(kw_only("ratio", Opt(long="ratio"), float),),
    ),
    kw(
        Spec("*, amount: Decimal", "decimal"),
        expected=(kw_only("amount", Opt(long="amount"), Decimal),),
    ),
    kw(
        Spec("*, addr: IPv4Address", "ipv4"),
        expected=(kw_only("addr", Opt(long="addr"), IPv4Address),),
    ),
    kw(
        Spec("*, mode: Color", "enum"),
        expected=(kw_only("mode", Opt(long="mode"), Color),),
    ),
    kw(
        Spec("*, v: bool", "bool-is-flag"),
        expected=(kw_only("v", Flag(long="v", negation=None), bool),),
    ),
    kw(
        Spec("*, n: Annotated[int, Opt(short='n')]", "annotated-opt"),
        expected=(kw_only("n", Opt(short="n"), int),),
    ),
    kw(
        Spec("*, x: Annotated[Path, Arg(help='A'), Arg(help='B')]", "last-meta-wins"),
        expected=(kw_only("x", Arg(help="B"), Path),),
    ),
    kw(
        Spec("*, b: B", "flatten-last-wins"),
        expected=(kw_only("b", Opt(short="B"), A),),
    ),
    kw(
        Spec("*, x: Annotated[str, MinLen(1), MaxLen(64)]", "constraints"),
        expected=(kw_only("x", Opt("x"), str, constraints=(MinLen(1), MaxLen(64))),),
    ),
    kw(Spec("*, x", "untyped-is-disallowed"), raises=untyped("x")),
    kw(Spec("**opts", "untyped-disallowed"), raises=untyped("opts")),
    kw(
        Spec("**kwargs: int", "kwargs-is-disallowed"),
        raises=resolve_error(r"commands do not accept \*\*kwargs"),
    ),
    # Positional only
    po(Spec("x: int, /", "non-bool-is-arg"), expected=(pos_only("x", Arg(), int),)),
    po(Spec("x: bool, /", "bool-is-arg"), expected=(pos_only("x", Arg(), bool),)),
    po(
        Spec("x: Path, /", "non-builtin-is-arg"), expected=(pos_only("x", Arg(), Path),)
    ),
    po(
        Spec("x: Annotated[bool, Flag('-x')], /", "flag-auto-short"),
        expected=(pos_only("x", Flag(short="x", negation=None), bool),),
    ),
    po(
        Spec("x: Annotated[bool, Flag('--x')], /", "flag-auto-long"),
        expected=(pos_only("x", Flag(long="x", negation=None), bool),),
    ),
    po(
        Spec("x: Annotated[bool, Opt('-x')], /", "opt-auto-short"),
        expected=(pos_only("x", Opt(short="x"), bool),),
    ),
    po(
        Spec("x: Annotated[bool, Opt('--x')], /", "opt-auto-long"),
        expected=(pos_only("x", Opt(long="x"), bool),),
    ),
    po(
        Spec("x: Annotated[bool, Flag()] = True, /", "bool-auto-negated"),
        expected=(pos_only("x", Flag(long="x", negation="no-x"), bool, default=True),),
    ),
    po(
        Spec("x: Annotated[bool, Flag(negation='no-x')], /", "bool-negated"),
        expected=(pos_only("x", Flag(long="x", negation="no-x"), bool),),
    ),
    po(
        Spec("path: Annotated[Path, Arg(help='src')], /", "annotated-path"),
        expected=(pos_only("path", Arg(help="src"), Path),),
    ),
    po(
        Spec("x: Annotated[Path, Arg(help='A'), Arg(help='B')], /", "last-meta-wins"),
        expected=(pos_only("x", Arg(help="B"), Path),),
    ),
    po(
        Spec("context: Context, /", "context-is-injected"),
        expected=(),
        extra=dict(injected=(pos_only("context", Arg(), Context),)),
    ),
    po(
        Spec("b: B, /", "flatten-last-wins"),
        expected=(pos_only("b", Opt(short="B"), A),),
    ),
    po(
        Spec("x: Annotated[int, Ge(0), Le(10)], /", "constraints"),
        expected=(pos_only("x", Arg(), int, constraints=(Ge(0), Le(10))),),
    ),
    po(
        Spec("x: Annotated[int, Interval(ge=0, le=9)], /", "grouped-constraints"),
        expected=(pos_only("x", Arg(), int, constraints=(Ge(0), Le(9))),),
    ),
    po(
        Spec("x: Annotated[int, Ge(0), bool], /", "constraints-with-foreign"),
        expected=(pos_only("x", Arg(), int, constraints=(Ge(0),)),),
    ),
    po(Spec("x", "untyped-is-disallowed"), raises=untyped("x")),
    # Positional or Keyword
    pk(
        Spec("x: bool", "bool-is-flag"),
        expected=(pos("x", Flag(long="x", negation=None), bool),),
    ),
    pk(
        Spec("x: Annotated[bool, Flag('-x')]", "flag-auto-short"),
        expected=(pos("x", Flag(short="x", negation=None), bool),),
    ),
    pk(
        Spec("x: Annotated[bool, Flag('--x')]", "flag-auto-long"),
        expected=(pos("x", Flag(long="x", negation=None), bool),),
    ),
    pk(
        Spec("x: Annotated[bool, Opt('-x')]", "opt-auto-short"),
        expected=(pos("x", Opt(short="x"), bool),),
    ),
    pk(
        Spec("x: Annotated[bool, Opt('--x')]", "opt-auto-long"),
        expected=(pos("x", Opt(long="x"), bool),),
    ),
    pk(
        Spec("x: bool = True", "bool-auto-negated"),
        expected=(pos("x", Flag(long="x", negation="no-x"), bool, default=True),),
    ),
    pk(
        Spec("x: Annotated[bool, Flag(negation='no-x')]", "bool-negation-explicit"),
        expected=(pos("x", Flag(long="x", negation="no-x"), bool),),
    ),
    pk(
        Spec("x: Annotated[bool, Flag(negation=None)] = True", "bool-negation-disabled"),
        expected=(pos("x", Flag(long="x", negation=None), bool, default=True),),
    ),
    pk(Spec("x: int", "non-bool-is-arg"), expected=(pos("x", Arg(), int),)),
    pk(
        Spec("b: B", "flatten-last-wins"),
        expected=(pos("b", Opt(short="B"), A),),
    ),
    pk(
        Spec("x: Annotated[str, MinLen(1), MaxLen(64)]", "constraints"),
        expected=(pos("x", Arg(), str, constraints=(MinLen(1), MaxLen(64))),),
    ),
    pk(
        Spec("x: Annotated[int, Opt('n'), Ge(0), Le(10)]", "constraints-opt"),
        expected=(pos("x", Opt("n"), int, constraints=(Ge(0), Le(10))),),
    ),
    pk(
        Spec("path: Annotated[Path, Arg(help='src')]", "annotated-path"),
        expected=(pos("path", Arg(help="src"), Path),),
    ),
    pk(
        Spec("x: Annotated[Path, Arg(help='A'), Arg(help='B')]", "last-meta-wins"),
        expected=(pos("x", Arg(help="B"), Path),),
    ),
    pk(
        Spec("context: Context", "context-is-injected"),
        expected=(),
        extra=dict(injected=(pos("context", Arg(), Context),)),
    ),
    pk(Spec("p: Path", "non-builtin-is-arg"), expected=(pos("p", Arg(), Path),)),
    pk(Spec("x", "untyped-is-disallowed"), raises=untyped("x")),
    # variadic
    var(
        Spec("*paths: Path", "is-arg"),
        expected=(variadic("paths", Arg(), Path),),
    ),
    var(
        Spec("*x: Annotated[bool, Flag(negation='no-x')]", "bool-negated"),
        expected=(variadic("x", Flag(long="x", negation="no-x"), bool, default=()),),
    ),
    var(
        Spec("*flags: bool", "is-still-arg"), expected=(variadic("flags", Arg(), bool),)
    ),
    var(
        Spec("*context: Context", "context-is-injected"),
        expected=(),
        extra=dict(injected=(variadic("context", Arg(), Context),)),
    ),
    var(
        Spec("*variadic: int, bad: Annotated[int, Arg()]", "positional-after-variadic"),
        raises=resolve_error("positional after variadic"),
    ),
    combined(
        Spec("a: int, /, b: str, *c: bool, d: float", "good"),
        expected=(
            pos_only("a", Arg(), int),
            pos("b", Arg(), str),
            variadic("c", Arg(), bool),
            kw_only("d", Opt("d"), float),
        ),
    ),
    combined(
        Spec("x: int, *, x_: str", "trailing-underscore"),
        expected=(pos("x", Arg(), int), kw_only("x_", Opt(long="x-"), str)),
    ),
    combined(Spec("", "degenerate-no-args"), expected=()),
    combined(
        Spec("context: Context, x: int", "context-is-injected"),
        expected=(pos("x", Arg(), int),),
        extra=dict(injected=(pos("context", Arg(), Context),)),
    ),
)
def test_resolve(case: Case[Spec], compile: Callable[..., Any]):
    fn = compile(case.subject)
    loc: tuple[str, int] = fn.__code__.co_filename, fn.__code__.co_firstlineno
    expected = CommandSpec(
        to_kebab_case(case.subject.name),
        fn,
        case.expected or (),
        case.extra.get("injected", ()),
        location=loc,
        help=None,
    )

    with case.raises:
        assert resolve(fn) == expected


@scenario(
    inject(("x: int", "no-context"), ["x"], []),
    inject(("c: Context", "only-context"), [], ["c"]),
    inject(("ctx: Context, x: int", "by-type"), ["x"], ["ctx"]),
    inject(("c: Context, x: int", "name-independent"), ["x"], ["c"]),
    inject(("ctx: TestContext, x: int", "subclass-injected"), ["x"], ["ctx"]),
    inject(("a: Context, b: Context", "multiple-contexts"), [], ["a", "b"]),
    inject(
        ("ctx: Annotated[Context, Opt(short='c')], x: int", "annotated-still-injected"),
        ["x"],
        ["ctx"],
    ),
    inject(
        ("ctx: Context = None, x: int = 0", "with-noncontext-default"),
        ["x"],
        ["ctx"],
    ),
    inject(
        ("ctx: Context | None, x: int = 0", "context-optional"),
        ["x"],
        ["ctx"],
    ),
    inject(("ctx: Context | int, x: int", "context-union-type"), ["ctx", "x"], []),
    inject(
        ("ctx: Context | int, x: list[int]", "context-union-generic-member"),
        ["ctx", "x"],
        [],
    ),
)
def test_context_injection(case: Case[Spec], compile: Callable[..., Any]):
    params, injected = case.expected

    spec = resolve(compile(case.subject))

    assert [p.name for p in spec.params] == params
    assert [p.name for p in spec.injected] == injected
