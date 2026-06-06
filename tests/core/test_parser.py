# pyright: reportAny=false,reportExplicitAny=false


import functools
from collections.abc import Iterable, Mapping
from inspect import Parameter, _ParameterKind  # pyright: ignore[reportPrivateUsage]
from typing import Any
from unittest.mock import MagicMock

from conftest import (  # pyright: ignore[reportImplicitRelativeImport]
    Case,
    category,
    raises,
    scenario,
)

from adjure.core.command_spec import (
    Arg,
    Command,
    CommandSpec,
    CommandTree,
    Flag,
    Group,
    Opt,
    ParameterSpec,
)
from adjure.core.parser import Bound, ParseError, RouteError, bind, parse, walk
from adjure.core.tokenizer import (
    LongOpt,
    LongOptWithValue,
    Positional,
    ShortRun,
    Token,
    tokenize,
)

SPEC_MOCK = MagicMock()


def make_spec(
    name: str, *params: ParameterSpec, injected: tuple[ParameterSpec, ...] = ()
) -> CommandSpec:
    return CommandSpec(
        name, SPEC_MOCK, params, injected, location=("<test>", 0), help=None
    )


def make_command_tree(name: str, *params: ParameterSpec, **children: CommandTree):
    return Command(make_spec(name, *params), children=children)


empty = Parameter.empty

route_error = raises(RouteError)
parse_error = raises(ParseError)
positional = category(Case[CommandSpec], "positional")
long_opt = category(Case[CommandSpec], "long-opt")
short_opt = category(Case[CommandSpec], "short-opt")
command = category(Case[CommandTree], "command")

pos = Positional
short = ShortRun
long = LongOpt
long_with_value = LongOptWithValue


spec_pos = functools.partial(
    ParameterSpec,
    kind=_ParameterKind.POSITIONAL_OR_KEYWORD,
    shape=Arg(),
    typ=str,
    default=empty,
    constraints=(),
)
spec_vari = functools.partial(
    ParameterSpec,
    kind=_ParameterKind.VAR_POSITIONAL,
    shape=Arg(),
    typ=str,
    default=empty,
    constraints=(),
)


def spec_long(name: str | None, flag: bool = False, tri_state: bool = False) -> ParameterSpec:
    shape = Opt(long=name)
    if flag:
        shape = Flag(long=name, tri_state=tri_state, negation=f"no-{name}")

    return ParameterSpec(
        name,
        kind=_ParameterKind.KEYWORD_ONLY,
        shape=shape,
        typ=str,
        default=empty,
        constraints=(),
    )


def spec_short(name: str, flag: bool = False, count: bool = False) -> ParameterSpec:
    shape = Opt(long=None, short=name, count=count)
    if flag:
        shape = Flag(long="", short=name)

    return ParameterSpec(
        name=name,
        kind=_ParameterKind.KEYWORD_ONLY,
        shape=shape,
        typ=str,
        default=empty,
        constraints=(),
    )


@scenario(
    #
    # positional cases
    #
    positional(
        make_spec("one-arg", spec_pos("x")), args=(pos("a"),), expected={"x": "a"}
    ),
    positional(
        make_spec("two-args", spec_pos("x"), spec_pos("y")),
        args=(pos("a"), pos("b")),
        expected={"x": "a", "y": "b"},
    ),
    positional(
        make_spec("too-many-positional-args", spec_pos("x"), spec_pos("y")),
        args=(pos("a"), pos("b"), pos("c")),
        raises=parse_error("unexpected positional"),
    ),
    positional(
        make_spec("variadic-empty-when-no-extras", spec_pos("x"), spec_vari("y")),
        args=(pos("a"),),
        expected={"x": "a", "y": ()},
    ),
    positional(
        make_spec("variadic-collect-extra", spec_pos("x"), spec_vari("y")),
        args=(pos("a"), pos("b"), pos("c")),
        expected={"x": "a", "y": ("b", "c")},
    ),
    positional(
        make_spec("variadic-only", spec_vari("x")),
        args=(pos("a"), pos("b"), pos("c")),
        expected={"x": ("a", "b", "c")},
    ),
    positional(
        make_spec("empty-variadic-only", spec_vari("x")),
        expected={"x": ()},
    ),
    #
    # long option cases
    #
    long_opt(
        make_spec("with-value", spec_long("option")),
        args=(long_with_value("option", "value"),),
        expected={"option": "value"},
    ),
    long_opt(
        make_spec("lookahead-captures-positional", spec_long("option")),
        args=(long("option"), pos("value")),
        expected={"option": "value"},
    ),
    long_opt(
        make_spec("missing-value", spec_long("option")),
        args=(long("option"), long("missing")),
        raises=parse_error("missing value"),
    ),
    long_opt(
        make_spec("option-at-end-of-stream", spec_pos("x"), spec_long("option")),
        args=(pos("a"), long("option")),
        raises=parse_error("missing value"),
    ),
    long_opt(
        make_spec("repeated-overwrites", spec_long("name")),
        args=(long_with_value("name", "a"), long("name"), pos("b")),
        expected={"name": "b"},
    ),
    long_opt(
        make_spec("tri-state-flag", spec_long("name", flag=True, tri_state=True)),
        args=(long_with_value("name", "bob"),),
        expected={"name": "bob"},
    ),
    long_opt(
        make_spec("tri-state-lookahead", spec_long("name", flag=True, tri_state=True)),
        args=(long("name"), pos("bob")),
        expected={"name": "bob"},
    ),
    long_opt(
        make_spec(
            "tri-state-flag-is-set", spec_long("name", flag=True, tri_state=True)
        ),
        args=(long("name"),),
        expected={"name": True},
    ),
    long_opt(
        make_spec("tri-state-negated", spec_long("name", flag=True, tri_state=True)),
        args=(long("no-name"),),
        expected={"name": False},
    ),
    #
    # short option cases
    #
    short_opt(
        make_spec("flag", spec_short("s", flag=True)),
        args=(short("s"),),
        expected={"s": True},
    ),
    short_opt(
        make_spec("count", spec_short("s", count=True)),
        args=(short("sss"),),
        expected={"s": 3},
    ),
    short_opt(
        make_spec("distinct", spec_short("r", flag=True), spec_short("f", flag=True)),
        args=(short("rf"),),
        expected={"r": True, "f": True},
    ),
    short_opt(
        make_spec("with-value", spec_short("s")),
        args=(short("svalue"),),
        expected={"s": "value"},
    ),
    short_opt(
        make_spec("lookahead-captures-value", spec_short("s")),
        args=(short("s"), pos("value")),
        expected={"s": "value"},
    ),
    short_opt(
        make_spec(
            "distinct-with-value",
            spec_short("r", flag=True),
            spec_short("f", flag=True),
            spec_short("o"),
        ),
        args=(short("rfofile"),),
        expected={"r": True, "f": True, "o": "file"},
    ),
    short_opt(
        make_spec("option-at-end-of-stream", spec_pos("x"), spec_short("s")),
        args=(pos("x"), short("s")),
        raises=parse_error("missing value"),
    ),
    short_opt(
        make_spec("unknown-option", spec_short("s")),
        args=(short("x"),),
        raises=parse_error("unknown short option: x"),
    ),
)
def test_bind(case: Case[CommandSpec]):
    spec: CommandSpec = case.subject
    tokens: list[Token] = list(case.args)

    with case.raises:
        assert bind(tokens, spec) == Bound(spec, case.expected)


@scenario(
    command(
        make_command_tree("no-segments"),
        args=[],
        expected=(make_spec("no-segments"), 0),
    ),
    command(
        make_command_tree("a", b=make_command_tree("b")),
        args=["b"],
        expected=(make_spec("b"), 1),
    ),
    command(
        Group(
            "nested",
            {"a": Group("a", {"b": make_command_tree("b")})},
        ),
        args=["a", "b"],
        expected=(make_spec("b"), 2),
    ),
)
def test_walk(case: Case[CommandTree]):
    node: CommandTree = case.subject
    segments: Iterable[str] = case.args
    with case.raises:
        assert walk(node, segments) == case.expected


def bound(spec: CommandSpec, **kwargs: Any) -> Bound:
    return Bound(spec, by_param=kwargs)


def group(
    children: Mapping[str, CommandTree], name: str | None = None, **kwargs: Any
) -> Case[CommandTree]:
    if name is None:
        name = "root"

    return Case(subject=Group(name, children), **kwargs)


@scenario(
    command(
        make_command_tree("no-segments"),
        label="empty",
        args=[],
        expected=Bound(make_spec("no-segments"), {}),
    ),
    group({"a": make_command_tree("a")}, args=["a"], expected=bound(make_spec("a"))),
    group(
        {"a": make_command_tree("a", b=make_command_tree("b"))},
        label="nested",
        args=["a", "b"],
        expected=bound(make_spec("b")),
    ),
    group(
        {"a": make_command_tree("a", spec_pos("x"))},
        label="node-with-positional-argument",
        args=["a", "x"],
        expected=bound(make_spec("a", spec_pos("x")), x="x"),
    ),
    group(
        {"a": make_command_tree("a")},
        label="invalid-value",
        args=["nope"],
        raises=route_error("Unknown segment 'nope' at position 0"),
    ),
    group(
        {"db": Group("migrate", {"migrate": make_command_tree("migrate")})},
        label="interleaved",
        args=["db", "--long-opt", "migrate"],
        raises=route_error("'db' terminated on a group at position 0"),
    ),
    group(
        {
            "db": make_command_tree(
                "db", spec_long("long-opt"), migrate=make_command_tree("migrate")
            )
        },
        label="nested-with-options",
        args=["db", "migrate"],
        expected=bound(make_spec("migrate")),
    ),
    group(
        {
            "db": make_command_tree(
                "db", spec_long("long-opt"), migrate=make_command_tree("migrate")
            )
        },
        label="front-only-routes-positional-as-values",
        args=["db", "--long-opt", "migrate"],
        expected=bound(
            make_spec("db", spec_long("long-opt")), **{"long-opt": "migrate"}
        ),
    ),
    group(
        {"a": Group("a", {"b": make_command_tree("b", spec_long("flag", flag=True))})},
        label="args-bind-to-deepest",
        args=["a", "b", "--flag"],
        expected=bound(make_spec("b", spec_long("flag", flag=True)), flag=True),
    ),
    group(
        {"a": make_command_tree("a", spec_pos("x"), spec_long("flag", flag=True))},
        label="leftovers-bind-as-command-spec",
        args=["a", "x", "--flag"],
        expected=bound(
            make_spec("a", spec_pos("x"), spec_long("flag", flag=True)),
            flag=True,
            x="x",
        ),
    ),
    group(
        {"a": make_command_tree("a", spec_pos("x"), spec_long("flag", flag=True))},
        label="leftovers-bind-as-command-spec",
        args=["a", "--flag", "x"],
        expected=bound(
            make_spec("a", spec_pos("x"), spec_long("flag", flag=True)),
            flag=True,
            x="x",
        ),
    ),
)
def test_parse(case: Case[CommandTree]):
    node: CommandTree = case.subject
    segments: Iterable[str] = case.args

    with case.raises:
        assert parse(tokenize(segments), tree=node) == case.expected
