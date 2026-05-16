from collections.abc import Callable

import pytest
from _pytest.mark import ParameterSet

from adjure.kernel.tokenizer import (
    LongOpt,
    LongOptWithValue,
    Positional,
    Separator,
    ShortRun,
    Token,
    tokenize,
)


def category(name: str) -> Callable[..., ParameterSet]:
    def param(*values: object, id: str) -> ParameterSet:
        return pytest.param(*values, id=f"{name}/{id}")

    return param


long_form = category("long-form")
positional = category("positional")
separator = category("separator")
short_form = category("short-form")
trivial = category("trivial")


@pytest.mark.parametrize(
    "args,expected",
    [
        #
        #  Trivial test cases
        #
        trivial([], [], id="empty"),
        trivial([""], [Positional("")], id="empty-string"),
        trivial(["build"], [Positional("build")], id="bare-word"),
        #
        #  Long form test cases
        #
        long_form(["--verbose"], [LongOpt("verbose")], id="bare"),
        long_form(["--config-path"], [LongOpt("config-path")], id="kebab"),
        long_form(["--a", "--b"], [LongOpt("a"), LongOpt("b")], id="multiple"),
        long_form(["---foo"], [LongOpt("-foo")], id="extra-dash"),
        long_form(
            ["--name=foo"], [LongOptWithValue("name", "foo")], id="accepts-value"
        ),
        long_form(
            ["--name="], [LongOptWithValue("name", "")], id="accepts-empty-value"
        ),
        long_form(
            ["--config=a=b=c"],
            [LongOptWithValue("config", "a=b=c")],
            id="respects-multi-equals",
        ),
        long_form(
            ["--config=--verbose"],
            [LongOptWithValue("config", "--verbose")],
            id="flag-literal-escape-hatch",
        ),
        long_form(
            ["--config=-5"],
            [LongOptWithValue("config", "-5")],
            id="value-is-negative-number",
        ),
        long_form(
            ["--=value"], [LongOptWithValue("", "value")], id="degenerate-option-name"
        ),
        #
        #  Short form test cases
        #
        short_form(["-v"], [ShortRun("v")], id="bare"),
        short_form(["-A"], [ShortRun("A")], id="uppercase"),
        short_form(["-vvv"], [ShortRun("vvv")], id="stacked-repeated"),
        short_form(["-rfof"], [ShortRun("rfof")], id="stacked-distinct"),
        short_form(["-ofile"], [ShortRun("ofile")], id="ambiguous-option"),
        #
        #  Positional test cases
        #
        positional(["-"], [Positional("-")], id="bare-dash"),
        positional(["-5"], [Positional("-5")], id="negative-int"),
        positional(["-0.3"], [Positional("-0.3")], id="negative-float"),
        positional(["-5abc"], [Positional("-5abc")], id="first-char-digit"),
        positional(["="], [Positional("=")], id="raw-equals"),
        positional(["key=value"], [Positional("key=value")], id="looks-like-an-option"),
        positional(["foo bar"], [Positional("foo bar")], id="shell-quoted"),
        #
        #  Separator test cases
        #
        separator(["--"], [Separator()], id="pointless-separator"),
        separator(["--", "--"], [Separator(), Positional("--")], id="extra-separator"),
        separator(["foo", "--"], [Positional("foo"), Separator()], id="trailing"),
        separator(["--", ""], [Separator(), Positional("")], id="empty-string-after"),
        separator(
            ["--", "--long"],
            [Separator(), Positional("--long")],
            id="long-is-positional",
        ),
        separator(
            ["--", "--long=value"],
            [Separator(), Positional("--long=value")],
            id="long-with-value-is-positional",
        ),
        separator(
            ["--", "-"], [Separator(), Positional("-")], id="bare-dash-is-positional"
        ),
        separator(
            ["--", "-vvv"],
            [Separator(), Positional("-vvv")],
            id="short-run-is-positional",
        ),
        separator(
            ["--verbose", "--", "foo"],
            [LongOpt("verbose"), Separator(), Positional("foo")],
            id="after-long-flag",
        ),
        separator(
            ["-v", "--", "-x"],
            [ShortRun("v"), Separator(), Positional("-x")],
            id="after-short-run",
        ),
        separator(
            ["--name=value", "--", "--name=value"],
            [
                LongOptWithValue("name", "value"),
                Separator(),
                Positional("--name=value"),
            ],
            id="after-long-with-value",
        ),
        separator(
            ["build", "-v", "--config=foo", "--", "-x", "--y", "z"],
            [
                Positional("build"),
                ShortRun("v"),
                LongOptWithValue("config", "foo"),
                Separator(),
                Positional("-x"),
                Positional("--y"),
                Positional("z"),
            ],
            id="mixed-stream",
        ),
    ],
)
def test_tokenize(args: list[str], expected: list[Token]):
    assert expected == tokenize(args)
