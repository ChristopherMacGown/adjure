# pyright: reportAny=false,reportExplicitAny=false


import inspect
import re
import typing
from collections.abc import Callable
from dataclasses import asdict, dataclass
from inspect import Parameter, _ParameterKind  # pyright: ignore[reportPrivateUsage]
from types import NoneType, UnionType
from typing import Annotated, Any, Never, TypeAliasType, get_args, get_origin, override

from annotated_types import BaseMetadata as AnnotatedMetadata
from annotated_types import GroupedMetadata

from ..context import Context
from . import policy
from .command_spec import (
    Arg,
    CommandSpec,
    Flag,
    KebabCase,
    Opt,
    ParameterSpec,
    ParamShape,
)
from .error import ResolveError
from .policy import BasePolicy, Const, Policy, Predicate, unset, unspecified

type Constraint = AnnotatedMetadata | slice | re.Pattern[bytes] | re.Pattern[str]


@dataclass
class ResolveContext(policy.Context):
    param: Parameter
    base: UnionType | type | object
    default: Any | tuple[Any, ...]
    constraints: list[Constraint]
    foreign: list[Any]

    meta: ParamShape | None = None
    docstring: str | None = None


# Predicates


class Kind(Predicate[_ParameterKind]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return self.inner is ctx.param.kind


class NonBool:
    """An opaque marker for Typed that the parameter has at least one non-bool type"""


class Typed[T: type](Predicate[T]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        if self.inner is Any:
            return ctx.base is not unset

        members = get_args(ctx.base) or (ctx.base,)
        if self.inner is NonBool:
            return any(m not in [NoneType, bool] for m in members)
        return ctx.base is self.inner or self.inner in members


class Tagged[T: ParamShape](Predicate[type[T]]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return isinstance(ctx.meta, self.inner)


class DefaultIs[T](Predicate[T]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return ctx.default is self.inner


class HasAttr(Predicate[str]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return bool(getattr(ctx, self.inner, None))


class UseAttr(Policy[str]):
    @override
    def apply(self, ctx: ResolveContext) -> Any:
        return getattr(ctx, self.inner)


class HasMeta(Predicate[str]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return ctx.meta is not None and bool(getattr(ctx.meta, self.inner, None))


class MetaSet(Predicate[str]):
    @override
    def __call__(self, ctx: ResolveContext) -> bool:
        return (
            ctx.meta is not None
            and getattr(ctx.meta, self.inner, unspecified) is not unspecified
        )


class UseMeta(Policy[str]):
    @override
    def apply(self, ctx: ResolveContext) -> Any:
        return getattr(ctx.meta, self.inner)


class _KebabName(BasePolicy[str]):
    @override
    def apply(self, ctx: ResolveContext) -> str:
        return to_kebab_case(ctx.param.name)


KebabName = _KebabName()


class Reject(Policy[str]):
    @override
    def apply(self, ctx: ResolveContext) -> Never:
        raise ResolveError(self.inner.format(param=ctx.param))


class AutoNegate(BasePolicy[str]):
    @override
    def apply(self, ctx: ResolveContext) -> str:
        return f"no-{to_kebab_case(ctx.param.name)}"


class Accept[T: Arg | Opt | Flag](Policy[type[T]]):
    @override
    def apply(self, ctx: ResolveContext) -> ParamShape:  # pyright: ignore[reportIncompatibleMethodOverride]
        if self.inner is Flag:
            return Flag(
                long=long(ctx),
                short=short(ctx),
                tri_state=tri_state(ctx),
                negation=negation(ctx),
                help=help_(ctx),
            )
        elif self.inner is Opt:
            return Opt(
                long=long(ctx), short=short(ctx), count=count(ctx), help=help_(ctx)
            )
        elif self.inner is Arg:
            return Arg(help=help_(ctx))
        raise ResolveError(f"unknown ParamShape: '{self.inner}'")


#
# ParameterKind predicates
#
is_keyword = Kind(Parameter.KEYWORD_ONLY)
is_positional = Kind(Parameter.POSITIONAL_ONLY)
is_positional_keyword = Kind(Parameter.POSITIONAL_OR_KEYWORD)
is_var_positional = Kind(Parameter.VAR_POSITIONAL)
is_var_keyword = Kind(Parameter.VAR_KEYWORD)

reject_untyped = ~Typed[Any](Any) & Reject("untyped parameter '{param.name}'")
reject_var_keyword = is_var_keyword & Reject("commands do not accept **kwargs")

#
# Shape field derivers:
#
long = (HasMeta("long") & UseMeta("long") | (~HasMeta("short") & KebabName)) | Const(
    None
)
short = HasMeta("short") & UseMeta("short") | Const(None)
count = HasMeta("count") & UseMeta("count") | Const(False)
help_ = HasMeta("help") & UseMeta("help") | Const(None)
tri_state = (
    HasMeta("tri_state") & UseMeta("tri_state")
    | (Typed(NonBool) & Typed(bool)) & Const(True)
    | Const(False)
)
negation = (
    (MetaSet("negation") & UseMeta("negation"))
    | (Typed(bool) & DefaultIs(True)) & AutoNegate()
    | Const(None)
)


#
# Shape
#
arg = (
    is_positional | is_var_positional | (is_positional_keyword & ~Typed(bool))
) & Accept(Arg)
flag = (is_positional_keyword | is_keyword) & Typed(bool) & Accept(Flag)
opt = (is_keyword & ~Typed(bool)) & Accept(Opt)
to_shape = (
    Tagged(Arg) & Accept(Arg)
    | Tagged(Flag) & Accept(Flag)
    | Tagged(Opt) & Accept(Opt)
    | arg
    | flag
    | opt
)


def to_kebab_case(s: str) -> KebabCase:
    return s.replace("_", "-")


def unpack_annotations(
    hint: typing.Any,
) -> tuple[UnionType | type, ParamShape | None, list[Any]]:
    def _extract_meta(annotations: list[Any]) -> ParamShape | None:
        candidates = [a for a in annotations if isinstance(a, (Arg, Flag, Opt))]
        match candidates:
            case []:
                return None
            case [meta]:
                return meta
            case [first, *rest]:
                first = type(first)
                if not all(type(c) is first for c in rest):
                    raise ResolveError("multiple param shape meta")
                return rest[-1]
            case _:
                raise Exception("unreachable!?")

    if isinstance(hint, TypeAliasType):
        hint = hint.__value__

    annotations = [hint]
    if get_origin(hint) is Annotated:
        annotations = get_args(hint)
    base, *annotations = annotations
    meta = _extract_meta(annotations)

    return base, meta, annotations


def unpack_constraints(annotations: list[Any]) -> tuple[list[Constraint], list[Any]]:
    constraints: list[Constraint] = []
    foreign: list[Any] = []

    for annotation in annotations:
        items = [annotation]
        if isinstance(annotation, GroupedMetadata):
            items = list(annotation)

        for anno in items:
            match anno:
                case AnnotatedMetadata() | re.Pattern() | slice():
                    constraints.append(anno)
                case _:
                    foreign.append(anno)
    return constraints, foreign


def _param_to_paramspec(
    param: Parameter, *, docstring: str | None = None, **hints: typing.Any
) -> ParameterSpec:
    base, meta, annotations = unpack_annotations(hints.get(param.name, unset))
    constraints, foreign = unpack_constraints(annotations)

    ctx = ResolveContext(
        param,
        base,
        param.default,
        constraints,
        foreign=foreign,
        meta=meta,
        docstring=docstring,
    )

    _ = reject_untyped(ctx)
    _ = reject_var_keyword(ctx)

    assert base is not unset

    default = param.default
    if is_var_positional(ctx):
        default = tuple()

    return ParameterSpec(
        param.name,
        param.kind,
        shape=to_shape(ctx),
        typ=base,
        default=default,
        constraints=tuple(constraints),
    )


def is_injectable(p: ParameterSpec) -> bool:
    if get_origin(p.typ) is UnionType:
        return all(
            isinstance(t, type) and issubclass(t, Context) or t is NoneType
            for t in get_args(p.typ)
        )
    else:
        return isinstance(p.typ, type) and issubclass(p.typ, Context)


def resolve[**P, T](fn: Callable[P, T]) -> CommandSpec:
    fn = inspect.unwrap(fn)
    if not inspect.isfunction(fn):
        raise ResolveError(f"resolve takes a function, got an '{type(fn)}'")

    sig = inspect.signature(fn)
    type_hints = typing.get_type_hints(fn, include_extras=True)
    loc = fn.__code__.co_filename, fn.__code__.co_firstlineno

    seen_variadic: ParameterSpec | None = None
    params: list[ParameterSpec] = []
    injected: list[ParameterSpec] = []

    for p in sig.parameters.values():
        param = _param_to_paramspec(p, docstring=fn.__doc__, **type_hints)

        if param.kind is Parameter.VAR_POSITIONAL:
            seen_variadic = param

        if (
            seen_variadic
            and param is not seen_variadic
            and isinstance(param.shape, Arg)
        ):
            raise ResolveError("positional after variadic")
        (params, injected)[is_injectable(param)].append(param)

    return CommandSpec(
        to_kebab_case(fn.__name__),
        fn,
        tuple(params),
        tuple(injected),
        loc,
        help=fn.__doc__
    )
