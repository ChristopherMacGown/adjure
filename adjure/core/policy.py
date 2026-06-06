# pyright: reportAny=false,reportExplicitAny=false

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any, overload, override

from .error import ResolveError


class Context: ...


@dataclass(frozen=True, slots=True)
class Unset: ...

unset = Unset()
unspecified = Unset()

@dataclass
class Predicate[T](metaclass=ABCMeta):
    inner: T

    @overload
    def __and__[U](self, rhs: "Predicate[U]") -> "And[T, U]": ...

    @overload
    def __and__[U](self, rhs: "BasePolicy[U]") -> "BoundPolicy[T, U]": ...

    def __and__[U](
        self, rhs: "Predicate[U] | BasePolicy[U]"
    ) -> "And[T, U] | BoundPolicy[T, U]":
        if isinstance(rhs, BasePolicy):
            return rhs.__rand__(self)
        return And[T, U](self, rhs)

    def __or__[U](self, rhs: "Predicate[U]") -> "Or[T, U]":
        return Or[T, U](self, rhs)

    def __invert__(self) -> "Not[T]":
        return Not[T](self)

    @abstractmethod
    def __call__(self, *args, **kwargs) -> bool: ...


@dataclass
class Bool(Predicate[bool]):
    @override
    def __call__(self, *args, **kwargs) -> bool:
        return self.inner


Always = Bool(True)
Never = Bool(False)


class BasePolicy[U](metaclass=ABCMeta):
    def __rand__[T](self, lhs: Predicate[T]) -> "BoundPolicy[T, U]":
        return BoundPolicy(lhs, self)

    @abstractmethod
    def apply(self, *args, **kwargs) -> U: ...


@dataclass
class Policy[U](BasePolicy[U], metaclass=ABCMeta):
    inner: U


@dataclass
class BoundPolicy[T, U]:
    predicate: Predicate[T]
    binding: BasePolicy[U]

    def __or__(self, rhs: "BoundPolicy[Any, Any] | BasePolicy[Any]") -> "ChainPolicy":
        if isinstance(rhs, BasePolicy):
            rhs = Always & rhs
        return ChainPolicy(chain=[self, rhs])

    def __call__(self, *args, **kwargs) -> U | object:
        if self.predicate(*args, **kwargs):
            return self.binding.apply(*args, **kwargs)
        return unset


@dataclass
class ChainPolicy:
    chain: list[BoundPolicy[Any, Any]]

    def __or__(self, rhs: BoundPolicy[Any, Any] | Policy[Any]) -> "ChainPolicy":
        if isinstance(rhs, Policy):
            rhs = Always & rhs
        return ChainPolicy(chain=[*self.chain, rhs])

    def __call__(self, *args, **kwargs) -> Any:
        for policy in self.chain:
            if (result := policy(*args, **kwargs)) is not unset:
                return result
        raise ResolveError("chain terminated abruptly")


@dataclass
class Not[T](Predicate[Predicate[T]]):
    @override
    def __call__(self, *args, **kwargs) -> bool:
        return not self.inner(*args, **kwargs)


@dataclass
class Or[T, U](Predicate[Predicate[T]]):
    rhs: Predicate[U]

    @override
    def __call__(self, *args, **kwargs) -> bool:
        return self.inner(*args, **kwargs) or self.rhs(*args, **kwargs)


@dataclass
class And[T, U](Or[T, U]):
    @override
    def __call__(self, *args, **kwargs) -> bool:
        return self.inner(*args, **kwargs) and self.rhs(*args, **kwargs)


@dataclass
class Const[T](Policy[T]):
    @override
    def apply(self, *args, **kwargs) -> T:
        return self.inner
