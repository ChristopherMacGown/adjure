from typing import final


@final
class ParseError(Exception):
    def __init__(self, message: str, token_index: int | None = None):
        super().__init__(message)

        self.message = message
        self.token_index = token_index


class ResolveError(Exception): ...


class RouteError(Exception): ...
