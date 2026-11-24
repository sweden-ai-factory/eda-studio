"""User-facing error type.

Raise ``UserError`` whenever an analysis cannot run because of the data or the
settings (not because of a bug). The server turns it into a friendly toast in
the UI with an optional hint on how to fix it.
"""


class UserError(Exception):
    def __init__(self, message: str, hint: str | None = None, status: int = 400):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.status = status


def require(condition: bool, message: str, hint: str | None = None) -> None:
    if not condition:
        raise UserError(message, hint)
