"""Shared argument parsing for CLI commands, without loading the model stack."""
import sys
from typing import Callable, ClassVar, List, Optional, Sequence, Type, TypeVar

from morphic import Typed
from pydantic_settings import SettingsConfigDict

from . import COMMANDS
from ._help import show_help, wants_help


class CommandArgs(Typed):
    model_config = SettingsConfigDict(cli_enforce_required=True, cli_exit_on_error=True, cli_kebab_case=True)
    command: ClassVar[str] = ""


_CommandArgs = TypeVar("_CommandArgs", bound=CommandArgs)


def run_command(
    *,
    schema: Type[_CommandArgs],
    handler: Callable[[_CommandArgs], object],
    argv: Optional[Sequence[str]],
    help_schema: Optional[Type[Typed]] = None,
    usage: Optional[str] = None,
) -> int:
    """Run a typed CLI handler; report filesystem or argument errors on stderr."""
    arguments: List[str] = list(sys.argv[1:] if argv is None else argv)
    if wants_help(arguments):
        show_help(
            schema=schema if help_schema is None else help_schema,
            command=schema.command, description=COMMANDS[schema.command][1],
            usage=(usage if usage is not None
                   else f"moose {schema.command} [options]\n       moose {schema.command} --help"),
        )
    try:
        handler(schema.parse_cli_args(arguments))
    except (OSError, ValueError, KeyError) as exc:
        print(f"moose {schema.command}: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    return 0
