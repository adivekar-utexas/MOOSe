"""Shared Morphic CLI adapters for the existing command-line spellings."""
import json
import sys
from typing import ClassVar

from morphic import Typed
from pydantic_settings import SettingsConfigDict


class CommandArgs(Typed):
    model_config = SettingsConfigDict(cli_enforce_required=True, cli_exit_on_error=True)
    command: ClassVar[str]
    list_options: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def parse_cli_args(cls, argv=None, **kwargs):
        arguments = list(sys.argv[1:] if argv is None else argv)
        if arguments and arguments[0] == cls.command:
            arguments = arguments[1:]
        # Settings lists accept JSON/repeated flags, but argparse historically
        # accepted space-separated values too. Preserve those tokens verbatim.
        normalized = []
        index = 0
        while index < len(arguments):
            token = arguments[index]
            option, separator, value = token.partition("=")
            if option in cls.list_options:
                values = [value] if separator else []
                index += 1
                while index < len(arguments) and not arguments[index].startswith("--") and arguments[index] not in ("-h",):
                    values.append(arguments[index])
                    index += 1
                if not values:
                    raise ValueError(f"{option} requires at least one value")
                values = cls.normalize_list(option, values)
                normalized.extend([option, json.dumps(values)])
            else:
                normalized.append(token)
                index += 1
        return super().parse_cli_args(normalized, **kwargs)

    @classmethod
    def normalize_list(cls, option, values):
        return values


def run_command(schema, handler, argv=None):
    try:
        handler(schema.parse_cli_args(argv))
    except (OSError, ValueError) as exc:
        print(f"promptmoo {schema.command}: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    return 0
