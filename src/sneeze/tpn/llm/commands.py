# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Sneeze discovery and the boundary with its optparse dispatcher."""

from sneeze.commandinvariant import InvariantAwareCommand
from sneeze.invariant import BoolInvariant, StringInvariant

from .cli import COMMANDS, HOST_HELP, JSON_HELP


class Llm(InvariantAwareCommand):
    """Inventory and operate this host's local model servers."""

    _usage_ = (
        "%prog [--host-config FILE] COMMAND [OPTIONS] [-- NATIVE_ARG ...]"
    )
    _description_ = (
        "Manage local model servers. Commands: "
        + ", ".join(COMMANDS)
        + ". Run 'sne llm COMMAND --help' for options or 'sne llm help' "
        "for the full command index. Sneeze logs the raw command line. "
        "Supply API keys by file or environment reference and private "
        "requests with --body-file FILE or --body-file -."
    )
    _vargc_ = True
    _conf_ = False
    _log_level_ = False
    _disable_interspersed_args_ = True

    class HostConfigArg(StringInvariant):
        _arg = "--host-config"
        _help = HOST_HELP
        _mandatory = False

    class JsonArg(BoolInvariant):
        _arg = "--json"
        _help = JSON_HELP
        _mandatory = False
        _default = None

    def run(self):
        from .cli import main

        main(self.args, self.options.host_config, self.options.json)
