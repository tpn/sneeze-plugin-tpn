# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Host-selected serving adapters and process identity checks for local
programs."""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from .errors import LlmError

_import_lock = threading.RLock()


def load_adapter_module(definition):
    """Load a site-owned .py file or package entry point by absolute path.

    Only call this with an entry from the maintained host adapters table.
    Built-ins have no implementation field and return None. A package keeps
    its own import namespace so relative helpers need no sys.path changes.
    """
    if "implementation" not in definition:
        return None
    value = definition["implementation"]
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise LlmError(
            "invalid_adapter", "Adapter implementation needs an absolute path"
        )
    path = Path(value).resolve()
    if not path.is_file() or path.suffix != ".py":
        raise LlmError(
            "invalid_adapter",
            "Expected a Python file or package __init__.py",
            implementation=str(path),
        )
    name = "_sneeze_site_adapter_" + hashlib.sha256(bytes(path)).hexdigest()
    with _import_lock:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        # spec_from_file_location treats __init__.py as a package and gives
        # its children the same private namespace as the top-level module.
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            if not callable(getattr(module, "create_adapter", None)):
                raise TypeError("Missing factory")
        except (Exception, SystemExit) as exc:
            for key in tuple(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]
            raise LlmError(
                "invalid_adapter",
                "Cannot import adapter implementation or find create_adapter",
                implementation=str(path),
                reason=type(exc).__name__,
            ) from exc
        return module


def credential_value(reference):
    """Read the bearer credential from a file or environment variable; never
    log it."""
    if not reference:
        return None
    if isinstance(reference, dict) and len(reference) == 1:
        if reference.get("file"):
            try:
                value = (
                    Path(reference["file"]).expanduser().read_text().strip()
                )
            except OSError as exc:
                raise LlmError(
                    "missing_credential", "Cannot read credential file"
                ) from exc
        elif reference.get("env"):
            value = os.environ.get(reference["env"], "").strip()
        else:
            value = ""
        if value and "\n" not in value and "\r" not in value:
            return value
    raise LlmError(
        "missing_credential",
        "Bearer credential reference is unconfigured or empty",
    )


def process_identity(pid):
    """Identify a Linux process across PID reuse, ignoring exited zombies."""
    try:
        # comm (field 2) can contain spaces and closing parentheses.
        fields = (
            Path(f"/proc/{int(pid)}/stat")
            .read_text()
            .rsplit(")", 1)[1]
            .split()
        )
        if fields[0] in {"X", "Z"}:
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return {
            "pid": int(pid),
            "start_ticks": int(fields[19]),
            "boot_id": boot,
        }
    except (FileNotFoundError, ProcessLookupError):
        return None


def _owned_group_member(identity):
    """Recognize surviving workers when their original group leader exited."""
    if (
        not identity.get("launch_id")
        or identity["boot_id"]
        != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    ):
        return False
    marker = f"SNE_LLM_LAUNCH_ID={identity['launch_id']}".encode()
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if fields[0] in {"X", "Z"} or int(fields[2]) != identity["pid"]:
                continue
            if marker in (stat.parent / "environ").read_bytes().split(b"\0"):
                return True
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return False


def _expand(template, fields):
    """Replace known placeholders, preserving literal JSON, spaces and
    braces."""

    # Replace in one pass so values containing another placeholder stay
    # literal.
    def replacement(match):
        value = fields.get(match[1])
        if value is None:
            raise LlmError(
                "missing_setting",
                f"Configure the {{{match[1]}}} adapter setting",
            )
        if isinstance(value, (dict, list)):
            return json.dumps(value, separators=(",", ":"))
        return str(value)

    return re.sub(
        r"\{([A-Za-z_][A-Za-z_0-9]*)\}",
        replacement,
        template,
    )


class ExternalAdapter:
    """Run an operator-selected program in a dedicated local process group."""

    def __init__(self, definition, state_dir):
        self.definition = definition
        self.state_dir = state_dir

    def _argv(self, plan, *, help_mode=False):
        name = "native_help_argv" if help_mode else "argv"
        template = self.definition.get(name)
        if template is None and help_mode:
            template = [self.definition["argv"][0], "--help"]
        if (
            not isinstance(template, list)
            or not template
            or not all(isinstance(item, str) for item in template)
        ):
            raise LlmError(
                "invalid_adapter",
                f"Set adapter.{name} to a nonempty string array",
            )
        executable = shutil.which(os.path.expanduser(template[0]))
        if not executable:
            raise LlmError(
                "missing_executable",
                f"Adapter {name} executable is unavailable",
            )
        fields = {
            **plan["values"],
            "slot": plan["slot"],
            "profile_id": plan["profile_id"],
            "model_id": plan["model_id"],
            "model_path": plan["model"].get("path", ""),
            "endpoint": plan["endpoint"],
        }
        args = [_expand(arg, fields) for arg in template[1:]]
        if help_mode:
            return [executable, *args]
        return [
            executable,
            *plan["runtime_argv"],
            *args,
            *plan["native_argv"],
        ]

    def capabilities(self, profile_id, profile):
        """List controls with a configured launch argument placeholder."""
        placeholders = {
            name
            for token in self.definition.get("argv", [])[1:]
            for name in re.findall(r"\{([A-Za-z_][A-Za-z_0-9]*)\}", token)
        }
        if "endpoint" in placeholders:
            placeholders.update(("port", "listener"))
        settings = {
            "context",
            "concurrency",
            "gpu",
            "memory_utilization",
            "cpu_offload",
            "kv_dtype",
            "speculation",
            "loader",
            "listener",
            "port",
            "served_alias",
        }
        options = settings & placeholders
        options.update(
            (
                "engine",
                "readiness_timeout",
                "credential",
                "native_argv",
                "runtime_argv",
            )
        )
        return {
            "supported_options": sorted(options),
            "snapshot": False,
        }

    def preflight(self, plan):
        """Resolve the trusted executable and templates before replacing a
        workload."""
        if plan["values"]["snapshot"] == "require":
            raise LlmError(
                "unsupported_snapshot",
                "External programs do not implement Snapshot restore",
            )
        # A setting accepted by the parser must actually reach the program.
        env = self.definition.get("env", {})
        if not isinstance(env, dict) or not all(
            isinstance(k, str)
            and k
            and "=" not in k
            and "\0" not in k
            and isinstance(v, str)
            and "\0" not in v
            for k, v in env.items()
        ):
            raise LlmError(
                "invalid_adapter",
                "Set adapter.env to string environment values",
            )
        key = self.definition.get("credential_env")
        if key and (not isinstance(key, str) or "=" in key or "\0" in key):
            raise LlmError(
                "invalid_adapter", "Invalid credential environment name"
            )
        supported = self.capabilities(plan["profile_id"], plan["profile"])[
            "supported_options"
        ]
        for key, source in plan["sources"].items():
            if source == "cli" and key not in supported and key != "snapshot":
                raise LlmError(
                    "unsupported_option",
                    f"External adapter has no {{{key}}} argv placeholder",
                )
        return {"argv": self._argv(plan)}

    def start(self, plan):
        """Launch with no shell and a private log; return restart-resistant
        identity."""
        log_path = self.state_dir / "logs" / (plan["slot"] + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        argv = self._argv(plan)
        launch_id = uuid.uuid4().hex
        environment = dict(os.environ, **self.definition.get("env", {}))
        if key := self.definition.get("credential_env"):
            credential = credential_value(plan["credential"])
            if credential:
                environment[key] = credential
        environment["SNE_LLM_LAUNCH_ID"] = launch_id
        with os.fdopen(
            os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
            "wb",
        ) as log:
            proc = subprocess.Popen(
                argv,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        identity = process_identity(proc.pid)
        if not identity:
            # The unreaped child still reserves its PID as our session ID.
            # Stop any workers it forked before releasing that reservation.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise LlmError(
                "launch_failed", "External program exited during launch"
            )
        return {**identity, "log": str(log_path), "launch_id": launch_id}

    def observe(self, slot, identity):
        """Check boot ID and process start time; an endpoint alias never
        proves ownership."""
        if not identity or not identity.get("pid"):
            return None
        actual = process_identity(identity["pid"])
        if actual and all(
            identity.get(key) == value for key, value in actual.items()
        ):
            return identity
        if not actual and _owned_group_member(identity):
            return {**identity, "exited": True}
        return None

    def stop(self, slot, identity):
        """Terminate the identified process group, escalating after five
        seconds."""
        actual = self.observe(slot, identity)
        if not actual:
            return
        pid = actual["pid"]
        try:
            if not actual.get("exited") and os.getpgid(pid) != pid:
                raise LlmError(
                    "identity_changed", "Process group owner changed"
                )
            for sig in (signal.SIGTERM, signal.SIGKILL):
                os.killpg(pid, sig)
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    try:
                        os.waitpid(pid, os.WNOHANG)
                    except ChildProcessError:
                        pass
                    if not self.observe(slot, identity):
                        return
                    time.sleep(0.05)
        except ProcessLookupError:
            pass

    def logs(self, slot, identity, lines):
        """Read the last requested number of local log lines for this slot."""
        file = self.state_dir / "logs" / f"{slot}.log"
        if not file.exists():
            return ""
        with file.open(errors="replace") as stream:
            return "".join(deque(stream, maxlen=lines))

    def native_help(self, plan):
        """Run the configured help argv (default: trusted executable with
        --help)."""
        proc = subprocess.run(
            self._argv(plan, help_mode=True),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode:
            raise LlmError(
                "native_help_failed",
                "External help command exited unsuccessfully",
                exit_code=proc.returncode,
            )
        return proc.stdout

    def snapshot(self, action, plan, identity):
        """Report unsupported Snapshot operations for a generic external
        program."""
        if action == "status":
            return {"supported": False}
        raise LlmError(
            "unsupported_snapshot",
            "External programs do not implement Snapshot operations",
        )
