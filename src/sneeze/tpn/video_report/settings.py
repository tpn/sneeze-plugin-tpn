"""Resolve CLI, environment and local TOML without persisting actions."""

import ipaddress
import os
import re
import shutil
import socket
import tomllib
from dataclasses import dataclass
from pathlib import Path

from sneeze.config import SNEEZE_CONF_DIR, SNEEZE_DATA_DIR

PREFIX = "SNE_VIDEO_REPORT_"


@dataclass(frozen=True)
class Settings:
    reports_dir: str = str(Path(SNEEZE_DATA_DIR) / "video-report" / "reports")
    cloud: str = "ask"
    jobs: int = 2
    discovery_jobs: int = 4
    download_jobs: int = 2
    probe_all: bool = False
    tls: bool = True
    host: str = "0.0.0.0"
    public_host: str = socket.gethostname()
    port: int = 443
    cert: str = ""
    key: str = ""
    tls_passphrase_file: str = ""
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    exiftool: str = "auto"


def settings(options):
    filename = options.get("config") or os.getenv(PREFIX + "CONFIG")
    path = (
        Path(filename).expanduser()
        if filename
        else Path(SNEEZE_CONF_DIR) / "video-report.toml"
    )
    config = {}
    if filename or path.exists():
        with path.open("rb") as fp:
            config = tomllib.load(fp)
    defaults = vars(Settings())
    if extra := config.keys() - defaults.keys():
        raise ValueError(f"Unknown video-report setting: {sorted(extra)[0]}")
    result = {}
    for name, default in defaults.items():
        value = options.get(name)
        if isinstance(default, bool):
            # Sneeze represents an absent BoolInvariant as False.
            if options.get("no_" + name):
                if value:
                    raise ValueError(f"Conflicting options for {name}")
                result[name] = False
                continue
            if not value:
                value = None
        if value is None:
            value = os.getenv(
                PREFIX + name.upper(), config.get(name, default)
            )
        if isinstance(default, bool):
            word = str(value).lower()
            if word not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError(f"Expected true or false for {name}")
            value = word in ("true", "1", "yes")
        elif isinstance(default, int):
            if not str(value).isdecimal():
                raise ValueError(f"Expected an integer for {name}")
            value = int(value)
        elif not isinstance(value, str):
            raise ValueError(f"Expected text for {name}")
        result[name] = value
    s = Settings(**result)
    if s.cloud not in ("skip", "ask", "download"):
        raise ValueError(
            "Choose --cloud ask, skip or download (replaces auto)"
        )
    if s.cloud == "download" and options.get("cloud") != "download":
        raise ValueError("Use --cloud download explicitly for each scan")
    if not 1 <= s.jobs <= 32 or not 1 <= s.port <= 65535:
        raise ValueError("Use jobs in 1..32 and a port in 1..65535")
    if not 1 <= s.discovery_jobs <= 32:
        raise ValueError("Use --discovery-jobs in 1..32")
    if not 1 <= s.download_jobs <= 32:
        raise ValueError("Use --download-jobs in 1..32")
    if (
        not s.host.strip()
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", s.public_host)
        or s.public_host == "0.0.0.0"
    ):
        raise ValueError("Specify a host and a valid advertised DNS name")
    if not s.tls:
        if (
            s.host != "localhost"
            and not ipaddress.ip_address(s.host).is_loopback
        ):
            raise ValueError("HTTP requires an explicit loopback host")
        if (
            not options.get("public_host")
            and s.public_host == defaults["public_host"]
        ):
            result["public_host"] = s.host
            s = Settings(**result)
    return s


def executable(name, *, optional=False):
    path = shutil.which(os.path.expanduser(name))
    if path and Path(path).suffix.lower() not in (".bat", ".cmd"):
        return os.path.abspath(path)
    if not optional:
        raise ValueError(f"Install {name} or configure its executable path")
    return None
