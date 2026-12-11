# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Authenticated loopback server used by the portable lifecycle CLI tests."""

import json
import os
import signal
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if "--deny-auth" in sys.argv or self.headers.get("Authorization") != (
            "Bearer " + os.environ["LLM_TEST_SERVER_KEY"]
        ):
            self.send_error(401)
            return
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": alias}]}).encode())


if __name__ == "__main__":
    port, alias, checkpoint, destination = sys.argv[1:5]
    with Path(destination).open("a") as capture:
        row = {
            "checkpoint": checkpoint,
            "pid": os.getpid(),
            "args": sys.argv[5:],
        }
        capture.write(json.dumps(row) + "\n")
    if "--orphan-launch" in sys.argv:
        worker = subprocess.Popen(
            [sys.executable, "-c", "import time;time.sleep(20)"]
        )
        Path(destination).with_suffix(".child").write_text(str(worker.pid))
        if "--hold-leader" in sys.argv:
            signal.pause()
        raise SystemExit(19)
    if "--break-launch" in sys.argv:
        raise SystemExit(19)
    HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
