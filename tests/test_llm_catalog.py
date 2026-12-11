# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise selection, interrupted transfers and shared-file cleanup."""

import hashlib
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from sneeze.tpn.llm.acquisition import inspect_weights
from sneeze.tpn.llm.errors import LlmError
from sneeze.tpn.llm.store import Store

REVISION = "a" * 40


@pytest.fixture
def site(tmp_path):
    path = tmp_path / "foreign-host.json"
    data = {
        "version": 1,
        "state_dir": "state",
        "hub_cache": "hub",
        "roots": ["weights"],
        "models": {},
        "profiles": {},
        "slots": {},
    }
    path.write_text(json.dumps(data))
    return path, data


def cli_command(path, *args, cwd=None):
    """Use the staged Sneeze executable when supplied by the wheel test."""
    executable = os.environ.get("SNE_LLM_TEST_EXECUTABLE")
    prefix = (
        [executable, "llm"]
        if executable
        else [
            sys.executable,
            "-c",
            "import sys; from sneeze.tpn.llm.cli import main"
            "; main(sys.argv[1:])",
        ]
    )
    environment = dict(os.environ)
    if executable:
        environment.pop("PYTHONPATH", None)
        environment["XDG_STATE_HOME"] = str(path.parent / "private-state")
    return {
        "args": [*prefix, *args, "--host-config", str(path), "--json"],
        "cwd": cwd or (path.parent if executable else None),
        "env": {
            **environment,
            "HF_HOME": str(path.parent / "hf"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        },
    }


def cli(path, *args, input=None, error=False, cwd=None):
    result = subprocess.run(
        **cli_command(path, *args, cwd=cwd),
        capture_output=True,
        text=True,
        input=input,
        timeout=60,
    )
    if error:
        assert result.returncode != 0, result.stdout
        return json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_config_precedence_and_ambiguous_selectors(site, monkeypatch):
    config, data = site
    data["models"] = {
        "toy-one": {
            "aliases": ["toy"],
            "repo": "org/weights",
            "revision": REVISION,
            "default_profile": "serve-one",
        },
        "toy-two": {"aliases": ["toy"]},
    }
    data["profiles"] = {"serve-one": {"model": "toy-one"}}
    config.write_text(json.dumps(data))
    override = config.with_name("override.json")
    override.write_text(json.dumps({"version": 1}))
    monkeypatch.setenv("SNE_LLM_HOST_CONFIG", str(config))
    assert Store().path == config
    assert Store(override).path == override
    store = Store(config)
    assert store.resolve("org/weights@aaaaaa") == ("toy-one", "serve-one")
    assert store.resolve("toy-o") == ("toy-one", "serve-one")
    assert store.resolve("serve-on") == ("toy-one", "serve-one")
    with pytest.raises(LlmError) as ambiguity:
        store.resolve("toy")
    assert ambiguity.value.code == "ambiguous_selector"
    assert ambiguity.value.details["matches"] == [
        {"model": "toy-one", "profiles": ["serve-one"]},
        {"model": "toy-two", "profiles": []},
    ]


def test_partial_checkpoint_and_invalid_shard(site):
    path = site[0].parent / "shards"
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "model-01-of-02.safetensors").write_bytes(b"shard")
    idx = path / "model.safetensors.index.json"
    idx.write_text(json.dumps({"weight_map": {"t": "../escaped.bin"}}))
    report = inspect_weights(path)
    assert report["partial"] and not report["complete"]
    assert report["missing"] == ["model-02-of-02.safetensors"]
    assert report["issues"] == ["invalid shard index: " + idx.name]


@pytest.mark.parametrize("explicit", [True, False])
def test_site_model_uses_authoritative_path(site, explicit):
    config, data = site
    root = config.parent
    model = {
        "repo": "fixture/toy",
        "revision": REVISION,
        "manifest": {"model.gguf": {"size": 3}},
    }
    path = root / "hub/models--fixture--toy/snapshots" / REVISION
    if explicit:
        model["path"] = "weights/pinned"
        path = root / model["path"]
    path.mkdir(parents=True)
    (path / "model.gguf").write_bytes(b"one")
    other = root / "weights/other"
    other.mkdir(parents=True)
    (other / "model.gguf").write_bytes(b"two")
    data["models"]["toy"] = model
    config.write_text(json.dumps(data))
    store = Store(config)
    with store.transaction() as reg:
        reg["downloads"]["toy"] = {"path": str(other), "managed": True}

    assert cli(config, "export", "toy")["models"]["toy"] == model
    available = cli(config, "list", "--available")["models"]
    assert available[0]["path"] == str(path)
    assert cli(config, "show", "toy")["path"] == str(path)
    assert cli(config, "verify", "toy")["verification"]["complete"]
    assert cli(config, "purge", "toy", error=True)["code"] == "not_owned"
    assert cli(config, "adopt", "toy", "--path", other, error=True)[
        "code"
    ] == "site_definition"
    relative = os.path.relpath(path, other)
    found = cli(config, "discover", "--path", relative, cwd=other)["models"]
    assert next(iter(found.values()))["path"] == str(path)
    adopted = cli(config, "adopt", "toy", "--path", relative, cwd=other)
    assert adopted["path"] == str(path)


@contextmanager
def disposable_hub(*, interrupt=True, on_interrupt=None):
    """Serve tiny pinned Hub files and interrupt the first weight download."""
    files = {
        "config.json": b'{"model_type":"toy"}',
        "model.safetensors": b"synthetic disposable bytes",
    }
    blobs = {
        name: hashlib.sha1(
            f"blob {len(content)}\0".encode() + content, usedforsecurity=False
        ).hexdigest()
        for name, content in files.items()
    }
    gets = Counter()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def respond(self, body):
            path = urlsplit(self.path).path
            if path == "/api/models/fixture/toy/revision/main":
                payload = json.dumps(
                    {
                        "id": "fixture/toy",
                        "sha": REVISION,
                        "siblings": [
                            {
                                "rfilename": name,
                                "size": len(content),
                                "blobId": blobs[name],
                            }
                            for name, content in files.items()
                        ],
                    }
                ).encode()
                self.send_response(200)
            elif path.startswith(f"/fixture/toy/resolve/{REVISION}/"):
                name = path.rsplit("/", 1)[1]
                payload = files[name]
                if body:
                    gets[name] += 1
                    if (
                        interrupt
                        and name == "model.safetensors"
                        and gets[name] == 1
                    ):
                        if on_interrupt:
                            on_interrupt()
                            return
                        self.send_error(
                            403, "simulated transfer interruption"
                        )
                        return
                self.send_response(200)
                self.send_header("X-Repo-Commit", REVISION)
                self.send_header("ETag", '"' + blobs[name] + '"')
            else:
                self.send_error(404)
                return
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if body:
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", files, gets
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_installed_hub_round_trip_and_resume(site):
    config, data = site
    with disposable_hub() as (endpoint, files, gets):
        data["hub_endpoint"] = endpoint
        config.write_text(json.dumps(data))
        spec = cli(config, "discover", "--hub", "fixture/toy", "--emit-spec")
        (mid,) = spec["models"]
        assert spec["models"][mid]["revision"] == REVISION
        cli(config, "register", "--file", "-", input=json.dumps(spec))
        first = cli(config, "fetch", mid, "--dry-run")
        assert first["additional_bytes"] == sum(map(len, files.values()))
        assert (
            cli(config, "fetch", mid, error=True)["code"]
            == "download_interrupted"
        )
        assert (
            cli(config, "verify", mid, error=True)["code"]
            == "incomplete_weights"
        )
        assert cli(config, "fetch", mid, "--dry-run")[
            "additional_bytes"
        ] == len(files["model.safetensors"])
        assert cli(config, "fetch", mid)["managed"]
        assert gets["config.json"] == 1
        assert cli(config, "verify", mid)["verification"]["complete"]
        # An updated transfer set supersedes the manifest cached by fetch.
        manifest = spec["models"][mid]["manifest"]
        manifest["tokenizer.json"] = {"size": 7}
        cli(config, "update", "--file", "-", input=json.dumps(spec))
        assert (
            cli(config, "verify", mid, error=True)["code"]
            == "incomplete_weights"
        )
        assert cli(config, "fetch", mid, "--dry-run")["pending"] == [
            "tokenizer.json"
        ]
        assert Store(config).registry["downloads"][mid]["managed"]
        del manifest["tokenizer.json"]
        cli(config, "update", "--file", "-", input=json.dumps(spec))
        file = Path(first["path"]) / "model.safetensors"
        file.write_bytes(b"x" * file.stat().st_size)
        assert (
            cli(config, "verify", mid, error=True)["code"]
            == "incomplete_weights"
        )
        # Unregistration retains even a managed download.
        cli(config, "unregister", mid)
        assert file.is_file()


def test_resume_owns_shard_finished_before_process_was_killed(site):
    config, data = site
    reached = threading.Event()
    release = threading.Event()

    def pause_second_transfer():
        reached.set()
        release.wait(30)

    with disposable_hub(on_interrupt=pause_second_transfer) as (
        endpoint, files, gets
    ):
        data["hub_endpoint"] = endpoint
        data["models"]["toy"] = {
            "repo": "fixture/toy",
            "revision": REVISION,
            "manifest": {k: {"size": len(v)} for k, v in files.items()},
        }
        config.write_text(json.dumps(data))
        with subprocess.Popen(**cli_command(config, "fetch", "toy")) as child:
            try:
                assert reached.wait(30), "second transfer never started"
            finally:
                child.kill()
                child.wait(timeout=10)
                release.set()
        resumed = cli(config, "fetch", "toy")
        assert resumed["pending"] == ["model.safetensors"]
        assert gets["config.json"] == 1
        path = Path(resumed["path"])
        note = path / "operator-note.txt"
        note.write_text("keep")
        cli(config, "purge", "toy", "--apply")
        assert all(not (path / name).is_symlink() for name in files)
        assert all(not (path / name).exists() for name in files)
        assert note.read_text() == "keep"


def test_custom_download_keeps_ownership_across_purge(site):
    config, data = site
    path = config.parent / "weights/fixture"
    with disposable_hub(interrupt=False) as (endpoint, files, _):
        data["hub_endpoint"] = endpoint
        data["models"]["toy"] = {
            "path": "weights/fixture",
            "repo": "fixture/toy",
            "revision": REVISION,
            "manifest": {k: {"size": len(v)} for k, v in files.items()},
        }
        config.write_text(json.dumps(data))
        assert cli(config, "fetch", "toy")["managed"]
        note = path / "notes.txt"
        note.write_text("keep")
        cli(config, "purge", "toy", "--apply")
        assert (path / ".cache/huggingface").is_dir()
        assert not (path / "model.safetensors").exists()
        # A pre-existing file in the next transfer set remains operator-owned.
        user_config = path / "config.json"
        user_config.write_bytes(files["config.json"])
        assert cli(config, "fetch", "toy")["managed"]
        cli(config, "purge", "toy", "--apply")
        assert not (path / "model.safetensors").exists()
        assert user_config.read_bytes() == files["config.json"]
        assert note.read_text() == "keep"

        # Sidecar files alone cannot establish who created a directory.
        with Store(config).transaction() as reg:
            del reg["downloads"]["toy"]
        assert not cli(config, "fetch", "toy")["managed"]
        assert cli(config, "purge", "toy", error=True)["code"] == "not_owned"


def test_installed_adopt_and_purge_shared_files(site):
    config, data = site
    repo = config.parent / "hub" / "models--fixture--weights"
    a = repo / "snapshots" / REVISION
    b = repo / "snapshots" / ("b" * 40)
    a.mkdir(parents=True)
    b.mkdir()
    blobs = repo / "blobs"
    blobs.mkdir()
    for name, content in (("shared", b"{}"), ("private", b"p" * 8192)):
        (blobs / name).write_bytes(content)
    (a / "config.json").symlink_to("../../blobs/shared")
    (b / "config.json").symlink_to("../../blobs/shared")
    (a / "model.safetensors").symlink_to("../../blobs/private")
    hardlink = config.parent / "surviving-hardlink"
    (a / "generation_config.json").write_text("{}")
    os.link(a / "generation_config.json", hardlink)
    data["models"]["toy"] = {
        "path": str(a),
        "snapshot_dependencies": ["generation"],
    }
    config.write_text(json.dumps(data))
    assert cli(config, "purge", "toy", error=True)["code"] == "not_owned"
    cli(config, "adopt", "toy")
    generation = config.parent / "generation"
    generation.mkdir()
    assert (
        cli(config, "purge", "toy", "--apply", error=True)["code"]
        == "snapshot_dependency"
    )
    generation.rmdir()
    plan = cli(config, "purge", "toy")
    assert (
        plan["reclaimable_bytes"]
        == (blobs / "private").stat().st_blocks * 512
    )
    assert str(blobs / "private") in plan["paths"]
    assert str(blobs / "shared") not in plan["paths"]
    extra = a / "added-after-adoption"
    extra.touch()
    cli(config, "purge", "toy", "--apply")
    assert (
        (b / "config.json").is_file()
        and hardlink.is_file()
        and extra.is_file()
    )
    assert not (blobs / "private").exists()


def test_unregister_skips_unrelated_dangling_and_ambiguous_defaults(site):
    config, data = site
    data["slots"] = {
        "one": {"default": "absent"},
        "two": {"default": "shared"},
        "three": {"default": "serving"},
    }
    data["adapters"] = {"fixture": {"type": "external", "argv": ["true"]}}
    config.write_text(json.dumps(data))
    models = {
        mid: {"path": f"weights/{mid}", "aliases": ["shared"]}
        for mid in ("first", "second")
    }
    models["other"] = {"path": "weights/other"}
    models["selected"] = {"path": "weights/selected"}
    profiles = {
        "serving": {
            "model": "selected",
            "adapter": "fixture",
            "engine": "toy",
        }
    }
    spec = {"version": 1, "models": models, "profiles": profiles}
    cli(config, "register", "--file", "-", input=json.dumps(spec))
    assert cli(config, "export") == spec
    assert cli(config, "unregister", "other")["model"] == "other"
    for mid in ("first", "selected"):
        assert cli(config, "unregister", mid, error=True)["code"] == (
            "saved_default"
        )


def test_installed_local_spec_update_export(site):
    config, data = site
    weights = config.parent / "weights" / "Tern"
    weights.mkdir(parents=True)
    (weights / "model.gguf").write_bytes(b"disposable")
    spec = cli(config, "discover", "--emit-spec")
    assert spec["models"]["Tern"]["format"] == "gguf"
    spec["models"]["Tern"]["aliases"] = ["bird"]
    cli(config, "register", "--file", "-", input=json.dumps(spec))
    assert cli(config, "resolve", "bird")["model"] == "Tern"
    spec["models"]["Tern"]["aliases"] = ["arctic"]
    cli(config, "update", "--file", "-", input=json.dumps(spec))
    assert (
        cli(config, "resolve", "bird", error=True)["code"]
        == "unknown_selector"
    )
    assert cli(config, "export", "arctic") == spec
    assert cli(config, "list", "--available")["models"][0]["tested"] is False
    cli(config, "unregister", "arctic")
    assert weights.is_dir()
    data["models"]["Tern"] = spec["models"]["Tern"]
    config.write_text(json.dumps(data))
    assert (
        cli(
            config,
            "update",
            "--file",
            "-",
            input=json.dumps(spec),
            error=True,
        )["code"]
        == "site_definition"
    )
    bad = {"version": 1, "adapters": {"surprise": {"argv": ["false"]}}}
    assert (
        cli(
            config,
            "register",
            "--file",
            "-",
            input=json.dumps(bad),
            error=True,
        )["code"]
        == "bad_spec"
    )


def test_installed_verify_pinned_metadata_and_coverage(site):
    config, data = site
    path = config.parent / "weights" / "local-copy"
    path.mkdir(parents=True)
    file = path / "toy.gguf"
    file.write_bytes(b"abc")
    model = {"path": str(path), "repo": "toy/one", "revision": REVISION}
    data["models"]["model"] = model
    config.write_text(json.dumps(data))
    tree = config.parent / "hub/models--toy--one/trees" / (REVISION + ".json")
    tree.parent.mkdir(parents=True)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    tree.write_text(
        json.dumps(
            {
                "files": {
                    file.name: {
                        "size": 3,
                        "blob_id": "a" * 40,
                        "lfs_sha256": digest,
                    }
                }
            }
        )
    )
    result = cli(config, "verify", "model")["verification"]["coverage"]
    assert result == {
        "source": str(tree),
        "scope": "pinned_repository",
        "expected_files": 1,
        "digest_files": 1,
    }
    file.write_bytes(b"xyz")
    assert (
        cli(config, "verify", "model", error=True)["code"]
        == "incomplete_weights"
    )
    file.write_bytes(b"abc")
    site_manifest = config.parent / "site-transfer.json"
    doc = {
        "version": 1,
        "repo": model["repo"],
        "revision": REVISION,
        "scope": "selected_shards",
        "files": {file.name: {"size": 3, "sha256": digest}},
    }
    site_manifest.write_text(json.dumps(doc))
    tree.unlink()
    model["manifest_file"] = site_manifest.name
    config.write_text(json.dumps(data))
    result = cli(config, "verify", "model")["verification"]["coverage"]
    assert (
        result["scope"] == "selected_shards" and result["digest_files"] == 1
    )
    doc["revision"] = "b" * 40
    site_manifest.write_text(json.dumps(doc))
    assert (
        cli(config, "verify", "model", error=True)["code"] == "bad_manifest"
    )
    data["models"]["model"] = {"path": str(path)}
    config.write_text(json.dumps(data))
    result = cli(config, "verify", "model")["verification"]["coverage"]
    assert result["scope"] == "local_files_and_shard_indexes"
    assert result["digest_files"] == 0


@pytest.mark.parametrize("new_reference", [False, True])
def test_interrupted_purge_rechecks_orphaned_blob(
    site, monkeypatch, new_reference
):
    from sneeze.tpn.llm import acquisition

    config, data = site
    repo = config.parent / "hub/models--toy--one"
    snapshot = repo / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    blob = repo / "blobs/one"
    blob.parent.mkdir()
    blob.write_bytes(b"toy weights")
    link = snapshot / "toy.gguf"
    link.symlink_to("../../blobs/one")
    model = {"path": str(snapshot)}
    data["models"]["model"] = model
    config.write_text(json.dumps(data))
    store = Store(config)
    acquisition.adopt(store, "model", model)
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == blob:
            raise InterruptedError
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as override:
        override.setattr(Path, "unlink", interrupt)
        with pytest.raises(InterruptedError):
            acquisition.purge(store, "model", model, set(), apply=True)
    assert not link.is_symlink() and blob.exists()
    if new_reference:
        sibling = repo / "snapshots" / ("b" * 40)
        sibling.mkdir()
        (sibling / link.name).symlink_to("../../blobs/one")
    acquisition.purge(Store(config), "model", model, set(), apply=True)
    assert blob.exists() == new_reference
    assert not snapshot.exists()
