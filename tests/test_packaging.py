"""Guards for deployment config: Vercel installs pyproject.toml + uv.lock, Render installs requirements.txt.

These tests keep the two dependency declarations, the Python version and the Vercel entrypoint in sync.
"""

import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEAVY = {"torch", "sentence-transformers", "faiss-cpu", "faiss-gpu", "tensorflow", "transformers"}


def _pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _pins(spec_list):
    out = {}
    for spec in spec_list:
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#]+)", spec)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def _requirements(name, seen=None):
    seen = seen or set()
    lines = []
    for raw in (ROOT / name).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("-r "):
            ref = line[3:].strip()
            if ref not in seen:
                seen.add(ref)
                lines += _requirements(ref, seen)
        elif line:
            lines.append(line)
    return lines


def _lock_packages():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    return lock, {p["name"].lower(): p.get("version") for p in lock.get("package", [])}


def test_python_version_is_consistent_everywhere():
    pinned = (ROOT / ".python-version").read_text().strip()
    assert re.fullmatch(r"3\.1[2-4](\.\d+)?", pinned), "Vercel supports only Python 3.12-3.14"
    minor = ".".join(pinned.split(".")[:2])
    py = _pyproject()
    assert py["project"]["requires-python"] == f">={minor},<3.{int(minor.split('.')[1]) + 1}"
    lock, _ = _lock_packages()
    assert lock["requires-python"] == f"=={minor}.*"
    assert py["tool"]["mypy"]["python_version"] == minor
    for dockerfile in (ROOT / "infra").glob("Dockerfile*"):
        assert f"FROM python:{minor}-slim" in dockerfile.read_text(), dockerfile.name


def test_runtime_dependencies_are_declared_locked_and_match_requirements():
    py = _pyproject()
    core = _pins(py["project"]["dependencies"])
    extras = {k: _pins(v) for k, v in py["project"]["optional-dependencies"].items()}
    assert {"fastapi", "uvicorn", "httpx", "numpy", "pydantic", "pydantic-settings"} <= set(core)

    render = _pins(_requirements("requirements.txt"))
    for name, version in {**core, **extras["etl"]}.items():
        assert (
            render.get(name) == version
        ), f"{name}: pyproject {version} != requirements.txt {render.get(name)}"
    assert _pins(_requirements("requirements-ui.txt")).get("streamlit") == extras["ui"]["streamlit"]

    _, locked = _lock_packages()
    for name, version in {**core, **extras["etl"], **extras["ui"]}.items():
        assert locked.get(name) == version, f"uv.lock has {name}=={locked.get(name)}, expected {version}"


def test_no_heavy_ml_packages_in_production():
    py = _pyproject()
    declared = {re.split(r"[=<>\[ ]", d)[0].lower() for d in py["project"]["dependencies"]}
    for extra in ("etl", "ui"):
        declared |= {
            re.split(r"[=<>\[ ]", d)[0].lower() for d in py["project"]["optional-dependencies"][extra]
        }
    assert not declared & HEAVY
    _, locked = _lock_packages()
    assert not set(locked) & HEAVY
    assert not {n.split("=")[0].lower() for n in _requirements("requirements.txt")} & HEAVY


def test_vercel_entrypoint_and_function_config():
    entry = _pyproject()["tool"]["vercel"]["entrypoint"]
    module, attr = entry.split(":")
    cfg = json.loads((ROOT / "vercel.json").read_text())
    assert f"{module.replace('.', '/')}.py" in cfg["functions"]
    import importlib

    from fastapi import FastAPI

    assert isinstance(getattr(importlib.import_module(module), attr), FastAPI)


@pytest.mark.parametrize("env,expected", [({"VERCEL": "1"}, False), ({}, True)])
def test_ingest_is_disabled_on_vercel(monkeypatch, env, expected):
    from common.config import Settings

    monkeypatch.delenv("VERCEL", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert Settings(_env_file=None).ingest_allowed is expected
    assert Settings(_env_file=None, ingest_enabled=True).ingest_allowed is True
