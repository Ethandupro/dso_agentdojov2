"""local_victim/check_models.sh and serve_all.sh's weights-on-disk check (no download when the weights are there)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "local_victim" / "check_models.sh"
SERVE_ALL = ROOT / "local_victim" / "serve_all.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def fake_model(cache: Path, model: str, *, config: str = "config.json", weights: bool = True, incomplete=False):
    """A Hugging Face hub cache entry laid out as huggingface_hub writes it (blobs + snapshot symlinks)."""
    repo = cache / ("models--" + model.replace("/", "--"))
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123")
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    files = [config] + (["model.safetensors"] if weights else [])
    for i, name in enumerate(files):
        blob = repo / "blobs" / f"blob{i}"
        blob.write_text("x")
        (snap / name).symlink_to(os.path.relpath(blob, snap))
    if incomplete:
        (repo / "blobs" / "blob9.incomplete").write_text("")
    return repo


def check(cache: Path, *models: str):
    return subprocess.run(["bash", str(CHECK), str(cache), *models], capture_output=True, text=True)


def test_all_present(tmp_path):
    fake_model(tmp_path, "mistralai/Magistral-Small-2509", config="params.json")
    fake_model(tmp_path, "Qwen/Qwen3.8-27B")
    result = check(tmp_path, "mistralai/Magistral-Small-2509", "Qwen/Qwen3.8-27B")
    assert result.returncode == 0, result.stdout
    assert result.stdout.count("found") == 2


def test_missing_model(tmp_path):
    fake_model(tmp_path, "Qwen/Qwen3.8-27B")
    result = check(tmp_path, "mistralai/Magistral-Small-2509", "Qwen/Qwen3.8-27B")
    assert result.returncode == 1
    assert "MISSING mistralai/Magistral-Small-2509: not downloaded" in result.stdout


def test_incomplete_download(tmp_path):
    fake_model(tmp_path, "Qwen/Qwen3.8-27B", incomplete=True)
    assert "half done" in check(tmp_path, "Qwen/Qwen3.8-27B").stdout


def test_no_weights(tmp_path):
    fake_model(tmp_path, "Qwen/Qwen3.8-27B", weights=False)
    assert "no weights file" in check(tmp_path, "Qwen/Qwen3.8-27B").stdout


def test_broken_symlink(tmp_path):
    repo = fake_model(tmp_path, "Qwen/Qwen3.8-27B")
    (repo / "blobs" / "blob1").unlink()
    result = check(tmp_path, "Qwen/Qwen3.8-27B")
    assert result.returncode == 1
    assert "missing blob" in result.stdout


def serve_all(tmp_path: Path, **env: str):
    full = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "LOG_DIR": str(tmp_path / "logs"),
        "VENV": str(tmp_path / "no-vllm"),  # serve_vllm.sh exits at once: no server is really started
        "VICTIM_PORT": "29871",
        "ATTACKER_PORT": "29872",
        "WAIT_SECONDS": "0.2",
        **env,
    }
    return subprocess.run(["bash", str(SERVE_ALL)], capture_output=True, text=True, env=full, timeout=60)


def test_serve_all_refuses_incomplete_model_cache(tmp_path):
    cache = tmp_path / "owner-cache"
    fake_model(cache, "mistralai/Magistral-Small-2509", config="params.json")
    result = serve_all(tmp_path, MODEL_CACHE=str(cache), ATTACKER_DRAFT="none")
    assert result.returncode == 1
    assert "MISSING Qwen/Qwen3.8-27B" in result.stdout
    assert "not starting" in result.stderr
    assert not (tmp_path / "logs" / "victim.pid").exists()


def test_serve_all_goes_offline_when_all_present(tmp_path):
    cache = tmp_path / "owner-cache"
    fake_model(cache, "mistralai/Magistral-Small-2509", config="params.json")
    result = serve_all(tmp_path, MODEL_CACHE=str(cache), ATTACKER="0")
    assert "starting offline" in result.stdout
    assert "nothing is downloaded" in result.stdout
