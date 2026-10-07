import os
from pathlib import Path
import subprocess
import sys
import tomllib


def test_foundation_imports_do_not_start_cuda_logging_or_create_directories(tmp_path):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(root / "src"))
    script = """
import logging
import pathlib
import sys
before = (tuple(logging.getLogger().handlers), logging.getLogger().level)
import gpu_robot_platform
import gpu_robot_platform.config.codec
import gpu_robot_platform.environments.api
import gpu_robot_platform.utils.device
import gpu_robot_platform.utils.logging
import gpu_robot_platform.utils.paths
assert "torch" not in sys.modules
assert (tuple(logging.getLogger().handlers), logging.getLogger().level) == before
assert not list(pathlib.Path(".").iterdir())
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=tmp_path,
        env=environment, check=True, capture_output=True, text=True,
    )


def test_project_metadata_targets_existing_python_and_src_layout():
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    assert metadata["project"]["requires-python"] == ">=3.11,<3.12"
    assert metadata["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert metadata["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]
