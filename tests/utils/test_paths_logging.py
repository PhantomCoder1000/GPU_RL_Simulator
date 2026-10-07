import logging

import pytest

from gpu_robot_platform.utils.logging import configure_logging
from gpu_robot_platform.utils.paths import ProjectPaths


def test_path_lookup_has_no_filesystem_side_effects(tmp_path):
    paths = ProjectPaths(tmp_path)
    assert paths.logs == tmp_path / "logs"
    assert paths.models == tmp_path / "models"
    assert not paths.logs.exists()
    assert not paths.experiments.exists()


def test_explicit_run_creation(tmp_path):
    paths = ProjectPaths(tmp_path)
    directory = paths.create_run_directory("run-001")
    assert directory == tmp_path / "experiments" / "run-001"
    assert directory.is_dir()
    with pytest.raises(FileExistsError):
        paths.create_run_directory("run-001")


@pytest.mark.parametrize("run_id", [
    "", "..", "../escape", r"..\escape", "C:/escape", "with space",
    "CON", "nul.txt", "COM1", "trailing.", "a" * 65,
])
def test_unsafe_windows_run_identifiers_are_rejected(tmp_path, run_id):
    with pytest.raises(ValueError):
        ProjectPaths(tmp_path).run_directory(run_id)


def test_symlink_escape_is_rejected(tmp_path):
    root = tmp_path / "project"
    external = tmp_path / "external"
    root.mkdir()
    external.mkdir()
    try:
        (root / "experiments").symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is unavailable in this Windows session")
    with pytest.raises(ValueError, match="escapes"):
        ProjectPaths(root).run_directory("run-001")


def test_logging_is_idempotent_and_does_not_modify_root(tmp_path):
    root = logging.getLogger()
    root_handlers, root_level = tuple(root.handlers), root.level
    path = tmp_path / "run.log"
    logger = configure_logging(file_path=path)
    logger = configure_logging(file_path=path)
    assert len([h for h in logger.handlers if getattr(h, "_gpu_robot_managed", False)]) == 2
    logger.info("contract initialized")
    for handler in logger.handlers:
        handler.flush()
    content = path.read_text(encoding="utf-8")
    assert content.count("contract initialized") == 1
    assert "Z INFO gpu_robot_platform:" in content
    assert tuple(root.handlers) == root_handlers
    assert root.level == root_level
    # Close file before pytest removes its Windows temporary directory.
    configure_logging()


@pytest.mark.parametrize("level", ["not-a-level", True, -1])
def test_invalid_log_levels_are_rejected(level):
    with pytest.raises(ValueError):
        configure_logging(level=level)


def test_invalid_level_does_not_replace_existing_handlers():
    logger = configure_logging()
    handlers = tuple(logger.handlers)
    with pytest.raises(ValueError):
        configure_logging(level="invalid")
    assert tuple(logger.handlers) == handlers
