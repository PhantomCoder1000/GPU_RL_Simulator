"""CPU-only transport does not load Torch or initialize CUDA."""

import ast
import queue
from pathlib import Path

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.application.worker import put_latest


def test_bounded_presentation_queue_keeps_latest():
    channel = queue.Queue(maxsize=1)
    put_latest(channel, {"steps": 1})
    put_latest(channel, {"steps": 2})
    assert channel.get_nowait() == {"steps": 2}


def test_small_batches_cap_minibatch_without_changing_contract():
    config = presentation_config(1, rollout_length=8)
    assert config.ppo.minibatch_size == 8
    assert config.ppo.total_transitions == 8 * 512
    assert config.environment.map.obstacles


def test_worker_import_has_no_eager_torch_or_gui_dependency():
    source = Path(__file__).resolve().parents[2] / "src/gpu_robot_platform/application/worker.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = [node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
             for node in imports]
    assert not any(name.startswith(("torch", "PySide6", "gpu_robot_platform.rl"))
                   for name in names)


def test_rollout_compute_has_no_explicit_host_tensor_reads():
    directory = Path(__file__).resolve().parents[2] / "src/gpu_robot_platform/rl"
    tree = ast.parse((directory / "trainer.py").read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    collect = next(node for node in trainer.body if isinstance(node, ast.FunctionDef)
                   and node.name == "collect")
    forbidden = {"cpu", "numpy", "item", "tolist"}
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr in forbidden for node in ast.walk(collect))
    for filename in ("network.py", "rollout.py", "ppo.py"):
        tree = ast.parse((directory / filename).read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                       and node.func.attr in forbidden for node in ast.walk(tree))
