"""Structural guard alongside real CUDA tests; not a substitute for profiling."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "src" / "gpu_robot_platform" / "environments"


def test_simulation_hot_path_excludes_host_reads_and_environment_loops():
    targets = {
        "tensor_env.py": {"step", "_apply_reset", "_observe", "reset_mask"},
        "tensor_kernels.py": {"collision_mask", "write_observations",
                              "advance_obstacles", "moving_collision_mask", "write_route_observations"},
    }
    forbidden = {"cpu", "numpy", "item", "tolist", "nonzero", "synchronize", "to", "cuda"}
    checked = set()
    for filename, names in targets.items():
        tree = ast.parse((ENV / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                checked.add(node.name)
                for descendant in ast.walk(node):
                    assert not isinstance(descendant, (ast.For, ast.While, ast.ListComp,
                                                       ast.SetComp, ast.DictComp, ast.GeneratorExp))
                    if isinstance(descendant, ast.Call) and isinstance(descendant.func, ast.Attribute):
                        assert descendant.func.attr not in forbidden
    assert checked == set.union(*targets.values())


def test_scalar_oracle_does_not_import_tensor_backend_or_torch():
    tree = ast.parse((ENV / "reference_env.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("torch") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert "tensor" not in (node.module or "")
            assert not (node.module or "").startswith("torch")
