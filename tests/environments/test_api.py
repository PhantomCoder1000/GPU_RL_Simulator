import pytest

from gpu_robot_platform.environments.api import EnvironmentSnapshot


def test_snapshot_is_small_cpu_data():
    snapshot = EnvironmentSnapshot(
        indices=(3,), robot_positions=((1.0, 2.0),),
        target_positions=((4.0, 5.0),), episode_steps=(12,),
    )
    assert snapshot.indices == (3,)


@pytest.mark.parametrize("values", [
    {"indices": (0, 1)},
    {"indices": (-1,)},
    {"indices": (True,)},
    {"robot_positions": ((1.0,),)},
    {"target_positions": ((float("nan"), 1.0),)},
    {"episode_steps": (-1,)},
    {"robot_positions": [[1.0, 2.0]]},
])
def test_snapshot_rejects_invalid_payload(values):
    defaults = {
        "indices": (0,), "robot_positions": ((1.0, 2.0),),
        "target_positions": ((4.0, 5.0),), "episode_steps": (0,),
    }
    defaults.update(values)
    with pytest.raises(ValueError):
        EnvironmentSnapshot(**defaults)


def test_snapshot_rejects_duplicate_indices():
    with pytest.raises(ValueError, match="unique"):
        EnvironmentSnapshot(
            indices=(0, 0), robot_positions=((1.0, 2.0),) * 2,
            target_positions=((4.0, 5.0),) * 2, episode_steps=(0, 0),
        )
