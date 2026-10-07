"""Small policy save/load contract; no optimizer or RNG resume guarantee."""

from pathlib import Path

import torch

from gpu_robot_platform.rl.network import ActorCritic


def save_model(model: ActorCritic, path, *, steps: int = 0) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "format_version": 1, "observation_dim": model.observation_dim,
        "action_count": model.action_count, "hidden_size": model.hidden_size,
        "state_dict": model.state_dict(), "steps": steps,
    }
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(path, device) -> ActorCritic:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported policy checkpoint format")
    model = ActorCritic(
        payload["observation_dim"], payload["action_count"], payload["hidden_size"],
    ).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model
