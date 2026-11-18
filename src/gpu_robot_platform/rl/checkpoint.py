"""Small policy save/load contract; no optimizer or RNG resume guarantee."""

from pathlib import Path

import torch

from gpu_robot_platform.rl.network import ActorCritic


def save_model(model: ActorCritic, path, *, steps: int = 0) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "format_version": 2 if model.coordinate_spec is not None else 1, "observation_dim": model.observation_dim,
        "action_count": model.action_count, "hidden_size": model.hidden_size,
        "state_dict": model.state_dict(), "steps": steps,
        "observation_layout": getattr(model, "observation_layout", None),
        "coordinate_spec": model.coordinate_spec,
    }
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(path, device) -> ActorCritic:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("format_version") not in (1, 2):
        raise ValueError("unsupported policy checkpoint format")
    if payload["format_version"] == 2 and payload.get("coordinate_spec") is None:
        raise ValueError("coordinate-aware checkpoint requires its coordinate specification")
    model = ActorCritic(
        payload["observation_dim"], payload["action_count"], payload["hidden_size"],
        coordinate_spec=payload.get("coordinate_spec"),
    ).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.observation_layout = payload.get("observation_layout")
    model.eval()
    return model


def check_model_compatibility(model, observation_dim, observation_layout):
    if model.observation_dim != observation_dim or model.action_count != 9:
        raise ValueError("policy observation dimensions are incompatible with this scenario; Reset or load a matching policy")
    saved_layout = getattr(model, "observation_layout", None)
    if saved_layout is None:
        if observation_layout != "navigation-static-v1":
            raise ValueError("legacy policy has no motion-observation layout; train a fresh dynamic policy")
    elif saved_layout != observation_layout:
        raise ValueError("policy observation layout is incompatible with this scenario")
