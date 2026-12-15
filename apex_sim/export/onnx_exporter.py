"""ONNX, TorchScript, and JSON IO Schema exporter for TransferableActor."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from apex_sim.env.telemetry import (
    ACTOR_CHANNEL_NAMES,
    ACTOR_OBS_DIM,
    ACTOR_STACKED_DIM,
    FRAME_STACK,
)
from apex_sim.rl.networks import TransferableActor


class _ActorExportWrapper(nn.Module):
    def __init__(self, actor: TransferableActor) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor.deterministic_action(actor_obs)


def export_policy(
    actor: TransferableActor,
    out_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Export TransferableActor to policy.onnx, policy_ts.pt, and policy_io_schema.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cpu_actor = copy.deepcopy(actor).cpu().eval()
    wrapper = _ActorExportWrapper(cpu_actor).eval()
    dummy = torch.zeros((1, ACTOR_STACKED_DIM), dtype=torch.float32)

    onnx_path = out / "policy.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["actor_obs"],
        output_names=["action"],
        dynamic_axes={"actor_obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    ts_path = out / "policy_ts.pt"
    traced = torch.jit.trace(wrapper, dummy)
    traced.save(str(ts_path))

    schema_path = out / "policy_io_schema.json"
    schema = {
        "actor_obs_dim": ACTOR_OBS_DIM,
        "frame_stack": FRAME_STACK,
        "total_input_dim": ACTOR_STACKED_DIM,
        "channel_names": ACTOR_CHANNEL_NAMES,
        "action_names": ["steering", "throttle", "brake"],
        "action_bounds": {
            "steering": [-1.0, 1.0],
            "throttle": [0.0, 1.0],
            "brake": [0.0, 1.0],
        },
        "coordinate_convention": "right_handed_z_up_nose_plus_x_left_plus_y",
        "metadata": metadata or {},
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    return {"onnx": onnx_path, "torchscript": ts_path, "schema": schema_path}
