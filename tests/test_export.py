"""Tests for ONNX/TorchScript export, schema validation, and SimAdapter parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from apex_sim.env.telemetry import ACTOR_OBS_DIM, ACTOR_STACKED_DIM, FRAME_STACK
from apex_sim.export.onnx_exporter import export_policy
from apex_sim.export.sim_adapter import MockExternalSimAdapter
from apex_sim.rl.networks import TransferableActor


def test_onnx_export_and_sim_adapter_parity(tmp_path: Path) -> None:
    actor = TransferableActor(actor_obs_dim=ACTOR_STACKED_DIM)
    actor.eval()

    paths = export_policy(actor, tmp_path / "export", metadata={"stage": 0, "classes": ["gr4", "gr3", "gr1"]})
    assert paths["onnx"].exists()
    assert paths["torchscript"].exists()
    assert paths["schema"].exists()

    schema = json.loads(paths["schema"].read_text(encoding="utf-8"))
    assert schema["actor_obs_dim"] == ACTOR_OBS_DIM
    assert schema["frame_stack"] == FRAME_STACK
    assert schema["total_input_dim"] == ACTOR_STACKED_DIM
    assert len(schema["channel_names"]) == ACTOR_OBS_DIM

    # Verify onnxruntime parity with PyTorch deterministic_action
    sess = ort.InferenceSession(str(paths["onnx"]), providers=["CPUExecutionProvider"])
    probe = np.random.default_rng(12).normal(0.0, 0.25, size=(4, ACTOR_STACKED_DIM)).astype(np.float32)
    ort_out = sess.run(None, {"actor_obs": probe})[0]
    with torch.no_grad():
        pt_out = actor.deterministic_action(torch.from_numpy(probe)).numpy()
    assert np.allclose(ort_out, pt_out, atol=1e-4)

    # Verify MockExternalSimAdapter runs 10 steps cleanly within action bounds
    adapter = MockExternalSimAdapter(paths["onnx"])
    for _ in range(10):
        steer, thr, brk = adapter.step_policy()
        assert -1.0 <= steer <= 1.0
        assert 0.0 <= thr <= 1.0
        assert 0.0 <= brk <= 1.0
    assert len(adapter.sent_commands) == 10
