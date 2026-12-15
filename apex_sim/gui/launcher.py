"""Colab port-proxy and local macOS launcher for ApexRLSim Telemetry Studio."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import uvicorn

from apex_sim.gui.server import SimulationSession, create_app

ACTIVE_SESSION: SimulationSession | None = None


def get_active_session() -> SimulationSession | None:
    """Return the active SimulationSession launched in this Python kernel, if any."""
    return ACTIVE_SESSION


def _in_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def launch_gui(
    assets_dir: str | Path = "assets",
    checkpoints_dir: str | Path = "checkpoints",
    demos_dir: str | Path = "human_demos",
    logs_dir: str | Path = "telemetry_logs",
    port: int = 8765,
    mode: str = "auto",
    inline_iframe: bool = False,
) -> tuple[threading.Thread, SimulationSession] | None:
    """Start FastAPI + Three.js Telemetry Studio in Colab or locally."""
    global ACTIVE_SESSION
    app = create_app(
        assets_dir=assets_dir,
        checkpoints_dir=checkpoints_dir,
        demos_dir=demos_dir,
        logs_dir=logs_dir,
    )
    session: SimulationSession = app.state.session
    ACTIVE_SESSION = session
    use_colab = _in_colab() if mode == "auto" else (mode == "colab")

    if use_colab:
        from google.colab import output  # type: ignore

        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        time.sleep(1.5)
        if inline_iframe:
            output.serve_kernel_port_as_iframe(port, height=820)
        else:
            output.serve_kernel_port_as_window(port, anchor_text="Open ApexRLSim 3D & Telemetry Studio")
        return thread, session

    print(f"Starting ApexRLSim Telemetry Studio on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch ApexRLSim 3D & Telemetry Studio GUI")
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--demos", default="human_demos")
    parser.add_argument("--logs", default="telemetry_logs")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    launch_gui(args.assets, args.checkpoints, args.demos, args.logs, port=args.port, mode="local")
