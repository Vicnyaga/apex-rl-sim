# ApexRLSim — Competitive Racing AI & 10-Circuit FIA Grade 1 Design Document

> **Target Runtime Tier:** Google AI Pro (Colab L4 / A100 / T4 GPU + High-RAM CPU) + Local macOS (Blender 5.2.3 LTS MCP + Python 3.12).

## 1. Intent & Why
Build a high-fidelity, GPU-accelerated racing simulation and neural network training platform running in **Google Colab (GPU + CPU)** with **Blender-authored 3D tracks and cars** stored in Google Drive cloud storage.

The goal is **transferable racing mastery**: train one unified neural network to master competitive racing techniques (trailbraking, slip-angle control, weight transfer, apex speed, and FIA track-limit discipline) across **3 car classes (Gr.4 → Gr.3 → Gr.1)** and **10 progressively harder FIA Grade 1 circuits** culminating in a **Nürburgring Nordschleife-class** endurance circuit, enhanced by human-in-the-loop driving inputs—and exportable to external racing simulators (Assetto Corsa, CARLA, BeamNG, iRacing) and ultimately real-world vehicle telemetry stacks.

## 2. Goals, Non-Goals & Anti-Goals
- **Goals:**
  - **10 FIA Grade 1 circuits** built in local Blender via MCP and exported to cloud storage (`.glb` visuals + 2 m spline `track_data.json`), scaling from fundamental handling tracks to a 20.8 km, 73-corner Nordschleife-class circuit.
  - **3 car classes** (**Class 1: Gr.4**, **Class 2: Gr.3**, **Class 3: Gr.1**) with calibrated 4-wheel Pacejka dynamics and matching Blender-built rigged `.glb` car models.
  - **30-stage mastery curriculum (3 classes × 10 tracks)** with measurable automatic mastery gates and anti-forgetting rehearsal.
  - **75+ telemetry & sensor channels** monitored live in a full browser-served **Colab WebGL 3D & Telemetry Studio GUI**.
  - **Asymmetric Actor-Critic RL (SAC)** so the Critic & GUI use all 75+ simulator sensors while the exported ONNX/TorchScript Actor uses only real-world/sim-transferable sensors + 4-frame temporal history.
  - **Human-in-the-loop learning** (Keyboard, Gamepad, or Steering Wheel via Web Gamepad API): human lap recording, Behavioral Cloning warm-start, RLPD expert replay mixing, and Live DAgger Takeover.
  - **Version-controlled GitHub repository** for code/notebook + **Google Drive cloud storage** for all Blender assets, checkpoints, human demos, and telemetry logs.
- **Non-Goals:** Vision-only RGB pixel RL; multi-car wheel-to-wheel traffic AI in v1; soft-body crash deformation / airborne flipping physics.
- **Anti-Goals:** Arcade kinematic physics without true load transfer/friction circles; reward hacking (brake-spamming for trailbraking points or cutting chicanes); catastrophic forgetting across classes/tracks; ephemeral Colab data loss; desktop-only GUI windows that fail in headless Colab.

## 3. Selected Approach
**Custom Dual-Backend 4-Wheel Pacejka Dynamics + Blender `.glb`/Spline Export + WebGL Telemetry Studio:**
- **GPU-Batched PyTorch Physics** (128–512 parallel cars on Colab A100/L4/T4) + **Single-Car CPU/NumPy Physics** (200 Hz low-latency interactive driving).
- **Blender 5.2.3 LTS MCP** generates all 10 tracks and 3 rigged cars (`Wheel_FL`, `Wheel_FR`, `Wheel_RL`, `Wheel_RR`), exported to `.glb` + `track_XX_data.json` + `car_specs.json`.
- **Asymmetric SAC** with 4-frame stacked transferable Actor observations and full 75+ channel Critic observations.
- **Turnkey Google AI Pro Colab Notebook** + **FastAPI/Three.js Telemetry Studio** (accessible via Colab port proxy or local macOS).
