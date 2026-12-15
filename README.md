# ApexRLSim — Competitive 3-Class × 10-Circuit FIA Grade 1 AI Racing Platform

Train a unified **Asymmetric Soft Actor-Critic (SAC)** neural network to master competitive racing techniques (**trailbraking, slip-angle control, weight transfer, apex speed, FIA track-limit discipline**) across **3 car classes (Gr.4 → Gr.3 → Gr.1)** and **10 progressively harder FIA Grade 1 circuits** (up to 20.8 km *Grüne Hölle Nord* — Nordschleife class).

## Key Features
- **10 FIA Grade 1 Circuits (Blender 5.2.3 MCP):** Progressive difficulty from high-speed handling (`track_01`) and figure-8 overpass (`track_08`) to wall-lined street racing (`track_09`) and 20.8 km / 73-corner mountain endurance (`track_10`), exported as `.glb` + 2 m 3D spline `track_XX_data.json`.
- **3 Rigged Car Classes:**
  - **Class 1 (`gr4`):** 1,380 kg, 400 hp RWD, $\mu_0 = 1.32$
  - **Class 2 (`gr3`):** 1,285 kg, 560 hp RWD, $\mu_0 = 1.62$, high-downforce GT3 aero
  - **Class 3 (`gr1`):** 910 kg, 950 hp AWD hybrid prototype, $\mu_0 = 1.95$, extreme aero
- **Dual-Backend 200 Hz 4-Wheel Pacejka Physics:** GPU-batched PyTorch physics (128–512 parallel cars on Colab L4/A100/T4) + 1-car CPU engine for low-latency human driving.
- **80+ Telemetry Channels & Asymmetric Sim-to-Real Contract:** Critic & GUI see full 4-wheel loads, slip angles, tire temps, and vehicle specs; exported **ONNX/TorchScript Actor** consumes only transferable real-world/external-sim sensors + 4-frame history (`SimAdapter`).
- **Human-in-the-Loop:** Keyboard, Web Gamepad, and USB Steering Wheel capture for **Behavioral Cloning warm-start**, **RLPD expert replay mixing**, and **Live DAgger Takeover**.
- **WebGL 3D & Telemetry Studio GUI:** Three.js 3D cockpit, G-G friction circle, 4-wheel tire monitor, trace oscilloscopes, live reward breakdown, and interactive 3×10 mastery matrix.

## Pushing Code to GitHub
```bash
cd /Users/victor/.gemini/antigravity/scratch/apex_rl_sim
gh auth login
gh repo create apex-rl-sim --public --source=. --push
```

## Uploading Cloud Assets to Google Drive
1. Run `.venv/bin/python scripts/package_drive_assets.py` (or pass `--sync-drive` if Google Drive for Desktop is mounted).
2. Upload `drive_upload/ApexRLSim/` to your Google Drive at `My Drive/ApexRLSim/` (`/content/drive/MyDrive/ApexRLSim/`).
3. Open `notebooks/ApexRLSim_Colab.ipynb` in Google Colab (with your Google AI Pro GPU runtime selected), paste your GitHub repo URL in Cell 2 (or rely on the bundled Drive `code_backup`), and click **Run All**.

## Local macOS Zero-Latency Driving & Inspection
```bash
cd /Users/victor/.gemini/antigravity/scratch/apex_rl_sim
.venv/bin/python -m apex_sim.gui.launcher
```
Open `http://127.0.0.1:8765` to drive any car on any circuit with a wheel, gamepad, or keyboard and record `.npz` human demos.
