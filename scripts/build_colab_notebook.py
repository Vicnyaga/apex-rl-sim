"""Generate and validate the turnkey Google AI Pro Colab notebook (notebooks/ApexRLSim_Colab.ipynb)."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def build_notebook(out_path: str | Path = "notebooks/ApexRLSim_Colab.ipynb") -> Path:
    cells = [
        new_markdown_cell(
            "# ApexRLSim — Google AI Pro (L4 / A100 / T4) Training & Telemetry Studio\n\n"
            "Train a unified **Asymmetric Soft Actor-Critic** racing neural network across **3 Car Classes (Gr.4 → Gr.3 → Gr.1)** "
            "and **10 progressively harder FIA Grade 1 circuits** (up to 20.8 km *Grüne Hölle Nord*).\n\n"
            "- **All assets, checkpoints, human demos, and telemetry logs live persistently in Google Drive** (`/content/drive/MyDrive/ApexRLSim/`).\n"
            "- **Interactive 3D WebGL + Telemetry Studio** streams live from Colab to your browser with Web Gamepad / Steering Wheel / Keyboard human driving."
        ),
        new_code_cell(
            "# @title 1. Google AI Pro Runtime Hardware Check & Dependency Setup\n"
            "import os, torch, multiprocessing\n"
            "gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'\n"
            "vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0\n"
            "cpu_cores = multiprocessing.cpu_count()\n"
            "NUM_ENVS = 512 if 'A100' in gpu_name else (256 if ('L4' in gpu_name or vram_gb >= 20) else (128 if torch.cuda.is_available() else 32))\n"
            "print(f'Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | CPU cores: {cpu_cores} | Selected NUM_ENVS={NUM_ENVS}')\n\n"
            "!pip -q install gymnasium fastapi uvicorn[standard] websockets onnx onnxscript onnxruntime scipy nbformat\n"
        ),
        new_code_cell(
            "# @title 2. Mount Google Drive, Clone/Pull GitHub Repo & Cache Cloud Assets\n"
            "from google.colab import drive\n"
            "import os, shutil, subprocess\n\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/ApexRLSim'\n"
            "for sub in ('assets/tracks', 'assets/cars', 'checkpoints', 'human_demos', 'telemetry_logs'):\n"
            "    os.makedirs(f'{DRIVE_ROOT}/{sub}', exist_ok=True)\n\n"
            "GITHUB_REPO_URL = ''  # @param {type:'string'} Optional: paste your GitHub repo URL\n"
            "CODE_DIR = '/content/apex_rl_sim'\n"
            "if GITHUB_REPO_URL.strip():\n"
            "    if os.path.exists(CODE_DIR):\n"
            "        subprocess.run(['git', '-C', CODE_DIR, 'pull'], check=True)\n"
            "    else:\n"
            "        subprocess.run(['git', 'clone', GITHUB_REPO_URL.strip(), CODE_DIR], check=True)\n"
            "elif os.path.exists(f'{DRIVE_ROOT}/code_backup/apex_sim'):\n"
            "    shutil.copytree(f'{DRIVE_ROOT}/code_backup', CODE_DIR, dirs_exist_ok=True)\n\n"
            "%cd /content/apex_rl_sim\n"
            "!pip -q install -e .\n\n"
            "# Fast local /content mirror of Drive assets\n"
            "LOCAL_ASSETS = '/content/apex_assets'\n"
            "shutil.copytree(f'{DRIVE_ROOT}/assets', LOCAL_ASSETS, dirs_exist_ok=True)\n"
            "print('Assets cached:', sorted(os.listdir(f'{LOCAL_ASSETS}/tracks'))[:5], '...', sorted(os.listdir(f'{LOCAL_ASSETS}/cars')))\n"
        ),
        new_code_cell(
            "# @title 3. GPU-Batched 200Hz Physics Throughput Benchmark\n"
            "import time, torch\n"
            "from apex_sim.env.racing_env import ApexVecRacingEnv\n\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "vec = ApexVecRacingEnv(assets_dir=LOCAL_ASSETS, num_envs=NUM_ENVS, device=device)\n"
            "vec.reset_envs()\n"
            "acts = torch.tensor([[0.05, 0.85, 0.0]], device=device).repeat(NUM_ENVS, 1)\n"
            "t0 = time.perf_counter()\n"
            "for _ in range(100):\n"
            "    vec.step(acts)\n"
            "if device == 'cuda':\n"
            "    torch.cuda.synchronize()\n"
            "dt = time.perf_counter() - t0\n"
            "rl_sps = (100 * NUM_ENVS) / dt\n"
            "print(f'RL Steps/sec: {rl_sps:,.0f} | 200Hz Physics Steps/sec: {rl_sps * 4:,.0f}')\n"
        ),
        new_code_cell(
            "# @title 4. Launch Interactive 3D WebGL & Telemetry Studio GUI\n"
            "from apex_sim.gui.launcher import launch_gui\n\n"
            "INLINE_IFRAME = False  # @param {type:'boolean'}\n"
            "gui_thread = launch_gui(\n"
            "    assets_dir=LOCAL_ASSETS,\n"
            "    checkpoints_dir=f'{DRIVE_ROOT}/checkpoints',\n"
            "    demos_dir=f'{DRIVE_ROOT}/human_demos',\n"
            "    logs_dir=f'{DRIVE_ROOT}/telemetry_logs',\n"
            "    port=8765,\n"
            "    mode='colab',\n"
            "    inline_iframe=INLINE_IFRAME,\n"
            ")\n"
        ),
        new_code_cell(
            "# @title 5. Turbo Mode: 3x10 Mastery Curriculum Training (Auto-Checkpoints to Drive)\n"
            "import os, torch\n"
            "from apex_sim.env.racing_env import ApexVecRacingEnv, ApexRacingEnv\n"
            "from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM\n"
            "from apex_sim.rl.replay_buffer import AsymmetricReplayBuffer, ExpertDemoBuffer\n"
            "from apex_sim.rl.sac_trainer import AsymmetricSACTrainer\n"
            "from apex_sim.rl.curriculum import MasteryCurriculumManager\n"
            "from apex_sim.export.onnx_exporter import export_policy\n\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "curriculum = MasteryCurriculumManager(\n"
            "    tracks_dir=f'{LOCAL_ASSETS}/tracks',\n"
            "    car_specs_path=f'{LOCAL_ASSETS}/cars/car_specs.json',\n"
            "    state_path=f'{DRIVE_ROOT}/telemetry_logs/curriculum_state.json',\n"
            ")\n"
            "trainer = AsymmetricSACTrainer(ACTOR_STACKED_DIM, CRITIC_OBS_DIM, device=device)\n"
            "ckpt_latest = f'{DRIVE_ROOT}/checkpoints/latest.pt'\n"
            "if os.path.exists(ckpt_latest):\n"
            "    meta = trainer.load_checkpoint(ckpt_latest)\n"
            "    print('Resumed checkpoint:', meta)\n\n"
            "expert_buf = ExpertDemoBuffer(device=device)\n"
            "n_demo_files = expert_buf.load_dir(f'{DRIVE_ROOT}/human_demos')\n"
            "if n_demo_files > 0 and trainer.total_updates == 0:\n"
            "    print('Running Behavioral Cloning warm-start on', n_demo_files, 'human demo files...')\n"
            "    print(trainer.pretrain_bc(expert_buf, epochs=25))\n\n"
            "vec = ApexVecRacingEnv(assets_dir=LOCAL_ASSETS, num_envs=NUM_ENVS, device=device)\n"
            "eval_env = ApexRacingEnv(assets_dir=LOCAL_ASSETS)\n"
            "rb = AsymmetricReplayBuffer(capacity=500_000, device=device)\n\n"
            "TOTAL_RL_ITERS = 50000  # @param {type:'integer'} Increase or loop indefinitely on Turbo\n"
            "EVAL_EVERY = 500\n"
            "CKPT_EVERY = 500\n\n"
            "assigns = curriculum.sample_worker_assignments(NUM_ENVS, rehearsal_fraction=0.20)\n"
            "vec.set_assignments([(s.car_class, s.track_id) for s in assigns], dr_scale=0.06 if curriculum.should_enable_domain_randomization() else 0.0)\n"
            "a_obs, c_obs = vec.reset_envs()\n\n"
            "for it in range(1, TOTAL_RL_ITERS + 1):\n"
            "    acts = trainer.select_action(a_obs, deterministic=False)\n"
            "    na, nc, rews, dones, info = vec.step(acts)\n"
            "    rb.add_batch(a_obs, c_obs, acts, rews, info['next_actor'], info['next_critic'], dones)\n"
            "    a_obs, c_obs = na, nc\n"
            "    if len(rb) >= 2048:\n"
            "        exp_ratio = max(0.05, 0.20 * (0.9999 ** it)) if len(expert_buf) > 0 else 0.0\n"
            "        metrics = trainer.update(rb, expert_buffer=expert_buf, expert_ratio=exp_ratio, batch_size=512)\n"
            "    if it % EVAL_EVERY == 0:\n"
            "        st = curriculum.current_stage\n"
            "        eval_env.set_stage(st.track_id, st.car_class)\n"
            "        eo, _ = eval_env.reset()\n"
            "        os_list, us_list, tb_list = [], [], []\n"
            "        for _ in range(9000):\n"
            "            ea = trainer.select_action(eo['actor'], deterministic=True)\n"
            "            eo, _, term, trunc, einfo = eval_env.step(ea)\n"
            "            fr = einfo['frame']\n"
            "            os_list.append(max(0.0, 0.5*(abs(fr.alpha[2])+abs(fr.alpha[3])) - 0.5*(abs(fr.alpha[0])+abs(fr.alpha[1]))))\n"
            "            us_list.append(max(0.0, 0.5*(abs(fr.alpha[0])+abs(fr.alpha[1])) - 0.5*(abs(fr.alpha[2])+abs(fr.alpha[3]))))\n"
            "            tb_list.append(einfo['rewards']['trailbraking'])\n"
            "            if einfo['lap_completed']:\n"
            "                mastered = curriculum.record_eval_lap(st.stage_idx, {\n"
            "                    'lap_valid': einfo['lap_valid'],\n"
            "                    'corner_cuts': eval_env.corner_cuts_in_lap,\n"
            "                    'off_track_pct': eval_env.off_track_steps / max(1, eval_env.step_count),\n"
            "                    'lap_time_s': einfo['lap_time_s'],\n"
            "                    'mean_oversteer': float(sum(os_list)/max(1, len(os_list))),\n"
            "                    'mean_understeer': float(sum(us_list)/max(1, len(us_list))),\n"
            "                    'trailbrake_score': float(sum(tb_list)),\n"
            "                })\n"
            "                print(f'Eval {st.car_class} {st.track_id}: {einfo[\"lap_time_s\"]:.2f}s (target {st.effective_target_time:.2f}s) | mastered={mastered}')\n"
            "                if mastered:\n"
            "                    trainer.save_checkpoint(f'{DRIVE_ROOT}/checkpoints/mastered_{st.car_class}_{st.track_id}.pt')\n"
            "                    export_policy(trainer.actor, f'{DRIVE_ROOT}/checkpoints/onnx_{st.car_class}_{st.track_id}')\n"
            "                    assigns = curriculum.sample_worker_assignments(NUM_ENVS, rehearsal_fraction=0.20)\n"
            "                    vec.set_assignments([(s.car_class, s.track_id) for s in assigns], dr_scale=0.06 if curriculum.should_enable_domain_randomization() else 0.0)\n"
            "                    a_obs, c_obs = vec.reset_envs()\n"
            "                break\n"
            "            if term or trunc:\n"
            "                break\n"
            "    if it % CKPT_EVERY == 0:\n"
            "        trainer.save_checkpoint(ckpt_latest, {'stage_idx': curriculum.current_stage_idx, 'iter': it})\n"
        ),
        new_code_cell(
            "# @title 6. Export Sim-to-Real ONNX Policy & Inspect IO Schema\n"
            "import json\n"
            "from apex_sim.export.onnx_exporter import export_policy\n\n"
            "out = export_policy(trainer.actor, f'{DRIVE_ROOT}/checkpoints/final_export', metadata=curriculum.get_matrix_status())\n"
            "print('Exported files:', out)\n"
            "schema = json.loads(out['schema'].read_text())\n"
            "print('Input dim:', schema['total_input_dim'], '| Actions:', schema['action_names'])\n"
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    nbformat.validate(nb)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return out


if __name__ == "__main__":
    p = build_notebook()
    print(f"Generated and validated {p}")
