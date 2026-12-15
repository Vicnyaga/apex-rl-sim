"""3x10 Mastery Curriculum Manager: Gr.4 -> Gr.3 -> Gr.1 across all 10 FIA Grade 1 circuits."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apex_sim.physics.car_specs import load_car_specs
from apex_sim.track.par_solver import compute_par_lap_time
from apex_sim.track.schema import TrackData
from apex_sim.track.spline import TrackSpline

CAR_CLASS_ORDER = ("gr4", "gr3", "gr1")
TRACK_IDS = [f"track_{i:02d}" for i in range(1, 11)]


@dataclass
class StageSpec:
    stage_idx: int
    car_class: str
    track_id: str
    track_name: str
    par_time_s: float
    required_clean_laps: int
    status: str = "locked"  # "locked" | "training" | "mastered"
    consecutive_clean_laps: int = 0
    best_lap_time_s: float | None = None
    human_pb_s: float | None = None
    mastered_at: str | None = None

    @property
    def effective_target_time(self) -> float:
        base = self.par_time_s * 1.03
        if self.human_pb_s is not None and self.human_pb_s > 1.0:
            return min(base, self.human_pb_s)
        return base


class MasteryCurriculumManager:
    """Manages the 30-stage mastery progression with anti-forgetting rehearsal."""

    def __init__(
        self,
        tracks_dir: str | Path = "assets/tracks",
        car_specs_path: str | Path = "assets/cars/car_specs.json",
        state_path: str | Path = "telemetry_logs/curriculum_state.json",
    ) -> None:
        self.tracks_dir = Path(tracks_dir)
        self.car_specs_path = Path(car_specs_path)
        self.state_path = Path(state_path)

        specs = load_car_specs(self.car_specs_path)
        self.stages: list[StageSpec] = []
        stage_idx = 0
        # Cache track splines to compute all 30 par times once
        track_cache: dict[str, tuple[TrackData, TrackSpline]] = {}
        for tid in TRACK_IDS:
            td = TrackData.from_json(self.tracks_dir / f"{tid}_data.json")
            track_cache[tid] = (td, TrackSpline(td, device="cpu"))

        for car_cls in CAR_CLASS_ORDER:
            car_dict = specs[car_cls].to_solver_dict()
            for tid in TRACK_IDS:
                td, sp = track_cache[tid]
                par_t, _ = compute_par_lap_time(sp, car_dict)
                req_laps = 2 if tid == "track_10" else 3
                self.stages.append(
                    StageSpec(
                        stage_idx=stage_idx,
                        car_class=car_cls,
                        track_id=tid,
                        track_name=td.name,
                        par_time_s=float(par_t),
                        required_clean_laps=req_laps,
                        status="training" if stage_idx == 0 else "locked",
                    )
                )
                stage_idx += 1

        self.current_stage_idx = 0
        if self.state_path.exists():
            self._load_state()
        else:
            self.save_state()

    def save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "current_stage_idx": self.current_stage_idx,
            "stages": [asdict(s) for s in self.stages],
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_state(self) -> None:
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.current_stage_idx = int(raw.get("current_stage_idx", 0))
        saved_stages = raw.get("stages", [])
        for idx, s_raw in enumerate(saved_stages):
            if idx < len(self.stages):
                st = self.stages[idx]
                st.status = s_raw.get("status", st.status)
                st.consecutive_clean_laps = int(s_raw.get("consecutive_clean_laps", 0))
                st.best_lap_time_s = s_raw.get("best_lap_time_s")
                st.human_pb_s = s_raw.get("human_pb_s")
                st.mastered_at = s_raw.get("mastered_at")

    @property
    def current_stage(self) -> StageSpec:
        return self.stages[min(self.current_stage_idx, len(self.stages) - 1)]

    def set_human_pb(self, car_class: str, track_id: str, lap_time_s: float) -> None:
        for st in self.stages:
            if st.car_class == car_class and st.track_id == track_id:
                if st.human_pb_s is None or lap_time_s < st.human_pb_s:
                    st.human_pb_s = float(lap_time_s)
        self.save_state()

    def record_eval_lap(self, stage_idx: int, lap_metrics: dict[str, Any]) -> bool:
        """Evaluate a deterministic eval lap against mastery criteria. Returns True if stage newly mastered."""
        st = self.stages[stage_idx]
        lap_valid = bool(lap_metrics.get("lap_valid", False))
        corner_cuts = int(lap_metrics.get("corner_cuts", 1))
        off_track_pct = float(lap_metrics.get("off_track_pct", 1.0))
        lap_time_s = float(lap_metrics.get("lap_time_s", 1e9))
        mean_os = float(lap_metrics.get("mean_oversteer", 1.0))
        mean_us = float(lap_metrics.get("mean_understeer", 1.0))
        tb_score = float(lap_metrics.get("trailbrake_score", 0.0))

        if lap_valid and corner_cuts == 0 and (st.best_lap_time_s is None or lap_time_s < st.best_lap_time_s):
            st.best_lap_time_s = lap_time_s

        passed = (
            lap_valid
            and corner_cuts == 0
            and off_track_pct <= 0.005
            and lap_time_s <= st.effective_target_time
            and mean_os <= 0.12
            and mean_us <= 0.12
            and tb_score > 0.0
        )

        newly_mastered = False
        if passed:
            st.consecutive_clean_laps += 1
            if st.consecutive_clean_laps >= st.required_clean_laps and st.status != "mastered":
                st.status = "mastered"
                st.mastered_at = datetime.now(timezone.utc).isoformat()
                newly_mastered = True
                if stage_idx == self.current_stage_idx and self.current_stage_idx + 1 < len(self.stages):
                    self.current_stage_idx += 1
                    self.stages[self.current_stage_idx].status = "training"
        else:
            st.consecutive_clean_laps = 0

        self.save_state()
        return newly_mastered

    def sample_worker_assignments(self, num_envs: int, rehearsal_fraction: float = 0.20) -> list[StageSpec]:
        """Assign ~80% workers to current stage and ~20% to mastered stages to prevent forgetting."""
        mastered = [s for s in self.stages if s.status == "mastered"]
        cur = self.current_stage
        if not mastered or rehearsal_fraction <= 0.0:
            return [cur] * num_envs
        n_reh = max(1, int(round(num_envs * rehearsal_fraction)))
        n_cur = num_envs - n_reh
        assignments = [cur] * n_cur + [random.choice(mastered) for _ in range(n_reh)]
        return assignments

    def should_enable_domain_randomization(self) -> bool:
        """Enable +/- domain randomization once baseline handling is mastered (>= 3 stages)."""
        return sum(1 for s in self.stages if s.status == "mastered") >= 3

    def get_matrix_status(self) -> dict[str, Any]:
        return {
            "current_stage_idx": self.current_stage_idx,
            "mastered_count": sum(1 for s in self.stages if s.status == "mastered"),
            "total_stages": len(self.stages),
            "domain_randomization_active": self.should_enable_domain_randomization(),
            "stages": [
                {
                    **asdict(s),
                    "effective_target_time": s.effective_target_time,
                }
                for s in self.stages
            ],
        }
