export class TelemetryHUD {
  constructor() {
    this.ggTrail = [];
    this.traces = [];
    this.maxTraces = 160;
  }

  update(pkt) {
    const t = pkt.telemetry || {};
    const tm = pkt.timing || {};
    const tr = pkt.training || {};

    document.getElementById("valSpeed").textContent = Math.round(t.speed_kmh || 0);
    document.getElementById("valGear").textContent = t.gear || 1;
    document.getElementById("valRpm").textContent = Math.round(t.rpm || 0);
    document.getElementById("valLap").textContent = tm.lap || 1;
    document.getElementById("valLapTime").textContent = `${(tm.lap_time_s || 0).toFixed(2)}s`;
    document.getElementById("valBestLap").textContent = tm.best_lap_s ? `${tm.best_lap_s.toFixed(2)}s` : "--";
    document.getElementById("valParTime").textContent = tm.par_time_s ? `${tm.par_time_s.toFixed(2)}s` : "--";

    const limEl = document.getElementById("valTrackLimit");
    if (!tm.lap_valid || (tm.corner_cuts || 0) > 0) {
      limEl.textContent = "CUT / INVALID";
      limEl.className = "bad";
    } else if ((t.wheels_off || 0) >= 3) {
      limEl.textContent = `OFF (${t.wheels_off}W)`;
      limEl.className = "bad";
    } else {
      limEl.textContent = "LEGAL";
      limEl.className = "ok";
    }

    document.getElementById("valAxG").textContent = (t.ax_g || 0).toFixed(2);
    document.getElementById("valAyG").textContent = (t.ay_g || 0).toFixed(2);

    this._drawGG(t.ax_g || 0, t.ay_g || 0);
    this._updateTires(t);
    this._drawTraces(t);
    this._updateRewards(pkt.rewards || {});

    const m = tr.last_metrics || {};
    const lossStr = m.critic_loss !== undefined ? ` | Q:${(m.q_mean || 0).toFixed(1)}` : "";
    document.getElementById("trainMetrics").textContent =
      `Updates: ${tr.total_updates || 0} | Mastered: ${tr.mastered_count || 0}/30 | Demos: ${tr.expert_transitions || 0}${tr.recording ? " | REC●" : ""}${lossStr}`;
  }

  _drawGG(axG, ayG) {
    const cvs = document.getElementById("ggCanvas");
    const ctx = cvs.getContext("2d");
    const w = cvs.width, h = cvs.height, cx = w / 2, cy = h / 2;
    const scale = (w * 0.42) / 3.5;

    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#1e293b";
    [1, 2, 3].forEach(g => {
      ctx.beginPath();
      ctx.arc(cx, cy, g * scale, 0, Math.PI * 2);
      ctx.stroke();
    });
    ctx.beginPath();
    ctx.moveTo(cx, 8); ctx.lineTo(cx, h - 8);
    ctx.moveTo(8, cy); ctx.lineTo(w - 8, cy);
    ctx.stroke();

    this.ggTrail.push({ x: cx - ayG * scale, y: cy - axG * scale });
    if (this.ggTrail.length > 35) this.ggTrail.shift();

    this.ggTrail.forEach((pt, idx) => {
      ctx.fillStyle = `rgba(0, 229, 255, ${(idx + 1) / this.ggTrail.length})`;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, idx === this.ggTrail.length - 1 ? 5 : 2, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  _updateTires(t) {
    const surfNames = ["ASP", "KRB", "GRS", "GRV", "WAL"];
    const map = [["FL", "fl"], ["FR", "fr"], ["RL", "rl"], ["RR", "rr"]];
    map.forEach(([id, k]) => {
      const el = document.getElementById("tire" + id);
      const util = Math.round((t[`${k}_util`] || 0) * 100);
      const temp = Math.round(t[`${k}_temp_c`] || 60);
      const fz = Math.round(t[`${k}_fz_n`] || 0);
      const slip = (t[`${k}_alpha_deg`] || 0).toFixed(1);
      const surf = surfNames[t[`${k}_surface`] || 0] || "ASP";
      el.style.borderColor = util > 92 ? "#ef4444" : (util > 70 ? "#f59e0b" : "#22c55e");
      el.innerHTML = `<b>${id} • ${surf}</b>Load: ${fz}N<br>Util: ${util}% | ${temp}°C<br>Slip: ${slip}°`;
    });
  }

  _drawTraces(t) {
    this.traces.push({
      spd: Math.min(1, (t.speed_kmh || 0) / 360),
      thr: t.throttle || 0,
      brk: t.brake || 0,
      str: 0.5 + 0.5 * (t.steer_cmd || 0),
    });
    if (this.traces.length > this.maxTraces) this.traces.shift();

    const cvs = document.getElementById("traceCanvas");
    const ctx = cvs.getContext("2d");
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    const drawLine = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      this.traces.forEach((p, i) => {
        const x = (i / (this.maxTraces - 1)) * w;
        const y = h - p[key] * (h - 10) - 5;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawLine("spd", "#00e5ff");
    drawLine("thr", "#22c55e");
    drawLine("brk", "#ef4444");
    drawLine("str", "#f59e0b");
  }

  _updateRewards(r) {
    const keys = [
      ["progress", "Progress", "#00e5ff"],
      ["on_track", "On Track", "#22c55e"],
      ["trailbraking", "Trailbrake", "#38bdf8"],
      ["off_track", "Off-Track", "#ef4444"],
      ["slow_pace", "Slow Pace", "#f59e0b"],
      ["oversteer", "Oversteer", "#fb7185"],
      ["understeer", "Understeer", "#f97316"],
      ["corner_cut", "Corner Cut", "#dc2626"],
    ];
    const container = document.getElementById("rewardBars");
    container.innerHTML = keys.map(([k, lbl, col]) => {
      const val = r[k] || 0;
      const pct = Math.min(100, Math.abs(val) * 60);
      return `<div class="rew-row"><span>${lbl}</span><div class="rew-track"><div class="rew-fill" style="width:${pct}%;background:${col}"></div></div><span>${val.toFixed(2)}</span></div>`;
    }).join("");
  }

  updateInputBars(ctrl, gpLabel) {
    document.getElementById("barSteer").value = Math.round((ctrl.steer + 1) * 50);
    document.getElementById("barThrottle").value = Math.round(ctrl.throttle * 100);
    document.getElementById("barBrake").value = Math.round(ctrl.brake * 100);
    document.getElementById("gamepadStatus").textContent = gpLabel;
  }

  renderMatrix(curr, onSelect) {
    document.getElementById("matrixSummary").textContent = `${curr.mastered_count} / ${curr.total_stages} Mastered`;
    const el = document.getElementById("masteryMatrix");
    const stages = curr.stages || [];
    const classes = ["gr4", "gr3", "gr1"];
    let html = "";
    classes.forEach(cls => {
      html += `<div class="matrix-row-lbl">${cls.toUpperCase()}</div>`;
      stages.filter(s => s.car_class === cls).forEach(s => {
        const best = s.best_lap_time_s ? `${s.best_lap_time_s.toFixed(1)}s` : `${s.par_time_s.toFixed(0)}s*`;
        html += `<div class="matrix-cell ${s.status}" data-car="${s.car_class}" data-track="${s.track_id}">T${s.track_id.slice(-2)}<br><small>${best}</small></div>`;
      });
    });
    el.innerHTML = html;
    el.querySelectorAll(".matrix-cell").forEach(cell => {
      cell.addEventListener("click", () => onSelect(cell.dataset.car, cell.dataset.track));
    });
  }
}
