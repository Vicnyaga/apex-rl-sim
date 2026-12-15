/**
 * Captures browser Web Gamepad API (steering wheels, pedals, controllers)
 * and smooth-ramped keyboard inputs (WASD / Arrows + Space + Q/E + R + T).
 */
export class InputController {
  constructor() {
    this.keys = new Set();
    this.steer = 0.0;
    this.throttle = 0.0;
    this.brake = 0.0;
    this.pendingShift = 0;
    this.pendingReset = false;
    this.pendingToggleRec = false;
    this.gamepadLabel = "Keyboard (WASD/Arrows + Space=Brake/Takeover)";

    window.addEventListener("keydown", (e) => {
      this.keys.add(e.code);
      if (e.code === "KeyE") this.pendingShift = 1;
      if (e.code === "KeyQ") this.pendingShift = -1;
      if (e.code === "KeyR") this.pendingReset = true;
      if (e.code === "KeyT") this.pendingToggleRec = true;
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
  }

  poll(recordingActive) {
    let targetSteer = 0.0;
    let targetThr = 0.0;
    let targetBrk = 0.0;
    let takeover = this.keys.has("Space");
    let usedGamepad = false;

    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const gp of pads) {
      if (!gp) continue;
      usedGamepad = true;
      this.gamepadLabel = `Gamepad: ${gp.id.slice(0, 32)}`;
      const rawSteer = gp.axes[0] || 0;
      targetSteer = Math.abs(rawSteer) < 0.04 ? 0.0 : -rawSteer; // +steer = left
      // Standard triggers (buttons 7/6) or pedal axes
      targetThr = gp.buttons[7] ? gp.buttons[7].value : Math.max(0, -(gp.axes[1] || 0));
      targetBrk = gp.buttons[6] ? gp.buttons[6].value : Math.max(0, gp.axes[1] || 0);
      if (Math.abs(targetSteer) > 0.08 || targetThr > 0.08 || targetBrk > 0.08) {
        takeover = true;
      }
      break;
    }

    if (!usedGamepad) {
      const left = this.keys.has("KeyA") || this.keys.has("ArrowLeft");
      const right = this.keys.has("KeyD") || this.keys.has("ArrowRight");
      const up = this.keys.has("KeyW") || this.keys.has("ArrowUp");
      const down = this.keys.has("KeyS") || this.keys.has("ArrowDown") || this.keys.has("Space");

      if (left) targetSteer += 0.85;
      if (right) targetSteer -= 0.85;
      if (up) targetThr = 1.0;
      if (down) targetBrk = 1.0;
      if (left || right || up || down) takeover = true;
    }

    this.steer += (targetSteer - this.steer) * 0.35;
    this.throttle += (targetThr - this.throttle) * 0.40;
    this.brake += (targetBrk - this.brake) * 0.45;

    const pkt = {
      steer: Number(this.steer.toFixed(4)),
      throttle: Number(this.throttle.toFixed(4)),
      brake: Number(this.brake.toFixed(4)),
      shift: this.pendingShift,
      takeover: takeover,
      reset: this.pendingReset,
      record: recordingActive,
      toggleRecord: this.pendingToggleRec,
    };
    this.pendingShift = 0;
    this.pendingReset = false;
    this.pendingToggleRec = false;
    return pkt;
  }
}
