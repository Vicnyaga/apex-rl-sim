import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/**
 * Three.js 3D Viewport enforcing the pinned coordinate mapping:
 * Sim (x, y, z) -> Three.js (x, z, -y)
 * Euler ('YXZ'): rotation.y = yaw, rotation.z = pitch, rotation.x = -roll
 */
export class Viewport3D {
  constructor(container) {
    this.container = container;
    this.loader = new GLTFLoader();
    this.cameraMode = "chase";
    this.showLidar = true;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1018);
    this.scene.fog = new THREE.Fog(0x0b1018, 250, 1600);

    const w = container.clientWidth || 800;
    const h = container.clientHeight || 480;
    this.camera = new THREE.PerspectiveCamera(60, w / h, 0.2, 3000);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.15);
    this.scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xffffff, 1.8);
    sun.position.set(150, 300, 120);
    this.scene.add(sun);

    this.trackRoot = null;
    this.carRoot = null;
    this.wheels = { fl: null, fr: null, rl: null, rr: null };
    this.latestPose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, steer_angle: 0, wheel_spin: [0, 0, 0, 0] };

    // LiDAR ray line segments
    const lidarGeo = new THREE.BufferGeometry();
    lidarGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(11 * 2 * 3), 3));
    const lidarMat = new THREE.LineBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.75 });
    this.lidarLines = new THREE.LineSegments(lidarGeo, lidarMat);
    this.scene.add(this.lidarLines);

    window.addEventListener("resize", () => this._onResize());
    this._animate();
  }

  _onResize() {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraMode(mode) { this.cameraMode = mode; }
  setShowLidar(show) {
    this.showLidar = show;
    this.lidarLines.visible = show;
  }

  async loadTrack(url) {
    return new Promise((resolve) => {
      this.loader.load(url, (gltf) => {
        if (this.trackRoot) this.scene.remove(this.trackRoot);
        this.trackRoot = gltf.scene;
        this.scene.add(this.trackRoot);
        resolve();
      }, undefined, () => resolve());
    });
  }

  async loadCar(url) {
    return new Promise((resolve) => {
      this.loader.load(url, (gltf) => {
        if (this.carRoot) this.scene.remove(this.carRoot);
        this.carRoot = gltf.scene;
        this.carRoot.rotation.order = "YXZ";
        this.wheels = {
          fl: this.carRoot.getObjectByName("Wheel_FL") || null,
          fr: this.carRoot.getObjectByName("Wheel_FR") || null,
          rl: this.carRoot.getObjectByName("Wheel_RL") || null,
          rr: this.carRoot.getObjectByName("Wheel_RR") || null,
        };
        this.scene.add(this.carRoot);
        resolve();
      }, undefined, () => resolve());
    });
  }

  updatePose(pose, lidar) {
    if (!pose) return;
    this.latestPose = pose;
    if (this.carRoot) {
      this.carRoot.position.set(pose.x, pose.z, -pose.y);
      this.carRoot.rotation.set(-pose.roll, pose.yaw, pose.pitch);

      const spin = pose.wheel_spin || [0, 0, 0, 0];
      if (this.wheels.fl) {
        this.wheels.fl.rotation.order = "YXZ";
        this.wheels.fl.rotation.y = pose.steer_angle;
        this.wheels.fl.rotation.z = -spin[0];
      }
      if (this.wheels.fr) {
        this.wheels.fr.rotation.order = "YXZ";
        this.wheels.fr.rotation.y = pose.steer_angle;
        this.wheels.fr.rotation.z = -spin[1];
      }
      if (this.wheels.rl) this.wheels.rl.rotation.z = -spin[2];
      if (this.wheels.rr) this.wheels.rr.rotation.z = -spin[3];
    }

    if (this.showLidar && lidar && lidar.length === 11) {
      const posAttr = this.lidarLines.geometry.getAttribute("position");
      const ox = pose.x, oy = pose.z + 0.55, oz = -pose.y;
      for (let i = 0; i < 11; i++) {
        const relAngle = -Math.PI * 0.5 + (i / 10) * Math.PI;
        const ang = pose.yaw + relAngle;
        const dist = lidar[i];
        const ex = pose.x + Math.cos(ang) * dist;
        const ez = -(pose.y + Math.sin(ang) * dist);
        posAttr.setXYZ(i * 2, ox, oy, oz);
        posAttr.setXYZ(i * 2 + 1, ex, oy, ez);
      }
      posAttr.needsUpdate = true;
    }
  }

  _updateCamera() {
    const p = this.latestPose;
    const cx = p.x, cy = p.z, cz = -p.y;
    const fx = Math.cos(p.yaw), fz = -Math.sin(p.yaw);

    if (this.cameraMode === "hood") {
      this.camera.position.set(cx + fx * 0.8, cy + 1.25, cz + fz * 0.8);
      this.camera.lookAt(cx + fx * 30, cy + 0.8, cz + fz * 30);
    } else if (this.cameraMode === "minimap") {
      this.camera.position.set(cx, cy + 140, cz);
      this.camera.lookAt(cx, cy, cz);
    } else if (this.cameraMode === "tv") {
      this.camera.position.set(cx - fx * 18 + fz * 16, cy + 10, cz - fz * 18 - fx * 16);
      this.camera.lookAt(cx, cy + 0.6, cz);
    } else {
      const targetPos = new THREE.Vector3(cx - fx * 7.5, cy + 2.9, cz - fz * 7.5);
      this.camera.position.lerp(targetPos, 0.25);
      this.camera.lookAt(cx + fx * 8.0, cy + 0.7, cz + fz * 8.0);
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    this._updateCamera();
    this.renderer.render(this.scene, this.camera);
  }
}
