// The bead map in 3D (three.js): provinces as raised land, one bead for each document (a ball
// for a case, a cube for a law).  Loaded on demand by BeadMap.jsx; layout from lib/beadMap.js.
import {
  BoxGeometry, Color, DirectionalLight, ExtrudeGeometry, HemisphereLight, InstancedMesh, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, Object3D, PCFShadowMap, PerspectiveCamera, PlaneGeometry, Raycaster, Scene, ShadowMaterial, Shape,
  ShapeGeometry, SphereGeometry, Vector2, Vector3, WebGLRenderer,
} from "three";
import { LAKE_PATH, PROVINCE_PATHS } from "../../lib/canadaMap.js";
import { PROVINCE_LABEL_AT, rings } from "../../lib/beadMap.js";
import { placeName } from "../../lib/jurisdiction.js";

const LAND = 6; // height of the land
const LIFT = 9; // how far the chosen province rises
const CASE_R = 2.4;
const LAW_W = 3.7;
const HOME = { x: 288, z: 292, zoom: 1, turn: 0, tilt: 0 };
const INK = "#111111";

const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function shapeOf(ring) {
  const s = new Shape();
  ring.forEach(([x, y], i) => (i ? s.lineTo(x, -y) : s.moveTo(x, -y)));
  return s;
}

// canvas: the drawing; over: a canvas on top for the province names.
// look(bead) → {color, size}; onHover(index, x, y) (index -1: nothing); onPick(province code)
export function mountBeads(canvas, over, beads, { onHover, onPick }) {
  const gl = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  gl.shadowMap.enabled = true;
  gl.shadowMap.type = PCFShadowMap;
  const scene = new Scene();
  const cam = new PerspectiveCamera(26, 1, 10, 6000);
  const ray = new Raycaster();

  scene.add(new HemisphereLight("#ffffff", "#d9d6cd", 2.5));
  const sun = new DirectionalLight("#fffaf0", 1.9);
  sun.position.set(120, 520, -60);
  sun.target.position.set(301, 0, 290);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -360, right: 360, top: 330, bottom: -330, near: 100, far: 1100 });
  Object.assign(sun.shadow, { radius: 5, bias: -0.0006, normalBias: 0.6 });
  scene.add(sun, sun.target);

  const floor = new Mesh(new PlaneGeometry(3000, 3000), new ShadowMaterial({ opacity: 0.16 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const land = {};
  for (const [code, path] of Object.entries(PROVINCE_PATHS)) {
    const mesh = new Mesh(
      new ExtrudeGeometry(rings(path).filter((r) => r.length > 3).map(shapeOf),
        { depth: LAND, bevelEnabled: true, bevelThickness: 0.7, bevelSize: 0.5, bevelOffset: -0.8, bevelSegments: 2, curveSegments: 1 }),
      new MeshStandardMaterial({ color: "#ffffff", roughness: 0.95 }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.userData.code = code;
    scene.add(mesh);
    land[code] = { mesh, y: 0, to: 0, color: new Color("#FFFFFF") };
  }
  const lands = Object.values(land).map((l) => l.mesh);
  const lake = new Mesh(new ShapeGeometry(rings(LAKE_PATH).map(shapeOf)), new MeshBasicMaterial({ color: "#DDE4E6" }));
  lake.rotation.x = -Math.PI / 2;
  lake.position.y = LAND + 1;
  scene.add(lake);

  const group = (geometry, ids) => {
    const m = new InstancedMesh(geometry, new MeshStandardMaterial({ roughness: 0.62 }), Math.max(1, ids.length));
    m.count = ids.length;
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    m.userData.ids = ids;
    scene.add(m);
    return m;
  };
  const ids = beads.map((_, i) => i);
  const law = (i) => beads[i].doc_type === "statute";
  const meshes = [
    group(new SphereGeometry(CASE_R, 18, 12), ids.filter((i) => !law(i))),
    group(new BoxGeometry(LAW_W, LAW_W, LAW_W), ids.filter(law)),
  ];
  const color = beads.map(() => new Color("#C9C7BE"));
  const wantColor = beads.map(() => new Color("#C9C7BE"));
  const size = new Float32Array(beads.length).fill(1);
  const wantSize = new Float32Array(beads.length).fill(1);

  const view = { ...HOME };
  const want = { ...HOME };
  let picked = null;
  let hot = -1;
  let hotLand = null;
  let width = 0;
  let height = 0;
  let free = 0; // px kept free on the right (the padding of the box): the map is centred beside it
  let raf = 0;
  let gone = false;
  let moving = true; // colours, sizes or land still changing
  const wake = () => {
    if (!raf && !gone) raf = requestAnimationFrame(frame);
  };

  const at = new Vector3();
  const project = (x, y, z) => {
    at.set(x, y, z).project(cam);
    return [((at.x + 1) / 2) * width, ((1 - at.y) / 2) * height];
  };
  const distance = () => Math.max(1120, (1400 * height) / (width - free)) * view.zoom;

  function placeCamera() {
    const down = 0.66 + view.tilt;
    const d = distance();
    cam.position.set(view.x + Math.sin(view.turn) * Math.sin(down) * d, Math.cos(down) * d, view.z + Math.cos(view.turn) * Math.sin(down) * d);
    cam.lookAt(view.x, 0, view.z);
    cam.aspect = width / height;
    cam.setViewOffset(width, height, free / 2, 0, width, height);
    cam.updateMatrixWorld();
  }

  const spot = new Object3D();
  const ink = new Color(INK);
  function settle(k) {
    let left = false;
    for (const l of Object.values(land)) {
      if (Math.abs(l.to - l.y) > 0.02) {
        l.y += (l.to - l.y) * k;
        left = true;
      } else l.y = l.to;
      l.mesh.position.y = l.y;
      l.mesh.material.color.lerp(l.color, k);
    }
    let far = 0;
    beads.forEach((_, i) => {
      color[i].lerp(wantColor[i], k);
      size[i] += (wantSize[i] - size[i]) * k;
      far = Math.max(far, Math.abs(color[i].r - wantColor[i].r) + Math.abs(color[i].b - wantColor[i].b), Math.abs(size[i] - wantSize[i]));
    });
    if (far > 0.004) left = true;
    for (const m of meshes) {
      m.userData.ids.forEach((i, n) => {
        const b = beads[i];
        const s = (b.r / CASE_R) * size[i] * (i === hot ? 1.5 : 1);
        spot.position.set(b.x, LAND + b.r * 0.82 + land[b.place].y, b.y);
        spot.scale.setScalar(s);
        spot.updateMatrix();
        m.setMatrixAt(n, spot.matrix);
        m.setColorAt(n, i === hot ? ink : color[i]);
      });
      m.instanceMatrix.needsUpdate = true;
      if (m.instanceColor) m.instanceColor.needsUpdate = true;
      m.computeBoundingSphere();
    }
    return left;
  }

  function frame() {
    raf = 0;
    if (gone || !width) return;
    const k = still() ? 1 : 0.16;
    let more = false;
    for (const key of Object.keys(HOME)) {
      const e = want[key] - view[key];
      if (Math.abs(e) > (key === "x" || key === "z" ? 0.05 : 0.0004)) {
        view[key] += e * k;
        more = true;
      } else view[key] = want[key];
    }
    if (moving) moving = settle(k);
    placeCamera();
    gl.render(scene, cam);
    drawNames();
    if (more || moving) wake();
  }

  const halo = getComputedStyle(over).color; // the ground around the land
  function drawNames() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (over.width !== width * dpr || over.height !== height * dpr) {
      over.width = width * dpr;
      over.height = height * dpr;
    }
    const c = over.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, width, height);
    Object.assign(c, { textBaseline: "middle", textAlign: "center", lineJoin: "round", lineWidth: 4, strokeStyle: halo });
    for (const [code, [px, pz]] of Object.entries(PROVINCE_LABEL_AT)) {
      const on = code === picked || code === hotLand;
      const text = on ? placeName(code) : code;
      const [x0, y] = project(px, land[code].y + LAND, pz);
      c.font = `${on ? 650 : 500} 16px Archivo, sans-serif`;
      const half = c.measureText(text).width / 2 + 6;
      const x = Math.min(width - half, Math.max(half, x0));
      c.strokeText(text, x, y);
      c.fillStyle = on ? INK : "#55554F";
      c.fillText(text, x, y);
    }
  }

  function resize() {
    const box = canvas.parentElement;
    width = box.offsetWidth;
    height = box.offsetHeight;
    free = parseFloat(getComputedStyle(box).paddingRight);
    if (!width || !height) return;
    gl.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    gl.setSize(width, height, false);
    moving = true;
    cancelAnimationFrame(raf);
    frame(); // at once: a new size clears the canvas
  }
  const sizes = new ResizeObserver(resize);
  sizes.observe(canvas.parentElement);

  const pointer = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top, w: r.width, h: r.height };
  };
  function find(e) {
    const p = pointer(e);
    ray.setFromCamera(new Vector2((p.x / p.w) * 2 - 1, 1 - (p.y / p.h) * 2), cam);
    const bead = ray.intersectObjects(meshes, false)[0];
    if (bead) {
      const i = bead.object.userData.ids[bead.instanceId];
      return { bead: i, land: beads[i].place };
    }
    return { bead: -1, land: ray.intersectObjects(lands, false)[0]?.object.userData.code || null };
  }
  const bound = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  let drag = null;
  let dragged = 0;
  const on = {
    pointerdown(e) {
      drag = [e.clientX, e.clientY];
      dragged = 0;
      canvas.setPointerCapture(e.pointerId);
    },
    pointermove(e) {
      const p = pointer(e);
      if (drag) {
        const [dx, dy] = [e.clientX - drag[0], e.clientY - drag[1]];
        const unit = (distance() * 0.46) / height;
        dragged += Math.abs(dx) + Math.abs(dy);
        want.x = bound(want.x - dx * unit, 0, 600);
        want.z = bound(want.z - dy * unit * 1.25, 60, 520);
        drag = [e.clientX, e.clientY];
        wake();
        return;
      }
      if (!still()) {
        want.turn = (p.x / p.w - 0.5) * 0.16;
        want.tilt = (p.y / p.h - 0.5) * -0.07;
      }
      const f = find(e);
      canvas.style.cursor = f.land ? "pointer" : "grab";
      if (f.bead !== hot || f.land !== hotLand) {
        hot = f.bead;
        hotLand = f.land;
        moving = true;
        onHover(hot, p.x, p.y);
      }
      wake();
    },
    pointerup(e) {
      if (drag && dragged < 6) {
        const { land: code } = find(e);
        if (code) onPick(code);
      }
      drag = null;
    },
    pointercancel() {
      drag = null;
    },
    pointerleave() {
      hot = -1;
      hotLand = null;
      want.turn = want.tilt = 0;
      moving = true;
      onHover(-1);
      wake();
    },
    keydown(e) {
      const step = 24 * view.zoom;
      const by = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
      if (by) {
        want.x = bound(want.x + by[0], 0, 600);
        want.z = bound(want.z + by[1], 60, 520);
        wake();
      } else if (e.key === "+" || e.key === "=") zoom(1 / 1.25);
      else if (e.key === "-") zoom(1.25);
      else return;
      e.preventDefault();
    },
    wheel(e) {
      if (!e.ctrlKey && !e.metaKey) return; // a plain scroll moves the page
      e.preventDefault();
      zoom(e.deltaY > 0 ? 1.09 : 1 / 1.09);
    },
  };
  for (const [name, fn] of Object.entries(on)) canvas.addEventListener(name, fn, name === "wheel" ? { passive: false } : undefined);

  function zoom(by) {
    want.zoom = bound(want.zoom * by, 0.3, 1.25);
    wake();
  }

  resize();
  document.fonts?.ready.then(wake);

  return {
    zoom,
    reset() {
      Object.assign(want, HOME);
      wake();
    },
    // province: the chosen one (rises), "all" or null; look(bead) → {color, size}
    show(province, look) {
      picked = province;
      beads.forEach((b, i) => {
        const l = look(b);
        wantColor[i].set(l.color);
        wantSize[i] = l.size;
      });
      for (const [code, l] of Object.entries(land)) {
        l.to = code === province ? LIFT : 0;
        l.color.set(code === province ? "#FFFFFF" : land[province] ? "#EFEEE9" : "#FBFAF7");
      }
      moving = true;
      wake();
    },
    dispose() {
      gone = true;
      cancelAnimationFrame(raf);
      sizes.disconnect();
      for (const [name, fn] of Object.entries(on)) canvas.removeEventListener(name, fn);
      scene.traverse((o) => {
        o.geometry?.dispose();
        o.material?.dispose();
      });
      gl.dispose();
    },
  };
}
