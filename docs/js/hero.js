/* Hero 3D scene: a procedural Electrical Submersible Pump string inside a well casing.
   Scroll drives the camera along the string, explodes the stages apart and shows fault vibration. */
window.Hero = (function () {
  const canvas = document.getElementById("hero3d");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x060b12, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060b12, 0.035);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);

  // lights
  scene.add(new THREE.HemisphereLight(0x9cc8ff, 0x0b1520, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(6, 10, 8); scene.add(key);
  const rim = new THREE.PointLight(0xf2a600, 30, 30); rim.position.set(-5, 2, -4); scene.add(rim);
  const rim2 = new THREE.PointLight(0x19c3b1, 25, 30); rim2.position.set(5, -6, 3); scene.add(rim2);

  const steel = new THREE.MeshStandardMaterial({ color: 0x8796a3, metalness: 0.85, roughness: 0.32 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b3946, metalness: 0.8, roughness: 0.45 });
  const amber = new THREE.MeshStandardMaterial({ color: 0xf2a600, metalness: 0.5, roughness: 0.3, emissive: 0x3a2600 });
  const teal = new THREE.MeshStandardMaterial({ color: 0x19c3b1, metalness: 0.4, roughness: 0.35, emissive: 0x04332e });

  const pump = new THREE.Group(); scene.add(pump);
  const parts = []; // {mesh, baseY, explode}
  function add(mesh, y, explode) { mesh.position.y = y; pump.add(mesh); parts.push({ mesh, baseY: y, explode }); return mesh; }
  const cyl = (r, h, m, seg = 48) => new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), m);

  // bottom -> top: sensor, motor (with fins), protector, intake, 12 stages, discharge head
  let y = -9;
  add(cyl(0.45, 0.6, dark), y, -1.2); y += 0.9;
  const motor = add(cyl(0.6, 4.2, steel), y + 2.1, -0.9);
  for (let i = 0; i < 18; i++) { const fin = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.035, 8, 48), dark); fin.rotation.x = Math.PI / 2; fin.position.y = -1.9 + i * 0.22; motor.add(fin); }
  y += 4.4;
  add(cyl(0.55, 1.4, dark), y + 0.7, -0.4); y += 1.6;
  const intake = add(cyl(0.58, 0.9, steel), y + 0.45, -0.1);
  for (let i = 0; i < 10; i++) { const s = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.5, 0.05), amber); const a = i / 10 * Math.PI * 2; s.position.set(Math.cos(a) * 0.6, 0, Math.sin(a) * 0.6); s.rotation.y = -a; intake.add(s); }
  y += 1.1;
  const stages = [];
  for (let i = 0; i < 12; i++) {
    const g = new THREE.Group();
    const housing = cyl(0.62, 0.42, i % 2 ? steel : dark); g.add(housing);
    const imp = new THREE.Group();
    for (let b = 0; b < 7; b++) { const blade = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.06, 0.12), teal); const a = b / 7 * Math.PI * 2; blade.position.set(Math.cos(a) * 0.38, 0.27, Math.sin(a) * 0.38); blade.rotation.y = -a + 0.5; imp.add(blade); }
    g.add(imp); g.userData.imp = imp;
    add(g, y + i * 0.48, 0.25 + i * 0.12); stages.push(g);
  }
  y += 12 * 0.48 + 0.2;
  add(cyl(0.5, 0.8, amber), y + 0.3, 1.9);
  add(cyl(0.18, 6, dark), y + 3.6, 2.0); // tubing

  // shaft
  const shaft = cyl(0.08, 18, amber, 12); shaft.position.y = -1; pump.add(shaft);

  // casing (glass tube)
  const casing = new THREE.Mesh(new THREE.CylinderGeometry(1.35, 1.35, 26, 64, 1, true),
    new THREE.MeshPhysicalMaterial({ color: 0x5fb3ff, transparent: true, opacity: 0.08, roughness: 0.1, metalness: 0, side: THREE.DoubleSide }));
  casing.position.y = -1; scene.add(casing);
  const casingLines = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(1.36, 1.36, 26, 24, 12, true)),
    new THREE.LineBasicMaterial({ color: 0x1d3245, transparent: true, opacity: 0.6 }));
  casingLines.position.y = -1; scene.add(casingLines);

  // oil particles flowing upward
  const N = 1400, pos = new Float32Array(N * 3), spd = new Float32Array(N);
  for (let i = 0; i < N; i++) { const a = Math.random() * Math.PI * 2, r = 0.75 + Math.random() * 0.55; pos[i * 3] = Math.cos(a) * r; pos[i * 3 + 1] = -14 + Math.random() * 26; pos[i * 3 + 2] = Math.sin(a) * r; spd[i] = 0.6 + Math.random(); }
  const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const particles = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xf2a600, size: 0.045, transparent: true, opacity: 0.8, depthWrite: false }));
  scene.add(particles);

  // vibration rings
  const rings = [];
  for (let i = 0; i < 4; i++) {
    const r = new THREE.Mesh(new THREE.RingGeometry(0.7, 0.74, 64), new THREE.MeshBasicMaterial({ color: 0xff5a4e, transparent: true, opacity: 0, side: THREE.DoubleSide }));
    r.rotation.x = Math.PI / 2; scene.add(r); rings.push(r);
  }

  const state = { progress: 0, explode: 0, fault: 0, shake: 0, visible: true };
  const faultColors = [0x19c3b1, 0x3d8bfd, 0xff5a4e];
  function resize() { const w = window.innerWidth, h = window.innerHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  window.addEventListener("resize", resize); resize();

  let mx = 0, my = 0;
  window.addEventListener("pointermove", e => { mx = e.clientX / window.innerWidth - 0.5; my = e.clientY / window.innerHeight - 0.5; });

  const clock = new THREE.Clock();
  function tick() {
    requestAnimationFrame(tick);
    if (!state.visible) return;
    const t = clock.getElapsedTime(), dt = Math.min(clock.getDelta(), 0.05) || 0.016;
    const p = state.progress;
    // camera path: orbit + descend
    const ang = 0.6 + p * 2.6 + mx * 0.3;
    const rad = 9.5 - p * 3.5;
    const cy = 4 - p * 12;
    camera.position.set(Math.sin(ang) * rad, cy + 1.5 - my * 1.5, Math.cos(ang) * rad);
    const off = window.innerWidth > 900 ? -3.2 * (1 - Math.min(1, p * 3)) : 0;
    const rx = Math.cos(ang) * off, rz = -Math.sin(ang) * off;
    camera.position.x += rx; camera.position.z += rz; camera.lookAt(rx, cy - 0.5, rz);
    // explode + spin
    parts.forEach(o => { o.mesh.position.y = o.baseY + o.explode * state.explode; });
    stages.forEach((g, i) => { g.userData.imp.rotation.y = t * 6 + i * 0.3; });
    shaft.rotation.y = t * 6;
    pump.rotation.y = Math.sin(t * 0.25) * 0.15;
    // fault vibration
    const sh = state.shake;
    pump.position.x = Math.sin(t * 55) * 0.03 * sh; pump.position.z = Math.cos(t * 47) * 0.03 * sh;
    teal.color.setHex(faultColors[state.fault] || 0x19c3b1);
    teal.emissive.setHex(state.fault ? 0x2a0a08 : 0x04332e);
    rings.forEach((r, i) => {
      const ph = ((t * 0.8 + i / rings.length) % 1);
      r.scale.setScalar(1 + ph * 2.2); r.material.opacity = sh * (1 - ph) * 0.6; r.position.y = cy - 0.5;
      r.material.color.setHex(faultColors[state.fault] || 0xff5a4e);
    });
    const a = pg.attributes.position.array;
    for (let i = 0; i < N; i++) { a[i * 3 + 1] += spd[i] * 0.03; if (a[i * 3 + 1] > 12) a[i * 3 + 1] = -14; }
    pg.attributes.position.needsUpdate = true;
    renderer.render(scene, camera);
  }
  tick();
  return { state, renderer };
})();
