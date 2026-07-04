const ReliefViewer = (() => {
  const COLORS = {
    terrain: 0xb8a279,
    ground: 0x9aa873,
    buildings: 0xc0563a,
    roads: 0x2c2c2c,
    railways: 0x6b5840,
    paths: 0x8a6d3b,
    rivers: 0x3f7d8c,
    lakes: 0x2f6d8c,
    ocean: 0x1f5d72,
    forests: 0x3a6b4f,
    grassland: 0x8fae5d,
    parks: 0x6fae7a,
    farmland: 0xd6c36a,
    wetland: 0x5f8a72,
    beach: 0xe6d2a0,
    snow: 0xdfe7ec,
    deserts: 0xcda86a,
  };
  const ORDER = ["terrain", "ground", "ocean", "lakes", "forests", "grassland", "parks",
                 "farmland", "wetland", "beach", "snow", "deserts", "rivers",
                 "paths", "railways", "roads", "buildings"];

  let el, canvas, scene, camera, renderer, controls, group, raf, spinning = false;
  let palette = {};

  function colorOf(name) {
    if (palette[name] != null) return new THREE.Color(palette[name]).getHex();
    return COLORS[name] ?? 0x9a9a9a;
  }

  function ensure() {
    if (renderer) return;
    el = document.getElementById("viewer");
    canvas = document.getElementById("viewerCanvas");
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100000);
    camera.up.set(0, 0, 1);

    controls = new THREE.OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    scene.add(new THREE.HemisphereLight(0xfff6e8, 0x40382c, 0.85));
    const key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(0.6, -0.8, 1).multiplyScalar(1000);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xcfe0ff, 0.35);
    fill.position.set(-0.7, 0.5, 0.4).multiplyScalar(1000);
    scene.add(fill);

    new ResizeObserver(resize).observe(el);
    bindToolbar();
  }

  function resize() {
    if (!renderer || el.hidden) return;
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function material(name) {
    return new THREE.MeshStandardMaterial({
      color: colorOf(name),
      roughness: 0.92,
      metalness: 0.0,
      flatShading: true,
    });
  }

  function addMesh(name, geometry) {
    geometry.computeVertexNormals();
    const m = new THREE.Mesh(geometry, material(name));
    m.userData.layer = name;
    group.add(m);
  }

  function frameModel() {
    const bbox = new THREE.Box3().setFromObject(group);
    const center = bbox.getCenter(new THREE.Vector3());
    const size = bbox.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 1);

    const lift = Math.max(radius * 0.004, 0.1);
    group.children.forEach((c) => {
      if (c.userData.layer && c.userData.layer !== "terrain") c.position.z = lift;
    });

    const planeZ = bbox.min.z;
    const span = Math.max(size.x, size.y) * 1.4;
    const grid = new THREE.GridHelper(span, 20, 0x9a8f78, 0xc9bfa6);
    grid.material.opacity = 0.35;
    grid.material.transparent = true;
    grid.rotation.x = Math.PI / 2;
    grid.position.set(center.x, center.y, planeZ - 0.01);
    group.add(grid);

    controls.target.copy(center);
    camera.near = Math.max(radius * 0.02, 0.05);
    camera.far = radius * 40;
    camera.position.set(center.x + radius * 1.6, center.y - radius * 2.0, center.z + radius * 1.5);
    camera.updateProjectionMatrix();
    controls.minDistance = radius * 0.15;
    controls.maxDistance = radius * 12;
    controls.update();
  }

  function loadSTL(loader, name, buffer) {
    addMesh(name, loader.parse(buffer));
  }

  async function show(blob, isZip, colors) {
    ensure();
    palette = colors || {};
    el.hidden = false;
    document.body.classList.add("viewing");
    if (group) scene.remove(group);
    group = new THREE.Group();
    scene.add(group);

    const loader = new THREE.STLLoader();
    if (isZip) {
      const zip = await JSZip.loadAsync(await blob.arrayBuffer());
      const entries = Object.keys(zip.files).filter((n) => n.toLowerCase().endsWith(".stl"));
      entries.sort((a, b) => rank(a) - rank(b));
      for (const fn of entries) {
        const name = fn.replace(/^.*\//, "").replace(/\.stl$/i, "");
        loadSTL(loader, name, await zip.files[fn].async("arraybuffer"));
      }
    } else {
      loadSTL(loader, "terrain", await blob.arrayBuffer());
    }

    legend();
    resize();
    frameModel();
    if (!raf) tick();
  }

  function rank(fn) {
    const n = fn.replace(/^.*\//, "").replace(/\.stl$/i, "");
    const i = ORDER.indexOf(n);
    return i < 0 ? 99 : i;
  }

  function legend() {
    const box = document.getElementById("viewerLegend");
    const names = group.children.filter((c) => c.userData.layer).map((c) => c.userData.layer);
    box.innerHTML = names.map((n) => {
      const hex = "#" + colorOf(n).toString(16).padStart(6, "0");
      return `<span><i style="background:${hex}"></i>${n}</span>`;
    }).join("");
  }

  function tick() {
    raf = requestAnimationFrame(tick);
    if (spinning) group.rotation.z += 0.0035;
    controls.update();
    renderer.render(scene, camera);
  }

  function xmlEsc(s) {
    return String(s).replace(/[&<>"]/g, c => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function meshXML(geom) {
    const pos = geom.attributes.position.array;
    const map = new Map();
    const verts = [];
    const idx = new Array(pos.length / 3);
    for (let i = 0, v = 0; i < pos.length; i += 3, v++) {
      const k = pos[i].toFixed(4) + " " + pos[i + 1].toFixed(4) + " " + pos[i + 2].toFixed(4);
      let vi = map.get(k);
      if (vi === undefined) { vi = verts.length; map.set(k, vi); verts.push(k); }
      idx[v] = vi;
    }
    const vtx = verts.map(k => {
      const p = k.split(" ");
      return `<vertex x="${p[0]}" y="${p[1]}" z="${p[2]}"/>`;
    }).join("");
    let tri = "";
    for (let i = 0; i < idx.length; i += 3) {
      tri += `<triangle v1="${idx[i]}" v2="${idx[i + 1]}" v3="${idx[i + 2]}"/>`;
    }
    return "<mesh><vertices>" + vtx + "</vertices><triangles>" + tri + "</triangles></mesh>";
  }

  async function exportThreeMF() {
    if (!group) return;
    const meshes = group.children.filter(c => c.userData.layer);
    meshes.sort((a, b) => ORDER.indexOf(a.userData.layer) - ORDER.indexOf(b.userData.layer));
    const asmId = meshes.length + 2;
    let colors = "", objs = "", comps = "", parts = "";
    meshes.forEach((m, i) => {
      const name = m.userData.layer;
      const oid = i + 2;
      const fil = Math.min(i + 1, 16);
      const hex = "#" + colorOf(name).toString(16).padStart(6, "0") + "FF";
      colors += `<m:color color="${hex}"/>`;
      objs += `<object id="${oid}" type="model" pid="1" pindex="${i}">${meshXML(m.geometry)}</object>`;
      comps += `<component objectid="${oid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>`;
      parts += `<part id="${oid}" subtype="normal_part"><metadata key="name" value="${xmlEsc(name)}"/>`
             + `<metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>`
             + `<metadata key="source_object_id" value="${oid}"/>`
             + `<metadata key="source_volume_id" value="0"/>`
             + `<metadata key="extruder" value="${fil}"/></part>`;
    });
    const assembly = `<object id="${asmId}" type="model"><components>${comps}</components></object>`;
    const model = '<?xml version="1.0" encoding="UTF-8"?>\n'
      + '<model unit="millimeter" xml:lang="en-US" '
      + 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
      + 'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">'
      + '<metadata name="Application">Relief Bench</metadata>'
      + `<resources><m:colorgroup id="1">${colors}</m:colorgroup>${objs}${assembly}</resources>`
      + `<build><item objectid="${asmId}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></build></model>`;
    const settings = '<?xml version="1.0" encoding="UTF-8"?>\n'
      + `<config><object id="${asmId}"><metadata key="name" value="Relief Bench"/>${parts}</object></config>`;
    const CT = '<?xml version="1.0" encoding="UTF-8"?>\n'
      + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      + '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      + '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>';
    const RELS = '<?xml version="1.0" encoding="UTF-8"?>\n'
      + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
      + '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
      + 'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>';
    const zip = new JSZip();
    zip.file("[Content_Types].xml", CT);
    zip.file("_rels/.rels", RELS);
    zip.file("3D/3dmodel.model", model);
    zip.file("Metadata/model_settings.config", settings);
    const blob = await zip.generateAsync({ type: "blob" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "relief_bench.3mf"; a.click();
    URL.revokeObjectURL(url);
  }

  function hide() {
    if (el) el.hidden = true;
    document.body.classList.remove("viewing");
  }

  function bindToolbar() {
    document.getElementById("vClose").onclick = hide;
    document.getElementById("vExport").onclick = exportThreeMF;
    document.getElementById("vSpin").onclick = (e) => {
      spinning = !spinning;
      e.currentTarget.classList.toggle("is-on", spinning);
    };
    document.getElementById("vReset").onclick = frameModel;
    document.getElementById("vWire").onclick = (e) => {
      const on = e.currentTarget.classList.toggle("is-on");
      group.children.forEach((c) => { if (c.material) c.material.wireframe = on; });
    };
  }

  function setColor(name, hex) {
    palette[name] = hex;
    if (!group) return;
    group.children.forEach((c) => {
      if (c.userData.layer === name && c.material) c.material.color.set(hex);
    });
    if (!el.hidden) legend();
  }

  return { show, hide, setColor };
})();

window.ReliefViewer = ReliefViewer;
