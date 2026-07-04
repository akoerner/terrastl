const map = L.map("map", { zoomControl: false }).setView([39.1, -106.4], 11);
L.control.zoom({ position: "bottomright" }).addTo(map);

const topo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
  maxZoom: 17, attribution: "© OpenTopoMap, © OpenStreetMap contributors",
});
const imagery = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 19, attribution: "© Esri" }
);
topo.addTo(map);
L.control.layers({ "Topographic": topo, "Imagery": imagery }, null, { position: "bottomright" }).addTo(map);

function readHash() {
  const m = location.hash.match(/^#(-?\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)$/);
  if (m) map.setView([parseFloat(m[1]), parseFloat(m[2])], parseFloat(m[3]));
}
function writeHash() {
  const c = map.getCenter();
  history.replaceState(null, "", `#${c.lat.toFixed(5)}/${c.lng.toFixed(5)}/${map.getZoom()}`);
}
readHash();
map.on("moveend", writeHash);
window.addEventListener("hashchange", readHash);

const drawn = new L.FeatureGroup().addTo(map);
let activeHandler = null;
let current = null;
let editHandler = null;

function disableEdit() {
  if (editHandler) { editHandler.disable(); editHandler = null; }
}
function enableEdit() {
  disableEdit();
  if (!drawn.getLayers().length) return;
  editHandler = new L.EditToolbar.Edit(map, { featureGroup: drawn });
  editHandler.enable();
}

const handlers = {
  rectangle: () => new L.Draw.Rectangle(map, { shapeOptions: shapeStyle() }),
  circle: () => new L.Draw.Circle(map, { shapeOptions: shapeStyle() }),
  polygon: () => new L.Draw.Polygon(map, { shapeOptions: shapeStyle(), allowIntersection: false }),
};

function shapeStyle() {
  return { color: "#c0563a", weight: 2, fillColor: "#c0563a", fillOpacity: 0.12 };
}

function stopActive() {
  if (activeHandler) { activeHandler.disable(); activeHandler = null; }
  document.querySelectorAll(".tool").forEach((b) => b.classList.remove("is-on"));
}

document.getElementById("tools").addEventListener("click", (e) => {
  const btn = e.target.closest(".tool");
  if (!btn) return;
  const tool = btn.dataset.tool;
  if (tool === "clear") {
    stopActive();
    disableEdit();
    drawn.clearLayers();
    current = null;
    if (tileMode.checked) clearTileSelection();
    updateReadout();
    return;
  }
  if (tileMode.checked) return;
  stopActive();
  disableEdit();
  btn.classList.add("is-on");
  activeHandler = handlers[tool]();
  activeHandler.enable();
});

map.on(L.Draw.Event.CREATED, (e) => {
  disableEdit();
  drawn.clearLayers();
  drawn.addLayer(e.layer);
  current = e.layer;
  stopActive();
  enableEdit();
  updateReadout();
});

map.on("draw:editmove draw:editresize draw:editvertex", updateReadout);

function layerToGeoJSON(layer) {
  if (layer instanceof L.Circle) {
    const c = layer.getLatLng();
    const r = layer.getRadius();
    const pts = [];
    const n = 72;
    const latRad = (c.lat * Math.PI) / 180;
    for (let i = 0; i <= n; i++) {
      const a = (i / n) * 2 * Math.PI;
      const dLat = (r * Math.cos(a)) / 111320;
      const dLon = (r * Math.sin(a)) / (111320 * Math.cos(latRad));
      pts.push([c.lng + dLon, c.lat + dLat]);
    }
    return { type: "Polygon", coordinates: [pts] };
  }
  return layer.toGeoJSON().geometry;
}

function geomBounds(geo) {
  let minx = 180, miny = 90, maxx = -180, maxy = -90;
  geo.coordinates[0].forEach(([x, y]) => {
    minx = Math.min(minx, x); maxx = Math.max(maxx, x);
    miny = Math.min(miny, y); maxy = Math.max(maxy, y);
  });
  return [minx, miny, maxx, maxy];
}

function bboxAreaKm2(b) {
  const meanLat = ((b[1] + b[3]) / 2) * Math.PI / 180;
  const kx = 111.32 * Math.cos(meanLat);
  return Math.abs(b[2] - b[0]) * kx * Math.abs(b[3] - b[1]) * 110.57;
}

function fmt(v) { return v.toFixed(3); }

function updateReadout() {
  const go = document.getElementById("go");
  if (!current) {
    document.getElementById("roArea").textContent = "—";
    document.getElementById("roBounds").textContent = "draw a shape";
    go.disabled = true;
    return;
  }
  const geo = layerToGeoJSON(current);
  const b = geomBounds(geo);
  const area = bboxAreaKm2(b);
  document.getElementById("roArea").textContent = area.toLocaleString(undefined, { maximumFractionDigits: 1 }) + " km²";
  document.getElementById("roBounds").textContent = `${fmt(b[1])},${fmt(b[0])} → ${fmt(b[3])},${fmt(b[2])}`;
  go.disabled = false;
}

const searchForm = document.getElementById("searchForm");
const searchStatus = document.getElementById("searchStatus");
let searchTimer = null;

searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = document.getElementById("searchInput").value.trim();
  if (!q) return;
  clearTimeout(searchTimer);
  searchStatus.className = "search__status is-on";
  searchStatus.textContent = "Searching…";
  try {
    const url = "https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q="
      + encodeURIComponent(q);
    const res = await fetch(url, { headers: { Accept: "application/json" } });
    const data = await res.json();
    if (!data.length) {
      searchStatus.textContent = "No match found.";
      searchTimer = setTimeout(() => searchStatus.classList.remove("is-on"), 3500);
      return;
    }
    const r = data[0];
    if (r.boundingbox) {
      const [s, n, w, e] = r.boundingbox.map(Number);
      map.fitBounds([[s, w], [n, e]], { maxZoom: 15 });
    } else {
      map.setView([parseFloat(r.lat), parseFloat(r.lon)], 12);
    }
    searchStatus.textContent = r.display_name;
    searchTimer = setTimeout(() => searchStatus.classList.remove("is-on"), 4500);
  } catch (err) {
    searchStatus.textContent = "Search failed. Try again.";
    searchTimer = setTimeout(() => searchStatus.classList.remove("is-on"), 3500);
  }
});

const exag = document.getElementById("exag");
exag.addEventListener("input", () => {
  document.getElementById("exagVal").textContent = parseFloat(exag.value).toFixed(1) + "×";
});

document.getElementById("dataset").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg__btn");
  if (!btn) return;
  e.currentTarget.querySelectorAll(".seg__btn").forEach((b) => b.classList.remove("is-on"));
  btn.classList.add("is-on");
  const v = btn.dataset.val;
  const needsKey = window.HAS_AW3D30;
  const hints = {
    usgs10m: "3DEP, United States only.",
    cop30: needsKey ? "Copernicus GLO-30, global incl. Europe."
                    : "Copernicus GLO-30, global. Needs an OpenTopography key on the server.",
    aw3d30: needsKey ? "ALOS World 3D, global 30m."
                     : "ALOS World 3D 30m. Needs an OpenTopography key on the server.",
    terrarium: "Global 30m terrain tiles, no key. Covers South Korea, Europe, everywhere.",
  };
  document.getElementById("datasetHint").textContent = hints[v] || "";
  scheduleDatum();
});

document.getElementById("res").addEventListener("click", segSelect);
document.getElementById("reliefStyle").addEventListener("click", (e) => {
  if (!e.target.closest(".seg__btn")) return;
  segSelect(e);
  const word = chosen("reliefStyle") === "inset" ? "inset depth" : "emboss height";
  document.getElementById("biomeLabel").textContent = "Biome " + word;
  document.getElementById("featureLabel").textContent = "Feature " + word;
});
const biomeMm = document.getElementById("biomeMm");
const featureMm = document.getElementById("featureMm");
function setGroupHeights(group, v) {
  document.querySelectorAll(`.lyr[data-group="${group}"] .tune-h`).forEach((el) => { el.value = v; });
}
biomeMm.addEventListener("input", () => {
  const v = parseFloat(biomeMm.value).toFixed(2);
  document.getElementById("biomeVal").textContent = v + " mm";
  setGroupHeights("biome", v);
  const gh = document.querySelector('.tune-h[data-for="ground"]');
  if (gh) gh.value = v;
});
featureMm.addEventListener("input", () => {
  const v = parseFloat(featureMm.value).toFixed(2);
  document.getElementById("featureVal").textContent = v + " mm";
  setGroupHeights("feature", v);
});
document.getElementById("resetTune").addEventListener("click", () => {
  document.querySelectorAll(".tune-h, .tune-w").forEach((el) => { el.value = el.defaultValue; });
  biomeMm.value = biomeMm.defaultValue;
  featureMm.value = featureMm.defaultValue;
  document.getElementById("biomeVal").textContent = parseFloat(biomeMm.value).toFixed(2) + " mm";
  document.getElementById("featureVal").textContent = parseFloat(featureMm.value).toFixed(2) + " mm";
});
function segSelect(e) {
  const btn = e.target.closest(".seg__btn");
  if (!btn) return;
  e.currentTarget.querySelectorAll(".seg__btn").forEach((b) => b.classList.remove("is-on"));
  btn.classList.add("is-on");
}

function chosen(id) { return document.querySelector(`#${id} .is-on`).dataset.val; }

const tileMode = document.getElementById("tileMode");
const gridLayer = new L.LayerGroup().addTo(map);
const selLayer = new L.LayerGroup().addTo(map);

const selectedCells = new Map();
let activeKey = null;
let lastTileMeters = null;
let datumTimer = null;

function cellKey(s, w) { return `${s.toFixed(6)}_${w.toFixed(6)}`; }

function cellGeoJSON(c) {
  return { type: "Polygon", coordinates: [[[c.w, c.s], [c.e, c.s], [c.e, c.n], [c.w, c.n], [c.w, c.s]]] };
}

function clearTileSelection() {
  selectedCells.clear();
  activeKey = null;
  selLayer.clearLayers();
  const note = document.getElementById("datumAuto");
  if (note) note.textContent = "";
}

function renderSelection() {
  selLayer.clearLayers();
  drawn.clearLayers();
  current = null;
  selectedCells.forEach((c, key) => {
    const isActive = key === activeKey;
    const rect = L.rectangle([[c.s, c.w], [c.n, c.e]], {
      color: "#c0563a", weight: isActive ? 3 : 1.5,
      fillColor: "#c0563a", fillOpacity: isActive ? 0.18 : 0.08,
      dashArray: isActive ? null : "4 3",
    });
    rect.on("click", () => toggleCell(c.s, c.w, c.n, c.e));
    selLayer.addLayer(rect);
    if (isActive) { drawn.addLayer(rect); current = rect; }
  });
  updateReadout();
}

function toggleCell(s, w, n, e) {
  const key = cellKey(s, w);
  if (!selectedCells.has(key)) {
    selectedCells.set(key, { s, w, n, e });
    activeKey = key;
  } else if (activeKey !== key) {
    activeKey = key;
  } else {
    selectedCells.delete(key);
    activeKey = selectedCells.size ? [...selectedCells.keys()].pop() : null;
  }
  renderSelection();
  scheduleDatum();
}

function scheduleDatum() {
  clearTimeout(datumTimer);
  const note = document.getElementById("datumAuto");
  if (!tileMode.checked || selectedCells.size === 0) {
    if (note) note.textContent = "";
    return;
  }
  if (note) note.textContent = `Probing shared base across ${selectedCells.size} tile(s)…`;
  datumTimer = setTimeout(probeDatum, 350);
}

async function probeDatum() {
  const note = document.getElementById("datumAuto");
  const cells = [...selectedCells.values()].map(cellGeoJSON);
  try {
    const res = await fetch("/api/datum", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cells, dataset: chosen("dataset") }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "probe failed");
    document.getElementById("datumM").value = data.datum_m;
    if (note) note.textContent = `Shared base ${data.datum_m} m across ${data.tiles} tile(s) (auto)`;
  } catch (err) {
    if (note) note.textContent = "Could not probe shared base: " + err.message;
  }
}

function setScaleFixed(fixed) {
  document.querySelectorAll("#scaleMode .seg__btn").forEach((b) =>
    b.classList.toggle("is-on", b.dataset.val === (fixed ? "fixed" : "fit")));
  document.getElementById("scaleDenomWrap").style.display = fixed ? "" : "none";
  document.getElementById("scaleHint").style.display = fixed ? "" : "none";
}

document.getElementById("scaleMode").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg__btn");
  if (!btn) return;
  setScaleFixed(btn.dataset.val === "fixed");
});

function setShapeToolsEnabled(enabled) {
  document.querySelectorAll('#tools .tool').forEach((b) => {
    if (b.dataset.tool === "clear") return;
    b.disabled = !enabled;
    b.classList.toggle("is-disabled", !enabled);
  });
}

function toggleTiles() {
  const on = tileMode.checked;
  document.getElementById("tileOpts").style.display = on ? "" : "none";
  document.getElementById("scaleField").style.display = on ? "none" : "";
  document.getElementById("shapeField").style.display = on ? "none" : "";
  setShapeToolsEnabled(!on);
  stopActive();
  disableEdit();
  drawn.clearLayers();
  current = null;
  clearTileSelection();
  lastTileMeters = null;
  updateReadout();
  refreshGrid();
}
tileMode.addEventListener("change", toggleTiles);

document.getElementById("tileScaleMode").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg__btn");
  if (!btn) return;
  e.currentTarget.querySelectorAll(".seg__btn").forEach((b) => b.classList.remove("is-on"));
  btn.classList.add("is-on");
  document.getElementById("tileDenomWrap").style.display =
    btn.dataset.val === "fixed" ? "" : "none";
  refreshGrid();
});
document.getElementById("baseplateMm").addEventListener("input", refreshGrid);
document.getElementById("tileDenom").addEventListener("input", refreshGrid);
map.on("moveend zoomend", refreshGrid);

function plateMm() { return parseFloat(document.getElementById("baseplateMm").value) || 200; }

function niceRound(x) {
  if (!(x > 0)) return 1000;
  const e = Math.pow(10, Math.floor(Math.log10(x)));
  const f = x / e;
  const n = f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10;
  return n * e;
}

function viewMetersWidth() {
  const b = map.getBounds();
  const latMid = (b.getNorth() + b.getSouth()) / 2;
  return (b.getEast() - b.getWest()) * 111320 * Math.cos(latMid * Math.PI / 180);
}

// Ground metres covered by one plate. Auto mode derives this from the zoom
// (about three plates across the view, snapped to a round value); fixed mode
// uses the entered scale.
function tileMeters() {
  if (tileScaleVal() === "fixed") {
    const denom = parseFloat(document.getElementById("tileDenom").value);
    return denom > 0 ? plateMm() * denom / 1000.0 : 0;
  }
  return niceRound(viewMetersWidth() / 3);
}

function tileScaleVal() {
  const on = document.querySelector("#tileScaleMode .is-on");
  return on ? on.dataset.val : "auto";
}

function tileDenom() {
  return Math.round(tileMeters() * 1000.0 / plateMm());
}

function fmtGround(m) {
  return m >= 1000 ? (m / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 }) + " km"
                   : Math.round(m) + " m";
}

function chosen(id) { return document.querySelector(`#${id} .is-on`).dataset.val; }

function refreshGrid() {
  gridLayer.clearLayers();
  if (!tileMode.checked) return;
  const tm = tileMeters();
  if (tm <= 0) return;
  if (lastTileMeters !== null && Math.abs(tm - lastTileMeters) > 1e-6) clearTileSelection();
  lastTileMeters = tm;
  const ts = document.getElementById("tileScaleReadout");
  if (ts) ts.textContent = `Plate ≈ ${fmtGround(tm)} across · scale 1:${tileDenom().toLocaleString()}`;
  const b = map.getBounds();
  const cellLat = tm / 111320;
  const i0 = Math.floor(b.getSouth() / cellLat), i1 = Math.ceil(b.getNorth() / cellLat);

  let count = 0;
  for (let i = i0; i < i1; i++) {
    const s = i * cellLat, n = (i + 1) * cellLat;
    const cellLon = tm / (111320 * Math.cos(((s + n) / 2) * Math.PI / 180));
    const j0 = Math.floor(b.getWest() / cellLon), j1 = Math.ceil(b.getEast() / cellLon);
    count += (j1 - j0);
    if (count > 800) {
      gridLayer.clearLayers();
      document.getElementById("tileHint").textContent =
        "Zoom in until the plate grid appears, then click a cell to pick the plate.";
      return;
    }
  }
  document.getElementById("tileHint").textContent =
    "Click a grid cell to pick the plate. Each cell is one printable square at this scale.";
  for (let i = i0; i < i1; i++) {
    const s = i * cellLat, n = (i + 1) * cellLat;
    const cellLon = tm / (111320 * Math.cos(((s + n) / 2) * Math.PI / 180));
    const j0 = Math.floor(b.getWest() / cellLon), j1 = Math.ceil(b.getEast() / cellLon);
    for (let j = j0; j < j1; j++) {
      const w = j * cellLon, ee = (j + 1) * cellLon;
      const rect = L.rectangle([[s, w], [n, ee]],
        { color: "#3a6b4f", weight: 1, fillColor: "#3a6b4f", fillOpacity: 0.04 });
      rect.on("click", () => toggleCell(s, w, n, ee));
      gridLayer.addLayer(rect);
    }
  }
}

function selectCell(s, w, n, e) {
  toggleCell(s, w, n, e);
}

function layerColors() {
  const out = {};
  document.querySelectorAll(".swatch[data-for]").forEach((s) => {
    out[s.dataset.for] = s.value;
  });
  return out;
}

function collectOverrides() {
  const ov = {};
  document.querySelectorAll(".tune-h[data-for]").forEach((el) => {
    (ov[el.dataset.for] = ov[el.dataset.for] || {}).h = parseFloat(el.value);
  });
  document.querySelectorAll(".tune-w[data-for]").forEach((el) => {
    (ov[el.dataset.for] = ov[el.dataset.for] || {}).w = parseFloat(el.value);
  });
  return ov;
}

document.querySelectorAll(".swatch[data-for]").forEach((s) => {
  s.addEventListener("input", () => ReliefViewer.setColor(s.dataset.for, s.value));
  s.addEventListener("click", (e) => e.stopPropagation());
});

let lastBlob = null;
let lastName = "terrain.stl";
let lastToken = null;
let lastStats = null;
let overlaysBuilt = false;
let rebuildTimer = null;
let running = false;

document.getElementById("exportFormat").addEventListener("click", segSelect);

function exportFmt() { return chosen("exportFormat"); }

function tileConfig() {
  if (!tileMode.checked) return null;
  const cfg = {
    edges: {
      n: document.getElementById("edge-n").value,
      e: document.getElementById("edge-e").value,
      s: document.getElementById("edge-s").value,
      w: document.getElementById("edge-w").value,
    },
    fillet_mm: parseFloat(document.getElementById("filletMm").value) || 0,
    bevel_mm: parseFloat(document.getElementById("bevelMm").value) || 0,
    bevel_edges: {},
  };
  document.querySelectorAll(".bevel-edge:checked").forEach((c) => { cfg.bevel_edges[c.value] = true; });
  return cfg;
}

document.getElementById("downloadKey").addEventListener("click", async (ev) => {
  const btn = ev.currentTarget;
  btn.disabled = true;
  try {
    const res = await fetch("/api/key", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        size_mm: plateMm(),
        base_mm: parseFloat(document.getElementById("baseMm").value),
      }),
    });
    if (!res.ok) throw new Error((await res.json()).error || "key build failed");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "hourglass_key.stl";
    a.click();
    URL.revokeObjectURL(url);
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
  }
});

function buildPayload(format) {
  const layers = [...document.querySelectorAll('#layers input[type="checkbox"]:checked')].map((i) => i.value);
  const payload = {
    geometry: layerToGeoJSON(current),
    dataset: chosen("dataset"),
    max_dim: parseInt(chosen("res"), 10),
    layers,
    exaggeration: parseFloat(exag.value),
    size_mm: parseFloat(document.getElementById("sizeMm").value),
    base_mm: parseFloat(document.getElementById("baseMm").value),
    relief_style: chosen("reliefStyle"),
    biome_mm: parseFloat(biomeMm.value),
    feature_mm: parseFloat(featureMm.value),
    overrides: collectOverrides(),
    ground_fill: document.getElementById("groundFill").checked,
    colors: layerColors(),
    format: format || "zip",
  };
  const nm = document.getElementById("tileName").value.trim();
  if (nm) payload.name = nm;
  const d = parseFloat(document.getElementById("datumM").value);
  if (!Number.isNaN(d)) payload.datum_m = d;

  if (tileMode.checked) {
    if (tileScaleVal() === "fixed") {
      payload.scale_denom = parseFloat(document.getElementById("tileDenom").value);
    } else {
      const gb = geomBounds(layerToGeoJSON(current));
      const latMid = (gb[1] + gb[3]) / 2 * Math.PI / 180;
      const groundW = (gb[2] - gb[0]) * 111320 * Math.cos(latMid);
      payload.scale_denom = Math.round(groundW * 1000 / plateMm());
    }
    payload.tile = tileConfig();
  } else if (chosen("scaleMode") === "fixed") {
    payload.scale_denom = parseFloat(document.getElementById("scaleDenom").value);
  }
  return payload;
}

async function postJSON(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    const e = new Error(err.error || "Request failed");
    e.status = res.status;
    throw e;
  }
  const stats = JSON.parse(res.headers.get("X-Stats") || "{}");
  const filename = res.headers.get("X-Filename") || "terrastl.zip";
  const blob = await res.blob();
  return { blob, stats, filename };
}

async function render(r) {
  const isZip = r.filename.endsWith(".zip") || r.blob.type.includes("zip");
  lastStats = r.stats;
  if (r.stats.token) lastToken = r.stats.token;
  if (r.stats.datum_m != null) document.getElementById("datumM").placeholder = r.stats.datum_m + " m (last)";
  await ReliefViewer.show(r.blob, isZip, layerColors());
}

function statusNote(stats, dataset) {
  let note = `${stats.triangles?.toLocaleString() || "?"} triangles · `
    + `elevation ${stats.elev_min_m}–${stats.elev_max_m} m · base ${stats.base_mm} mm`
    + (stats.layers?.length ? ` · built: ${stats.layers.join(", ")}` : " · terrain only");
  if (stats.source_fallback) note += ` · no ${dataset} data here, used Global 30m instead`;
  if (stats.dropped?.length) note += ` · skipped: ${stats.dropped.join(", ")}`;
  if (stats.datum_clamped) {
    note += ` · ⚠ this plate sits ${stats.below_datum_m} m below the pinned datum `
      + `(only ${stats.datum_headroom_m} m of base headroom); lower the datum to `
      + `${stats.terrain_min_m} m or thicken the base`;
  }
  return note;
}

document.getElementById("go").addEventListener("click", async () => {
  if (!current || running) return;
  running = true;
  const go = document.getElementById("go");
  const status = document.getElementById("status");
  const dataset = chosen("dataset");
  const payload = buildPayload("zip");
  const featureLayers = payload.layers.filter((l) => l !== "ocean");
  overlaysBuilt = false;
  go.classList.add("is-busy");
  go.textContent = "Sampling terrain…";
  status.className = "status";
  status.textContent = "Fetching DEM…";

  try {
    const baseRes = await postJSON("/api/base", payload);
    await render(baseRes);
    lastToken = baseRes.stats.token;
    const apply = document.getElementById("applyChanges");
    if (apply) apply.disabled = false;
    const upd = document.getElementById("updateFeatures");
    if (upd) upd.disabled = false;
    if (featureLayers.length) {
      status.textContent = "Base ready · fetching OSM overlays…";
      go.textContent = "Fetching overlays…";
      const ovRes = await postJSON("/api/overlays",
        Object.assign(buildPayload("zip"), { token: lastToken }));
      await render(ovRes);
      overlaysBuilt = true;
      status.className = "status ok";
      status.textContent = "Done · " + statusNote(ovRes.stats, dataset);
    } else {
      status.className = "status ok";
      status.textContent = "Done · " + statusNote(baseRes.stats, dataset);
    }
    lastBlob = null;
    lastName = (document.getElementById("tileName").value.trim() || "terrastl") + "." + exportFmt();
  } catch (err) {
    status.className = "status err";
    status.textContent = err.message;
  } finally {
    running = false;
    go.classList.remove("is-busy");
    go.textContent = "Generate STL";
  }
});

function injectSliders() {
  document.querySelectorAll(".tune-h, .tune-w").forEach((num) => {
    if (num.dataset.slider) return;
    num.dataset.slider = "1";
    const r = document.createElement("input");
    r.type = "range";
    r.className = "tune-range";
    r.min = num.min || 0.1;
    r.max = num.max || 3;
    r.step = num.step || 0.05;
    r.value = num.value;
    r.title = num.title || "";
    r.style.cssText = "display:block;width:100%;margin-top:3px;";
    r.addEventListener("input", () => { num.value = r.value; });
    num.addEventListener("input", () => { r.value = num.value; });
    num.insertAdjacentElement("afterend", r);
  });
}

function syncSliders() {
  document.querySelectorAll(".tune-h, .tune-w").forEach((num) => {
    const r = num.nextElementSibling;
    if (r && r.classList.contains("tune-range")) r.value = num.value;
  });
}

injectSliders();
biomeMm.addEventListener("input", syncSliders);
featureMm.addEventListener("input", syncSliders);
document.getElementById("resetTune").addEventListener("click", () => setTimeout(syncSliders, 0));

async function applyChanges() {
  if (!lastToken || running) return;
  const apply = document.getElementById("applyChanges");
  const status = document.getElementById("status");
  if (apply) { apply.disabled = true; apply.textContent = "Applying…"; }
  try {
    const r = await postJSON("/api/rebuild",
      Object.assign(buildPayload("zip"), { token: lastToken }));
    await render(r);
    status.className = "status ok";
    status.textContent = "Updated · " + statusNote(r.stats, chosen("dataset"));
  } catch (err) {
    if (err.status === 410) { overlaysBuilt = false; lastToken = null; }
    status.className = "status err";
    status.textContent = err.message;
  } finally {
    if (apply) { apply.disabled = false; apply.textContent = "Apply changes"; }
  }
}

const applyBtn = document.getElementById("applyChanges");
if (applyBtn) applyBtn.addEventListener("click", applyChanges);

async function updateFeatures() {
  if (!lastToken || running) return;
  running = true;
  const btn = document.getElementById("updateFeatures");
  const status = document.getElementById("status");
  if (btn) { btn.disabled = true; btn.textContent = "Fetching…"; }
  status.className = "status";
  status.textContent = "Re-fetching OSM overlays…";
  try {
    const r = await postJSON("/api/overlays",
      Object.assign(buildPayload("zip"), { token: lastToken }));
    await render(r);
    overlaysBuilt = true;
    status.className = "status ok";
    status.textContent = "Updated · " + statusNote(r.stats, chosen("dataset"));
  } catch (err) {
    if (err.status === 410) { lastToken = null; overlaysBuilt = false; }
    status.className = "status err";
    status.textContent = err.message;
  } finally {
    running = false;
    if (btn) { btn.disabled = false; btn.textContent = "Update features (re-fetch OSM)"; }
  }
}
const updBtn = document.getElementById("updateFeatures");
if (updBtn) updBtn.addEventListener("click", updateFeatures);

document.getElementById("pinDatum").addEventListener("click", () => {
  if (lastStats && lastStats.datum_m != null) document.getElementById("datumM").value = lastStats.datum_m;
});

function triggerDownload(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}

async function downloadFmt(fmt) {
  if (!lastToken) return;
  const status = document.getElementById("status");
  try {
    const r = await postJSON("/api/rebuild",
      Object.assign(buildPayload(fmt), { token: lastToken, preview: false }));
    triggerDownload(r.blob, r.filename);
  } catch (err) {
    status.className = "status err";
    status.textContent = err.message;
  }
}

document.getElementById("vDownload").addEventListener("click", () => downloadFmt(exportFmt() === "3mf" ? "stl" : exportFmt()));

updateReadout();
