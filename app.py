import io
import json
import os
import re
import threading
import time
import uuid
import zipfile

from flask import Flask, request, jsonify, send_file, render_template

from core import build
from core.stl import write_binary_stl, combine_meshes, threemf_bytes

app = Flask(__name__)
API_KEY = os.environ.get("OPENTOPO_API_KEY", "")

_JOBS = {}
_JOBS_LOCK = threading.Lock()
_JOB_TTL = 1800.0
_JOB_MAX = 24


def _cache_put(ctx):
    token = uuid.uuid4().hex
    now = time.time()
    with _JOBS_LOCK:
        _JOBS[token] = (now, ctx)
        stale = [k for k, (t, _) in _JOBS.items() if now - t > _JOB_TTL]
        for k in stale:
            _JOBS.pop(k, None)
        if len(_JOBS) > _JOB_MAX:
            for k in sorted(_JOBS, key=lambda k: _JOBS[k][0])[:len(_JOBS) - _JOB_MAX]:
                _JOBS.pop(k, None)
    return token


def _cache_get(token):
    with _JOBS_LOCK:
        item = _JOBS.get(token)
        if not item:
            return None
        _JOBS[token] = (time.time(), item[1])
        return item[1]


def _safe_name(s):
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", (s or "").strip()).strip("-")
    return s[:60]


def _job_name(data, geom_bounds):
    name = _safe_name(data.get("name"))
    if name:
        return name
    w, s, e, n = geom_bounds
    return f"tile_{abs(s):.3f}_{abs(w):.3f}_{uuid.uuid4().hex[:6]}"


def _prepare_kwargs(data, fixed_scale, tile_aligned=False):
    return dict(
        size_mm=float(data.get("size_mm", 150.0)),
        base_mm=float(data.get("base_mm", 2.0)),
        exaggeration=float(data.get("exaggeration", 2.0)),
        max_dim=int(data.get("max_dim", 700)),
        fixed_scale=fixed_scale,
        datum_m=(float(data["datum_m"]) if data.get("datum_m") is not None else None),
        api_key=API_KEY,
        tile_aligned=tile_aligned,
    )


def _frame_kwargs(data, fixed_scale):
    return dict(
        size_mm=float(data.get("size_mm", 150.0)),
        base_mm=float(data.get("base_mm", 2.0)),
        exaggeration=float(data.get("exaggeration", 2.0)),
        fixed_scale=fixed_scale,
        datum_m=(float(data["datum_m"]) if data.get("datum_m") is not None else None),
    )


def _assemble_kwargs(data, tile, layers):
    return dict(
        relief_style=data.get("relief_style", "emboss"),
        relief_mm=float(data.get("relief_mm", 0.4)),
        biome_mm=(float(data["biome_mm"]) if data.get("biome_mm") is not None else None),
        feature_mm=(float(data["feature_mm"]) if data.get("feature_mm") is not None else None),
        overrides=data.get("overrides") or {},
        ground_fill=bool(data.get("ground_fill")),
        tile=tile,
        layers=layers,
    )


def _parse_tile(td):
    if not (td and td.get("edges")):
        return None
    allowed = {"tongue", "groove", "key", "flat"}
    edges = {k: v for k, v in td["edges"].items()
             if k in ("n", "e", "s", "w") and v in allowed}
    bevel_edges = {k: bool(v) for k, v in (td.get("bevel_edges") or {}).items()
                   if k in ("n", "e", "s", "w")}
    return {
        "edges": edges,
        "fillet_mm": max(0.0, float(td.get("fillet_mm") or 0.0)),
        "bevel_mm": max(0.0, float(td.get("bevel_mm") or 0.0)),
        "bevel_edges": bevel_edges,
    }


def _valid_layers(data):
    valid = set(build.featmod.LAYERS) | {"ocean"}
    return [l for l in data.get("layers", []) if l in valid]


def _pack(meshes, fmt, base, colors, stats, preview):
    if preview:
        if len(meshes) == 1:
            buf = io.BytesIO()
            write_binary_stl(next(iter(meshes.values())), buf)
            buf.seek(0)
            return buf, "model/stl", f"{base}.stl"
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, tris in meshes.items():
                sbuf = io.BytesIO()
                write_binary_stl(tris, sbuf)
                zf.writestr(f"{name}.stl", sbuf.getvalue())
        zbuf.seek(0)
        return zbuf, "application/zip", f"{base}.zip"

    if fmt == "3mf":
        data = threemf_bytes(meshes, colors=colors)
        buf = io.BytesIO(data if isinstance(data, bytes) else bytes(data))
        return buf, "model/3mf", f"{base}.3mf"

    if fmt == "stl" or len(meshes) == 1:
        buf = io.BytesIO()
        write_binary_stl(combine_meshes(meshes.values()), buf)
        buf.seek(0)
        return buf, "model/stl", f"{base}.stl"

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, tris in meshes.items():
            sbuf = io.BytesIO()
            write_binary_stl(tris, sbuf)
            zf.writestr(f"{base}_{name}.stl", sbuf.getvalue())
        cbuf = io.BytesIO()
        write_binary_stl(combine_meshes(meshes.values()), cbuf)
        zf.writestr(f"{base}_combined.stl", cbuf.getvalue())
    zbuf.seek(0)
    return zbuf, "application/zip", f"{base}.zip"


def _respond(meshes, stats, data, token=None, preview=False):
    stats = dict(stats)
    if token:
        stats["token"] = token
    fmt = data.get("format", "zip")
    base = _job_name(data, stats.get("bounds") or (0, 0, 0, 0))
    buf, mime, dl = _pack(meshes, fmt, base, data.get("colors") or {}, stats, preview)
    resp = send_file(buf, mimetype=mime, as_attachment=True, download_name=dl)
    resp.headers["X-Stats"] = json.dumps(stats, separators=(",", ":"))
    resp.headers["X-Filename"] = dl
    return resp


@app.route("/")
def index():
    return render_template("index.html", has_aw3d30=bool(API_KEY))


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    geometry = data.get("geometry")
    if not geometry:
        return jsonify({"error": "No geometry supplied."}), 400

    dataset = data.get("dataset", "usgs10m")
    layers = _valid_layers(data)
    scale_denom = data.get("scale_denom")
    fixed_scale = (1000.0 / float(scale_denom)) if scale_denom else None
    tile = _parse_tile(data.get("tile"))

    try:
        ctx = build.prepare_terrain(geometry, dataset, session=None,
                                    **_prepare_kwargs(data, fixed_scale, tile_aligned=bool(tile)))
        ctx["layers"] = layers
        build.fetch_overlays(ctx, layers, ground_fill=bool(data.get("ground_fill")))
        meshes, stats = build.assemble(ctx, **_assemble_kwargs(data, tile, layers))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 502

    stats["bounds"] = ctx["bounds"]
    token = _cache_put(ctx)
    return _respond(meshes, stats, data, token)


@app.route("/api/base", methods=["POST"])
def base():
    """Fast terrain-only pass (no OSM). Returns a base STL plus a token the
    overlay and rebuild passes reuse so the DEM is fetched only once."""
    data = request.get_json(force=True)
    geometry = data.get("geometry")
    if not geometry:
        return jsonify({"error": "No geometry supplied."}), 400

    dataset = data.get("dataset", "usgs10m")
    layers = _valid_layers(data)
    base_layers = [l for l in layers if l == "ocean"]
    scale_denom = data.get("scale_denom")
    fixed_scale = (1000.0 / float(scale_denom)) if scale_denom else None
    tile = _parse_tile(data.get("tile"))

    try:
        ctx = build.prepare_terrain(geometry, dataset, session=None,
                                    **_prepare_kwargs(data, fixed_scale, tile_aligned=bool(tile)))
        ctx["layers"] = layers
        meshes, stats = build.assemble(ctx, **_assemble_kwargs(data, tile, base_layers))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 502

    stats["bounds"] = ctx["bounds"]
    stats["phase"] = "base"
    token = _cache_put(ctx)
    return _respond(meshes, stats, data, token, preview=True)


@app.route("/api/overlays", methods=["POST"])
def overlays():
    """Second pass for a cached job: fetch OSM, build everything."""
    data = request.get_json(force=True)
    ctx = _cache_get(data.get("token", ""))
    if ctx is None:
        return jsonify({"error": "expired", "reason": "Session expired, regenerate."}), 410

    layers = _valid_layers(data) or ctx.get("layers", [])
    tile = _parse_tile(data.get("tile"))
    scale_denom = data.get("scale_denom")
    fixed_scale = (1000.0 / float(scale_denom)) if scale_denom else None
    try:
        build.reframe(ctx, **_frame_kwargs(data, fixed_scale))
        build.fetch_overlays(ctx, layers, ground_fill=bool(data.get("ground_fill")))
        meshes, stats = build.assemble(ctx, **_assemble_kwargs(data, tile, layers))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 502

    stats["bounds"] = ctx["bounds"]
    stats["phase"] = "overlays"
    return _respond(meshes, stats, data, data["token"], preview=True)


@app.route("/api/rebuild", methods=["POST"])
def rebuild():
    """Rebuild meshes from a cached job with new heights/widths/style/tile.
    No DEM or OSM refetch; reuses cached terrain and classified geometry."""
    data = request.get_json(force=True)
    ctx = _cache_get(data.get("token", ""))
    if ctx is None:
        return jsonify({"error": "expired", "reason": "Session expired, regenerate."}), 410

    layers = _valid_layers(data) or ctx.get("layers", [])
    tile = _parse_tile(data.get("tile"))
    scale_denom = data.get("scale_denom")
    fixed_scale = (1000.0 / float(scale_denom)) if scale_denom else None
    try:
        build.reframe(ctx, **_frame_kwargs(data, fixed_scale))
        meshes, stats = build.assemble(ctx, **_assemble_kwargs(data, tile, layers))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Rebuild failed: {exc}"}), 502

    stats["bounds"] = ctx["bounds"]
    stats["phase"] = "rebuild"
    return _respond(meshes, stats, data, data["token"],
                    preview=bool(data.get("preview", True)))


@app.route("/api/preview", methods=["POST"])
def preview():
    data = request.get_json(force=True)
    geometry = data.get("geometry")
    if not geometry:
        return jsonify({"error": "No geometry supplied."}), 400
    try:
        geom = build.parse_geometry(geometry)
        area = build._bbox_area_km2(geom.bounds)
        return jsonify({"area_km2": round(area, 1), "bounds": geom.bounds})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/key", methods=["POST"])
def key_stl():
    data = request.get_json(force=True)
    size_mm = float(data.get("size_mm", 150.0))
    base_mm = float(data.get("base_mm", 2.0))
    try:
        mesh = build.hourglass_key_mesh(size_mm, base_mm)
        tris = mesh.triangles.astype("float32")
    except Exception as exc:
        return jsonify({"error": f"Key build failed: {exc}"}), 500
    buf = io.BytesIO()
    write_binary_stl(tris, buf)
    buf.seek(0)
    return send_file(buf, mimetype="model/stl", as_attachment=True,
                     download_name="hourglass_key.stl")


@app.route("/api/datum", methods=["POST"])
def datum():
    """Lowest shared elevation across a set of selected tiles, so a multi-plate
    set can be generated on one common base height."""
    data = request.get_json(force=True)
    cells = data.get("cells") or []
    if not cells:
        return jsonify({"error": "No tiles supplied."}), 400
    dataset = data.get("dataset", "usgs10m")
    try:
        floor = build.shared_floor(cells, dataset, api_key=API_KEY)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Datum probe failed: {exc}"}), 502
    return jsonify({"datum_m": round(float(floor), 1), "tiles": len(cells)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
