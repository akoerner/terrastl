import math
import time
import numpy as np
import shapely
from shapely.geometry import shape

from . import dem as demmod
from . import features as featmod
from .terrain import (Terrain, Frame, cell_mask, build_terrain_mesh,
                      build_ocean_mesh, fill_nans)

MAX_DIM_CAP = 1400
AREA_CAP_KM2 = {"usgs10m": 2500.0, "aw3d30": 40000.0, "cop30": 40000.0,
                "terrarium": 40000.0}
OSM_AREA_CAP_KM2 = 1500.0
TRANSITION_MM = 1.5


def _bbox_area_km2(bounds):
    w, s, e, n = bounds
    mean_lat = math.radians((n + s) / 2.0)
    kx = 111.32 * math.cos(mean_lat)
    ky = 110.57
    return abs(e - w) * kx * abs(n - s) * ky


def _masked_floor(terrain, mask):
    H, W = terrain.height, terrain.width
    nodes = np.zeros((H, W), dtype=bool)
    ii, jj = np.where(mask)
    for di in (0, 1):
        for dj in (0, 1):
            nodes[ii + di, jj + dj] = True
    return float(np.nanmin(terrain.Z[nodes]))


def _masked_nodes(terrain, mask):
    H, W = terrain.height, terrain.width
    nodes = np.zeros((H, W), dtype=bool)
    ii, jj = np.where(mask)
    for di in (0, 1):
        for dj in (0, 1):
            nodes[ii + di, jj + dj] = True
    return terrain.Z[nodes]


def lake_levels(dataset, lakes, *, within=None, api_key=None, session=None, probe_dim=320):
    """Surface elevation (m) for each lake, evaluated over the whole lake polygon
    via one coarse DEM probe. Because it depends only on the full lake and the
    dataset, every tile that the lake touches resolves the same height, so a lake
    spanning a seam stays flat. Lakes fully inside `within` need no reconciliation
    and return None (the per-fragment fill is already self-consistent there)."""
    pct = featmod.LAYERS["lakes"]["level_pct"]
    out = []
    for g in lakes:
        if within is not None and g.within(within):
            out.append(None)
            continue
        try:
            Z, demb, _ = _fetch_dem(dataset, g.bounds, probe_dim, api_key, session)
            t = Terrain(Z, demb)
            m = cell_mask(t, g)
            bed = _masked_nodes(t, m) if m.any() else np.asarray([])
            out.append(float(np.percentile(bed, pct)) if bed.size else None)
        except Exception:
            out.append(None)
    return out


def parse_geometry(geojson):
    geom = shape(geojson)
    geom = shapely.make_valid(geom)
    if geom.is_empty or geom.area <= 0:
        raise ValueError("Empty or zero-area selection.")
    return geom


_CLAMP_LO, _CLAMP_HI = 0.1, 3.0


def _clamp(v):
    return float(min(max(v, _CLAMP_LO), _CLAMP_HI))


def _is_biome(n):
    cfg = featmod.LAYERS.get(n)
    return bool(cfg) and cfg["method"] == "smooth_fill"


def _resolvers(overrides, biome_mm, feature_mm, frame):
    def mm_of(name):
        o = overrides.get(name, {})
        if o.get("h") is not None:
            return _clamp(o["h"])
        return biome_mm if (name == "ground" or _is_biome(name)) else feature_mm

    def width_of(name):
        o = overrides.get(name, {})
        if o.get("w") is not None:
            return float(o["w"]) / frame.scale
        return None

    return mm_of, width_of


def prepare_terrain(geojson, dataset, *, size_mm=150.0, base_mm=2.0,
                    exaggeration=2.0, max_dim=700, api_key=None, session=None,
                    fixed_scale=None, datum_m=None, tile_aligned=False):
    geom = parse_geometry(geojson)
    bounds = geom.bounds
    area = _bbox_area_km2(bounds)
    cap = AREA_CAP_KM2.get(dataset, 2500.0)
    if area > cap:
        raise ValueError(
            f"Selection spans ~{area:,.0f} km2, above the {cap:,.0f} km2 limit "
            f"for this dataset. Pick a smaller region.")

    max_dim = int(min(max(max_dim, 64), MAX_DIM_CAP))
    _t = time.perf_counter()
    print(f"[relief] fetching DEM ({dataset}, max_dim={max_dim})...", flush=True)
    if tile_aligned:
        Z, dem_bounds, source = _fetch_dem_aligned(dataset, bounds, max_dim,
                                                   api_key, session)
    else:
        Z, dem_bounds, source = _fetch_dem(dataset, bounds, max_dim, api_key, session)
    print(f"[relief] DEM {Z.shape[0]}x{Z.shape[1]} via {source} "
          f"in {time.perf_counter() - _t:.1f}s", flush=True)

    terrain = Terrain(Z, dem_bounds)
    mask = cell_mask(terrain, geom)
    if not mask.any():
        raise ValueError("Selection did not cover any DEM cells.")

    cen = geom.centroid
    true_floor = _masked_floor(terrain, mask)
    floor = datum_m if datum_m is not None else true_floor
    frame = Frame(terrain, size_mm, base_mm, exaggeration,
                  center=(cen.x, cen.y), floor_z=floor, fixed_scale=fixed_scale)

    return {"geom": geom, "bounds": bounds, "area": area, "terrain": terrain,
            "mask": mask, "frame": frame, "source": source, "dataset": dataset,
            "base_mm": base_mm, "datum_m": floor, "terrain_min_m": true_floor,
            "datum_pinned": datum_m is not None, "geoms": {}, "dropped": [],
            "osm_layers": [], "api_key": api_key}


def shared_floor(cells, dataset, *, api_key=None, session=None, probe_dim=480):
    """Lowest terrain elevation across a set of tile geometries, used as a common
    print datum so neighbouring plates share one base height and align vertically.
    A single coarse DEM over the combined extent is enough to pick the floor."""
    geoms = [parse_geometry(c) for c in cells]
    if not geoms:
        raise ValueError("No tiles supplied.")
    union = shapely.unary_union(geoms)
    bounds = union.bounds
    area = _bbox_area_km2(bounds)
    cap = AREA_CAP_KM2.get(dataset, 2500.0)
    if area > cap:
        raise ValueError(
            f"The selected tiles span ~{area:,.0f} km2, above the {cap:,.0f} km2 "
            f"limit for this dataset. Pick tiles closer together or fewer of them.")
    probe_dim = int(min(max(probe_dim, 64), MAX_DIM_CAP))
    Z, dem_bounds, _ = _fetch_dem(dataset, bounds, probe_dim, api_key, session)
    terrain = Terrain(Z, dem_bounds)
    floor = math.inf
    for g in geoms:
        mask = cell_mask(terrain, g)
        if mask.any():
            floor = min(floor, _masked_floor(terrain, mask))
    if not math.isfinite(floor):
        raise ValueError("Tiles did not cover any DEM cells.")
    return floor


def reframe(ctx, *, size_mm=150.0, base_mm=2.0, exaggeration=2.0,
            fixed_scale=None, datum_m=None):
    """Rebuild the Frame from the cached terrain so vertical exaggeration, scale,
    base thickness, and datum can change without re-fetching the DEM."""
    terrain, mask, geom = ctx["terrain"], ctx["mask"], ctx["geom"]
    true_floor = ctx.get("terrain_min_m")
    if true_floor is None:
        true_floor = _masked_floor(terrain, mask)
        ctx["terrain_min_m"] = true_floor
    floor = datum_m if datum_m is not None else true_floor
    cen = geom.centroid
    ctx["frame"] = Frame(terrain, size_mm, base_mm, exaggeration,
                         center=(cen.x, cen.y), floor_z=floor, fixed_scale=fixed_scale)
    ctx["base_mm"] = base_mm
    ctx["datum_m"] = floor
    ctx["datum_pinned"] = datum_m is not None
    return ctx


def fetch_overlays(ctx, layers, *, session=None, ground_fill=False):
    osm_layers = [l for l in layers if l in featmod.LAYERS]
    if not (osm_layers or ground_fill):
        ctx["geoms"], ctx["dropped"], ctx["osm_layers"] = {}, [], osm_layers
        return ctx
    if ctx["area"] > OSM_AREA_CAP_KM2:
        raise ValueError(
            f"Overlays are limited to selections under {OSM_AREA_CAP_KM2:,.0f} km2; "
            f"this one is ~{ctx['area']:,.0f} km2. Shrink the area, or turn overlays off "
            f"to print terrain only.")
    _t = time.perf_counter()
    cen = ctx["geom"].centroid
    data, dropped = featmod.fetch_osm(ctx["bounds"], osm_layers, session,
                                      center=(cen.x, cen.y))
    geoms = featmod.classify(data, osm_layers)
    ctx["geoms"], ctx["dropped"], ctx["osm_layers"] = geoms, dropped, osm_layers
    if geoms.get("lakes"):
        ctx["water_levels"] = {"lakes": lake_levels(
            ctx["dataset"], geoms["lakes"], within=ctx["geom"],
            api_key=ctx.get("api_key"), session=session)}
    print(f"[relief] osm fetched in {time.perf_counter() - _t:.1f}s: "
          f"{ {n: len(geoms.get(n, [])) for n in osm_layers} }", flush=True)
    return ctx


def _build_overlays(ctx, terrain_mesh, clip, relief_style, embed,
                    mm_of, width_of, ground_fill, tile_bbox=None):
    terrain, frame, geom = ctx["terrain"], ctx["frame"], ctx["geom"]
    geoms, osm_layers = ctx["geoms"], ctx["osm_layers"]
    overlay_meshes = {}

    eff_w = {}
    for name in ("roads", "paths", "rivers", "railways"):
        if name in osm_layers:
            eff_w[name] = width_of(name) or featmod.LAYERS[name]["width_m"]
    cutout = featmod.fill_cutout(terrain, frame, geoms, osm_layers, widths=eff_w)

    entries = []
    for name in osm_layers:
        if _is_biome(name) and geoms.get(name):
            entries.append((featmod.unary_union(geoms[name]), mm_of(name)))
    hfield = None
    if entries:
        ground_h = mm_of("ground") if ground_fill else None
        hs = [mm for _, mm in entries] + ([ground_h] if ground_fill else [])
        if len(set(hs)) > 1:
            hfield = featmod.biome_height_field(terrain, frame, entries,
                                                ground_h, TRANSITION_MM)

    if relief_style == "inset":
        for name in osm_layers:
            w = width_of(name)
            fp = featmod.engrave_footprint(frame, geoms, [name], clip,
                                           widths=({name: w} if w else None))
            if fp is not None:
                terrain_mesh = _carve(terrain_mesh,
                                      featmod.groove_cutter(terrain, frame, fp, mm_of(name)))

    water_levels = ctx.get("water_levels") or {}
    for name in osm_layers:
        sub = cutout if _is_biome(name) else None
        relief = (relief_style, mm_of(name), embed)
        mesh = featmod.build_layer_mesh(terrain, frame, name, geoms.get(name, []), clip,
                                        subtract=sub, relief=relief,
                                        width_m=width_of(name),
                                        hfield=(hfield if _is_biome(name) else None),
                                        levels=water_levels.get(name),
                                        tile_bbox=(tile_bbox if _is_biome(name) else None))
        if len(mesh):
            overlay_meshes[name] = mesh

    if ground_fill:
        ground = featmod.ground_mesh(terrain, frame, geoms, osm_layers, clip, cutout,
                                     (relief_style, mm_of("ground"), embed), hfield=hfield,
                                     tile_bbox=tile_bbox)
        if len(ground):
            overlay_meshes["ground"] = ground

    return terrain_mesh, overlay_meshes


def assemble(ctx, *, relief_style="emboss", relief_mm=0.4, biome_mm=None,
             feature_mm=None, overrides=None, ground_fill=False, tile=None,
             layers=None):
    terrain, frame, mask, geom = (ctx["terrain"], ctx["frame"], ctx["mask"], ctx["geom"])
    base_mm = ctx["base_mm"]
    overrides = overrides or {}
    layers = ctx.get("layers", layers) if layers is None else layers
    layers = layers or []
    relief_style = relief_style if relief_style in ("emboss", "inset") else "emboss"
    biome_mm = _clamp(biome_mm if biome_mm is not None else relief_mm)
    feature_mm = _clamp(feature_mm if feature_mm is not None else relief_mm)
    embed = min(0.15, max(0.0, base_mm))
    mm_of, width_of = _resolvers(overrides, biome_mm, feature_mm, frame)
    _t0 = time.perf_counter()

    terrain_mesh = build_terrain_mesh(terrain, mask, frame)

    clip = geom

    tiling = bool(tile and tile.get("edges"))
    tile_bbox = None
    if tiling and len(terrain_mesh):
        xs, ys = terrain_mesh[:, :, 0], terrain_mesh[:, :, 1]
        tile_bbox = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))

    ocean = None
    if "ocean" in layers:
        omm = mm_of("ocean")
        ocean_off = (-omm + 0.06) if relief_style == "inset" else omm
        ocean = build_ocean_mesh(terrain, mask, frame,
                                 sea_level_m=featmod.OCEAN["sea_level_m"],
                                 thickness_mm=featmod.OCEAN["thickness_mm"],
                                 relief_offset=ocean_off)

    overlay_meshes = {}
    if ctx["osm_layers"] or ground_fill:
        terrain_mesh, overlay_meshes = _build_overlays(
            ctx, terrain_mesh, clip, relief_style, embed, mm_of, width_of, ground_fill,
            tile_bbox=tile_bbox)

    meshes = {"terrain": terrain_mesh}
    if ocean is not None and len(ocean):
        meshes["ocean"] = ocean
    meshes.update(overlay_meshes)

    zmins = [float(m[:, :, 2].min()) for m in meshes.values() if len(m)]
    if zmins:
        shift = -base_mm if tiling else min(zmins)
        if abs(shift) > 1e-9 or tiling:
            for k in meshes:
                if len(meshes[k]):
                    arr = np.array(meshes[k], dtype=float, copy=True)
                    arr[:, :, 2] -= shift
                    if tiling:
                        np.maximum(arr[:, :, 2], 0.0, out=arr[:, :, 2])
                    meshes[k] = arr

    if tiling:
        meshes["terrain"] = _finish_tile(meshes["terrain"], tile, base_mm)

    print(f"[relief] assembled {len(meshes)} meshes in "
          f"{time.perf_counter() - _t0:.1f}s", flush=True)
    stats = _stats(meshes, frame, terrain, ctx["source"], ctx["dataset"],
                   ctx["dropped"], ctx["datum_m"])
    if tiling and ctx.get("datum_pinned"):
        tmin = ctx.get("terrain_min_m")
        below = max(0.0, ctx["datum_m"] - tmin) if tmin is not None else 0.0
        headroom = base_mm / max(frame.exaggeration * frame.scale, 1e-9)
        stats["terrain_min_m"] = round(float(tmin), 1) if tmin is not None else None
        stats["below_datum_m"] = round(below, 1)
        stats["datum_headroom_m"] = round(headroom, 1)
        stats["datum_clamped"] = below > headroom
    return meshes, stats


def generate(geojson, dataset, layers, *, exaggeration=2.0, size_mm=150.0,
             base_mm=2.0, max_dim=700, api_key=None, session=None,
             relief_style="emboss", relief_mm=0.4, biome_mm=None, feature_mm=None,
             overrides=None, ground_fill=False, fixed_scale=None, tile=None,
             datum_m=None):
    ctx = prepare_terrain(geojson, dataset, size_mm=size_mm, base_mm=base_mm,
                          exaggeration=exaggeration, max_dim=max_dim, api_key=api_key,
                          session=session, fixed_scale=fixed_scale, datum_m=datum_m,
                          tile_aligned=bool(tile))
    ctx["layers"] = layers
    fetch_overlays(ctx, layers, session=session, ground_fill=ground_fill)
    return assemble(ctx, relief_style=relief_style, relief_mm=relief_mm,
                    biome_mm=biome_mm, feature_mm=feature_mm, overrides=overrides,
                    ground_fill=ground_fill, tile=tile, layers=layers)


def _tg_features(x0, x1, y0, y1, edges, base_mm):
    spanx, spany = x1 - x0, y1 - y0
    xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    zhi = float(base_mm)
    clr = 0.3
    feats = []
    for side in ("e", "w", "n", "s"):
        kind = edges.get(side)
        if kind not in ("tongue", "groove"):
            continue
        horizontal = side in ("e", "w")
        run = spany if horizontal else spanx
        tw = 0.4 * run
        depth = min(6.0, 0.06 * run)
        if horizontal:
            ja, jb = yc - tw / 2.0, yc + tw / 2.0
            if side == "e":
                box = ((x1, x1 + depth, ja, jb, 0.0, zhi) if kind == "tongue"
                       else (x1 - depth - clr, x1 + 0.05, ja - clr / 2, jb + clr / 2,
                             -0.05, zhi + 0.05))
            else:
                box = ((x0 - depth, x0, ja, jb, 0.0, zhi) if kind == "tongue"
                       else (x0 - 0.05, x0 + depth + clr, ja - clr / 2, jb + clr / 2,
                             -0.05, zhi + 0.05))
        else:
            ia, ib = xc - tw / 2.0, xc + tw / 2.0
            if side == "n":
                box = ((ia, ib, y1, y1 + depth, 0.0, zhi) if kind == "tongue"
                       else (ia - clr / 2, ib + clr / 2, y1 - depth - clr, y1 + 0.05,
                             -0.05, zhi + 0.05))
            else:
                box = ((ia, ib, y0 - depth, y0, 0.0, zhi) if kind == "tongue"
                       else (ia - clr / 2, ib + clr / 2, y0 - 0.05, y0 + depth + clr,
                             -0.05, zhi + 0.05))
        feats.append((kind, box))
    return feats, clr


def _mesh_from_tris(tris):
    import trimesh
    v = tris.reshape(-1, 3)
    m = trimesh.Trimesh(vertices=v, faces=np.arange(len(v)).reshape(-1, 3), process=True)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    return m


def _clean(m):
    import trimesh
    if m.is_watertight:
        return m
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    return m


def _rounded_prism(x0, x1, y0, y1, r, z0, z1):
    import trimesh
    from shapely.geometry import box as _box
    r = min(r, (x1 - x0) / 2.0 - 1e-3, (y1 - y0) / 2.0 - 1e-3)
    if r <= 0:
        return None
    poly = _box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=12)
    prism = trimesh.creation.extrude_polygon(poly, height=z1 - z0)
    prism.apply_translation([0, 0, z0])
    return prism


def _bevel_cutter(side, x0, x1, y0, y1, b, zbot):
    import trimesh
    pad = 0.05
    if side in ("e", "w"):
        a, c = y0 - pad, y1 + pad
        if side == "e":
            tri = [(x1 - b, zbot), (x1 + pad, zbot), (x1 + pad, zbot + b)]
        else:
            tri = [(x0 + b, zbot), (x0 - pad, zbot), (x0 - pad, zbot + b)]
        vert = lambda uz, s: [uz[0], s, uz[1]]
    else:
        a, c = x0 - pad, x1 + pad
        if side == "n":
            tri = [(y1 - b, zbot), (y1 + pad, zbot), (y1 + pad, zbot + b)]
        else:
            tri = [(y0 + b, zbot), (y0 - pad, zbot), (y0 - pad, zbot + b)]
        vert = lambda uz, s: [s, uz[0], uz[1]]

    verts = [vert(u, s) for s in (a, c) for u in tri]
    faces = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3],
             [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    m = trimesh.Trimesh(vertices=np.asarray(verts, float), faces=np.asarray(faces),
                        process=True)
    m.fix_normals()
    return m


def _key_params(run, base_mm):
    depth = min(8.0, 0.09 * run)
    waist = max(3.0, 0.06 * run)
    end = max(6.0, 0.13 * run)
    height = min(base_mm * 0.6, max(0.8, base_mm - 0.5))
    return depth, waist, end, height


def _bowtie(cx, cy, depth, waist, end, side, clr=0.0):
    from shapely.geometry import Polygon
    a, b = end / 2.0 - clr, waist / 2.0 - clr
    d = depth - clr
    if side in ("e", "w"):
        s = 1.0 if side == "w" else -1.0
        pts = [(cx - s * d, cy - a), (cx, cy - b), (cx + s * d, cy - a),
               (cx + s * d, cy + a), (cx, cy + b), (cx - s * d, cy + a)]
    else:
        s = 1.0 if side == "s" else -1.0
        pts = [(cx - a, cy - s * d), (cx - b, cy), (cx - a, cy + s * d),
               (cx + a, cy + s * d), (cx + b, cy), (cx + a, cy - s * d)]
    return Polygon(pts)


def _key_pockets(x0, x1, y0, y1, edges, base_mm):
    xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    clr = 0.25
    cutters = []
    for side in ("e", "w", "n", "s"):
        if edges.get(side) != "key":
            continue
        run = (y1 - y0) if side in ("e", "w") else (x1 - x0)
        depth, waist, end, h = _key_params(run, base_mm)
        cx = {"e": x1, "w": x0}.get(side, xc)
        cy = {"n": y1, "s": y0}.get(side, yc)
        poly = _bowtie(cx, cy, depth + clr, waist + clr, end + clr, side)
        cutters.append((poly, h))
    return cutters


def hourglass_key_mesh(run, base_mm, clr=0.25):
    import trimesh
    depth, waist, end, h = _key_params(run, base_mm)
    poly = _bowtie(0.0, 0.0, depth, waist, end, "e", clr=clr)
    key = trimesh.creation.extrude_polygon(poly, height=max(0.4, h - clr))
    key.apply_translation([0, 0, clr / 2.0])
    return key


def _finish_tile(terrain_tris, tile, base_mm):
    import trimesh
    if not len(terrain_tris):
        return terrain_tris
    edges = tile.get("edges") or {}
    fillet = float(tile.get("fillet_mm") or 0.0)
    bevel = float(tile.get("bevel_mm") or 0.0)
    bevel_edges = [s for s in ("e", "w", "n", "s")
                   if (tile.get("bevel_edges") or {}).get(s)
                   and edges.get(s, "flat") == "flat"]

    xs, ys = terrain_tris[:, :, 0], terrain_tris[:, :, 1]
    zs = terrain_tris[:, :, 2]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    z0, z1 = float(zs.min()), float(zs.max())

    feats, _ = _tg_features(x0, x1, y0, y1, edges, base_mm)
    tongues = [trimesh.creation.box(bounds=[[b[0], b[2], b[4]], [b[1], b[3], b[5]]])
               for kind, b in feats if kind == "tongue"]
    grooves = [trimesh.creation.box(bounds=[[b[0], b[2], b[4]], [b[1], b[3], b[5]]])
               for kind, b in feats if kind == "groove"]
    key_pockets = []
    for poly, h in _key_pockets(x0, x1, y0, y1, edges, base_mm):
        pk = trimesh.creation.extrude_polygon(poly, height=h + 0.1)
        pk.apply_translation([0, 0, -0.05])
        key_pockets.append(pk)

    if not (tongues or grooves or key_pockets or fillet > 0 or (bevel > 0 and bevel_edges)):
        return terrain_tris

    try:
        body = _mesh_from_tris(terrain_tris)
        if fillet > 0:
            prism = _rounded_prism(x0, x1, y0, y1, fillet, z0 - 1.0, z1 + 1.0)
            if prism is not None:
                body = trimesh.boolean.intersection([body, prism])
        if tongues:
            body = trimesh.boolean.union([body, *tongues])
        if grooves:
            body = trimesh.boolean.difference([body, *grooves])
        if key_pockets:
            body = trimesh.boolean.difference([body, *key_pockets])
        if bevel > 0 and bevel_edges:
            cutters = [_bevel_cutter(s, x0, x1, y0, y1, bevel, z0) for s in bevel_edges]
            body = trimesh.boolean.difference([body, *cutters])
        body = _clean(body)
        if body.is_empty or not len(body.faces):
            return terrain_tris
        return np.asarray(body.triangles)
    except Exception:
        return terrain_tris


def _apply_tongue_groove(terrain_tris, edges, base_mm):
    return _finish_tile(terrain_tris, {"edges": edges}, base_mm)


def _carve(terrain_tris, cutter_tris):
    import trimesh
    if not len(cutter_tris):
        return terrain_tris
    try:
        a = _mesh_from_tris(terrain_tris)
        b = _mesh_from_tris(cutter_tris)
        out = trimesh.boolean.difference([a, b])
        if out.is_empty or not len(out.faces):
            return terrain_tris
        out = _clean(out)
        if not out.is_watertight:
            return terrain_tris
        return np.asarray(out.triangles)
    except Exception:
        return terrain_tris


def _fetch_dem(dataset, bounds, max_dim, api_key, session):
    Z = dem_bounds = None
    try:
        Z, dem_bounds = demmod.fetch_dem(dataset, bounds, max_dim, api_key, session)
    except Exception:
        if dataset == "terrarium":
            raise
        Z = None
    if Z is not None and not np.isnan(Z).all():
        return Z, dem_bounds, dataset
    if dataset == "terrarium":
        raise ValueError("No elevation data returned for this region.")
    Z, dem_bounds = demmod.fetch_dem("terrarium", bounds, max_dim, None, session)
    if np.isnan(Z).all():
        raise ValueError("No elevation data returned for this region.")
    return Z, dem_bounds, "terrarium"


def _resample_north_up(Z_src, src_bounds, dst_bounds, H, W):
    """Bilinearly sample a north-up source DEM onto the destination node grid
    (linspace over dst_bounds), keeping the north-up row order. The source is
    pixel-centre registered (cell j centred at sw+(j+0.5)*dx), so destination
    node coordinates map to fractional indices with a half-cell shift; this is
    what lets two adjacent tiles sample the shared seam at the identical point."""
    Z_src = fill_nans(np.asarray(Z_src, dtype=np.float64))
    sw, ss, se, sn = src_bounds
    dw, ds, de, dn = dst_bounds
    Hs, Ws = Z_src.shape
    rows = np.linspace(dn, ds, H)
    cols = np.linspace(dw, de, W)
    fx = (cols - sw) / max(se - sw, 1e-12) * Ws - 0.5
    fy = (sn - rows) / max(sn - ss, 1e-12) * Hs - 0.5
    FX, FY = np.meshgrid(fx, fy)
    return demmod._bilinear(Z_src, FX, FY)


def _fetch_dem_grid(dataset, bounds, fw, fh, api_key, session):
    """Fetch a DEM onto an explicit pixel grid where the provider supports it
    (USGS), otherwise fetch at native source resolution. Source-grid providers
    (OpenTopography, Terrarium) are already consistent across adjacent requests."""
    if dataset == "usgs10m":
        try:
            Z, demb = demmod.fetch_usgs_sized(bounds, fw, fh, session)
            if not np.isnan(Z).all():
                return Z, demb, "usgs10m"
        except Exception:
            pass
        Z, demb = demmod.fetch_terrarium(bounds, max(fw, fh), session)
        if np.isnan(Z).all():
            raise ValueError("No elevation data returned for this region.")
        return Z, demb, "terrarium"
    return _fetch_dem(dataset, bounds, max(fw, fh), api_key, session)


def _fetch_dem_aligned(dataset, bounds, max_dim, api_key, session, margin_cells=4):
    """Fetch the DEM on a global pixel lattice shared by all equal-sized tiles,
    then resample onto this tile's node grid. Because the lattice and the seam
    node positions are tile-independent, adjacent tiles sample the boundary at
    the same points and meet flush; the margin keeps the seam interior to the
    fetch (no clamped edge pixel) and the oversample keeps the resample clean."""
    w, s, e, n = bounds
    H, W = demmod.target_shape(bounds, max_dim)
    px = (e - w) / max(W, 1)
    py = (n - s) / max(H, 1)
    w2 = (math.floor(w / px) - margin_cells) * px
    e2 = (math.ceil(e / px) + margin_cells) * px
    s2 = max((math.floor(s / py) - margin_cells) * py, -89.9)
    n2 = min((math.ceil(n / py) + margin_cells) * py, 89.9)
    fetch_bounds = (w2, s2, e2, n2)
    base_w = max(int(round((e2 - w2) / px)), 2)
    base_h = max(int(round((n2 - s2) / py)), 2)
    oversample = 2 if 2 * max(base_w, base_h) <= 2048 else 1
    fw, fh = base_w * oversample, base_h * oversample
    Z_exp, demb, source = _fetch_dem_grid(dataset, fetch_bounds, fw, fh, api_key, session)
    Z = _resample_north_up(Z_exp, demb, bounds, H, W)
    return Z, bounds, source


def _stats(meshes, frame, terrain, source, requested, dropped, datum_m=None):
    z_m = terrain.Z
    return {
        "triangles": int(sum(len(m) for m in meshes.values())),
        "layers": [k for k in meshes if k != "terrain"],
        "elev_min_m": round(float(np.nanmin(z_m)), 1),
        "elev_max_m": round(float(np.nanmax(z_m)), 1),
        "grid": [terrain.width, terrain.height],
        "scale_mm_per_m": round(frame.scale, 6),
        "base_mm": round(frame.base_mm, 2),
        "datum_m": (round(float(datum_m), 2) if datum_m is not None else None),
        "source": source,
        "source_fallback": source != requested,
        "dropped": dropped,
    }
