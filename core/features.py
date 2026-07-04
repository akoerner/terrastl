import math
import time
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, MultiPolygon
from shapely.ops import polygonize, unary_union, transform
from shapely import segmentize
import mapbox_earcut as earcut

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
    "https://overpass.osm.jp/api/interpreter",
]

OVERPASS_HEADERS = {
    "User-Agent": "ReliefBench/1.0 (terrain STL generator)",
    "Accept": "application/json",
}

LAYERS = {
    "buildings": {"kind": "area", "method": "prism", "height_m": 8.0, "min_mm": 1.0,
                  "offset_mm": 0.0, "color": "#c0563a",
                  "selectors": ['way["building"]', 'relation["building"]']},
    "roads": {"kind": "line", "method": "ribbon", "width_m": 6.0, "thickness_mm": 0.5,
              "offset_mm": -0.38, "color": "#2c2c2c",
              "selectors": ['way["highway"~"^(motorway|trunk|primary|secondary|'
                            'tertiary|residential|unclassified|service|living_street)$"]']},
    "railways": {"kind": "line", "method": "ribbon", "width_m": 5.0, "thickness_mm": 0.5,
                 "offset_mm": -0.38, "color": "#6b5840",
                 "selectors": ['way["railway"~"^(rail|light_rail|subway|tram|'
                               'narrow_gauge|monorail)$"]']},
    "paths": {"kind": "line", "method": "ribbon", "width_m": 2.5, "thickness_mm": 0.45,
              "offset_mm": -0.33, "color": "#8a6d3b",
              "selectors": ['way["highway"~"^(path|footway|cycleway|bridleway|'
                            'steps|pedestrian|track)$"]']},
    "rivers": {"kind": "line", "method": "ribbon", "width_m": 6.0, "thickness_mm": 0.45,
               "offset_mm": -0.33, "color": "#3f7d8c",
               "selectors": ['way["waterway"~"^(river|stream|canal|drain)$"]']},
    "lakes": {"kind": "area", "method": "water", "thickness_mm": 0.5, "level_pct": 90,
              "proud_mm": 0.12, "offset_mm": 0.0, "color": "#2f6d8c",
              "selectors": ['way["natural"="water"]', 'relation["natural"="water"]',
                            'way["landuse"="reservoir"]', 'relation["landuse"="reservoir"]',
                            'way["water"]']},
    "forests": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
                "color": "#3a6b4f",
                "selectors": ['way["natural"="wood"]', 'way["landuse"="forest"]',
                              'relation["natural"="wood"]', 'relation["landuse"="forest"]']},
    "grassland": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
                  "color": "#8fae5d",
                  "selectors": ['way["natural"="grassland"]', 'relation["natural"="grassland"]',
                                'way["landuse"="grass"]', 'way["landuse"="meadow"]',
                                'relation["landuse"="meadow"]', 'way["natural"="heath"]']},
    "parks": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
              "color": "#6fae7a",
              "selectors": ['way["leisure"~"^(park|garden|recreation_ground|pitch|'
                            'golf_course)$"]', 'relation["leisure"="park"]',
                            'way["landuse"="recreation_ground"]']},
    "farmland": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
                 "color": "#d6c36a",
                 "selectors": ['way["landuse"="farmland"]', 'relation["landuse"="farmland"]',
                               'way["landuse"="orchard"]', 'way["landuse"="vineyard"]',
                               'way["landuse"="farmyard"]']},
    "wetland": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
                "color": "#5f8a72",
                "selectors": ['way["natural"="wetland"]', 'relation["natural"="wetland"]',
                              'way["natural"="marsh"]']},
    "beach": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
              "color": "#e6d2a0",
              "selectors": ['way["natural"="beach"]', 'relation["natural"="beach"]',
                            'way["natural"="shingle"]']},
    "snow": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
             "color": "#dfe7ec",
             "selectors": ['way["natural"="glacier"]', 'relation["natural"="glacier"]',
                           'way["natural"="bare_rock"]']},
    "deserts": {"kind": "area", "method": "smooth_fill", "thickness_mm": 0.5, "offset_mm": -0.42,
                "color": "#cda86a",
                "selectors": ['way["natural"~"^(desert|sand|dune)$"]',
                              'way["natural"="scrub"]', 'way["surface"="sand"]']},
}

OCEAN = {"color": "#1f5d72", "sea_level_m": 0.0, "thickness_mm": 0.8}


QUERY_TIMEOUT = 90
HTTP_TIMEOUT = 100
GRACE_SECONDS = 8.0
TILE_MAX_DEPTH = 2
TILE_MIN_DEG = 0.1
MIN_OSM_FETCH_KM = 2.0
MIN_OSM_AREA_FETCH_KM = 8.0


def _bbox(bbox):
    w, s, e, n = bbox
    return f"({s},{w},{n},{e})"


def _combined_query(bbox, layers):
    bb = _bbox(bbox)
    sels = "".join(f"{sel}{bb};" for name in layers
                   for sel in LAYERS[name]["selectors"])
    return f"[out:json][timeout:{QUERY_TIMEOUT}];({sels});out geom;"


def _pivot_query(center, layers):
    areas = [n for n in layers if LAYERS[n]["method"] in ("smooth_fill", "water")]
    if not areas:
        return None
    clon, clat = center
    parts = []
    for name in areas:
        for sel in LAYERS[name]["selectors"]:
            i = sel.index("[")
            parts.append(f"{sel[:i]}(pivot.a){sel[i:]};")
    return (f"[out:json][timeout:{QUERY_TIMEOUT}];is_in({clat},{clon})->.a;"
            f"({''.join(parts)});out geom;")


def _host(url):
    return url.split("/")[2]


def _overpass_error(errors):
    joined = " | ".join(errors)
    heavy = any(k in e.lower() for e in errors
                for k in ("400", "429", "504", "timed out", "memory", "too", "exceeded"))
    if heavy:
        return ("OpenStreetMap overlay servers rejected or timed out on this request, "
                "usually because every public mirror is busy right now. Try again in a "
                f"moment, or use a smaller area or fewer overlays. [{joined}]")
    return f"Could not reach any OpenStreetMap overlay server. [{joined}]"


def _size_related(err):
    e = err.lower()
    return any(k in e for k in ("429", "504", "timed out", "memory", "exceeded", "too"))


def _quad(bbox):
    w, s, e, n = bbox
    mx, my = (w + e) / 2.0, (s + n) / 2.0
    return [(w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)]


def _try_overpass(sess, query):
    import random
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    endpoints = random.sample(OVERPASS_ENDPOINTS, len(OVERPASS_ENDPOINTS))
    errors, soft, empty_clean = [], None, None
    merged, any_clean = {}, False
    ex = ThreadPoolExecutor(max_workers=len(endpoints))

    def hit(url):
        return url, sess.post(url, data={"data": query},
                              headers=OVERPASS_HEADERS, timeout=HTTP_TIMEOUT)

    pending = {ex.submit(hit, u) for u in endpoints}
    deadline = None
    try:
        while pending:
            timeout = None
            if deadline is not None:
                timeout = max(0.0, deadline - time.monotonic())
            done, pending = wait(pending, timeout=timeout,
                                 return_when=FIRST_COMPLETED)
            if not done:
                break  # grace window elapsed since first complete result
            for fut in done:
                try:
                    url, r = fut.result()
                except Exception as e:
                    errors.append(f"{type(e).__name__}")
                    continue
                if r.status_code != 200:
                    errors.append(f"{_host(url)}: HTTP {r.status_code}")
                    continue
                try:
                    data = r.json()
                except ValueError:
                    errors.append(f"{_host(url)}: invalid response")
                    continue
                remark = str(data.get("remark", ""))
                sized = bool(remark) and _size_related(remark)
                els = data.get("elements") or []
                if els:
                    for el in els:
                        merged[(el.get("type"), el.get("id"))] = el
                    if sized:
                        soft = data
                        errors.append(f"{_host(url)}: {remark[:50]}")
                    else:
                        any_clean = True
                elif sized:
                    soft = data
                    errors.append(f"{_host(url)}: {remark[:50]}")
                else:
                    empty_clean = data
                # A clean empty result is a definitive answer, so arm the grace
                # window on any valid response. Otherwise a query with no matches
                # (common for biomes on small tiles) never sets a deadline and
                # blocks on the slowest mirror until the HTTP timeout.
                if deadline is None:
                    deadline = time.monotonic() + GRACE_SECONDS
    finally:
        ex.shutdown(wait=False)

    if merged:
        out = {"elements": list(merged.values())}
        if not any_clean and soft is not None:
            out["remark"] = soft.get("remark", "")
        return out, None
    if soft is not None:
        return soft, None
    if empty_clean is not None:
        return empty_clean, None
    return None, " | ".join(errors)


def _fetch_combined(sess, bbox, layers, depth=0):
    from concurrent.futures import ThreadPoolExecutor
    data, err = _try_overpass(sess, _combined_query(bbox, layers))
    w, s, e, n = bbox
    big_enough = max(e - w, n - s) > TILE_MIN_DEG
    if data is not None:
        remark = str(data.get("remark", ""))
        if not (remark and _size_related(remark)):
            return data.get("elements", [])
        if depth >= TILE_MAX_DEPTH or not big_enough:
            return data.get("elements", [])
        err = remark
    elif depth >= TILE_MAX_DEPTH or not big_enough or not _size_related(err):
        raise RuntimeError(err)
    out, failures = [], 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_combined, sess, sub, layers, depth + 1)
                for sub in _quad(bbox)]
        for f in futs:
            try:
                out.extend(f.result())
            except RuntimeError:
                failures += 1
    if failures == 4 and not out:
        raise RuntimeError(err)
    return out


def _fetch_pivot(sess, center, layers):
    q = _pivot_query(center, layers)
    if not q:
        return []
    data, _ = _try_overpass(sess, q)
    return (data or {}).get("elements", [])


def _expand_bbox(bbox, min_side_km):
    w, s, e, n = bbox
    m = min(max(e - w, n - s) * 0.5 + 0.01, 0.05)
    bw, bs, be, bn = w - m, s - m, e + m, n + m
    clat, clon = (s + n) / 2.0, (w + e) / 2.0
    kx = 111.32 * math.cos(math.radians(clat))
    half_lon = (min_side_km / 2.0) / max(kx, 1e-6)
    half_lat = (min_side_km / 2.0) / 110.57
    return (min(bw, clon - half_lon), min(bs, clat - half_lat),
            max(be, clon + half_lon), max(bn, clat + half_lat))


def fetch_osm(bbox, layers, session=None, center=None):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    sess = session or requests
    big = _expand_bbox(bbox, MIN_OSM_FETCH_KM)
    big_area = _expand_bbox(bbox, MIN_OSM_AREA_FETCH_KM)

    biomes = [l for l in layers if LAYERS.get(l, {}).get("method") == "smooth_fill"]
    rest = [l for l in layers if l not in biomes]
    groups = [g for g in (rest, biomes) if g]

    print(f"[relief] osm: {len(groups)} quer{'y' if len(groups) == 1 else 'ies'} "
          f"({len(layers)} layers), {len(OVERPASS_ENDPOINTS)} mirrors hedged", flush=True)
    dropped, errors, group_els = [], [], []
    with ThreadPoolExecutor(max_workers=len(groups) + 1) as ex:
        futs = [(ex.submit(_fetch_combined, sess,
                           (big_area if g is biomes else big), g), g) for g in groups]
        fp = (ex.submit(_fetch_pivot, sess, center, layers)
              if center is not None else None)
        for fut, g in futs:
            try:
                group_els.append(fut.result())
            except RuntimeError as exc:
                dropped.extend(g)
                errors.append(str(exc))
        try:
            pivot_els = fp.result() if fp is not None else []
        except Exception:
            pivot_els = []

    seen, elements = set(), []
    for els in group_els + [pivot_els]:
        for el in els:
            key = (el.get("type"), el.get("id"))
            if key in seen:
                continue
            seen.add(key)
            elements.append(el)
    if not elements and dropped:
        raise RuntimeError(_overpass_error(errors))
    return {"elements": elements}, dropped


def _way_coords(el):
    g = el.get("geometry")
    if not g:
        return None
    return [(p["lon"], p["lat"]) for p in g if "lon" in p and "lat" in p]


def _element_polygons(el):
    if el.get("type") == "way":
        c = _way_coords(el)
        if c and len(c) >= 4 and c[0] == c[-1]:
            p = shapely.make_valid(Polygon(c))
            if p.area > 0:
                yield from (p.geoms if isinstance(p, MultiPolygon) else [p])
    elif el.get("type") == "relation":
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                 for m in el.get("members", [])
                 if m.get("geometry") and len(m["geometry"]) >= 2]
        if lines:
            for poly in polygonize(unary_union(lines)):
                if poly.area > 0:
                    yield poly


def _element_lines(el):
    if el.get("type") == "way":
        c = _way_coords(el)
        if c and len(c) >= 2:
            yield LineString(c)


def _matches(name, tags):
    if name == "buildings":
        return "building" in tags
    if name == "roads":
        return tags.get("highway") in {"motorway", "trunk", "primary", "secondary",
                                       "tertiary", "residential", "unclassified",
                                       "service", "living_street"}
    if name == "railways":
        return tags.get("railway") in {"rail", "light_rail", "subway", "tram",
                                       "narrow_gauge", "monorail"}
    if name == "paths":
        return tags.get("highway") in {"path", "footway", "cycleway", "bridleway",
                                       "steps", "pedestrian", "track"}
    if name == "rivers":
        return tags.get("waterway") in {"river", "stream", "canal", "drain"}
    if name == "lakes":
        return (tags.get("natural") == "water" or tags.get("landuse") == "reservoir"
                or "water" in tags)
    if name == "forests":
        return tags.get("natural") == "wood" or tags.get("landuse") == "forest"
    if name == "grassland":
        return (tags.get("natural") in {"grassland", "heath"}
                or tags.get("landuse") in {"grass", "meadow"})
    if name == "parks":
        return (tags.get("leisure") in {"park", "garden", "recreation_ground",
                                        "pitch", "golf_course"}
                or tags.get("landuse") == "recreation_ground")
    if name == "beach":
        return tags.get("natural") in {"beach", "shingle"}
    if name == "farmland":
        return tags.get("landuse") in {"farmland", "orchard", "vineyard", "farmyard"}
    if name == "wetland":
        return tags.get("natural") in {"wetland", "marsh"}
    if name == "snow":
        return tags.get("natural") in {"glacier", "bare_rock"}
    if name == "deserts":
        return (tags.get("natural") in {"desert", "sand", "dune", "scrub"}
                or tags.get("surface") == "sand")
    return False


def classify(data, layers):
    out = {name: [] for name in layers}
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        for name in layers:
            if not _matches(name, tags):
                continue
            if LAYERS[name]["kind"] == "area":
                out[name].extend(_element_polygons(el))
            else:
                out[name].extend(_element_lines(el))
            break
    return out


def _project(frame, geom):
    return transform(lambda lon, lat: frame.xy(lon, lat), geom)


def _triangulate(polygon):
    polys = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]
    tri2d = []
    for poly in polys:
        ext = np.asarray(poly.exterior.coords)[:-1]
        if len(ext) < 3:
            continue
        verts = [ext]
        ends = [len(ext)]
        for hole in poly.interiors:
            h = np.asarray(hole.coords)[:-1]
            verts.append(h)
            ends.append(ends[-1] + len(h))
        V = np.concatenate(verts, axis=0)
        idx = earcut.triangulate_float64(V, np.array(ends))
        if len(idx):
            tri2d.append(V[np.asarray(idx).reshape(-1, 3)])
    return np.concatenate(tri2d, axis=0) if tri2d else np.zeros((0, 3, 2))


def _rings(polygon):
    polys = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]
    rings = []
    for poly in polys:
        rings.append(np.asarray(poly.exterior.coords))
        rings.extend(np.asarray(h.coords) for h in poly.interiors)
    return rings


def _wall(ring, z_low, z_high):
    a, b = ring[:-1], ring[1:]
    At = np.column_stack([a, z_high[:-1]])
    Bt = np.column_stack([b, z_high[1:]])
    Ab = np.column_stack([a, z_low[:-1]])
    Bb = np.column_stack([b, z_low[1:]])
    return np.concatenate([np.stack([At, Bt, Bb], axis=1),
                           np.stack([At, Bb, Ab], axis=1)], axis=0)


def extruded_prism(frame, poly_xy, height_mm, offset_mm):
    tri = _triangulate(poly_xy)
    if tri.shape[0] == 0:
        return np.zeros((0, 3, 3))
    cx, cy = tri[:, :, 0], tri[:, :, 1]
    base = float(np.min(frame.terrain_z(cx, cy))) + offset_mm
    top_z = base + height_mm
    top = np.stack([cx, cy, np.full_like(cx, top_z)], axis=2)
    bottom = np.stack([cx, cy, np.full_like(cx, base)], axis=2)[:, ::-1, :]
    walls = []
    for r in _rings(poly_xy):
        zl = np.full(len(r), base)
        zh = np.full(len(r), top_z)
        walls.append(_wall(r, zl, zh))
    return np.concatenate([top, bottom] + walls, axis=0)


def _buildings_mesh(frame, geoms, clip_lonlat, cfg):
    h_mm = max(float(frame.lift(frame.z0 + cfg["height_m"])), cfg["min_mm"])
    parts = []
    for g in geoms:
        g = g.intersection(clip_lonlat)
        if g.is_empty:
            continue
        poly_xy = _project(frame, g)
        if poly_xy.is_empty or poly_xy.area <= 0:
            continue
        polys = poly_xy.geoms if isinstance(poly_xy, MultiPolygon) else [poly_xy]
        for pp in polys:
            if isinstance(pp, Polygon) and pp.area > 0:
                parts.append(extruded_prism(frame, pp, h_mm, cfg["offset_mm"]))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))


def _cell_deg(terrain, frame):
    return max((frame.e - frame.w) / (terrain.width - 1),
               (frame.n - frame.s) / (terrain.height - 1))


WELD_TARGET_MM = 0.6


def _weld_depth(frame, embed):
    """How far a draped feature sinks into the terrain. Deep enough to span
    several print layers so the slicer keeps the feature fused to the terrain
    (a sub-layer overlap can read as a detached shell), but capped well inside
    the base so it never follows the surface out through the model floor."""
    cap = max(0.0, frame.base_mm - 0.2)
    return max(embed, min(WELD_TARGET_MM, cap))


def _chaikin(pts, iters=2):
    pts = np.asarray(pts, dtype=float)
    for _ in range(iters):
        if len(pts) < 3:
            break
        p, q = pts[:-1], pts[1:]
        cut = np.empty((2 * len(p), 2))
        cut[0::2] = 0.75 * p + 0.25 * q
        cut[1::2] = 0.25 * p + 0.75 * q
        pts = np.vstack([pts[0], cut, pts[-1]])
    return pts


def _smooth_geom(g, iters=2):
    if isinstance(g, LineString) and len(g.coords) >= 3:
        return LineString(_chaikin(np.asarray(g.coords), iters))
    if hasattr(g, "geoms"):
        return unary_union([_smooth_geom(p, iters) for p in g.geoms])
    return g


def fill_cutout(terrain, frame, geoms, layers, widths=None):
    widths = widths or {}
    parts = []
    for name in ("roads", "paths", "rivers", "railways"):
        if name not in layers:
            continue
        w = widths.get(name) or LAYERS[name]["width_m"]
        half = w / (frame.mppd * frame.cos) / 2.0 * 1.3
        for g in geoms.get(name, []):
            parts.append(_smooth_geom(g).buffer(half, cap_style=1, join_style=1))
    if "lakes" in layers:
        parts.extend(geoms.get("lakes", []))
    return unary_union(parts) if parts else None


def _ribbon_tube(L, R, zb_l, zb_r, thickness_mm, weld=None, sink_l=None, sink_r=None):
    n = len(L)
    bl = sink_l if weld is not None else zb_l
    br = sink_r if weld is not None else zb_r
    LT = np.column_stack([L, zb_l + thickness_mm])
    RT = np.column_stack([R, zb_r + thickness_mm])
    RB = np.column_stack([R, br])
    LB = np.column_stack([L, bl])
    C = np.stack([LT, RT, RB, LB], axis=1)

    tris = []
    for k in range(4):
        k2 = (k + 1) % 4
        a = C[:-1, k]
        b = C[:-1, k2]
        c = C[1:, k2]
        d = C[1:, k]
        tris.append(np.stack([a, b, c], axis=1))
        tris.append(np.stack([a, c, d], axis=1))

    f = C[0]
    tris.append(np.stack([f[0], f[2], f[1]])[None])
    tris.append(np.stack([f[0], f[3], f[2]])[None])
    e = C[n - 1]
    tris.append(np.stack([e[0], e[1], e[2]])[None])
    tris.append(np.stack([e[0], e[2], e[3]])[None])
    return np.concatenate(tris, axis=0)


def draped_ribbon(frame, line_geom, width_m, offset_mm, thickness_mm, cell_deg, weld=None):
    lines = line_geom.geoms if hasattr(line_geom, "geoms") else [line_geom]
    half_mm = (width_m * 0.5) * frame.scale
    parts = []
    for ls in lines:
        if not isinstance(ls, LineString) or len(ls.coords) < 2:
            continue
        ls = segmentize(LineString(_chaikin(np.asarray(ls.coords), 2)), cell_deg)
        lon = np.asarray(ls.coords)[:, 0]
        lat = np.asarray(ls.coords)[:, 1]
        X, Y = frame.xy(lon, lat)
        P = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        keep = np.concatenate([[True], np.any(np.abs(np.diff(P, axis=0)) > 1e-9, axis=1)])
        P = P[keep]
        if len(P) < 2:
            continue
        d = np.diff(P, axis=0)
        seg = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        sn = np.column_stack([-seg[:, 1], seg[:, 0]])
        vn = np.zeros_like(P)
        vn[:-1] += sn
        vn[1:] += sn
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
        left = P + vn * half_mm
        right = P - vn * half_mm
        zl = frame.terrain_z(left[:, 0], left[:, 1]) + offset_mm
        zr = frame.terrain_z(right[:, 0], right[:, 1]) + offset_mm
        sl = frame.terrain_z(left[:, 0], left[:, 1]) - weld if weld is not None else None
        sr = frame.terrain_z(right[:, 0], right[:, 1]) - weld if weld is not None else None
        parts.append(_ribbon_tube(left, right, zl, zr, thickness_mm,
                                  weld=weld, sink_l=sl, sink_r=sr))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))


def _solidify(P, simp, frame, offset_mm, thickness_mm, mm_field=None,
              style="emboss", embed=0.0, weld=None, edge_bbox=None):
    v0, v1, v2 = P[simp[:, 0]], P[simp[:, 1]], P[simp[:, 2]]
    area2 = ((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
             - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1]))
    s = simp.copy()
    flip = area2 < 0
    s[flip] = s[flip][:, [0, 2, 1]]

    base = frame.terrain_z(P[:, 0], P[:, 1])
    if mm_field is None:
        zt = base + offset_mm
        ztop = zt + thickness_mm
    else:
        mm = np.asarray(mm_field(P[:, 0], P[:, 1]), float)
        if style == "inset":
            ztop = base - mm + 0.06
            zt = ztop - thickness_mm
        else:
            ztop = base + mm
            zt = base - embed

    if weld is not None:
        zt = base - weld
        if edge_bbox is not None:
            xmin, xmax, ymin, ymax = edge_bbox
            tol = max(xmax - xmin, ymax - ymin) * 1e-4 + 1e-6
            on_edge = ((np.abs(P[:, 0] - xmin) < tol) | (np.abs(P[:, 0] - xmax) < tol)
                       | (np.abs(P[:, 1] - ymin) < tol) | (np.abs(P[:, 1] - ymax) < tol))
            zt = np.where(on_edge, base, zt)

    def node(idx, z):
        return np.stack([P[idx, 0], P[idx, 1], z[idx]], axis=1)

    A, B, C = node(s[:, 0], ztop), node(s[:, 1], ztop), node(s[:, 2], ztop)
    top = np.stack([A, B, C], axis=1)
    Ab, Bb, Cb = node(s[:, 0], zt), node(s[:, 1], zt), node(s[:, 2], zt)
    bottom = np.stack([Ab, Cb, Bb], axis=1)

    de = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]], axis=0)
    n = len(P)
    present = set((int(a) * n + int(b)) for a, b in de)
    keep = np.array([(int(b) * n + int(a)) not in present for a, b in de])
    be = de[keep]
    a, b = be[:, 0], be[:, 1]
    At = np.stack([P[a, 0], P[a, 1], ztop[a]], axis=1)
    Bt = np.stack([P[b, 0], P[b, 1], ztop[b]], axis=1)
    Abw = np.stack([P[a, 0], P[a, 1], zt[a]], axis=1)
    Bbw = np.stack([P[b, 0], P[b, 1], zt[b]], axis=1)
    wall = np.concatenate([np.stack([At, Bbw, Bt], axis=1),
                           np.stack([At, Abw, Bbw], axis=1)], axis=0)
    return np.concatenate([top, bottom, wall], axis=0)


def _poly_parts(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_poly_parts(g))
        return out
    return []


def _clean_ring(r):
    r = np.asarray(r, float)
    if len(r) >= 2 and np.allclose(r[0], r[-1]):
        r = r[:-1]
    if len(r) < 3:
        return None
    d = np.linalg.norm(r - np.roll(r, 1, axis=0), axis=1)
    r = r[d > 1e-7]
    return r if len(r) >= 3 else None


def _earcut_drape(frame, poly_xy, offset_mm, thickness_mm, weld=None):
    tri = _triangulate(poly_xy)
    if tri.shape[0] == 0:
        return np.zeros((0, 3, 3))
    cx, cy = tri[:, :, 0], tri[:, :, 1]
    tz = frame.terrain_z(cx, cy)
    z = tz + offset_mm
    ztop = z + thickness_mm
    zb = (tz - weld) if weld is not None else z
    top = np.stack([cx, cy, ztop], axis=2)
    bottom = np.stack([cx, cy, zb], axis=2)[:, ::-1, :]
    walls = []
    for r in _rings(poly_xy):
        rt = frame.terrain_z(r[:, 0], r[:, 1])
        wb = (rt - weld) if weld is not None else (rt + offset_mm)
        walls.append(_wall(r, wb, rt + offset_mm + thickness_mm))
    return np.concatenate([top, bottom] + walls, axis=0)


def _interior_grid(frame, pp, cap=120000):
    import shapely
    t = frame.terrain
    gx = t.xs * frame.scale - frame.ox
    gy = t.ys * frame.scale - frame.oy
    minx, miny, maxx, maxy = pp.bounds
    jx = np.where((gx >= minx) & (gx <= maxx))[0]
    iy = np.where((gy >= miny) & (gy <= maxy))[0]
    if len(jx) < 1 or len(iy) < 1:
        return None
    n = len(jx) * len(iy)
    if n > cap:
        s = int(math.ceil(math.sqrt(n / cap)))
        jx, iy = jx[::s], iy[::s]
    step = gx[1] - gx[0] if len(gx) > 1 else 0.0
    inner = pp.buffer(-0.25 * step) if step > 0 else pp
    if inner.is_empty:
        return None
    GX, GY = np.meshgrid(gx[jx], gy[iy])
    px, py = GX.ravel(), GY.ravel()
    keep = shapely.contains_xy(inner, px, py)
    if not keep.any():
        return None
    return np.column_stack([px[keep], py[keep]])


def _cdt_mesh(tr, poly, max_area, interior=None):
    verts, segs, holes = [], [], []
    for ri, ring in enumerate([poly.exterior, *poly.interiors]):
        rr = _clean_ring(np.asarray(ring.coords))
        if rr is None:
            if ri == 0:
                return None
            continue
        base = len(verts)
        verts.extend(rr.tolist())
        m = len(rr)
        segs.extend([[base + i, base + (i + 1) % m] for i in range(m)])
        if ri > 0:
            hp = Polygon(ring).representative_point()
            holes.append([hp.x, hp.y])
    if len(verts) < 3:
        return None
    if interior is not None and len(interior):
        verts.extend(interior.tolist())
    A = {"vertices": np.asarray(verts, float), "segments": np.asarray(segs, int)}
    if holes:
        A["holes"] = np.asarray(holes, float)
    flags = f"pq20a{max_area:.5f}" if interior is None else f"pq20a{max_area:.5f}Y"
    try:
        out = tr.triangulate(A, flags)
    except Exception:
        return None
    if "triangles" not in out or not len(out["triangles"]):
        return None
    return out["vertices"], out["triangles"]


def _cdt_solid(tr, poly, frame, offset_mm, thickness_mm, max_area, interior=None,
               mm_field=None, style="emboss", embed=0.0, weld=None, edge_bbox=None):
    m = _cdt_mesh(tr, poly, max_area, interior=interior)
    if m is None:
        return None
    return _solidify(m[0], m[1], frame, offset_mm, thickness_mm,
                     mm_field=mm_field, style=style, embed=embed, weld=weld,
                     edge_bbox=edge_bbox)


def _solidify_water(P, simp, frame, top_z, embed, bed_drop, min_thick, weld=None):
    v0, v1, v2 = P[simp[:, 0]], P[simp[:, 1]], P[simp[:, 2]]
    area2 = ((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
             - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1]))
    s = simp.copy()
    flip = area2 < 0
    s[flip] = s[flip][:, [0, 2, 1]]

    bed = frame.terrain_z(P[:, 0], P[:, 1])
    sink = max(embed, weld) if weld is not None else embed
    zt = np.minimum(bed - bed_drop - sink, top_z - min_thick)
    ztop = np.full(len(P), float(top_z))

    def node(idx, z):
        return np.stack([P[idx, 0], P[idx, 1], z[idx]], axis=1)

    A, B, C = node(s[:, 0], ztop), node(s[:, 1], ztop), node(s[:, 2], ztop)
    top = np.stack([A, B, C], axis=1)
    Ab, Bb, Cb = node(s[:, 0], zt), node(s[:, 1], zt), node(s[:, 2], zt)
    bottom = np.stack([Ab, Cb, Bb], axis=1)

    de = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]], axis=0)
    n = len(P)
    present = set((int(a) * n + int(b)) for a, b in de)
    keep = np.array([(int(b) * n + int(a)) not in present for a, b in de])
    be = de[keep]
    a, b = be[:, 0], be[:, 1]
    At = np.stack([P[a, 0], P[a, 1], ztop[a]], axis=1)
    Bt = np.stack([P[b, 0], P[b, 1], ztop[b]], axis=1)
    Abw = np.stack([P[a, 0], P[a, 1], zt[a]], axis=1)
    Bbw = np.stack([P[b, 0], P[b, 1], zt[b]], axis=1)
    wall = np.concatenate([np.stack([At, Bbw, Bt], axis=1),
                           np.stack([At, Abw, Bbw], axis=1)], axis=0)
    return np.concatenate([top, bottom, wall], axis=0)


def _cdt_water(tr, poly, frame, top_z, embed, bed_drop, min_thick, max_area, weld=None):
    m = _cdt_mesh(tr, poly, max_area)
    if m is None:
        return None
    return _solidify_water(m[0], m[1], frame, top_z, embed, bed_drop, min_thick, weld=weld)


def _earcut_water(frame, poly_xy, top_z, embed, bed_drop, min_thick, weld=None):
    tri = _triangulate(poly_xy)
    if tri.shape[0] == 0:
        return np.zeros((0, 3, 3))
    sink = max(embed, weld) if weld is not None else embed
    cx, cy = tri[:, :, 0], tri[:, :, 1]
    bed = frame.terrain_z(cx, cy)
    zb = np.minimum(bed - bed_drop - sink, top_z - min_thick)
    top = np.stack([cx, cy, np.full_like(cx, top_z)], axis=2)
    bottom = np.stack([cx, cy, zb], axis=2)[:, ::-1, :]
    walls = []
    for r in _rings(poly_xy):
        bl = frame.terrain_z(r[:, 0], r[:, 1])
        zl = np.minimum(bl - bed_drop - sink, top_z - min_thick)
        walls.append(_wall(r, zl, np.full(len(r), top_z)))
    return np.concatenate([top, bottom] + walls, axis=0)


def filled_water(frame, region_lonlat, level_pct, proud_mm, embed, bed_drop,
                 min_thick, max_area, level_m=None, weld=None):
    import triangle as tr
    poly_xy = _project(frame, region_lonlat)
    fixed_top = (float(frame.lift(level_m)) + proud_mm) if level_m is not None else None
    parts = []
    for raw in _poly_parts(poly_xy):
        for pp in _poly_parts(raw.buffer(0)):
            if pp.area <= 1e-6:
                continue
            t = _triangulate(pp)
            if t.shape[0] == 0:
                continue
            if fixed_top is not None:
                top_z = fixed_top
            else:
                cen = t.mean(axis=1)
                bed = frame.terrain_z(cen[:, 0], cen[:, 1])
                top_z = float(np.percentile(bed, level_pct)) + proud_mm
            area_cap = max(max_area, pp.area / 120000.0)
            m = _cdt_water(tr, pp, frame, top_z, embed, bed_drop, min_thick, area_cap,
                           weld=weld)
            if m is None:
                m = _earcut_water(frame, pp, top_z, embed, bed_drop, min_thick, weld=weld)
            if len(m):
                parts.append(m)
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))


def biome_height_field(terrain, frame, entries, default_mm, transition_mm):
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    H, W = terrain.height, terrain.width
    gx = terrain.xs * frame.scale - frame.ox
    gy = terrain.ys * frame.scale - frame.oy
    grid = np.full((H, W), np.nan if default_mm is None else float(default_mm))

    for poly_ll, mm in entries:
        poly_xy = _project(frame, poly_ll)
        for pp in _poly_parts(poly_xy.buffer(0)):
            minx, miny, maxx, maxy = pp.bounds
            jx = np.where((gx >= minx) & (gx <= maxx))[0]
            iy = np.where((gy >= miny) & (gy <= maxy))[0]
            if len(jx) < 1 or len(iy) < 1:
                continue
            GX, GY = np.meshgrid(gx[jx], gy[iy])
            keep = shapely.contains_xy(pp, GX.ravel(), GY.ravel()).reshape(GX.shape)
            block = grid[np.ix_(iy, jx)]
            block[keep] = mm
            grid[np.ix_(iy, jx)] = block

    painted = ~np.isnan(grid)
    if not painted.any():
        return None
    if not painted.all():
        idx = distance_transform_edt(~painted, return_distances=False, return_indices=True)
        grid = grid[tuple(idx)]

    cell_mm = (gx[1] - gx[0]) if W > 1 else 1.0
    sigma = transition_mm / max(cell_mm, 1e-6)
    if sigma > 0.1:
        grid = gaussian_filter(grid, sigma=sigma, mode="nearest")

    spanx = max(gx[-1] - gx[0], 1e-9)
    spany = max(gy[-1] - gy[0], 1e-9)

    def sample(x, y):
        fx = np.clip((np.asarray(x, float) - gx[0]) / spanx, 0, 1) * (W - 1)
        fy = np.clip((np.asarray(y, float) - gy[0]) / spany, 0, 1) * (H - 1)
        j0 = np.floor(fx).astype(int); i0 = np.floor(fy).astype(int)
        j1 = np.minimum(j0 + 1, W - 1); i1 = np.minimum(i0 + 1, H - 1)
        tx = fx - j0; ty = fy - i0
        v00 = grid[i0, j0]; v01 = grid[i0, j1]
        v10 = grid[i1, j0]; v11 = grid[i1, j1]
        return (v00 * (1 - tx) * (1 - ty) + v01 * tx * (1 - ty)
                + v10 * (1 - tx) * ty + v11 * tx * ty)

    return sample


def draped_fill_smooth(terrain, frame, region_lonlat, offset_mm, thickness_mm, max_area,
                       mm_field=None, style="emboss", embed=0.0, weld=None, edge_bbox=None):
    import triangle as tr
    region_lonlat = segmentize(region_lonlat, _cell_deg(terrain, frame))
    poly_xy = _project(frame, region_lonlat)
    parts = []
    for raw in _poly_parts(poly_xy):
        for pp in _poly_parts(raw.buffer(0)):
            if pp.area <= 1e-6:
                continue
            area_cap = max(max_area, pp.area / 120000.0)
            interior = _interior_grid(frame, pp)
            tris = _cdt_solid(tr, pp, frame, offset_mm, thickness_mm, area_cap,
                              interior=interior, mm_field=mm_field, style=style,
                              embed=embed, weld=weld, edge_bbox=edge_bbox)
            if tris is None:
                tris = _earcut_drape(frame, pp, offset_mm, thickness_mm, weld=weld)
            if len(tris):
                parts.append(tris)
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))


def _relief_zparams(style, mm, thickness, embed):
    if style == "inset":
        top = -mm + 0.06
        return top - thickness, thickness
    return -embed, mm + embed


def build_layer_mesh(terrain, frame, name, geoms, clip_lonlat, subtract=None,
                     relief=("emboss", 0.4, 0.4), width_m=None, hfield=None, levels=None,
                     tile_bbox=None):
    cfg = LAYERS[name]
    method = cfg["method"]
    style, mm, embed = relief
    if method == "prism":
        return _buildings_mesh(frame, geoms, clip_lonlat, cfg)

    clipped = [g.intersection(clip_lonlat) for g in geoms]
    clipped = [g for g in clipped if not g.is_empty]
    if not clipped:
        return np.zeros((0, 3, 3))

    base_thickness = cfg["thickness_mm"]
    offset, thickness = _relief_zparams(style, mm, base_thickness, embed)
    weld = _weld_depth(frame, embed) if style == "emboss" else None

    if method == "smooth_fill":
        region = unary_union(clipped).intersection(clip_lonlat)
        if subtract is not None:
            region = region.difference(subtract)
        if region.is_empty:
            return np.zeros((0, 3, 3))
        mm_cell = _cell_deg(terrain, frame) * frame.mppd * frame.cos * frame.scale
        max_area = max(mm_cell * mm_cell * 0.5, 0.4)
        return draped_fill_smooth(terrain, frame, region, offset, thickness, max_area,
                                  mm_field=hfield, style=style, embed=embed, weld=weld,
                                  edge_bbox=tile_bbox)

    cell = _cell_deg(terrain, frame)
    if method == "ribbon":
        width = width_m if width_m else cfg["width_m"]
        parts = []
        for g in clipped:
            parts.append(draped_ribbon(frame, g, width, offset, thickness, cell, weld=weld))
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))

    if method == "water":
        proud = (-mm + 0.06) if style == "inset" else mm
        bed_drop = mm if style == "inset" else 0.0
        mm_cell = _cell_deg(terrain, frame) * frame.mppd * frame.cos * frame.scale
        max_area = max(mm_cell * mm_cell * 0.5, 0.4)
        min_thick = max(base_thickness, 0.4)
        lv = levels if levels is not None else [None] * len(geoms)
        parts = []
        for g_full, level_m in zip(geoms, lv):
            frag = g_full.intersection(clip_lonlat)
            if frag.is_empty:
                continue
            poly = segmentize(frag, cell)
            parts.append(filled_water(frame, poly, cfg["level_pct"], proud,
                                      embed, bed_drop, min_thick, max_area,
                                      level_m=level_m, weld=weld))
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3, 3))

    return np.zeros((0, 3, 3))


def ground_mesh(terrain, frame, geoms, layers, clip_lonlat, cutout, relief, hfield=None,
                tile_bbox=None):
    style, mm, embed = relief
    biome_polys = []
    for name in layers:
        if LAYERS[name]["method"] == "smooth_fill":
            biome_polys.extend(geoms.get(name, []))
    region = clip_lonlat
    if biome_polys:
        region = region.difference(unary_union(biome_polys))
    if cutout is not None and not cutout.is_empty:
        region = region.difference(cutout)
    region = region.intersection(clip_lonlat)
    if region.is_empty:
        return np.zeros((0, 3, 3))
    offset, thickness = _relief_zparams(style, mm, 0.5, embed)
    weld = _weld_depth(frame, embed) if style == "emboss" else None
    mm_cell = _cell_deg(terrain, frame) * frame.mppd * frame.cos * frame.scale
    max_area = max(mm_cell * mm_cell * 0.5, 0.4)
    return draped_fill_smooth(terrain, frame, region, offset, thickness, max_area,
                              mm_field=hfield, style=style, embed=embed, weld=weld,
                              edge_bbox=tile_bbox)


def engrave_footprint(frame, geoms, layers, clip_lonlat, widths=None):
    widths = widths or {}
    margin = 0.4 / frame.scale / (frame.mppd * frame.cos)
    parts = []
    for name in layers:
        cfg = LAYERS.get(name)
        if not cfg or cfg["method"] == "prism":
            continue
        if cfg["method"] == "ribbon":
            width_m = widths.get(name) or cfg["width_m"]
            half = width_m / (frame.mppd * frame.cos) / 2.0 * 1.25
            for g in geoms.get(name, []):
                parts.append(_smooth_geom(g).buffer(half, cap_style=1, join_style=1))
        else:
            for g in geoms.get(name, []):
                parts.append(g.buffer(margin, join_style=2))
    if not parts:
        return None
    fp = unary_union(parts).intersection(clip_lonlat)
    return fp if not fp.is_empty else None


def groove_cutter(terrain, frame, footprint_lonlat, depth_mm):
    mm_cell = _cell_deg(terrain, frame) * frame.mppd * frame.cos * frame.scale
    max_area = max(mm_cell * mm_cell * 0.5, 0.4)
    return draped_fill_smooth(terrain, frame, footprint_lonlat,
                              -depth_mm, depth_mm + 0.4, max_area)
