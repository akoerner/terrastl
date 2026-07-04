import io
import math
import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling

USGS_URL = ("https://elevation.nationalmap.gov/arcgis/rest/services/"
            "3DEPElevation/ImageServer/exportImage")
OPENTOPO_URL = "https://portal.opentopography.org/API/globaldem"
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

OPENTOPO_DEMTYPE = {"aw3d30": "AW3D30", "cop30": "COP30"}
HEADERS = {"User-Agent": "ReliefBench/1.0 (terrain STL generator)"}


def target_shape(bounds, max_dim):
    w, s, e, n = bounds
    mean_lat = math.radians((n + s) / 2.0)
    x = (e - w) * math.cos(mean_lat)
    y = (n - s)
    if x >= y:
        return max(2, round(max_dim * y / x)), int(max_dim)
    return int(max_dim), max(2, round(max_dim * x / y))


def _read_tiff(buf, max_dim):
    with rasterio.open(buf) as ds:
        b = ds.bounds
        bounds = (b.left, b.bottom, b.right, b.top)
        h, w = target_shape(bounds, max_dim)
        Z = ds.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float64)
        nodata = ds.nodata
    if nodata is not None:
        Z[Z == nodata] = np.nan
    Z[Z < -1.0e4] = np.nan
    return Z, bounds


def fetch_usgs(bounds, max_dim, session=None):
    sess = session or requests
    w, s, e, n = bounds
    h, width = target_shape(bounds, max_dim)
    params = {
        "bbox": f"{w},{s},{e},{n}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{width},{h}",
        "format": "tiff",
        "pixelType": "F32",
        "noData": -9999,
        "noDataInterpretation": "esriNoDataMatchAny",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    r = sess.get(USGS_URL, params=params, timeout=180)
    r.raise_for_status()
    if "image/tiff" not in r.headers.get("Content-Type", ""):
        raise RuntimeError(f"USGS returned non-raster response: {r.text[:200]}")
    return _read_tiff(io.BytesIO(r.content), max_dim)


def fetch_usgs_sized(bounds, width, height, session=None):
    """Fetch USGS 3DEP at an exact output grid. Used for tile alignment: when the
    request bbox and size place pixel centres on a shared global lattice, adjacent
    tiles sample identical points at the seam and meet with no step."""
    sess = session or requests
    w, s, e, n = bounds
    width = int(min(max(width, 2), 4096))
    height = int(min(max(height, 2), 4096))
    params = {
        "bbox": f"{w},{s},{e},{n}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "F32",
        "noData": -9999,
        "noDataInterpretation": "esriNoDataMatchAny",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    r = sess.get(USGS_URL, params=params, timeout=180)
    r.raise_for_status()
    if "image/tiff" not in r.headers.get("Content-Type", ""):
        raise RuntimeError(f"USGS returned non-raster response: {r.text[:200]}")
    with rasterio.open(io.BytesIO(r.content)) as ds:
        b = ds.bounds
        demb = (b.left, b.bottom, b.right, b.top)
        Z = ds.read(1).astype(np.float64)
        nodata = ds.nodata
    if nodata is not None:
        Z[Z == nodata] = np.nan
    Z[Z < -1.0e4] = np.nan
    return Z, demb


def fetch_opentopo(dataset, bounds, max_dim, api_key, session=None):
    if not api_key:
        raise RuntimeError("This dataset requires an OpenTopography API key "
                           "(OPENTOPO_API_KEY).")
    sess = session or requests
    w, s, e, n = bounds
    params = {
        "demtype": OPENTOPO_DEMTYPE[dataset],
        "west": w, "south": s, "east": e, "north": n,
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }
    r = sess.get(OPENTOPO_URL, params=params, timeout=180)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if "tiff" not in ctype and "octet-stream" not in ctype:
        raise RuntimeError(f"OpenTopography error: {r.text[:200]}")
    return _read_tiff(io.BytesIO(r.content), max_dim)


def _merc_x(lon, z):
    return (lon + 180.0) / 360.0 * (2 ** z) * 256.0


def _merc_y(lat, z):
    lat = max(min(lat, 85.05), -85.05)
    r = math.radians(lat)
    yf = (1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0
    return yf * (2 ** z) * 256.0


def _terrarium_zoom(bounds, max_dim):
    w, s, e, n = bounds
    span_px = max(_merc_x(e, 0) - _merc_x(w, 0), _merc_y(s, 0) - _merc_y(n, 0))
    z = math.ceil(math.log2(max(max_dim, 2) / max(span_px, 1e-9)))
    return int(min(max(z, 1), 14))


def _bilinear(grid, gx, gy):
    h, w = grid.shape
    x0 = np.clip(np.floor(gx).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(gy).astype(int), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    tx = np.clip(gx - x0, 0, 1)
    ty = np.clip(gy - y0, 0, 1)
    top = grid[y0, x0] * (1 - tx) + grid[y0, x1] * tx
    bot = grid[y1, x0] * (1 - tx) + grid[y1, x1] * tx
    return top * (1 - ty) + bot * ty


def fetch_terrarium(bounds, max_dim, session=None):
    sess = session or requests
    w, s, e, n = bounds
    z = _terrarium_zoom(bounds, max_dim)

    px0, px1 = _merc_x(w, z), _merc_x(e, z)
    py0, py1 = _merc_y(n, z), _merc_y(s, z)
    tx0, tx1 = int(px0 // 256), int(px1 // 256)
    ty0, ty1 = int(py0 // 256), int(py1 // 256)

    cols, rows = tx1 - tx0 + 1, ty1 - ty0 + 1
    mosaic = np.full((rows * 256, cols * 256), np.nan, dtype=np.float64)
    ntiles = 2 ** z
    got = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = TERRARIUM_URL.format(z=z, x=tx % ntiles, y=ty)
            r = sess.get(url, headers=HEADERS, timeout=60)
            if r.status_code != 200:
                continue
            with rasterio.open(io.BytesIO(r.content)) as ds:
                rgb = ds.read([1, 2, 3]).astype(np.float64)
            elev = rgb[0] * 256.0 + rgb[1] + rgb[2] / 256.0 - 32768.0
            r0 = (ty - ty0) * 256
            c0 = (tx - tx0) * 256
            mosaic[r0:r0 + 256, c0:c0 + 256] = elev
            got += 1
    if got == 0:
        raise RuntimeError("No terrain tiles returned for this region.")

    h, width = target_shape(bounds, max_dim)
    lons = np.linspace(w, e, width)
    lats = np.linspace(n, s, h)
    gx = np.array([_merc_x(lon, z) for lon in lons]) - tx0 * 256
    gy = np.array([_merc_y(lat, z) for lat in lats]) - ty0 * 256
    GX, GY = np.meshgrid(gx, gy)
    Z = _bilinear(mosaic, GX, GY)
    return Z, bounds


def fetch_dem(dataset, bounds, max_dim, api_key=None, session=None):
    if dataset == "usgs10m":
        return fetch_usgs(bounds, max_dim, session)
    if dataset in OPENTOPO_DEMTYPE:
        return fetch_opentopo(dataset, bounds, max_dim, api_key, session)
    if dataset == "terrarium":
        return fetch_terrarium(bounds, max_dim, session)
    raise ValueError(f"Unknown dataset: {dataset}")
