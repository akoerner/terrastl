import math
import numpy as np


def metric_extent(bounds):
    w, s, e, n = bounds
    mean_lat = math.radians((n + s) / 2.0)
    mppd = 111320.0
    span_x = (e - w) * mppd * math.cos(mean_lat)
    span_y = (n - s) * mppd
    return span_x, span_y


def point_grids(bounds, height, width):
    w, s, e, n = bounds
    span_x, span_y = metric_extent(bounds)
    xs = np.linspace(0.0, span_x, width)
    ys = np.linspace(0.0, span_y, height)
    lons = np.linspace(w, e, width)
    lats = np.linspace(s, n, height)
    return xs, ys, lons, lats


def fill_nans(Z):
    Z = Z.astype(np.float64)
    nan = np.isnan(Z)
    if nan.any():
        Z[nan] = np.nanmin(Z[~nan]) if (~nan).any() else 0.0
    return Z


class Terrain:
    """Resampled DEM in a local metric frame. Row 0 is south, col 0 is west."""

    def __init__(self, Z, bounds):
        Z = np.flipud(np.asarray(Z, dtype=np.float64))
        self.Z = fill_nans(Z)
        self.bounds = bounds
        self.height, self.width = self.Z.shape
        self.xs, self.ys, self.lons, self.lats = point_grids(
            bounds, self.height, self.width
        )

    def sample(self, x, y):
        span_x, span_y = self.xs[-1], self.ys[-1]
        fx = np.clip(x / span_x, 0, 1) * (self.width - 1)
        fy = np.clip(y / span_y, 0, 1) * (self.height - 1)
        j0 = np.floor(fx).astype(int)
        i0 = np.floor(fy).astype(int)
        j1 = np.minimum(j0 + 1, self.width - 1)
        i1 = np.minimum(i0 + 1, self.height - 1)
        tx = fx - j0
        ty = fy - i0
        z00 = self.Z[i0, j0]; z01 = self.Z[i0, j1]
        z10 = self.Z[i1, j0]; z11 = self.Z[i1, j1]
        top = z00 * (1 - tx) + z01 * tx
        bot = z10 * (1 - tx) + z11 * tx
        return top * (1 - ty) + bot * ty


class Frame:
    """Shared mapping from lon/lat/elevation into print millimetres.

    Origin (0, 0) in x/y is placed at `center` (the selection centroid) so the
    exported origin matches the geometric centre of the chosen region.
    """

    def __init__(self, terrain, target_mm, base_mm, exaggeration,
                 center=None, floor_z=None, fixed_scale=None):
        self.terrain = terrain
        self.w, self.s, self.e, self.n = terrain.bounds
        if fixed_scale is not None:
            self.scale = float(fixed_scale)
        else:
            self.scale = target_mm / max(terrain.xs[-1], terrain.ys[-1])
        self.z0 = float(floor_z if floor_z is not None else np.nanmin(terrain.Z))
        self.exaggeration = exaggeration
        self.base_mm = base_mm
        self.mppd = 111320.0
        self.cos = math.cos(math.radians((self.s + self.n) / 2.0))
        if center is None:
            self.ox = self.oy = 0.0
        else:
            clon, clat = center
            self.ox = (clon - self.w) * self.mppd * self.cos * self.scale
            self.oy = (clat - self.s) * self.mppd * self.scale

    def xy(self, lon, lat):
        x = (np.asarray(lon, float) - self.w) * self.mppd * self.cos * self.scale - self.ox
        y = (np.asarray(lat, float) - self.s) * self.mppd * self.scale - self.oy
        return x, y

    def lift(self, z_m):
        return (np.asarray(z_m, float) - self.z0) * self.exaggeration * self.scale

    def terrain_z(self, x_mm, y_mm):
        lx = (np.asarray(x_mm) + self.ox) / self.scale
        ly = (np.asarray(y_mm) + self.oy) / self.scale
        return self.lift(self.terrain.sample(lx, ly))

    @property
    def base(self):
        return -self.base_mm


def cell_centers(lons, lats):
    return 0.5 * (lons[:-1] + lons[1:]), 0.5 * (lats[:-1] + lats[1:])


def cell_mask(terrain, polygon):
    import shapely
    clon, clat = cell_centers(terrain.lons, terrain.lats)
    LON, LAT = np.meshgrid(clon, clat)
    return shapely.contains_xy(polygon, LON, LAT)


def _wall_quads(At, Bt, base):
    Ab = At.copy(); Bb = Bt.copy()
    if isinstance(base, tuple):
        Ab[:, 2] = base[0]; Bb[:, 2] = base[1]
    else:
        Ab[:, 2] = base; Bb[:, 2] = base
    t1 = np.stack([At, Bt, Bb], axis=1)
    t2 = np.stack([At, Bb, Ab], axis=1)
    return np.concatenate([t1, t2], axis=0)


def build_terrain_mesh(terrain, mask, frame):
    H, W = terrain.height, terrain.width
    X = np.broadcast_to(terrain.xs, (H, W)) * frame.scale - frame.ox
    Y = np.broadcast_to(terrain.ys[:, None], (H, W)) * frame.scale - frame.oy
    Zt = frame.lift(terrain.Z)
    base = frame.base

    ii, jj = np.where(mask)
    if ii.size == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)

    def corner(di, dj):
        return np.stack([X[ii + di, jj + dj], Y[ii + di, jj + dj], Zt[ii + di, jj + dj]], axis=1)

    p00, p01, p10, p11 = corner(0, 0), corner(0, 1), corner(1, 0), corner(1, 1)

    top = np.concatenate([
        np.stack([p00, p01, p11], axis=1),
        np.stack([p00, p11, p10], axis=1),
    ], axis=0)

    def floor(p):
        q = p.copy(); q[:, 2] = base; return q

    b00, b01, b10, b11 = floor(p00), floor(p01), floor(p10), floor(p11)
    bottom = np.concatenate([
        np.stack([b00, b11, b01], axis=1),
        np.stack([b00, b10, b11], axis=1),
    ], axis=0)

    padded = np.zeros((H + 1, W + 1), dtype=bool)
    padded[1:-1, 1:-1] = mask
    m = padded[1:-1, 1:-1]
    south = m & ~padded[0:-2, 1:-1]
    north = m & ~padded[2:, 1:-1]
    west = m & ~padded[1:-1, 0:-2]
    east = m & ~padded[1:-1, 2:]

    def pt(i, j):
        return np.stack([X[i, j], Y[i, j], Zt[i, j]], axis=1)

    walls = []
    si, sj = np.where(south)
    if si.size:
        walls.append(_wall_quads(pt(si, sj + 1), pt(si, sj), base))
    ni, nj = np.where(north)
    if ni.size:
        walls.append(_wall_quads(pt(ni + 1, nj), pt(ni + 1, nj + 1), base))
    wi, wj = np.where(west)
    if wi.size:
        walls.append(_wall_quads(pt(wi, wj), pt(wi + 1, wj), base))
    ei, ej = np.where(east)
    if ei.size:
        walls.append(_wall_quads(pt(ei + 1, ej + 1), pt(ei, ej + 1), base))

    return np.concatenate([top, bottom] + walls, axis=0)


def _flat_slab(X, Y, cells, z_top, z_bot, H, W):
    ii, jj = np.where(cells)
    if ii.size == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)

    grid = np.ndim(z_bot) > 0

    def bz(i, j):
        return z_bot[i, j] if grid else np.full(np.shape(i), z_bot)

    def corner(di, dj, z):
        return np.stack([X[ii + di, jj + dj], Y[ii + di, jj + dj],
                         np.full(ii.shape, z)], axis=1)

    def corner_bot(di, dj):
        return np.stack([X[ii + di, jj + dj], Y[ii + di, jj + dj],
                         bz(ii + di, jj + dj)], axis=1)

    p00, p01, p10, p11 = (corner(0, 0, z_top), corner(0, 1, z_top),
                          corner(1, 0, z_top), corner(1, 1, z_top))
    top = np.concatenate([np.stack([p00, p01, p11], axis=1),
                          np.stack([p00, p11, p10], axis=1)], axis=0)

    q00, q01, q10, q11 = (corner_bot(0, 0), corner_bot(0, 1),
                          corner_bot(1, 0), corner_bot(1, 1))
    bottom = np.concatenate([np.stack([q00, q11, q01], axis=1),
                             np.stack([q00, q10, q11], axis=1)], axis=0)

    padded = np.zeros((H + 1, W + 1), dtype=bool)
    padded[1:-1, 1:-1] = cells
    m = padded[1:-1, 1:-1]
    south = m & ~padded[0:-2, 1:-1]
    north = m & ~padded[2:, 1:-1]
    west = m & ~padded[1:-1, 0:-2]
    east = m & ~padded[1:-1, 2:]

    def pt(i, j):
        return np.stack([X[i, j], Y[i, j], np.full(np.shape(i), z_top)], axis=1)

    walls = []
    si, sj = np.where(south)
    if si.size:
        walls.append(_wall_quads(pt(si, sj + 1), pt(si, sj), (bz(si, sj + 1), bz(si, sj))))
    ni, nj = np.where(north)
    if ni.size:
        walls.append(_wall_quads(pt(ni + 1, nj), pt(ni + 1, nj + 1), (bz(ni + 1, nj), bz(ni + 1, nj + 1))))
    wi, wj = np.where(west)
    if wi.size:
        walls.append(_wall_quads(pt(wi, wj), pt(wi + 1, wj), (bz(wi, wj), bz(wi + 1, wj))))
    ei, ej = np.where(east)
    if ei.size:
        walls.append(_wall_quads(pt(ei + 1, ej + 1), pt(ei, ej + 1), (bz(ei + 1, ej + 1), bz(ei, ej + 1))))

    return np.concatenate([top, bottom] + walls, axis=0)


def build_ocean_mesh(terrain, mask, frame, sea_level_m=0.0, thickness_mm=0.8,
                     relief_offset=0.0):
    H, W = terrain.height, terrain.width
    X = np.broadcast_to(terrain.xs, (H, W)) * frame.scale - frame.ox
    Y = np.broadcast_to(terrain.ys[:, None], (H, W)) * frame.scale - frame.oy
    sea = float(frame.lift(np.array([sea_level_m]))[0]) + relief_offset

    below = terrain.Z < sea_level_m
    cellwater = below[:-1, :-1] & below[1:, :-1] & below[:-1, 1:] & below[1:, 1:]
    water = np.asarray(mask) & cellwater
    floor = frame.lift(terrain.Z)
    z_bot = np.minimum(floor - 0.15, sea - max(thickness_mm, 0.6))
    return _flat_slab(X, Y, _fill_diagonals(water), sea, z_bot, H, W)


def _fill_diagonals(mask):
    m = np.array(mask, dtype=bool)
    for _ in range(3):
        tl, tr = m[:-1, :-1], m[:-1, 1:]
        bl, br = m[1:, :-1], m[1:, 1:]
        a = tl & br & ~tr & ~bl
        b = tr & bl & ~tl & ~br
        if not a.any() and not b.any():
            break
        add_tr = np.zeros_like(m); add_tr[:-1, 1:] |= a
        add_bl = np.zeros_like(m); add_bl[1:, :-1] |= b
        m = m | add_tr | add_bl
    return m
