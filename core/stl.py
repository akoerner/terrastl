import struct
import numpy as np


def triangle_normals(tris):
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    n = np.cross(a, b)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return n / norm


def write_binary_stl(tris, fileobj):
    tris = np.asarray(tris, dtype=np.float32)
    if tris.size == 0:
        tris = tris.reshape(0, 3, 3)
    count = tris.shape[0]
    normals = triangle_normals(tris).astype(np.float32)

    fileobj.write(b"\0" * 80)
    fileobj.write(struct.pack("<I", count))

    record = np.zeros((count, 12), dtype=np.float32)
    record[:, 0:3] = normals
    record[:, 3:6] = tris[:, 0]
    record[:, 6:9] = tris[:, 1]
    record[:, 9:12] = tris[:, 2]

    buf = bytearray(count * 50)
    floats = record.tobytes()
    for i in range(count):
        buf[i * 50 : i * 50 + 48] = floats[i * 48 : i * 48 + 48]
    fileobj.write(bytes(buf))


def stl_bytes(tris):
    import io
    out = io.BytesIO()
    write_binary_stl(tris, out)
    return out.getvalue()


def combine_meshes(meshes):
    arrs = [np.asarray(m, dtype=np.float32) for m in meshes if len(m)]
    if not arrs:
        return np.zeros((0, 3, 3), dtype=np.float32)
    return np.concatenate(arrs, axis=0)


def _hex_rgba(h):
    h = (h or "").lstrip("#")
    if len(h) != 6:
        return [180, 180, 180, 255]
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255]


def _to_trimesh(tris, color=None):
    import trimesh
    tris = np.asarray(tris, dtype=np.float64)
    v = tris.reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    if color is not None:
        m.visual.face_colors = _hex_rgba(color)
    return m


def threemf_bytes(named_meshes, colors=None):
    import trimesh
    colors = colors or {}
    scene = trimesh.Scene()
    for name, tris in named_meshes.items():
        if len(tris) == 0:
            continue
        scene.add_geometry(_to_trimesh(tris, colors.get(name)),
                           geom_name=name, node_name=name)
    return scene.export(file_type="3mf")
