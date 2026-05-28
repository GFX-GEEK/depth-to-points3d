"""Self-contained: build a LichtFeld-Studio dataset (transforms.json + dense PLY) from a
COLMAP reconstruction + per-image depth .npy. No nerfstudio / torch required.

It back-projects each depth map into 3D, colors it from the images, reorients to the
Nerfstudio/LichtFeld Y-up world (the same convention nerfstudio's colmap_to_json uses),
and writes:
  <data>/transforms.json      (cameras, OpenGL c2w, applied_transform, ply_file_path)
  <data>/sparse_pc.ply        (dense colored init cloud, Y-up)
Existing files are backed up to *.orig.

Dependencies: numpy, opencv-python.  (COLMAP readers are embedded from the BSD-licensed
COLMAP read_write_model.py.)

ARKit LiDAR example (depth .npy in millimetres, z-depth):
    python depth_to_points3d.py --data C:/path/to/3dgs --depth-scale 0.001

Mono-depth (unknown scale) example: add --align  (solves scale/shift vs SfM points).
"""
import argparse
import collections
import json
import math
import re
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
#  Embedded COLMAP model reader (from COLMAP scripts/python/read_write_model.py, BSD)
# --------------------------------------------------------------------------- #
CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = collections.namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])

CAMERA_MODELS = {
    CameraModel(0, "SIMPLE_PINHOLE", 3), CameraModel(1, "PINHOLE", 4),
    CameraModel(2, "SIMPLE_RADIAL", 4), CameraModel(3, "RADIAL", 5),
    CameraModel(4, "OPENCV", 8), CameraModel(5, "OPENCV_FISHEYE", 8),
    CameraModel(6, "FULL_OPENCV", 12), CameraModel(7, "FOV", 5),
    CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4), CameraModel(9, "RADIAL_FISHEYE", 5),
    CameraModel(10, "THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_IDS = {c.model_id: c for c in CAMERA_MODELS}


def _rb(fid, n, fmt, endian="<"):
    return struct.unpack(endian + fmt, fid.read(n))


def read_cameras_text(path):
    cams = {}
    with open(path) as fid:
        for line in fid:
            line = line.strip()
            if line and line[0] != "#":
                e = line.split()
                cams[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]),
                                         np.array(list(map(float, e[4:]))))
    return cams


def read_cameras_binary(path):
    cams = {}
    with open(path, "rb") as fid:
        for _ in range(_rb(fid, 8, "Q")[0]):
            cid, mid, w, h = _rb(fid, 24, "iiQQ")
            np_ = CAMERA_MODEL_IDS[mid].num_params
            params = _rb(fid, 8 * np_, "d" * np_)
            cams[cid] = Camera(cid, CAMERA_MODEL_IDS[mid].model_name, w, h, np.array(params))
    return cams


def read_images_text(path):
    imgs = {}
    with open(path) as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if line and line[0] != "#":
                e = line.split()
                iid = int(e[0])
                qvec = np.array(list(map(float, e[1:5])))
                tvec = np.array(list(map(float, e[5:8])))
                cid = int(e[8]); name = e[9]
                e2 = fid.readline().split()
                xys = np.column_stack([list(map(float, e2[0::3])), list(map(float, e2[1::3]))]) if e2 else np.zeros((0, 2))
                p3d = np.array(list(map(int, e2[2::3]))) if e2 else np.zeros(0, int)
                imgs[iid] = Image(iid, qvec, tvec, cid, name, xys, p3d)
    return imgs


def read_images_binary(path):
    imgs = {}
    with open(path, "rb") as fid:
        for _ in range(_rb(fid, 8, "Q")[0]):
            p = _rb(fid, 64, "idddddddi")
            iid = p[0]; qvec = np.array(p[1:5]); tvec = np.array(p[5:8]); cid = p[8]
            name = ""
            c = _rb(fid, 1, "c")[0]
            while c != b"\x00":
                name += c.decode("utf-8"); c = _rb(fid, 1, "c")[0]
            n2 = _rb(fid, 8, "Q")[0]
            xyid = _rb(fid, 24 * n2, "ddq" * n2) if n2 else ()
            xys = np.column_stack([xyid[0::3], xyid[1::3]]) if n2 else np.zeros((0, 2))
            p3d = np.array(list(map(int, xyid[2::3]))) if n2 else np.zeros(0, int)
            imgs[iid] = Image(iid, qvec, tvec, cid, name, xys, p3d)
    return imgs


def read_points3D_text(path):
    pts = {}
    with open(path) as fid:
        for line in fid:
            line = line.strip()
            if line and line[0] != "#":
                e = line.split()
                pts[int(e[0])] = Point3D(int(e[0]), np.array(list(map(float, e[1:4]))),
                                         np.array(list(map(int, e[4:7]))), float(e[7]),
                                         np.array(list(map(int, e[8::2]))), np.array(list(map(int, e[9::2]))))
    return pts


def read_points3D_binary(path):
    pts = {}
    with open(path, "rb") as fid:
        for _ in range(_rb(fid, 8, "Q")[0]):
            p = _rb(fid, 43, "QdddBBBd")
            pid = p[0]; xyz = np.array(p[1:4]); rgb = np.array(p[4:7]); err = p[7]
            tl = _rb(fid, 8, "Q")[0]
            tr = _rb(fid, 8 * tl, "ii" * tl) if tl else ()
            pts[pid] = Point3D(pid, xyz, rgb, err, np.array(tr[0::2]), np.array(tr[1::2]))
    return pts


def qvec2rotmat(q):
    return np.array([
        [1 - 2*q[2]**2 - 2*q[3]**2, 2*q[1]*q[2] - 2*q[0]*q[3], 2*q[3]*q[1] + 2*q[0]*q[2]],
        [2*q[1]*q[2] + 2*q[0]*q[3], 1 - 2*q[1]**2 - 2*q[3]**2, 2*q[2]*q[3] - 2*q[0]*q[1]],
        [2*q[3]*q[1] - 2*q[0]*q[2], 2*q[2]*q[3] + 2*q[0]*q[1], 1 - 2*q[1]**2 - 2*q[2]**2]])


def read_colmap(sparse: Path):
    if (sparse / "cameras.bin").exists():
        return read_cameras_binary(sparse / "cameras.bin"), read_images_binary(sparse / "images.bin")
    return read_cameras_text(sparse / "cameras.txt"), read_images_text(sparse / "images.txt")


def parse_camera_params(cam):
    """Port of nerfstudio.process_data.colmap_utils.parse_colmap_camera_params (pinhole/radial -> OPENCV)."""
    p = cam.params
    out = {"w": int(cam.width), "h": int(cam.height),
           "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "camera_model": "OPENCV"}
    m = cam.model
    if m == "SIMPLE_PINHOLE":
        out.update(fl_x=float(p[0]), fl_y=float(p[0]), cx=float(p[1]), cy=float(p[2]))
    elif m == "PINHOLE":
        out.update(fl_x=float(p[0]), fl_y=float(p[1]), cx=float(p[2]), cy=float(p[3]))
    elif m == "SIMPLE_RADIAL":
        out.update(fl_x=float(p[0]), fl_y=float(p[0]), cx=float(p[1]), cy=float(p[2]), k1=float(p[3]))
    elif m == "RADIAL":
        out.update(fl_x=float(p[0]), fl_y=float(p[0]), cx=float(p[1]), cy=float(p[2]), k1=float(p[3]), k2=float(p[4]))
    elif m == "OPENCV":
        out.update(fl_x=float(p[0]), fl_y=float(p[1]), cx=float(p[2]), cy=float(p[3]),
                   k1=float(p[4]), k2=float(p[5]), p1=float(p[6]), p2=float(p[7]))
    else:
        raise ValueError(f"unsupported camera model for transforms.json: {m}")
    return out


def intrinsics(cam):
    p = cam.params
    if cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


# Nerfstudio/LichtFeld world reorient (COLMAP Z-up -> Y-up): (x,y,z) -> (x, z, -y)
APPLIED_R = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
APPLIED_TRANSFORM = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]]


def _num(stem):
    m = re.findall(r"\d+", stem)
    return int(m[-1]) if m else None


def _index_by_num(folder: Path, exts):
    out = {}
    if folder.exists():
        for e in exts:
            for f in folder.glob(f"*{e}"):
                n = _num(f.stem)
                if n is not None and n not in out:
                    out[n] = f
    return out


def _fit(x, y):
    A = np.stack([x, np.ones_like(x)], 1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


# Depth-vs-image orientation fixes (ARKit RGB/LiDAR can differ by a flip depending on device orientation)
ORIENTS = {
    "asis": lambda a: a,
    "flipud": lambda a: a[::-1, :],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def read_sfm_points(sparse: Path):
    """Read SfM points3D as (N,3); prefer *.orig so a previously-overwritten points3D isn't used."""
    for name, fn in [("points3D.bin.orig", read_points3D_binary), ("points3D.txt.orig", read_points3D_text),
                     ("points3D.bin", read_points3D_binary), ("points3D.txt", read_points3D_text)]:
        if (sparse / name).exists():
            return np.array([p.xyz for p in fn(sparse / name).values()], dtype=np.float64)
    return None


def _orient_corr(depth, cam, R, t, sfm_xyz):
    """corr(depth at projected SfM pixel, SfM camera-z). Correct orientation => high POSITIVE corr."""
    dH, dW = depth.shape
    fx, fy, cx, cy = intrinsics(cam)
    sx, sy = dW / cam.width, dH / cam.height
    Pc = sfm_xyz @ R.T + t
    z = Pc[:, 2]; fr = z > 1e-6; zs = np.where(fr, z, 1.0)
    du = np.round(fx * sx * Pc[:, 0] / zs + cx * sx).astype(int)
    dv = np.round(fy * sy * Pc[:, 1] / zs + cy * sy).astype(int)
    ib = fr & (du >= 0) & (du < dW) & (dv >= 0) & (dv < dH)
    nd = depth[dv[ib], du[ib]]; zz = z[ib]
    ok = np.isfinite(nd) & (nd > 0)
    nd, zz = nd[ok], zz[ok]
    if nd.size < 30:
        return None
    return float(np.corrcoef(nd, zz)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sparse", default="sparse/0")
    ap.add_argument("--depth", default="depth")
    ap.add_argument("--images", default="images")
    ap.add_argument("--masks", default="masks")
    ap.add_argument("--depth-scale", type=float, default=1.0, help="npy*scale -> world units (ARKit LiDAR mm->m: 0.001)")
    ap.add_argument("--depth-orient", choices=["auto", "asis", "flipud", "fliplr", "rot180"], default="auto",
                    help="fix depth-vs-image flip (auto = pick by correlation with SfM points)")
    ap.add_argument("--align", action="store_true", help="solve per-image scale/shift vs SfM points (for mono depth)")
    ap.add_argument("--inverse", action="store_true", help="depth is disparity/inverse-depth (only with --align)")
    ap.add_argument("--euclidean", action="store_true", help="depth is euclidean ray distance, not z")
    ap.add_argument("--clip-dist", type=float, default=0.0, help="drop points > this distance from camera centroid (0=off)")
    ap.add_argument("--max-points", type=int, default=0, help="0=all")
    ap.add_argument("--ply-name", default="sparse_pc.ply")
    ap.add_argument("--write-depth-path", action="store_true",
                    help="add depth_file_path to frames (off by default; matches standard transforms.json)")
    ap.add_argument("--colmap-out", action="store_true",
                    help="also write <sparse>/points3D.bin in COLMAP Z-up world (for PostShot)")
    ap.add_argument("--no-lichtfeld", action="store_true",
                    help="skip transforms.json + sparse_pc.ply (only write points3D.bin)")
    args = ap.parse_args()

    data = Path(args.data)
    sparse = data / args.sparse
    cams, imgs = read_colmap(sparse)
    print(f"COLMAP: {len(cams)} cam(s), {len(imgs)} images")

    depth_by_num = _index_by_num(data / args.depth, [".npy"])
    img_by_num = _index_by_num(data / args.images, [".jpg", ".jpeg", ".png"])
    mask_by_num = _index_by_num(data / args.masks, [".jpg", ".jpeg", ".png"])
    print(f"depth: {len(depth_by_num)}, images: {len(img_by_num)}, masks: {len(mask_by_num)}")

    # SfM points (prefer *.orig) — for orientation auto-detect and optional --align scaling
    sfm_xyz = read_sfm_points(sparse)

    # detect depth/image orientation (ARKit RGB vs LiDAR flip differs by device orientation)
    orient = args.depth_orient
    if orient == "auto":
        orient = "asis"
        if sfm_xyz is not None:
            sample = [im for im in imgs.values() if _num(Path(im.name).stem) in depth_by_num]
            sample = sample[:: max(1, len(sample) // 12)][:12]
            scores = {k: [] for k in ORIENTS}
            for im in sample:
                dep = np.load(depth_by_num[_num(Path(im.name).stem)]).astype(np.float64)
                if dep.ndim == 3:
                    dep = dep[..., 0]
                R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, dtype=np.float64)
                for k, fn in ORIENTS.items():
                    c = _orient_corr(fn(dep), cams[im.camera_id], R, t, sfm_xyz)
                    if c is not None:
                        scores[k].append(c)
            means = {k: float(np.mean(v)) for k, v in scores.items() if v}
            if means:
                orient = max(means, key=means.get)
                print("orient corr: " + ", ".join(f"{k}={means[k]:+.2f}" for k in means) + f"  -> {orient}")
                if means[orient] < 0.25:
                    print(f"  WARNING: best corr {means[orient]:.2f} is low; verify or set --depth-orient manually.")
    print(f"depth orientation: {orient}")

    all_xyz, all_rgb, cam_centers = [], [], []
    for im in imgs.values():
        num = _num(Path(im.name).stem)
        if num is None or num not in depth_by_num or num not in img_by_num:
            continue
        depth = np.load(depth_by_num[num]).astype(np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = ORIENTS[orient](depth)
        dH, dW = depth.shape
        cam = cams[im.camera_id]
        fx, fy, cx, cy = intrinsics(cam)
        sx, sy = dW / cam.width, dH / cam.height
        fxd, fyd, cxd, cyd = fx * sx, fy * sy, cx * sx, cy * sy
        R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, dtype=np.float64)
        cam_centers.append(-R.T @ t)

        s, b, inv = args.depth_scale, 0.0, args.inverse
        if args.align and sfm_xyz is not None:
            Pc = sfm_xyz @ R.T + t
            z = Pc[:, 2]; fr = z > 1e-6; zs = np.where(fr, z, 1.0)
            du = np.round(fxd * Pc[:, 0] / zs + cxd).astype(int)
            dv = np.round(fyd * Pc[:, 1] / zs + cyd).astype(int)
            ib = fr & (du >= 0) & (du < dW) & (dv >= 0) & (dv < dH)
            nd = depth[dv[ib], du[ib]]; zz = z[ib]
            ok = np.isfinite(nd) & (nd > 0)
            nd, zz = nd[ok], zz[ok]
            if nd.size >= 10:
                s, b = _fit(nd, 1.0 / zz) if inv else _fit(nd, zz)

        dv, du = np.meshgrid(np.arange(dH), np.arange(dW), indexing="ij")
        dv = dv.ravel(); du = du.ravel()
        lin = s * depth.ravel() + b
        d = 1.0 / np.where(np.abs(lin) > 1e-9, lin, np.nan) if inv else lin
        valid = np.isfinite(d) & (d > 0)
        mp = mask_by_num.get(num)
        if mp is not None:
            mk = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (dW, dH), interpolation=cv2.INTER_NEAREST).ravel()
            valid &= mk > 127
        x = (du - cxd) / fxd; y = (dv - cyd) / fyd
        dd = d / np.sqrt(1 + x * x + y * y) if args.euclidean else d
        Pc = np.stack([x * dd, y * dd, dd], 1)
        Pw = (Pc - t) @ R                       # COLMAP world (Z-up)
        img = cv2.resize(cv2.imread(str(img_by_num[num])), (dW, dH), interpolation=cv2.INTER_AREA)
        rgb = img[..., ::-1].reshape(-1, 3)
        all_xyz.append(Pw[valid]); all_rgb.append(rgb[valid])

    if not all_xyz:
        print("ERROR: no frames matched depth/images.")
        return
    xyz = np.concatenate(all_xyz, 0)
    rgb = np.concatenate(all_rgb, 0).astype(np.uint8)
    print(f"back-projected {xyz.shape[0]} points (align={'on' if args.align else 'off'}, scale={args.depth_scale})")

    if args.clip_dist > 0:
        cen = np.mean(cam_centers, 0)
        keep = np.linalg.norm(xyz - cen, axis=1) <= args.clip_dist
        print(f"clip {args.clip_dist} from cam centroid: keep {int(keep.sum())}/{keep.size}")
        xyz, rgb = xyz[keep], rgb[keep]
    if args.max_points and xyz.shape[0] > args.max_points:
        sel = np.random.default_rng(0).choice(xyz.shape[0], args.max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
        print(f"subsampled to {xyz.shape[0]}")

    # ---- (PostShot) write COLMAP points3D.bin in the COLMAP/Z-up world ----
    if args.colmap_out:
        pb = sparse / "points3D.bin"
        if pb.exists() and not Path(str(pb) + ".orig").exists():
            shutil.copy2(pb, str(pb) + ".orig")
            print(f"backed up {pb.name} -> .orig")
        write_points3D_bin(pb, xyz, rgb)
        print(f"wrote {pb} ({xyz.shape[0]} pts, COLMAP Z-up) for PostShot")

    if args.no_lichtfeld:
        print("done.")
        return

    # reorient to Nerfstudio/LichtFeld Y-up world (same as transforms.json cameras)
    xyz = xyz @ APPLIED_R.T

    # ---- write transforms.json (nerfstudio colmap_to_json convention) ----
    if len({c.model for c in cams.values()}) == 1 and len(cams) == 1:
        out = parse_camera_params(next(iter(cams.values())))
    else:
        out = {}  # per-frame camera params below
    frames = []
    bottom = np.array([[0, 0, 0, 1.0]])
    for im in imgs.values():
        num = _num(Path(im.name).stem)
        R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, dtype=np.float64).reshape(3, 1)
        w2c = np.concatenate([np.concatenate([R, t], 1), bottom], 0)
        c2w = np.linalg.inv(w2c)
        c2w[0:3, 1:3] *= -1                       # OpenCV cam -> OpenGL cam
        c2w = c2w[np.array([0, 2, 1, 3]), :]      # world Z-up -> Y-up
        c2w[2, :] *= -1
        fr = {"file_path": f"images/{im.name}", "transform_matrix": c2w.tolist(), "colmap_im_id": im.id}
        if args.write_depth_path and num is not None and num in depth_by_num:
            fr["depth_file_path"] = f"{args.depth}/{depth_by_num[num].name}"
        if not out:
            fr.update(parse_camera_params(cams[im.camera_id]))
        frames.append(fr)
    out["frames"] = frames
    out["applied_transform"] = APPLIED_TRANSFORM
    out["ply_file_path"] = args.ply_name

    tj_path = data / "transforms.json"
    if tj_path.exists() and not (data / "transforms.json.orig").exists():
        shutil.copy2(tj_path, data / "transforms.json.orig"); print("backed up transforms.json -> .orig")
    tj_path.write_text(json.dumps(out, indent=4), encoding="utf-8")
    print(f"wrote {tj_path} ({len(frames)} frames, camera_model {out.get('camera_model', 'per-frame')})")

    # ---- write dense PLY (ply_file_path) ----
    ply_path = data / args.ply_name
    if ply_path.exists() and not Path(str(ply_path) + ".orig").exists():
        shutil.copy2(ply_path, str(ply_path) + ".orig"); print(f"backed up {ply_path.name} -> .orig")
    write_ply(ply_path, xyz, rgb)
    print(f"wrote {ply_path} ({xyz.shape[0]} pts) extent {np.round(xyz.min(0), 2)}..{np.round(xyz.max(0), 2)}")
    print("done.")


def write_points3D_bin(path: Path, xyz, rgb):
    """COLMAP points3D.bin (id, xyz, rgb, error, empty track) — for COLMAP-reading tools (PostShot)."""
    n = xyz.shape[0]
    dt = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3),
                   ("err", "<f8"), ("tl", "<u8")], align=False)
    arr = np.zeros(n, dtype=dt)
    arr["id"] = np.arange(1, n + 1, dtype=np.uint64)
    arr["xyz"] = xyz.astype(np.float64)
    arr["rgb"] = rgb
    arr["err"] = 0.0  # match capture-app points3D.bin (error 0, empty track)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(arr.tobytes())


def write_ply(path: Path, xyz, rgb):
    n = xyz.shape[0]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")], align=False)
    arr = np.zeros(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())


if __name__ == "__main__":
    main()
