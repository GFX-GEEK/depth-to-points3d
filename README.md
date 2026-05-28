# depth-to-points3d

Convert per-image depth maps (`.npy`) plus a COLMAP reconstruction into a **dense, colored initial point cloud** for 3D Gaussian Splatting trainers.

The same input produces **both** output formats so it works in either kind of pipeline:

| Output | World axes | Used by |
|---|---|---|
| `sparse/0/points3D.bin` | **Z-up** (COLMAP / OpenCV) | [PostShot](https://www.jawset.com/), other COLMAP-based trainers |
| `transforms.json` + `sparse_pc.ply` | **Y-up** (OpenGL / Nerfstudio convention) | [LichtFeld-Studio](https://github.com/MrNeRF/LichtFeld-Studio), [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) |

Self-contained — only `numpy` and `opencv-python` are needed. No `nerfstudio` / `torch` dependency.

---

## Why this exists

3D Gaussian Splatting trains much faster and more cleanly when seeded with a **dense, accurate** initial point cloud instead of a sparse SfM cloud or random points. With **ARKit LiDAR** captures you already have per-frame metric depth — but feeding it as a 3DGS init is not as simple as "back-project and save", because:

1. **COLMAP and Nerfstudio use different world conventions** (Z-up vs Y-up, OpenCV vs OpenGL cameras, different `transform_matrix` direction). Drop a COLMAP-frame point cloud into a Nerfstudio dataset and you get a 90° rotated, broken scene.
2. **ARKit RGB and LiDAR depth can be flipped relative to each other** depending on whether the capture was portrait or landscape. The same back-projection code works for one orientation and breaks the other.

This tool handles both. It back-projects the depth using the COLMAP poses, auto-detects the correct depth orientation by correlating against the SfM points, colors points from the images, and writes each output in **the convention that target tool expects**.

---

## Install

```bash
pip install numpy opencv-python
```

Python 3.8+.

---

## Quick start — ARKit LiDAR

Input layout (typical capture-app output):

```
<data>/
├─ sparse/0/             # COLMAP: cameras.{bin,txt}, images.{bin,txt}, points3D.{bin,txt}
├─ images/               # RGB frames (.jpg / .png)
├─ depth/                # per-image depth .npy  (mm, z-depth for ARKit LiDAR)
└─ masks/                # (optional) 1-channel masks, 255 = keep
```

Generate **both** outputs (PostShot + LichtFeld):

```bash
python depth_to_points3d.py --data /path/to/dataset --depth-scale 0.001 --colmap-out
```

`--depth-scale 0.001` converts ARKit's millimetres to metres (matching the COLMAP world's metric scale).

| Target | Command |
|---|---|
| PostShot only | `... --depth-scale 0.001 --colmap-out --no-lichtfeld` |
| LichtFeld only | `... --depth-scale 0.001` |
| Both | `... --depth-scale 0.001 --colmap-out` |

Existing files at the output locations are backed up to `*.orig` on first overwrite, so you can revert.

### Monocular depth (unknown scale)

If the depth comes from a monocular network (no known unit), let the tool solve scale and shift per image against the SfM points:

```bash
python depth_to_points3d.py --data /path/to/scene --align
```

Add `--inverse` if the depth is actually disparity (1 / z), and `--euclidean` if it is ray distance instead of perpendicular z.

---

## Coordinate conventions (the part that bites everyone)

| Convention | World | Camera | Pose stored as |
|---|---|---|---|
| COLMAP / PostShot | **Z-up** | OpenCV (x right, y down, z forward) | world → camera (`qvec`, `tvec`) |
| Nerfstudio / LichtFeld | **Y-up** | OpenGL (x right, y up, z back) | camera → world (`transform_matrix`) |

The fixed rotation between them is `(x, y, z) → (x, z, -y)` (Nerfstudio's `applied_transform`). The `transforms.json` cameras additionally have an OpenCV-to-OpenGL axis flip baked in.

This tool back-projects in COLMAP world and:

- writes that cloud **as-is** into `points3D.bin` (Z-up — consistent with `images.bin`, what PostShot expects), and
- writes a **reoriented copy** to `sparse_pc.ply` (Y-up) plus a `transforms.json` whose cameras carry the matching flip.

If you mix these up — for example, drop a Z-up `points3D.bin` into a Y-up Nerfstudio pipeline — the splat will appear rotated 90° and training falls apart. Use the file your trainer expects.

---

## Depth-image orientation auto-detection

ARKit's RGB and LiDAR depth can be vertically (or otherwise) flipped relative to each other, and the flip differs between portrait and landscape captures. If left uncorrected, back-projected points end up upside-down and everything downstream breaks.

The tool tries four orientations (`asis`, `flipud`, `fliplr`, `rot180`), projects the SfM points into each, samples depth at the projected pixels, and picks the orientation with the highest **positive** correlation between depth value and the SfM camera-`z` (a correct metric depth must correlate positively; a negative correlation is a smoking gun that the depth is flipped).

Example log:

```
orient corr: asis=-0.22, flipud=+0.65, fliplr=-0.28, rot180=+0.38  -> flipud
```

Override with `--depth-orient flipud` (or `asis`, `fliplr`, `rot180`) when needed.

---

## CLI reference

| Argument | Default | Description |
|---|---|---|
| `--data` | (required) | Dataset root |
| `--sparse` | `sparse/0` | COLMAP sparse subdirectory |
| `--depth` | `depth` | Depth `.npy` subdirectory |
| `--images` | `images` | RGB images subdirectory |
| `--masks` | `masks` | Optional mask subdirectory (255 = keep) |
| `--depth-scale` | `1.0` | `npy * scale = world units` (ARKit mm → m: `0.001`) |
| `--depth-orient` | `auto` | `auto` / `asis` / `flipud` / `fliplr` / `rot180` |
| `--align` | off | Solve per-image scale + shift against SfM points (monocular depth) |
| `--inverse` | off | Depth is disparity / inverse depth (use with `--align`) |
| `--euclidean` | off | Depth is ray distance, not z |
| `--clip-dist` | `0.0` | Drop points farther than this from the camera centroid (0 = off) |
| `--max-points` | `0` | Random subsample to this many points (0 = keep all) |
| `--ply-name` | `sparse_pc.ply` | Name of the Nerfstudio PLY (matches `ply_file_path`) |
| `--write-depth-path` | off | Add `depth_file_path` to frames (off = matches standard `transforms.json`) |
| `--colmap-out` | off | Also write `<sparse>/points3D.bin` (Z-up, PostShot) |
| `--no-lichtfeld` | off | Skip the Nerfstudio pair (only write `points3D.bin`) |

## How frames are matched

Depth, image, and (optional) mask files are paired by the **trailing integer** in the filename, e.g.

```
planar_000001.jpg   ↔   000001.npy   ↔   anything_000001.jpg
```

So your naming scheme can vary as long as the trailing number lines up.

## Supported camera models

The `transforms.json` writer handles `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, and `OPENCV` (all mapped to Nerfstudio's `OPENCV`). Fisheye and other models raise an error — extend `parse_camera_params` if you need them.

---

## Detailed spec (Japanese)

Full reference covering the pipeline step by step, the coordinate math, every CLI option, and troubleshooting: [`depth_to_points3d.md`](depth_to_points3d.md).

---

## Acknowledgments

- The embedded COLMAP model readers (`read_cameras_*`, `read_images_*`, `read_points3D_*`, `qvec2rotmat`) are adapted from [COLMAP](https://github.com/colmap/colmap)'s `scripts/python/read_write_model.py` (BSD-3-Clause, © ETH Zurich and UNC Chapel Hill).
- The `transforms.json` convention (OpenCV → OpenGL camera flip, Z-up → Y-up world reorient, `applied_transform`, `ply_file_path`) matches the one [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio)'s `colmap_to_json` produces (Apache-2.0).

## License

[MIT](LICENSE)
