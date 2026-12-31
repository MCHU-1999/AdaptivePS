#!/usr/bin/env python3
"""
Prepare sparse-view BlendedMVS subsets in COLMAP-compatible format for AdaptivePS.

For each scene in SRC_ROOT and each count in COUNTS:
  - Uniformly interval-samples RGB images from blended_images/ (ignoring *_masked.*)
  - Copies sampled images into <DST_BASE>/<scene_id>-sparse<N>/images/
  - Parses MVSNet cams/<stem>_cam.txt (4x4 w2c extrinsics + 3x3 K intrinsics)
  - Writes COLMAP text model into <DST_BASE>/<scene_id>-sparse<N>/sparse_gt/0/:
      cameras.txt, images.txt, points3D.txt

The resulting folders are self-contained and work directly with the unmodified
SAM3/inference.py -> DA3/inference_colmap.py -> run_APS.py pipeline.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# ── Default Config ────────────────────────────────────────────────────────────
SRC_ROOT = Path("/home/MCHu/Documents/APS_data/BlendedMVS")
DST_BASE = Path("/home/MCHu/Documents/APS_data/BlendedMVS_sparse")
COUNTS = [25, 50]
SCENES: Optional[List[str]] = None    # None = all valid scene folders in SRC_ROOT
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
# ──────────────────────────────────────────────────────────────────────────────


# ── Helpers ───────────────────────────────────────────────────────────────────

def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix to a COLMAP quaternion (qw, qx, qy, qz).
    Matches planarsplat/data_process/colmap_io.py::rotmat2qvec.
    """
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0.0, 0.0, 0.0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0.0, 0.0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0.0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ], dtype=np.float64) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1.0
    return qvec


def discover_scenes(src_root: Path, scene_ids: Optional[List[str]] = None) -> List[Path]:
    """Find BlendedMVS scene directories containing blended_images/ and cams/."""
    if scene_ids is not None:
        scenes = []
        for sid in scene_ids:
            sdir = src_root / sid
            if not (sdir / "blended_images").is_dir() or not (sdir / "cams").is_dir():
                raise FileNotFoundError(
                    f"Scene '{sid}' missing blended_images/ or cams/ under {src_root}"
                )
            scenes.append(sdir)
        return scenes

    scenes = sorted(
        d for d in src_root.iterdir()
        if d.is_dir() and (d / "blended_images").is_dir() and (d / "cams").is_dir()
    )
    if not scenes:
        raise FileNotFoundError(f"No valid BlendedMVS scene directories found in {src_root}")
    return scenes


def list_blendedmvs_images(images_dir: Path) -> List[Path]:
    """
    List non-masked RGB images in blended_images/, sorted numerically by int(stem).
    Excludes *_masked.* files.
    """
    imgs = [
        p for p in images_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in IMAGE_EXTS
        and not p.stem.endswith("_masked")
    ]
    imgs.sort(key=lambda p: int(p.stem))
    return imgs


def uniform_sample_indices(total: int, count: int) -> List[int]:
    """Uniform interval sampling over [0, total), matching prepare_sparse_barn.py."""
    if count >= total:
        return list(range(total))
    step = total / count
    return sorted({min(int(round(k * step)), total - 1) for k in range(count)})


def read_blendedmvs_cam(cam_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a BlendedMVS / MVSNet *_cam.txt file.
    Returns (w2c: (4, 4) float64, K: (3, 3) float64) in OpenCV / COLMAP convention.
    """
    lines = [line.strip() for line in cam_path.read_text().splitlines()]
    extrinsic = None
    intrinsic = None

    i = 0
    while i < len(lines):
        token = lines[i].lower()
        if token == "extrinsic":
            rows = []
            j = i + 1
            while j < len(lines) and len(rows) < 4:
                if lines[j]:
                    rows.append([float(x) for x in lines[j].split()])
                j += 1
            if len(rows) != 4:
                raise ValueError(f"Malformed extrinsic block in {cam_path}")
            extrinsic = np.array(rows, dtype=np.float64)
            i = j
        elif token == "intrinsic":
            rows = []
            j = i + 1
            while j < len(lines) and len(rows) < 3:
                if lines[j]:
                    rows.append([float(x) for x in lines[j].split()])
                j += 1
            if len(rows) != 3:
                raise ValueError(f"Malformed intrinsic block in {cam_path}")
            intrinsic = np.array(rows, dtype=np.float64)
            i = j
        else:
            i += 1

    if extrinsic is None or intrinsic is None:
        raise ValueError(f"Missing extrinsic or intrinsic section in {cam_path}")

    return extrinsic, intrinsic


def write_cameras_txt(path: Path, width: int, height: int, K: np.ndarray) -> None:
    """Write COLMAP cameras.txt with a single shared PINHOLE camera (CAMERA_ID = 1)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    with path.open("w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {width} {height} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}\n")


def write_images_txt(path: Path, extrinsics: np.ndarray, image_names: List[str]) -> None:
    """Write COLMAP images.txt (w2c qvec/tvec + empty POINTS2D line per image)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(image_names)}\n")
        for idx, (w2c, name) in enumerate(zip(extrinsics, image_names), start=1):
            qvec = rotmat2qvec(w2c[:3, :3])
            tvec = w2c[:3, 3]
            f.write(
                f"{idx} "
                f"{qvec[0]:.12g} {qvec[1]:.12g} {qvec[2]:.12g} {qvec[3]:.12g} "
                f"{tvec[0]:.12g} {tvec[1]:.12g} {tvec[2]:.12g} "
                f"1 {name}\n\n"
            )


def write_empty_points3d_txt(path: Path) -> None:
    """Write an empty COLMAP points3D.txt header for tool compatibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("# Number of points: 0\n")


def prepare_scene(
    scene_dir: Path,
    dst_base: Path,
    counts: List[int],
) -> List[Path]:
    scene_id = scene_dir.name
    images_dir = scene_dir / "blended_images"
    cams_dir = scene_dir / "cams"

    all_images = list_blendedmvs_images(images_dir)
    total = len(all_images)
    if total == 0:
        raise ValueError(f"No RGB images found in {images_dir}")

    created: List[Path] = []
    for count in counts:
        indices = uniform_sample_indices(total, count)
        sampled_images = [all_images[i] for i in indices]
        n = len(sampled_images)

        dst = dst_base / f"{scene_id}-sparse{n}"
        img_dst = dst / "images"
        sparse_dst = dst / "sparse_gt" / "0"

        print(f"\n{'─' * 60}")
        print(f"  {scene_id}-sparse{n}: {n}/{total} images -> {dst}")

        # 1. Copy sampled images (clean destination images/ first to avoid stale frames)
        if img_dst.exists():
            shutil.rmtree(img_dst)
        img_dst.mkdir(parents=True, exist_ok=True)

        width, height = None, None
        extrinsics_list = []
        intrinsics_list = []
        image_names = []

        for img_path in sampled_images:
            cam_path = cams_dir / f"{img_path.stem}_cam.txt"
            if not cam_path.exists():
                raise FileNotFoundError(f"Missing camera file: {cam_path}")

            with Image.open(img_path) as im:
                cur_w, cur_h = im.size
            if width is None:
                width, height = cur_w, cur_h
            elif (cur_w, cur_h) != (width, height):
                raise ValueError(
                    f"Mixed image resolutions in {scene_id}: "
                    f"expected {width}x{height}, got {cur_w}x{cur_h} ({img_path.name})"
                )

            w2c, K = read_blendedmvs_cam(cam_path)
            extrinsics_list.append(w2c)
            intrinsics_list.append(K)
            image_names.append(img_path.name)

            shutil.copy2(img_path, img_dst / img_path.name)

        extrinsics = np.stack(extrinsics_list, axis=0)
        K0 = intrinsics_list[0]
        if any(not np.allclose(K, K0, atol=1e-3) for K in intrinsics_list[1:]):
            print(f"  [WARN] {scene_id} has varying intrinsics across frames; "
                  f"DA3/inference_colmap.py uses the shared camera K[0].")

        # 2. Write COLMAP sparse_gt/0/{cameras,images,points3D}.txt
        write_cameras_txt(sparse_dst / "cameras.txt", width, height, K0)
        write_images_txt(sparse_dst / "images.txt", extrinsics, image_names)
        write_empty_points3d_txt(sparse_dst / "points3D.txt")

        # 3. Save metadata for reproducibility
        meta = {
            "scene_id": scene_id,
            "src_dir": str(scene_dir.resolve()),
            "num_total_views": total,
            "num_sampled_views": n,
            "sampled_frames": image_names,
            "width": width,
            "height": height,
        }
        (dst / "blendedmvs_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        print(f"  Copied {n} images ({width}x{height})")
        print(f"  Wrote sparse_gt/0/{{cameras,images,points3D}}.txt + blendedmvs_meta.json")
        created.append(dst)

    return created


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare sparse-view BlendedMVS subsets in COLMAP sparse_gt/0 format."
    )
    parser.add_argument(
        "--src_root", type=Path, default=SRC_ROOT,
        help=f"Root BlendedMVS dataset directory (default: {SRC_ROOT})",
    )
    parser.add_argument(
        "--dst_base", type=Path, default=DST_BASE,
        help=f"Output root directory for sparse subsets (default: {DST_BASE})",
    )
    parser.add_argument(
        "--counts", type=int, nargs="+", default=COUNTS,
        help=f"Sparse view counts to generate (default: {COUNTS})",
    )
    parser.add_argument(
        "--scenes", type=str, nargs="+", default=SCENES,
        help="Optional list of specific scene IDs to process (default: all scenes in src_root)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    scenes = discover_scenes(args.src_root, args.scenes)
    print(f"Found {len(scenes)} BlendedMVS scene(s) in {args.src_root}")
    print(f"Output base:   {args.dst_base}")
    print(f"View counts:   {args.counts}")

    all_created: List[Path] = []
    for scene_dir in scenes:
        all_created.extend(
            prepare_scene(
                scene_dir=scene_dir,
                dst_base=args.dst_base,
                counts=args.counts,
            )
        )

    print(f"\n{'=' * 60}")
    print(f"Done. Prepared {len(all_created)} sparse subset(s) under {args.dst_base}")


if __name__ == "__main__":
    main()
