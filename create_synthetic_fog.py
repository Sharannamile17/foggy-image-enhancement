#!/usr/bin/env python3
"""
create_synthetic_fog.py

Create a foggy version of images using the atmospheric scattering model:
    I(x) = J(x) * t(x) + A * (1 - t(x))

Features:
- CLI with argparse
- Per-image random beta (or fixed)
- Optional per-channel or estimated atmospheric light A
- Metadata CSV with parameters for each generated image
- Optional multiprocessing and progress bar (tqdm)
- Reproducible via --seed
"""
from __future__ import annotations

import argparse
import csv
import os
from functools import partial
from multiprocessing import Pool
from typing import Tuple, Optional

import cv2
import numpy as np
from tqdm import tqdm

def estimate_atmospheric_light(image_rgb: np.ndarray, top_percent: float = 0.001) -> np.ndarray:
    """
    Estimate atmospheric light A from the brightest pixels in the image.
    top_percent: fraction of pixels considered brightest (e.g., 0.001 = 0.1%)
    Returns an array of shape (3,) with values in [0, 255].
    """
    h, w, c = image_rgb.shape
    flat = image_rgb.reshape(-1, 3)
    intensities = flat.mean(axis=1)  # simple intensity measure
    k = max(1, int(len(intensities) * top_percent))
    idx = np.argpartition(-intensities, k - 1)[:k]
    A = flat[idx].max(axis=0)  # take max per channel among brightest pixels
    return A.astype(np.float32)

def create_synthetic_fog_for_image(
    input_path: str,
    output_path: str,
    beta: float,
    A_value: Optional[np.ndarray],
    use_estimated_A: bool,
    depth_mode: str = "vertical_gradient",
) -> Tuple[str, float, Tuple[float, float, float]]:
    """
    Create foggy image for a single input image.
    Returns (output_filename, beta, A_used)
    """
    image_bgr = cv2.imread(input_path)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read image: {input_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    h, w, _ = image_rgb.shape

    # Depth map (simple vertical gradient). More complex modes can be added.
    if depth_mode == "vertical_gradient":
        depth_map = np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1).repeat(w, axis=1)
    elif depth_mode == "inverse_vertical":
        depth_map = np.linspace(1, 0, h, dtype=np.float32).reshape(h, 1).repeat(w, axis=1)
    else:
        # fallback to vertical gradient
        depth_map = np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1).repeat(w, axis=1)

    t = np.exp(-beta * depth_map).astype(np.float32)
    t_3d = np.repeat(t[:, :, np.newaxis], 3, axis=2)

    # Decide atmospheric light A
    if use_estimated_A:
        A = estimate_atmospheric_light(image_rgb)
    elif A_value is not None:
        A = A_value.astype(np.float32)
    else:
        A = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    # If A is scalar, broadcast to 3 channels
    if A.shape == ():
        A = np.repeat(float(A), 3).astype(np.float32)
    elif A.shape == (1,):
        A = np.repeat(float(A), 3).astype(np.float32)

    # Broadcast A to image shape
    A_3d = np.ones_like(image_rgb, dtype=np.float32) * A.reshape(1, 1, 3)

    foggy = image_rgb * t_3d + A_3d * (1.0 - t_3d)
    foggy = np.clip(foggy, 0, 255).round().astype(np.uint8)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    saved = cv2.imwrite(output_path, cv2.cvtColor(foggy, cv2.COLOR_RGB2BGR))
    if not saved:
        raise RuntimeError(f"Failed to write image: {output_path}")

    return (os.path.basename(output_path), float(beta), (float(A[0]), float(A[1]), float(A[2])))

def process_worker(args):
    return create_synthetic_fog_for_image(*args)

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic foggy images from clear images.")
    parser.add_argument("--clear-dir", required=True, help="Directory with clear images (input).")
    parser.add_argument("--foggy-dir", required=True, help="Directory to write foggy images (output).")
    parser.add_argument("--beta-min", type=float, default=0.05, help="Minimum beta value (default 0.05).")
    parser.add_argument("--beta-max", type=float, default=0.15, help="Maximum beta value (default 0.15).")
    parser.add_argument("--A-min", type=float, default=200.0, help="Minimum atmospheric light per channel (default 200).")
    parser.add_argument("--A-max", type=float, default=255.0, help="Maximum atmospheric light per channel (default 255).")
    parser.add_argument("--estimate-A", action="store_true", help="Estimate atmospheric light from image instead of random A.")
    parser.add_argument("--depth-mode", choices=("vertical_gradient", "inverse_vertical"), default="vertical_gradient")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--workers", type=int, default=0, help="If >0, use multiprocessing with that many workers.")
    parser.add_argument("--recursive", action="store_true", help="Recursively search clear-dir for images and preserve subfolders.")
    parser.add_argument("--exts", nargs="+", default=[".jpg", ".jpeg", ".png"], help="Allowed image extensions.")
    parser.add_argument("--metadata-csv", default="metadata.csv", help="CSV filename to write metadata (in foggy-dir).")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Collect image paths
    clear_paths = []
    if args.recursive:
        for root, _, files in os.walk(args.clear_dir):
            for f in files:
                if os.path.splitext(f)[1].lower() in [e.lower() for e in args.exts]:
                    rel_dir = os.path.relpath(root, args.clear_dir)
                    out_dir = os.path.join(args.foggy_dir, rel_dir) if rel_dir != "." else args.foggy_dir
                    in_path = os.path.join(root, f)
                    out_path = os.path.join(out_dir, f)
                    clear_paths.append((in_path, out_path))
    else:
        os.makedirs(args.foggy_dir, exist_ok=True)
        for f in sorted(os.listdir(args.clear_dir)):
            if os.path.splitext(f)[1].lower() in [e.lower() for e in args.exts]:
                in_path = os.path.join(args.clear_dir, f)
                out_path = os.path.join(args.foggy_dir, f)
                clear_paths.append((in_path, out_path))

    if not clear_paths:
        print("No images found in the clear directory.")
        return

    tasks = []
    for in_path, out_path in clear_paths:
        beta = float(rng.uniform(args.beta_min, args.beta_max))
        if args.estimate_A:
            A_val = None
        else:
            # sample a per-channel A uniformly between A-min and A-max
            A_val = rng.uniform(args.A_min, args.A_max, size=(3,)).astype(np.float32)
        tasks.append((in_path, out_path, beta, A_val, args.estimate_A, args.depth_mode))

    results = []
    if args.workers and args.workers > 1:
        with Pool(args.workers) as p:
            for res in tqdm(p.imap_unordered(process_worker, tasks), total=len(tasks)):
                results.append(res)
    else:
        for task in tqdm(tasks):
            results.append(process_worker(task))

    # Write metadata CSV
    csv_path = os.path.join(args.foggy_dir, args.metadata_csv)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "beta", "A_r", "A_g", "A_b"])  
        for fname, beta, A_tuple in results:
            writer.writerow([fname, f"{beta:.6f}", f"{A_tuple[0]:.2f}", f"{A_tuple[1]:.2f}", f"{A_tuple[2]:.2f}"])

    print(f"Generated {len(results)} foggy images -> {args.foggy_dir}")
    print(f"Metadata written to: {csv_path}")

if __name__ == "__main__":
    main()