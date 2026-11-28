"""Metric depth from a photo with the exported ONNX models (onnxruntime only, no PyTorch).

    uv run python infer.py photo.jpg                 # -> out/photo-depth.png, out/photo-depth.npz
    uv run python infer.py photo.jpg -m l            # models/depthpro2-l.onnx
    uv run python infer.py *.jpg -o results/ --f-px 1500
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import click
import matplotlib
import numpy as np
import onnxruntime as ort
from PIL import Image

# FOVEstimator constants (depth_pro_2/network/fov.py).
FOV_MAX_SHORT_SIDE = 512
FOV_MAX_ASPECT = 1.7778


def create_session(path: Path, cpu: bool = False) -> ort.InferenceSession:
    providers = ["CPUExecutionProvider"] if cpu else ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
    return ort.InferenceSession(str(path), providers=providers)


def to_input(rgb: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (1, 3, H, W) in [0, 1]."""
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def predict_inverse_depth(depth_sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """(1, 3, H, W) -> focal-normalized inverse depth (H, W)."""
    return depth_sess.run(None, {"image": x})[0][0]


def estimate_focal_px(fov_sess: ort.InferenceSession, x: np.ndarray) -> float:
    """Focal length in pixels of ``x`` (1, 3, H, W), as ``FOVEstimator.focal_length_px``."""
    height, width = x.shape[-2:]

    # Resize so the short side is a multiple of 32 up to 512, both sides multiples of 32.
    short = max(32, min(FOV_MAX_SHORT_SIDE, min(height, width) // 32 * 32))
    scale = short / min(height, width)
    full_h = max(32, round(height * scale / 32) * 32)
    full_w = max(32, round(width * scale / 32) * 32)
    y = np.stack([np.asarray(Image.fromarray(c).resize((full_w, full_h), Image.Resampling.BILINEAR))
                  for c in x[0]])

    # Centre-crop frames wider than 16:9.
    lo, hi = min(full_h, full_w), max(full_h, full_w)
    if hi > FOV_MAX_ASPECT * lo:
        keep = max(32, int(FOV_MAX_ASPECT * lo) // 32 * 32)
        off = (hi - keep) // 2
        y = y[..., off:off + keep] if full_w > full_h else y[..., off:off + keep, :]

    hfov, vfov = fov_sess.run(None, {"image": np.ascontiguousarray(y[None])})[0][0]

    crop_h, crop_w = y.shape[-2:]
    if (crop_h, crop_w) != (full_h, full_w):  # angles of the crop -> angles of the full frame
        fx = (crop_w * width / full_w / 2) / math.tan(math.radians(hfov) / 2)
        fy = (crop_h * height / full_h / 2) / math.tan(math.radians(vfov) / 2)
        hfov = math.degrees(2 * math.atan((width / 2) / fx))
        vfov = math.degrees(2 * math.atan((height / 2) / fy))
    if width < height:
        return 0.5 * width / math.tan(math.radians(hfov) / 2)
    return 0.5 * height / math.tan(math.radians(vfov) / 2)


def colorize(depth: np.ndarray) -> np.ndarray:
    """Depth [m] -> turbo RGB uint8, inverse depth scaled to the 5-95% range."""
    finite = depth[np.isfinite(depth)]
    near, far = np.percentile(finite, [5, 95]) if finite.size else (0.1, 100.0)
    inv = 1.0 / np.clip(depth, near, far)
    norm = (inv - 1 / far) / (1 / near - 1 / far)
    return (matplotlib.colormaps["turbo"](norm)[..., :3] * 255).astype(np.uint8)


@click.command()
@click.argument("images", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", type=click.Path(file_okay=False, path_type=Path),
              default=Path("out"), show_default=True)
@click.option("-m", "--model", "size", type=click.Choice(["s", "b", "l", "h"]), default="s",
              show_default=True, help="Uses models/depthpro2-<size>.onnx.")
@click.option("--depth-model", type=click.Path(exists=True, path_type=Path),
              help="Path to a depth model (overrides -m).")
@click.option("--fov-model", type=click.Path(exists=True, path_type=Path),
              default=Path("models/depthpro2-fov.onnx"), show_default=True)
@click.option("--f-px", type=float, help="Known focal length in pixels (skips the FoV model).")
@click.option("--cpu", is_flag=True, help="Run on CPU even if CUDA is available.")
def main(images: tuple[Path, ...], output: Path, size: str, depth_model: Path | None,
         fov_model: Path, f_px: float | None, cpu: bool):
    depth_model = depth_model or Path(f"models/depthpro2-{size}.onnx")
    if not depth_model.exists():
        raise click.UsageError(f"{depth_model} not found; run: uv run python export.py -m {size}")
    if hasattr(ort, "preload_dlls") and not cpu:
        ort.preload_dlls()  # CUDA/cuDNN from the nvidia-* wheels, without torch
    depth_sess = create_session(depth_model, cpu)
    fov_sess = None if f_px is not None else create_session(fov_model, cpu)
    output.mkdir(parents=True, exist_ok=True)

    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        height, width = rgb.shape[:2]
        x = to_input(rgb)

        start = time.perf_counter()
        inverse_depth = predict_inverse_depth(depth_sess, x)
        focal = f_px if f_px is not None else estimate_focal_px(fov_sess, x)
        elapsed = time.perf_counter() - start

        with np.errstate(divide="ignore"):
            depth = (focal / (width * inverse_depth)).astype(np.float32)  # [m], inf = sky

        np.savez(output / f"{path.stem}-depth.npz", depth=depth, focallength_px=focal)
        Image.fromarray(colorize(depth)).save(output / f"{path.stem}-depth.png")

        finite = depth[np.isfinite(depth)]
        near, far = np.percentile(finite, [5, 95]) if finite.size else (np.nan, np.nan)
        click.echo(f"{path.name}: {width}x{height}, focal length {focal:.1f} px, "
                   f"depth {near:.2f}-{far:.2f} m (5-95%), {elapsed * 1000:.0f} ms "
                   f"[{depth_sess.get_providers()[0]}]")


if __name__ == "__main__":
    main()
