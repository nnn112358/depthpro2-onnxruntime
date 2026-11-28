"""Compare the ONNX models with PyTorch fp32 (``DepthPro2.infer``) at several input sizes.

    uv sync --extra export
    uv run python verify.py photo.jpg -m s
"""

from __future__ import annotations

import time
from pathlib import Path

import click
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from depth_pro_2 import create_model_and_transforms
from infer import create_session, estimate_focal_px, predict_inverse_depth, to_input

SIZES = [(1920, 1440), (1280, 720), (853, 480), (500, 750), (2400, 1000)]


@click.command()
@click.argument("image", type=click.Path(exists=True, path_type=Path))
@click.option("-m", "--model", "size", type=click.Choice(["s", "b", "l", "h"]), default="s",
              show_default=True)
@click.option("--models", type=click.Path(file_okay=False, path_type=Path), default=Path("models"))
def main(image: Path, size: str, models: Path):
    src = Image.open(image).convert("RGB")
    model, transform = create_model_and_transforms(f"depthpro2-{size}", "cpu", torch.float32)
    providers = {"CPU": True}
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers["CUDA"] = False
    sessions = {name: (create_session(models / f"depthpro2-{size}.onnx", cpu),
                       create_session(models / "depthpro2-fov.onnx", cpu))
                for name, cpu in providers.items()}

    for w, h in SIZES:
        rgb = np.asarray(src.resize((w, h), Image.Resampling.BICUBIC))
        with torch.no_grad():
            ref = model.infer(transform(rgb))
        ref_inv, ref_f = ref["inverse_depth"].numpy(), float(ref["focallength_px"])
        x = to_input(rgb)
        for name, (depth_sess, fov_sess) in sessions.items():
            inv = predict_inverse_depth(depth_sess, x)
            start = time.perf_counter()
            predict_inverse_depth(depth_sess, x)
            ms = (time.perf_counter() - start) * 1000
            f = estimate_focal_px(fov_sess, x)
            err = np.abs(inv - ref_inv).max() / np.abs(ref_inv).max()
            click.echo(f"{w}x{h} {name:4}  inverse_depth rel. max err {err:.1e}  "
                       f"f_px {f:7.1f} (torch {ref_f:7.1f})  {ms:5.0f} ms")


if __name__ == "__main__":
    main()
