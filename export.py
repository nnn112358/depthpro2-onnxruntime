"""Export Depth Pro 2 (depth network + field-of-view estimator) to dynamic-size ONNX.

    uv sync --extra export
    uv run python export.py              # -> models/depthpro2-s.onnx, models/depthpro2-fov.onnx
    uv run python export.py -m h --no-fov  # -> models/depthpro2-h.onnx (the FoV model is shared)

Weights are downloaded by ``depth_pro_2`` on first use (or taken from ``checkpoints/``).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import click
import onnx
import torch
from torch import nn
from torch.nn import functional as F

import depth_pro_2.network.fov as fov_module
from depth_pro_2 import PRESETS, create_model_and_transforms
from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD, INPUT_MULTIPLE, load_checkpoint
from depth_pro_2.network.fov import FOVEstimator

SIZES = ["s", "b", "l", "h"]
OPSET = 18


# --- Make size-dependent position codes traceable --------------------------------------------
# timm's DINOv3 RoPE and the FoV head build their grids with Python max()/float(), which bakes
# the example input size into the graph. These twins compute the same values with torch ops only
# (bit-identical to timm), so the exported graph accepts any H and W.

def patch_rope(rope: nn.Module) -> None:
    assert rope.normalize_coords == "max" and rope.grid_offset == 0.0
    assert rope.grid_indexing == "ij"

    def get_embed(shape=None, dtype=None):
        gh, gw = shape
        denom = torch.sym_float(torch.sym_max(gh, gw))
        ys = (torch.arange(gh, dtype=torch.float32) + 0.5) / denom
        xs = (torch.arange(gw, dtype=torch.float32) + 0.5) / denom
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1)
        coords = (2.0 * grid - 1.0).flatten(0, 1)
        periods = rope.periods
        angles = (2 * math.pi * coords[:, :, None].to(periods) / periods[None, None, :]).flatten(1)
        sin, cos = angles.sin(), angles.cos()
        if rope.rotate_half:
            sin, cos = torch.cat([sin, sin], -1), torch.cat([cos, cos], -1)
        else:
            sin, cos = sin.repeat_interleave(2, -1), cos.repeat_interleave(2, -1)
        embed = torch.cat([sin, cos], dim=-1)
        return embed if dtype is None else embed.to(dtype)

    rope.get_embed = get_embed


def patch_fov_head() -> None:
    def sincos_2d(gh, gw, dim, device):
        g = torch.sym_float(torch.sym_max(gh, gw))
        ys = (torch.arange(gh, device=device) + 0.5 - gh / 2) / g
        xs = (torch.arange(gw, device=device) + 0.5 - gw / 2) / g
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        freq = torch.pi * 2.0 ** torch.linspace(0.0, 7.0, dim // 4, device=device)
        return torch.cat(
            [f(c.reshape(-1, 1) * freq) for c in (yy, xx) for f in (torch.sin, torch.cos)], dim=-1
        )

    fov_module.sincos_2d = sincos_2d


# --- Wrappers that define the ONNX inputs and outputs ----------------------------------------

class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class DepthONNX(nn.Module):
    """RGB (1, 3, H, W) in [0, 1] -> focal-normalized inverse depth (1, H, W).

    Replicate-pads to a multiple of 32 and crops back, like ``DepthPro2.predict_inverse_depth``.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.normalize = Normalize()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        # Always pad (possibly by 0) so the graph does not branch on the input size.
        pad_h = (INPUT_MULTIPLE - height % INPUT_MULTIPLE) % INPUT_MULTIPLE
        pad_w = (INPUT_MULTIPLE - width % INPUT_MULTIPLE) % INPUT_MULTIPLE
        x = F.pad(self.normalize(image), (0, pad_w, 0, pad_h), mode="replicate")
        return self.model(x)[:, 0, :height, :width]


class FovONNX(nn.Module):
    """RGB (1, 3, h, w) in [0, 1], already resized/cropped (h, w multiples of 32) -> FoV deg (1, 2).

    The resize, the 16:9 crop and the conversion to a focal length are done in infer.py.
    """

    def __init__(self, fov: FOVEstimator):
        super().__init__()
        self.fov = fov
        self.normalize = Normalize()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        fov = self.fov
        tokens, grid_size = fov.encode(self.normalize(image))
        logits = fov.head(tokens, grid_size)
        return fov.min_fov_deg + torch.sigmoid(logits) * (fov.max_fov_deg - fov.min_fov_deg)


def export(module: nn.Module, example: torch.Tensor, path: Path, output: str,
           height: torch.export.Dim, width: torch.export.Dim) -> None:
    with torch.no_grad():
        program = torch.onnx.export(
            module.eval(), (example,), dynamo=True, input_names=["image"], output_names=[output],
            opset_version=OPSET, dynamic_shapes={"image": {2: height, 3: width}},
            external_data=True, optimize=True,
        )
    program.save(str(path), external_data=True)  # weights go to <path>.data
    onnx.checker.check_model(str(path))
    size = sum(p.stat().st_size for p in path.parent.glob(path.name + "*"))
    click.echo(f"wrote {path} ({size / 2**20:.1f} MiB incl. external data)")


@click.command()
@click.option("-m", "--model", "size", type=click.Choice(SIZES), default="s", show_default=True,
              help="Model size: s (94 MiB), b (369 MiB), l (1.3 GiB), h (3.3 GiB).")
@click.option("--fov/--no-fov", default=True, show_default=True,
              help="Also export the field-of-view estimator (the same for every size).")
@click.option("-o", "--output", type=click.Path(file_okay=False, path_type=Path),
              default=Path("models"), show_default=True)
def main(size: str, fov: bool, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    preset = f"depthpro2-{size}"

    config = dataclasses.replace(PRESETS[preset], fov_checkpoint_uri=None)
    model, _ = create_model_and_transforms(config, "cpu", torch.float32)
    patch_rope(model.encoder.rope)
    export(DepthONNX(model), torch.rand(1, 3, 720, 1280), output / f"{preset}.onnx",
           "inverse_depth", torch.export.Dim("height", min=32, max=8192),
           torch.export.Dim("width", min=32, max=8192))
    del model

    if not fov:
        return
    estimator = FOVEstimator()
    estimator.load_state_dict(load_checkpoint(PRESETS[preset].fov_checkpoint_uri))
    patch_rope(estimator.trunk.rope)
    patch_fov_head()
    export(FovONNX(estimator), torch.rand(1, 3, 512, 896), output / "depthpro2-fov.onnx", "fov_deg",
           torch.export.Dim("h", min=1, max=512) * 32, torch.export.Dim("w", min=1, max=512) * 32)


if __name__ == "__main__":
    main()
