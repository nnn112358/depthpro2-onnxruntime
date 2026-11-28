"""Run every exported depth model on one image and put the results side by side in one PNG.

    uv run python compare_models.py -i photo.jpg -o out/photo-compare.png   # every exported size

All panels share one colour scale (inverse depth, 5-95% of the largest model's depth) so that
differences between models are visible. The last panel shows how much the models disagree
(relative std. of depth across models).
"""

from __future__ import annotations

import time
from pathlib import Path

import click
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

from infer import create_session, estimate_focal_px, to_input

SIZES = ["s", "b", "l", "h"]


@click.command()
@click.option("-i", "--input", "image_path", type=click.Path(exists=True, path_type=Path),
              required=True)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--models", type=click.Path(file_okay=False, path_type=Path), default=Path("models"))
@click.option("--runs", default=3, show_default=True, help="Timed runs per model (after warm-up).")
def main(image_path: Path, output: Path, models: Path, runs: int):
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = rgb.shape[:2]
    x = to_input(rgb)
    f_px = estimate_focal_px(create_session(models / "depthpro2-fov.onnx"), x)  # shared by all sizes

    results = {}
    for size in SIZES:
        path = models / f"depthpro2-{size}.onnx"
        if not path.exists():
            click.echo(f"skip {size}: {path} not found")
            continue
        sess = create_session(path)
        inv = sess.run(None, {"image": x})[0][0]  # warm-up
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            sess.run(None, {"image": x})
            times.append(time.perf_counter() - t)
        with np.errstate(divide="ignore"):
            depth = (f_px / (width * inv)).astype(np.float32)
        mib = sum(p.stat().st_size for p in models.glob(path.name + "*")) / 2**20
        results[size] = dict(depth=depth, ms=1000 * np.median(times), mib=mib,
                             provider=sess.get_providers()[0])
        finite = depth[np.isfinite(depth)]
        near, far = np.percentile(finite, [5, 95])
        click.echo(f"{size}: {mib:6.0f} MiB  {results[size]['ms']:6.0f} ms  "
                   f"depth {near:.2f}-{far:.2f} m (5-95%)  median {np.median(finite):.2f} m  "
                   f"{results[size]['provider']}")
        del sess

    ref = results[list(results)[-1]]["depth"]
    near, far = np.percentile(ref[np.isfinite(ref)], [5, 95])
    cmap = matplotlib.colormaps["turbo"]

    def colorize(depth):
        inv = 1.0 / np.clip(depth, near, far)
        return cmap((inv - 1 / far) / (1 / near - 1 / far))[..., :3]

    stack = np.stack([r["depth"] for r in results.values()])
    stack = np.where(np.isfinite(stack), stack, np.nan)
    rel_std = np.nanstd(stack, axis=0) / np.nanmean(stack, axis=0)

    panels = [("input", rgb, None)]
    for size, r in results.items():
        d = r["depth"][np.isfinite(r["depth"])]
        panels.append((f"depthpro2-{size}  ({r['mib']:.0f} MiB, {r['ms']:.0f} ms)\n"
                       f"median {np.median(d):.2f} m, 5-95% {np.percentile(d, 5):.2f}-"
                       f"{np.percentile(d, 95):.2f} m", colorize(r["depth"]), None))
    panels.append((f"disagreement across models (std / mean of depth)\n"
                   f"median {100 * np.nanmedian(rel_std):.1f}%", rel_std, "magma"))

    cols = 3
    rows = -(-len(panels) // cols)
    aspect = height / width
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 6 * aspect + rows * 1.0 + 0.6),
                             constrained_layout=True, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img, cm) in zip(axes.flat, panels):
        if cm is None:
            ax.imshow(img)
        else:
            im = ax.imshow(img * 100, cmap=cm, vmin=0, vmax=min(30, np.nanpercentile(img, 99) * 100))
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01, label="%")
        ax.set_title(title, fontsize=11)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(1 / far, 1 / near))
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal",
                        fraction=0.025, pad=0.01, aspect=60)
    ticks = [t for t in [0.25, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10] if near <= t <= far]
    cbar.set_ticks([1 / t for t in ticks], labels=[f"{t:g}" for t in ticks])
    cbar.set_label("depth [m] (shared scale for all models)")
    fig.suptitle(f"{image_path.name}  {width}x{height}, focal length {f_px:.1f} px (FoV model, "
                 f"shared)", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    click.echo(f"wrote {output}")


if __name__ == "__main__":
    main()
