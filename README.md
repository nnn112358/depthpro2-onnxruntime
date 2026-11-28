# depthpro2-onnxruntime

作者: [nnn112358](https://github.com/nnn112358)

[Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)（Apple、単眼メートル深度推定）を ONNX に変換し、PyTorch なしで onnxruntime だけで推論するためのコードです。S / B / L / H の全サイズに対応しています。

- 入力サイズは可変。画像をそのままの解像度で推論できます。
- 焦点距離は FoV（画角）モデルで推定します（既知なら `--f-px` で指定）。
- 出力はメートル単位の深度マップ（`.npz`）とカラー表示（`.png`）。
- CUDA があれば CUDA、なければ CPU で動きます。

> [!IMPORTANT]
> このリポジトリにモデルの重みと ONNX ファイルは含まれていません。重みは Apple の [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)（研究目的・非商用に限る）で提供されており、変換した ONNX にも同じ条件が適用されます。各自で `export.py` を実行して生成してください。

## 必要なもの

- Python 3.11 / 3.12、[uv](https://docs.astral.sh/uv/)
- CUDA で動かす場合: NVIDIA GPU とドライバ（CUDA 13 対応）。CUDA と cuDNN のライブラリは pip パッケージとして入るので、別途インストールは不要です。

## 1. ONNX への変換

変換には PyTorch と元の `depth_pro_2` パッケージが必要です（`export` extra でまとめて入ります）。重みは初回実行時に Apple の CDN から自動でダウンロードされます。

```bash
uv sync --extra export
uv run python export.py              # S + FoV → models/depthpro2-s.onnx, models/depthpro2-fov.onnx
uv run python export.py -m b --no-fov  # B（FoV モデルは全サイズ共通なので 1 回でよい）
uv run python export.py -m l --no-fov
uv run python export.py -m h --no-fov
```

重みは `<名前>.onnx.data` に外部保存されます。`.onnx` と `.onnx.data` は同じフォルダに置いてください。

| ファイル | 入力 | 出力 |
|---|---|---|
| `depthpro2-{s,b,l,h}.onnx` | `image` float32 `(1, 3, H, W)`、RGB `[0, 1]`、H・W は任意 | `inverse_depth` `(1, H, W)` |
| `depthpro2-fov.onnx` | `image` float32 `(1, 3, h, w)`、リサイズ済み（h・w は 32 の倍数） | `fov_deg` `(1, 2)`（水平・垂直画角、度） |

- ImageNet 正規化と 32 の倍数へのパディングはグラフ内で行います。
- `inverse_depth` は焦点距離で正規化した逆深度です。メートル単位の深度は `depth = f_px / (W * inverse_depth)`（0 は無限遠）。
- FoV モデルの前後処理（リサイズ、16:9 を超える画像の中央クロップ、焦点距離への換算）は `infer.py` の `estimate_focal_px` にあります。
- opset 18、fp32。

### 変換の工夫

timm の DINOv3 RoPE と FoV ヘッドの sin-cos 位置符号は、Python の `max()` / `float()` でグリッドを作ります。そのままトレースすると、変換時の入力サイズが定数としてグラフに焼き込まれてしまいます。`export.py` ではこれを torch 演算だけで書いた同じ計算に差し替え、任意の入力サイズで動くようにしています（timm とビット単位で一致することを確認済み）。

## 2. 推論（PyTorch 不要）

```bash
uv sync                                    # 推論用の依存だけ（torch は入らない）
uv run python infer.py photo.jpg           # S モデル → out/photo-depth.png, out/photo-depth.npz
uv run python infer.py photo.jpg -m h      # H モデル
uv run python infer.py *.jpg -o results/ --f-px 1500   # 焦点距離が分かっている場合
uv run python infer.py photo.jpg --cpu     # CUDA があっても CPU で動かす
```

`.npz` には `depth`（float32、メートル、`inf` は空など無限遠）と `focallength_px` が入っています。

```python
import numpy as np
d = np.load("out/photo-depth.npz")
depth, f_px = d["depth"], float(d["focallength_px"])
```

自分のコードから使う場合は `infer.py` の `create_session`、`to_input`、`predict_inverse_depth`、`estimate_focal_px` をそのまま呼べます。

## 3. サイズ比較

変換済みの全サイズで同じ画像を推論し、1 枚の画像に並べます。色のスケールは全モデル共通です。最後のパネルはモデル間のばらつき（深度の標準偏差 / 平均）です。

```bash
uv run python compare_models.py -i photo.jpg -o out/photo-compare.png
```

### 速度

1600×1067 の写真 1 枚、深度モデルのみの時間です。1 回のウォームアップ後、CUDA は 5 回、CPU は 3 回の中央値。FoV モデル（全サイズ共通）は別に CUDA 42 ms、CPU 417 ms かかります。

| モデル | サイズ | CUDA（RTX 3070 Laptop） | CPU（Core i9-12900H、20 スレッド） |
|---|---|---|---|
| S | 94 MiB | 273 ms | 5.0 s |
| B | 369 MiB | 581 ms | 14.8 s |
| L | 1275 MiB | 1602 ms | 47.4 s |
| H | 3329 MiB | 2794 ms | 90.7 s |

## 4. PyTorch との照合

```bash
uv sync --extra export
uv run python verify.py photo.jpg -m s
```

元の PyTorch 実装（fp32、CPU の `model.infer`）との比較結果（S、[元リポジトリの example.jpg](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/assets/example.jpg) をリサイズ）:

| 入力 | inverse_depth 相対最大誤差 CPU / CUDA | f_px ONNX CPU / CUDA | f_px torch |
|---|---|---|
| 1920×1440 | 2.8e-5 / 3.4e-3 | 1566.8 / 1566.9 | 1566.8 |
| 1280×720 | 1.3e-5 / 1.2e-3 | 829.6 / 829.6 | 829.6 |
| 853×480 | 1.4e-5 / 1.9e-3 | 546.0 / 546.0 | 546.0 |
| 500×750 | 5.8e-6 / 8.8e-4 | 574.7 / 575.0 | 574.7 |
| 2400×1000 | 7.9e-6 / 3.3e-3 | 1194.2 / 1194.1 | 1194.2 |

CUDA 側の誤差は TF32 などによる演算順序の違いの範囲です。

## ファイル

| ファイル | 内容 |
|---|---|
| `export.py` | PyTorch → ONNX 変換（深度モデル、FoV モデル） |
| `infer.py` | onnxruntime による推論（torch 不要） |
| `compare_models.py` | 全サイズの比較画像 |
| `verify.py` | PyTorch 実装との数値照合 |

## 作者

[nnn112358](https://github.com/nnn112358) が作成しました。ONNX への変換、onnxruntime による推論、比較・照合のコードはこのリポジトリのオリジナルです。Depth Pro 2 のモデルと元の実装は Apple によるもので、このリポジトリは Apple の公式プロジェクトではありません。

## ライセンス

- モデルの重み（および変換した ONNX）: Apple の [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)。研究目的・非商用に限ります。
- 元のコード: Apple の [LICENSE](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE)。

Depth Pro 2 の論文: [arXiv:2611.26603](https://arxiv.org/abs/2611.26603)
