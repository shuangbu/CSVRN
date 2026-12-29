# CSVRN: Cross-modal Sketch-View Retrieval Network for 3D CAD Models

Code for the paper **“Cross-modal sketch-view retrieval network for 3D CAD
models”**.

CSVRN retrieves 3D CAD models from free-hand sketches. It consists of three
components:

1. **Cross-modal style transfer — improved CycleGAN.** A feature pyramid
   network (FPN) is introduced into the generator for multi-scale feature
   fusion, and a Sobel edge enhancement loss guides the generator to preserve
   contours and local geometric details.
2. **Deep feature extraction — CBAM-ConvNeXt-T.** ConvNeXt-T with the
   convolutional block attention module (CBAM) inserted before the residual
   add in every block, trained separately for the sketch and the view
   modality.
3. **Joint distance weighted retrieval.** The distances of the two branches
   are fused as
   `D_final = α·D_sketch + (1−α)·D_view`, with `α = mAP_s / (mAP_s + mAP_v)`.

![Overall framework of CSVRN](docs/figures/fig1.png)

*Figure 1 — Overall framework of CSVRN.*

## Repository structure

```
CSVRN/
├── csvrn/
│   ├── paths.py          configuration: paths, ImageNet statistics, encoder settings
│   ├── data.py           dataset indexing, transforms, augmentation
│   ├── cyclegan.py       §4.1 improved CycleGAN: FPN generator, PatchGAN, Sobel edge loss
│   ├── models/
│   │   ├── convnext.py   §4.2 ConvNeXt-T backbone (CBAM before the residual add)
│   │   └── cbam.py       channel + spatial attention
│   ├── metrics.py        NN / FT / ST / E / DCG / mAP, joint distance (Eq. 5–7)
│   ├── engine.py         training / validation loops, feature extraction
│   ├── pipeline.py       training pipeline: style transfer → translation → encoders
│   └── retrieval.py      retrieval accuracy evaluation
├── scripts/
│   ├── self_test.py                    environment smoke test (no data needed)
│   ├── render_projection_views.py      Blender 2.79: six fixed views of one STL
│   ├── batch_render_projection_views.ps1   render the whole ESB folder
│   ├── build_dataset.py                assemble datasets_render/ from sketches + projection views
│   ├── train.py                        full training (paper settings by default)
│   ├── evaluate.py                     retrieval accuracy (NN/FT/ST/E/DCG/mAP)
│   └── run_all.py                      train + evaluate
├── docs/figures/fig1.png … fig9.png     figures from the manuscript
├── LICENSE  README.md  requirements.txt  .gitignore
```

## Installation

```bash
pip install -r requirements.txt     # torch, torchvision, numpy, pillow
python scripts/self_test.py         # quick sanity check, no data required
```

Python ≥ 3.9 and a CUDA GPU are recommended.

## Data

The ESB and CADSketchNet datasets are **not redistributed with this
repository**. Please obtain them from the original sources and follow their
licenses.

* **3D models** — Engineering Shape Benchmark (ESB): Jayanti, Kalyanaraman,
  Iyer & Ramani, *Developing an engineering shape benchmark for CAD models*,
  Computer-Aided Design 38(9), 2006, 939–953. 867 models in 42 categories;
  the 66 unclassified models are excluded.
* **Sketches** — CADSketchNet (Dataset B): Manda, Dhayarkar, Mitheran, Viekash
  & Muthuganapathy, *CADSketchNet — An annotated sketch dataset for 3D CAD
  model retrieval with deep neural networks*, Computers & Graphics 99, 2021,
  100–113. Free-hand sketches of the same 42 ESB categories.
* **Projection views** — rendered from the ESB models with the scripts
  provided here: six fixed viewpoints per model (60° elevation, azimuth
  0°/60°/…/300°), 256×256, Phong shading on a black background.

![Generated projection views of 3D CAD models](docs/figures/fig2.png)

*Figure 2 — Generated projection views of 3D CAD models.*

### 1. Render the projection views

```powershell
powershell -ExecutionPolicy Bypass -File scripts\batch_render_projection_views.ps1 `
    -Esb "D:\data\ESB" -Out projection_views `
    -Blender "D:\blender\blender-2.79b-windows64\blender.exe"
```

The output folder `projection_views/` has the layout
`<class>/<class> <index>.<view>.png`.

### 2. Build the training dataset

`scripts/build_dataset.py` takes your copy of the sketch dataset and replaces
every view slot by the corresponding projection view, keeping the class
folders, splits and file names:

```bash
python scripts/build_dataset.py --sketches /path/to/datasets \
                                --renders projection_views \
                                --out datasets_render
# -> 800 sketches copied, 4800 views replaced, 0 missing
```

The resulting layout is the one expected by `csvrn/data.py`:

```
datasets_render/
├── train1/<class>/<class>_<model>.png              sketch
├── train1/<class>/<class> <model>.<view>_fake.png  view
├── test1/...
```

## Configuration

All paths come from environment variables (defaults are relative to the
repository root):

| Variable | Default | Meaning |
|---|---|---|
| `CSVRN_DATA_ROOT` | `./data/datasets` | dataset root (`train1/`, `test1/`) |
| `CSVRN_DATAS_DIR` | `./data/datas` | `annotations.txt` and the ImageNet ConvNeXt-T weight |
| `CSVRN_OUTPUT_DIR` | `./outputs` | checkpoints, translations, metrics, retrieval results |

`annotations.txt` (42 lines, sorted class names = label ids) is optional; when
absent the 42 classes are inferred from `train1`. For ImageNet initialisation put
`convnext-tiny_3rdparty_32xb128_in1k_20220124-18abde00.pth` into
`$CSVRN_DATAS_DIR` (otherwise pass `--no-pretrained`).

## Training

```bash
export CSVRN_DATA_ROOT=./datasets_render
export CSVRN_DATAS_DIR=./data/datas
export CSVRN_OUTPUT_DIR=./outputs

# settings of the paper: 256 px / base 64 / 9 blocks / batch 1 /
# 200 epochs (linear decay from epoch 100) / encoders 100 epochs
python scripts/train.py
python scripts/evaluate.py

# or both in one command
python scripts/run_all.py
```

`train.py` performs, in order:

1. **Cross-modal style transfer** — trains the improved CycleGAN (FPN generator,
   Sobel edge enhancement loss, LSGAN, cycle and identity losses) at 256×256.
2. **Translation** — applies `G(sketch)` and `F(view)` to produce the
   complementary modality for every training image; SSIM/PSNR of the
   round-trip reconstructions are written to `cyclegan_metrics_<tag>.json`.
3. **View encoder** — CBAM-ConvNeXt-T trained on real views plus generated views.
4. **Sketch encoder** — CBAM-ConvNeXt-T trained on real sketches plus generated
   sketches.

Options (the values are the settings of the paper, and are also the defaults):

| Option | Value |
|---|---|
| `--gan-size` / `--gan-base` / `--gan-blocks` | 256 / 64 / 9 |
| `--gan-epochs` / `--gan-batch` | 200 / 1 |
| `--gan-lr` | 2e-5 |
| `--identity-weight` (α in Eq. 2) | 5 |
| `--decay-start` | 0.5 (LR decays linearly from epoch 100 to 200) |
| `--enc-epochs` | 100 |
| `--no-cbam` / `--no-pretrained` / `--gan-arch plain` / `--gan-edge none` | ablations |
| `--skip-gan` / `--skip-translate` | reuse existing outputs |

Encoder settings: AdamW, lr 2e-3, weight decay 0.05, batch 32, cosine
annealing, 3-epoch linear warmup, cross-entropy loss, ImageNet initialisation.

## Evaluation

```bash
python scripts/evaluate.py            # or: python scripts/evaluate.py --tag myrun
```

For each query sketch the retrieval distance is computed on the sketch branch
and on the view branch (after `G(sketch)`); the joint distance uses
α = mAP_s/(mAP_s + mAP_v). `outputs/retrieval_<tag>.json` and `.csv` contain, for
every branch and gallery, the six metrics: NN, FT, ST, E, DCG, mAP.

Gallery used for the headline numbers: one entry per CAD model built from its
**real** views; a second `real+gen` gallery (real + generated images) is also
reported. Queries are the real sketches of the test split.

## Outputs

```
outputs/
├── cyclegan_<tag>/final.pth, gan_log.csv, samples_ep*.png
├── translated/{sketch,view}/{train,test}/<class>/*.png
├── cyclegan_metrics_<tag>.json
├── <view-tag>/best.pth, train_log.csv
├── <sketch-tag>/best.pth, train_log.csv
└── retrieval_<tag>.json, retrieval_<tag>.csv
```

## Reported results

Numbers reported in the manuscript.

**Style-transfer ablation (Table 1).**

| Model | X→Y→X SSIM | X→Y→X PSNR | Y→X→Y SSIM | Y→X→Y PSNR |
|---|---|---|---|---|
| CycleGAN | 0.847 | 17.421 | 0.938 | 27.973 |
| CycleGAN+FPN | 0.876 | 20.807 | 0.943 | 29.098 |
| CycleGAN+FPN+Canny | 0.878 | 18.548 | 0.956 | 30.227 |
| CycleGAN+FPN+Sobel (improved) | **0.931** | **21.880** | **0.958** | **30.736** |

**Comparison with the state of the art (Table 2).**

| Method | NN | FT | ST | E | DCG | mAP |
|---|---|---|---|---|---|---|
| Siamese | 0.407 | 0.411 | 0.553 | 0.292 | 0.601 | 0.471 |
| LWBR | 0.707 | 0.713 | 0.772 | 0.350 | 0.809 | 0.748 |
| DCA | 0.719 | 0.734 | 0.791 | 0.368 | 0.825 | 0.759 |
| DPSML | 0.682 | 0.738 | 0.801 | 0.384 | 0.834 | 0.767 |
| SUL | 0.743 | 0.774 | 0.827 | 0.401 | 0.859 | 0.802 |
| **CSVRN** | **0.769** | **0.811** | **0.862** | **0.459** | **0.877** | **0.836** |

**Retrieval ablation (Table 3).**

| Method | NN | FT | ST | E | DCG | mAP |
|---|---|---|---|---|---|---|
| w/o FPN and Sobel | 0.732 | 0.783 | 0.831 | 0.421 | 0.842 | 0.799 |
| w/o CBAM | 0.745 | 0.792 | 0.838 | 0.430 | 0.852 | 0.811 |
| Sketch branch only | 0.758 | 0.798 | 0.849 | 0.451 | 0.861 | 0.818 |
| View branch only | 0.761 | 0.802 | 0.854 | 0.453 | 0.870 | 0.831 |
| **CSVRN** | **0.769** | **0.811** | **0.862** | **0.459** | **0.877** | **0.836** |

For the joint distance, mAP_sketch = 0.818 and mAP_view = 0.831 give
α = 0.496.

![Generated views and sketches by style transfer](docs/figures/fig7.png)

*Figure 7 — Generated views and sketches by style transfer (baseline CycleGAN vs. improved CycleGAN).*

## Citation

If you use this code, please cite:

> Haizhu Zhang, Xinxin Chang, Shuangbu Wang, Shuying Wang, Rong Li, Guofu Ding.
> Cross-modal sketch-view retrieval network for 3D CAD models.
> Advanced Engineering Informatics.

```bibtex
@article{csvrn,
  title   = {Cross-modal sketch-view retrieval network for 3D CAD models},
  author  = {Zhang, Haizhu and Chang, Xinxin and Wang, Shuangbu and Wang, Shuying and Li, Rong and Ding, Guofu},
  journal = {Advanced Engineering Informatics}
}
```

## License

MIT License — see [LICENSE](LICENSE). The ESB and CADSketchNet datasets are
not included in this repository and remain subject to their own licenses.
