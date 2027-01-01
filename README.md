<div align="center">
<h1>GroundControl</h1>
<h4>Satellite-Conditioned Multi-View Diffusion for Reconstruction-Free Novel View Synthesis</h4>

<a href="https://nianticspatial.github.io/groundcontrol/resources/groundcontrol.pdf">
  <img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper PDF">
</a>
<a href="https://arxiv.org/abs/2610.37545">
  <img src="https://img.shields.io/badge/arXiv-2610.37545-b31b1b" alt="arXiv">
</a>
<a href="https://nianticspatial.github.io/groundcontrol/">
  <img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page">
</a>
<a href="https://huggingface.co/AkshayKrishnan/groundcontrol">
  <img src="https://img.shields.io/badge/Hugging_Face-Checkpoint-yellow" alt="Hugging Face Checkpoint">
</a>

**[Niantic Spatial](https://www.nianticspatial.com/)**; **[Georgia Institute of Technology](https://www.cc.gatech.edu/)**; **[Aalto University](https://www.aalto.fi/)**

[Akshay Krishnan](https://akshay-krishnan.github.io)<sup>1,2</sup>,
[Matias Turkulainen](https://maturk.github.io/)<sup>1,3</sup>,
[Jamie Wynn](https://scholar.google.com/citations?user=ASP-uu4AAAAJ&hl=en)<sup>1</sup>,
[Zawar Qureshi](https://scholar.google.cat/citations?user=P2jZC8YAAAAJ&hl=de)<sup>1</sup>,
[Mohamed Sayed](https://masayed.com)<sup>1</sup>,
[Guillermo Garcia-Hernando](https://guiggh.github.io)<sup>1</sup>,
[Sara Vicente](https://scholar.google.com/citations?user=7wWsNNcAAAAJ&hl=en)<sup>1</sup>,
[James Hays](https://www.cc.gatech.edu/~hays/)<sup>2</sup>,
[Michael Firman](https://michaelfirman.co.uk/)<sup>1</sup>,
[Daniyar Turmukhambetov](https://dantkz.github.io/)<sup>1</sup>

<sup>1</sup>Niantic Spatial &nbsp; <sup>2</sup>Georgia Institute of Technology &nbsp; <sup>3</sup>Aalto University

</div>

GroundControl is a satellite-conditioned multi-view diffusion model for outdoor novel-view synthesis.
Given sparse posed street-level photos and a satellite image, it generates target views that follow the
satellite scene layout—especially when the target has little overlap with the inputs—without reconstructing a 3D scene.

This repository releases inference code along with a self-contained example sequence (`examples/metropolis_sample/`)
so you can run inference immediately without setting up an external dataset. See the
[project page](https://nianticspatial.github.io/groundcontrol/) for paper, videos, and results.

## Setup

```bash
mamba env create -f environment.yml
mamba activate groundcontrol
pip install -e .
```

If the CUDA build in `environment.yml` does not match your machine, install PyTorch separately, then `pip install -r requirements.txt`.

## Checkpoints

Weight and dataset paths are configured in [`src/groundcontrol/configs/paths.yaml`](src/groundcontrol/configs/paths.yaml), keeping model and inference settings (`infer_example.yaml`, `infer_metropolis.yaml`) separate from local file locations.

**Option A — download script.** Use [`scripts/download_checkpoints.py`](scripts/download_checkpoints.py) to fetch weights into `checkpoints/` and populate `src/groundcontrol/configs/paths.yaml`:

```bash
python scripts/download_checkpoints.py --dinov3-url <your-lvd1689m-url>
```

DINOv3 weights are gated by Meta; request access and pass `--dinov3-url` for the **ViT-L/16 LVD-1689M** checkpoint (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`). Useful flags: `--outdir`, `--with-semeval`, `--dinov3-url <url>`.

**Option B — manual.** Download the assets below yourself and update the paths in `src/groundcontrol/configs/paths.yaml`:

| Model | Where to get it | `paths.yaml` key |
| --- | --- | --- |
| GroundControl | [AkshayKrishnan/groundcontrol](https://huggingface.co/AkshayKrishnan/groundcontrol) (`groundcontrol.ckpt`) | `checkpoint_path` |
| Stable Diffusion VAE (`sd-vae-ft-mse`) | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | `vae_ckpt_path` |
| OpenCLIP ViT-H/14 (`laion2b_s32b_b79k`) | Hugging Face Hub via [open_clip](https://github.com/mlfoundations/open_clip) | `clip_hf_hub_path` |
| DINOv3 ViT-L/16 (LVD-1689M) | [DINOv3 downloads](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) + [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | `dinov3_repo`, `dinov3_weights` |
| DINOv1 (optional, semantic eval) | [facebookresearch/dino](https://github.com/facebookresearch/dino) | `dino_weights` |
| SAM (optional, semantic eval) | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything#model-checkpoints) | `sam_weights` |

The released GroundControl checkpoint already includes the SEVA backbone, so a separate SEVA download is not required (`pretrained_weights_path` can be `null`).

## Quickstart (Bundled Example Scene)

A ready-to-run Metropolis sequence is included in [`examples/metropolis_sample/`](examples/metropolis_sample/) (7 posed street-level input images, a 512×512 north-up satellite tile at 4 px/m, and 14 target camera poses in `transforms.json`):

```bash
python -m groundcontrol.training.eval \
  --config src/groundcontrol/configs/infer_example.yaml
```

Or via the helper script:

```bash
bash scripts/infer_example.sh
```

Generated target views (`target_*_gen.png`), inputs (`input_*.png`), satellite tile, ray-sampling visualizations, and camera specs are saved under `outputs/example_576_dual_cfg_sat3_img2/json_scene/`.

### Running on Your Own Scene

Point `--scene` at any directory containing a `transforms.json` (or a directory of scene subdirectories, each with `transforms.json`):

```bash
python -m groundcontrol.training.eval \
  --config src/groundcontrol/configs/infer_example.yaml \
  --scene /path/to/my_scene
```

Expected scene layout:

```text
my_scene/
├── satellite.png          # 512x512 north-up satellite image centered at reference_translation
├── images/
│   ├── input_00.png       # posed street-level input images
│   └── ...
└── transforms.json        # NeRF / DL3DV-style camera poses + satellite metadata
```

In `transforms.json`:
- `frames`: list of camera views in OpenCV camera convention (`+X` right, `+Y` down, `+Z` forward) in a metric ENU world frame (`+X` East, `+Y` North, `+Z` Up). Each entry specifies `role` (`"input"` or `"target"`), 4×4 camera-to-world `transform_matrix`, pinhole intrinsics (`fl_x`, `fl_y`, `cx`, `cy`, `w`, `h`), and `file_path` (required for `"input"`, `null` for pose-only `"target"` views or a path if ground-truth images are available for metric evaluation).
- `satellite`: `file_path`, `ppm` (pixels per meter, default `4.0` for 128 m × 128 m at 512×512), `reference_translation` (world coordinates of the satellite center, `[0, 0, 0]` when poses are centered on the tile), and `reference_rotation`.

## Full Metropolis Evaluation

If you have the full Metropolis dataset downloaded, set `data_dir` and `satellite_dir` in `src/groundcontrol/configs/paths.yaml` and run:

```bash
python -m groundcontrol.training.eval \
  --config src/groundcontrol/configs/infer_metropolis.yaml
```

Optional overrides: `--checkpoint-path`, `--output-path`, `--limit-val-batches`, `--paths-yaml`.

```bash
bash scripts/infer_metropolis.sh
bash scripts/infer_metropolis.sh --limit-val-batches 1
```

## Citation

```bibtex
@inproceedings{krishnan2027groundcontrol,
  title     = {{GroundControl: Satellite-Conditioned Multi-View Diffusion for Reconstruction-Free Novel View Synthesis}},
  author    = {Krishnan, Akshay and Turkulainen, Matias and Wynn, Jamie and Qureshi, Zawar and Sayed, Mohamed and Garcia-Hernando, Guillermo and Vicente, Sara and Hays, James and Firman, Michael and Turmukhambetov, Daniyar},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
