<h1 align="center">PGNet: Rethinking Multimodal Point Cloud Completion:<br/>A Completion-by-Correction Perspective</h1>
<p align="center">
  <strong>AAAI 2026</strong> · <a href="https://doi.org/10.1609/aaai.v40i9.37710">DOI: 10.1609/aaai.v40i9.37710</a> · <a href="https://arxiv.org/abs/2511.12170">arXiv:2511.12170</a>
</p>
<p align="center">
  <a href="https://robwonn.github.io/PGNet/">
    <img src="https://img.shields.io/badge/Project_Page-007D70?logo=googlechrome&logoColor=white" alt="PGNet Project Page">
  </a>
  <!-- AAAI 2026 paper -->
  <a href="https://doi.org/10.1609/aaai.v40i9.37710">
    <img src="https://img.shields.io/badge/AAAI_2026-Paper-0052cc" alt="AAAI 2026 Paper">
  </a>
  <!-- arXiv paper -->
  <a href="https://arxiv.org/abs/2511.12170">
    <img src="https://img.shields.io/badge/arXiv-2511.12170-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2511.12170">
  </a>
  <!-- Hugging Face: dataset -->
  <a href="https://huggingface.co/datasets/Wang131/ShapeNetViPC-Gen">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue" alt="Hugging Face Dataset: Wang131/ShapeNetViPC-Gen">
  </a>
  <!-- Hugging Face: checkpoints -->
  <a href="https://huggingface.co/datasets/Wang131/PGNet_ckpt">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-orange" alt="Hugging Face Checkpoints: Wang131/PGNet_ckpt">
  </a>
  <!-- License -->
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  </a>
</p>

## Overview

Official PyTorch implementation of **PGNet** from *"Rethinking Multimodal Point Cloud Completion: A Completion-by-Correction Perspective"* ([**Project Page**](https://robwonn.github.io/PGNet/), [**AAAI 2026**](https://doi.org/10.1609/aaai.v40i9.37710), [arXiv:2511.12170](https://arxiv.org/abs/2511.12170)) by Wang Luo, Di Wu, Hengyuan Na, Yinlin Zhu, Miao Hu, and Guocong Quan (Sun Yat-sen University). PGNet shifts multimodal 3D point cloud completion from Completion-by-Inpainting to **Completion-by-Correction**: instead of synthesizing missing geometry from fused features, it initializes from a topologically complete image-to-3D generative prior (e.g., Microsoft TRELLIS) and corrects it in feature space using partial point cloud observations via dual-feature encoding and hierarchical grounded refinement. Evaluated across 8 **ShapeNetViPC** categories (`airplane`, `cabinet`, `car`, `chair`, `couch`, `lamp`, `table`, `watercraft`), PGNet reduces average Chamfer Distance (L2) by **23.5%** and improves average F-Score by **7.1%** over previous state-of-the-art methods.

The main components of this repo include:

- `generate_point_cloud.py` — Generate generative prior point cloud from rendered views using a pretrained image-to-3D model.
- `train.py` / `train.sh` — Single-/multi-GPU training on ShapeNetViPC.
- `inference.py` — Category-level evaluation on the test set (Chamfer-L2 / F-Score / EMD).
- `utils/`, `metrics/`, `models/`, `extensions/` — Dataloaders, metrics, model components, and CUDA extensions.

## Environment

We test our code in a **Ubuntu 24.04 LTS + NVIDIA RTX 4090 GPU** environment.

- Python 3.10
- PyTorch 2.4.0 (with CUDA)
- CUDA 12.1 (via `pytorch-cuda=12.1`)

### Recommended: create from `environment.yml`

We provide a Conda environment file:

```bash
conda env create -f environment.yml
conda activate pgnet
```

### Build CUDA Extensions

This project depends on several CUDA extensions.  
Build and install them as follows (run each block from the repo root):

```bash
# PointNet++ operators
cd extensions/pointnet2_ops_lib
pip install .

# Vox2Seq operators
cd extensions/vox2seq
pip install .

# Chamfer Distance
cd metrics/chamfer_dist
pip install .

# EMD
cd metrics/EMD
pip install .
```

## Data Preparation

We train and evaluate on the **ShapeNetViPC** dataset.  
Assume the dataset root is:

```text
./data/ShapeNetViPC-Dataset
├── ShapeNetViPC-Gen              # generated point clouds from image-to-3D model (.pt)
├── ShapeNetViPC-Partial          # partial point clouds (.dat)
├── ShapeNetViPC-GT               # complete GT point clouds (.dat)
├── ShapeNetViPC-View             # rendered views (png + metadata)
├── train_list.txt                # train split file list
└── test_list.txt                 # test  split file list
```

**`ShapeNetViPC-Gen`** contains prior point clouds generated in **this work** by applying an image-to-3D model to the rendered views in `ShapeNetViPC-View`. We also provide our pre-generated prior point clouds using Trellis at our Hugging Face dataset [`Wang131/ShapeNetViPC-Gen`](https://huggingface.co/datasets/Wang131/ShapeNetViPC-Gen).

**`ShapeNetViPC-Partial`**, **`ShapeNetViPC-GT`**, **`ShapeNetViPC-View`**,  
as well as **`train_list.txt`** and **`test_list.txt`** are directly taken from the
official **ShapeNetViPC** dataset. Please refer to the official ShapeNetViPC repo ([Hydrogenion/ViPC](https://github.com/Hydrogenion/ViPC)) for obtaining the original data.

## Generate Prior Point Clouds (TRELLIS)

Prior point clouds generated with Microsoft TRELLIS are saved under the following directory structure:

```text
/path/to/ShapeNetViPC-Dataset/ShapeNetViPC-Gen/trellis/<sampling_method>/num_points_<N>/
```

You can generate them with `generate_point_cloud.py`:

```bash
python generate_point_cloud.py \
  --data_path /path/to/ShapeNetViPC-Dataset \
  --output_dir /path/to/ShapeNetViPC-Dataset/ShapeNetViPC-Gen/trellis \
  --categories plane,chair,table \
  --gpu_ids 0,1 \
  --num_workers_per_gpu 1 \
  --prefetch_size 20 \
  --loader_threads 5 \
  --sampling_threads 10 \
  --num_points 2048 \
  --sampling_method poisson_disk
```

The script will:

- automatically load the `microsoft/TRELLIS-image-large` model (from Hugging Face);
- iterate over rendered images in `ShapeNetViPC-View` to generate meshes;
- sample meshes into point clouds and save them as `.pt` files,
  optionally writing visualizations under `.output`.

Once generation is done, `utils/dataloader.PCDataLoader` will automatically
look for generated point clouds under:

```text
ShapeNetViPC-Gen/trellis/<sampling_method>/num_points_<gen_points>/
```

## Training

The main training entry is `train.py`, and we recommend using `train.sh`
for single- or multi-GPU training on a single node.

### Single-GPU Training Example

```bash
bash train.sh \
  --config configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  --gpu_num 1 \
  --gpu_ids 0
```

### Multi-GPU Training Example (single node)

```bash
bash train.sh \
  --config configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  --gpu_num 4 \
  --gpu_ids 0,1,2,3
```

`train.sh` will set `CUDA_VISIBLE_DEVICES` for you, and for multi-GPU
it will call:

- `torchrun --standalone --nnodes=1 --nproc_per_node=<GPU_NUM> train.py`

Important training-related configs are all in the YAML file, e.g.:

- `training.global_batch_size`: logical global batch size;
- `training.gradient_accumulation_steps`: gradient accumulation steps;
- `training.max_steps` / `training.eval_steps`: max training steps & eval interval;
- `output.base_path`: root directory for all experiment outputs (default `output`).

#### GPU Memory tips

- If you run into OOM (out of memory), increase `training.gradient_accumulation_steps` first.
- Keep `training.global_batch_size` unchanged to preserve the same optimization dynamics; changing it alters the effective batch size and can lead to different training results.
- The per-GPU physical batch size is computed as `global_batch_size // (gradient_accumulation_steps * WORLD_SIZE)` (see `train.py`). Here, `WORLD_SIZE` is the total number of participating GPUs/processes; in our single-node `train.sh` examples, `WORLD_SIZE == --gpu_num`.
- Ensure `global_batch_size % (gradient_accumulation_steps * WORLD_SIZE) == 0`.

After training, the default output structure looks like:

```text
output/
  PGNet_plane_poisson_disk_2048_YYYYMMDD_HHMMSS/
    ├── checkpoints/   # latest_step_*.pth, best_step_*.pth
    ├── configs/       # a snapshot of the config used for this run
    └── logs/          # TensorBoard logs
```

## Pretrained Checkpoints

We provide pretrained PGNet checkpoints on Hugging Face:

PGNet checkpoints dataset: [`Wang131/PGNet_ckpt`](https://huggingface.co/datasets/Wang131/PGNet_ckpt)

## Evaluation / Inference

`inference.py` is used for category-level evaluation on the full test set,
and reports three metrics:

- L2 Chamfer Distance (using the fine output);
- F-Score (threshold = 0.001);
- Earth Mover’s Distance (EMD).

Example usage:

```bash
python inference.py \
  -C configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  -M /path/to/checkpoints/best_step_xxxx_xxx.pth \
  --device cuda:0
```

The script will iterate over all samples listed in `test_list.txt`,
compute per-sample metrics, and print the averaged results.

## Results (ShapeNetViPC)

- **Average CD**: **−23.5%** vs previous SOTA
- **Average F-Score**: **+7.1%** improvement
- Produces more **uniform** point distributions and **structurally consistent** completions across categories

## Why Completion-by-Correction?

- **Start complete, then correct**: Initialize from a **topologically complete** prior $P_g$ (image-to-3D) and align it with real observations.
- **Grounding instead of hallucination**: Replace ill-posed inpainting with **feature-space grounding + guided refinement**.
- **Hierarchical refinement**: GRBs associate observation/prior features and use **structure-aware upsampling** for local fidelity. 

## Citation

If you find this repository or our paper helpful for your research,
please consider citing us:

```bibtex
@inproceedings{luo2026rethinking,
  author    = {Wang Luo and Di Wu and Hengyuan Na and Yinlin Zhu and Miao Hu and Guocong Quan},
  title     = {Rethinking Multimodal Point Cloud Completion: A Completion-by-Correction Perspective},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {9},
  pages     = {7680--7688},
  year      = {2026},
  doi       = {10.1609/aaai.v40i9.37710}
}
```

## License

This project is licensed under the Apache License, Version 2.0.

- Copyright (c) 2025
  SYSU/Wang Luo
- See `LICENSE` for the full license text and `NOTICE` for attributions.

## Acknowledgements

This project primarily uses code from the following repositories:

- ViPC (View-Guided Point Cloud Completion): https://github.com/Hydrogenion/ViPC
- PoinTr (Diverse Point Cloud Completion with Geometry-Aware Transformers): https://github.com/yuxumin/PoinTr
- Microsoft TRELLIS (microsoft/TRELLIS-image-large): https://github.com/microsoft/TRELLIS
- FSC (FSC: Few-point Shape Completion): https://github.com/xianzuwu/FSC
- SnowflakeNet (Snowflake Point Deconvolution for Point Cloud Completion and Generation with Skip-Transformer): https://github.com/AllenXiangX/SnowflakeNet

We also acknowledge:

- PointNet++ and related CUDA extensions;

If you encounter issues or find bugs, feel free to open an Issue or submit a Pull Request.
