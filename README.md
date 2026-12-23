<h1>
  <a href="https://robwonn.github.io/PGNet/"><picture>
    <source media="(max-width: 700px)" srcset=".github/readme/heading-small.png">
    <img width="100%" src=".github/readme/heading.png" alt="PGNet">
  </picture></a>
</h1>

<p>
  <strong>Rethinking Multimodal Point&nbsp;Cloud&nbsp;Completion:<br>
  A Completion-by-Correction Perspective</strong><br>
  Accepted at <strong>AAAI 2026</strong> · DOI: <a href="https://doi.org/10.1609/aaai.v40i9.37710">10.1609/aaai.v40i9.37710</a> · <a href="https://arxiv.org/abs/2511.12170">arXiv:2511.12170</a>
</p>

<p>
  <a href="https://robwonn.github.io/PGNet/"><img src="docs/media/project.png" width="130" alt="Project page"></a>
  <a href="https://doi.org/10.1609/aaai.v40i9.37710"><img src="docs/media/aaai.png" width="113" alt="AAAI 2026"></a>
  <a href="https://arxiv.org/abs/2511.12170"><img src="docs/media/arxiv.png" width="88" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/Wang131/ShapeNetViPC-Gen"><img src="docs/media/dataset.png" width="121" alt="HF Dataset"></a>
  <a href="https://huggingface.co/datasets/Wang131/PGNet_ckpt"><img src="docs/media/weights.png" width="156" alt="HF Checkpoints"></a>
</p>

**PGNet** (PriorGroundNet, AAAI 2026) uses **Completion-by-Correction** to refine a TRELLIS image-to-3D prior with features from a partial scan. Across 8 **ShapeNetViPC** categories, PGNet lowers average CD&nbsp;(**−23.5%**) and raises average F-Score&nbsp;(**+7.1%**) over EGIInet.

<p align="center">
  <a href="https://robwonn.github.io/PGNet/#qualitative"><picture>
    <source media="(max-width: 700px)" srcset=".github/readme/teaser-small.gif">
    <img width="100%" src=".github/readme/teaser.gif" alt="RGB view of a stool alongside synchronized rotating point clouds. The scan misses parts of the legs and footrest. PGNet uses the unaligned TRELLIS prior to complete them in the scan’s coordinate frame.">
  </picture></a><br>
  <sub><a href="https://robwonn.github.io/PGNet/#qualitative">Explore 24 interactive 3D examples across all 8 ShapeNet-ViPC categories · 3 per category →</a></sub>
</p>

## Results

PGNet leads all eight categories in L2 Chamfer Distance (CD, ×10⁻³) and F-Score at 0.001.

| Method | Avg CD ↓ | Avg F-Score ↑ |
| :--- | ---: | ---: |
| ViPC | 3.308 | 0.591 |
| CSDN | 2.570 | 0.695 |
| XMFnet | 1.454 | 0.797 |
| EGIInet | 1.211 | 0.836 |
| **PGNet** | **0.926** | **0.895** |

<details>
<summary>CD drops from <strong>1.922 to 1.111</strong> on cabinets and <strong>1.552 to 1.139</strong> on sofas relative to EGIInet.</summary>

| Method | Cabinet CD ↓ | Sofa CD ↓ |
| :--- | ---: | ---: |
| ViPC | 4.558 | 4.481 |
| CSDN | 3.670 | 3.240 |
| XMFnet | 1.938 | 1.748 |
| EGIInet | 1.922 | 1.552 |
| **PGNet** | **1.111** | **1.139** |

</details>

[All 11 methods × 8 categories →](https://robwonn.github.io/PGNet/#results)

<details>
<summary>How PGNet works</summary>

This is the official PyTorch implementation of PGNet. Completion-by-Inpainting predicts missing geometry from fused features. PGNet starts with a complete shape prior and uses the observed points to correct it in feature space.

1. **Corrective dual-feature encoding.** TRELLIS generates a mesh from one RGB image. PGNet encodes the sampled prior and the partial scan separately, then grounds the prior features in the scan.
2. **Grounded seed generation.** The corrected features and local observations guide the placement of 512 seed points.
3. **Hierarchical grounded refinement.** Two Grounded Refinement Blocks associate prior and scan features and upsample the seeds to 1,024 and then 2,048 points, preserving local detail and point uniformity.

[Model components](models/) · [Data loaders and utilities](utils/) · [Metrics](metrics/) · [CUDA extensions](extensions/) · [Architecture diagram](https://robwonn.github.io/PGNet/#method)

</details>

## Environment

Tested on Ubuntu 24.04 LTS with an NVIDIA RTX 4090, Python 3.10, PyTorch 2.4.0 and CUDA 12.1 (`pytorch-cuda=12.1`).

### Conda

From the repository root, create the environment with [environment.yml](environment.yml).

```bash
conda env create -f environment.yml
conda activate pgnet
```

### Build CUDA Extensions

Run these commands in the activated environment. Each build runs in a subshell so the next command starts at the repository root.

```bash
# PointNet++ operators
(cd extensions/pointnet2_ops_lib && pip install .)

# Vox2Seq operators
(cd extensions/vox2seq && pip install .)

# Chamfer Distance
(cd metrics/chamfer_dist && pip install .)

# EMD
(cd metrics/EMD && pip install .)
```

## Data Preparation

1. Download the partial scans, ground truth, RGB views, and train and test splits from [ShapeNetViPC](https://github.com/Hydrogenion/ViPC).
2. Download the precomputed TRELLIS priors from [Wang131/ShapeNetViPC-Gen](https://huggingface.co/datasets/Wang131/ShapeNetViPC-Gen). For the supplied airplane configuration, place the category folders under `ShapeNetViPC-Gen/trellis/poisson_disk/num_points_2048/`.
3. Set `dataset.data_path` in the [category YAML](configs/ShapeNet-ViPC/PGNet/) to your dataset root, for example `./data/ShapeNetViPC-Dataset`. Use the same root for training and evaluation.

<details>
<summary>Dataset directory structure</summary>

```text
./data/ShapeNetViPC-Dataset
├── ShapeNetViPC-Gen              # generated point clouds from image-to-3D model (.pt)
├── ShapeNetViPC-Partial          # partial point clouds (.dat)
├── ShapeNetViPC-GT               # complete GT point clouds (.dat)
├── ShapeNetViPC-View             # rendered views (png + metadata)
├── train_list.txt                # train split file list
└── test_list.txt                 # test  split file list
```

The data loader uses `plane` for Airplane and `couch` for Sofa. The other six category keys are `cabinet`, `car`, `chair`, `lamp`, `table`, and `watercraft`.

</details>

<details>
<summary>Generate Prior Point Clouds (TRELLIS)</summary>

Skip this step if you downloaded the priors. To generate your own, run [generate_point_cloud.py](generate_point_cloud.py) with your dataset root and GPU IDs.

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

The script loads `microsoft/TRELLIS-image-large` from Hugging Face, generates meshes from `ShapeNetViPC-View`, and samples each mesh into a point cloud. It saves the `.pt` files under

```text
/path/to/ShapeNetViPC-Dataset/ShapeNetViPC-Gen/trellis/<sampling_method>/num_points_<N>/
```

Add `--visualize` to write visualizations under `.output`. Match the sampling method and point count to your YAML. [PCDataLoader](utils/dataloader.py) looks for the priors relative to the dataset root at

```text
ShapeNetViPC-Gen/trellis/<sampling_method>/num_points_<gen_points>/
```

</details>

## Pretrained Checkpoints

Download the checkpoint for your category from [Wang131/PGNet_ckpt](https://huggingface.co/datasets/Wang131/PGNet_ckpt). To evaluate it directly, use the matching configuration in the next step.

## Evaluation / Inference

Replace the checkpoint path with the downloaded or trained airplane weights.

```bash
python inference.py \
  -C configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  -M /path/to/checkpoints/best_step_xxxx_xxx.pth \
  --device cuda:0
```

[inference.py](inference.py) evaluates the selected category in `test_list.txt` using the fine output. It computes per-sample L2 Chamfer Distance, F-Score at 0.001, and Earth Mover’s Distance (EMD), then prints their averages.

## Training

[train.sh](train.sh) sets `CUDA_VISIBLE_DEVICES` and launches [train.py](train.py) on a single node. These examples use the [airplane configuration](configs/ShapeNet-ViPC/PGNet/airplane.yaml).

### Single-GPU training

```bash
bash train.sh \
  --config configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  --gpu_num 1 \
  --gpu_ids 0
```

### Multi-GPU training

```bash
bash train.sh \
  --config configs/ShapeNet-ViPC/PGNet/airplane.yaml \
  --gpu_num 4 \
  --gpu_ids 0,1,2,3
```

For multiple GPUs, the launcher uses `torchrun --standalone --nnodes=1 --nproc_per_node=<GPU_NUM> train.py` with the selected configuration.

<details>
<summary>GPU memory tips and training settings</summary>

If you run out of GPU memory, increase `training.gradient_accumulation_steps` first. Keep `training.global_batch_size` fixed to preserve the effective batch size. Changing it can affect optimization and training results.

[train.py](train.py) computes the physical batch size per GPU as `global_batch_size // (gradient_accumulation_steps * WORLD_SIZE)`. The global batch size must divide evenly, so `global_batch_size % (gradient_accumulation_steps * WORLD_SIZE) == 0`. Here `WORLD_SIZE` is the number of participating processes, equal to `--gpu_num` in these single-node examples.

- `training.global_batch_size` sets the logical batch size across all GPUs.
- `training.gradient_accumulation_steps` sets the number of microbatches per optimizer step.
- `training.max_steps` sets the total number of training steps.
- `training.eval_steps` sets the evaluation interval.
- `output.base_path` sets the experiment root and defaults to `output`.

</details>

<details>
<summary>Training outputs and checkpoints</summary>

```text
output/
  PGNet_plane_poisson_disk_2048_YYYYMMDD_HHMMSS/
    ├── checkpoints/   # latest_step_*.pth, best_step_*.pth
    ├── configs/       # a snapshot of the config used for this run
    └── logs/          # TensorBoard logs
```

</details>

## Citation

Wang Luo, Di Wu (corresponding author), Hengyuan Na, Yinlin Zhu, Miao Hu, and Guocong Quan<br>
Sun Yat-sen University · Guangzhou Yunshan Research Institute of Artificial Intelligence Security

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

Copyright © 2025 SYSU/Wang Luo. The code is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attributions.

## Acknowledgements

PGNet builds on the following projects.

- [ViPC](https://github.com/Hydrogenion/ViPC) · View-Guided Point Cloud Completion
- [PoinTr](https://github.com/yuxumin/PoinTr) · Diverse Point Cloud Completion with Geometry-Aware Transformers
- [Microsoft TRELLIS](https://github.com/microsoft/TRELLIS) · `microsoft/TRELLIS-image-large`
- [FSC](https://github.com/xianzuwu/FSC) · Few-point Shape Completion
- [SnowflakeNet](https://github.com/AllenXiangX/SnowflakeNet) · Snowflake Point Deconvolution for Point Cloud Completion and Generation with Skip-Transformer
- PointNet++ and related CUDA extensions

For bugs and questions, [open an issue](https://github.com/RobWonn/PGNet/issues). Pull requests are welcome.
