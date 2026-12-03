# motion-retargeting

Skeleton-agnostic motion retargeting.

## Install

Requires Python >= 3.10 and a CUDA-capable PyTorch install.

```bash
git clone https://github.com/tonyroumi/motion-retargeting.git
cd motion-retargeting
pip install -e .
```

## Data

Everything lives under `data/`:

```
data/
  raw/          raw motion files, one directory per source
  processed/    cached datasets (<source>.pt), built from raw/
  assets/       body models (needed only to build AMASS from raw)
```

Pick one of the two options below.

### Option 1: processed data (recommended)

Download the processed data archive and unzip it into `data/processed`:

```bash
unzip <downloaded-archive.zip> -d data/processed
```

This gives you `data/processed/<source>.pt` files and you can go straight to training. (`scripts/retarget.py` still
reads its input clips from `data/raw/`, so download the raw files for any clip you want to retarget.)

### Option 2: raw data

Download the sources you want and place them under `data/raw/<source>/`:

| Source | Where to get it | Location |
| ------ | --------------- | -------- |
| `amass`  | [AMASS](https://amass.is.tue.mpg.de/) (SMPL-H) | `data/raw/amass/CMU/...` |
| `cmu`    | [CMU MoCap](http://mocap.cs.cmu.edu/) (`all_asfamc`) | `data/raw/cmu/all_asfamc/subjects/...` |
| `mixamo` | [Mixamo](https://www.mixamo.com/) (FBX, converted to BVH, see below) | `data/raw/mixamo/<character>/**/*.bvh` |
| `bandai` | [Bandai Namco Research Motion Dataset](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) | `data/raw/bandai/*.bvh` |
| `lafan1` | [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | `data/raw/lafan1/*.bvh` |

AMASS also needs the SMPL-H body models at
`data/assets/body_models/smplh/{female,male,neutral}/model.npz`.

Mixamo downloads are FBX. Put them under `datasets/mixamo/raw/<character>/` and convert them to BVH with
[Blender](https://www.blender.org/) installed:

```bash
python scripts/fbx_to_bvh.py --blender /path/to/blender   # datasets/mixamo/raw -> data/raw/mixamo
```

The first time a source is loaded, it is processed and cached to `data/processed/<source>.pt`. Delete that file to
rebuild it from raw.

## Run

Choose which sources to train on under `dataset.sources` in `configs/retarget.yaml`, then:

```bash
# train
python scripts/train.py --config configs/retarget.yaml

# resume
python scripts/train.py --config configs/retarget.yaml --resume logs/<run>/checkpoints/epoch_20.pt

```

Retarget a clip onto another clip's skeleton with a trained checkpoint (both files must be under `data/raw/`):

```bash
python scripts/retarget.py \
    --checkpoint logs/<run>/checkpoints/epoch_20.pt \
    --source data/raw/cmu/all_asfamc/subjects/07/07_01.amc \
    --target data/raw/bandai/dataset-1_walk_normal_001.bvh
```

Results are written to `outputs/retarget/`.

## Acknowledgments

This project builds on:

- **Skeleton-Aware Networks for Deep Motion Retargeting** by Aberman et al. (2020)
- **Pose-Aware Attention Network for Flexible Motion Retargeting by Body Part** (PAN) by Hu et al. (2023)

```bibtex
@article{aberman2020skeleton,
  author = {Aberman, Kfir and Li, Peizhuo and Lischinski, Dani and Sorkine-Hornung, Olga and Cohen-Or, Daniel and Chen, Baoquan},
  title = {Skeleton-Aware Networks for Deep Motion Retargeting},
  journal = {ACM Transactions on Graphics (TOG)},
  volume = {39},
  number = {4},
  pages = {62},
  year = {2020},
  publisher = {ACM}
}

@article{hu2023pan,
  author = {Hu, Lei and Zhang, Zihao and Zhong, Chongyang and Jiang, Boyuan and Xia, Shihong},
  title = {Pose-Aware Attention Network for Flexible Motion Retargeting by Body Part},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year = {2023},
  publisher = {IEEE}
}
```
