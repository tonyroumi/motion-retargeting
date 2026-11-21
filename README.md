# motion-retargeting

## Installation

```bash
pip install -e .
```

This installs the `motion_retargeting` package (from `src/`) in editable mode.

## Usage

```bash
python scripts/train.py --config configs/methods/dmp.yaml
```

`--config` defaults to `configs/methods/dmp.yaml`.

## DMP

DMP (dynamic message passing) is the only retargeting method, and `configs/methods/dmp.yaml` is its training config.
One offset encoder, one motion encoder, one decoder and one positional patch discriminator serve every skeleton: a
skeleton enters a forward pass as its offsets and the graph computed from its parents, so no network is built for, or
repeated per, a skeleton. Every skeleton pools onto the same primitive graph, the six-chain humanoid, where the latent
lives.

A graph's rows are its edges (bones) and two global rows, the global rotation and the global position. The global
rotation is the root joint's rotation and a joint row like the edges: joint rows are neighbors when they share a joint,
so the root rotation and the edges leaving the root read each other. The global position is the one special row: every
joint row reads it, and it reads the end effectors (the edges ending at a leaf). It has no offset; its offset features
are zero. Every block aggregates by message passing: on every frame each row i receives
`MLP([h_i, role_i, h_j, o_j, role_j])` from each neighbor j, `o_j` being j's offset features at that stage (the raw
bone offset at the skeleton's own graph, the offset encoder's features after its first pool; none in the offset
encoder itself) and `role_i`, `role_j` learned embeddings of the receiver's and the sender's role (joint or root
position; `role_channels` wide, 8 by default). Its new features are a linear self term `W_self [h_i, o_i, role_i]`
(`o_i` zero on the root position) plus the mean of those messages, then one convolution over time. Each block has its
own two-layer MLP (`hidden_channels` wide, `out_channels` by default), self term, role embedding and convolution,
shared by all rows and skeletons. An encoder
block aggregates, pools and activates. Pooling is a learned weighted average of each group: a small scorer reads every
row's `[h_i, o_i]`, its scores averaged over the window and softmaxed within the group, and starts as the plain mean.
A decoder block upsamples, unpools by copying, then aggregates with the target skeleton's offsets (no activation after
the last one).

### Data: one block of every source

All data sources form one motion domain. The config lists them in a single block:

```yaml
dataset:
  sources:
    - amass
    - cmu
    - bandai
    - lafan1
  params:
    sequence_length: 64
    stride: 32
    target_fps: 30
    holdout_percent: 5
    balance_sources: false
```

Every source gives its skeletons one convention: offsets in metres that stand the skeleton upright in a T-pose
(+Y up, facing +X, +Z its right) at identity rotations, and a world where the character faces +X. The `lafan1` adapter
reads `data/raw/lafan1`; link it to a `LAFAN1` directory if that is where the clips are. Adapters cache to
`data/processed/<source>.pt`, so delete a source's cache after its adapter changes.

The domain is made of the skeleton banks of every source. A skeleton bank is the set of clips whose offsets are exactly
equal, and each bank gets its own normalization statistics for the joint (edge) rows, fit on its training windows alone
after the holdout is split off (each bank keeps at least one training window). The two root rows, the global rotation
and the global position, share one set of statistics fit on every training window of the domain, the position measured
in skeleton heights, so a root decoded onto another bank keeps its heading and its position relative to the skeleton's
size. Sources of different skeleton topologies may be listed together
as long as every topology pools onto the same primitive graph; otherwise the method refuses the config with an error.
Each batch holds windows of one topology, and every topology's windows are seen once per epoch, so a source contributes
in proportion to its windows. With `balance_sources: true` every source instead supplies as many training windows per
epoch as the largest, drawn afresh every epoch at uniformly random start frames of its clips' training frames (a clip in
proportion to its usable length, never reaching a held-out window). The holdout and the normalization statistics, fit
on the fixed training windows, are the same either way.

### Training

Every sample is reconstructed on its own bank and retargeted onto a bank drawn uniformly from all banks of the domain,
its own topology's included. Every logged scalar is under one group, which TensorBoard shows as one section. The
generator's terms are `generator/reconstruction`, `generator/position`, `generator/root_position`,
`generator/latent_consistency`, `generator/end_effector` and `generator/adversarial`, each optimizer's sum is
`total/generator` or `total/discriminator`, and the discriminator's term is `discriminator/loss`, the batch's real motion
against its retargets mixed with past ones from a replay buffer of every skeleton's fakes (`replay_buffer_size`, 50;
0 turns it off). The generator's adversarial term reads only the current retargets. The position terms, the
end-effector velocities and the discriminator all read plain world joint positions, in metres. An update whose loss is not finite is skipped with a warning. Validation logs `val/*`
diagnostics, none of which is paired retarget accuracy: there is no paired ground truth.

Checkpoints record each skeleton topology with its banks' offsets and normalization statistics. Loading refuses a
checkpoint whose topologies, banks or statistics differ, and DMP checkpoints saved with separate dataset groups, before
the single motion domain, or with an earlier network architecture (the neighbor-averaging aggregation, or message
passing on the earlier graph, where both global rows read every edge), do not load.

To train on the PAN authors' datasets (Mixamo, LAFAN1 and the dog), see [docs/author_datasets.md](docs/author_datasets.md).

## Acknowledgments

This project builds on ideas and methods introduced in
**Skeleton-Aware Networks for Deep Motion Retargeting** by Aberman et al. (2020).


## Citation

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
```