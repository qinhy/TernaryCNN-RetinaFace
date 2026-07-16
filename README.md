# TernaryCNN RetinaFace

A compact RetinaFace implementation whose ResNet backbone, FPN, SSH modules,
and prediction heads use TernaryCNN's trainable 1.58-bit convolutions.

The package includes:

- R18 and R50 ternary backbones with C3/C4/C5 feature extraction;
- a three-level FPN, SSH context blocks, and box/class/landmark heads;
- vectorized prior generation, matching, encoding, decoding, and NMS;
- per-image hard-negative mining and box/landmark Smooth L1 losses;
- a RetinaFace-style WIDER FACE `label.txt` dataset reader;
- training and annotated-image inference CLIs;
- unit tests and a generated-data training smoke test.

## Setup

During local development the project expects this layout:

```text
parent/
├── TernaryCNN/
├── TernaryCNN-Resnet/
│   └── TernaryCNN-RetinaFace/   # this generated project
```

The editable source path is only a local convenience. For a standalone clone,
remove `[tool.uv.sources]` from `pyproject.toml`; uv will use the Git dependency.

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

Run the complete model/target/loss/backpropagation path without downloading data:

```bash
uv run python -m ternarycnn_retinaface.train \
  --smoke-test --save checkpoints/smoke.pt
```

## WIDER FACE labels

The data reader accepts the commonly used RetinaFace label format:

```text
# 0--Parade/0_Parade_marchingband_1_849.jpg
x y width height x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4 x5 y5 v5 score
```

Coordinates are converted to normalized values. Invalid boxes are discarded;
missing landmarks are encoded as `-1` and omitted from landmark loss.

## Practical training commands

The commands below assume this data layout:

```text
data/widerface/
├── train/label.txt
├── val/label.txt
├── WIDER_train/images/
└── WIDER_val/images/
```

All examples use CUDA. Change `--device cuda` to `--device auto` to fall back to
another available device. The examples use POSIX `\` line continuation; in
PowerShell, put the command on one line or replace each `\` with a backtick.

### 1. Verify the complete training path

This generated-data smoke test performs model construction, anchor matching,
loss calculation, backpropagation, preview-independent checkpoint saving, and
ternary conversion without reading WIDER FACE:

```bash
uv run python -m ternarycnn_retinaface.train \
  --smoke-test \
  --device cuda \
  --log-interval 1 \
  --save checkpoints/smoke.pt
```

### 2. Recommended first real run: R18 at 320 px

This is the practical starting point for checking loss curves, previews,
checkpoint resume, and inference before committing to the larger R50 run:

```bash
uv run python -m ternarycnn_retinaface.train \
  --images data/widerface/WIDER_train/images \
  --annotations data/widerface/train/label.txt \
  --backbone r18 \
  --image-size 320 \
  --fpn-channels 64 \
  --batch-size 8 \
  --epochs 100 \
  --learning-rate 1e-3 \
  --weight-decay 5e-4 \
  --scale-op median \
  --workers 4 \
  --device cuda \
  --log-interval 25 \
  --save-every 1 \
  --preview-count 4 \
  --preview-score-threshold 0.5 \
  --preview-nms-iou 0.4 \
  --preview-dir checkpoints/retinaface-r18-previews \
  --save checkpoints/retinaface-r18.pt \
  --save-best checkpoints/retinaface-r18-best.pt \
  --save-best-ternary checkpoints/retinaface-r18-best-ternary.pt
```

Typical output reports running classification, box, and landmark losses,
images/second, epoch ETA, total-training ETA, learning rate, peak CUDA memory,
preview paths, and checkpoint events.

### 3. Resume the R18 run

Use the same final epoch target and pass the latest training checkpoint to both
`--resume` and `--save`:

```bash
uv run python -m ternarycnn_retinaface.train \
  --images data/widerface/WIDER_train/images \
  --annotations data/widerface/train/label.txt \
  --backbone r18 \
  --image-size 320 \
  --fpn-channels 64 \
  --batch-size 8 \
  --epochs 100 \
  --workers 4 \
  --device cuda \
  --log-interval 25 \
  --save-every 1 \
  --preview-count 4 \
  --preview-dir checkpoints/retinaface-r18-previews \
  --resume checkpoints/retinaface-r18.pt \
  --save checkpoints/retinaface-r18.pt \
  --save-best checkpoints/retinaface-r18-best.pt \
  --save-best-ternary checkpoints/retinaface-r18-best-ternary.pt
```

`--epochs` is the final epoch number, not the number of additional epochs. A
checkpoint saved after epoch 20 with `--epochs 100` continues at epoch 21 and
stops at 100. To extend that run to 150 epochs, change only `--epochs 150`; the
cosine schedule is adjusted to the new final epoch.

Press Ctrl+C at any time to save the latest model, optimizer, scheduler, epoch,
metrics, and RNG state. Resume with the command above. A checkpoint from the
older weights-only format can be used with `--resume OLD.pt --start-epoch N`,
but its optimizer momentum and scheduler state necessarily start fresh.

### 4. Higher-capacity run: R50 at 640 px

R50/640 requires substantially more GPU memory and compute. Start with batch
size 2, then increase it if memory permits:

```bash
uv run python -m ternarycnn_retinaface.train \
  --images data/widerface/WIDER_train/images \
  --annotations data/widerface/train/label.txt \
  --backbone r50 \
  --image-size 640 \
  --fpn-channels 256 \
  --batch-size 2 \
  --epochs 100 \
  --learning-rate 1e-3 \
  --weight-decay 5e-4 \
  --scale-op median \
  --workers 4 \
  --device cuda \
  --log-interval 50 \
  --save-every 1 \
  --preview-count 4 \
  --preview-dir checkpoints/retinaface-r50-previews \
  --save checkpoints/retinaface-r50.pt \
  --save-best checkpoints/retinaface-r50-best.pt \
  --save-best-ternary checkpoints/retinaface-r50-best-ternary.pt
```

### 5. Lower-memory run

Reduce image size, FPN width, and batch size together. This is useful for a
smaller GPU, but small faces will have less input detail:

```bash
uv run python -m ternarycnn_retinaface.train \
  --images data/widerface/WIDER_train/images \
  --annotations data/widerface/train/label.txt \
  --backbone r18 \
  --image-size 256 \
  --fpn-channels 32 \
  --batch-size 4 \
  --epochs 100 \
  --workers 2 \
  --device cuda \
  --log-interval 50 \
  --preview-count 2 \
  --save checkpoints/retinaface-r18-256.pt
```

### Checkpoint and preview outputs

For `--save checkpoints/retinaface-r18.pt`, the default outputs are:

| Output | Purpose |
| --- | --- |
| `retinaface-r18.pt` | Latest atomic checkpoint; use this with `--resume` |
| `retinaface-r18-best.pt` | Lightweight QAT weights from the lowest-loss epoch |
| `retinaface-r18-best-ternary.pt` | Frozen int8 ternary inference weights and scales |
| `retinaface-r18-previews/epoch-NNN/` | Fixed-image visual predictions after each epoch |

`--save-best` and `--save-best-ternary` override the derived best paths.
`--preview-count 0` disables epoch previews. Because validation AP is not yet
part of the training loop, both best artifacts are selected by lowest epoch
training loss, not WIDER FACE validation AP. The ternary file is inference-only
and cannot be passed to `--resume`.

The input pipeline currently resizes images to a square and applies horizontal
flipping. For a production WIDER FACE run, the next useful extension is the
original RetinaFace random square crop and photometric augmentation recipe.

## Inference

```bash
uv run python -m ternarycnn_retinaface.infer checkpoints/retinaface-r50.pt photo.jpg \
  --output prediction.jpg --score-threshold 0.5
```

Model output order is always `(box_deltas, class_logits, landmark_deltas)` with
shapes `[batch, anchors, 4]`, `[batch, anchors, 2]`, and
`[batch, anchors, 10]`.

## Desktop GUI

Launch the Tkinter GUI, choose any resumable, best-QAT, or best-ternary `.pt`
file, choose an image, and press **Predict**:

```bash
uv run python -m ternarycnn_retinaface.gui
```

Paths can also be pre-filled from the command line:

```bash
uv run python -m ternarycnn_retinaface.gui \
  --checkpoint checkpoints/retinaface-r18-best-ternary.pt \
  --image photo.jpg
```

The GUI reads the training image size from new checkpoints, runs prediction in
a background thread, displays boxes/scores/landmarks, and saves the annotated
image. Older best checkpoints without image-size metadata can use the GUI's
manual image-size field.

## Python API

```python
import torch
from ternarycnn_retinaface import BitRetinaFace, RetinaFaceAnchors

model = BitRetinaFace("r18", fpn_channels=64).eval()
images = torch.randn(2, 3, 640, 640)
anchors = RetinaFaceAnchors(((16, 32), (64, 128), (256, 512)), (8, 16, 32))(
    (640, 640), device=images.device
)
box_deltas, class_logits, landmark_deltas = model(images)
assert box_deltas.shape[1] == anchors.shape[0]
```
