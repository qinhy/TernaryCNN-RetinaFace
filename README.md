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
  --val-images data/widerface/WIDER_val/images \
  --val-annotations data/widerface/val/label.txt \
  --backbone r18 \
  --image-size 320 \
  --fpn-channels 64 \
  --batch-size 8 \
  --val-batch-size 8 \
  --epochs 100 \
  --learning-rate 1e-3 \
  --weight-decay 5e-4 \
  --scale-op median \
  --workers 4 \
  --device cuda \
  --log-interval 25 \
  --validate-every 1 \
  --val-log-interval 100 \
  --val-score-threshold 0.02 \
  --val-nms-iou 0.4 \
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
QAT and ternary validation loss/AP@0.5, preview paths, and checkpoint events.

### 3. Resume the R18 run

Use the same final epoch target and pass the latest training checkpoint to both
`--resume` and `--save`:

```bash
uv run python -m ternarycnn_retinaface.train \
  --images data/widerface/WIDER_train/images \
  --annotations data/widerface/train/label.txt \
  --val-images data/widerface/WIDER_val/images \
  --val-annotations data/widerface/val/label.txt \
  --backbone r18 \
  --image-size 320 \
  --fpn-channels 64 \
  --batch-size 8 \
  --val-batch-size 8 \
  --epochs 100 \
  --workers 4 \
  --device cuda \
  --log-interval 25 \
  --validate-every 1 \
  --val-log-interval 100 \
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
  --val-images data/widerface/WIDER_val/images \
  --val-annotations data/widerface/val/label.txt \
  --backbone r50 \
  --image-size 640 \
  --fpn-channels 256 \
  --batch-size 2 \
  --val-batch-size 2 \
  --epochs 100 \
  --learning-rate 1e-3 \
  --weight-decay 5e-4 \
  --scale-op median \
  --workers 4 \
  --device cuda \
  --log-interval 50 \
  --validate-every 1 \
  --val-log-interval 100 \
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
  --val-images data/widerface/WIDER_val/images \
  --val-annotations data/widerface/val/label.txt \
  --backbone r18 \
  --image-size 256 \
  --fpn-channels 32 \
  --batch-size 4 \
  --val-batch-size 4 \
  --epochs 100 \
  --workers 2 \
  --device cuda \
  --log-interval 50 \
  --validate-every 1 \
  --preview-count 2 \
  --save checkpoints/retinaface-r18-256.pt
```

### Checkpoint and preview outputs

For `--save checkpoints/retinaface-r18.pt`, the default outputs are:

| Output | Purpose |
| --- | --- |
| `retinaface-r18.pt` | Latest atomic checkpoint; use this with `--resume` |
| `retinaface-r18-best.pt` | QAT weights from the highest QAT validation AP@0.5 |
| `retinaface-r18-best-ternary.pt` | Frozen int8 weights from the highest ternary validation AP@0.5 |
| `retinaface-r18-previews/epoch-NNN/` | Fixed-image visual predictions after each epoch |

`--save-best` and `--save-best-ternary` override the derived best paths.
`--preview-count 0` disables epoch previews. QAT and ternary best AP values are
tracked independently because quantization can change their rankings. The
ternary file is inference-only and cannot be passed to `--resume`.

### Validation cost and controls

Every validation epoch runs the complete 3,226-image WIDER validation split
twice: first with the live QAT model, then with a frozen ternary clone. This is
deliberately thorough but can add substantial time. Useful controls are:

- `--validate-every 1`: validate after every epoch (default);
- `--validate-every 5`: validate every fifth epoch and at the final epoch;
- `--validate-every 0`: disable validation and fall back to training-loss best
  selection;
- `--val-batch-size N`: tune validation memory independently from training;
- `--val-log-interval N`: control validation progress output;
- `--val-score-threshold 0.02`: retain low-confidence predictions for AP;
- `--val-nms-iou 0.4`: NMS threshold used for AP evaluation.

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

## Training example
![alt text](./assert/ChatGPTImage16_02_44-prediction.jpg)

Above prediction was made by ternary model(AP@0.5=0.3540) that trained of followig command:

```bash
  uv run python -m ternarycnn_retinaface.train \
    --images data/widerface/WIDER_train/images \
    --annotations data/widerface/train/label.txt \
    --val-images data/widerface/WIDER_val/images \
    --val-annotations data/widerface/val/label.txt \
    --backbone r18 \
    --image-size 320 \
    --fpn-channels 64 \
    --batch-size 8 \
    --val-batch-size 8 \
    --epochs 100 \
    --workers 4 \
    --device cuda \
    --log-interval 25 \
    --validate-every 1 \
    --val-log-interval 100 \
    --val-score-threshold 0.02 \
    --val-nms-iou 0.4 \
    --save-every 1 \
    --resume checkpoints/retinaface-r18.pt \
    --save checkpoints/retinaface-r18.pt \
    --save-best checkpoints/retinaface-r18-best.pt \
    --save-best-ternary checkpoints/retinaface-r18-best-ternary.pt
```

Following is the verbose output:

```text
device=cuda backbone=r18 images=12880 batches=1610 anchors=4200 parameters=11,788,640 trainable=11,788,640
validation images=3226 batches=404 every=1 epoch(s) selection_metric=AP@0.5
epoch_previews count=4 directory=checkpoints\retinaface-r18-previews score_threshold=0.50
checkpoints last=checkpoints\retinaface-r18.pt best=checkpoints\retinaface-r18-best.pt best_ternary=checkpoints\retinaface-r18-best-ternary.pt selection_metric=val_ap50
...
starting epoch=009/100 lr=0.000984292
epoch=009/100 batch=0001/1610 images=00008/12880 loss=7.2161 cls=1.5433 box=2.3694 landmark=3.3033 speed=0.5img/s eta=6h47m02s gpu_mem=0.79GiB
epoch=009/100 batch=0025/1610 images=00200/12880 loss=6.7056 cls=1.5857 box=2.4610 landmark=2.6590 speed=11.2img/s eta=18m54s gpu_mem=0.79GiB
...
validation=ternary epoch=054/100 batch=0404/0404 images=3226/3226 loss=4.9259 speed=86.0img/s eta=0s
validation=ternary computing AP@0.5 from 3226 images
validated ternary epoch=54 loss=4.9259 cls=2.1708 box=2.7551 landmark=0.0000 AP@0.5=0.3540 time=00:00:40
saved epoch previews count=4 directory=checkpoints\retinaface-r18-previews\epoch-054 time=00:00:00
saved resumable checkpoint checkpoints\retinaface-r18.pt after epoch=54
```