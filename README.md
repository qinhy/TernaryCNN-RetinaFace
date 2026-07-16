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
uv run train-retinaface --smoke-test --save checkpoints/smoke.pt
```

## WIDER FACE labels

The data reader accepts the commonly used RetinaFace label format:

```text
# 0--Parade/0_Parade_marchingband_1_849.jpg
x y width height x1 y1 x2 y2 x3 y3 x4 y4 x5 y5 blur expression illumination invalid occlusion pose
```

Coordinates are converted to normalized values. Invalid boxes are discarded;
missing landmarks are encoded as `-1` and omitted from landmark loss.

Example training command:

```bash
uv run train-retinaface \
  --images data/WIDER_train/images \
  --annotations data/wider_face_train_bbx_gt/label.txt \
  --backbone r50 --image-size 640 --batch-size 8 --epochs 100 \
  --save checkpoints/retinaface-r50.pt
```

The input pipeline currently resizes images to a square and applies horizontal
flipping. For a production WIDER FACE run, the next useful extension is the
original RetinaFace random square crop and photometric augmentation recipe.

## Inference

```bash
uv run infer-retinaface checkpoints/retinaface-r50.pt photo.jpg \
  --output prediction.jpg --score-threshold 0.5
```

Model output order is always `(box_deltas, class_logits, landmark_deltas)` with
shapes `[batch, anchors, 4]`, `[batch, anchors, 2]`, and
`[batch, anchors, 10]`.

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
