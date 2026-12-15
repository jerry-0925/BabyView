# WiLoR detector experiments

Run from this directory. The original checkpoint is a PyTorch Ultralytics PoseModel. This workflow fine-tunes its box/class predictions, not the WiLoR 3D reconstructor or the ownership model. Left/right means anatomical side; self/other remains a separate model.

## Setup and executable training

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics==8.4.175 pyyaml
curl -fL https://huggingface.co/rolpotamias/WiLoR/resolve/main/detector.pt -o detector.pt
python finetune.py prepare --weights detector.pt --source '/Users/jerrychen/Documents/Stanford/pose_estimation_BabyView/EgoHands Public.v1-specific.yolov11' --data egohands_sides
python finetune.py val --weights detector.pt --data egohands_sides/data.yaml --name baseline
python finetune.py train --weights detector.pt --data egohands_sides/data.yaml --epochs 1 --name smoke
python finetune.py train --weights detector.pt --data egohands_sides/data.yaml --epochs 30 --name adaptation
python finetune.py val --weights runs/wilor/adaptation/weights/best.pt --data egohands_sides/data.yaml --name adapted
```

Replace the source path with your four-class EgoHands export. The script reads class IDs from the loaded checkpoint rather than assuming left/right order. Uses MPS; pass `--device cpu` if unavailable. Keep downloaded checkpoints and datasets out of Git. Output folders must be new.

EgoHands supplies boxes, not joint annotations. Preparation writes zero-visibility placeholder joints with the checkpoint's actual shape. Training explicitly sets both pose and keypoint-objectness loss weights to zero. These placeholders are NOT ground truth joints. Only box/class metrics are meaningful; ignore reported pose metrics and do not deploy the resulting keypoints as validated estimates. Disable horizontal flips because flipping an image requires swapping left/right classes, which standard augmentation does not do. The original pose architecture is retained, with the first ten layers frozen and a small learning rate. This is box-only adaptation of the original model, not a newly initialized detector.

Before drawing scientific conclusions, split by original video/session, not adjacent frames. The provided Roboflow train/valid/test split is preserved for a smoke run but has NOT been audited for sequence leakage. Rebuild those splits by sequence before selecting a model. Keep test sequences untouched until final evaluation. Compare box precision/recall and mAP50–95, then rerun the same videos with unchanged ownership settings. Review false positives, partial hands, small hands and motion blur separately. Improvement on adult EgoHands does not establish improvement on BabyView.

## Status and interpretation

| Threshold | Observations | Fresh ownership matches | Unknown |
|---|---:|---:|---:|
| 0.20 | 1207 | 611 | 293 |
| 0.35 | 1118 | 609 | 202 |
| 0.50 | 1041 | 600 | 149 |

Each row covers the same full 654-frame clip. Higher thresholds reduce unknowns by discarding detections; that is not evidence of improved ownership accuracy. New runs took approximately 28 seconds each. See `three_threshold_report/report.html` for distribution and stability diagnostics.

Full 654-frame owl-clip inference was run using the installed MLX detector. The 0.35 baseline already existed. Lowering to 0.20 increased observations from 1,118 to 1,207, while fresh ownership matches changed from 609 to 611 and unknown observations rose from 202 to 293. This does not establish better recall: no labeled video ground truth is available. Keep 0.35 provisionally rather than choosing the threshold with the most detections.

The original PyTorch weights could not be downloaded in this session: the model endpoint failed to connect and the official Space endpoint returned HTTP 403. Therefore the training/load/validation commands above remain unverified end to end; no fine-tuned model is claimed. The conversion logic is separately smoke-tested. If downloading fails locally, obtain detector.pt via the official model page and place it here before running preparation.

Sources:
- https://github.com/rolpotamias/WiLoR
- https://huggingface.co/rolpotamias/WiLoR/blob/main/detector.pt
- https://github.com/ultralytics/ultralytics/blob/main/docs/en/modes/train.md
