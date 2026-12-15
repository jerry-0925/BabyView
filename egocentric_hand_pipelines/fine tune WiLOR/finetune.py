"""Fine-tune WiLoR's original PoseModel for boxes; no keypoint supervision invented."""
import argparse
import json
from pathlib import Path
import shutil


def prepare(source, output, names, shape):
    import yaml
    original = yaml.safe_load((source / 'data.yaml').read_text())['names']
    original = dict(enumerate(original)) if isinstance(original, list) else original
    mapping = {}
    for index, name in original.items():
        side = 'left' if name in ('myleft', 'yourleft') else 'right' if name in ('myright', 'yourright') else None
        if side is None:
            raise ValueError(f'Unsupported source class: {name}')
        mapping[int(index)] = next(i for i, n in names.items() if n.lower() == side)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split in ('train', 'valid', 'test'):
        images = output / split / 'images'
        labels = output / split / 'labels'
        images.mkdir(parents=True)
        labels.mkdir()
        counts[split] = 0
        for image in sorted((source / split / 'images').glob('*')):
            if image.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            label = source / split / 'labels' / (image.stem + '.txt')
            if not label.exists():
                raise ValueError(f'Missing label: {label}')
            rows = []
            for line in label.read_text().splitlines():
                values = line.split()
                if len(values) != 5 or not all(0 <= float(x) <= 1 for x in values[1:]):
                    raise ValueError(f'Invalid box in {label}')
                rows.append(' '.join([str(mapping[int(values[0])]), *values[1:], *(['0'] * (shape[0]*shape[1]))]))
            shutil.copy2(image, images / image.name)
            (labels / label.name).write_text('\n'.join(rows) + '\n')
            counts[split] += 1
        assert counts[split] > 0, f'Empty split: {split}'
    config = dict(path=str(output.resolve()), train='train/images', val='valid/images', test='test/images', names=names, kpt_shape=shape)
    (output / 'data.yaml').write_text(yaml.safe_dump(config))
    print(json.dumps(counts))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'train', 'val'])
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--device', default='mps')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--name', default='wilor_boxes')
    a = p.parse_args()
    if not a.weights.is_file():
        p.error('Download the original detector.pt first.')
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    assert model.task == 'pose', model.task
    assert set(n.lower() for n in model.names.values()) == {'left', 'right'}, model.names
    if a.mode == 'prepare':
        if a.source is None:
            p.error('--source is required for prepare')
        prepare(a.source, a.data, model.names, list(model.model.model[-1].kpt_shape))
    elif a.mode == 'train':
        model.train(data=str(a.data), device=a.device, epochs=a.epochs, imgsz=640, batch=4,
                    workers=0, optimizer='AdamW', lr0=0.0001, freeze=10,
                    pose=0.0, kobj=0.0, fliplr=0.0, flipud=0.0, mosaic=0.0,
                    degrees=10, translate=0.1, scale=0.3, seed=42,
                    project='runs/wilor', name=a.name, exist_ok=False)
    else:
        model.val(data=str(a.data), device=a.device, imgsz=640, batch=4, workers=0,
                  project='runs/wilor', name=a.name, plots=True)
