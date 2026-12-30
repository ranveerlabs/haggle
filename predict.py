import csv
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from dataset import video_folds
from model import Detector, detect, features


def intervals(mask, duration):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, end in edges.reshape(-1, 2):
        if start < duration:
            yield int(start), duration if end == len(mask) else min(int(end), duration)


def load_detector(checkpoint):
    models = []
    for state in checkpoint['models']:
        model = Detector(len(state['mean']))
        model.load_state_dict(state)
        models.append(model.eval())
    trees = [lgb.Booster(model_str=t) for t in checkpoint['trees']]
    return models, trees, checkpoint['screens']


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    detector = load_detector(torch.load(root / 'detector.pt', map_location='cpu', weights_only=True))
    metadata = root / 'train/train.json'
    if not metadata.exists():
        metadata = root / 'train.json'
    folds = video_folds(json.loads(metadata.read_text())) if metadata.exists() else {}
    demo = {}

    with (
        (root / 'test/videos.csv').open(newline='') as videos,
        np.load(root / 'test/embeddings.npz') as embeddings,
        (root / 'predictions.csv').open('w', newline='') as output,
    ):
        writer = csv.writer(output)
        writer.writerow(['id', 'start', 'end'])
        for row in csv.DictReader(videos):
            video = row['id']
            x = torch.from_numpy(embeddings[video]).float()
            if not len(x):
                continue
            if video in folds and not demo:
                checkpoints = torch.load(root / 'folds.pt', map_location='cpu', weights_only=True)
                demo = {i: load_detector(state) for i, state in enumerate(checkpoints)}
            selected = demo.get(folds.get(video), detector)
            mask = detect(*selected, features(x))
            duration = float(row.get('duration') or len(x))
            for start, end in intervals(mask, duration):
                writer.writerow([video, start, end])


if __name__ == '__main__':
    main()

