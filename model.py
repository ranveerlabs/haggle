from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


activities = torch.from_numpy(np.load(Path(__file__).with_name('activities.npy')))
work = activities[:-1]
game_editor = activities[3]
printer = activities[-1]


def features(x):
    n = len(x)
    i = torch.arange(n)
    z = F.normalize(x)
    distance = (1 - z @ z.T).clamp_min(0)
    gap = (i[:, None] - i).abs()
    motion = [distance.mean(1), distance.amax(1)]
    for lag in (1, 2, 4, 8, 16):
        before = (i - lag).clamp_min(0)
        after = (i + lag).clamp_max(n - 1)
        motion.extend([distance[i, before], distance[i, after], distance[before, after],
                       distance.masked_fill(gap < lag, 1).amin(1)])
    for limit in (0.0001, 0.01, 0.1):
        similar = distance < limit
        motion.extend([similar.sum(1), similar.float().mean(1)])
    changes = torch.stack(motion, dim=1).clamp_min(1e-6).log()
    return torch.cat([x, x - x.mean(0), changes], dim=1)


def still_intervals(still):
    runs = np.flatnonzero(np.diff(np.r_[False, still, False])).reshape(-1, 2)
    runs[:, 1] += 1
    return runs[runs[:, 1] - runs[:, 0] >= 3]


def motion_features(x, threshold):
    changes = x[:, 1024:].numpy()
    step = changes[1:, 2]
    still = step < np.log(threshold)
    still[1:-1] |= still[:-2] & still[2:] & (step[1:-1] < np.log(0.12))
    runs = still_intervals(still)
    lengths = runs[:, 1] - runs[:, 0]

    context = np.zeros((len(x), 32), dtype=np.float32)
    pauses = []
    for start, end in runs:
        block = changes[start:end]
        length = end - start
        context[start:end, :4] = length, length / len(x), length / lengths.sum(), length / lengths.max()
        context[start:end, 4:] = block.mean(0)
        pauses.append(np.concatenate([context[start], block.min(0), block.max(0)]))
    return np.column_stack([changes, context]), runs, pauses


def velocity(x, moving):
    ids = np.flatnonzero(moving[5:] & (x[5:, 1026].numpy() > np.log(0.0001))) + 5
    delta = F.normalize(x[ids, :512] - x[ids - 5, :512], eps=0.0001)
    return ids, delta


class Detector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.projection = nn.Sequential(
            nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25)
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 64, 5, padding=2)
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x, valid):
        h = self.projection(x) * valid.unsqueeze(-1)
        h = h + self.temporal(h.transpose(-1, -2)).transpose(-1, -2)
        return self.head(h).squeeze(-1)

    def normalize(self, x):
        return ((x - self.mean) / self.scale).clamp(-6, 6)


@torch.inference_mode()
def detect(models, trees, reference, x):
    if (x[:, :512].sum(0) @ printer) > 0.34 * (len(x) + 2):
        return np.ones(len(x), dtype=bool)
    valid = torch.ones(len(x))
    visual = torch.stack([m(m.normalize(x), valid).sigmoid() for m in models]).mean(0)
    screens = F.normalize(x[:, :512])
    similarity = screens @ screens.T
    similar = (similarity > 0.93).float()
    average = (similar @ visual) / similar.sum(1).clamp_min(1)
    visual = torch.lerp(visual, average, 0.6).numpy()
    frames, still_runs, _ = motion_features(x, 0.02)
    _, runs, pauses = motion_features(x, 0.06)
    motion = trees[0].predict(frames, num_threads=1)
    if pauses:
        scores = trees[1].predict(np.stack(pauses), num_threads=1)
        for (start, end), score in zip(runs, scores):
            motion[start:end] += score
    score = visual / (3 - 2 * visual) / 2 + motion / 4
    smoothed = np.convolve(np.pad(score, (2, 1), mode='edge'), [1, 2, 2, 1], mode='valid') / 6
    centered = x[:, :512] - models[0].mean[:512]
    residual = centered @ reference['basis']
    log_power = residual.square().sum(1).clamp_min(1e-6).log()
    novelty = (log_power.sum() / (len(x) + 2)).exp().item()
    moving = frames[:, 28] == 0
    spread = similarity.std(correction=0).item()
    smoothed[~moving] += np.clip(2 * (spread - 0.19), 0, 0.1)
    smoothed[moving] += np.clip(0.04 * (novelty - 2), 0, 0.23)
    if 'projection' in reference and moving.any():
        active = centered[moving]
        projected = F.normalize(active @ reference['projection'])

        def nearest(centers):
            return (projected @ centers.T).topk(min(5, len(centers))).values.mean(1)

        contrast = nearest(reference['off']) - nearest(reference['on'])
        boost = 1.5 * contrast + 0.025 * (active @ reference['direction']) - 0.09
        smoothed[moving] += boost.clamp_min(0).numpy()
    flagged = smoothed >= 0.25
    edges = np.flatnonzero(np.diff(np.r_[False, flagged, False]))
    intervals = edges.reshape(-1, 2)
    for start, end in intervals:
        if end - start <= 10 and not moving[start:end].any() and smoothed[start:end].max() < 0.28:
            flagged[start:end] = False
    repeats = frames[~flagged, 22]
    threshold = min(0.5, 0.15 + 0.75 * repeats.mean()) if len(repeats) else 0
    for start, end in intervals:
        if not flagged[start] or moving[start:end].mean() >= 0.5:
            continue
        screen = x[start:end, :512].mean(0)
        margin = (work @ screen).max() - game_editor @ screen
        if smoothed[start:end].mean() < threshold or margin > 0.065:
            flagged[start:end] = False
    quiet = frames[:, 2] < np.log(0.01)
    quiet[0] = False
    total = quiet.sum()
    for start, end in still_runs:
        outside = (total - quiet[start:end].sum()) / (len(x) - (end - start) + 2)
        if outside > 0.45 + smoothed[start:end].mean():
            flagged[start:end] = False
    step = frames[:, 2]
    for start, end in still_intervals(step[1:] < np.log(0.001)):
        if start == 0 or end == len(x):
            continue
        if min(step[start], step[end]) > np.log(0.1) and smoothed[start:end].mean() < 0.3:
            flagged[start:end] = False
    edges = np.flatnonzero(np.diff(np.r_[False, flagged, False]))
    for start, end in edges.reshape(-1, 2):
        if start == 0 or end == len(x):
            continue
        confidence = smoothed[start:end].mean()
        if moving[start:end].mean() >= 0.5:
            context = similarity[max(0, start - 12):start, end:end + 12].flatten()
            matches = context.topk(min(3, len(context))).values
            weak_transition = moving.all() and max(step[start], step[end]) < np.log(0.25)
            if weak_transition or matches.mean().item() > 0.89 + 0.1 * confidence:
                flagged[start:end] = False
        else:
            context = similarity[max(0, start - 7):start, end:end + 7].flip(0)
            contrast = (context.diagonal().mean() - context.mean()).item()
            drift = screens[end - 1] - screens[start]
            after = screens[end:end + 4].mean(0) - screens[end - 1]
            alignment = F.cosine_similarity(drift, after, dim=0).item()
            if confidence + 5 * contrast < 0.2 or alignment > 0.5 * confidence:
                flagged[start:end] = False
    if 'velocity' in reference and (flagged & moving).any():
        ids, delta = velocity(x, moving)
        power = (delta @ reference['velocity']).square().mean(1).numpy()
        active = np.zeros((len(x), 2))
        active[ids, 0] = 1
        active[ids, 1] = power
        sums = np.vstack([np.zeros(2), active.cumsum(0)])
        t = np.arange(len(x))
        left, right = (t - 30).clip(min=0), (t + 31).clip(max=len(x))
        count, energy = (sums[right] - sums[left]).T
        focused = (count > 0.35 * (right - left)) & (energy < 0.7 * count)
        flagged[moving & focused & (smoothed < 0.5)] = False
    return flagged
