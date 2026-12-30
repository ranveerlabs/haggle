import sys

import lightgbm as lgb
import numpy as np
import torch
from scipy.linalg import eigh
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dataset import get_data, training_rows
from model import Detector, detect, features, motion_features, velocity


def prepare():
    groups = [[] for _ in range(5)]
    people = np.unique([r['person'] for r in training_rows()], return_inverse=True)[1]
    for index, (group, x, labels, actual, duration) in enumerate(get_data()):
        z = features(torch.from_numpy(x).float()) if len(x) else None
        groups[group].append((z, torch.from_numpy(labels), actual, duration, index, people[index]))
    return groups


def fit_cnn(videos, values, balanced):
    torch.manual_seed(42)
    model = Detector(values.shape[1])
    std, mean = torch.std_mean(values[::8] if balanced else values, dim=0)
    model.mean.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-6))
    model.scale[1024:] /= 1.5 if balanced else 2
    if balanced:
        model.projection[-1].p = 0.35

    size = 24 if balanced else 32
    clips, labels, weights = [], [], []
    for x, y, seconds in videos:
        clips.extend(model.normalize(x).split(size))
        parts = y.split(size)
        labels.extend(parts)
        weights.extend([(1 + max(seconds - 5, 0) / 15) ** -0.45] * len(parts))
    x = pad_sequence(clips, batch_first=True)
    y = pad_sequence(labels, batch_first=True)
    weights = torch.tensor(weights)
    positive = torch.tensor(6. if balanced else 5.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for _ in range(2 if balanced else 1):
        for i in torch.randperm(len(x)).split(96):
            batch, target = x[i], y[i]
            if balanced:
                if torch.rand(1) < 0.5:
                    batch, target = batch.flip(1), target.flip(1)
                batch = F.dropout(batch, 0.08)
            width, overlap = target.unbind(-1)
            logits = model(batch, width > 0)
            loss = F.binary_cross_entropy_with_logits(
                logits, overlap / width.clamp_min(1e-6), pos_weight=positive,
                weight=width * weights[i, None] if balanced else width, reduction='sum'
            ) / width.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def fit_trees(videos):
    frames, pauses, totals = [], [], []
    for x, y, _ in videos:
        data, runs, blocks = motion_features(x, 0.02)
        frames.append(data)
        pauses.extend(blocks)
        totals.extend(y[start:end].double().sum(0) for start, end in runs)

    params = dict(objective='cross_entropy', num_threads=1, verbosity=-1, lambda_l2=4)
    width, overlap = torch.cat([y for _, y, _ in videos]).numpy().T
    frames = np.concatenate(frames)
    weights = width / frames[:, 28].clip(min=1) ** 0.45
    data = lgb.Dataset(frames, label=overlap / width, weight=weights)
    frame_model = lgb.train(dict(params, learning_rate=0.08, num_leaves=15, min_data_in_leaf=65,
                                 feature_fraction=0.75), data, num_boost_round=40)

    width, overlap = torch.stack(totals).numpy().T
    data = lgb.Dataset(np.stack(pauses), label=overlap / width)
    pause_model = lgb.train(dict(params, learning_rate=0.06, num_leaves=7, min_data_in_leaf=30,
                                 feature_fraction=0.7), data, num_boost_round=60)
    return (frame_model, pause_model), torch.from_numpy(frames[:, 28] == 0)


def centers(x, count):
    rng = torch.Generator().manual_seed(42)
    means = x[torch.randperm(len(x), generator=rng)[:count]]
    for _ in range(6):
        cluster = (x @ means.T).argmax(1)
        means = F.normalize(torch.zeros_like(means).index_add_(0, cluster, x))
    return means[torch.bincount(cluster, minlength=len(means)) >= 3]


def fit_screens(x, moving, fraction):
    sample = x[::4].double()
    _, axes = torch.linalg.eigh(sample.T @ sample)
    basis = axes[:, :8]
    power = (sample @ basis).square().sum(1).mean()
    result = {'basis': (basis / power.clamp_min(1e-12).sqrt()).float()}

    positive = x[moving & (fraction > 0.75)]
    negative = x[fraction == 0][::6]
    focused = x[moving & (fraction == 0)][::8]
    if min(len(positive), len(negative), len(focused)) < 3:
        return result
    projection = axes[:, -96:].float().contiguous()
    off = centers(F.normalize(positive @ projection), 256)
    on = centers(F.normalize(negative @ projection), 768)
    if not len(off) or not len(on):
        return result

    active = moving & (fraction > 0.05)
    samples = torch.cat([x[active], focused - focused.mean(0)])
    direction = torch.linalg.solve(samples.T @ samples + 100 * torch.eye(512),
                                   x[active].T @ fraction[active])
    direction /= (negative @ direction).std().clamp_min(1e-6)
    result.update(projection=projection, off=off, on=on, direction=direction)
    return result


def fit_velocity(deltas, fractions, people):
    def covariance(mask, stride):
        ids = np.flatnonzero(mask)[::stride]
        weights = np.bincount(people[ids])[people[ids]] ** -0.6
        x = deltas[ids] * np.sqrt(weights / weights.sum())[:, None]
        return x.T @ x + np.eye(512) * 0.0004

    off = covariance((fractions > 0.6).all(1), 1)
    on = covariance((fractions == 0).all(1), 5)
    axes = eigh(off, on, subset_by_index=[488, 511])[1]
    return torch.tensor(axes, dtype=torch.float32)


def fit(videos):
    fractions = []
    videos = [v for v in videos if v[0] is not None]
    samples = [v[:3] for v in videos]
    trees, moving = fit_trees(samples)
    motion = moving.split([len(v[0]) for v in videos])
    changes = []
    for (x, y, seconds, duration, index, person), active in zip(videos, motion):
        width, overlap = y.double().T
        if duration > len(x):
            width[-1] += duration - len(x)
            overlap[-1] += seconds - overlap.sum()
        fraction = (overlap / width).float()
        fractions.append(fraction)
        ids, delta = velocity(x, active.numpy())
        if len(ids):
            pair = torch.stack([fraction[ids], fraction[ids - 5]], dim=1)
            changes.append((index, delta, pair, np.full(len(ids), person)))
    values = torch.cat([x for x, _, _ in samples])
    models = [fit_cnn(samples, values, balanced) for balanced in (False, True)]
    screens = fit_screens(values[:, :512] - models[0].mean[:512], moving, torch.cat(fractions))
    if changes:
        _, deltas, pairs, people = zip(*sorted(changes))
        screens['velocity'] = fit_velocity(np.concatenate(deltas), np.concatenate(pairs), np.concatenate(people))
    return models, trees, screens


def checkpoint(models, trees, screens):
    return {
        'models': [m.state_dict() for m in models],
        'trees': [t.model_to_string() for t in trees],
        'screens': screens
    }


def evaluate(models, trees, screens, videos):
    found = predicted = actual = 0.
    for x, labels, seconds, duration, *_ in videos:
        actual += seconds
        if x is not None:
            flagged = detect(models, trees, screens, x)
            width, overlap = labels[flagged].double().sum(0).tolist()
            found += overlap
            predicted += width
            if flagged[-1] and duration > len(x):
                predicted += duration - len(x)
                found += max(0, seconds - labels[:, 1].double().sum().item())
    return np.array([found, predicted - found, actual - found])


def report(name, totals):
    tp, fp, fn = totals
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 1.
    print(f'{name} F1={f1:.4f}  TP={tp:.1f}s  FP={fp:.1f}s  FN={fn:.1f}s', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    groups = prepare()
    held_out = groups.pop()
    if '--cv' in sys.argv:
        totals = np.zeros(3)
        checkpoints = []
        for i, validation in enumerate(groups):
            train = [v for j, group in enumerate(groups) if j != i for v in group]
            detector = fit(train)
            checkpoints.append(checkpoint(*detector))
            result = evaluate(*detector, validation)
            report(f'Fold {i + 1}', result)
            totals += result
        report('Combined', totals)
        torch.save(checkpoints, 'folds.pt')
    else:
        detector = fit([v for group in groups for v in group])
        torch.save(checkpoint(*detector), 'detector.pt')
        report('Final held-out', evaluate(*detector, held_out))

