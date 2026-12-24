# Haggle · Caught Slacking

This project predicts when a coding timelapse drifts away from the project. It uses the [competition's CLIP embeddings](https://haggle.hackclub.com/competitions/caught-slacking/data/), one 512-value vector per second. The model runs offline on CPU.

## Predict

The runner provides PyTorch and NumPy. In a fresh Python environment, install the two dependencies with `python -m pip install -r requirements.txt`. The trained weights are in `detector.pt`.

Place the runner inputs next to `predict.py` in this layout.

```text
test/
  videos.csv       id,duration
  embeddings.npz   one array per video ID
```

Run `python predict.py`. It writes `predictions.csv` with columns `id,start,end`. Each row is one unfocused interval in seconds. Adjacent flagged seconds are joined and the last interval is clipped to the video duration. Videos with no flagged seconds have no rows.

## How it works

For each second, the detector compares the screen with the average screen in that video and with nearby frames. It also measures how often a similar screen appears elsewhere in the video. A small temporal convolution combines these cues to classify each second.

A still screen can indicate a long pause, but someone reading code can look similar. Brief distractions that resemble normal app switches are particularly hard to catch.

## Train and evaluate

Download the two training files from the competition and put them in `train/`. Keep them local. Run `python train.py` to fit the detector and replace `detector.pt`.

The split uses participant IDs so a person appears in only one group. The model learns from 255 people, uses 85 to pick the checkpoint and probability threshold, and holds out 84 for the final local score. Fractional labels record how much of each second was marked unfocused. The [global duration F1](https://haggle.hackclub.com/competitions/caught-slacking/) is twice the correctly flagged time divided by the sum of actual and predicted unfocused time.

The first version trained a transformer one video at a time. It often predicted no unfocused time. Mixing clips from different videos, giving more weight to unfocused seconds, and adding screen-change features improved detection.

Codex assisted with implementation, experiments, and documentation.
