# haggle

predict unfocused intervals in coding timelapse videos from clip embeddings. inference runs locally on cpu.

## predict

install dependencies with `python -m pip install -r requirements.txt`. provide inputs as follows:

```text
train/train.json
test/videos.csv
test/embeddings.npz
```

run `python predict.py`. it writes `predictions.csv` with columns `id,start,end`, in seconds. for the demo, `train.json` selects participant-excluded checkpoints. for new videos, provide test files and `detector.pt`.

## train

run `python train.py --cv` to create `folds.pt`, or `python train.py` to create `detector.pt`. the model combines a temporal convolution with lightgbm screen-change features. local results are in [results.png](results.png).
