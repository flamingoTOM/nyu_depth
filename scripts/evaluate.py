import argparse
import csv
import json
import numpy as np
import torch
from src.depth_estimation.experiment import CACHE, DEVICE, OUT, arrays, evaluate, metrics, network, run_folder

def main():
    torch.set_num_threads(6)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "resnet_unet"], default="unet")
    name = parser.parse_args().model
    folder = run_folder(name)
    model = network(name)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location=DEVICE))
    x, y, names = arrays("holdout")
    results, predictions = evaluate(model, x, y)
    y = y.cpu().numpy()[:, 0]
    mean = json.loads((CACHE / "statistics.json").read_text())["train"]["mean"]
    baseline = metrics(np.full(y.shape, mean, dtype=np.float32), y)
    # A spatial prior makes a stronger comparison than a single scalar.
    _, labels, _ = arrays("train")
    labels = labels.cpu().numpy()[:,0]
    counts = (labels > 0).sum(axis=0)
    prior = np.divide(labels.sum(axis=0), counts, out=np.full(counts.shape, mean), where=counts>0)
    spatial = metrics(np.broadcast_to(prior, y.shape), y)
    bins = {}
    for lo, hi in [(1,64),(65,128),(129,192),(193,255)]:
        bins[f"{lo}–{hi}"] = metrics(predictions, y, (y >= lo) & (y <= hi))
    report = dict(unet=results, constant=baseline, spatial=spatial, bins=bins)
    (folder / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (folder / "per_image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", *results])
        writer.writeheader()
        for name, p, t in zip(names, predictions, y):
            writer.writerow({"id":name, **metrics(p, t)})
    np.save(folder / "holdout_predictions.npy", predictions)
    print(report)

if __name__ == "__main__":
    main()
