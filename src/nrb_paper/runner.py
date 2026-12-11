from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from .data import loaders
from .metrics import nrb, paired_stats, summary
from .models import build_model


def _evaluate(model, loader, device):
    model.eval(); correct = total = 0
    with torch.inference_mode():
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item(); total += len(y)
    return correct / total


def train(name, cfg, train_loader, val_loader, device, out):
    torch.manual_seed(cfg["seed"])
    model = build_model(name).to(device)
    optimizer, loss_fn = AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]), nn.CrossEntropyLoss()
    best, stale, history = -1.0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); total = seen = 0
        for x, y in tqdm(train_loader, desc=f"{name} {epoch}/{cfg['epochs']}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
            total += loss.detach().item() * len(y); seen += len(y)
        val_acc = _evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total / seen, "val_accuracy": val_acc})
        print(f"{name}: epoch={epoch} train_loss={total/seen:.4f} val_accuracy={val_acc:.4f}")
        if val_acc > best:
            best, stale = val_acc, 0
            torch.save({"model": name, "state_dict": model.state_dict(), "best_val_accuracy": best, "config": cfg}, out / f"{name}.pt")
        else:
            stale += 1
            if stale >= cfg["patience"]: break
    (out / f"{name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model


@torch.inference_mode()
def regional_scores(model, loader, device, alpha):
    model.eval(); rows = []; offset = 0
    for x, y in tqdm(loader, desc=f"SBI alpha={alpha:.2f}"):
        x = x.to(device, non_blocking=True); probs = model(x).softmax(1); pred = probs.argmax(1); base = probs.gather(1, pred[:, None]).squeeze(1)
        band = max(1, round(x.shape[-2] * alpha)); top, bottom = x.clone(), x.clone()
        # Zero in normalized CIFAR space means each channel's dataset mean.
        top[:, :, :band, :] = 0; bottom[:, :, -band:, :] = 0
        top_conf = model(top).softmax(1).gather(1, pred[:, None]).squeeze(1)
        bottom_conf = model(bottom).softmax(1).gather(1, pred[:, None]).squeeze(1)
        for i in range(len(y)):
            h, f = abs(float(base[i]-top_conf[i])), abs(float(base[i]-bottom_conf[i]))
            rows.append({"sample_index": offset + i, "label": int(y[i]), "predicted": int(pred[i]), "top_sbi": h, "bottom_sbi": f, "nrb": float(nrb(np.array([h]), np.array([f]))[0])})
        offset += len(y)
    return pd.DataFrame(rows)


def _load_checkpoint(name, out, device):
    checkpoint = torch.load(out / f"{name}.pt", map_location=device, weights_only=False)
    model = build_model(name).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def _plot(table, path, title, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, group in table.groupby("model"):
        group = group.sort_values("alpha")
        yerr = None
        if {"ci_low", "ci_high"}.issubset(group.columns):
            yerr = np.vstack((group.mean_nrb - group.ci_low, group.ci_high - group.mean_nrb))
        ax.errorbar(group.alpha, group.mean_nrb, yerr=yerr, marker="o", capsize=3, label=name)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(xlabel="Mask ratio α", ylabel=ylabel, title=title)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def run(cfg, analyze_only=False):
    device = torch.device("cuda" if cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    if cfg["device"] == "cuda" and device.type != "cuda": raise RuntimeError("CUDA requested but unavailable")
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, classes = loaders(cfg["data_dir"], cfg["batch_size"], cfg["workers"], cfg["val_per_class"], cfg["seed"])
    all_summaries, primary, trained_scores, random_scores = [], {}, {}, {}
    for name in cfg["models"]:
        if analyze_only:
            if not (out / f"{name}.pt").exists():
                raise FileNotFoundError(f"Missing checkpoint: {out / f'{name}.pt'}")
            model = _load_checkpoint(name, out, device)
        else:
            train(name, cfg, train_loader, val_loader, device, out)
            model = _load_checkpoint(name, out, device)
        for alpha in cfg["alphas"]:
            scores = regional_scores(model, test_loader, device, alpha)
            trained_scores[(name, alpha)] = scores
            scores.to_csv(out / f"{name}_alpha_{alpha:.2f}_scores.csv", index=False)
            record = {"model": name, "alpha": alpha, "test_accuracy": _evaluate(model, test_loader, device), **summary(scores.nrb.to_numpy(), cfg["seed"], cfg["bootstrap_replicates"])}
            all_summaries.append(record)
            if alpha == cfg["primary_alpha"]: primary[name] = scores.nrb.to_numpy()
    # Architecture-matched untrained controls at every alpha.
    for index, name in enumerate(cfg["models"]):
        torch.manual_seed(cfg["seed"] + 10_000 + index)
        random_model = build_model(name).to(device).eval()
        random_accuracy = _evaluate(random_model, test_loader, device)
        for alpha in cfg["alphas"]:
            scores = regional_scores(random_model, test_loader, device, alpha)
            random_scores[(name, alpha)] = scores
            scores.to_csv(out / f"random_{name}_alpha_{alpha:.2f}_scores.csv", index=False)
            all_summaries.append({"model": f"random_{name}", "alpha": alpha, "test_accuracy": random_accuracy, **summary(scores.nrb.to_numpy(), cfg["seed"], cfg["bootstrap_replicates"])})
    table = pd.DataFrame(all_summaries); table.to_csv(out / "results_table.csv", index=False)
    if len(primary) == 2:
        (out / "comparison_stats.json").write_text(json.dumps(paired_stats(primary["cnn"], primary["tinyvit"], cfg["seed"], cfg["permutation_replicates"]), indent=2), encoding="utf-8")
    _plot(table, out / "alpha_ablation.png", "Raw NRB: trained and random controls", "Mean NRB")
    corrected = []
    for name in cfg["models"]:
        for alpha in cfg["alphas"]:
            trained, random = trained_scores[(name, alpha)], random_scores[(name, alpha)]
            paired = trained[["sample_index", "nrb"]].merge(random[["sample_index", "nrb"]], on="sample_index", suffixes=("_trained", "_random"), validate="one_to_one")
            paired["corrected_nrb"] = paired.nrb_trained - paired.nrb_random
            paired.to_csv(out / f"{name}_alpha_{alpha:.2f}_baseline_corrected_scores.csv", index=False)
            corrected.append({"model": name, "alpha": alpha, **summary(paired.corrected_nrb.to_numpy(), cfg["seed"], cfg["bootstrap_replicates"]), "raw_mean_nrb": float(trained.nrb.mean()), "random_mean_nrb": float(random.nrb.mean())})
    corrected_table = pd.DataFrame(corrected)
    corrected_table.to_csv(out / "baseline_corrected_results.csv", index=False)
    _plot(corrected_table, out / "baseline_corrected_nrb.png", "Baseline-corrected regional bias", "Mean corrected NRB")
    return out
