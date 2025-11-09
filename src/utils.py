import os
import random
import math
import json
from typing import Tuple, List
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic backend where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path: str, map_location=None):
    return torch.load(path, map_location=map_location)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def plot_metrics(logs: List[dict], out_png: str):
    ensure_dir(os.path.dirname(out_png) or ".")
    df = pd.DataFrame(logs)

    #Save CSV
    csv_path = os.path.join(os.path.dirname(out_png), "metrics.csv")
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(7,5))
    if 'train_loss' in df.columns:
        plt.plot(df['epoch'], df['train_loss'], label="Train Loss", marker='o')
    if 'valid_loss' in df.columns:
        plt.plot(df['epoch'], df['valid_loss'], label="Validation Loss", marker='s')
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(out_png), "loss_curve.png"))
    plt.close()

    # === (3) BLEU Curve ===
    if "bleu" in df.columns:
        plt.figure(figsize=(7,5))
        plt.plot(df["epoch"], df["bleu"], label="BLEU Score", color="tab:blue", marker='o')
        plt.title("BLEU Score over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("BLEU")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(out_png), "bleu_curve.png"))
        plt.close()

    # === (4) chrF Curve ===
    if "chrf" in df.columns:
        plt.figure(figsize=(7,5))
        plt.plot(df["epoch"], df["chrf"], label="chrF Score", color="tab:green", marker='o')
        plt.title("chrF Score over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("chrF")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(out_png), "chrf_curve.png"))
        plt.close()

    # === (5) PPL Curve ===
    if "ppl" in df.columns:
        plt.figure(figsize=(7,5))
        plt.plot(df["epoch"], df["ppl"], label="Perplexity", color="tab:red", marker='o')
        plt.title("Perplexity over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("PPL")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(out_png), "ppl_curve.png"))
        plt.close()


def subsequent_mask(size: int):
    "Mask out subsequent positions (for decoder)"
    attn_shape = (1, size, size)
    subsequent = torch.triu(torch.ones(attn_shape), diagonal=1).bool()
    return subsequent  # True where masked

