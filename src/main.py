
import argparse
import os
import torch
import torch.optim as optim

from .utils import set_seed, ensure_dir
from .data import get_dataloaders, SP_MODEL
from .model import Transformer
from .train import train_loop
from .evaluate import greedy_translate, evaluate_epoch

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], default="train")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4096)  # effective batch via accumulation
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--max_len", type=int, default=100, help="max decode length for evaluation")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    #加载离线数据集
    train_loader, valid_loader, sp = get_dataloaders(batch_size=args.batch_size, debug=args.debug)

    vocab_size = sp.GetPieceSize() if hasattr(sp, "GetPieceSize") else sp.get_piece_size()
    print("Vocab size:", vocab_size)

    model = Transformer(
        vocab_size=vocab_size,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        dropout=0.1,
        pad_id=3,
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)

    # 载入断点（若指定）
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            # 修复 optimizer state 的设备
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
        start_epoch = ckpt.get("epoch", 1) + 1
        print(f"Loaded checkpoint {args.ckpt} (epoch {start_epoch - 1})")
    else:
        start_epoch = 1


    ensure_dir("results")

    
    # 训练模式
    if args.mode == "train":
        train_loop(model, train_loader, valid_loader, optimizer, device, args, sp, start_epoch=start_epoch)

    # 评估 / 翻译模式
    else:
        print("Running evaluation / sample decoding ...")
        model.to(device)
        model.eval()

        # 在验证集上计算完整指标（BLEU / chrF / PPL）
        val_loss, val_ppl, val_bleu, val_chrf = evaluate_epoch(model, valid_loader, sp, device)
        print(f"\nValidation Results:")
        print(f"  Loss: {val_loss:.4f}")
        print(f"  PPL : {val_ppl:.2f}")
        print(f"  BLEU: {val_bleu:.2f}")
        print(f"  chrF: {val_chrf:.2f}")

        # 打印示例翻译
        print("\nSample translations:")
        for i, (src, tgt, src_mask, tgt_mask) in enumerate(valid_loader):
            src = src[0]  # batch=1
            tgt = tgt[0]
            src_text = sp.DecodeIds(src.tolist())
            ref_text = sp.DecodeIds(tgt.tolist())
            pred_text = greedy_translate(model, src, sp, device, max_len=args.max_len)

            print(f"\n--- Sample {i} ---")
            print(f"  SRC: {src_text}")
            print(f"  REF: {ref_text}")
            print(f"  PRED: {pred_text}")

            if i >= 4:  # 显示前5个
                break


if __name__ == "__main__":
    main()