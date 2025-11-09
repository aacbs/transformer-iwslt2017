import os
import math
import torch
import torch.nn as nn
from tqdm import tqdm

from .utils import save_checkpoint, plot_metrics, ensure_dir
from .evaluate import evaluate_epoch


def train_loop(model, train_loader, valid_loader, optimizer, device, args, sp, start_epoch=1):
    PAD_ID = 3  # 与 SentencePiece pad_id 一致
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    model.to(device)

    best_bleu = 0.0
    best_epoch = 0
    logs = []

    # 梯度累积
    accum_steps = max(1, args.batch_size // 64) DataLoader batch=64
    print(f"Using gradient accumulation steps = {accum_steps}")

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_tokens = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for i, (src, tgt, src_mask, tgt_mask) in enumerate(pbar):
            src = src.to(device)
            tgt = tgt.to(device)

            decoder_input = tgt[:, :-1]
            decoder_target = tgt[:, 1:]

            # mask
            src_padding_mask = (src != PAD_ID)
            seq_len = decoder_input.size(1)
            tgt_sub_mask = torch.triu(
                torch.ones((1, seq_len, seq_len), device=device), diagonal=1
            ) == 0

            logits = model(src, decoder_input, src_mask=src_padding_mask, tgt_mask=tgt_sub_mask)
            logits_flat = logits.reshape(-1, logits.size(-1))
            target_flat = decoder_target.reshape(-1)
            loss = criterion(logits_flat, target_flat) / accum_steps
            loss.backward()

            epoch_loss += loss.item() * accum_steps
            n_tokens += (target_flat != PAD_ID).sum().item()

            if (i + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            if i % 200 == 0:
                pbar.set_postfix({'loss': epoch_loss / (i + 1)})

        avg_train_loss = epoch_loss / (i + 1)

        # ===== 验证 =====
        val_loss, val_ppl, val_bleu, val_chrf = evaluate_epoch(
            model, valid_loader, sp, device, epoch=epoch, save_csv=True
        )

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, valid_loss={val_loss:.4f}, "
              f"PPL={val_ppl:.2f}, BLEU={val_bleu:.2f}, chrF={val_chrf:.2f}")

        logs.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'valid_loss': val_loss,
            'ppl': val_ppl,
            'bleu': val_bleu,
            'chrf': val_chrf
        })

        ensure_dir("results")

        # 保存最优模型
        if val_bleu > best_bleu:
            best_bleu = val_bleu
            best_epoch = epoch
            save_checkpoint({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'logs': logs
            }, "results/checkpoint_best.pt")
            print(f"New best BLEU = {best_bleu:.2f} at epoch {epoch}")

        # 每轮保存最近 checkpoint
        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'logs': logs
        }, "results/checkpoint_last.pt")

        # 绘制曲线
        plot_metrics(logs, "results/train_plot.png")

        # 学习率步进
        scheduler.step()

    print(f"\nTraining finished for {args.epochs} epochs. "
          f"Best BLEU = {best_bleu:.2f} (epoch {best_epoch})")

    return logs
