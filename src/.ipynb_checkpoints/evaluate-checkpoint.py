import math
import os
import csv
import torch
import torch.nn as nn
from tqdm import tqdm
from sacrebleu import corpus_bleu, CHRF

def evaluate_epoch(model, data_loader, sp, device, epoch=None, save_csv=True):
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=3)  # pad_id=3
    total_loss = 0.0
    count = 0

    all_hyps = []
    all_refs = []

    with torch.no_grad():
        for src, tgt, src_mask, tgt_mask in tqdm(data_loader, desc="Valid", leave=False):
            src = src.to(device)
            tgt = tgt.to(device)
            decoder_input = tgt[:, :-1]
            decoder_target = tgt[:, 1:]

            PAD_ID = 3
            src_padding_mask = (src != PAD_ID)
            seq_len = decoder_input.size(1)
            tgt_sub_mask = torch.triu(torch.ones((1, seq_len, seq_len), device=device), diagonal=1) == 0
            tgt_padding_mask = (decoder_input != PAD_ID)

            # 前向计算
            logits = model(src, decoder_input, src_mask=src_padding_mask, tgt_mask=tgt_sub_mask)
            logits_flat = logits.reshape(-1, logits.size(-1))
            target_flat = decoder_target.reshape(-1)
            loss = criterion(logits_flat, target_flat)
            total_loss += loss.item()
            count += 1

            # 贪心翻译生成
            for b in range(src.size(0)):
                pred_ids = model.greedy_decode(src[b].unsqueeze(0), sp, max_len=100, device=device)
                hyp = sp.DecodeIds(pred_ids)
                all_hyps.append(hyp)
                ref = sp.DecodeIds(tgt[b].tolist())
                all_refs.append(ref)

    avg_loss = total_loss / max(1, count)
    ppl = math.exp(avg_loss)
    bleu = corpus_bleu(all_hyps, [all_refs]).score
    chrf = CHRF().corpus_score(all_hyps, [all_refs]).score

    print(f"[Validation] loss={avg_loss:.4f}, ppl={ppl:.2f}, BLEU={bleu:.2f}, chrF={chrf:.2f}")

    #  CSV 追加模式
    if save_csv:
        os.makedirs("results", exist_ok=True)
        csv_path = os.path.join("results", "metrics.csv")
        file_exists = os.path.isfile(csv_path)

        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["epoch", "loss", "ppl", "bleu", "chrf"])
            writer.writerow([
                epoch if epoch is not None else "-",
                f"{avg_loss:.4f}",
                f"{ppl:.2f}",
                f"{bleu:.2f}",
                f"{chrf:.2f}"
            ])

    return avg_loss, ppl, bleu, chrf

def greedy_translate(model, src_tensor, sp, device, max_len=100):
    model.eval()
    with torch.no_grad():
        src_tensor = src_tensor.unsqueeze(0).to(device)
        pred_ids = model.greedy_decode(src_tensor, sp, max_len=max_len, device=device)
        return sp.DecodeIds(pred_ids)
