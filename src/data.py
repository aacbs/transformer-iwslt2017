import os
import io
import zipfile
from typing import List
import random

import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader

from .utils import ensure_dir

DATA_DIR = "data"
ZIP_NAME = "en-de.zip"
SP_MODEL = os.path.join(DATA_DIR, "spm.model")
SP_VOCAB = os.path.join(DATA_DIR, "spm.vocab")

VOCAB_SIZE = 16000
MAX_LEN = 128

class ParallelDataset(Dataset):
    def __init__(self, src_lines: List[str], tgt_lines: List[str], sp):
        assert len(src_lines) == len(tgt_lines)
        self.src_lines = src_lines
        self.tgt_lines = tgt_lines
        self.sp = sp

    def __len__(self):
        return len(self.src_lines)

    def __getitem__(self, idx):
        src = self.src_lines[idx].strip()
        tgt = self.tgt_lines[idx].strip()
        src_ids = self.sp.EncodeAsIds(src)[:MAX_LEN-2]
        tgt_ids = self.sp.EncodeAsIds(tgt)[:MAX_LEN-2]
        src_ids = [1] + src_ids + [2]
        tgt_ids = [1] + tgt_ids + [2]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch, pad_id=0):
    src_batch, tgt_batch = zip(*batch)
    src_lens = [len(x) for x in src_batch]
    tgt_lens = [len(x) for x in tgt_batch]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)
    src_padded = torch.zeros(len(batch), max_src, dtype=torch.long)
    tgt_padded = torch.zeros(len(batch), max_tgt, dtype=torch.long)
    src_mask = torch.zeros(len(batch), max_src, dtype=torch.bool)
    tgt_mask = torch.zeros(len(batch), max_tgt, dtype=torch.bool)
    for i, (s, t) in enumerate(batch):
        src_padded[i, :len(s)] = s
        tgt_padded[i, :len(t)] = t
        src_mask[i, :len(s)] = 1
        tgt_mask[i, :len(t)] = 1
    return src_padded, tgt_padded, src_mask, tgt_mask

def build_sentencepiece(lines: List[str], model_prefix: str, vocab_size: int = VOCAB_SIZE):
    ensure_dir(DATA_DIR)
    tmp = os.path.join(DATA_DIR, "all_text_for_spm.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        for l in lines:
            f.write(l.strip() + "\n")
    spm.SentencePieceTrainer.Train(
        input=tmp,
        model_prefix=model_prefix.replace(".model",""),
        vocab_size=vocab_size,
        model_type="unigram",
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3
    )

def read_zip_parallel(zip_path: str, split_prefix: str = "train"):
    src_lines = []
    tgt_lines = []
    zf = zipfile.ZipFile(zip_path, "r")

    if split_prefix == "train":
        en_name = "en-de/train.tags.en-de.en"
        de_name = "en-de/train.tags.en-de.de"
    elif split_prefix == "valid":
        en_name = "en-de/IWSLT17.TED.dev2010.en-de.en.xml"
        de_name = "en-de/IWSLT17.TED.dev2010.en-de.de.xml"
    elif split_prefix == "test":
        en_name = "en-de/IWSLT17.TED.tst2010.en-de.en.xml"
        de_name = "en-de/IWSLT17.TED.tst2010.en-de.de.xml"
    else:
        raise ValueError(f"Unknown split_prefix={split_prefix}")

    if en_name not in zf.namelist() or de_name not in zf.namelist():
        raise FileNotFoundError(f"{en_name} or {de_name} not in {zip_path}. Content: {zf.namelist()}")

    with zf.open(en_name) as ef, zf.open(de_name) as df:
        for e_line, d_line in zip(ef, df):
            try:
                src_lines.append(e_line.decode("utf-8").strip())
                tgt_lines.append(d_line.decode("utf-8").strip())
            except:
                continue
    return src_lines, tgt_lines

def get_dataloaders(batch_size=4096, debug=False):
    zip_path = os.path.join(DATA_DIR, ZIP_NAME)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Expecting {zip_path} to exist (offline).")

    train_src, train_tgt = read_zip_parallel(zip_path, "train")
    valid_src, valid_tgt = read_zip_parallel(zip_path, "valid")

    if not os.path.exists(SP_MODEL):
        print("Training SentencePiece tokenizer (offline) ...")
        sample = train_src[:50000] + train_tgt[:50000]
        build_sentencepiece(sample, SP_MODEL, VOCAB_SIZE)
    sp = spm.SentencePieceProcessor(model_file=SP_MODEL)

    if debug:
        train_src = train_src[:2048]
        train_tgt = train_tgt[:2048]
        valid_src = valid_src[:512]
        valid_tgt = valid_tgt[:512]

    train_ds = ParallelDataset(train_src, train_tgt, sp)
    valid_ds = ParallelDataset(valid_src, valid_tgt, sp)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    return train_loader, valid_loader, sp
