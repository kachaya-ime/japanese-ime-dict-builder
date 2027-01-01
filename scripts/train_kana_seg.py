#!/usr/bin/env python3
"""
Char-Conv1d Multitask Model Trainer with INT8 Quantization.
Exports quantized weights for Rust (src/bilstm_seg.rs) and Kotlin (BilstmSegmenter.kt / KanaSegmenter.kt).
Fully optimized for DirectML AMD/Intel/NVIDIA GPU acceleration via torch-directml.
"""

import argparse
import math
import random
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

MAGIC_BCNV = b"BCNV"
FORMAT_VERSION_V2 = 2
QUANT_INT8_PER_ROW = 1
NUM_LABELS = 4   # B=0, M=1, E=2, S=3
DEFAULT_NUM_ROLES = 27
LABEL_TO_ID = {"B": 0, "M": 1, "E": 2, "S": 3}
PAD_LABEL = -100
ROLE_CODE_TABLE = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
ROLE_CHAR_TO_ID = {ch: idx for idx, ch in enumerate(ROLE_CODE_TABLE)}


def parse_role_char(ch: str, num_roles: int) -> int:
    v = ROLE_CHAR_TO_ID.get(ch, 0)
    return v if 0 <= v < num_roles else 0


def validate_and_check_num_roles(rows: Sequence[Tuple[str, str, Optional[str]]], num_roles: int) -> None:
    max_found_role = -1
    unique_roles = set()
    for _, _, roles in rows:
        if roles is not None:
            for ch in roles:
                r_id = ROLE_CHAR_TO_ID.get(ch, -1)
                if r_id >= 0:
                    unique_roles.add(r_id)
                    if r_id > max_found_role:
                        max_found_role = r_id
    if max_found_role >= num_roles:
        print(
            f"\n[FATAL MISMATCH ERROR] 教師データ内に role ID '{max_found_role}' (1-based count: {max_found_role+1}) が含まれていますが、"
            f"--num-roles={num_roles} が指定されています！\n"
            f"--num-roles を少なくとも {max_found_role + 1} に設定してください。\n",
            file=sys.stderr
        )
        sys.exit(1)
    print(f"[Role Check OK] TSV内ロール数: {len(unique_roles)} (最大ID: {max_found_role}, 設定 num_roles: {num_roles})")


def load_tsv(path: Path, max_sentences: int = 0) -> List[Tuple[str, str, Optional[str]]]:
    rows: List[Tuple[str, str, Optional[str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                text, labels = parts
                roles = None
            elif len(parts) >= 3:
                text, labels, roles = parts[0], parts[1], parts[2]
                if len(roles) != len(text):
                    continue
            else:
                continue
            if not text or len(text) != len(labels):
                continue
            rows.append((text, labels, roles))
            if max_sentences > 0 and len(rows) >= max_sentences:
                break
    return rows


def build_char_vocab(
    rows: Sequence[Tuple[str, str, Optional[str]]], min_count: int = 2
) -> Tuple[List[int], Dict[str, int]]:
    from collections import Counter

    counts: Counter[str] = Counter()
    for text, _, _ in rows:
        counts.update(text)

    codepoints: List[int] = [0]
    char_to_id: Dict[str, int] = {}
    for ch, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], ord(kv[0]))):
        if cnt < min_count:
            continue
        char_to_id[ch] = len(codepoints)
        codepoints.append(ord(ch))
    return codepoints, char_to_id


def encode_dataset(
    rows: Sequence[Tuple[str, str, Optional[str]]],
    char_to_id: Dict[str, int],
    num_roles: int,
    mid_sentence_aug: float = 0.0,
) -> List[Tuple[List[int], List[int], List[int]]]:
    encoded: List[Tuple[List[int], List[int], List[int]]] = []
    for text, labels, roles in rows:
        xs = [char_to_id.get(ch, 0) for ch in text]
        ys = [LABEL_TO_ID[c] for c in labels]
        rs = (
            [parse_role_char(c, num_roles) for c in roles]
            if roles is not None
            else [PAD_LABEL] * len(text)
        )
        encoded.append((xs, ys, rs))
        if mid_sentence_aug > 0.0 and len(xs) >= 12 and random.random() < mid_sentence_aug:
            starts = [i for i in range(2, len(xs) - 5) if ys[i] in (0, 3)]
            if starts:
                st = random.choice(starts)
                encoded.append((xs[st:], ys[st:], rs[st:]))
    return encoded


def make_batches(
    data: Sequence[Tuple[List[int], List[int], List[int]]],
    batch_size: int,
    shuffle: bool = True,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    items = list(data)
    if shuffle:
        items.sort(key=lambda t: len(t[0]) + random.randint(0, 4))
    else:
        items.sort(key=lambda t: len(t[0]))

    batches = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        max_len = max(len(t[0]) for t in chunk)
        bs = len(chunk)
        x_mat = np.zeros((bs, max_len), dtype=np.int64)
        y_mat = np.full((bs, max_len), PAD_LABEL, dtype=np.int64)
        r_mat = np.full((bs, max_len), PAD_LABEL, dtype=np.int64)
        lens = np.zeros(bs, dtype=np.int64)
        for b, (xs, ys, rs) in enumerate(chunk):
            l = len(xs)
            x_mat[b, :l] = xs
            y_mat[b, :l] = ys
            r_mat[b, :l] = rs
            lens[b] = l
        batches.append(
            (
                torch.from_numpy(x_mat),
                torch.from_numpy(y_mat),
                torch.from_numpy(r_mat),
                torch.from_numpy(lens),
            )
        )
    if shuffle:
        random.shuffle(batches)
    return batches


class Conv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, dropout: float = 0.15):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.res = (in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.conv(x)))
        if self.res:
            out = out + x
        return out


class CharConv1dMultitask(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_roles: int = DEFAULT_NUM_ROLES,
        kernel_size: int = 5,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_roles = num_roles

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.drop = nn.Dropout(dropout)
        blocks = []
        for i in range(num_layers):
            c_in = embed_dim if i == 0 else hidden_dim
            blocks.append(Conv1dBlock(c_in, hidden_dim, kernel_size, dropout))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, NUM_LABELS)
        self.role_head = nn.Linear(hidden_dim, num_roles)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.drop(self.embedding(x))          # [bs, seq_len, embed_dim]
        out = emb.transpose(1, 2)                     # [bs, embed_dim, seq_len]
        for block in self.blocks:
            out = block(out)
        out = out.transpose(1, 2)                     # [bs, seq_len, hidden_dim]
        out = self.norm(out)                          # LayerNorm で数値を最適規準化！
        out = self.drop(out)
        return self.head(out), self.role_head(out)


def quantize_per_row_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mat = np.asarray(mat, dtype=np.float32)
    assert mat.ndim == 2
    max_abs = np.max(np.abs(mat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q


def write_quant_matrix(f, mat: np.ndarray) -> None:
    scales, q = quantize_per_row_int8(mat)
    f.write(scales.astype("<f4").tobytes())
    f.write(q.astype("i1").tobytes())


def export_bcnv_binary(
    model: CharConv1dMultitask,
    codepoints: Sequence[int],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    k_size = model.blocks[0].conv.kernel_size[0]
    with out_path.open("wb") as f:
        # Header v2: magic(4s: "BCNV") + 9 x u32 = 40 bytes
        f.write(MAGIC_BCNV)
        f.write(
            struct.pack(
                "<9I",
                FORMAT_VERSION_V2,
                len(codepoints),
                model.embed_dim,
                model.hidden_dim,
                model.num_layers,
                NUM_LABELS,
                QUANT_INT8_PER_ROW,
                model.num_roles,
                k_size,
            )
        )

        # Char vocab codepoints
        f.write(np.asarray(codepoints, dtype="<u4").tobytes())

        # Embedding [vocab_size, embed_dim]
        write_quant_matrix(f, sd["embedding.weight"])

        # 1D-CNN Conv blocks
        for l in range(model.num_layers):
            w_conv = sd[f"blocks.{l}.conv.weight"]
            c_out, c_in, k_len = w_conv.shape
            w_2d = w_conv.reshape(c_out, c_in * k_len)
            write_quant_matrix(f, w_2d)
            f.write(sd[f"blocks.{l}.conv.bias"].astype("<f4").tobytes())

        # LayerNorm [hidden_dim]
        f.write(sd["norm.weight"].astype("<f4").tobytes())
        f.write(sd["norm.bias"].astype("<f4").tobytes())

        # BMES Head [NUM_LABELS, hidden_dim]
        write_quant_matrix(f, sd["head.weight"])
        f.write(sd["head.bias"].astype("<f4").tobytes())

        # BaseRole Head [NUM_ROLES, hidden_dim]
        write_quant_matrix(f, sd["role_head.weight"])
        f.write(sd["role_head.bias"].astype("<f4").tobytes())

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported BCNV v{FORMAT_VERSION_V2} binary: {out_path} ({size_kb:.1f} KB)")


def evaluate(
    model: CharConv1dMultitask,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    ce = nn.CrossEntropyLoss(ignore_index=PAD_LABEL)
    loss_sum = 0.0
    bmes_ok = 0
    bmes_tot = 0
    role_ok = 0
    role_tot = 0

    with torch.no_grad():
        for x, y, r, lens in batches:
            x, y, r, lens = x.to(device), y.to(device), r.to(device), lens.to(device)
            b_logits, r_logits = model(x, lens)
            loss_b = ce(b_logits.reshape(-1, NUM_LABELS), y.reshape(-1))
            loss_r = ce(r_logits.reshape(-1, model.num_roles), r.reshape(-1))
            loss = loss_b * 2.0 + loss_r
            loss_sum += loss.item()

            pred_b = b_logits.argmax(dim=-1)
            mask_b = y != PAD_LABEL
            bmes_ok += (pred_b[mask_b] == y[mask_b]).sum().item()
            bmes_tot += mask_b.sum().item()

            pred_r = r_logits.argmax(dim=-1)
            mask_r = r != PAD_LABEL
            role_ok += (pred_r[mask_r] == r[mask_r]).sum().item()
            role_tot += mask_r.sum().item()

    avg_loss = loss_sum / max(1, len(batches))
    bmes_acc = (bmes_ok / max(1, bmes_tot)) * 100.0
    role_acc = (role_ok / max(1, role_tot)) * 100.0
    return avg_loss, bmes_acc, role_acc


def main():
    parser = argparse.ArgumentParser(description="Train Char-Conv1d Multitask Model")
    parser.add_argument("--input", type=Path, required=True, help="Input TSV")
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-roles", type=int, default=DEFAULT_NUM_ROLES)
    parser.add_argument("--kernel-size", type=int, default=7)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--mid-sentence-aug", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/bilstm_seg_v3_conv1d.bin"),
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = None
    try:
        import torch_directml
        device = torch_directml.device()
        print(f"Device: DirectML AMD GPU ({device}) [torch {torch.__version__}]")
    except Exception as e:
        print(f"DirectML not available: {e}")

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Device: CUDA GPU ({device}) [torch {torch.__version__}]")
        else:
            device = torch.device("cpu")
            print(f"Device: CPU ({device}) [torch {torch.__version__}, threads={torch.get_num_threads()}]")

    rows = load_tsv(args.input, args.max_sentences)
    random.shuffle(rows)
    print(f"Loaded {len(rows):,} sentences from {args.input}")
    validate_and_check_num_roles(rows, args.num_roles)

    val_n = max(500, min(5000, len(rows) // 20))
    val_rows = rows[:val_n]
    train_rows = rows[val_n:]

    codepoints, char_to_id = build_char_vocab(train_rows)
    print(f"Char vocab size: {len(codepoints)} (including <unk>)")

    train_enc = encode_dataset(train_rows, char_to_id, args.num_roles, args.mid_sentence_aug)
    val_enc = encode_dataset(val_rows, char_to_id, args.num_roles, 0.0)
    val_batches = make_batches(val_enc, args.batch_size, shuffle=False)

    model = CharConv1dMultitask(
        vocab_size=len(codepoints),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_roles=args.num_roles,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    ce = nn.CrossEntropyLoss(ignore_index=PAD_LABEL)

    steps_per_epoch = math.ceil(len(train_enc) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_batches = make_batches(train_enc, args.batch_size, shuffle=True)
        pbar = tqdm(train_batches, desc=f"Epoch {epoch}/{args.epochs}")
        train_loss_sum = 0.0
        for x, y, r, lens in pbar:
            x, y, r, lens = x.to(device), y.to(device), r.to(device), lens.to(device)
            optimizer.zero_grad()
            b_logits, r_logits = model(x, lens)
            loss_b = ce(b_logits.reshape(-1, NUM_LABELS), y.reshape(-1))
            loss_r = ce(r_logits.reshape(-1, model.num_roles), r.reshape(-1))
            loss = loss_b * 2.0 + loss_r
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss_sum += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_loss, val_bmes_acc, val_role_acc = evaluate(model, val_batches, device)
        print(
            f"Epoch {epoch:02d} | Val Loss: {val_loss:.4f} | BMES Acc: {val_bmes_acc:.2f}% | BaseRole Acc: {val_role_acc:.2f}%"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            export_bcnv_binary(model, codepoints, args.output)


if __name__ == "__main__":
    main()
