import time
from typing import List, Tuple

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from models import HChunking, ModelConfig


LOG_FILE = "nepali_bpe_vs_hchunking_log.txt"
DATASET_PATH = "./dataset/nepali.txt"


def log_and_print(text: str, log_file: str = LOG_FILE) -> None:
    print(text)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(text + "\n")


class NepaliByteDataset(Dataset):
    def __init__(self, data_bytes: bytes, seq_len: int) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.data = torch.tensor(list(data_bytes), dtype=torch.long)

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = index * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y


def gpt2_encode_pieces(enc: tiktoken.Encoding, text: str) -> List[bytes]:
    return [enc.decode_single_token_bytes(tid) for tid in enc.encode(text)]


def is_utf8_char_start(byte_val: int) -> bool:
    """True if byte_val starts a UTF-8 codepoint (not a continuation byte 10xxxxxx)."""
    return (byte_val & 0xC0) != 0x80


def format_pieces_and_stats(pieces: List[bytes]) -> Tuple[str, dict]:
    """Format token byte pieces with '|' and compute tokenization metrics."""
    decoded_pieces = [p.decode("utf-8", errors="replace") for p in pieces]
    joined_pipe = "|".join(decoded_pieces)

    total_bytes = sum(len(p) for p in pieces)
    num_tokens = len(pieces)

    # Check how many non-initial token boundaries land mid-UTF-8 character
    raw = b"".join(pieces)
    offset = 0
    mid_char_splits = 0
    total_internal_boundaries = max(0, num_tokens - 1)
    for idx, p in enumerate(pieces):
        if idx > 0 and offset < len(raw) and not is_utf8_char_start(raw[offset]):
            mid_char_splits += 1
        offset += len(p)

    stats = {
        "num_tokens": num_tokens,
        "total_bytes": total_bytes,
        "avg_bytes_per_token": total_bytes / max(1, num_tokens),
        "mid_char_splits": mid_char_splits,
        "total_internal_boundaries": total_internal_boundaries,
        "pieces_preview": [
            f"{p.decode('utf-8', errors='replace')!r}({len(p)}B)" for p in pieces
        ],
    }
    return joined_pipe, stats


def hchunking_tokenize(model: HChunking, config: ModelConfig, text: str) -> List[bytes]:
    raw_bytes = text.encode("utf-8")[: config.seq_len]
    if not raw_bytes:
        return []
    x = torch.tensor(list(raw_bytes), dtype=torch.long, device=config.device).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        _, _, boundaries = model(x)
    b = boundaries[0].tolist()
    b[0] = True  # ensure first byte starts a chunk

    pieces: List[bytes] = []
    cur = bytearray()
    for byte_val, is_start in zip(raw_bytes, b):
        if is_start and len(cur) > 0:
            pieces.append(bytes(cur))
            cur = bytearray()
        cur.append(byte_val)
    if cur:
        pieces.append(bytes(cur))
    return pieces


def generate_nepali(
    model: HChunking,
    config: ModelConfig,
    prompt: str = "नेपाल",
    max_bytes: int = 180,
    temperature: float = 1.0,
    top_k: int = 24,
) -> str:
    model.eval()
    with torch.no_grad():
        generated = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long, device=config.device).unsqueeze(0)
        limit = min(config.seq_len, max_bytes)
        while generated.shape[-1] < limit:
            predictions, _, boundaries = model(generated)
            logits = predictions[:, -1, :] / temperature
            top_k_vals, top_k_indices = torch.topk(logits, top_k, dim=-1)
            filtered_logits = torch.full_like(logits, float("-inf"))
            filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_vals)
            probs = torch.nn.functional.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat((generated, next_token), dim=-1)
        raw = generated[0].tolist()
        b = boundaries[0].tolist()
        b.append(False)

    new_bytes = []
    for i in range(len(raw)):
        if b[i]:
            new_bytes.append(ord("_"))
        new_bytes.append(raw[i])
    plain = bytes(raw).decode("utf-8", errors="replace")
    marked = bytes(new_bytes).decode("utf-8", errors="replace")
    return f"  Generated : {plain}\n  Boundaries: {marked}"


def main() -> None:
    # Reset log file for a clean run
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== Nepali Tokenization Test: BPE vs HChunking ===\n\n")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        full_text = f.read()

    # Use first 128 KB for training both BPE and HChunking; keep remaining text for held-out testing
    train_byte_limit = 131_072
    full_bytes = full_text.encode("utf-8")
    train_bytes = full_bytes[:train_byte_limit]
    # Decode safely at character boundary for BPE training
    train_text = train_bytes.decode("utf-8", errors="ignore")
    train_bytes = train_text.encode("utf-8")

    heldout_text = full_bytes[train_byte_limit : train_byte_limit + 20_000].decode("utf-8", errors="ignore")

    log_and_print(f"Dataset: {DATASET_PATH} (total {len(full_bytes):,} bytes)")
    log_and_print(f"Training slice: {len(train_bytes):,} bytes ({len(train_text):,} chars)")

    # 1. Load GPT-2 BPE tokenizer (tiktoken)
    gpt2_enc = tiktoken.get_encoding("gpt2")
    log_and_print(f"Loaded GPT-2 BPE tokenizer (vocab={gpt2_enc.n_vocab:,})\n")

    # 2. Train HChunking on the same Nepali training slice for 100 epochs
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    config = ModelConfig(device=device, batch_size=64, seq_len=256, target_token_length=16)
    train_ds = NepaliByteDataset(train_bytes, config.seq_len)
    train_dl = DataLoader(dataset=train_ds, batch_size=config.batch_size, shuffle=True)

    model = HChunking(config, is_recursive=False).to(config.device)
    epochs = 500
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    log_and_print(f"Training HChunking (device={device}, epochs={epochs}, batches/epoch={len(train_dl)})...")
    train_start = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_ce = 0.0
        epoch_ratio = 0.0
        model.train()
        for x, y in train_dl:
            x = x.to(config.device)
            y = y.to(config.device)
            optim.zero_grad()
            predictions, ratio_loss, _ = model(x)
            ce_loss = torch.nn.functional.cross_entropy(
                predictions.view(-1, config.vocab_size), y.view(-1)
            )
            loss = ce_loss + 0.03 * ratio_loss
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
            epoch_ce += ce_loss.item()
            epoch_ratio += ratio_loss.item() if isinstance(ratio_loss, torch.Tensor) else float(ratio_loss)

        if epoch % 50 == 0 or epoch == epochs - 1:
            n_b = len(train_dl)
            log_and_print(
                f"[Epoch {epoch:3d}/{epochs}] total_loss={epoch_loss/n_b:.4f} "
                f"(ce={epoch_ce/n_b:.4f}, ratio={epoch_ratio/n_b:.4f}) "
                f"elapsed={time.time() - train_start:.1f}s"
            )
            log_and_print(generate_nepali(model, config, prompt="नेपाल"))
            log_and_print("")

    # 3. Compare BPE vs HChunking on held-out Nepali sentences
    raw_sentences = [s.strip() for s in heldout_text.split("।") if len(s.strip()) > 25]
    test_sentences = [s + "।" for s in raw_sentences[:5]]
    # Also include a clean standard Nepali sentence
    test_sentences.insert(0, "नेपालको संविधान अनुसार सबै नागरिक कानुनको अगाडि समान छन्।")

    log_and_print("=" * 80)
    log_and_print(f"TOKENIZATION COMPARISON: GPT-2 BPE vs HChunking ({epochs} epochs) ON NEPALI TEXT")
    log_and_print("=" * 80)

    bpe_totals = {"tokens": 0, "bytes": 0, "mid": 0, "bounds": 0}
    hc_totals = {"tokens": 0, "bytes": 0, "mid": 0, "bounds": 0}

    for idx, sent in enumerate(test_sentences, start=1):
        # Ensure sentence fits in seq_len
        sent_bytes = sent.encode("utf-8")[: config.seq_len]
        sent = sent_bytes.decode("utf-8", errors="ignore")

        bpe_pieces = gpt2_encode_pieces(gpt2_enc, sent)
        hc_pieces = hchunking_tokenize(model, config, sent)

        bpe_str, bpe_stats = format_pieces_and_stats(bpe_pieces)
        hc_str, hc_stats = format_pieces_and_stats(hc_pieces)

        bpe_totals["tokens"] += bpe_stats["num_tokens"]
        bpe_totals["bytes"] += bpe_stats["total_bytes"]
        bpe_totals["mid"] += bpe_stats["mid_char_splits"]
        bpe_totals["bounds"] += bpe_stats["total_internal_boundaries"]

        hc_totals["tokens"] += hc_stats["num_tokens"]
        hc_totals["bytes"] += hc_stats["total_bytes"]
        hc_totals["mid"] += hc_stats["mid_char_splits"]
        hc_totals["bounds"] += hc_stats["total_internal_boundaries"]

        log_and_print(f"\n--- Sample {idx} ({len(sent)} chars, {len(sent.encode('utf-8'))} UTF-8 bytes) ---")
        log_and_print(f"Text: {sent}")
        log_and_print(
            f"[GPT-2 BPE] tokens={bpe_stats['num_tokens']:3d} | "
            f"avg_bytes/tok={bpe_stats['avg_bytes_per_token']:.2f} | "
            f"mid_utf8_splits={bpe_stats['mid_char_splits']}/{bpe_stats['total_internal_boundaries']}"
        )
        log_and_print(f"  Segmented: |{bpe_str}|")
        log_and_print(f"  Pieces   : {', '.join(bpe_stats['pieces_preview'][:18])}" + (" ..." if len(bpe_stats['pieces_preview']) > 18 else ""))

        log_and_print(
            f"[HChunking] tokens={hc_stats['num_tokens']:3d} | "
            f"avg_bytes/tok={hc_stats['avg_bytes_per_token']:.2f} | "
            f"mid_utf8_splits={hc_stats['mid_char_splits']}/{hc_stats['total_internal_boundaries']}"
        )
        log_and_print(f"  Segmented: |{hc_str}|")
        log_and_print(f"  Pieces   : {', '.join(hc_stats['pieces_preview'][:18])}" + (" ..." if len(hc_stats['pieces_preview']) > 18 else ""))

    log_and_print("\n" + "=" * 80)
    log_and_print("SUMMARY ACROSS ALL TEST SAMPLES")
    log_and_print("=" * 80)
    log_and_print(
        f"GPT-2 BPE : total_tokens={bpe_totals['tokens']}, "
        f"avg_bytes/token={bpe_totals['bytes']/max(1, bpe_totals['tokens']):.2f}, "
        f"mid_utf8_char_splits={bpe_totals['mid']}/{bpe_totals['bounds']}"
    )
    log_and_print(
        f"HChunking : total_tokens={hc_totals['tokens']}, "
        f"avg_bytes/token={hc_totals['bytes']/max(1, hc_totals['tokens']):.2f}, "
        f"mid_utf8_char_splits={hc_totals['mid']}/{hc_totals['bounds']}"
    )


if __name__ == "__main__":
    main()
