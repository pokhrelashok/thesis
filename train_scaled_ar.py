import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Dataset

from models import HChunking, ModelConfig


class ByteDataset(Dataset):
    def __init__(self, data: torch.Tensor, seq_len: int):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (len(self.data) - 1) // self.seq_len)

    def __getitem__(self, idx):
        s = idx * self.seq_len
        return self.data[s : s + self.seq_len].long(), self.data[s + 1 : s + 1 + self.seq_len].long()


def load_data(path: str, seq_len: int, val_frac: float = 0.01):
    with open(path, "rb") as f:
        raw = f.read()
    arr = torch.tensor(list(raw), dtype=torch.uint8)
    split = int(len(arr) * (1.0 - val_frac))
    return ByteDataset(arr[:split], seq_len), ByteDataset(arr[split:], seq_len)


def format_level_chunks(raw_bytes: bytes, b_list: list[torch.Tensor]) -> list[str]:
    T = len(raw_bytes)
    prev_starts = list(range(T))
    lines = []
    for lvl, b_tensor in enumerate(b_list, start=1):
        flags = b_tensor[0].bool().tolist()
        starts = [prev_starts[i] for i, f in enumerate(flags) if f and i < len(prev_starts)]
        if not starts or starts[0] != 0:
            starts = [0] + starts
        parts = []
        for k in range(len(starts)):
            s = starts[k]
            e = starts[k + 1] if k + 1 < len(starts) else T
            parts.append(raw_bytes[s:e].decode("utf-8", errors="replace"))
        avg_len = T / max(len(parts), 1)
        lines.append(f"  L{lvl} (chunks={len(parts):>2}, avg={avg_len:5.2f}B): {'|'.join(parts)!r}")
        prev_starts = starts
    return lines


@torch.no_grad()
def eval_bpb(model: HChunking, val_dl: DataLoader, config: ModelConfig, max_batches: int = 20) -> float:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i, (x, y) in enumerate(val_dl):
        if i >= max_batches:
            break
        x, y = x.to(config.device), y.to(config.device)
        with torch.amp.autocast(device_type=config.device.type, dtype=torch.bfloat16, enabled=(config.device.type == "cuda")):
            logits, _, _ = model(x)
        total_nll += torch.nn.functional.cross_entropy(
            logits.float().view(-1, config.vocab_size), y.view(-1), reduction="sum"
        ).item()
        total_toks += y.numel()
    return total_nll / (max(total_toks, 1) * math.log(2.0))


@torch.no_grad()
def generate_sample(model: HChunking, prompt: bytes, max_new_bytes: int, config: ModelConfig, temperature: float = 0.7, top_k: int = 24):
    model.eval()
    ctx = list(prompt)
    for _ in range(max_new_bytes):
        x = torch.tensor(ctx[-config.seq_len:], dtype=torch.long, device=config.device).unsqueeze(0)
        with torch.amp.autocast(device_type=config.device.type, dtype=torch.bfloat16, enabled=(config.device.type == "cuda")):
            logits, _, _ = model(x)
        step_logits = logits[0, -1].float() / max(temperature, 1e-5)
        if top_k > 0:
            tv, ti = torch.topk(step_logits, min(top_k, step_logits.shape[-1]), dim=-1)
            flt = torch.full_like(step_logits, float("-inf"))
            flt.scatter_(dim=-1, index=ti, src=tv)
            probs = torch.softmax(flt, dim=-1)
        else:
            probs = torch.softmax(step_logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        ctx.append(nxt)
    return bytes(ctx[len(prompt):])


def save_ckpt(path: str, model, optim, sched, step: int, config: ModelConfig):
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "sched": sched.state_dict() if sched is not None else None,
            "step": step,
            "config": config,
        },
        tmp,
    )
    os.replace(tmp, path)


def main():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/english_wiki.txt")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--target-len", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--gen-bytes", type=int, default=192)
    parser.add_argument("--save-dir", default="checkpoints_scaled_ar")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    stage_dims = (256, 512, 768)
    config = ModelConfig(
        embed_dim=stage_dims[0],
        hidden_dim=stage_dims[0],
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=0.1,
        device=device,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        stage_dims=stage_dims,
        stage_target_lens=(args.target_len,) * len(stage_dims),
    )

    train_ds, val_ds = load_data(args.dataset, args.seq_len)
    use_pin = device.type == "cuda"
    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=4 if use_pin else 0, pin_memory=use_pin,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=2 if use_pin else 0, pin_memory=use_pin,
    )

    model = HChunking(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    warmup = min(500, max(1, args.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lambda s: float(s + 1) / float(warmup)
        if s < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    os.makedirs(args.save_dir, exist_ok=True)
    latest_path = os.path.join(args.save_dir, "latest.pt")
    best_path = os.path.join(args.save_dir, "best.pt")
    step = 0
    best_bpb = float("inf")

    if args.resume and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        if ckpt.get("sched") is not None:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        print(f"Resumed from {latest_path} at step {step}/{args.steps}", flush=True)

    print(
        f"=== Scaled 3-Level AR Run ===\n"
        f"Dataset: {args.dataset} | Params: {n_params:,} | StageDims: {stage_dims} | "
        f"Steps: {args.steps} | BS: {args.batch_size}x{args.grad_accum} | SeqLen: {args.seq_len} | AMP: {args.amp}",
        flush=True,
    )

    use_amp = args.amp and device.type == "cuda"
    prompt = b"The history of science in the twentieth century"
    val_sample_x = val_ds[1][0][:160]
    t0 = time.perf_counter()
    model.train()
    accum_loss = 0.0
    micro = 0
    optim.zero_grad()

    while step < args.steps:
        for x, y in train_dl:
            if step >= args.steps:
                break
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, ratio_loss, _ = model(x)
                ce = torch.nn.functional.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))
                loss = (ce + 0.03 * ratio_loss) / args.grad_accum
            loss.backward()
            accum_loss += ce.item() / args.grad_accum
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1

                if step % 250 == 0 or step == args.steps:
                    elapsed_min = (time.perf_counter() - t0) / 60.0
                    print(
                        f"  step {step:>5}/{args.steps} ({elapsed_min:.1f}m) | "
                        f"train_bpb={accum_loss / math.log(2):.4f}",
                        flush=True,
                    )
                accum_loss = 0.0

                if step % args.eval_every == 0 or step == args.steps:
                    val_bpb = eval_bpb(model, val_dl, config)
                    save_ckpt(latest_path, model, optim, sched, step, config)
                    if val_bpb < best_bpb:
                        best_bpb = val_bpb
                        save_ckpt(best_path, model, optim, sched, step, config)
                    gen_bytes = generate_sample(model, prompt, args.gen_bytes, config)
                    gen_txt = (prompt + gen_bytes).decode("utf-8", errors="replace")
                    with torch.no_grad():
                        _, _, bs = model(val_sample_x.unsqueeze(0).to(device), return_hierarchy=True)
                    chunk_lines = format_level_chunks(bytes(val_sample_x.tolist()), bs)
                    print(f"\n--- EVAL step {step} | val_bpb={val_bpb:.4f} (best={best_bpb:.4f}) ---")
                    print(f"  Sample: {gen_txt!r}")
                    for line in chunk_lines:
                        print(line)
                    print("", flush=True)
                    model.train()
            else:
                if micro % args.grad_accum == 1:
                    pass
                continue
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
