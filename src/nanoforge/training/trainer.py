"""The training loop: mixed precision, gradient accumulation, the hand-rolled LR schedule,
gradient clipping, periodic eval + checkpointing. Batches come from the custom
`TokenizedTextDataset` / `DataLoader` in `nanoforge.data.dataset`.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path

import torch

from nanoforge.data.dataset import make_dataloader
from nanoforge.model.gpt import GPT
from nanoforge.training.config import Config
from nanoforge.training.scheduler import get_lr


def _cycle(loader):
    while True:
        yield from loader


@torch.no_grad()
def _estimate_loss(model, loaders: dict, eval_iters: int, device: str, ctx) -> dict:
    out = {}
    model.eval()
    for split, loader in loaders.items():
        losses = torch.zeros(eval_iters)
        it = _cycle(loader)
        for k in range(eval_iters):
            x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(cfg: Config) -> None:
    torch.manual_seed(cfg.training.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    ptdtype = dtype_map[cfg.training.dtype] if device == "cuda" else torch.float32
    use_amp = device == "cuda" and ptdtype != torch.float32
    ctx = torch.autocast(device_type="cuda", dtype=ptdtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(ptdtype == torch.float16))

    train_loader = make_dataloader(cfg.data.train_bin, cfg.data.block_size, cfg.training.batch_size)
    val_loader = make_dataloader(cfg.data.val_bin, cfg.data.block_size, cfg.training.batch_size)
    train_iter = _cycle(train_loader)

    model = GPT(
        vocab_size=cfg.model.vocab_size,
        n_layer=cfg.model.n_layer,
        n_head=cfg.model.n_head,
        n_embd=cfg.model.n_embd,
        max_seq_len=cfg.data.block_size,
        dropout=cfg.model.dropout,
        bias=cfg.model.bias,
        rope_theta=cfg.model.rope_theta,
        label_smoothing=cfg.model.label_smoothing,
    ).to(device)
    print(f"model has {model.num_params() / 1e6:.2f}M non-embedding parameters")

    if cfg.training.compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=(cfg.training.beta1, cfg.training.beta2),
        weight_decay=cfg.training.weight_decay,
    )

    out_dir = Path(cfg.training.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(cfg.training.max_iters):
        lr = get_lr(
            it, cfg.training.warmup_iters, cfg.training.lr_decay_iters,
            cfg.training.learning_rate, cfg.training.min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % cfg.training.eval_interval == 0:
            loaders = {"train": train_loader, "val": val_loader}
            losses = _estimate_loss(model, loaders, cfg.training.eval_iters, device, ctx)
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                checkpoint = {
                    "model": model.state_dict(),
                    "config": cfg,
                    "iter": it,
                    "val_loss": best_val_loss,
                }
                torch.save(checkpoint, out_dir / "ckpt.pt")

        last_loss = None
        for _ in range(cfg.training.grad_accum_steps):
            x, y = next(train_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.training.grad_accum_steps
            scaler.scale(loss).backward()
            last_loss = loss

        if cfg.training.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if it % cfg.training.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(
                f"iter {it}: loss {last_loss.item() * cfg.training.grad_accum_steps:.4f}, "
                f"lr {lr:.2e}, {dt * 1000:.0f}ms"
            )

    print("training complete.")
