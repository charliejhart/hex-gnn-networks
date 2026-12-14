"""Train one model and report its results on held-out games.

    python -m hexgnn.train --model hexgrid --out runs/hexgrid

The epoch with the lowest validation loss is kept. The test set is used once,
on that epoch's weights.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import board as hb
from . import data as hd
from . import models as hm

NEG = -1e9

# Test results are also reported by stage of the game: the number of stones
# on the board when the move is chosen.
STAGES = {"opening (1-14 stones)": (1, 14), "middle (15-29)": (15, 29), "late (30+)": (30, hb.NUM_CELLS)}


def grid_outputs(model, batch):
    """Per-position policy loss, top-1 and top-3 hits, and stone count."""
    policy, value = model(batch.x)
    policy, value = policy.float(), value.float()  # losses in float32 under autocast
    logits = policy.masked_fill(~batch.legal, NEG)
    policy_loss = -(batch.target * torch.log_softmax(logits, dim=-1)).sum(-1)
    best = batch.target.argmax(-1, keepdim=True)
    top3 = logits.topk(3, dim=-1).indices
    top1_hit = (top3[:, :1] == best).any(-1)
    top3_hit = (top3 == best).any(-1)
    stones = (~batch.legal).sum(-1)
    return value, policy_loss, top1_hit, top3_hit, stones


def graph_outputs(model, batch):
    num_graphs = len(batch.value)
    policy, value = model(batch.x, batch.edge_index, batch.batch, num_graphs)
    policy, value = policy.float(), value.float()  # losses in float32 under autocast
    logits = policy.masked_fill(~batch.legal, NEG)
    index = batch.batch
    device = logits.device
    zeros = torch.zeros(num_graphs, device=device)

    graph_max = torch.full((num_graphs,), NEG, device=device).scatter_reduce(
        0, index, logits, reduce="amax", include_self=True)
    shifted = logits - graph_max[index]
    log_p = shifted - zeros.index_add(0, index, shifted.exp()).log()[index]
    policy_loss = -zeros.index_add(0, index, batch.target * log_p)

    # Rank of each node's logit within its graph (0 = highest).
    order = torch.argsort(logits, descending=True, stable=True)
    order = order[torch.argsort(index[order], stable=True)]
    start = torch.zeros(num_graphs + 1, dtype=torch.long, device=device)
    start[1:] = torch.bincount(index, minlength=num_graphs).cumsum(0)
    rank = torch.empty_like(index)
    rank[order] = torch.arange(len(order), device=device) - start[index[order]]

    target_max = zeros.scatter_reduce(0, index, batch.target, reduce="amax", include_self=True)
    is_best = (batch.target == target_max[index]) & batch.legal
    top1_hit = zeros.index_add(0, index, (is_best & (rank < 1)).float()) > 0
    top3_hit = zeros.index_add(0, index, (is_best & (rank < 3)).float()) > 0
    empty = zeros.index_add(0, index, batch.legal.float())
    stones = hb.NUM_CELLS - empty.long()
    return value, policy_loss, top1_hit, top3_hit, stones


def run_epoch(model, loader, device, optimiser=None, value_weight=0.5, by_stage=False, amp=False):
    """One pass over the loader, training if an optimiser is given. With amp
    set, the forward pass runs in bfloat16 where it is safe (torch.autocast),
    which is faster on GPUs with tensor cores. bfloat16 has the range of
    float32, so it needs no loss scaling."""
    training = optimiser is not None
    model.train(training)
    outputs = graph_outputs if model.graph_input else grid_outputs
    rows = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
                value, policy_loss, top1, top3, stones = outputs(model, batch)
            value_error = (value - batch.value) ** 2
            loss = (1 - value_weight) * policy_loss.mean() + value_weight * value_error.mean()
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            rows.append(torch.stack([
                policy_loss.detach(), value_error.detach(), top1.float(), top3.float(),
                (torch.sign(value.detach()) == batch.value).float(), stones.float()], dim=1).cpu())
    rows = torch.cat(rows)

    def summarise(r):
        policy_loss, value_mse = r[:, 0].mean().item(), r[:, 1].mean().item()
        return {"loss": (1 - value_weight) * policy_loss + value_weight * value_mse,
                "policy_loss": policy_loss, "value_mse": value_mse,
                "policy_top1": r[:, 2].mean().item(), "policy_top3": r[:, 3].mean().item(),
                "value_acc": r[:, 4].mean().item(), "positions": len(r)}

    result = summarise(rows)
    if by_stage:
        result["by_stage"] = {name: summarise(rows[(rows[:, 5] >= lo) & (rows[:, 5] <= hi)])
                              for name, (lo, hi) in STAGES.items()}
    return result


def time_per_position(model, collate, indices, device, repeats=200):
    """Median milliseconds for one forward pass on a single position."""
    model.eval()
    times = []
    with torch.no_grad():
        for i in range(repeats + 10):
            batch = collate([indices[i % len(indices)]]).to(device)
            start = time.perf_counter()
            if model.graph_input:
                model(batch.x, batch.edge_index, batch.batch, 1)
            else:
                model(batch.x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 10:
                times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=hm.MODEL_NAMES, required=True)
    parser.add_argument("--dissertation", action="store_true",
                        help="use the dissertation's configuration: no residual connections, no batch norm in GraphSAGE")
    parser.add_argument("--games", default="data/games.txt.gz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better validation loss")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-rotate", action="store_true", help="do not rotate training positions for the grid models")
    parser.add_argument("--max-games", type=int, help="use only the first N games (for quick checks)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="train in float32 on the GPU, without autocast")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # On Ampere and later GPUs, run float32 matrix multiplies on the tensor cores.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    positions = hd.load_positions(args.games, args.max_games)
    train_idx, val_idx, test_idx = hd.split_by_game(positions, seed=args.seed)
    model = hm.build(args.model, dissertation=args.dissertation).to(device)
    amp = device.type == "cuda" and not args.no_amp
    if model.graph_input:
        train_collate = eval_collate = hd.GraphCollate(positions)
    else:
        train_collate = hd.GridCollate(positions, rotate=not args.no_rotate)
        eval_collate = hd.GridCollate(positions)

    def loader(indices, collate, shuffle):
        return DataLoader(indices, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate,
                          num_workers=args.workers, persistent_workers=args.workers > 0)

    train_loader = loader(train_idx, train_collate, True)
    val_loader = loader(val_idx, eval_collate, False)
    test_loader = loader(test_idx, eval_collate, False)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_params = sum(p.numel() for p in model.parameters())
    config = "dissertation" if args.dissertation else "default"
    print(f"{args.model} ({config}): {num_params} parameters; {positions.num_games} games, "
          f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)} train/val/test positions; {device}")

    best_loss, best_epoch, stale = float("inf"), 0, 0
    with open(out / "epochs.jsonl", "w") as log:
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train = run_epoch(model, train_loader, device, optimiser, amp=amp)
            val = run_epoch(model, val_loader, device, amp=amp)
            log.write(json.dumps({"epoch": epoch, "train": train, "val": val}) + "\n")
            log.flush()
            print(f"epoch {epoch}: train loss {train['loss']:.4f}, val loss {val['loss']:.4f}, "
                  f"val top-1 {val['policy_top1']:.3f}, val value acc {val['value_acc']:.3f} "
                  f"({time.time() - start:.0f}s)")
            if val["loss"] < best_loss:
                best_loss, best_epoch, stale = val["loss"], epoch, 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    test = run_epoch(model, test_loader, device, by_stage=True)
    ms = time_per_position(model, eval_collate, test_idx, device)
    results = {"model": args.model, "config": config, "parameters": num_params, "best_epoch": best_epoch,
               "games": positions.num_games, "test": test,
               "ms_per_position": ms, "timing_device": str(device)}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"test (epoch {best_epoch}): top-1 {test['policy_top1']:.3f}, top-3 {test['policy_top3']:.3f}, "
          f"value acc {test['value_acc']:.3f}, value MSE {test['value_mse']:.3f}; {ms:.2f} ms per position")


if __name__ == "__main__":
    main()
