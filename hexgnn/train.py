"""Train one model and report its accuracy on held-out games.

    python -m hexgnn.train --model hexgrid --out runs/hexgrid

The epoch with the lowest validation loss is kept. The test set is used once,
on that epoch's weights.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import data as hd
from . import models as hm

NEG = -1e9


def grid_metrics(policy, value, batch):
    logits = policy.masked_fill(~batch.legal, NEG)
    log_p = torch.log_softmax(logits, dim=-1)
    policy_loss = -(batch.target * log_p).sum(-1).mean()
    predicted = logits.argmax(-1)
    best = batch.target.argmax(-1)
    return policy_loss, (predicted == best).float().sum(), len(best)


def graph_metrics(policy, value, batch):
    num_graphs = len(batch.value)
    logits = policy.masked_fill(~batch.legal, NEG)
    index = batch.batch
    graph_max = torch.full((num_graphs,), NEG, device=logits.device).scatter_reduce(
        0, index, logits, reduce="amax", include_self=True)
    shifted = logits - graph_max[index]
    log_norm = torch.zeros(num_graphs, device=logits.device).index_add_(0, index, shifted.exp()).log()
    log_p = shifted - log_norm[index]
    policy_loss = -torch.zeros(num_graphs, device=logits.device).index_add_(
        0, index, batch.target * log_p).mean()

    target_max = torch.zeros(num_graphs, device=logits.device).scatter_reduce(
        0, index, batch.target, reduce="amax", include_self=True)
    hit = (logits == graph_max[index]) & (batch.target == target_max[index]) & batch.legal
    correct = torch.zeros(num_graphs, device=logits.device).index_add_(0, index, hit.float()).clamp(max=1)
    return policy_loss, correct.sum(), num_graphs


def run_epoch(model, loader, device, optimiser=None, value_weight=0.5):
    training = optimiser is not None
    model.train(training)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "loss": 0.0,
              "policy_acc": 0.0, "value_acc": 0.0}
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            if model.graph_input:
                policy, value = model(batch.x, batch.edge_index, batch.batch, len(batch.value))
                policy_loss, policy_correct, n = graph_metrics(policy, value, batch)
            else:
                policy, value = model(batch.x)
                policy_loss, policy_correct, n = grid_metrics(policy, value, batch)
            value_loss = torch.nn.functional.mse_loss(value, batch.value)
            loss = (1 - value_weight) * policy_loss + value_weight * value_loss
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            totals["policy_loss"] += policy_loss.item() * n
            totals["value_loss"] += value_loss.item() * n
            totals["loss"] += loss.item() * n
            totals["policy_acc"] += policy_correct.item()
            totals["value_acc"] += (torch.sign(value) == batch.value).float().sum().item()
            count += n
    return {k: v / count for k, v in totals.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=hm.MODEL_NAMES, required=True)
    parser.add_argument("--games", default="data/games.txt.gz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better validation loss")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-games", type=int, help="use only the first N games (for quick checks)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    positions = hd.load_positions(args.games, args.max_games)
    train_idx, val_idx, test_idx = hd.split_by_game(positions, seed=args.seed)
    model = hm.build(args.model).to(device)
    collate = (hd.GraphCollate if model.graph_input else hd.GridCollate)(positions)

    def loader(indices, shuffle):
        return DataLoader(indices, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate,
                          num_workers=args.workers, persistent_workers=args.workers > 0)

    train_loader, val_loader, test_loader = loader(train_idx, True), loader(val_idx, False), loader(test_idx, False)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {num_params} parameters; {positions.num_games} games, "
          f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)} train/val/test positions; {device}")

    best_loss, best_epoch, stale = float("inf"), 0, 0
    with open(out / "epochs.jsonl", "w") as log:
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train = run_epoch(model, train_loader, device, optimiser)
            val = run_epoch(model, val_loader, device)
            log.write(json.dumps({"epoch": epoch, "train": train, "val": val}) + "\n")
            log.flush()
            print(f"epoch {epoch}: train loss {train['loss']:.4f}, val loss {val['loss']:.4f}, "
                  f"val policy acc {val['policy_acc']:.3f}, val value acc {val['value_acc']:.3f} "
                  f"({time.time() - start:.0f}s)")
            if val["loss"] < best_loss:
                best_loss, best_epoch, stale = val["loss"], epoch, 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    test = run_epoch(model, test_loader, device)
    results = {"model": args.model, "parameters": num_params, "best_epoch": best_epoch,
               "games": positions.num_games, "test_positions": len(test_idx), "test": test}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"test (epoch {best_epoch}): policy acc {test['policy_acc']:.3f}, value acc {test['value_acc']:.3f}")


if __name__ == "__main__":
    main()
