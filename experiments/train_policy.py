"""
experiments/train_policy.py
============================
Trains the PolicyNetwork by supervised imitation of the Greedy agent.

Why this exists (the missing Phase-4 piece):
  The HybridAgent uses the PolicyNetwork as its fast fallback for when
  the LLM is too slow or fails. Out of the box that network has RANDOM
  weights (Xavier init) — so the "fallback" would make random decisions
  and sink the Hybrid agent's numbers.

  This script gives the network a competent floor: it learns to imitate
  the Greedy agent (shortest-estimated-wait). After training, the Hybrid
  fallback is at least as good as Greedy, and the LLM only needs to add
  value on top of that — which is exactly the research claim.

What it does:
  1. Runs GreedyAgent on the SAME env config as run_baselines.make_env
     and records (numeric_state, greedy_action) pairs — one per real task.
  2. Trains PolicyNetwork with cross-entropy to predict Greedy's action.
  3. Reports imitation accuracy on a held-out split.
  4. Saves the checkpoint to experiments/results/policy_net.pt
     (this is what run_llm.py / HybridAgent load).

Run from project root:
    python experiments/train_policy.py

Runtime: ~1-2 minutes on CPU (no API calls, no GPU needed).
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn

# Reuse the EXACT same environment construction as the baselines so the
# network is trained on the same dynamics the Hybrid agent will face.
from experiments.run_baselines import make_env, NUM_SERVERS, SEED
from agents.greedy_agent import GreedyAgent
from agents.policy_network import PolicyNetworkAgent

# ── Config ────────────────────────────────────────────────────────
DATASET_EPISODES = 60          # how many Greedy episodes to record
EPOCHS           = 40
BATCH_SIZE       = 128
LR               = 1e-3
VAL_FRACTION     = 0.15        # held-out split for honest accuracy
CHECKPOINT_PATH  = os.path.join(
    os.path.dirname(__file__), "results", "policy_net.pt"
)
# ──────────────────────────────────────────────────────────────────


def collect_dataset(num_episodes: int):
    """
    Run GreedyAgent and record (numeric_state, action) for every step
    that has a real task to decide on. Returns (X, y) numpy arrays.
    """
    env = make_env(seed=SEED)
    teacher = GreedyAgent(num_servers=NUM_SERVERS)

    X, y = [], []
    for ep in range(num_episodes):
        state = env.reset()
        teacher.reset()
        for _ in range(env.max_episode_steps):
            # Only record steps where an actual task is pending — those are
            # the states the network is ever asked to score at inference.
            if state.get("task"):
                action = teacher.decide(state)
                X.append(state["numeric"])
                y.append(action)
            else:
                action = 0  # ignored by env when no task pending
            state, _, done, _ = env.step(action)
            if done:
                break
        if (ep + 1) % 10 == 0:
            print(f"    collected {ep+1}/{num_episodes} episodes — {len(X)} samples")

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


def train():
    print("\nFUTURELLM-MEC — Policy Network Training (imitate Greedy)")
    print("=" * 55)

    # ── 1. Build dataset ──────────────────────────────────────────
    print(f"\nCollecting dataset from {DATASET_EPISODES} Greedy episodes...")
    X, y = collect_dataset(DATASET_EPISODES)
    print(f"  Total samples: {len(X)}  |  feature dim: {X.shape[1]}")
    print(f"  Action distribution: "
          f"{ {int(a): int((y == a).sum()) for a in np.unique(y)} }")

    # ── 2. Train/val split (deterministic, seeded) ────────────────
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * VAL_FRACTION)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    Xtr, ytr = torch.tensor(X[train_idx]), torch.tensor(y[train_idx])
    Xva, yva = torch.tensor(X[val_idx]),   torch.tensor(y[val_idx])

    # ── 3. Model — same architecture the Hybrid agent will load ──
    agent = PolicyNetworkAgent(num_servers=NUM_SERVERS, device="cpu")
    net = agent.network
    print(f"\nModel: {agent}  ({net.num_parameters():,} parameters)")

    optim = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    # ── 4. Training loop ──────────────────────────────────────────
    print(f"\nTraining for {EPOCHS} epochs...")
    n = len(Xtr)
    for epoch in range(EPOCHS):
        net.train()
        epoch_perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = epoch_perm[i:i + BATCH_SIZE]
            xb, yb = Xtr[idx], ytr[idx]
            optim.zero_grad()
            logits = net(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(idx)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            net.eval()
            with torch.no_grad():
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
                va_acc = (net(Xva).argmax(1) == yva).float().mean().item()
            print(f"  epoch {epoch+1:>2}/{EPOCHS}  "
                  f"loss={total_loss/n:.4f}  "
                  f"train_acc={tr_acc*100:5.1f}%  val_acc={va_acc*100:5.1f}%")

    # ── 5. Final held-out accuracy ────────────────────────────────
    net.eval()
    with torch.no_grad():
        va_acc = (net(Xva).argmax(1) == yva).float().mean().item()
    print(f"\nFinal validation accuracy (imitation of Greedy): {va_acc*100:.1f}%")
    print("  (High = the fallback reliably reproduces Greedy's choices.)")

    # ── 6. Save checkpoint ────────────────────────────────────────
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    agent.save(CHECKPOINT_PATH)
    print(f"\nDone. HybridAgent can now load this via policy_checkpoint=...")


if __name__ == "__main__":
    train()
