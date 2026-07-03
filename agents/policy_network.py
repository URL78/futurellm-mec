"""
agents/policy_network.py
==========================
PolicyNetwork — small neural network (~2M parameters) that makes
fast, precise offloading decisions.

Why this exists (two jobs):
  1. FALLBACK: when LLM inference exceeds the task deadline,
     this network answers in <1ms instead of waiting 300-2000ms
     for the LLM. This is Innovation 2 in action.
  2. REFINEMENT: LLMs are weak at precise arithmetic. When wait
     times are close (Server 1: 72ms vs Server 3: 68ms), the LLM
     may reason incorrectly. This network sees exact numbers and
     can correct or validate the LLM's choice.

Architecture:
  Input  (45 features) → Hidden (64) → ReLU → Hidden (64) → ReLU
        → Output (num_servers+1) → Softmax

  Same numeric state vector as MECEnvironment._build_state()["numeric"]
  Output: probability distribution over actions [0, 1, ..., num_servers]

This network is trained with simple supervised learning first
(imitating the Greedy agent), then can optionally be fine-tuned
alongside the LLM during GRPO (Phase 5).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional
from agents.base_agent import BaseAgent


class PolicyNetwork(nn.Module):
    """
    Small feedforward network for fast MEC offloading decisions.

    Input dim: 45 (10 max servers × 4 features + device(2) + task(3))
    matches MECEnvironment.state_dim — see simulator/environment.py
    """

    def __init__(self, input_dim: int = 45, hidden_dim: int = 64, num_actions: int = 5):
        super().__init__()
        self.input_dim   = input_dim
        self.hidden_dim  = hidden_dim
        self.num_actions = num_actions

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_actions),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier initialisation — standard practice for ReLU networks."""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor of shape (batch, input_dim)
        Returns:
            logits of shape (batch, num_actions) — apply softmax for probabilities
        """
        return self.net(x)

    def predict_action(self, x: torch.Tensor, deterministic: bool = True) -> int:
        """
        Predict a single action from a state tensor.
        deterministic=True → argmax (best action)
        deterministic=False → sample from probability distribution (for GRPO)
        """
        with torch.no_grad():
            logits = self.forward(x.unsqueeze(0))
            probs  = F.softmax(logits, dim=-1)

            if deterministic:
                return int(torch.argmax(probs, dim=-1).item())
            else:
                return int(torch.multinomial(probs, num_samples=1).item())

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PolicyNetworkAgent(BaseAgent):
    """
    Wraps PolicyNetwork to match the BaseAgent interface.
    Can be used standalone or as the fallback inside LLMAgent/HybridAgent.
    """

    def __init__(
        self,
        num_servers: int = 4,
        hidden_dim: int = 64,
        device: str = "cpu",
        checkpoint_path: Optional[str] = None,
    ):
        super().__init__(num_servers, name="PolicyNetworkAgent")

        self.device_str = device
        self.torch_device = torch.device(device)

        self.network = PolicyNetwork(
            input_dim=45,
            hidden_dim=hidden_dim,
            num_actions=num_servers + 1,
        ).to(self.torch_device)

        if checkpoint_path:
            self.load(checkpoint_path)

        self.network.eval()  # inference mode by default

    def decide(self, state: Dict[str, Any]) -> int:
        """
        Make a decision using the policy network.
        Very fast — typically < 1ms on CPU.
        """
        numeric = state.get("numeric")
        if numeric is None:
            return 1  # safe fallback if state malformed

        x = torch.tensor(numeric, dtype=torch.float32, device=self.torch_device)
        return self.network.predict_action(x, deterministic=True)

    def train_mode(self):
        self.network.train()

    def eval_mode(self):
        self.network.eval()

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)
        print(f"Policy network saved to {path}")

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path, map_location=self.torch_device))
        print(f"Policy network loaded from {path}")

    def __repr__(self) -> str:
        return (
            f"PolicyNetworkAgent(servers={self.num_servers}, "
            f"params={self.network.num_parameters():,})"
        )
