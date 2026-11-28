"""
simulator/channel_model.py
===========================
ChannelModel — models the wireless channel between device and servers.

Transfer time depends on:
  - task size (KB)
  - channel bandwidth (Mbps)
  - current channel quality (SNR, congestion)

This affects both latency calculation and the offloading decision:
  a high-quality server may still be slow if the channel is bad.
"""

from __future__ import annotations
import random
import math
from typing import Optional


class ChannelModel:
    """
    Simple stochastic channel model for MEC simulation.

    The channel quality fluctuates over time (Rayleigh fading model,
    simplified). During each time step the channel has a base SNR
    that's perturbed by noise.
    """

    def __init__(
        self,
        bandwidth_mbps: float = 100.0,
        noise_factor: float = 0.1,        # std dev as fraction of bandwidth
        propagation_delay_ms: float = 2.0, # fixed base latency
        seed: Optional[int] = None,
    ):
        self.bandwidth_mbps = bandwidth_mbps
        self.noise_factor = noise_factor
        self.propagation_delay_ms = propagation_delay_ms
        self._current_quality: float = 1.0   # 0.0 (bad) to 1.0 (perfect)
        self._seed = seed
        self._rng = random.Random(seed)

    def transfer_time_ms(self, size_kb: float) -> float:
        """
        Compute transfer time in ms for a task of given size.

        Formula:
          effective_bandwidth = bandwidth × channel_quality
          transfer_time = (size_kb × 8 / 1000) / effective_bandwidth_mbps × 1000
          = size_kb × 8 / effective_bandwidth_mbps    (ms)

        Plus propagation delay.
        """
        effective_bw = self.bandwidth_mbps * self._current_quality
        effective_bw = max(0.1, effective_bw)  # avoid division by zero
        transfer_ms = (size_kb * 8.0 / 1000.0) / effective_bw * 1000.0
        return self.propagation_delay_ms + transfer_ms

    def update(self):
        """
        Update channel quality for the next time step.
        Uses a first-order Markov model: quality drifts slowly.
        """
        # Random walk with mean-reversion toward 1.0
        drift = self._rng.gauss(0, self.noise_factor)
        self._current_quality = self._current_quality * 0.95 + 0.05 + drift
        self._current_quality = max(0.2, min(1.0, self._current_quality))

    def reset(self):
        self._current_quality = 1.0
        self._rng = random.Random(self._seed)

    @property
    def current_quality(self) -> float:
        return round(self._current_quality, 3)

    def get_state_dict(self) -> dict:
        return {
            "bandwidth_mbps": self.bandwidth_mbps,
            "channel_quality": self.current_quality,
            "effective_bandwidth_mbps": round(self.bandwidth_mbps * self._current_quality, 2),
            "propagation_delay_ms": self.propagation_delay_ms,
        }
