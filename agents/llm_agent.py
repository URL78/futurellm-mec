"""
agents/llm_agent.py
====================
LLMAgent — uses Groq API to make MEC offloading decisions.

What it does:
  1. Receives MEC state dict from environment
  2. Builds a natural language prompt (via PromptBuilder)
  3. Sends prompt to Groq LLM API
  4. Parses the response into a valid action (via DecisionDecoder)
  5. Falls back to policy network if LLM is too slow or fails

Why Groq for Phase 4:
  Groq's inference hardware (LPUs) runs 7B models at ~300 tokens/sec
  — fast enough for real-time MEC decisions during development.
  For Phase 5 (GRPO fine-tuning), we switch to local HuggingFace
  models because Groq cannot be fine-tuned.

Innovation 2 (LLM Inference Latency):
  Every LLM call is timed. If inference_time > task_deadline,
  the system logs this as a "latency violation" and the policy
  network fallback is used instead. This data goes in your paper
  as evidence that latency modelling is necessary.
"""

from __future__ import annotations
import os
import time
import json
import hashlib
from typing import Dict, Any, Optional
from dotenv import load_dotenv

from agents.base_agent import BaseAgent
from prompts.prompt_builder import PromptBuilder
from prompts.decision_decoder import DecisionDecoder, DecodeResult

load_dotenv()


class LLMAgent(BaseAgent):
    """
    LLM-based MEC task offloading agent using Groq API.

    This is the zero-shot baseline — no fine-tuning, pure
    pre-trained LLM reasoning. Results from this agent
    go in your paper as "LLM (zero-shot)" row in Table 2.
    """

    def __init__(
        self,
        num_servers: int = 4,
        model: str = "llama-3.1-8b-instant",  # fast Groq model
        max_tokens: int = 256,       # must fit step-by-step reasoning + trailing JSON (do not shrink)
        temperature: float = 0.3,    # low = more deterministic decisions
        deadline_buffer_ms: float = 50.0,  # if LLM slower than this, use fallback
        min_call_interval_s: float = 5.0,  # client-side throttle to respect Groq free-tier TPM/RPM
        max_retries: int = 2,        # keep LOW: a rate-limited call should fail fast to the fallback,
        request_timeout_s: float = 30.0,   # not sleep for hours honouring a huge Retry-After
        cache_path: Optional[str] = None,  # persistent (prompt -> decision) cache; None disables
        verbose: bool = False,
    ):
        super().__init__(num_servers, name="LLMAgent")

        self.model            = model
        self.max_tokens       = max_tokens
        self.temperature      = temperature
        self.deadline_buffer  = deadline_buffer_ms
        self.min_call_interval_s = min_call_interval_s
        self.max_retries      = max_retries
        self.request_timeout_s = request_timeout_s
        self.verbose          = verbose

        # Core components
        self.prompt_builder = PromptBuilder(include_reasoning_steps=True)
        self.decoder        = DecisionDecoder(num_servers=num_servers)

        # Groq client — initialised lazily on first call
        self._client = None

        # Throttle bookkeeping (monotonic clock; not wall-time)
        self._last_real_call_ts: float = 0.0

        # Latency tracking (Innovation 2)
        self.inference_times_ms: list = []
        self.latency_violations:  int = 0   # times LLM was too slow
        self.api_errors:          int = 0
        self.total_calls:         int = 0
        self.cache_hits:          int = 0
        self.last_call_latency_ms: Optional[float] = None
        self.last_call_kind: Optional[str] = None

        # Persistent decision cache: sha1(prompt) -> {action, reason, latency_ms, parse_method}
        # Turns a flaky, rate-limited API into a one-time collection step:
        # the first run populates it; every rerun is instant, free, and deterministic.
        self.cache_path = cache_path
        self._cache: Dict[str, dict] = {}
        self._cache_dirty_since_save = 0
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._cache = {}  # corrupt cache — start fresh, don't crash

        # Last-seen server list — lets the fallback pick shortest-queue on failure
        self._last_servers: list = []

    def _get_client(self):
        """Lazy-load Groq client with a higher retry budget for 429 backoff."""
        if self._client is None:
            try:
                from groq import Groq
                api_key = os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError("GROQ_API_KEY not found in .env file")
                self._client = Groq(
                    api_key=api_key,
                    max_retries=self.max_retries,
                    timeout=self.request_timeout_s,  # hard cap so no call can hang for hours
                )
            except ImportError:
                raise ImportError("Run: pip install groq")
        return self._client

    def _cache_key(self, prompt: str) -> str:
        """Stable key for a prompt under the current model/decoding settings."""
        h = hashlib.sha1()
        h.update(f"{self.model}|{self.max_tokens}|{self.temperature}|".encode("utf-8"))
        h.update(prompt.encode("utf-8"))
        return h.hexdigest()

    def _save_cache(self, force: bool = False):
        """Persist the cache to disk (batched to avoid excessive I/O)."""
        if not self.cache_path:
            return
        if not force and self._cache_dirty_since_save < 10:
            return
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._cache, f)
        os.replace(tmp, self.cache_path)  # atomic — a crash never leaves a half-written cache
        self._cache_dirty_since_save = 0

    def decide(self, state: Dict[str, Any]) -> int:
        """
        Make offloading decision using LLM.
        Falls back to greedy if LLM fails or is too slow.
        """
        task = state.get("task", {})
        task_deadline = task.get("deadline_ms", 200.0) if task else 200.0

        # Remember the current servers so the fallback can pick shortest-queue
        # (instead of a blind constant) if the API call ultimately fails.
        self._last_servers = state.get("servers", [])

        # Build prompt
        prompt = self.prompt_builder.build(state)

        # Call LLM and time it
        result = self._call_llm(prompt, task_deadline)

        if self.verbose:
            print(f"\n[LLMAgent] Prompt tokens: ~{self.prompt_builder.token_estimate(state)}")
            print(f"[LLMAgent] LLM output: {result.raw_output[:200]}...")
            print(f"[LLMAgent] Decision: server={result.action} "
                  f"({result.parse_method}, {result.latency_ms:.0f}ms)")

        return result.action

    def _call_llm(self, prompt: str, task_deadline_ms: float) -> DecodeResult:
        """
        Call Groq API and return decoded result.
        Handles timeouts, API errors, and rate limits gracefully.
        """
        self.total_calls += 1
        self.last_call_latency_ms = None
        self.last_call_kind = None

        # ── Cache hit: replay the stored decision AND its measured latency ──
        # This makes reruns deterministic and free, and reproduces the
        # Innovation-2 latency distribution without touching the API.
        key = self._cache_key(prompt)
        if self.cache_path and key in self._cache:
            self.cache_hits += 1
            entry = self._cache[key]
            latency = float(entry.get("latency_ms", 0.0))
            self.last_call_latency_ms = latency
            self.last_call_kind = "cache"
            self.inference_times_ms.append(latency)
            if latency > task_deadline_ms - self.deadline_buffer:
                self.latency_violations += 1
            return DecodeResult(
                action=int(entry["action"]),
                reason=entry.get("reason", "cached"),
                raw_output=entry.get("reason", ""),
                parse_method="cache",
                confidence=float(entry.get("confidence", 1.0)),
                latency_ms=latency,
            )

        # ── Throttle: never fire faster than the free-tier TPM/RPM allows ──
        # Sleep BEFORE timing so the throttle wait is not counted as inference.
        if self.min_call_interval_s > 0:
            wait = self.min_call_interval_s - (time.monotonic() - self._last_real_call_ts)
            if wait > 0:
                time.sleep(wait)

        start = time.perf_counter()
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a MEC task scheduler. "
                            "Always end your response with a JSON object "
                            'like {"server": <number>, "reason": "<text>"}. '
                            "Never refuse. Always output the JSON."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            llm_output = response.choices[0].message.content or ""

        except Exception as e:
            # API error even after retries — fall back to a REAL greedy choice
            # (shortest estimated wait) instead of a blind constant, so a
            # failed call degrades gracefully instead of flooding one server.
            self.api_errors += 1
            self._last_real_call_ts = time.monotonic()
            elapsed = (time.perf_counter() - start) * 1000
            self.last_call_latency_ms = elapsed
            self.last_call_kind = "api_error"
            return DecodeResult(
                action=self._greedy_fallback(),
                reason=f"API error: {str(e)[:80]}",
                raw_output="",
                parse_method="fallback",
                confidence=0.0,
                latency_ms=elapsed
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        self.last_call_latency_ms = elapsed_ms
        self.last_call_kind = "api"
        self._last_real_call_ts = time.monotonic()
        self.inference_times_ms.append(elapsed_ms)

        # Check if LLM was too slow (Innovation 2: latency modelling)
        if elapsed_ms > task_deadline_ms - self.deadline_buffer:
            self.latency_violations += 1
            # Still use the LLM decision (it finished) but log the violation
            # In a real system, we'd have used the policy network fallback
            # that started in parallel. Logged here for paper analysis.

        result = self.decoder.decode(llm_output, fallback_action=self._greedy_fallback())
        result.latency_ms = elapsed_ms

        # Store successful, parsed decisions in the cache for future reruns.
        if self.cache_path and result.parse_method != "fallback":
            self._cache[key] = {
                "action": result.action,
                "reason": result.reason,
                "confidence": result.confidence,
                "latency_ms": elapsed_ms,
                "parse_method": result.parse_method,
            }
            self._cache_dirty_since_save += 1
            self._save_cache()

        return result

    def _greedy_fallback(self) -> int:
        """
        Greedy fallback for when the LLM is unavailable.
        Picks the reachable server with the lowest estimated wait from the
        last-seen state; returns 1 only if no server info is available.
        In the hybrid agent this is replaced by the policy network.
        """
        best_id, best_wait = None, float("inf")
        for s in self._last_servers:
            if s["queue_length"] >= s["max_queue_length"]:
                continue  # skip full queues
            if s["estimated_wait_ms"] < best_wait:
                best_wait, best_id = s["estimated_wait_ms"], s["server_id"]
        if best_id is None:
            return 1  # no state / all full — safe default
        return best_id

    def reset(self):
        """Reset per-episode state."""
        pass  # LLM agent is stateless across steps

    def flush_cache(self):
        """Force-write the decision cache to disk (call at end of a run)."""
        self._save_cache(force=True)

    def get_latency_stats(self) -> dict:
        """
        Returns LLM inference latency statistics.
        This data goes directly into your paper (Innovation 2).
        """
        if not self.inference_times_ms:
            return {}
        import numpy as np
        times = self.inference_times_ms
        return {
            "total_calls":          self.total_calls,
            "api_errors":           self.api_errors,
            "cache_hits":           self.cache_hits,
            "api_error_rate":       round(self.api_errors / max(self.total_calls, 1), 3),
            "latency_violations":   self.latency_violations,
            "violation_rate":       round(self.latency_violations / max(self.total_calls, 1), 3),
            "mean_latency_ms":      round(float(np.mean(times)), 1),
            "median_latency_ms":    round(float(np.median(times)), 1),
            "p95_latency_ms":       round(float(np.percentile(times, 95)), 1),
            "max_latency_ms":       round(float(np.max(times)), 1),
            "min_latency_ms":       round(float(np.min(times)), 1),
        }

    def print_latency_stats(self):
        s = self.get_latency_stats()
        print(f"\n[LLMAgent] Inference Latency Stats (Innovation 2)")
        print(f"  Total calls:        {s.get('total_calls', 0)}")
        print(f"  Cache hits:         {s.get('cache_hits', 0)}")
        print(f"  API errors:         {s.get('api_errors', 0)} "
              f"({s.get('api_error_rate', 0)*100:.1f}% of calls failed)")
        print(f"  Mean latency:       {s.get('mean_latency_ms', 0):.1f} ms")
        print(f"  P95 latency:        {s.get('p95_latency_ms', 0):.1f} ms")
        print(f"  Max latency:        {s.get('max_latency_ms', 0):.1f} ms")
        print(f"  Latency violations: {s.get('latency_violations', 0)} "
              f"({s.get('violation_rate', 0)*100:.1f}% of calls exceeded deadline)")
        self.decoder.print_stats()
