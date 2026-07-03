"""
prompts/decision_decoder.py
============================
DecisionDecoder — safely parses LLM output into a valid action integer.

Why this exists:
  LLMs are non-deterministic. They will sometimes:
    - Output valid JSON: {"server": 2, "reason": "..."}  ← ideal
    - Output JSON with extra text before it
    - Output malformed JSON: {server: 2}
    - Output plain text: "I recommend Server 2"
    - Output nothing or refuse to answer
    - Output an out-of-range action: {"server": 99}

  Every one of these cases must be handled without crashing
  the simulation. The decoder extracts the best possible action
  from whatever the LLM returns, and falls back to action 1
  (Server 1) if nothing can be parsed.

  This is Production Engineering 101: never trust external input.
"""

from __future__ import annotations
import re
import json
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class DecodeResult:
    """Result of parsing one LLM response."""
    action: int             # final action (0=local, 1..N=server)
    reason: str             # LLM's explanation (or error message)
    raw_output: str         # original LLM text
    parse_method: str       # how we got the action: "json", "regex", "fallback"
    confidence: float       # 1.0=clean JSON, 0.5=regex, 0.0=fallback
    latency_ms: float = 0.0 # filled in by LLMAgent


class DecisionDecoder:
    """
    Parses LLM output into valid MEC actions.

    Tries three parsing strategies in order:
      1. JSON parse      → cleanest, most reliable
      2. Regex extract   → catches malformed JSON and plain text
      3. Fallback        → always returns a valid action

    Usage:
        decoder = DecisionDecoder(num_servers=4)
        result = decoder.decode(llm_output_string)
        action = result.action   # always valid, never crashes
    """

    def __init__(self, num_servers: int = 4):
        self.num_servers = num_servers
        self.valid_actions = set(range(num_servers + 1))  # 0..num_servers

        # Stats for logging
        self.json_parses   = 0
        self.regex_parses  = 0
        self.fallbacks     = 0

    def decode(self, llm_output: str, fallback_action: int = 1) -> DecodeResult:
        """
        Parse LLM output into a valid action.

        Args:
            llm_output: raw string from LLM
            fallback_action: action to use if all parsing fails

        Returns:
            DecodeResult with guaranteed valid .action
        """
        if not llm_output or not llm_output.strip():
            self.fallbacks += 1
            return DecodeResult(
                action=fallback_action, reason="Empty LLM output",
                raw_output="", parse_method="fallback", confidence=0.0
            )

        # Strategy 1: JSON parse
        result = self._try_json_parse(llm_output, fallback_action)
        if result:
            self.json_parses += 1
            return result

        # Strategy 2: Regex extraction
        result = self._try_regex_parse(llm_output, fallback_action)
        if result:
            self.regex_parses += 1
            return result

        # Strategy 3: Fallback
        self.fallbacks += 1
        return DecodeResult(
            action=fallback_action,
            reason=f"Could not parse LLM output. Using fallback action {fallback_action}.",
            raw_output=llm_output,
            parse_method="fallback",
            confidence=0.0
        )

    def _try_json_parse(self, text: str, fallback: int) -> Optional[DecodeResult]:
        """
        Try to find and parse a JSON object in the LLM output.
        Handles JSON embedded in longer text.
        """
        # Find the last JSON object in the text
        # (LLM often outputs reasoning first, then JSON at the end)
        json_matches = list(re.finditer(r'\{[^{}]*\}', text, re.DOTALL))

        for match in reversed(json_matches):  # try last one first
            try:
                obj = json.loads(match.group())
                if "server" in obj:
                    action = int(obj["server"])
                    if action in self.valid_actions:
                        return DecodeResult(
                            action=action,
                            reason=obj.get("reason", "No reason provided"),
                            raw_output=text,
                            parse_method="json",
                            confidence=1.0
                        )
                    else:
                        # Out of range — clamp to nearest valid
                        clamped = min(self.num_servers, max(0, action))
                        return DecodeResult(
                            action=clamped,
                            reason=f"Action {action} out of range, clamped to {clamped}",
                            raw_output=text,
                            parse_method="json",
                            confidence=0.7
                        )
            except (json.JSONDecodeError, ValueError, KeyError):
                continue

        return None

    def _try_regex_parse(self, text: str, fallback: int) -> Optional[DecodeResult]:
        """
        Extract server number from plain text using regex patterns.
        Catches outputs like:
          "I recommend Server 2"
          "server: 3"
          "assign to server 1"
          "action=2"
        """
        patterns = [
            r'"server"\s*:\s*(\d+)',          # "server": 2
            r'server\s*[=:]\s*(\d+)',         # server: 2 or server=2
            r'server\s+(\d+)',                # server 2
            r'action\s*[=:]\s*(\d+)',         # action: 2
            r'assign\s+to\s+server\s+(\d+)', # assign to server 2
            r'choose\s+server\s+(\d+)',       # choose server 2
            r'select\s+server\s+(\d+)',       # select server 2
            r'\bserver\b.*\b(\d+)\b',         # server ... 2 (loose)
        ]

        text_lower = text.lower()
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    action = int(match.group(1))
                    if action in self.valid_actions:
                        return DecodeResult(
                            action=action,
                            reason=f"Extracted from text via pattern: {pattern}",
                            raw_output=text,
                            parse_method="regex",
                            confidence=0.5
                        )
                except ValueError:
                    continue

        # Check for "local" mentions
        if re.search(r'\blocal\b|\bdevice\b|\bkeep.*local\b', text_lower):
            return DecodeResult(
                action=0,
                reason="LLM recommended local processing",
                raw_output=text,
                parse_method="regex",
                confidence=0.4
            )

        return None

    def get_stats(self) -> dict:
        total = self.json_parses + self.regex_parses + self.fallbacks
        if total == 0:
            return {}
        return {
            "total_parses": total,
            "json_success_rate":    round(self.json_parses / total, 3),
            "regex_success_rate":   round(self.regex_parses / total, 3),
            "fallback_rate":        round(self.fallbacks / total, 3),
        }

    def print_stats(self):
        s = self.get_stats()
        print(f"  DecisionDecoder stats: "
              f"JSON={s.get('json_success_rate',0)*100:.1f}% | "
              f"Regex={s.get('regex_success_rate',0)*100:.1f}% | "
              f"Fallback={s.get('fallback_rate',0)*100:.1f}%")
