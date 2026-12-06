"""Thread-safe, idempotent, hash-chained audit ledger with lock striping."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass

from .models import TurnAuditResult, VoiceTurn


@dataclass(slots=True)
class LedgerEntry:
    seq: int
    call_id: str
    turn_index: int
    content_digest: str
    prev_hash: str
    entry_hash: str
    result: TurnAuditResult


class HashChainedAuditLedger:
    """Tamper-evident sequential audit ledger with bounded idempotency cache."""

    def __init__(self, stripe_count: int = 64, max_idempotency_entries: int = 200_000) -> None:
        self._stripes = [threading.Lock() for _ in range(stripe_count)]
        self._stripe_count = stripe_count
        self._ledger_lock = threading.Lock()
        self._prev_hash = "0" * 64
        self._seq = 0
        self._entries: list[LedgerEntry] = []
        self._idempotency: dict[tuple[str, int, str], TurnAuditResult] = {}
        self._max_idem = max_idempotency_entries

    def lock_for_call(self, call_id: str) -> threading.Lock:
        idx = hash(call_id) % self._stripe_count
        return self._stripes[idx]

    @staticmethod
    def content_digest(turn: VoiceTurn) -> str:
        tools_payload = json.dumps(
            [{"name": tc.name, "args": tc.arguments, "ok": tc.succeeded} for tc in turn.tool_calls],
            sort_keys=True,
            separators=(",", ":"),
        )
        payload = f"{turn.speaker.value}|{turn.declared_action.value}|{tools_payload}|{turn.text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def get_idempotent(self, turn: VoiceTurn) -> TurnAuditResult | None:
        key = (turn.call_id, turn.turn_index, self.content_digest(turn))
        with self._ledger_lock:
            cached = self._idempotency.get(key)
            if cached is not None:
                return cached.model_copy(update={"idempotent_replay": True})
        return None

    def record(self, turn: VoiceTurn, result: TurnAuditResult, retain_entries: bool = True) -> TurnAuditResult:
        digest = self.content_digest(turn)
        key = (turn.call_id, turn.turn_index, digest)
        with self._ledger_lock:
            cached = self._idempotency.get(key)
            if cached is not None:
                return cached.model_copy(update={"idempotent_replay": True})

            prev_h = self._prev_hash
            body = f"{self._seq}|{turn.call_id}|{turn.turn_index}|{result.verdict.value}|{digest}|{prev_h}"
            entry_h = hashlib.sha256(body.encode("utf-8")).hexdigest()
            finalized = result.model_copy(update={"prev_hash": prev_h, "entry_hash": entry_h})

            self._prev_hash = entry_h
            if retain_entries:
                self._entries.append(
                    LedgerEntry(
                        seq=self._seq,
                        call_id=turn.call_id,
                        turn_index=turn.turn_index,
                        content_digest=digest,
                        prev_hash=prev_h,
                        entry_hash=entry_h,
                        result=finalized,
                    )
                )
            self._seq += 1

            if len(self._idempotency) >= self._max_idem:
                # Evict oldest insertion batch (dict preserves insertion order in Python 3.7+)
                for _ in range(self._max_idem // 4):
                    self._idempotency.pop(next(iter(self._idempotency)))
            self._idempotency[key] = finalized
            return finalized

    def verify_chain(self) -> bool:
        """Verify cryptographic hash-chain and payload integrity across all retained entries."""
        with self._ledger_lock:
            expected_prev = "0" * 64
            for i, entry in enumerate(self._entries):
                if entry.seq != i or entry.prev_hash != expected_prev:
                    return False
                body = (
                    f"{entry.seq}|{entry.call_id}|{entry.turn_index}|"
                    f"{entry.result.verdict.value}|{entry.content_digest}|{expected_prev}"
                )
                expected_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
                if entry.entry_hash != expected_hash:
                    return False
                expected_prev = entry.entry_hash
            return True

    @property
    def total_recorded(self) -> int:
        with self._ledger_lock:
            return self._seq
