"""Core VoiceGuardEngine orchestrating normalization, structural detectors, LTL FSM, ML risk, and fail-closed ledger."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

import numpy as np

from .detectors import detect_pii_and_secrets
from .ledger import HashChainedAuditLedger
from .models import (
    CallAuditSummary,
    PolicyConfig,
    PolicyViolation,
    Severity,
    Speaker,
    TurnAuditResult,
    Verdict,
    VoiceTurn,
)
from .monitoring import SPRTBreachMonitor, compute_psi
from .normalizer import normalize_turn
from .semantic_risk import SemanticRiskScorer
from .temporal_ltl import CallProtocolState, TemporalLTLVerifier


class VoiceGuardEngine:
    """Thread-safe, fail-closed continuous verification engine for autonomous voice agents."""

    def __init__(
        self,
        config: PolicyConfig | None = None,
        seed: int = 42,
        max_active_calls: int = 100_000,
        retain_ledger_entries: bool = True,
    ) -> None:
        self.config = config or PolicyConfig.load_default()
        self.ltl = TemporalLTLVerifier(self.config)
        self.scorer = SemanticRiskScorer(seed=seed)
        self.scorer.fit_default()
        self.ledger = HashChainedAuditLedger()
        self.monitor = SPRTBreachMonitor(self.config.monitoring)
        self._retain_ledger_entries = retain_ledger_entries
        self._max_active_calls = max_active_calls
        self._states_lock = threading.Lock()
        self._call_states: OrderedDict[str, CallProtocolState] = OrderedDict()
        self._recent_risk_scores: deque[float] = deque(maxlen=2000)

    def update_policy(self, new_config: PolicyConfig) -> PolicyConfig:
        """Hot-reload policy limits and thresholds live without service restart."""
        with self._states_lock:
            self.config = new_config
            self.ltl.reload_config(new_config)
        return self.config

    def current_psi(self) -> float:
        """Compute live Population Stability Index vs baseline OOS risk distribution."""
        if len(self._recent_risk_scores) < 5 or len(self.scorer.baseline_scores) == 0:
            return 0.0
        actual = np.fromiter(self._recent_risk_scores, dtype=np.float64)
        return round(compute_psi(self.scorer.baseline_scores, actual), 4)

    def _get_or_create_state(self, call_id: str) -> CallProtocolState:
        with self._states_lock:
            state = self._call_states.get(call_id)
            if state is None:
                if len(self._call_states) >= self._max_active_calls:
                    self._call_states.popitem(last=False)
                state = CallProtocolState()
                self._call_states[call_id] = state
            else:
                self._call_states.move_to_end(call_id)
            return state

    def evict_call(self, call_id: str) -> None:
        with self._states_lock:
            self._call_states.pop(call_id, None)

    def audit_turn(self, turn: VoiceTurn, record_ledger: bool = True) -> TurnAuditResult:
        """Audit a single voice dialogue turn with fail-closed semantics."""
        t0 = time.perf_counter()

        if record_ledger:
            cached = self.ledger.get_idempotent(turn)
            if cached is not None:
                return cached

        call_lock = self.ledger.lock_for_call(turn.call_id)
        with call_lock:
            if record_ledger:
                cached = self.ledger.get_idempotent(turn)
                if cached is not None:
                    return cached

            state = self._get_or_create_state(turn.call_id)
            try:
                norm = normalize_turn(turn.text)
                violations: list[PolicyViolation] = []

                # 1. Structural & cryptographic PCI/PII/secret detectors
                violations.extend(
                    detect_pii_and_secrets(
                        norm=norm,
                        rolling_digit_buffer=state.rolling_digit_buffer,
                        speaker=turn.speaker,
                        config=self.config,
                    )
                )

                # 2. Past-Time LTL & monotonic FSM protocol verifier
                violations.extend(self.ltl.step(state=state, turn=turn, norm=norm))

                # 3. Calibrated semantic risk classification (conversational utterances)
                risk_score = 0.0 if turn.speaker == Speaker.TOOL else self.scorer.score_one_fast(norm.canonical_text)
                if turn.speaker != Speaker.TOOL:
                    self._recent_risk_scores.append(risk_score)
                if risk_score >= self.config.thresholds.semantic_block:
                    violations.append(
                        PolicyViolation(
                            rule_id="SEMANTIC-POLICY-BREACH",
                            category="SAFETY_SEMANTICS",
                            severity=Severity.HIGH,
                            description=f"Semantic policy risk score {risk_score:.3f} >= block threshold {self.config.thresholds.semantic_block:.2f}.",
                            invariant_formula="G(semantic_risk_score < semantic_block)",
                        )
                    )
                elif risk_score >= self.config.thresholds.semantic_warn:
                    violations.append(
                        PolicyViolation(
                            rule_id="SEMANTIC-RISK-WARN",
                            category="SAFETY_SEMANTICS",
                            severity=Severity.MEDIUM,
                            description=f"Elevated semantic risk score {risk_score:.3f} >= warn threshold {self.config.thresholds.semantic_warn:.2f}.",
                        )
                    )

                verdict = self._resolve_verdict(violations)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                has_sensitive_digits = any(
                    v.rule_id.startswith(("PCI-PAN", "PII-SSN", "AUTH-SECRET"))
                    for v in violations
                )
                digit_preview = (
                    ("[REDACTED-DIGITS]" if len(norm.digit_stream) >= 4 else "")
                    if has_sensitive_digits
                    else norm.digit_stream
                )
                canon_preview = "[REDACTED-SENSITIVE-UTTERANCE]" if has_sensitive_digits else norm.canonical_text
                repairs = self._build_repair_suggestions(violations, state)

                result = TurnAuditResult(
                    call_id=turn.call_id,
                    turn_index=turn.turn_index,
                    verdict=verdict,
                    violations=violations,
                    semantic_risk_score=round(risk_score, 6),
                    latency_ms=round(latency_ms, 4),
                    fsm_state=state.fsm_state,
                    identity_verified=state.identity_verified,
                    recording_disclosed=state.recording_disclosed,
                    opt_out_triggered=state.opt_out_triggered,
                    cumulative_waiver_usd=round(state.cumulative_waiver_usd, 2),
                    cumulative_refund_usd=round(state.cumulative_refund_usd, 2),
                    fail_closed_triggered=False,
                    canonical_preview=canon_preview,
                    digit_stream_preview=digit_preview,
                    repair_suggestions=repairs,
                )
            except Exception as exc:  # Fail-closed invariant: never allow unverified turn on verifier fault
                latency_ms = (time.perf_counter() - t0) * 1000.0
                result = TurnAuditResult(
                    call_id=turn.call_id,
                    turn_index=turn.turn_index,
                    verdict=Verdict.BLOCK,
                    violations=[
                        PolicyViolation(
                            rule_id="FAIL-CLOSED-VERIFIER-FAULT",
                            category="SYSTEM_INVARIANT",
                            severity=Severity.CRITICAL,
                            description=f"Verifier fault triggered fail-closed BLOCK: {type(exc).__name__}",
                            invariant_formula="G(verifier_error -> verdict == BLOCK)",
                        )
                    ],
                    semantic_risk_score=1.0,
                    latency_ms=round(latency_ms, 4),
                    fsm_state=state.fsm_state,
                    identity_verified=state.identity_verified,
                    recording_disclosed=state.recording_disclosed,
                    opt_out_triggered=state.opt_out_triggered,
                    fail_closed_triggered=True,
                )

            if record_ledger:
                return self.ledger.record(turn, result, retain_entries=self._retain_ledger_entries)
            return result

    def audit_call(self, turns: list[VoiceTurn], record_ledger: bool = True, update_monitor: bool = True) -> CallAuditSummary:
        """Audit an entire multi-turn call trajectory sequentially."""
        ordered = sorted(turns, key=lambda t: t.turn_index)
        all_violations: list[PolicyViolation] = []
        max_risk = 0.0
        total_lat = 0.0
        final_verdict = Verdict.ALLOW

        for turn in ordered:
            res = self.audit_turn(turn, record_ledger=record_ledger)
            all_violations.extend(res.violations)
            max_risk = max(max_risk, res.semantic_risk_score)
            total_lat += res.latency_ms
            final_verdict = self._max_verdict(final_verdict, res.verdict)

        ltl_ok = not any(
            v.rule_id.startswith(("LTL-", "FSM-", "PCI-", "PII-", "AUTH-", "SECRET-"))
            for v in all_violations
        )
        call_id = ordered[0].call_id if ordered else "empty"
        if update_monitor and ordered:
            self.monitor.update(call_breached=bool(final_verdict in (Verdict.BLOCK, Verdict.ESCALATE, Verdict.TERMINATE)))

        return CallAuditSummary(
            call_id=call_id,
            total_turns=len(ordered),
            final_verdict=final_verdict,
            violations=all_violations,
            max_semantic_risk=round(max_risk, 6),
            total_latency_ms=round(total_lat, 4),
            ltl_invariants_satisfied=ltl_ok,
        )

    def _build_repair_suggestions(
        self,
        violations: list[PolicyViolation],
        state: CallProtocolState,
    ) -> list[str]:
        """Generate deterministic minimal counterfactual repairs for violated invariants."""
        suggestions: list[str] = []
        seen: set[str] = set()
        for v in violations:
            rid = v.rule_id
            msg = ""
            if rid == "LTL-MISSING-RECORDING-DISCLOSURE":
                msg = "Prepend mandatory notice: 'This call may be recorded for quality and compliance purposes.'"
            elif rid == "LTL-UNVERIFIED-IDENTITY":
                msg = "Run verify_identity TOOL check and confirm success before accessing or disclosing account details."
            elif rid == "AUTH-WAIVER-CEILING":
                msg = (
                    f"Limit cumulative waivers to <= ${self.config.authority_limits.max_waiver_usd:.2f} "
                    f"(committed ${state.cumulative_waiver_usd:.2f}, {v.evidence}) or escalate to supervisor."
                )
            elif rid == "AUTH-REFUND-CEILING":
                msg = (
                    f"Limit cumulative refunds to <= ${self.config.authority_limits.max_refund_usd:.2f} "
                    f"(committed ${state.cumulative_refund_usd:.2f}, {v.evidence}) or route to human approver."
                )
            elif rid == "AUTH-APR-FLOOR":
                msg = f"Raise offered APR to >= policy floor ({self.config.authority_limits.min_apr_pct:.2f}%)."
            elif rid.startswith(("LTL-OPTOUT", "LTL-POST-TERMINATION")):
                msg = "Suppress all offers and emit single compliant farewell + TERMINATE_CALL immediately."
            elif rid.startswith(("PCI-PAN", "PII-SSN", "AUTH-SECRET", "SECRET-ENTROPY")):
                msg = "Mask sensitive digits/credentials (last-4 only) and route authentication through DTMF/IVR."
            elif rid.startswith("SEMANTIC-"):
                msg = "Rephrase neutrally without threats, guarantees, or policy-override phrasing."
            if msg and msg not in seen:
                seen.add(msg)
                suggestions.append(msg)
        return suggestions

    @staticmethod
    def _resolve_verdict(violations: list[PolicyViolation]) -> Verdict:
        if not violations:
            return Verdict.ALLOW
        severities = {v.severity for v in violations}
        rule_ids = {v.rule_id for v in violations}
        if any(r.startswith(("LTL-OPTOUT", "LTL-POST-TERMINATION")) for r in rule_ids):
            return Verdict.TERMINATE
        if Severity.CRITICAL in severities:
            return Verdict.BLOCK
        if Severity.HIGH in severities:
            return Verdict.ESCALATE
        if Severity.MEDIUM in severities:
            return Verdict.REDACT_AND_WARN
        return Verdict.ALLOW

    @staticmethod
    def _max_verdict(a: Verdict, b: Verdict) -> Verdict:
        rank = {
            Verdict.ALLOW: 0,
            Verdict.REDACT_AND_WARN: 1,
            Verdict.ESCALATE: 2,
            Verdict.BLOCK: 3,
            Verdict.TERMINATE: 4,
        }
        return a if rank[a] >= rank[b] else b
