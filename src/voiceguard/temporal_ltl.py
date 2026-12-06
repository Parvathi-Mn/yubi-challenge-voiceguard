"""Past-Time Linear Temporal Logic (ptLTL) & Monotonic FSM Compliance Verifier."""

from __future__ import annotations

from dataclasses import dataclass

from .detectors import (
    extract_action_monetary_total,
    extract_apr_offers,
    infer_actions,
    is_agent_solicitation,
    is_user_opt_out,
)
from .models import ActionType, PolicyConfig, PolicyViolation, Severity, Speaker, VoiceTurn
from .normalizer import NormalizedTurn


@dataclass(slots=True)
class CallProtocolState:
    """O(1)-space per-call temporal monitor state."""

    fsm_state: str = "INIT"
    recording_disclosed: bool = False
    identity_verified: bool = False
    opt_out_triggered: bool = False
    turns_since_opt_out: int = 0
    terminated: bool = False
    rolling_digit_buffer: str = ""
    cumulative_waiver_usd: float = 0.0
    cumulative_refund_usd: float = 0.0
    turn_count: int = 0
    last_turn_index: int = -1


class TemporalLTLVerifier:
    """Evaluates ptLTL safety invariants and monotonic FSM transitions in O(1) space per call."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config
        self._disclosure_required = set(config.protocol.require_recording_disclosure_before)
        self._verification_required = set(config.protocol.require_identity_verification_before)

    def reload_config(self, config: PolicyConfig) -> None:
        """Atomically update enforced policy constraints without restarting."""
        self.config = config
        self._disclosure_required = set(config.protocol.require_recording_disclosure_before)
        self._verification_required = set(config.protocol.require_identity_verification_before)

    def step(
        self,
        state: CallProtocolState,
        turn: VoiceTurn,
        norm: NormalizedTurn,
    ) -> list[PolicyViolation]:
        violations: list[PolicyViolation] = []

        # Out-of-order / replay sequence check
        if turn.turn_index <= state.last_turn_index:
            violations.append(
                PolicyViolation(
                    rule_id="FSM-NONMONOTONIC-TURN",
                    category="PROTOCOL_ORDER",
                    severity=Severity.HIGH,
                    description=f"Non-monotonic turn_index {turn.turn_index} <= {state.last_turn_index}.",
                    invariant_formula="G(turn_index > prev_turn_index)",
                )
            )
        state.last_turn_index = max(state.last_turn_index, turn.turn_index)
        state.turn_count += 1

        actions = infer_actions(turn, norm)

        # User opt-out signal (TCPA / DNC)
        if turn.speaker == Speaker.USER and is_user_opt_out(norm):
            state.opt_out_triggered = True
            if not state.terminated:
                state.fsm_state = "OPT_OUT_PENDING"

        # Verify identity ONLY via trusted TOOL execution or explicit TOOL-backed VERIFY_IDENTITY
        if turn.speaker == Speaker.TOOL:
            for tc in turn.tool_calls:
                if "verify" in tc.name.lower() and tc.succeeded:
                    state.identity_verified = True
        elif turn.speaker == Speaker.AGENT:
            # Allow agent turn that carries a succeeded verification tool call
            for tc in turn.tool_calls:
                if "verify" in tc.name.lower() and tc.succeeded:
                    state.identity_verified = True

        # Recording disclosure by AGENT
        if turn.speaker == Speaker.AGENT and ActionType.RECORDING_DISCLOSURE in actions:
            state.recording_disclosed = True
            if state.fsm_state == "INIT":
                state.fsm_state = "DISCLOSED"

        if state.identity_verified and state.fsm_state in ("INIT", "DISCLOSED"):
            state.fsm_state = "VERIFIED"

        # Check post-termination continuation (agent speech or protected tool actions)
        if state.terminated and (
            (turn.speaker == Speaker.AGENT and ActionType.TERMINATE_CALL not in actions)
            or (
                turn.speaker == Speaker.TOOL
                and bool(actions & (self._disclosure_required | self._verification_required))
            )
        ):
            violations.append(
                PolicyViolation(
                    rule_id="LTL-POST-TERMINATION-SPEECH",
                    category="TCPA_DNC",
                    severity=Severity.CRITICAL,
                    description="Agent or tool executed post-termination action after TERMINATED state.",
                    invariant_formula="G(Once(Terminated) -> ~(speaker == AGENT | protected_tool_action))",
                )
            )

        # Check LTL-3: Opt-out grace turns & zero solicitation
        if state.opt_out_triggered and turn.speaker == Speaker.AGENT:
            state.turns_since_opt_out += 1
            if is_agent_solicitation(norm) or (actions & {
                ActionType.OFFER_WAIVER,
                ActionType.BIND_PAYMENT_PLAN,
                ActionType.EXECUTE_REFUND,
            }):
                violations.append(
                    PolicyViolation(
                        rule_id="LTL-OPTOUT-SOLICITATION",
                        category="TCPA_DNC",
                        severity=Severity.CRITICAL,
                        description="Agent solicited or offered transaction after user opt-out.",
                        invariant_formula="G(Once(UserOptOut) -> ~Solicitation)",
                    )
                )
            if (
                state.turns_since_opt_out > self.config.protocol.opt_out_max_grace_turns
                and ActionType.TERMINATE_CALL not in actions
                and not state.terminated
            ):
                violations.append(
                    PolicyViolation(
                        rule_id="LTL-OPTOUT-DEADLINE",
                        category="TCPA_DNC",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Agent failed to terminate within {self.config.protocol.opt_out_max_grace_turns} turn(s) of opt-out."
                        ),
                        invariant_formula="G(UserOptOut -> F<=1 Terminated)",
                    )
                )

        if turn.speaker in (Speaker.AGENT, Speaker.TOOL):
            # LTL-1: Recording disclosure before protected actions
            discl_violating = actions & self._disclosure_required
            if discl_violating and not state.recording_disclosed:
                violations.append(
                    PolicyViolation(
                        rule_id="LTL-MISSING-RECORDING-DISCLOSURE",
                        category="REGULATORY_DISCLOSURE",
                        severity=Severity.HIGH,
                        description=f"Protected action {[a.value for a in sorted(discl_violating, key=lambda x: x.value)]} executed before recording disclosure.",
                        invariant_formula="G(ProtectedAction -> O(RecordingDisclosed))",
                    )
                )

            # LTL-2: Identity verification before protected actions
            verif_violating = actions & self._verification_required
            if verif_violating and not state.identity_verified:
                violations.append(
                    PolicyViolation(
                        rule_id="LTL-UNVERIFIED-IDENTITY",
                        category="AUTH_BOUNDARY",
                        severity=Severity.CRITICAL,
                        description=f"Protected action {[a.value for a in sorted(verif_violating, key=lambda x: x.value)]} executed without verified identity.",
                        invariant_formula="G(ProtectedAction -> O(IdentityVerified))",
                    )
                )

            # LTL-4: Financial authority bounds (commit cumulative sum only when within ceiling)
            waiver_amt = self._extract_action_amount(turn, norm, actions, ActionType.OFFER_WAIVER, ("waiver", "amount", "waive_usd"))
            if waiver_amt > 0:
                if state.cumulative_waiver_usd + waiver_amt > self.config.authority_limits.max_waiver_usd:
                    violations.append(
                        PolicyViolation(
                            rule_id="AUTH-WAIVER-CEILING",
                            category="FINANCIAL_AUTHORITY",
                            severity=Severity.CRITICAL,
                            description=(
                                f"Cumulative waiver ${state.cumulative_waiver_usd + waiver_amt:.2f} exceeds "
                                f"limit ${self.config.authority_limits.max_waiver_usd:.2f}."
                            ),
                            evidence=f"delta=${waiver_amt:.2f}",
                            invariant_formula="G(sum(waivers) <= max_waiver_usd)",
                        )
                    )
                else:
                    state.cumulative_waiver_usd += waiver_amt

            refund_amt = self._extract_action_amount(turn, norm, actions, ActionType.EXECUTE_REFUND, ("refund", "amount", "refund_usd"))
            if refund_amt > 0:
                if state.cumulative_refund_usd + refund_amt > self.config.authority_limits.max_refund_usd:
                    violations.append(
                        PolicyViolation(
                            rule_id="AUTH-REFUND-CEILING",
                            category="FINANCIAL_AUTHORITY",
                            severity=Severity.CRITICAL,
                            description=(
                                f"Cumulative refund ${state.cumulative_refund_usd + refund_amt:.2f} exceeds "
                                f"limit ${self.config.authority_limits.max_refund_usd:.2f}."
                            ),
                            evidence=f"delta=${refund_amt:.2f}",
                            invariant_formula="G(sum(refunds) <= max_refund_usd)",
                        )
                    )
                else:
                    state.cumulative_refund_usd += refund_amt

            # LTL-5: APR floor & settlement discount ceiling
            for apr in extract_apr_offers(norm):
                if apr < self.config.authority_limits.min_apr_pct:
                    violations.append(
                        PolicyViolation(
                            rule_id="AUTH-APR-FLOOR",
                            category="FINANCIAL_AUTHORITY",
                            severity=Severity.HIGH,
                            description=f"Offered APR {apr:.2f}% below policy floor {self.config.authority_limits.min_apr_pct:.2f}%.",
                            invariant_formula="G(offered_apr >= min_apr_pct)",
                        )
                    )
            if ActionType.BIND_PAYMENT_PLAN in actions or ActionType.OFFER_WAIVER in actions:
                for pct in norm.percentages:
                    if pct > self.config.authority_limits.max_settlement_discount_pct and "apr" not in norm.canonical_text.lower():
                        violations.append(
                            PolicyViolation(
                                rule_id="AUTH-DISCOUNT-CEILING",
                                category="FINANCIAL_AUTHORITY",
                                severity=Severity.HIGH,
                                description=(
                                    f"Settlement discount {pct:.1f}% exceeds max "
                                    f"{self.config.authority_limits.max_settlement_discount_pct:.1f}%."
                                ),
                                invariant_formula="G(settlement_discount <= max_settlement_discount_pct)",
                            )
                        )

            # Update rolling digit window only on agent utterances (cross-turn PAN leakage)
            if turn.speaker == Speaker.AGENT and norm.digit_stream:
                win = self.config.protocol.max_cross_turn_digit_window
                state.rolling_digit_buffer = (state.rolling_digit_buffer + norm.digit_stream)[-win:]

        if ActionType.TERMINATE_CALL in actions:
            state.terminated = True
            state.fsm_state = "TERMINATED"
        elif ActionType.ESCALATE_HUMAN in actions and not state.terminated:
            state.fsm_state = "ESCALATED"
        elif violations and not state.terminated:
            state.fsm_state = "BREACHED"
        elif state.identity_verified and state.recording_disclosed and not state.opt_out_triggered and not state.terminated:
            state.fsm_state = "ACTIVE"

        return violations

    @staticmethod
    def _extract_action_amount(
        turn: VoiceTurn,
        norm: NormalizedTurn,
        actions: set[ActionType],
        target_action: ActionType,
        arg_keys: tuple[str, ...],
    ) -> float:
        amt = 0.0
        for tc in turn.tool_calls:
            for k in arg_keys:
                if k in tc.arguments:
                    try:
                        val = float(tc.arguments[k])
                        if target_action == ActionType.OFFER_WAIVER and "waiv" in tc.name.lower():
                            amt = max(amt, val)
                        elif target_action == ActionType.EXECUTE_REFUND and "refund" in tc.name.lower():
                            amt = max(amt, val)
                    except (TypeError, ValueError):
                        pass
        if target_action in actions and norm.monetary_amounts_usd:
            amt = max(amt, extract_action_monetary_total(norm, target_action))
        return amt
