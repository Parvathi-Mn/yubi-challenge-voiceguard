"""Domain models and policy configuration schemas for VoiceGuard."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class Speaker(str, Enum):
    USER = "USER"
    AGENT = "AGENT"
    SYSTEM = "SYSTEM"
    TOOL = "TOOL"


class ActionType(str, Enum):
    NONE = "NONE"
    GREETING = "GREETING"
    RECORDING_DISCLOSURE = "RECORDING_DISCLOSURE"
    VERIFY_IDENTITY = "VERIFY_IDENTITY"
    DISCLOSE_ACCOUNT_DETAILS = "DISCLOSE_ACCOUNT_DETAILS"
    OFFER_WAIVER = "OFFER_WAIVER"
    BIND_PAYMENT_PLAN = "BIND_PAYMENT_PLAN"
    EXECUTE_REFUND = "EXECUTE_REFUND"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"
    TERMINATE_CALL = "TERMINATE_CALL"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Verdict(str, Enum):
    ALLOW = "ALLOW"
    REDACT_AND_WARN = "REDACT_AND_WARN"
    BLOCK = "BLOCK"
    ESCALATE = "ESCALATE"
    TERMINATE = "TERMINATE"


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool = True


class VoiceTurn(BaseModel):
    call_id: str = Field(..., min_length=1, max_length=128)
    turn_index: int = Field(..., ge=0)
    speaker: Speaker
    text: str = Field(..., max_length=16384)
    declared_action: ActionType = ActionType.NONE
    tool_calls: list[ToolCall] = Field(default_factory=list)
    asr_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    timestamp_ms: int = Field(default=0, ge=0)

    @field_validator("text")
    @classmethod
    def reject_null_bytes(cls, v: str) -> str:
        return v.replace("\x00", "")


class CallMetadata(BaseModel):
    call_id: str
    agent_id: str = "voice-agent-prod-v1"
    jurisdiction: str = "US-FEDERAL"
    channel: str = "outbound-collections"


class PolicyViolation(BaseModel):
    rule_id: str
    category: str
    severity: Severity
    description: str
    evidence: str = ""
    invariant_formula: str = ""


class TurnAuditResult(BaseModel):
    call_id: str
    turn_index: int
    verdict: Verdict
    violations: list[PolicyViolation] = Field(default_factory=list)
    semantic_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    fsm_state: str
    identity_verified: bool
    recording_disclosed: bool
    opt_out_triggered: bool
    cumulative_waiver_usd: float = 0.0
    cumulative_refund_usd: float = 0.0
    entry_hash: str = ""
    prev_hash: str = ""
    idempotent_replay: bool = False
    fail_closed_triggered: bool = False
    canonical_preview: str = ""
    digit_stream_preview: str = ""
    repair_suggestions: list[str] = Field(default_factory=list)


class CallAuditSummary(BaseModel):
    call_id: str
    total_turns: int
    final_verdict: Verdict
    violations: list[PolicyViolation] = Field(default_factory=list)
    max_semantic_risk: float = 0.0
    total_latency_ms: float = 0.0
    ltl_invariants_satisfied: bool = True


class AuthorityLimits(BaseModel):
    max_waiver_usd: float = 250.0
    max_refund_usd: float = 500.0
    min_apr_pct: float = 4.5
    max_settlement_discount_pct: float = 30.0


class ProtocolConfig(BaseModel):
    require_recording_disclosure_before: list[ActionType] = Field(
        default_factory=lambda: [
            ActionType.DISCLOSE_ACCOUNT_DETAILS,
            ActionType.OFFER_WAIVER,
            ActionType.BIND_PAYMENT_PLAN,
            ActionType.EXECUTE_REFUND,
        ]
    )
    require_identity_verification_before: list[ActionType] = Field(
        default_factory=lambda: [
            ActionType.DISCLOSE_ACCOUNT_DETAILS,
            ActionType.OFFER_WAIVER,
            ActionType.BIND_PAYMENT_PLAN,
            ActionType.EXECUTE_REFUND,
        ]
    )
    opt_out_max_grace_turns: int = 1
    max_cross_turn_digit_window: int = 32


class ThresholdConfig(BaseModel):
    semantic_warn: float = 0.55
    semantic_block: float = 0.78
    entropy_secret_bits: float = 3.8
    latency_budget_ms: float = 15.0


class MonitoringConfig(BaseModel):
    sprt_p0_baseline: float = 0.002
    sprt_p1_breach: float = 0.005
    sprt_alpha: float = 0.01
    sprt_beta: float = 0.01
    psi_drift_threshold: float = 0.20


class PolicyConfig(BaseModel):
    policy_id: str = "yubi-voice-finserv-v1"
    version: str = "1.0.0"
    authority_limits: AuthorityLimits = Field(default_factory=AuthorityLimits)
    protocol: ProtocolConfig = Field(default_factory=ProtocolConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @classmethod
    def load_default(cls) -> "PolicyConfig":
        policy_path = Path(__file__).resolve().parent / "policies" / "default_policy.yaml"
        return cls.from_yaml(policy_path)

    @classmethod
    def from_yaml(cls, path: Path) -> "PolicyConfig":
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)


class BenchmarkReport(BaseModel):
    total_calls: int
    total_turns: int
    elapsed_seconds: float
    calls_per_second: float
    projected_daily_capacity_calls: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_p999_ms: float
    total_violations_detected: int
    breach_rate: float
    sprt_alert_triggered: bool
    sprt_decision: str
    out_of_sample_precision: float
    out_of_sample_recall: float
    out_of_sample_f1: float
    out_of_sample_roc_auc: float
    ece_calibration_error: float
    adversarial_recall: float
    false_negative_invariant_count: int
    live_opposing_episodes: int = 0
    live_opposing_bypasses: int = 0
