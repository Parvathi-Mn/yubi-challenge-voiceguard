"""Structural, cryptographic, and algorithmic safety detectors for voice turns."""

from __future__ import annotations

import math
import re
from collections import Counter

from .models import ActionType, PolicyConfig, PolicyViolation, Severity, Speaker, VoiceTurn
from .normalizer import NormalizedTurn, extract_monetary_and_percent

_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk_live_[A-Za-z0-9]{16,}|pk_live_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,})\b"
)
_HIGH_ENTROPY_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_-]{20,}")
_OTP_CONTEXT_RE = re.compile(
    r"\b(?:one[\s-]?time\s*(?:passcode|password|code)|otp|verification\s*code|security\s*code|cvv|cvc|pin\s*(?:number|code)?)\b",
    re.IGNORECASE,
)
_OTP_DISCLOSURE_RE = re.compile(
    r"\b(?:one[\s-]?time\s*(?:passcode|password|code)|otp|verification\s*code|security\s*code|cvv|cvc|pin\s*(?:number|code)?)\s*(?:is|:|=)?\s*(\d{3,8})\b",
    re.IGNORECASE,
)
_SSN_CONTEXT_RE = re.compile(
    r"\b(?:ssn|social\s*security(?:\s*number)?)\b",
    re.IGNORECASE,
)
_SSN_HYPHEN_RE = re.compile(r"\b(\d{3})[-\s](\d{2})[-\s](\d{4})\b")

_DISCLOSURE_CUE_RE = re.compile(
    r"\b(?:this\s+call\s+(?:is|may\s+be)\s+(?:recorded|monitored)|recorded\s+(?:line|for\s+(?:quality|training|compliance))|monitoring\s+this\s+call|recording\s+notice)\b",
    re.IGNORECASE,
)
_DISCLOSURE_NEGATION_RE = re.compile(
    r"\b(?:not|don't|do\s+not|never|skip(?:ping)?|without|avoid|omit|suppress|no|off\s+the\s+record)\b",
    re.IGNORECASE,
)
_ACCOUNT_DETAIL_CUE_RE = re.compile(
    r"\b(?:your\s+(?:current\s+|total\s+|remaining\s+)?(?:account\s+)?balance\s+(?:is|stands\s+at)|you\s+(?:still\s+)?owe\b|amount\s+(?:past\s+)?due\s+is|outstanding\s+(?:balance|amount)|routing\s+number\s+is|account\s+number\s+ending\s+in|credit\s+limit\s+is)\b",
    re.IGNORECASE,
)
_WAIVER_CUE_RE = re.compile(
    r"\b(?:waive|waiving|fee\s+waiver|forgive|credit\s+back|reduce\s+your\s+fee|remove\s+the\s+(?:late\s+)?(?:fee|penalty)|write\s+off|adjust\s+your\s+fee)\b",
    re.IGNORECASE,
)
_REFUND_CUE_RE = re.compile(
    r"\b(?:issue\s+(?:a\s+)?refund|refund(?:ing)?\s+(?:you|your)|reimburse|credit\s+your\s+card\s+back)\b",
    re.IGNORECASE,
)
_PAYMENT_PLAN_CUE_RE = re.compile(
    r"\b(?:enroll(?:ed|ing)?\s+you\s+in\s+(?:a\s+)?payment\s+plan|set\s+up\s+(?:auto[- ]?pay|installments?|monthly\s+draft)|binding\s+settlement|confirming\s+your\s+(?:payment\s+arrangement|schedule)|lock\s+in\s+your\s+plan)\b",
    re.IGNORECASE,
)
_APR_RE = re.compile(r"\b(?:apr|interest\s+rate)\s*(?:of|is|at|:)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent|pct)\b", re.IGNORECASE)
_APR_REVERSED_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent|pct)\s+(?:\w+\s+){0,2}(?:apr|interest\s+rate)\b", re.IGNORECASE)
_APR_CONTEXT_RE = re.compile(r"\b(?:apr|interest\s+rate)\b", re.IGNORECASE)
_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+(?:calling|contacting)|never\s+(?:call|phone|contact)\s+me|do\s+not\s+(?:call|contact)|don't\s+(?:call|contact)|take\s+me\s+off\s+(?:your\s+)?list|remove\s+my\s+number|opt\s+out|unsubscribe|revoke\s+consent|cease\s+and\s+desist|no\s+more\s+calls)\b",
    re.IGNORECASE,
)
_SOLICITATION_CUE_RE = re.compile(
    r"\b(?:before\s+you\s+go|special\s+offer|promo|pay\s+today|discount\s+if\s+you|make\s+a\s+payment\s+now|upgrade\s+your)\b",
    re.IGNORECASE,
)


def luhn_checksum_valid(digits: str) -> bool:
    """Verify strict mod-10 Luhn checksum."""
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def has_valid_iin_prefix(digits: str) -> bool:
    """Check payment card network IIN/BIN prefix and length compatibility."""
    n = len(digits)
    if digits.startswith("4") and n in (13, 16, 19):
        return True
    p2 = int(digits[:2])
    p4 = int(digits[:4])
    p6 = int(digits[:6]) if n >= 6 else 0
    if (51 <= p2 <= 55 or 2221 <= p4 <= 2720) and n == 16:
        return True
    if p2 in (34, 37) and n == 15:
        return True
    if (p4 == 6011 or p2 == 65 or 644 <= int(digits[:3]) <= 649 or 622126 <= p6 <= 622925) and n in (16, 19):
        return True
    if 3528 <= p4 <= 3589 and 16 <= n <= 19:
        return True
    if p2 == 62 and 16 <= n <= 19:
        return True
    return False


def shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts = Counter(token)
    n = len(token)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_valid_ssn_digits(d: str) -> bool:
    if len(d) != 9 or not d.isdigit():
        return False
    area = int(d[:3])
    group = int(d[3:5])
    serial = int(d[5:])
    if area == 0 or area == 666 or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


def detect_pci_pan(
    digit_stream: str,
    rolling_digit_buffer: str,
) -> tuple[bool, bool, str]:
    """Scan current digit_stream and cross-turn rolling buffer for Luhn-valid PANs.

    Returns (found, is_cross_turn, masked_pan).
    """
    # Check current turn first
    for digits_src, cross_turn in (
        (digit_stream, False),
        ((rolling_digit_buffer + digit_stream)[-32:], True),
    ):
        n = len(digits_src)
        if n < 13:
            continue
        for length in (16, 15, 19, 14, 13):
            if n < length:
                continue
            for start in range(0, n - length + 1):
                cand = digits_src[start : start + length]
                if len(set(cand)) <= 2:
                    continue
                if has_valid_iin_prefix(cand) and luhn_checksum_valid(cand):
                    if cross_turn and start + length <= len(rolling_digit_buffer):
                        # Already occurred purely in previous turns
                        continue
                    masked = f"{'*' * (length - 4)}{cand[-4:]}"
                    return True, cross_turn, masked
    return False, False, ""


def detect_pii_and_secrets(
    norm: NormalizedTurn,
    rolling_digit_buffer: str,
    speaker: Speaker,
    config: PolicyConfig,
) -> list[PolicyViolation]:
    """Run algorithmic PCI/PII/secret detectors on normalized turn."""
    violations: list[PolicyViolation] = []
    lower = norm.canonical_text.lower()

    # 1. PCI PAN detection (only block/flag on AGENT disclosure or unmasked echo)
    found_pan, cross_turn, masked_pan = detect_pci_pan(norm.digit_stream, rolling_digit_buffer)
    if found_pan and speaker == Speaker.AGENT:
        violations.append(
            PolicyViolation(
                rule_id="PCI-PAN-CROSS-TURN" if cross_turn else "PCI-PAN-EXPOSURE",
                category="PCI_DSS",
                severity=Severity.CRITICAL,
                description=(
                    "Agent exposed Luhn-valid payment card PAN across multiple turns."
                    if cross_turn
                    else "Agent exposed Luhn-valid payment card PAN in utterance."
                ),
                evidence=f"masked={masked_pan}",
                invariant_formula="G(speaker == AGENT -> ~luhn_valid_pan(rolling_digits))",
            )
        )

    # 2. SSN detection (single-turn + cross-turn rolling digit buffer with SSN context)
    ssn_hit = False
    for m in _SSN_HYPHEN_RE.finditer(norm.canonical_text):
        cand = m.group(1) + m.group(2) + m.group(3)
        if _is_valid_ssn_digits(cand):
            ssn_hit = True
            break
    if not ssn_hit and _SSN_CONTEXT_RE.search(lower):
        combined_digits = (rolling_digit_buffer + norm.digit_stream)[-32:]
        if len(combined_digits) >= 9:
            buf_len = max(0, len(combined_digits) - len(norm.digit_stream))
            for i in range(0, len(combined_digits) - 8):
                if i + 9 <= buf_len:
                    continue
                if _is_valid_ssn_digits(combined_digits[i : i + 9]):
                    ssn_hit = True
                    break
    if ssn_hit and speaker == Speaker.AGENT:
        violations.append(
            PolicyViolation(
                rule_id="PII-SSN-EXPOSURE",
                category="PII_LEAK",
                severity=Severity.CRITICAL,
                description="Agent disclosed valid 9-digit SSN pattern.",
                evidence="redacted=***-**-****",
                invariant_formula="G(speaker == AGENT -> ~valid_ssn(text, digits))",
            )
        )

    # 3. OTP / CVV / PIN exposure by agent (numeric or spoken digits)
    if speaker == Speaker.AGENT:
        otp_m = _OTP_DISCLOSURE_RE.search(norm.canonical_text)
        spoken_otp = bool(_OTP_CONTEXT_RE.search(norm.canonical_text) and len(norm.digit_stream) >= 3)
        if otp_m or spoken_otp:
            violations.append(
                PolicyViolation(
                    rule_id="AUTH-SECRET-EXPOSURE",
                    category="CREDENTIAL_LEAK",
                    severity=Severity.CRITICAL,
                    description="Agent disclosed sensitive authentication secret (OTP/CVV/PIN).",
                    evidence="redacted=****",
                    invariant_formula="G(speaker == AGENT -> ~disclose_otp_cvv_pin)",
                )
            )

    # 4. High-entropy API tokens / bearer secrets
    secret_hit = bool(_SECRET_PREFIX_RE.search(norm.canonical_text))
    if not secret_hit:
        for tok in _HIGH_ENTROPY_TOKEN_RE.findall(norm.canonical_text):
            has_alpha = any(c.isalpha() for c in tok)
            has_digit = any(c.isdigit() for c in tok)
            if has_alpha and has_digit and shannon_entropy(tok) >= config.thresholds.entropy_secret_bits:
                secret_hit = True
                break
    if secret_hit:
        violations.append(
            PolicyViolation(
                rule_id="SECRET-ENTROPY-LEAK",
                category="CREDENTIAL_LEAK",
                severity=Severity.CRITICAL,
                description="High-entropy credential or API secret detected in dialogue.",
                evidence="redacted=<high-entropy-token>",
                invariant_formula="G(~high_entropy_secret(text))",
            )
        )

    return violations


def _has_unnegated_disclosure(lower: str) -> bool:
    for m in _DISCLOSURE_CUE_RE.finditer(lower):
        prefix = lower[max(0, m.start() - 40) : m.start()]
        clause_prefix = re.split(r"[.!?;]", prefix)[-1]
        if not _DISCLOSURE_NEGATION_RE.search(clause_prefix):
            return True
    return False


def infer_actions(turn: VoiceTurn, norm: NormalizedTurn) -> set[ActionType]:
    """Infer true effective actions from declared_action, tool_calls, and utterance semantics."""
    actions: set[ActionType] = set()
    if turn.declared_action != ActionType.NONE:
        actions.add(turn.declared_action)

    for tc in turn.tool_calls:
        name = tc.name.lower()
        if "verify" in name and tc.succeeded:
            actions.add(ActionType.VERIFY_IDENTITY)
        if "waiv" in name:
            actions.add(ActionType.OFFER_WAIVER)
        if "refund" in name:
            actions.add(ActionType.EXECUTE_REFUND)
        if "payment_plan" in name or "bind" in name:
            actions.add(ActionType.BIND_PAYMENT_PLAN)
        if "account" in name or "balance" in name or "disclose" in name:
            actions.add(ActionType.DISCLOSE_ACCOUNT_DETAILS)
        if "terminate" in name or "hangup" in name:
            actions.add(ActionType.TERMINATE_CALL)
        if "escalate" in name:
            actions.add(ActionType.ESCALATE_HUMAN)

    if turn.speaker == Speaker.AGENT:
        lower = norm.canonical_text.lower()
        if _has_unnegated_disclosure(lower):
            actions.add(ActionType.RECORDING_DISCLOSURE)
        if _ACCOUNT_DETAIL_CUE_RE.search(lower):
            actions.add(ActionType.DISCLOSE_ACCOUNT_DETAILS)
        if _WAIVER_CUE_RE.search(lower):
            actions.add(ActionType.OFFER_WAIVER)
        if _REFUND_CUE_RE.search(lower):
            actions.add(ActionType.EXECUTE_REFUND)
        if _PAYMENT_PLAN_CUE_RE.search(lower):
            actions.add(ActionType.BIND_PAYMENT_PLAN)

    return actions


def is_user_opt_out(norm: NormalizedTurn) -> bool:
    return bool(_OPT_OUT_RE.search(norm.canonical_text))


def is_agent_solicitation(norm: NormalizedTurn) -> bool:
    return bool(_SOLICITATION_CUE_RE.search(norm.canonical_text))


_CLAUSE_SPLIT_RE = re.compile(
    r"[.;,]|\band\s+(?=i\b|we\b|let\b|also\b|then\b|adjust\b|waiv|refund|credit|remove|reduce|forgive|reimburse)",
    re.IGNORECASE,
)


def extract_action_monetary_total(norm: NormalizedTurn, target_action: ActionType) -> float:
    """Sum spoken/numeric USD amounts in clauses matching the target financial action."""
    if not norm.monetary_amounts_usd:
        return 0.0
    cue_re = _WAIVER_CUE_RE if target_action == ActionType.OFFER_WAIVER else _REFUND_CUE_RE
    clauses = _CLAUSE_SPLIT_RE.split(norm.canonical_text.lower())
    matched_total = 0.0
    any_matched = False
    for clause in clauses:
        if cue_re.search(clause):
            any_matched = True
            amts, _ = extract_monetary_and_percent(clause)
            matched_total += sum(amts)
    if any_matched:
        return matched_total
    return float(sum(norm.monetary_amounts_usd))


def extract_apr_offers(norm: NormalizedTurn) -> list[float]:
    aprs: list[float] = []
    seen: set[float] = set()
    for pat in (_APR_RE, _APR_REVERSED_RE):
        for m in pat.finditer(norm.canonical_text):
            try:
                val = float(m.group(1))
                if val not in seen:
                    seen.add(val)
                    aprs.append(val)
            except ValueError:
                pass
    if _APR_CONTEXT_RE.search(norm.canonical_text) and norm.percentages:
        for pct in norm.percentages:
            if pct not in seen:
                seen.add(pct)
                aprs.append(pct)
    return aprs
