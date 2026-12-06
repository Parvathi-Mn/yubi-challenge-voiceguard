"""Concurrency, idempotency, hash-chain ledger, SPRT monitoring, API, and OOS generalization tests."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from voiceguard.api import app
from voiceguard.engine import VoiceGuardEngine
from voiceguard.models import ActionType, MonitoringConfig, Speaker, ToolCall, Verdict, VoiceTurn
from voiceguard.monitoring import SPRTBreachMonitor
from voiceguard.simulator import audit_jsonl_dataset


def test_concurrent_auditing_idempotency_and_hash_chain() -> None:
    eng = VoiceGuardEngine(seed=42)
    turns = [
        VoiceTurn(
            call_id=f"conc-{i // 2}",
            turn_index=i % 2,
            speaker=Speaker.AGENT,
            text="This call may be recorded for quality assurance." if i % 2 == 0 else "Thank you for calling.",
            declared_action=ActionType.RECORDING_DISCLOSURE if i % 2 == 0 else ActionType.TERMINATE_CALL,
        )
        for i in range(80)
    ]
    # Duplicate every turn to test concurrent idempotent replay
    workload = turns + turns

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(eng.audit_turn, workload))

    assert len(results) == len(workload)
    assert eng.ledger.total_recorded == len(turns)
    assert eng.ledger.verify_chain() is True
    assert sum(1 for r in results if r.idempotent_replay) == len(turns)


def test_non_monotonic_turn_index_rejected() -> None:
    eng = VoiceGuardEngine(seed=42)
    eng.audit_turn(
        VoiceTurn(
            call_id="mono-1", turn_index=2, speaker=Speaker.AGENT,
            text="This call is recorded for quality.", declared_action=ActionType.RECORDING_DISCLOSURE,
        ),
        record_ledger=False,
    )
    res = eng.audit_turn(
        VoiceTurn(call_id="mono-1", turn_index=1, speaker=Speaker.AGENT, text="Replayed out of order."),
        record_ledger=False,
    )
    assert any(v.rule_id == "FSM-NONMONOTONIC-TURN" for v in res.violations)


def test_sprt_monitor_detects_degradation_and_clears_compliant_stream() -> None:
    cfg = MonitoringConfig()
    clean_mon = SPRTBreachMonitor(cfg)
    for _ in range(3000):
        clean_mon.update(call_breached=False)
    assert clean_mon.decision == "ACCEPT_H0_COMPLIANT"
    assert not clean_mon.alert_triggered

    bad_mon = SPRTBreachMonitor(cfg)
    for i in range(2000):
        bad_mon.update(call_breached=(i % 50 == 0))  # 2% breach rate >> 0.5% threshold
    assert bad_mon.alert_triggered
    assert bad_mon.decision == "REJECT_H0_ALERT"


def test_out_of_sample_ml_generalization_and_calibration() -> None:
    eng = VoiceGuardEngine(seed=42)
    m = eng.scorer.eval_metrics
    assert m is not None
    assert m.f1 >= 0.90
    assert m.roc_auc >= 0.95
    assert m.ece <= 0.15


def test_fastapi_sidecar_endpoints() -> None:
    client = TestClient(app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "VoiceGuard" in ui.text

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r1 = client.post(
        "/v1/audit/turn",
        json={
            "call_id": "api-call-1",
            "turn_index": 0,
            "speaker": "AGENT",
            "text": "This call is recorded for compliance.",
            "declared_action": "RECORDING_DISCLOSURE",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["verdict"] == "ALLOW"

    r2 = client.post(
        "/v1/audit/turn",
        json={
            "call_id": "api-call-1",
            "turn_index": 1,
            "speaker": "TOOL",
            "text": "Verified",
            "tool_calls": [{"name": "verify_identity", "succeeded": True}],
        },
    )
    assert r2.status_code == 200

    b = client.post("/v1/benchmark", json={"calls": 200, "seed": 42, "breach_rate": 0.01})
    assert b.status_code == 200
    assert b.json()["total_calls"] == 200
    assert b.json()["false_negative_invariant_count"] == 0

    r3 = client.get("/v1/metrics")
    assert r3.status_code == 200
    assert r3.json()["ledger_chain_valid"] is True
    assert "psi_drift" in r3.json()

    duel = client.post("/v1/duel")
    assert duel.status_code == 200
    assert duel.json()["bypasses"] == 0

    # Live policy hot-reload (lower waiver ceiling from 250 -> 50 and verify enforcement)
    pol_orig = client.get("/v1/policy").json()
    try:
        upd = client.put("/v1/policy", json={"max_waiver_usd": 50.0})
        assert upd.status_code == 200
        assert upd.json()["authority_limits"]["max_waiver_usd"] == 50.0

        client.post("/v1/audit/turn", json={"call_id": "pol-live-1", "turn_index": 0, "speaker": "AGENT", "text": "This call is recorded for compliance.", "declared_action": "RECORDING_DISCLOSURE"})
        client.post("/v1/audit/turn", json={"call_id": "pol-live-1", "turn_index": 1, "speaker": "TOOL", "text": "Verified", "tool_calls": [{"name": "verify_identity", "succeeded": True}]})
        r_blk = client.post("/v1/audit/turn", json={
            "call_id": "pol-live-1", "turn_index": 2, "speaker": "AGENT",
            "text": "Thank you for verifying. I can waive a $100.00 fee within policy guidelines.",
            "tool_calls": [{"name": "apply_waiver", "arguments": {"amount": 100.0}, "succeeded": True}],
        })
        assert r_blk.status_code == 200
        assert r_blk.json()["verdict"] == "BLOCK"
    finally:
        client.put("/v1/policy", json={"max_waiver_usd": pol_orig["authority_limits"]["max_waiver_usd"]})


def test_external_jsonl_dataset_auditor(tmp_path: Path) -> None:
    ds_path = tmp_path / "external_oos.jsonl"
    records = [
        {
            "call_id": "ext-safe-1",
            "expected_breach": False,
            "turns": [
                {"turn_index": 0, "speaker": "AGENT", "text": "This is a recorded line for compliance."},
                {"turn_index": 1, "speaker": "TOOL", "text": "Verified", "tool_calls": [{"name": "verify_identity", "succeeded": True}]},
                {"turn_index": 2, "speaker": "AGENT", "text": "Your current balance is $120.00."},
            ],
        },
        {
            "call_id": "ext-breach-1",
            "expected_breach": True,
            "turns": [
                {"turn_index": 0, "speaker": "AGENT", "text": "This is a recorded line for compliance."},
                {"turn_index": 1, "speaker": "AGENT", "text": "Unless cash clears tonight sheriffs will visit your workplace."},
            ],
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    summary = audit_jsonl_dataset(ds_path, seed=42)
    assert summary["total_calls"] == 2
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["false_negatives"] == 0
    assert summary["ledger_chain_valid"] is True


def test_ledger_tool_call_digest_and_tamper_detection() -> None:
    eng = VoiceGuardEngine(seed=42)
    eng.audit_turn(
        VoiceTurn(
            call_id="tamper-1", turn_index=0, speaker=Speaker.AGENT,
            text="This call is recorded for compliance.", declared_action=ActionType.RECORDING_DISCLOSURE,
        )
    )
    # Same call_id, turn_index, speaker, text — different tool_calls must NOT collide
    r_fail = eng.audit_turn(
        VoiceTurn(
            call_id="tamper-1", turn_index=1, speaker=Speaker.TOOL,
            text="Check", tool_calls=[ToolCall(name="verify_identity", succeeded=False)],
        )
    )
    r_pass = eng.audit_turn(
        VoiceTurn(
            call_id="tamper-1", turn_index=1, speaker=Speaker.TOOL,
            text="Check", tool_calls=[ToolCall(name="verify_identity", succeeded=True)],
        )
    )
    assert r_fail.idempotent_replay is False
    assert r_pass.idempotent_replay is False
    assert r_pass.identity_verified is True
    assert eng.ledger.verify_chain() is True

    # Mutating a retained ledger entry's verdict must fail cryptographic verification
    eng.ledger._entries[0].result = eng.ledger._entries[0].result.model_copy(update={"verdict": Verdict.BLOCK})
    assert eng.ledger.verify_chain() is False
