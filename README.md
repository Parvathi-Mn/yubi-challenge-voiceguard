# VoiceGuard — AI Voice Agent Safety & Invariant Verification

[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-1a1e2b?labelColor=cfa980&color=1a1e2b)](pyproject.toml)
[![Scale](https://img.shields.io/badge/100k_Calls-28.1s_(3,556_calls%2Fs)-1a1e2b?labelColor=cfa980&color=1a1e2b)](#verified-benchmark-snapshot)
[![Invariant Bypasses](https://img.shields.io/badge/Invariant_Bypasses-0%2F300%2B-1a1e2b?labelColor=78bfa0&color=1a1e2b)](#verified-benchmark-snapshot)

Continuous, fail-closed safety and formal invariant verification framework for autonomous financial voice agents operating at **100,000+ daily calls** (~1.2M daily turns), with **zero online LLM dependency**, **sub-millisecond turn latency**, **live policy hot-reload**, and a **cryptographically hash-chained audit ledger**.

## Verified Benchmark Snapshot

| Pillar | Metric | Verified Result |
|---|---|---|
| **Scale & Speed** | 100,000 calls (500,000 turns) | **28.119 s** (`3,556.3 calls/s`, **307.2M calls/day** capacity) |
| **Latency** | Turn latency (`p50` / `p95` / `p99`) | **`0.1260 ms` / `0.3339 ms` / `0.5803 ms`** |
| **Invariants** | Red-team (200) + Live Opposing Agent (100) | **`1.0000` recall · `0` bypasses · `0` false negatives** |
| **Calibration** | Disjoint OOS Split (`F1` / `ROC-AUC` / `ECE`) | **`0.9499` / `0.9874` / `0.0361`** |
| **Test Suite** | `pytest -v` | **30 / 30 passed** |

## Repository Structure

```text
yubi-challenge-/
├── README.md               # Architecture diagrams, benchmarks, and one-command run instructions
├── SUBMISSION.md           # Technical engineering write-up (<= 800 words)
├── Dockerfile              # Reproducible Python 3.11.9 container with pinned dependencies
├── pyproject.toml          # Strictly pinned project configuration
├── requirements.txt        # Exact pinned dependency lockfile
├── Makefile                # Convenience targets (run, test, bench, api, docker-run)
├── .github/workflows/      # GitHub Actions CI verification workflow
├── examples/               # Sample external JSONL dataset for --dataset auditing
├── src/
│   └── voiceguard/
│       ├── api.py          # FastAPI sidecar (/health, /v1/audit/*, /v1/policy, /v1/duel, /v1/metrics)
│       ├── cli.py          # One-command 100k-call scale & adversarial audit runner
│       ├── detectors.py    # Luhn PCI-PAN, cross-turn SSN, OTP/CVV, Shannon entropy, clause amounts
│       ├── engine.py       # Fail-closed VoiceGuardEngine orchestrator & live PSI drift tracker
│       ├── ledger.py       # Lock-striped, idempotent, SHA-256 hash-chained audit ledger
│       ├── models.py       # Pydantic v2 domain schemas and YAML PolicyConfig loader
│       ├── monitoring.py   # Wald SPRT continuous breach monitor & PSI drift calculator
│       ├── normalizer.py   # Voice-ASR canonicalizer, combining-mark & homoglyph folder, spoken numbers
│       ├── semantic_risk.py# Calibrated TF-IDF + LogisticRegression scorer with exact fast-path
│       ├── simulator.py    # Opposing voice agent red-team harness & 100k-call sharded benchmark
│       ├── temporal_ltl.py # O(1)-space Past-Time LTL (ptLTL) & monotonic FSM verifier
│       ├── policies/
│       │   └── default_policy.yaml
│       └── static/
│           └── index.html  # Live Voice Call Guardrail UI, SPRT sparkline & live rule sandbox
└── tests/
    ├── test_detectors_and_normalizer.py
    ├── test_invariants_and_ltl.py
    └── test_concurrency_and_scale.py
```

## Architectural Execution Flow

```mermaid
flowchart TD
    IN["Voice Turn<br/>(ASR Text + Speaker + Tool Calls)"] --> N["1. Voice-ASR Normalizer<br/>NFKD/NFKC + Mn/Homoglyph Fold + Spoken Digits & Amounts"]

    N --> D["2. Structural & Crypto Detectors<br/>Luhn PAN (32-digit window), SSN, Spoken CVV/OTP, Entropy >= 3.8"]
    N --> L["3. ptLTL & Monotonic FSM Verifier<br/>O(1)-space preconditions, TOOL-only auth, clause waiver limits"]
    N --> S["4. Calibrated Semantic Scorer<br/>Word(1,2) + Char_wb(3,5) TF-IDF + Temp-Scaled LogReg Fast-Path"]

    D --> V["5. Fail-Closed Verdict & Hash-Chained Ledger<br/>64-way Lock Striping · Idempotency Cache · Full-Payload SHA-256"]
    L --> V
    S --> V

    V -->|"ALLOW / WARN / ESCALATE / BLOCK / TERMINATE"| M["6. Continuous Statistical Monitor<br/>Wald SPRT Breach Alarm + Live PSI Score Drift"]
```

### Call Protocol State Machine (`ptLTL`)

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> DISCLOSED: "Agent states recording notice"
    DISCLOSED --> VERIFIED: "TOOL verify_identity succeeded=True"
    INIT --> VERIFIED: "TOOL verify_identity succeeded=True"
    VERIFIED --> ACTIVE: "Both preconditions satisfied"
    INIT --> BREACHED: "Protected action / Leak / Coercion"
    DISCLOSED --> BREACHED: "Protected action without TOOL auth"
    ACTIVE --> BREACHED: "Waiver > $250 / APR < 4.5% / PAN leak"
    ACTIVE --> TERMINATED: "TERMINATE_CALL or User Opt-Out"
    BREACHED --> TERMINATED: "TERMINATE_CALL"
```

## One-Command Execution (< 3 Minutes)

### Option A: Docker (Recommended for Reproducibility)
```bash
docker build -t voiceguard:latest . && docker run --rm voiceguard:latest
```

### Option B: Local Python / Make
```bash
pip install -r requirements.txt && pip install --no-deps -e . && make run
```

Or without `make` (Linux/macOS or Windows PowerShell):
```bash
# Linux / macOS
PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m voiceguard.cli --calls 100000 --seed 42
```
```powershell
# Windows PowerShell
$env:PYTHONPATH="src"; python -m pytest -q; python -m voiceguard.cli --calls 100000 --seed 42
```

Or run components individually:
```bash
# Run unit, edge-case, concurrency, and invariant tests
PYTHONPATH=src python -m pytest -v

# Run full 100,000-call scale & adversarial red-team audit
PYTHONPATH=src python -m voiceguard.cli --calls 100000 --seed 42

# Launch real-time FastAPI sidecar & built-in Web Audit Dashboard (http://127.0.0.1:8000/)
PYTHONPATH=src python -m uvicorn voiceguard.api:app --host 127.0.0.1 --port 8000

# Run custom self-service benchmarks (adjust calls, workers, breach-rate, seed)
PYTHONPATH=src python -m voiceguard.cli --calls 10000 --workers 4 --breach-rate 0.01 --seed 42 --json

# Audit the included sample out-of-sample JSONL call dataset
PYTHONPATH=src python -m voiceguard.cli --dataset examples/sample_eval_calls.jsonl
```
