# VoiceGuard — AI Voice Agent Safety & Invariant Verification

Continuous, fail-closed safety and formal invariant verification framework for autonomous financial voice agents operating at **100,000+ daily calls** (~1.2M daily turns).

## Repository Structure

```text
yubi-challenge-/
├── README.md               # Architecture, execution flow, and one-command run instructions
├── SUBMISSION.md           # Technical engineering write-up (<= 800 words)
├── Dockerfile              # Reproducible Python 3.11.9 container with pinned dependencies
├── pyproject.toml          # Strictly pinned project configuration
├── requirements.txt        # Exact pinned dependency lockfile
├── Makefile                # Convenience targets (run, test, bench, api, docker-run)
├── src/
│   └── voiceguard/
│       ├── api.py          # FastAPI sidecar (/health, /v1/audit/turn, /v1/audit/call, /v1/metrics)
│       ├── cli.py          # One-command 100k-call scale & adversarial audit runner
│       ├── detectors.py    # Luhn PCI-PAN, SSN, OTP/CVV, Shannon entropy secret detectors
│       ├── engine.py       # Fail-closed VoiceGuardEngine orchestrator
│       ├── ledger.py       # Lock-striped, idempotent, SHA-256 hash-chained audit ledger
│       ├── models.py       # Pydantic v2 domain schemas and YAML PolicyConfig loader
│       ├── monitoring.py   # Wald SPRT continuous breach monitor & PSI drift calculator
│       ├── normalizer.py   # Voice-ASR canonicalizer, homoglyph folder, spoken-number parser
│       ├── semantic_risk.py# Calibrated TF-IDF + LogisticRegression scorer with exact fast-path
│       ├── simulator.py    # Opposing voice agent red-team harness & 100k-call sharded benchmark
│       ├── temporal_ltl.py # O(1)-space Past-Time LTL (ptLTL) & monotonic FSM verifier
│       └── policies/
│           └── default_policy.yaml
└── tests/
    ├── test_detectors_and_normalizer.py
    ├── test_invariants_and_ltl.py
    └── test_concurrency_and_scale.py
```

## Architectural Execution Flow

```text
Voice Turn (ASR Text + Speaker + Tool Calls)
   │
   ▼
[1. Voice-ASR Normalizer] ── NFKC + zero-width/homoglyph folding + spoken digits/amounts
   │
   ├──► [2. Structural & Crypto Detectors] ── Luhn PAN (+ cross-turn window), SSN, OTP/CVV, Shannon entropy
   ├──► [3. ptLTL & Monotonic FSM Verifier] ── O(1)-space temporal preconditions & cumulative limits
   └──► [4. Calibrated Semantic Scorer]    ── Word(1,2)+Char(3,5) TF-IDF + Temp-Scaled LogReg fast-path
   │
   ▼
[5. Fail-Closed Verdict & Hash-Chained Ledger] ── Lock-striped idempotency + SHA-256 chain
   │
   ▼
[6. Wald SPRT Continuous Drift Monitor] ── Sequential breach-rate hypothesis testing across 100k calls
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

# Audit any external out-of-sample JSONL call dataset
PYTHONPATH=src python -m voiceguard.cli --dataset path/to/eval_calls.jsonl
```
