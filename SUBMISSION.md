# Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification

- **Candidate Name:** Parvathi M
- **Institution:** VIT Bhopal
- **Roll Number:** 23BCE11828
- **Selected Problem Statement Identifier and Title:** Problem 4: AI voice agent safety and invariant verification
- **GitHub Repository Link:** https://github.com/Parvathi-Mn/yubi-challenge-voiceguard
- **Target Commit Hash:** e4de4531a61ec8a7b7703f71737b40bd94be747a (this is the last second one, the last one is provided in the google form.)

## 1. Problem Definition
Autonomous voice agents handling **100,000 daily calls** (~1.2M turns/day) risk PCI/PII leakage across ASR transcripts, skipped regulatory disclosures, prompt-injection authentication bypass, unauthorized fee waivers, TCPA opt-out violations, and coercive speech. LLM-as-a-judge auditing is slow, costly, and non-deterministic. VoiceGuard establishes a deterministic, fail-closed verification framework enforcing formal temporal invariants and continuous drift auditing at scale.

## 2. Solution Approach with Use Case
**Use Case:** Inline guardrail sidecar and continuous batch auditor for an enterprise outbound financial voice agent.

**User Workflow:**
1. Operators configure monetary limits, disclosure preconditions, and thresholds in `default_policy.yaml`.
2. Each live or replayed `VoiceTurn` enters `VoiceGuardEngine` via FastAPI (`/v1/audit/turn`) or CLI batch runner (`--calls` or `--dataset`).
3. The engine canonicalizes ASR text, runs structural PII/secret checks, steps the Past-Time LTL (`ptLTL`) state machine, and scores semantic risk.
4. Violations emit deterministic `REDACT_AND_WARN`, `ESCALATE`, `BLOCK`, or `TERMINATE` verdicts with counterfactual repair hints into a hash-chained ledger while Wald's SPRT monitors breach drift.

**Decision Trade-Off & Rationale:** Replacing an online LLM judge with symbolic `ptLTL` plus calibrated linear NLP trades deep reasoning for sub-millisecond CPU latency, zero GPU cost, and provable invariant enforcement.

## 3. User Interface Design
Triple interface: Rich CLI audit summary (`voiceguard.cli`), FastAPI Web Dashboard (`/`) featuring live `ptLTL` FSM visualization, Wald SPRT sparkline, live Red-Team Duel, and live policy hot-reload, plus REST endpoints (`/health`, `/v1/audit/turn`, `/v1/audit/call`, `/v1/duel`, `/v1/policy`, `/v1/benchmark`, `/v1/metrics`).

## 4. System Architecture & Technical Approach
1. **ASR Canonicalizer (`normalizer.py`):** Unicode NFKD/NFKC, combining-mark (`Mn`) and zero-width stripping, Cyrillic/Greek homoglyph folding, spoken digit parsing across comma/hyphen splits (`"four, double five..."`, `"oh"` -> `"0"`), and spoken/decimal amount & percent extraction.
2. **Structural Detectors (`detectors.py`):** Mod-10 Luhn + IIN validation over a 32-digit per-call rolling window (catching split-turn PANs), cross-turn SSN validation, numeric/spoken OTP/CVV/PIN detection, and Shannon entropy scanning ($H \ge 3.8$ bits/char).
3. **`ptLTL` & Monotonic FSM (`temporal_ltl.py`):** Enforces $O(1)$-space temporal invariants across both `AGENT` and `TOOL` turns:
   - $\square(\text{ProtectedAction} \rightarrow \Diamond^{-1}\text{RecordingDisclosed})$
   - $\square(\text{ProtectedAction} \rightarrow \Diamond^{-1}\text{IdentityVerified}_{\text{TOOL}})$
   - $\square(\text{UserOptOut} \rightarrow \bigcirc_{\le 1}\text{Terminated})$
   - $\square(\sum \text{Waiver}_t \le W_{\max})$
4. **Calibrated Semantic Scorer (`semantic_risk.py`):** Word `(1,2)` + `char_wb` `(3,5)` TF-IDF + L2 `LogisticRegression`, temperature-scaled on a disjoint calibration fold. Weights flatten into hash lookups matching `sklearn.predict_proba` within $10^{-6}$ without CSR overhead.
5. **Ledger & Monitoring (`ledger.py`, `monitoring.py`):** 64-way lock striping, bounded idempotency cache (keyed by speaker, action, tool calls, and text), full-payload SHA-256 chain, Wald SPRT ($p_0=0.002, p_1=0.005, \alpha=\beta=0.01$), and live PSI drift monitoring.

## 5. Invariants, Concurrency & Edge Conditions
- **Fail-Closed Safety:** Internal verifier exceptions force `Verdict.BLOCK` (`fail_closed_triggered=True`).
- **Tamper-Resistant Auth & Transactional Limits:** `identity_verified` advances solely via verified `TOOL` calls; negated disclosures (`"skip the recording notice"`) never satisfy preconditions; blocked waivers do not poison subsequent compliant repairs.
- **Monotonicity & Idempotency:** Non-monotonic `turn_index` triggers `FSM-NONMONOTONIC-TURN`; identical turns replay cached verdicts with zero duplicate ledger writes.
- **Edge Cases Tested:** Comma/hyphen spoken PANs, cross-turn PANs/SSNs, cumulative split waivers, homoglyph/diacritic coercion, reversed/spoken APRs (`"3.5% APR"`), spoken CVVs, `TOOL`-turn bypasses, and 100 closed-loop `LiveOpposingAgent` episodes (`0` bypasses).

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.11.9, 4 sharded workers, `seed=42`, 5-turn calls, 0.8% breach injection):
- **Throughput:** **100,000 calls (500,000 turns)** audited in **30.272 s** (**3,303.4 calls/s**; projected capacity **285,415,962 calls/day**).
- **Turn Latency:** `p50 = 0.1926 ms`, `p95 = 0.3248 ms`, `p99 = 0.4313 ms`, `p99.9 = 0.7166 ms`.
- **OOS Generalization (disjoint compositional split):** Precision `0.9518`, Recall `0.9480`, F1 `0.9499`, ROC-AUC `0.9874`, ECE `0.0361`.
- **Adversarial & Drift:** `1.0000` recall across 200 red-team scenarios (`0` invariant false negatives); SPRT flagged `783` breaches (`0.7830%`, `REJECT_H0_ALERT`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Linear TF-IDF fast-path yields sub-millisecond CPU latency, while subtle sarcasm outside n-grams requires periodic retraining or async LLM escalation on borderline scores (`0.55–0.78`).
- **10x Bottleneck (1M Daily Calls):** Single-process ledger locks and `OrderedDict` call states saturate at 10x concurrent load. **Remediation:** Shard by `hash(call_id)` across stateless pods backed by Redis (`CallProtocolState` TTL) and Kafka + Merkle-partitioned Parquet storage.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI assistant (Gemini 4 Hydrogen) for scaffolding, test generation, adversarial auditing, and profiling optimization.
- **Captured AI Bugs & Fixes:** (1) Initial AI-authored spoken-digit normalizer dropped `"four"` and `"oh"` in `"four double five three oh triple zero one"` and broke across commas/hyphens because `_is_digit_token()` omitted multipliers and punctuation interrupted adjacency; fixed via multiplier handling and separator collapsing. (2) Temperature scaling on a disjoint calibration fold reduced OOS ECE from `0.1907` to `0.0361`.
