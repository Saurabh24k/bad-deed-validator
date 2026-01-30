# Bad Deed Validator

## Overview

This project implements a **defensive validation pipeline** for OCR-scanned real-estate deeds.

At Propy’s scale, an LLM **cannot be trusted to be correct**. If an AI hallucinates or “fixes” a number on a deed, the system could accidentally record a **fraudulent transaction on-chain**.

This project demonstrates how to:

* use an LLM **only where it is strong** (fuzzy extraction from messy OCR), and
* rely exclusively on **deterministic code** for anything that affects correctness, money, or acceptance.

**Core principle:**

> **LLMs may extract. They may never decide.**

---

## High-Level Architecture

```
OCR Text
   │
   ▼
[ LLM Extraction ]            ← fuzzy, untrusted
   │
   ▼
[ Extraction Contract Check ] ← fail if anything is missing
   │
   ▼
[ Deterministic Validation ]  ← trusted gate
   │
   ├─ Date logic checks
   ├─ Money consistency checks
   ├─ County normalization + lookup
   │
   ▼
[ ACCEPT / REJECT ]
```

The system is **fail-closed**: if *anything* is ambiguous, inconsistent, or unverifiable, the deed is rejected.

---

## Design Decisions (Intentional & Explicit)

### 1. LLM is used only for extraction

* Uses an **open-source model via Ollama** (`llama3.1:8b`) through LangChain
* LLM output is parsed into a **strict Pydantic schema**
* The LLM is explicitly instructed:

  * not to infer missing data
  * not to fix inconsistencies
  * not to “clean up” numbers

If the LLM:

* fails,
* hallucinates structure, or
* returns empty fields,

the pipeline **fails closed**, or (optionally) falls back to a deterministic parser.

> The LLM never participates in validation or acceptance.

---

### 2. Deterministic validation is the only gatekeeper

All acceptance logic is **pure Python**, not AI-driven.

#### Date logic (hard failure)

Rule:

```
Date Recorded must not precede Date Signed
```

If violated → `DateOrderError`

This is checked using strict `datetime.date` comparisons.

---

#### Money logic (hard failure)

Rule:

```
Digits amount must equal written amount
```

Implementation details:

* Digit amount parsed with `Decimal`
* Written amount converted to a number using a deterministic word parser
* Difference computed exactly (no floats)
* Even a $1 mismatch fails the deed

If violated → `MoneyDiscrepancyError`

There is **no auto-correction** and no “best guess”.

---

### 3. Evidence is preserved; validation is normalized

Raw extracted values are preserved **exactly as seen**, while validation operates on normalized forms.

Example (money):

* `amount_words_raw` → original OCR evidence
* `amount_words_value` → parsed numeric value
* `amount_numeric` → digit value from OCR

This separation ensures:

* auditability
* debuggability
* zero silent mutation of inputs

---

### 4. County enrichment is rule-based and data-driven (not hardcoded)

The OCR may say:

```
S. Clara
```

The reference data contains:

```
Santa Clara
```

Approach:

* Pattern-based normalization (rules, not one-off mappings)
* Fuzzy matching using `rapidfuzz`
* Confidence threshold enforced
* Full candidate visibility in verbose mode

If no confident match exists → `CountyLinkError`

This is **not** a hardcoded mapping:

* the rule handles abbreviations generically
* matching is resolved against reference data at runtime
* ambiguous matches fail closed

---

### 5. Full audit trail via structured tracing

With `--verbose`, the program emits **structured JSON trace events** to stderr.

These include:

* extraction start / success / failure
* county match candidates and scores
* date validation steps
* money reconciliation
* final accept / reject decision

This allows a reviewer to understand *why* a deed failed **without reading the code**.

---

## Demonstrated Behavior (Proof, Not Claims)

### Case 1 — Impossible date order (REJECTED)

```bash
python -m src.bad_deed_validator --verbose
```

Output:

```
[REJECTED]
DateOrderError: Recorded 2024-01-10 is before signed 2024-01-15
```

This proves date logic is **deterministic and fail-closed**.

---

### Case 2 — Dates fixed, money mismatch (REJECTED)

```bash
python - <<'PY'
from src.bad_deed_validator import OCR_TEXT, orchestrate

txt = OCR_TEXT.replace("Date Recorded: 2024-01-10", "Date Recorded: 2024-01-20")
res = orchestrate(txt)
print(res.accepted, res.error_type, res.message)
PY
```

Output:

```
False MoneyDiscrepancyError Digits=1250000.00 Words=1200000 Discrepancy=50000.00
```

This proves numeric reconciliation is **code-enforced**, not guessed.

---

### Case 3 — Dates + money fixed (ACCEPTED)

```bash
python - <<'PY'
from src.bad_deed_validator import OCR_TEXT, orchestrate

txt = OCR_TEXT.replace("Date Recorded: 2024-01-10", "Date Recorded: 2024-01-20")
txt = txt.replace(
    "One Million Two Hundred Thousand Dollars",
    "One Million Two Hundred Fifty Thousand Dollars"
)

res = orchestrate(txt)
print(res.accepted)
print(res.deed)
PY
```

Output (trimmed):

```
True
{
  "county_canonical": "Santa Clara",
  "tax_rate": "0.012",
  "amount_numeric": "1250000.00",
  "date_signed": "2024-01-15",
  "date_recorded": "2024-01-20"
}
```

This proves the system **accepts clean data without resistance**.

---

## Testing Strategy

### Deterministic tests (always run)

```bash
pytest -q
```

Output:

```
7 passed in 24.83s
```

These tests verify:

* impossible date rejection
* money mismatch rejection
* acceptance path correctness

They do **not** rely on LLM behavior.

---

### LLM involvement

* LLM usage is isolated to extraction
* Validation logic is fully testable without AI
* This avoids flaky tests and preserves correctness guarantees

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run validator (with audit trail)

```bash
python -m src.bad_deed_validator --verbose
```

### Disable fallback extraction (strict mode)

```bash
python -m src.bad_deed_validator --no-fallback
```
