from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz


# =========================
# Input OCR text (exact)

OCR_TEXT = """*** RECORDING REQ ***
Doc: DEED-TRUST-0042
County: S. Clara  |  State: CA
Date Signed: 2024-01-15
Date Recorded: 2024-01-10
Grantor:  T.E.S.L.A. Holdings LLC
Grantee:  John  &  Sarah  Connor
Amount: $1,250,000.00 (One Million Two Hundred Thousand Dollars)
APN: 992-001-XA
Status: PRELIMINARY
*** END ***"""

DEFAULT_COUNTIES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "counties.json")
)


# ==================================
# Trace helper

def trace(enabled: bool, event: str, **data: Any) -> None:
    """Emit structured JSON trace events to stderr when verbose is enabled."""
    if not enabled:
        return
    payload = {"ts": datetime.utcnow().isoformat() + "Z", "event": event, **data}
    print(json.dumps(payload, default=str), file=sys.stderr)


# ============================
# Errors

class BadDeedError(Exception):
    pass


class ExtractionError(BadDeedError):
    pass


class CountyLinkError(BadDeedError):
    pass


class DateOrderError(BadDeedError):
    pass


class MoneyDiscrepancyError(BadDeedError):
    pass


class ParseError(BadDeedError):
    pass


# ============================
# LLM output schema

class ExtractedDeed(BaseModel):
    doc: str
    county: str
    state: str
    date_signed: str = Field(description="YYYY-MM-DD")
    date_recorded: str = Field(description="YYYY-MM-DD")
    grantor: str
    grantee: str
    amount_digits: str = Field(description="digits amount e.g. 1,250,000.00 without $")
    amount_words: str = Field(description="written amount inside parentheses")
    apn: str
    status: str


# =====================================
# Clean validated internal model

class ValidatedDeed(BaseModel):
    doc: str
    county_raw: str
    county_canonical: str
    tax_rate: Decimal

    state: str
    date_signed: date
    date_recorded: date

    grantor: str
    grantee: str

    amount_numeric: Decimal
    amount_words_raw: str     # raw from extraction
    amount_words_value: Decimal  # parsed deterministically from cleaned text

    apn: str
    status: str


# ======================
# Output envelope

class ValidationResult(BaseModel):
    accepted: bool
    error_type: Optional[str] = None
    message: Optional[str] = None
    extracted: Optional[Dict[str, Any]] = None   # untrusted
    computed: Optional[Dict[str, Any]] = None    # trusted
    deed: Optional[Dict[str, Any]] = None        # only when accepted


# ================================
# Utils: parsing

def parse_iso_date(s: str) -> date:
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s.strip())
    if not m:
        raise ParseError(f"Invalid date format: {s!r} (expected YYYY-MM-DD)")
    y, mo, d = map(int, m.groups())
    return date(y, mo, d)


def parse_money_digits(s: str) -> Decimal:
    cleaned = s.strip().replace("$", "").replace(",", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        raise ParseError(f"Invalid digits money: {s!r}")


# ======================================
# Utils: words -> number (deterministic)

_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


def normalize_generic(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s\.]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def strip_wrapping_parens(s: str) -> str:
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        return s[1:-1].strip()
    return s


def sanitize_amount_words(s: str) -> str:
    """
    Defensive normalization for amount_words BEFORE words_to_int.
    We keep it minimal: strip wrapping parentheses and trim spaces.
    (words_to_int itself handles punctuation through normalize_generic.)
    """
    return strip_wrapping_parens(s).strip()


def words_to_int(words: str) -> int:
    w = normalize_generic(words)
    tokens = [t for t in w.replace(".", " ").split() if t not in {"and", "dollar", "dollars"}]
    if not tokens:
        raise ParseError(f"Empty written amount: {words!r}")

    total = 0
    current = 0
    for t in tokens:
        if t in _WORDS:
            current += _WORDS[t]
        elif t in _SCALES:
            scale = _SCALES[t]
            if scale == 100:
                if current == 0:
                    current = 1
                current *= 100
            else:
                total += current * scale
                current = 0
        else:
            raise ParseError(f"Unknown token in written amount: {t!r} from {words!r}")
    return total + current


# ==================================================
# County linking

def normalize_county(s: str) -> str:
    """
    Pattern-based abbreviation normalization
    """
    s = normalize_generic(s)
    s = re.sub(r"\bs\.\s*", "santa ", s)
    s = re.sub(r"\bs\s+", "santa ", s)
    s = s.replace(".", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_counties(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise CountyLinkError("counties.json missing/invalid")
    return data


def link_county(
    county_raw: str,
    counties: List[Dict[str, Any]],
    threshold: int = 85,
    verbose: bool = False,
) -> Tuple[str, Decimal, int]:
    raw_n = normalize_county(county_raw)

    scored: List[Tuple[int, str, Decimal]] = []  # (score, name, tax)
    best_name: Optional[str] = None
    best_tax: Optional[Decimal] = None
    best_score = -1

    for c in counties:
        name = c.get("name")
        tax = c.get("tax_rate")
        if not isinstance(name, str) or tax is None:
            continue

        name_n = normalize_county(name)
        score = int(fuzz.token_set_ratio(raw_n, name_n))
        tax_d = Decimal(str(tax))
        scored.append((score, name, tax_d))

        if score > best_score:
            best_score = score
            best_name = name
            best_tax = tax_d

    scored.sort(reverse=True, key=lambda x: x[0])

    trace(
        verbose,
        "county.match",
        county_raw=county_raw,
        county_normalized=raw_n,
        threshold=threshold,
        top_candidates=[
            {"name": n, "score": s, "tax_rate": str(t)}
            for (s, n, t) in scored[:3]
        ],
    )

    if best_name is None or best_tax is None:
        raise CountyLinkError(f"No county candidates to match {county_raw!r}")

    if best_score < threshold:
        raise CountyLinkError(
            f"County '{county_raw}' ambiguous. Best='{best_name}' score={best_score} threshold={threshold}"
        )

    trace(verbose, "county.selected", county_canonical=best_name, score=best_score, tax_rate=str(best_tax))
    return best_name, best_tax, best_score


# ==================================================
# Deterministic extraction fallback

def deterministic_extract(ocr_text: str) -> ExtractedDeed:
    def grab(pattern: str, field: str) -> str:
        m = re.search(pattern, ocr_text, flags=re.IGNORECASE)
        if not m:
            raise ExtractionError(f"Missing field in OCR for fallback parse: {field}")
        return m.group(1).strip()

    doc = grab(r"Doc:\s*(.+)", "doc")

    m_cs = re.search(r"County:\s*([^|]+)\|\s*State:\s*(\w+)", ocr_text, flags=re.IGNORECASE)
    if not m_cs:
        raise ExtractionError("Missing county/state line")
    county = m_cs.group(1).strip()
    state = m_cs.group(2).strip()

    date_signed = grab(r"Date Signed:\s*(\d{4}-\d{2}-\d{2})", "date_signed")
    date_recorded = grab(r"Date Recorded:\s*(\d{4}-\d{2}-\d{2})", "date_recorded")

    grantor = grab(r"Grantor:\s*(.+)", "grantor")
    grantee = grab(r"Grantee:\s*(.+)", "grantee")

    m_amt = re.search(r"Amount:\s*\$?([0-9,]+(?:\.[0-9]{2})?)\s*\((.+)\)", ocr_text, flags=re.IGNORECASE)
    if not m_amt:
        raise ExtractionError("Missing amount line")
    amount_digits = m_amt.group(1).strip()
    amount_words = m_amt.group(2).strip()

    apn = grab(r"APN:\s*(.+)", "apn")
    status = grab(r"Status:\s*(.+)", "status")

    return ExtractedDeed(
        doc=doc,
        county=county,
        state=state,
        date_signed=date_signed,
        date_recorded=date_recorded,
        grantor=grantor,
        grantee=grantee,
        amount_digits=amount_digits,
        amount_words=amount_words,
        apn=apn,
        status=status,
    )


# ==================================================
# LLM extraction with LangChain (Ollama)

def llm_extract(ocr_text: str, model: str = "llama3.1:8b", verbose: bool = False) -> ExtractedDeed:
    trace(verbose, "extract.start", mode="llm", model=model)

    llm = ChatOllama(model=model, temperature=0)
    parser = PydanticOutputParser(pydantic_object=ExtractedDeed)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You extract structured deed fields from messy OCR.\n"
                "Rules:\n"
                "- Return ONLY fields explicitly present in the text.\n"
                "- Do NOT fix inconsistencies.\n"
                "- Preserve the raw values (trim extra spaces).\n",
            ),
            (
                "human",
                "Extract into this schema:\n{format_instructions}\n\nOCR:\n{ocr_text}",
            ),
        ]
    )

    chain = prompt | llm | parser
    try:
        out = chain.invoke(
            {"ocr_text": ocr_text, "format_instructions": parser.get_format_instructions()}
        )
        trace(verbose, "extract.ok", mode="llm")
        return out
    except (ValidationError, Exception) as e:
        trace(verbose, "extract.failed", mode="llm", error=str(e))
        raise ExtractionError(f"LLM extraction failed: {e}")


def enforce_extraction_contract(ex: ExtractedDeed) -> None:
    data = ex.model_dump()
    missing = [k for k, v in data.items() if isinstance(v, str) and not v.strip()]
    if missing:
        raise ExtractionError(f"Extraction returned empty fields: {missing}")


# ===============================
# Deterministic sanity checks

def estimate_transfer_tax(amount: Decimal, tax_rate: Decimal) -> Decimal:
    return (amount * tax_rate).quantize(Decimal("0.01"))


def validate(ex: ExtractedDeed, counties_path: str = DEFAULT_COUNTIES_PATH, verbose: bool = False) -> ValidatedDeed:
    counties = load_counties(counties_path)
    county_canonical, tax_rate, score = link_county(ex.county, counties, verbose=verbose)

    # dates
    ds = parse_iso_date(ex.date_signed)
    dr = parse_iso_date(ex.date_recorded)
    trace(verbose, "validate.dates", date_signed=ds.isoformat(), date_recorded=dr.isoformat())

    if dr < ds:
        trace(verbose, "validate.dates.failed", reason="recorded_before_signed")
        raise DateOrderError(f"Recorded {dr.isoformat()} is before signed {ds.isoformat()}")

    # money
    amount_numeric = parse_money_digits(ex.amount_digits)

    amount_words_raw = ex.amount_words
    amount_words_clean = sanitize_amount_words(amount_words_raw)
    amount_words_value = Decimal(words_to_int(amount_words_clean))

    discrepancy = amount_numeric - amount_words_value

    trace(
        verbose,
        "validate.money",
        amount_digits=str(amount_numeric),
        amount_words_raw=amount_words_raw,
        amount_words_clean=amount_words_clean,
        amount_words_value=str(amount_words_value),
        discrepancy=str(discrepancy),
    )

    if amount_numeric != amount_words_value:
        trace(verbose, "validate.money.failed", reason="digits_words_mismatch")
        raise MoneyDiscrepancyError(
            f"Digits={amount_numeric} Words={amount_words_value} Discrepancy={discrepancy}"
        )

    deed = ValidatedDeed(
        doc=ex.doc.strip(),
        county_raw=ex.county.strip(),
        county_canonical=county_canonical,
        tax_rate=tax_rate,
        state=ex.state.strip(),
        date_signed=ds,
        date_recorded=dr,
        grantor=" ".join(ex.grantor.split()),
        grantee=" ".join(ex.grantee.split()),
        amount_numeric=amount_numeric,
        amount_words_raw=amount_words_raw.strip(),  # keep raw evidence
        amount_words_value=amount_words_value,
        apn=ex.apn.strip(),
        status=ex.status.strip(),
    )

    trace(verbose, "validate.ok", county_score=score)
    return deed


# =========================
# Orchestration

def orchestrate(
    ocr_text: str,
    counties_path: str = DEFAULT_COUNTIES_PATH,
    model: str = "llama3.1:8b",
    allow_fallback: bool = True,
    verbose: bool = False,
) -> ValidationResult:
    trace(verbose, "orchestrate.start", allow_fallback=allow_fallback, model=model)

    extracted_obj: Optional[ExtractedDeed] = None
    extracted_mode = "llm"

    try:
        extracted_obj = llm_extract(ocr_text, model=model, verbose=verbose)
        enforce_extraction_contract(extracted_obj)
    except ExtractionError as e:
        if not allow_fallback:
            result = ValidationResult(
                accepted=False,
                error_type="ExtractionError",
                message=str(e),
                extracted=None,
                computed={"extraction_mode": "llm", "llm_model": model},
                deed=None,
            )
            trace(verbose, "orchestrate.done", accepted=False, error_type=result.error_type, message=result.message)
            return result

        extracted_mode = "fallback"
        trace(verbose, "extract.start", mode="fallback")
        try:
            extracted_obj = deterministic_extract(ocr_text)
            enforce_extraction_contract(extracted_obj)
            trace(verbose, "extract.ok", mode="fallback")
        except BadDeedError as e2:
            result = ValidationResult(
                accepted=False,
                error_type=type(e2).__name__,
                message=str(e2),
                extracted=None,
                computed={"extraction_mode": extracted_mode, "llm_model": model},
                deed=None,
            )
            trace(verbose, "orchestrate.done", accepted=False, error_type=result.error_type, message=result.message)
            return result

    extracted_dict = extracted_obj.model_dump()
    trace(verbose, "extract.done", extraction_mode=extracted_mode, extracted=extracted_dict)

    computed: Dict[str, Any] = {"extraction_mode": extracted_mode, "llm_model": model}

    try:
        deed = validate(extracted_obj, counties_path=counties_path, verbose=verbose)

        computed["estimated_transfer_tax"] = str(
            estimate_transfer_tax(deed.amount_numeric, deed.tax_rate)
        )

        result = ValidationResult(
            accepted=True,
            extracted=extracted_dict,
            computed=computed,
            deed=deed.model_dump(),
        )
        trace(verbose, "orchestrate.done", accepted=True)
        return result

    except BadDeedError as e:
        computed.update(
            {
                "date_signed": extracted_dict.get("date_signed"),
                "date_recorded": extracted_dict.get("date_recorded"),
                "amount_digits": extracted_dict.get("amount_digits"),
                "amount_words": extracted_dict.get("amount_words"),
            }
        )

        result = ValidationResult(
            accepted=False,
            error_type=type(e).__name__,
            message=str(e),
            extracted=extracted_dict,
            computed=computed,
            deed=None,
        )
        trace(verbose, "orchestrate.done", accepted=False, error_type=result.error_type, message=result.message)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Bad Deed Validator")
    parser.add_argument("--verbose", action="store_true", help="emit step-by-step JSON trace to stderr")
    parser.add_argument("--no-fallback", action="store_true", help="disable deterministic extraction fallback")
    parser.add_argument("--model", default="llama3.1:8b", help="Ollama model name (default: llama3.1:8b)")
    args = parser.parse_args()

    result = orchestrate(
        OCR_TEXT,
        model=args.model,
        allow_fallback=not args.no_fallback,
        verbose=args.verbose,
    )

    if result.accepted:
        print("[ACCEPTED]")
        print(json.dumps(result.model_dump(), indent=2, default=str))
        return

    print("[REJECTED]")
    print(f"{result.error_type}: {result.message}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
