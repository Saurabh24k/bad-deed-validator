import os
import socket
import pytest

from src.bad_deed_validator import (
    OCR_TEXT,
    ExtractedDeed,
    llm_extract,
    validate,
    orchestrate,
    DateOrderError,
    MoneyDiscrepancyError,
)

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
COUNTIES = os.path.join(ROOT, "counties.json")


# =========================
# Helpers

def ollama_is_running(host: str = "127.0.0.1", port: int = 11434, timeout: float = 0.2) -> bool:
    """
    Minimal health check without extra deps.
    Ollama default server is localhost:11434.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ========================
# Unit tests (no LLM)

def test_unit_rejects_impossible_date_order():
    ex = ExtractedDeed(
        doc="DEED-TRUST-0042",
        county="S. Clara",
        state="CA",
        date_signed="2024-01-15",
        date_recorded="2024-01-10",
        grantor="T.E.S.L.A. Holdings LLC",
        grantee="John & Sarah Connor",
        amount_digits="1,250,000.00",
        amount_words="One Million Two Hundred Fifty Thousand Dollars",
        apn="992-001-XA",
        status="PRELIMINARY",
    )
    with pytest.raises(DateOrderError):
        validate(ex, COUNTIES)


def test_unit_rejects_money_mismatch_when_dates_fixed():
    ex = ExtractedDeed(
        doc="DEED-TRUST-0042",
        county="S. Clara",
        state="CA",
        date_signed="2024-01-15",
        date_recorded="2024-01-20",
        grantor="T.E.S.L.A. Holdings LLC",
        grantee="John & Sarah Connor",
        amount_digits="1,250,000.00",
        amount_words="One Million Two Hundred Thousand Dollars",  # mismatch (1,200,000)
        apn="992-001-XA",
        status="PRELIMINARY",
    )
    with pytest.raises(MoneyDiscrepancyError):
        validate(ex, COUNTIES)


def test_unit_accepts_when_all_consistent_and_amount_words_has_parentheses():
    """
    Proves the paranoid cleanup: amount_words may arrive wrapped in parentheses
    (e.g., from LLM output). Validation should still parse correctly.
    """
    ex = ExtractedDeed(
        doc="DEED-TRUST-0042",
        county="S. Clara",
        state="CA",
        date_signed="2024-01-15",
        date_recorded="2024-01-20",
        grantor="T.E.S.L.A. Holdings LLC",
        grantee="John & Sarah Connor",
        amount_digits="1,250,000.00",
        amount_words="(One Million Two Hundred Fifty Thousand Dollars)",  # wrapped
        apn="992-001-XA",
        status="PRELIMINARY",
    )
    deed = validate(ex, COUNTIES)
    assert deed.county_canonical == "Santa Clara"
    assert str(deed.tax_rate) == "0.012"
    assert str(deed.amount_numeric) == "1250000.00"
    assert str(deed.amount_words_value) == "1250000"


def test_unit_orchestrate_returns_rejected_envelope_on_bad_dates():
    """
    Tests the whole pipeline envelope without LLM by forcing fallback extraction.
    (Still deterministic validators.)
    """
    res = orchestrate(OCR_TEXT, counties_path=COUNTIES, allow_fallback=True, verbose=False)
    assert res.accepted is False
    assert res.error_type == "DateOrderError"
    assert res.extracted is not None
    assert res.computed is not None


# ====================
# Integration tests

pytestmark_llm = pytest.mark.skipif(
    not ollama_is_running(),
    reason="Ollama not running on localhost:11434; skipping LLM integration tests",
)


@pytestmark_llm
def test_llm_extract_then_rejects_impossible_date_order():
    extracted = llm_extract(OCR_TEXT, model="llama3.1:8b")
    with pytest.raises(DateOrderError):
        validate(extracted, COUNTIES)


@pytestmark_llm
def test_llm_extract_then_rejects_money_mismatch_when_dates_fixed():
    fixed = OCR_TEXT.replace("Date Recorded: 2024-01-10", "Date Recorded: 2024-01-20")
    extracted = llm_extract(fixed, model="llama3.1:8b")
    with pytest.raises(MoneyDiscrepancyError):
        validate(extracted, COUNTIES)


@pytestmark_llm
def test_llm_pipeline_accepts_when_dates_and_amount_words_fixed():
    txt = OCR_TEXT.replace("Date Recorded: 2024-01-10", "Date Recorded: 2024-01-20")
    txt = txt.replace(
        "One Million Two Hundred Thousand Dollars",
        "One Million Two Hundred Fifty Thousand Dollars",
    )

    res = orchestrate(txt, counties_path=COUNTIES, allow_fallback=True, verbose=False)
    assert res.accepted is True
    assert res.deed is not None
    assert res.deed["county_canonical"] == "Santa Clara"
    assert str(res.deed["tax_rate"]) == "0.012"
