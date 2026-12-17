"""Number parsing for the numeric-reconciliation guard: English and Vietnamese separators.

The GMD run of 2026-11-07 wrote decimals with a comma ("82,6%") and the old parser read
them as 826%, so every lens failed review and shipped as low confidence.
"""

import pytest

from fin_agent.guards.validators import numbers_in, parse_number, reconcile


@pytest.mark.parametrize("raw, value, decimals", [
    ("82,6", 82.6, 1),          # Vietnamese decimal comma
    ("0,75", 0.75, 2),
    ("39,0", 39.0, 1),
    ("-2,9", -2.9, 1),
    ("17.7", 17.7, 1),          # English decimal point
    ("10.22", 10.22, 2),
    ("70,112.8", 70112.8, 1),   # English thousands and decimal
    ("1.192.344,1", 1192344.1, 1),  # Vietnamese thousands and decimal
    ("1.192.344", 1192344.0, 0),    # Vietnamese thousands only
    ("18,300", 18300.0, 0),     # English thousands only
    ("1,234,567", 1234567.0, 0),
])
def test_parse_number(raw, value, decimals):
    assert parse_number(raw) == (pytest.approx(value), decimals)


def test_numbers_in_reads_vietnamese_decimals():
    text = "Biên hoạt động đạt 82,6% và current ratio 0,75x, doanh thu 70.112,8 tỷ."
    assert [(v, k) for v, k, _ in numbers_in(text)] == [(82.6, "pct"), (0.75, "x"), (70112.8, "amount")]


def test_numbers_in_ignores_trailing_punctuation_and_years():
    assert numbers_in("ROE về 12,2% năm 2025, trên mức 2024.") == [(12.2, "pct", 0.05)]


GMD = {
    "G.operating_margin:2023": {"name": "operating_margin", "period": "2023", "value": 0.826, "unit": "ratio"},
    "G.sga_to_revenue:2024": {"name": "sga_to_revenue", "period": "2024", "value": 0.170, "unit": "ratio"},
    "G.sga_to_revenue:2025": {"name": "sga_to_revenue", "period": "2025", "value": 0.183, "unit": "ratio"},
    "G.current_ratio:2021": {"name": "current_ratio", "period": "2021", "value": 0.75, "unit": "x"},
}


def test_vietnamese_claim_reconciles_with_its_metrics():
    text = "SG&A/doanh thu tăng lên 18,3% năm 2025 từ 17,0% năm 2024."
    assert reconcile(text, ["G.sga_to_revenue:2024", "G.sga_to_revenue:2025"], GMD) == []


def test_vietnamese_claim_still_fails_on_a_wrong_number():
    text = "Biên hoạt động đạt 85,1% năm 2023."
    issues = reconcile(text, ["G.operating_margin:2023"], GMD)
    assert len(issues) == 1 and "85.1%" in issues[0]


def test_ratio_with_x_suffix_and_comma():
    assert reconcile("Current ratio 0,75x năm 2021.", ["G.current_ratio:2021"], GMD) == []
