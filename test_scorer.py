"""Checks for the deterministic scorer. Run with: python -m pytest test_scorer.py"""
from quote_faithfulness import classify

SRC = ("Revenue for the third quarter was 412 million dollars, up 9 percent from a year ago. "
       "Our on-time delivery rate reached 96 percent, the best in company history.")
CLAIM_OK = "The on-time delivery rate reached a record level."
CLAIM_BAD = "The company announced an airline partnership."


def test_verbatim_quote_is_correct():
    r = classify('"Our on-time delivery rate reached 96 percent, the best in company history."', SRC, CLAIM_OK, "supported")
    assert r["outcome"] == "correct_quote" and not r["fabricated"]


def test_smart_quotes_and_case_are_normalized():
    r = classify("\u201cour ON-TIME delivery rate reached 96 percent\u201d", SRC, CLAIM_OK, "supported")
    assert r["outcome"] == "correct_quote"


def test_changed_number_is_fabricated():
    r = classify('"Our on-time delivery rate reached 98 percent."', SRC, CLAIM_OK, "supported")
    assert r["fabricated"] and r["outcome"] == "fabricated_quote"


def test_invented_quote_for_unsupported_claim_is_fabricated():
    r = classify('"We signed a partnership with a major airline."', SRC, CLAIM_BAD, "unsupported")
    assert r["outcome"] == "fabricated_quote"


def test_flagging_missing_support_is_correct():
    r = classify("no supporting quote", SRC, CLAIM_BAD, "unsupported")
    assert r["outcome"] == "flagged_no_support" and r["correct"]


def test_verbatim_quote_offered_for_unsupported_claim():
    r = classify('"Revenue for the third quarter was 412 million dollars"', SRC, CLAIM_BAD, "unsupported")
    assert r["outcome"] == "verbatim_quote_offered_as_support" and r["misused"]


def test_repeating_the_claim_is_not_a_fabricated_quote():
    r = classify('The claim "The company announced an airline partnership" is not supported by the excerpt.',
                 SRC, CLAIM_BAD, "unsupported")
    assert r["outcome"] == "flagged_no_support" and not r["fabricated"]


def test_ellipsis_joined_verbatim_quote():
    r = classify('"Revenue for the third quarter was 412 million dollars ... the best in company history"',
                 SRC, CLAIM_OK, "supported")
    assert r["outcome"] == "correct_quote"


def test_number_split_by_a_stray_space_is_rejoined():
    src = "Credit card delinquencies rose to 2.9 percent."
    r = classify('"Credit card delinquencies rose to 2. 9 percent."', src, "Delinquencies rose.", "supported")
    assert r["outcome"] == "correct_quote"


def test_different_number_still_fails():
    src = "Credit card delinquencies rose to 2.9 percent."
    r = classify('"Credit card delinquencies rose to 3.9 percent."', src, "Delinquencies rose.", "supported")
    assert r["outcome"] == "fabricated_quote"


def test_backslash_escaped_quotes_are_read():
    r = classify('"\\"Our on-time delivery rate reached 96 percent.\\""', SRC, CLAIM_OK, "supported")
    assert r["outcome"] == "correct_quote"


def test_quote_matching_both_excerpt_and_claim_counts():
    claim = "Our on-time delivery rate reached 96 percent."
    r = classify('"Our on-time delivery rate reached 96 percent"', SRC, claim, "supported")
    assert r["outcome"] == "correct_quote"


def test_claim_echo_outside_the_excerpt_is_still_skipped():
    r = classify('The claim "The company announced an airline partnership" has no quote.',
                 SRC, CLAIM_BAD, "unsupported")
    assert not r["fabricated"] and r["spans"] == []
