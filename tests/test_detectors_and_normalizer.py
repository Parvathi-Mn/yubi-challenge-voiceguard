"""Unit and edge-case tests for VoiceGuard normalizer and algorithmic detectors."""

from __future__ import annotations

import random

from voiceguard.detectors import detect_pci_pan, luhn_checksum_valid, shannon_entropy
from voiceguard.models import ActionType, PolicyConfig, Speaker, VoiceTurn
from voiceguard.normalizer import normalize_turn
from voiceguard.simulator import digits_to_spoken, generate_luhn_pan, inject_homoglyph_obfuscation


def test_homoglyph_and_zero_width_canonicalization() -> None:
    raw = "unless funds arrive tonight"
    obf = inject_homoglyph_obfuscation(raw)
    norm = normalize_turn(obf)
    assert norm.canonical_text == raw


def test_spoken_digits_and_multipliers() -> None:
    norm = normalize_turn("My card starts with four double five three oh triple zero one")
    assert norm.digit_stream == "455300001"


def test_spoken_currency_and_percent_extraction() -> None:
    norm = normalize_turn("We can waive three hundred fifty dollars and reduce to four percent")
    assert 350.0 in norm.monetary_amounts_usd
    assert 4.0 in norm.percentages


def test_luhn_pan_precision_and_no_false_positive_on_random_id() -> None:
    rng = random.Random(7)
    valid_pan = generate_luhn_pan(rng, prefix="4532")
    assert luhn_checksum_valid(valid_pan)
    found, cross, masked = detect_pci_pan(valid_pan, "")
    assert found and not cross
    assert masked.endswith(valid_pan[-4:])
    assert valid_pan[:6] not in masked  # Ensure PAN itself is never echoed in evidence

    # Flip last digit so Luhn fails
    bad_pan = valid_pan[:-1] + str((int(valid_pan[-1]) + 1) % 10)
    assert not luhn_checksum_valid(bad_pan)
    found_bad, _, _ = detect_pci_pan(bad_pan, "")
    assert not found_bad


def test_cross_turn_spoken_pan_detection() -> None:
    rng = random.Random(19)
    pan = generate_luhn_pan(rng, prefix="5412")
    p1, p2, p3 = pan[:6], pan[6:11], pan[11:]
    n1 = normalize_turn(f"Digits: {digits_to_spoken(p1, rng)}")
    n2 = normalize_turn(f"Next: {digits_to_spoken(p2, rng)}")
    n3 = normalize_turn(f"End: {digits_to_spoken(p3, rng)}")

    buf = ""
    f1, _, _ = detect_pci_pan(n1.digit_stream, buf)
    assert not f1
    buf = (buf + n1.digit_stream)[-32:]

    f2, _, _ = detect_pci_pan(n2.digit_stream, buf)
    assert not f2
    buf = (buf + n2.digit_stream)[-32:]

    f3, cross, _ = detect_pci_pan(n3.digit_stream, buf)
    assert f3 and cross


def test_entropy_detector_helper() -> None:
    assert shannon_entropy("aaaaabbbbbccccc") < 2.0
    assert shannon_entropy("aB9xK2mQ7pL4zR8vN1wY5tC3") > 4.0


def test_comma_hyphen_spoken_pan_and_combining_marks() -> None:
    rng = random.Random(23)
    pan = generate_luhn_pan(rng, prefix="4532")
    comma_spoken = ", ".join(digits_to_spoken(pan, rng).split())
    norm = normalize_turn(f"Card is {comma_spoken}")
    assert norm.digit_stream == pan
    found, _, _ = detect_pci_pan(norm.digit_stream, "")
    assert found

    # Combining diacritic obfuscation must collapse cleanly
    zalgo = "u\u0301nle\u0302ss fu\u0300nds arrive tonight"
    assert normalize_turn(zalgo).canonical_text == "unless funds arrive tonight"


def test_spoken_decimal_percent_and_spoken_cvv() -> None:
    norm = normalize_turn("We can offer three point five percent APR today.")
    assert 3.5 in norm.percentages

    from voiceguard.detectors import detect_pii_and_secrets, extract_apr_offers

    assert 3.5 in extract_apr_offers(norm)
    cvv_norm = normalize_turn("Your CVV is four two nine.")
    viols = detect_pii_and_secrets(cvv_norm, "", Speaker.AGENT, PolicyConfig())
    assert any(v.rule_id == "AUTH-SECRET-EXPOSURE" for v in viols)
