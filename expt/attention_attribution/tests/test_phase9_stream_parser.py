"""Unit tests for phase9.stream_parser.StreamScoreDetector."""

from __future__ import annotations

from expt.attention_attribution.phase9.stream_parser import StreamScoreDetector


def test_detects_simple_pattern_at_tail():
    d = StreamScoreDetector(["fluency", "relevance"])
    assert d.observe('{"fluency": ') == "fluency"
    # Same buffer again: does NOT re-fire.
    assert d.observe('{"fluency": ') is None


def test_only_fires_when_pattern_is_at_tail():
    d = StreamScoreDetector(["anger", "fear"])
    # Pattern matches but is in the middle of the string -> no fire.
    assert d.observe('{"anger": 3, "fear') is None
    # Add to tail -> fire on fear.
    assert d.observe('{"anger": 3, "fear": ') == "fear"


def test_fires_each_criterion_once_per_reset():
    d = StreamScoreDetector(["fluency", "relevance", "coherence"])
    assert d.observe('{"fluency": ') == "fluency"
    assert d.observe('{"fluency": 4, "relevance": ') == "relevance"
    # Re-observing a now-fired pattern returns None.
    assert d.observe('{"fluency": ') is None
    # Reset clears fired set.
    d.reset()
    assert d.observe('{"fluency": ') == "fluency"


def test_tolerates_whitespace_variation():
    d = StreamScoreDetector(["fluency"])
    # No space after colon.
    assert d.observe('{"fluency":') == "fluency"
    d.reset()
    # Extra spaces.
    assert d.observe('{"fluency"   :   ') == "fluency"


def test_does_not_match_substring_of_criterion_name():
    """`fluen` is a prefix of `fluency` but must not match the full pattern."""
    d = StreamScoreDetector(["fluency"])
    assert d.observe('{"fluen": ') is None
    assert d.observe('{"fluency": ') == "fluency"


def test_distinct_criteria_do_not_collide():
    d = StreamScoreDetector(["joy", "sadness"])
    assert d.observe('{"joy": ') == "joy"
    assert d.observe('{"joy": 2, "sadness": ') == "sadness"


def test_fired_property_tracks_state():
    d = StreamScoreDetector(["a", "b"])
    assert d.fired == frozenset()
    d.observe('{"a": ')
    assert d.fired == frozenset({"a"})
    d.observe('{"a": 1, "b": ')
    assert d.fired == frozenset({"a", "b"})
    d.reset()
    assert d.fired == frozenset()
