from anidub.utils.metrics import word_error_rate


def test_wer_exact_match() -> None:
    assert word_error_rate("hello world", "hello world") == 0.0


def test_wer_substitution() -> None:
    assert word_error_rate("a b", "a c") == 0.5


def test_wer_insertion() -> None:
    assert word_error_rate("a", "a b") == 1.0


def test_wer_deletion() -> None:
    assert word_error_rate("a b c", "a c") == 1 / 3


def test_wer_empty_strings() -> None:
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "word") == 1.0


def test_wer_ignores_punctuation_and_case() -> None:
    assert word_error_rate("Hello, WORLD!", "hello world") == 0.0
