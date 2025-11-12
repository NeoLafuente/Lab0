# pylint: disable=import-error,redefined-outer-name,unused-import
"""
Unit Tests for Data Processing and Numerical Operations Module.

Adjusted to ensure 'src' package is importable when pytest runs by adding
the repository root to sys.path.
"""

import os
import sys

# Make sure the repository root is on sys.path so "src" can be imported
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from src.preprocessing import (
    clip_values,
    convert_to_integers,
    fill_missing_values,
    flatten_list,
    logarithmic_scale,
    normalize_minmax,
    remove_duplicates,
    remove_missing_values,
    remove_stopwords,
    select_alphanumeric_and_spaces,
    shuffle_list,
    standardize_zscore,
    tokenize_alphanumeric,
)


# ==================== FIXTURES ====================

@pytest.fixture
def sample_numeric_list():
    """Fixture providing a sample list of numeric values for testing."""
    return [1, 2, 3, 4, 5]


@pytest.fixture
def sample_mixed_list():
    """Fixture providing a sample list with mixed types and missing values."""
    return [1, None, 2, "", 3, float("nan"), 4]


@pytest.fixture
def sample_text():
    """Fixture providing sample text for text processing tests."""
    return "Hello, World! 123"


@pytest.fixture
def sample_nested_list():
    """Fixture providing a nested list structure for flattening tests."""
    return [[1, 2], [3, 4], [5, 6]]


@pytest.fixture
def common_stopwords():
    """Fixture providing a set of common English stop-words."""
    return {"the", "a", "an", "is", "are", "and", "or", "but"}


# ==================== MISSING VALUE OPERATIONS TESTS ====================

def test_remove_missing_values_basic(sample_mixed_list):
    """Test removing missing values from a list with None, '', and NaN."""
    result = remove_missing_values(sample_mixed_list)
    expected = np.array([1, 2, 3, 4], dtype=object)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "input_data,expected",
    [
        ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
        ([1, None, 3], [1, 3]),
        (["a", None, "b", "", "c"], ["a", "b", "c"]),
        ([None, "", float("nan")], []),
        ([], []),
    ],
)
def test_remove_missing_values_parametrized(input_data, expected):
    """Test remove_missing_values with various input scenarios."""
    result = remove_missing_values(input_data)
    expected_array = np.array(expected, dtype=object) if expected else np.array([], dtype=object)
    np.testing.assert_array_equal(result, expected_array)


def test_fill_missing_values_default(sample_mixed_list):
    """Test filling missing values with default value (0)."""
    result = fill_missing_values(sample_mixed_list)
    assert 0 in result
    assert None not in result


@pytest.mark.parametrize(
    "input_data,fill_value,expected_count",
    [
        ([1, None, 2, "", 3], -1, 2),  # 2 missing values filled with -1
        ([1, 2, 3], 99, 0),  # No missing values
        ([None, None, None], 5, 3),  # All missing
        (["a", None, "b", ""], "MISSING", 2),  # String fill value
    ],
)
def test_fill_missing_values_parametrized(input_data, fill_value, expected_count):
    """Test fill_missing_values with different fill values."""
    result = fill_missing_values(input_data, fill_value)
    filled_count = np.sum(result == fill_value)
    assert filled_count == expected_count


# ==================== DEDUPLICATION TESTS ====================

@pytest.mark.parametrize(
    "input_data,expected",
    [
        ([1, 2, 2, 3, 3, 3, 4], [1, 2, 3, 4]),
        (["apple", "banana", "apple", "cherry"], ["apple", "banana", "cherry"]),
        ([1, 1, 1, 1], [1]),
        ([1, 2, 3, 4], [1, 2, 3, 4]),
        ([], []),
    ],
)
def test_remove_duplicates_parametrized(input_data, expected):
    """Test remove_duplicates preserving order of first appearance."""
    result = remove_duplicates(input_data)
    np.testing.assert_array_equal(result, np.array(expected))


def test_remove_duplicates_preserves_order():
    """Test that remove_duplicates preserves the order of first appearance."""
    data = [3, 1, 2, 1, 3, 2]
    result = remove_duplicates(data)
    expected = np.array([3, 1, 2])
    np.testing.assert_array_equal(result, expected)


# ==================== NUMERICAL TRANSFORMATIONS TESTS ====================

def test_normalize_minmax_default(sample_numeric_list):
    """Test min-max normalization with default range [0, 1]."""
    result = normalize_minmax(sample_numeric_list)
    assert result[0] == 0.0
    assert result[-1] == 1.0
    assert np.all((result >= 0) & (result <= 1))


@pytest.mark.parametrize(
    "input_data,new_min,new_max,expected",
    [
        ([1, 2, 3, 4, 5], 0.0, 1.0, [0.0, 0.25, 0.5, 0.75, 1.0]),
        ([1, 2, 3, 4, 5], 10.0, 20.0, [10.0, 12.5, 15.0, 17.5, 20.0]),
        ([0, 10, 20], -1.0, 1.0, [-1.0, 0.0, 1.0]),
        ([5, 5, 5], 0.0, 1.0, [0.0, 0.0, 0.0]),  # All same values
    ],
)
def test_normalize_minmax_parametrized(input_data, new_min, new_max, expected):
    """Test normalize_minmax with different ranges."""
    result = normalize_minmax(input_data, new_min, new_max)
    np.testing.assert_array_almost_equal(result, expected, decimal=5)


def test_normalize_minmax_empty_list():
    """Test normalize_minmax with empty list."""
    result = normalize_minmax([])
    assert len(result) == 0


def test_standardize_zscore_basic(sample_numeric_list):
    """Test z-score standardization produces mean≈0 and std≈1."""
    result = standardize_zscore(sample_numeric_list)
    assert abs(result.mean()) < 1e-10  # Mean should be very close to 0
    assert abs(result.std(ddof=1) - 1.0) < 1e-10  # Std should be close to 1


@pytest.mark.parametrize(
    "input_data",
    [
        [1, 2, 3, 4, 5],
        [10, 20, 30, 40, 50],
        [-5, -3, 0, 3, 5],
        [100, 200, 300],
    ],
)
def test_standardize_zscore_parametrized(input_data):
    """Test standardize_zscore with various numeric inputs."""
    result = standardize_zscore(input_data)
    if len(input_data) >= 2:
        assert abs(result.mean()) < 1e-10
        assert abs(result.std(ddof=1) - 1.0) < 1e-10


def test_standardize_zscore_single_value():
    """Test standardize_zscore with single value returns zero."""
    result = standardize_zscore([5])
    np.testing.assert_array_equal(result, np.array([0.0]))


def test_standardize_zscore_identical_values():
    """Test standardize_zscore with all identical values returns zeros."""
    result = standardize_zscore([5, 5, 5, 5])
    np.testing.assert_array_equal(result, np.zeros(4))


@pytest.mark.parametrize(
    "input_data,min_val,max_val,expected",
    [
        ([1, 5, 10, 15, 20], 5, 15, [5, 5, 10, 15, 15]),
        ([-10, -5, 0, 5, 10], -2, 2, [-2, -2, 0, 2, 2]),
        ([1, 2, 3, 4, 5], 0, 10, [1, 2, 3, 4, 5]),  # No clipping needed
        ([1, 2, 3], 2, 2, [2, 2, 2]),  # All clipped to same value
    ],
)
def test_clip_values_parametrized(input_data, min_val, max_val, expected):
    """Test clip_values with different ranges and thresholds."""
    result = clip_values(input_data, min_val, max_val)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "input_data,expected",
    [
        (["1", "2", "abc", "4", "xyz", "5"], [1, 2, 4, 5]),
        (["10", "20", "30"], [10, 20, 30]),
        (["-5", "0", "5"], [-5, 0, 5]),
        (["abc", "xyz"], []),  # No valid integers
        ([], []),  # Empty list
    ],
)
def test_convert_to_integers_parametrized(input_data, expected):
    """Test convert_to_integers excluding non-numerical values."""
    result = convert_to_integers(input_data)
    np.testing.assert_array_equal(result, expected)


def test_convert_to_integers_mixed():
    """Test convert_to_integers with mixed valid and invalid strings."""
    data = ["1", "2", "abc", "4", "xyz", "5"]
    result = convert_to_integers(data)
    expected = np.array([1, 2, 4, 5], dtype=int)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "input_data,expected_length",
    [
        ([1, 2.718, 10, -5, 0], 3),  # Only 1, 2.718, 10 are positive
        ([1, 10, 100, 1000], 4),  # All positive
        ([0, -1, -5], 0),  # No positive values
        ([0.5, 1.5, 2.5], 3),  # All positive floats
    ],
)
def test_logarithmic_scale_parametrized(input_data, expected_length):
    """Test logarithmic_scale filters out non-positive values."""
    result = logarithmic_scale(input_data)
    assert len(result) == expected_length


def test_logarithmic_scale_values():
    """Test logarithmic_scale produces correct log values."""
    data = [1, 10, 100]
    result = logarithmic_scale(data)
    expected = np.array([0.0, np.log(10), np.log(100)])
    np.testing.assert_array_almost_equal(result, expected, decimal=5)


# ==================== TEXT PROCESSING TESTS ====================

def test_tokenize_alphanumeric_basic(sample_text):
    """Test tokenize_alphanumeric converts to lowercase and removes punctuation."""
    result = tokenize_alphanumeric(sample_text)
    assert result == "hello world 123"


@pytest.mark.parametrize(
    "input_text,expected",
    [
        ("Hello, World! 123", "hello world 123"),
        ("Python@2024 is (awesome!)", "python2024 is awesome"),
        ("abc123XYZ", "abc123xyz"),
        ("   multiple   spaces   ", "multiple spaces"),
        ("!@#$%", ""),
    ],
)
def test_tokenize_alphanumeric_parametrized(input_text, expected):
    """Test tokenize_alphanumeric with various input texts."""
    result = tokenize_alphanumeric(input_text)
    assert result == expected


def test_select_alphanumeric_and_spaces_basic(sample_text):
    """Test select_alphanumeric_and_spaces preserves case."""
    result = select_alphanumeric_and_spaces(sample_text)
    assert result == "Hello World 123"
    assert "H" in result  # Uppercase preserved


@pytest.mark.parametrize(
    "input_text,expected",
    [
        ("Hello, World! 123", "Hello World 123"),
        ("user@email.com (verified)", "useremailcom verified"),
        ("abc123XYZ", "abc123XYZ"),
        ("!@#$%", ""),
    ],
)
def test_select_alphanumeric_and_spaces_parametrized(input_text, expected):
    """Test select_alphanumeric_and_spaces with various punctuation."""
    result = select_alphanumeric_and_spaces(input_text)
    assert result == expected


def test_remove_stopwords_basic(common_stopwords):
    """Test remove_stopwords filters out common stop-words."""
    text = "the quick brown fox jumps over the lazy dog"
    result = remove_stopwords(text, common_stopwords)
    assert "the" not in result.split()
    assert "quick" in result.split()


@pytest.mark.parametrize(
    "input_text,stopwords,expected",
    [
        ("the quick brown fox", {"the"}, "quick brown fox"),
        ("this is a test", {"is", "a"}, "this test"),
        ("hello world", {"xyz"}, "hello world"),  # No stopwords matched
        ("the the the", {"the"}, ""),  # All words are stopwords
    ],
)
def test_remove_stopwords_parametrized(input_text, stopwords, expected):
    """Test remove_stopwords with different stopword sets."""
    result = remove_stopwords(input_text, stopwords)
    assert result == expected


# ==================== LIST OPERATIONS TESTS ====================

def test_flatten_list_basic(sample_nested_list):
    """Test flatten_list converts nested list to 1D array."""
    result = flatten_list(sample_nested_list)
    expected = np.array([1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "input_data,expected",
    [
        ([[1, 2], [3, 4], [5, 6]], [1, 2, 3, 4, 5, 6]),
        ([["a", "b"], ["c", "d"]], ["a", "b", "c", "d"]),
        ([[1], [2], [3]], [1, 2, 3]),
        ([[1, 2, 3]], [1, 2, 3]),  # Single nested list
    ],
)
def test_flatten_list_parametrized(input_data, expected):
    """Test flatten_list with various nested structures."""
    result = flatten_list(input_data)
    np.testing.assert_array_equal(result, expected)


def test_shuffle_list_with_seed(sample_numeric_list):
    """Test shuffle_list with seed produces reproducible results."""
    result1 = shuffle_list(sample_numeric_list, seed=42)
    result2 = shuffle_list(sample_numeric_list, seed=42)
    np.testing.assert_array_equal(result1, result2)


def test_shuffle_list_different_seeds(sample_numeric_list):
    """Test shuffle_list with different seeds produces different results."""
    result1 = shuffle_list(sample_numeric_list, seed=42)
    result2 = shuffle_list(sample_numeric_list, seed=100)
    assert not np.array_equal(result1, result2)


@pytest.mark.parametrize(
    "input_data,seed",
    [
        ([1, 2, 3, 4, 5], 42),
        (["a", "b", "c", "d"], 100),
        ([10, 20, 30], 1),
    ],
)
def test_shuffle_list_parametrized(input_data, seed):
    """Test shuffle_list maintains all original elements."""
    result = shuffle_list(input_data, seed=seed)
    assert sorted(result.tolist()) == sorted(input_data)
    assert len(result) == len(input_data)


def test_shuffle_list_no_seed():
    """Test shuffle_list without seed produces valid shuffle."""
    data = [1, 2, 3, 4, 5]
    result = shuffle_list(data, seed=None)
    assert sorted(result.tolist()) == sorted(data)
    assert len(result) == len(data)
