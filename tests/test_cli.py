# pylint: disable=import-error,redefined-outer-name,unused-import
"""
Integration Tests for Data Processing CLI Tool.

Adjusted to ensure 'src' package is importable when pytest runs and to avoid
pylint spurious warnings by disabling them at the top of the file.

Note: Click treats tokens that start with '-' as options. For inputs that
begin with '-' we invoke the command using the explicit --values option so
the list is not misinterpreted as command-line options.
"""

import os
import sys

# Make sure the repository root is on sys.path so "src" can be imported
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from click.testing import CliRunner

from src.cli import cli


# ==================== FIXTURES ====================

@pytest.fixture
def cli_runner():
    """
    Fixture providing a CliRunner instance for testing CLI commands.
    """
    return CliRunner()


# ==================== CLEAN GROUP TESTS ====================

def test_clean_remove_missing(cli_runner):
    """Test CLI command for removing missing values."""
    result = cli_runner.invoke(cli, ["clean", "remove-missing", "1,2,,3,None,4"])
    assert result.exit_code == 0
    assert "Values After Removing Missing Data" in result.output
    assert "1" in result.output
    assert "2" in result.output


@pytest.mark.parametrize(
    "input_values,expected_in_output",
    [
        ("1,2,3,4,5", ["1", "2", "3", "4", "5"]),
        ("a,b,,c", ["a", "b", "c"]),
        ("10,20,30", ["10", "20", "30"]),
    ],
)
def test_clean_remove_missing_parametrized(cli_runner, input_values, expected_in_output):
    """Test clean remove-missing command with various inputs."""
    result = cli_runner.invoke(cli, ["clean", "remove-missing", input_values])
    assert result.exit_code == 0
    for expected in expected_in_output:
        assert expected in result.output


def test_clean_fill_missing_default(cli_runner):
    """Test CLI command for filling missing values with default (0)."""
    result = cli_runner.invoke(cli, ["clean", "fill-missing", "1,2,,3"])
    assert result.exit_code == 0
    assert "Values After Filling" in result.output
    assert "0" in result.output or "0.0" in result.output


@pytest.mark.parametrize(
    "input_values,fill_value,expected_text",
    [
        ("1,2,,3", "-1", "Values After Filling with -1"),
        ("a,b,,c", "99", "Values After Filling with 99"),
        ("10,,20", "5", "Values After Filling with 5"),
    ],
)
def test_clean_fill_missing_parametrized(cli_runner, input_values, fill_value, expected_text):
    """Test clean fill-missing command with different fill values."""
    result = cli_runner.invoke(
        cli, ["clean", "fill-missing", input_values, "--fill-value", fill_value]
    )
    assert result.exit_code == 0
    assert expected_text in result.output


# ==================== NUMERIC GROUP TESTS ====================

def test_numeric_normalize_default(cli_runner):
    """Test CLI command for normalizing values with default range [0, 1]."""
    result = cli_runner.invoke(cli, ["numeric", "normalize", "1,2,3,4,5"])
    assert result.exit_code == 0
    assert "Values Normalized to [0.0, 1.0]" in result.output
    assert "0.0" in result.output or "0" in result.output
    assert "1.0" in result.output or "1" in result.output


@pytest.mark.parametrize(
    "input_values,min_val,max_val,expected_text",
    [
        ("1,2,3,4,5", "0", "1", "Values Normalized to [0.0, 1.0]"),
        ("1,2,3,4,5", "10", "20", "Values Normalized to [10.0, 20.0]"),
        ("0,10,20", "-1", "1", "Values Normalized to [-1.0, 1.0]"),
    ],
)
def test_numeric_normalize_parametrized(cli_runner, input_values, min_val, max_val, expected_text):
    """Test numeric normalize command with different ranges."""
    result = cli_runner.invoke(
        cli, ["numeric", "normalize", input_values, "--min", min_val, "--max", max_val]
    )
    assert result.exit_code == 0
    assert expected_text in result.output


def test_numeric_standardize(cli_runner):
    """Test CLI command for standardizing values using z-score."""
    result = cli_runner.invoke(cli, ["numeric", "standardize", "1,2,3,4,5"])
    assert result.exit_code == 0
    assert "Values Standardized (Z-score)" in result.output


@pytest.mark.parametrize(
    "input_values",
    [
        "1,2,3,4,5",
        "10,20,30,40,50",
        "-5,-3,0,3,5",
    ],
)
def test_numeric_standardize_parametrized(cli_runner, input_values):
    """Test numeric standardize command with various numeric inputs.

    Use --values when the input starts with '-' to avoid Click misparsing.
    """
    if input_values.startswith("-"):
        result = cli_runner.invoke(cli, ["numeric", "standardize", "--values", input_values])
    else:
        result = cli_runner.invoke(cli, ["numeric", "standardize", input_values])
    assert result.exit_code == 0
    assert "Values Standardized (Z-score)" in result.output


def test_numeric_clip_default(cli_runner):
    """Test CLI command for clipping values with default range [0, 1]."""
    result = cli_runner.invoke(cli, ["numeric", "clip", "1,5,10,15,20"])
    assert result.exit_code == 0
    assert "Values Clipped to [0.0, 1.0]" in result.output


@pytest.mark.parametrize(
    "input_values,min_val,max_val,expected_text",
    [
        ("1,5,10,15,20", "5", "15", "Values Clipped to [5.0, 15.0]"),
        ("-10,-5,0,5,10", "-2", "2", "Values Clipped to [-2.0, 2.0]"),
        ("1,2,3,4,5", "2", "4", "Values Clipped to [2.0, 4.0]"),
    ],
)
def test_numeric_clip_parametrized(cli_runner, input_values, min_val, max_val, expected_text):
    """Test numeric clip command with different clipping ranges.

    Use --values when the input starts with '-' to avoid Click misparsing.
    """
    if input_values.startswith("-"):
        result = cli_runner.invoke(
            cli,
            ["numeric", "clip", "--values", input_values, "--min", min_val, "--max", max_val],
        )
    else:
        result = cli_runner.invoke(
            cli, ["numeric", "clip", input_values, "--min", min_val, "--max", max_val]
        )
    assert result.exit_code == 0
    assert expected_text in result.output


def test_numeric_to_integers(cli_runner):
    """Test CLI command for converting strings to integers."""
    result = cli_runner.invoke(cli, ["numeric", "to-integers", "1,2,abc,4,xyz,5"])
    assert result.exit_code == 0
    assert "Successfully Converted Values to Integers" in result.output
    assert "1" in result.output
    assert "2" in result.output


@pytest.mark.parametrize(
    "input_values",
    [
        "1,2,abc,4,xyz,5",
        "10,20,invalid,30",
        "5,10,15,20",
    ],
)
def test_numeric_to_integers_parametrized(cli_runner, input_values):
    """Test numeric to-integers command with various inputs."""
    result = cli_runner.invoke(cli, ["numeric", "to-integers", input_values])
    assert result.exit_code == 0
    assert "Successfully Converted Values to Integers" in result.output


def test_numeric_logarithmic(cli_runner):
    """Test CLI command for logarithmic transformation."""
    result = cli_runner.invoke(cli, ["numeric", "logarithmic", "1,10,100,1000"])
    assert result.exit_code == 0
    assert "Values Transformed to Logarithmic Scale" in result.output


@pytest.mark.parametrize(
    "input_values",
    [
        "1,2.718,10,100",
        "1,10,100,1000",
        "0.5,1.5,2.5,3.5",
    ],
)
def test_numeric_logarithmic_parametrized(cli_runner, input_values):
    """Test numeric logarithmic command with various positive values."""
    result = cli_runner.invoke(cli, ["numeric", "logarithmic", input_values])
    assert result.exit_code == 0
    assert "Values Transformed to Logarithmic Scale" in result.output


# ==================== TEXT GROUP TESTS ====================

def test_text_tokenize(cli_runner):
    """Test CLI command for tokenizing text."""
    result = cli_runner.invoke(cli, ["text", "tokenize", "Hello, World! 123"])
    assert result.exit_code == 0
    assert "Tokenized Text" in result.output
    assert "hello world 123" in result.output


@pytest.mark.parametrize(
    "input_text,expected_output",
    [
        ("Hello, World! 123", "hello world 123"),
        ("Python@2024 is (awesome!)", "python2024 is awesome"),
    ],
)
def test_text_tokenize_parametrized(cli_runner, input_text, expected_output):
    """Test text tokenize command with various text inputs."""
    result = cli_runner.invoke(cli, ["text", "tokenize", input_text])
    assert result.exit_code == 0
    assert expected_output in result.output


def test_text_remove_punctuation(cli_runner):
    """Test CLI command for removing punctuation from text."""
    result = cli_runner.invoke(cli, ["text", "remove-punctuation", "Hello, World! 123"])
    assert result.exit_code == 0
    assert "Text After Removing Punctuation" in result.output
    assert "Hello World 123" in result.output


@pytest.mark.parametrize(
    "input_text,expected_output",
    [
        ("Hello, World! 123", "Hello World 123"),
        ("user@email.com (verified)", "useremailcom verified"),
    ],
)
def test_text_remove_punctuation_parametrized(cli_runner, input_text, expected_output):
    """Test text remove-punctuation command with various inputs."""
    result = cli_runner.invoke(cli, ["text", "remove-punctuation", input_text])
    assert result.exit_code == 0
    assert expected_output in result.output


def test_text_remove_stopwords_default(cli_runner):
    """Test CLI command for removing stopwords with default stopword list."""
    result = cli_runner.invoke(
        cli, ["text", "remove-stopwords", "the quick brown fox jumps over the lazy dog"]
    )
    assert result.exit_code == 0
    assert "Text After Removing Stop-words" in result.output
    assert "quick" in result.output
    assert "brown" in result.output


@pytest.mark.parametrize(
    "input_text,stopwords,expected_words",
    [
        ("the quick brown fox", "the", ["quick", "brown", "fox"]),
        ("this is a test", "is,a", ["this", "test"]),
    ],
)
def test_text_remove_stopwords_parametrized(cli_runner, input_text, stopwords, expected_words):
    """Test text remove-stopwords command with custom stopword lists."""
    result = cli_runner.invoke(
        cli, ["text", "remove-stopwords", input_text, "--stopwords", stopwords]
    )
    assert result.exit_code == 0
    for word in expected_words:
        assert word in result.output


# ==================== STRUCT GROUP TESTS ====================

def test_struct_shuffle_with_seed(cli_runner):
    """Test CLI command for shuffling list with seed for reproducibility."""
    result1 = cli_runner.invoke(cli, ["struct", "shuffle", "1,2,3,4,5", "--seed", "42"])
    result2 = cli_runner.invoke(cli, ["struct", "shuffle", "1,2,3,4,5", "--seed", "42"])
    assert result1.exit_code == 0
    assert result2.exit_code == 0
    assert "(seed=42)" in result1.output
    assert result1.output == result2.output


def test_struct_shuffle_without_seed(cli_runner):
    """Test CLI command for shuffling list without seed."""
    result = cli_runner.invoke(cli, ["struct", "shuffle", "1,2,3,4,5"])
    assert result.exit_code == 0
    assert "Shuffled Values" in result.output
    assert "(random)" in result.output


@pytest.mark.parametrize(
    "input_values,seed",
    [
        ("1,2,3,4,5", "42"),
        ("a,b,c,d,e", "100"),
        ("10,20,30", "1"),
    ],
)
def test_struct_shuffle_parametrized(cli_runner, input_values, seed):
    """Test struct shuffle command with various inputs and seeds."""
    result = cli_runner.invoke(cli, ["struct", "shuffle", input_values, "--seed", seed])
    assert result.exit_code == 0
    assert f"(seed={seed})" in result.output


def test_struct_flatten(cli_runner):
    """Test CLI command for flattening nested lists."""
    result = cli_runner.invoke(cli, ["struct", "flatten", "[[1,2],[3,4],[5,6]]"])
    assert result.exit_code == 0
    assert "Flattened List" in result.output
    assert "1" in result.output
    assert "6" in result.output


@pytest.mark.parametrize(
    "input_nested,expected_values",
    [
        ("[[1,2],[3,4]]", ["1", "2", "3", "4"]),
        ('[["a","b"],["c","d"]]', ["a", "b", "c", "d"]),
    ],
)
def test_struct_flatten_parametrized(cli_runner, input_nested, expected_values):
    """Test struct flatten command with various nested structures."""
    result = cli_runner.invoke(cli, ["struct", "flatten", input_nested])
    assert result.exit_code == 0
    assert "Flattened List" in result.output
    for value in expected_values:
        assert value in result.output


def test_struct_flatten_invalid_json(cli_runner):
    """Test struct flatten command with invalid JSON input."""
    result = cli_runner.invoke(cli, ["struct", "flatten", "not-valid-json"])
    # Click command prints an error line; ensure it is present
    assert result.exit_code == 0
    assert "valid JSON" in result.output or "Error" in result.output


def test_struct_unique(cli_runner):
    """Test CLI command for getting unique values from list."""
    result = cli_runner.invoke(cli, ["struct", "unique", "1,2,2,3,3,3,4"])
    assert result.exit_code == 0
    assert "Unique Values" in result.output
    assert "1" in result.output
    assert "4" in result.output


@pytest.mark.parametrize(
    "input_values,expected_unique",
    [
        ("1,2,2,3,3,3,4", ["1", "2", "3", "4"]),
        ("apple,banana,apple,cherry", ["apple", "banana", "cherry"]),
        ("5,5,5,5", ["5"]),
    ],
)
def test_struct_unique_parametrized(cli_runner, input_values, expected_unique):
    """Test struct unique command with various inputs."""
    result = cli_runner.invoke(cli, ["struct", "unique", input_values])
    assert result.exit_code == 0
    assert "Unique Values" in result.output
    for value in expected_unique:
        assert value in result.output


# ==================== HELP AND GROUP TESTS ====================

def test_cli_help(cli_runner):
    """Test CLI main help command."""
    result = cli_runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Data Processing CLI Tool" in result.output
    assert "clean" in result.output
    assert "numeric" in result.output
    assert "text" in result.output
    assert "struct" in result.output


def test_clean_group_help(cli_runner):
    """Test clean group help command."""
    result = cli_runner.invoke(cli, ["clean", "--help"])
    assert result.exit_code == 0
    assert "Data Cleaning Operations" in result.output
    assert "remove-missing" in result.output
    assert "fill-missing" in result.output


def test_numeric_group_help(cli_runner):
    """Test numeric group help command."""
    result = cli_runner.invoke(cli, ["numeric", "--help"])
    assert result.exit_code == 0
    assert "Numerical Data Operations" in result.output
    assert "normalize" in result.output
    assert "standardize" in result.output


def test_text_group_help(cli_runner):
    """Test text group help command."""
    result = cli_runner.invoke(cli, ["text", "--help"])
    assert result.exit_code == 0
    assert "Text Processing Operations" in result.output
    assert "tokenize" in result.output


def test_struct_group_help(cli_runner):
    """Test struct group help command."""
    result = cli_runner.invoke(cli, ["struct", "--help"])
    assert result.exit_code == 0
    assert "Data Structure Operations" in result.output
    assert "shuffle" in result.output
    assert "flatten" in result.output
