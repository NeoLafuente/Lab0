"""
Data Processing CLI Tool

A comprehensive command-line interface for data cleaning, transformation,
and processing operations. This module provides an interactive CLI with four
main command groups: Clean, Numeric, Text, and Struct.

Usage:
    python cli.py --help
    python cli.py clean remove-missing "1,2,,3"
    python cli.py numeric normalize "1,2,3,4,5"
"""

import json
from typing import Any, List, Union

import click
import numpy as np

from .preprocessing import (
    clip_values,
    convert_to_integers,
    flatten_list,
    logarithmic_scale,
    normalize_minmax,
    remove_duplicates,
    remove_missing_values,
    remove_stopwords,
    fill_missing_values,
    select_alphanumeric_and_spaces,
    shuffle_list,
    standardize_zscore,
    tokenize_alphanumeric,
)


def parse_list_input(input_str: str) -> List[Union[int, float, str]]:
    """
    Parse comma-separated string input into a list.

    Attempts to convert numeric values to float/int when possible.

    Parameters
    ----------
    input_str : str
        Comma-separated string of values

    Returns
    -------
    List[Union[int, float, str]]
        Parsed list of values with automatic type conversion
    """
    values = [v.strip() for v in input_str.split(',')]
    result = []
    for v in values:
        try:
            if '.' in v:
                result.append(float(v))
            else:
                result.append(int(v))
        except ValueError:
            result.append(v)
    return result


def format_output(result: Any, title: str = "Result") -> None:
    """
    Format and display the result nicely.

    Parameters
    ----------
    result : Any
        The result to display
    title : str
        Title for the output
    """
    click.echo(f"\n{title}:")
    click.echo("-" * 50)
    if isinstance(result, np.ndarray):
        click.echo(f"{result.tolist()}")
    else:
        click.echo(f"{result}")
    click.echo("-" * 50 + "\n")


@click.group()
def cli() -> None:
    """
    Data Processing CLI Tool.

    A comprehensive command-line interface for data cleaning, transformation,
    and processing operations. Organize your data operations into four main
    categories: Clean, Numeric, Text, and Struct.

    Use 'cli --help' to see all available command groups.
    """


# ==================== CLEAN GROUP ====================

@cli.group()
def clean() -> None:
    """
    Data Cleaning Operations.

    This group contains functions for handling missing values and duplicates
    in datasets. Useful for data preprocessing and preparing datasets for
    analysis.
    """


@clean.command()
@click.argument('values', type=str)
def remove_missing(values: str) -> None:
    """
    Remove missing values from a list.

    Removes all missing values including None, empty strings, and NaN values
    from the input list while preserving the order of remaining values.

    ARGUMENT:
        VALUES: Comma-separated list of values (e.g., "1,2,,None,4")

    EXAMPLE:
        cli clean remove-missing "1,2,,3,None,4"
    """
    try:
        data = parse_list_input(values)
        result = remove_missing_values(data)
        format_output(result.tolist(), "Values After Removing Missing Data")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@clean.command()
@click.argument('values', type=str)
@click.option('--fill-value', '-f', default=0, type=float,
              help='Value to fill missing entries with (default: 0)')
def fill_missing(values: str, fill_value: float) -> None:
    """
    Fill missing values in a list with a specified value.

    Replaces all missing values (None, empty strings, and NaN) with the
    specified fill value while keeping other values intact.

    ARGUMENT:
        VALUES: Comma-separated list of values (e.g., "1,2,,None,4")

    OPTIONS:
        --fill-value, -f: Value to use for filling (default: 0)

    EXAMPLE:
        cli clean fill-missing "1,2,,3,None,4" --fill-value 99
        cli clean fill-missing "1,2,,3,None,4" -f -1
    """
    try:
        data = parse_list_input(values)
        result = fill_missing_values(data, fill_value)
        format_output(result.tolist(), f"Values After Filling with {fill_value}")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


# ==================== NUMERIC GROUP ====================

@cli.group()
def numeric() -> None:
    """
    Numerical Data Operations.

    This group contains functions for transforming and processing numerical
    values. Includes normalization, standardization, clipping, and logarithmic
    transformations.
    """


@numeric.command()
@click.argument('values', type=str)
@click.option('--min', 'new_min', default=0.0, type=float,
              help='Minimum value of new range (default: 0.0)')
@click.option('--max', 'new_max', default=1.0, type=float,
              help='Maximum value of new range (default: 1.0)')
def normalize(values: str, new_min: float, new_max: float) -> None:
    """
    Normalize numerical values using min-max method.

    Scales values to a specified range [new_min, new_max] using the formula:
    (x - min) / (max - min) * (new_max - new_min) + new_min

    ARGUMENT:
        VALUES: Comma-separated list of numerical values

    OPTIONS:
        --min: Minimum value of the new range (default: 0.0)
        --max: Maximum value of the new range (default: 1.0)

    EXAMPLE:
        cli numeric normalize "1,2,3,4,5"
        cli numeric normalize "1,2,3,4,5" --min 10 --max 20
        cli numeric normalize "10,20,30,40,50" --min -1 --max 1
    """
    try:
        data = parse_list_input(values)
        result = normalize_minmax(data, new_min, new_max)
        format_output(result.tolist(),
                      f"Values Normalized to [{new_min}, {new_max}]")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command()
@click.argument('values', type=str)
def standardize(values: str) -> None:
    """
    Standardize numerical values using z-score method.

    Transforms values to have mean 0 and standard deviation 1.
    Formula: z = (x - mean) / std

    ARGUMENT:
        VALUES: Comma-separated list of numerical values

    EXAMPLE:
        cli numeric standardize "1,2,3,4,5"
        cli numeric standardize "10,20,30,40,50"
    """
    try:
        data = parse_list_input(values)
        result = standardize_zscore(data)
        format_output(result.tolist(),
                      "Values Standardized (Z-score)")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command()
@click.argument('values', type=str)
@click.option('--min', 'min_val', default=0, type=float,
              help='Minimum clipping value (default: 0)')
@click.option('--max', 'max_val', default=1, type=float,
              help='Maximum clipping value (default: 1)')
def clip(values: str, min_val: float, max_val: float) -> None:
    """
    Clip numerical values to a specified range.

    Constrains all values to fall within [min_val, max_val].
    Values below min_val become min_val, values above max_val become max_val.

    ARGUMENT:
        VALUES: Comma-separated list of numerical values

    OPTIONS:
        --min: Minimum clipping threshold (default: 0)
        --max: Maximum clipping threshold (default: 1)

    EXAMPLE:
        cli numeric clip "1,5,10,15,20" --min 5 --max 15
        cli numeric clip "-10,-5,0,5,10" --min -2 --max 2
    """
    try:
        data = parse_list_input(values)
        result = clip_values(data, min_val, max_val)
        format_output(result.tolist(),
                      f"Values Clipped to [{min_val}, {max_val}]")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command(name='to-integers')
@click.argument('values', type=str)
def convert_integers(values: str) -> None:
    """
    Convert string values to integers, excluding non-numerical values.

    Attempts to convert each value to an integer. Non-numerical values are
    silently excluded from the output.

    ARGUMENT:
        VALUES: Comma-separated list of string values

    EXAMPLE:
        cli numeric to-integers "1,2,abc,4,xyz,5"
        cli numeric to-integers "10,20,invalid,30"
    """
    try:
        data = parse_list_input(values)
        result = convert_to_integers([str(v) for v in data])
        format_output(result.tolist(),
                      "Successfully Converted Values to Integers")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command(name='logarithmic')
@click.argument('values', type=str)
def log_scale(values: str) -> None:
    """
    Transform numerical values to logarithmic scale.

    Applies natural logarithm (base e) transformation. Only positive values
    are included in the output; zero and negative values are excluded.

    ARGUMENT:
        VALUES: Comma-separated list of numerical values

    EXAMPLE:
        cli numeric logarithmic "1,2.718,10,100,1000"
        cli numeric logarithmic "1,10,100,1000"
    """
    try:
        data = parse_list_input(values)
        result = logarithmic_scale(data)
        format_output(result.tolist(),
                      "Values Transformed to Logarithmic Scale")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


# ==================== TEXT GROUP ====================

@cli.group()
def text() -> None:
    """
    Text Processing Operations.

    This group contains functions for processing and transforming textual
    data. Includes tokenization, punctuation removal, and stop-word elimination.
    """


@text.command()
@click.argument('text_input', type=str)
def tokenize(text_input: str) -> None:
    """
    Tokenize text into words with only alphanumeric characters and lowercase.

    Processes text by converting to lowercase, removing non-alphanumeric
    characters, and normalizing whitespace.

    ARGUMENT:
        TEXT_INPUT: Text string to tokenize

    EXAMPLE:
        cli text tokenize "Hello, World! 123"
        cli text tokenize "Python@2024 is (awesome!)"
    """
    try:
        result = tokenize_alphanumeric(text_input)
        format_output(result, "Tokenized Text")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@text.command(name='remove-punctuation')
@click.argument('text_input', type=str)
def remove_punct(text_input: str) -> None:
    """
    Remove punctuation and special characters from text.

    Keeps only alphanumeric characters and spaces, preserving the original
    case.

    ARGUMENT:
        TEXT_INPUT: Text string to process

    EXAMPLE:
        cli text remove-punctuation "Hello, World! 123"
        cli text remove-punctuation "user@email.com (verified)"
    """
    try:
        result = select_alphanumeric_and_spaces(text_input)
        format_output(result, "Text After Removing Punctuation")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@text.command(name='remove-stopwords')
@click.argument('text_input', type=str)
@click.option('--stopwords', '-s',
              default='the,a,an,is,are,and,or,but,in,on,at,to,for',
              help='Comma-separated list of stop-words to remove')
def remove_stop(text_input: str, stopwords: str) -> None:
    """
    Remove stop-words from text.

    Filters out commonly used words specified in the stopwords list.
    Text is converted to lowercase for matching.

    ARGUMENT:
        TEXT_INPUT: Text string to process

    OPTIONS:
        --stopwords, -s: Comma-separated stop-words
                         (default: common English stop-words)

    EXAMPLE:
        cli text remove-stopwords "the quick brown fox jumps over the lazy dog"
        cli text remove-stopwords "the quick brown fox" -s "the,a,the"
    """
    try:
        stop_set = {w.strip().lower() for w in stopwords.split(',')}
        result = remove_stopwords(text_input, stop_set)
        format_output(result, "Text After Removing Stop-words")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


# ==================== STRUCT GROUP ====================

@cli.group()
def struct() -> None:
    """
    Data Structure Operations.

    This group contains functions for manipulating data structures such as
    lists. Includes flattening, shuffling, and removing duplicates.
    """


@struct.command()
@click.argument('values', type=str)
@click.option('--seed', '-s', default=None, type=int,
              help='Seed for reproducible shuffling')
def shuffle(values: str, seed: int) -> None:
    """
    Randomly shuffle a list of values.

    Randomly reorders the elements in the input list. A seed can be provided
    for reproducible shuffling.

    ARGUMENT:
        VALUES: Comma-separated list of values to shuffle

    OPTIONS:
        --seed, -s: Random seed for reproducibility (default: None)

    EXAMPLE:
        cli struct shuffle "1,2,3,4,5"
        cli struct shuffle "1,2,3,4,5" --seed 42
        cli struct shuffle "a,b,c,d,e" -s 100
    """
    try:
        data = parse_list_input(values)
        result = shuffle_list(data, seed)
        seed_info = f"(seed={seed})" if seed is not None else "(random)"
        format_output(result.tolist(),
                      f"Shuffled Values {seed_info}")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@struct.command()
@click.argument('values', type=str)
def flatten(values: str) -> None:
    """
    Flatten a list of lists into a single list.

    Converts a nested list structure into a flat one-dimensional array
    by concatenating all sublists.

    ARGUMENT:
        VALUES: JSON-formatted list of lists (e.g., '[[1,2],[3,4]]')

    EXAMPLE:
        cli struct flatten "[[1,2],[3,4],[5,6]]"
        cli struct flatten '[[1,2],[3,4]]'
    """
    try:
        data = json.loads(values)
        result = flatten_list(data)
        format_output(result.tolist(), "Flattened List")
    except json.JSONDecodeError:
        click.echo("Error: Input must be valid JSON format "
                   "(e.g., '[[1,2],[3,4]]')", err=True)
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@struct.command(name='unique')
@click.argument('values', type=str)
def unique_values(values: str) -> None:
    """
    Get unique values from a list, removing duplicates.

    Removes all duplicate occurrences while preserving the order
    of first appearance.

    ARGUMENT:
        VALUES: Comma-separated list of values

    EXAMPLE:
        cli struct unique "1,2,2,3,3,3,4"
        cli struct unique "apple,banana,apple,cherry,banana"
    """
    try:
        data = parse_list_input(values)
        result = remove_duplicates(data)
        format_output(result.tolist(), "Unique Values")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


# ==================== ENTRY POINT ====================

if __name__ == '__main__':
    cli()
