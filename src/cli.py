"""
Data Processing CLI Tool

A comprehensive command-line interface for data cleaning, transformation,
and processing operations. This module provides an interactive CLI with four
main command groups: Clean, Numeric, Text, and Struct.

Usage:
    python cli.py --help
    python cli.py clean remove-missing --values "1,2,,3"
    python cli.py numeric normalize --values "1,2,3,4,5" --min 0 --max 1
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
                # allow negative integers (e.g. "-5")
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
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
def remove_missing(values: str, values_arg: str) -> None:
    """
    Remove missing values from a list.

    Removes all missing values including None, empty strings, and NaN values
    from the input list while preserving the order of remaining values.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = remove_missing_values(data)
        format_output(result.tolist(), "Values After Removing Missing Data")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@clean.command()
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
@click.option('--fill-value', '-f', default=0, type=float,
              help='Value to fill missing entries with (default: 0)')
def fill_missing(values: str, values_arg: str, fill_value: float) -> None:
    """
    Fill missing values in a list with a specified value.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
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
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of numerical values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
@click.option('--min', 'new_min', default=0.0, type=float,
              help='Minimum value of new range (default: 0.0)')
@click.option('--max', 'new_max', default=1.0, type=float,
              help='Maximum value of new range (default: 1.0)')
def normalize(values: str, values_arg: str, new_min: float, new_max: float) -> None:
    """
    Normalize numerical values using min-max method.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = normalize_minmax(data, new_min, new_max)
        format_output(result.tolist(),
                      f"Values Normalized to [{new_min}, {new_max}]")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command()
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of numerical values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
def standardize(values: str, values_arg: str) -> None:
    """
    Standardize numerical values using z-score method.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = standardize_zscore(data)
        format_output(result.tolist(),
                      "Values Standardized (Z-score)")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command()
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of numerical values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
@click.option('--min', 'min_val', default=0, type=float,
              help='Minimum clipping value (default: 0)')
@click.option('--max', 'max_val', default=1, type=float,
              help='Maximum clipping value (default: 1)')
def clip(values: str, values_arg: str, min_val: float, max_val: float) -> None:
    """
    Clip numerical values to a specified range.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = clip_values(data, min_val, max_val)
        format_output(result.tolist(),
                      f"Values Clipped to [{min_val}, {max_val}]")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command(name='to-integers')
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of string values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
def convert_integers(values: str, values_arg: str) -> None:
    """
    Convert string values to integers, excluding non-numerical values.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = convert_to_integers([str(v) for v in data])
        format_output(result.tolist(),
                      "Successfully Converted Values to Integers")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


@numeric.command(name='logarithmic')
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of numerical values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
def log_scale(values: str, values_arg: str) -> None:
    """
    Transform numerical values to logarithmic scale.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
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
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
@click.option('--seed', '-s', default=None, type=int,
              help='Seed for reproducible shuffling')
def shuffle(values: str, values_arg: str, seed: int) -> None:
    """
    Randomly shuffle a list of values.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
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
@click.option('--values', '-v', 'values', type=str, \
help='Comma-separated list of values (preferred when list begins with "-")')
@click.argument('values_arg', required=False, type=str)
def unique_values(values: str, values_arg: str) -> None:
    """
    Get unique values from a list, removing duplicates.

    Provide input either as positional VALUES or with --values / -v option.
    """
    data_input = values if values is not None else values_arg
    if data_input is None:
        click.echo("Error: VALUES argument is required", err=True)
        return

    try:
        data = parse_list_input(data_input)
        result = remove_duplicates(data)
        format_output(result.tolist(), "Unique Values")
    except ValueError as e:
        click.echo(f"Error: Invalid input - {str(e)}", err=True)
    except TypeError as e:
        click.echo(f"Error: Type error - {str(e)}", err=True)


# ==================== ENTRY POINT ====================

if __name__ == '__main__':
    cli()
