"""
Data Processing and Numerical Operations Module.

This module provides comprehensive functions for data preprocessing, cleaning,
transformation, and numerical operations. It includes utilities for handling
missing values, numerical transformations, text processing, and data structure
manipulations using NumPy.
"""
import re
from typing import Any, List, Set, Union

import numpy as np


# ==================== MISSING VALUE OPERATIONS ====================

def remove_missing_values(values: List[Any]) -> np.ndarray:
    """
    Remove missing values (None, '', and nan) from a list.

    Parameters
    ----------
    values : List[Any]
        List of values that may include missing values such as None, '',
        and nan.

    Returns
    -------
    np.ndarray
        Numpy array containing only non-missing values with their original
        order preserved.
    """
    arr = np.array(values, dtype=object)
    # Ensure the mask is boolean (important for empty inputs)
    mask = np.array(
        [v is not None and v != '' and not (isinstance(v, float) and np.isnan(v)) for v in arr],
        dtype=bool,
    )
    return arr[mask]


def fill_missing_values(values: List[Any], fill_value: Union[int, float] = 0) -> np.ndarray:
    """
    Replace missing values (None, '', and nan) with a specified value.
    """
    arr = np.array(values, dtype=object)
    result = []
    for v in arr:
        if v is None or v == '' or (isinstance(v, float) and np.isnan(v)):
            result.append(fill_value)
        else:
            result.append(v)
    return np.array(result)


# ==================== DEDUPLICATION ====================

def remove_duplicates(values: List[Any]) -> np.ndarray:
    """
    Remove duplicated values from a list, keeping only unique values.
    """
    arr = np.array(values)
    _, indices = np.unique(arr, return_index=True)
    return arr[np.sort(indices)]


# ==================== NUMERICAL TRANSFORMATIONS ====================

def normalize_minmax(
    values: List[Union[int, float]],
    new_min: float = 0.0,
    new_max: float = 1.0
) -> np.ndarray:
    """
    Normalize numerical values using the min-max normalization method.
    """
    arr = np.array(values, dtype=float)

    if arr.size == 0:
        return arr

    min_val = np.min(arr)
    max_val = np.max(arr)

    # Handle case where all values are the same
    if min_val == max_val:
        return np.full_like(arr, new_min, dtype=float)

    range_original = max_val - min_val
    range_new = new_max - new_min

    normalized = (arr - min_val) / range_original * range_new + new_min
    return normalized


def standardize_zscore(values: List[Union[int, float]]) -> np.ndarray:
    """
    Standardize numerical values using the z-score (standard score) method.
    """
    arr = np.array(values, dtype=float)

    if arr.size < 2:
        return np.zeros_like(arr, dtype=float)

    mean_val = np.mean(arr)
    std_val = np.std(arr, ddof=1)

    # Handle case where standard deviation is 0
    if std_val == 0:
        return np.zeros_like(arr, dtype=float)

    z_scores = (arr - mean_val) / std_val
    return z_scores


def clip_values(
    values: List[Union[int, float]],
    min_val: Union[int, float],
    max_val: Union[int, float]
) -> np.ndarray:
    """
    Clip numerical values to a specified range.
    """
    arr = np.array(values, dtype=float)
    return np.clip(arr, min_val, max_val)


def convert_to_integers(values: List[str]) -> np.ndarray:
    """
    Convert string values to integers, excluding non-numerical values.
    """
    result = []
    for v in values:
        try:
            result.append(int(v))
        except (ValueError, TypeError):
            continue
    return np.array(result, dtype=int)


def logarithmic_scale(values: List[Union[int, float]]) -> np.ndarray:
    """
    Transform values to logarithmic scale (natural logarithm).
    """
    arr = np.array(values, dtype=float)
    # Filter only positive values and apply log
    positive_mask = arr > 0
    result = np.log(arr[positive_mask])
    return result


# ==================== TEXT PROCESSING ====================

def tokenize_alphanumeric(input_text: str) -> str:
    """
    Tokenize text into words with only alphanumeric characters and lowercase.
    """
    processed = input_text.lower()
    # Keep only alphanumeric characters and spaces
    processed = re.sub(r'[^a-z0-9\s]', '', processed)
    # Remove extra spaces
    processed = ' '.join(processed.split())
    return processed


def select_alphanumeric_and_spaces(input_text: str) -> str:
    """
    Select only alphanumeric characters and spaces from text.
    """
    return re.sub(r'[^a-zA-Z0-9\s]', '', input_text)


def remove_stopwords(input_text: str, stop_words: Set[str]) -> str:
    """
    Remove stop-words from text (lowercased).
    """
    processed = input_text.lower()
    words = processed.split()
    filtered_words = [w for w in words if w not in stop_words]
    return ' '.join(filtered_words)


# ==================== LIST OPERATIONS ====================

def flatten_list(nested_list: List[List[Any]]) -> np.ndarray:
    """
    Flatten a list of lists into a single one-dimensional array.
    """
    arr = np.array(nested_list, dtype=object)
    return np.concatenate(arr)


def shuffle_list(values: List[Any], seed: int = None) -> np.ndarray:
    """
    Randomly shuffle a list of values.
    """
    if seed is not None:
        np.random.seed(seed)

    arr = np.array(values)
    np.random.shuffle(arr)
    return arr


# Example usage omitted when imported as a module.
if __name__ == "__main__":
    pass
