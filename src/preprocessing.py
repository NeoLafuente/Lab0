"""
Data Processing and Numerical Operations Module.

This module provides comprehensive functions for data preprocessing, cleaning,
transformation, and numerical operations. It includes utilities for handling
missing values, numerical transformations, text processing, and data structure
manipulations using NumPy.

Functions are organized into several categories:
    - Missing Value Operations: remove_missing_values, fill_missing_values
    - Deduplication: remove_duplicates
    - Numerical Transformations: normalize_minmax, standardize_zscore,
                                 clip_values, convert_to_integers,
                                 logarithmic_scale
    - Text Processing: tokenize_alphanumeric, select_alphanumeric_and_spaces,
                       remove_stopwords
    - List Operations: flatten_list, shuffle_list

Examples
--------
>>> from preprocessing import normalize_minmax
>>> data = [1, 2, 3, 4, 5]
>>> normalize_minmax(data)
array([0.  , 0.25, 0.5 , 0.75, 1.  ])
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

    Examples
    --------
    >>> data = [1, None, 2, '', 3, float('nan'), 4]
    >>> remove_missing_values(data)
    array([1, 2, 3, 4], dtype=object)

    >>> data = ['a', None, 'b', '', 'c']
    >>> remove_missing_values(data)
    array(['a', 'b', 'c'], dtype=object)

    Notes
    -----
    The function preserves the data type and order of non-missing values.
    """
    arr = np.array(values, dtype=object)
    mask = np.array([v is not None and v != '' and not
                     (isinstance(v, float) and np.isnan(v))
                     for v in arr])
    return arr[mask]


def fill_missing_values(values: List[Any],
                        fill_value: Union[int, float] = 0) -> np.ndarray:
    """
    Replace missing values (None, '', and nan) with a specified value.

    Parameters
    ----------
    values : List[Any]
        List of values that may include missing values such as None, '',
        and nan.
    fill_value : Union[int, float], optional
        The value to use for replacing missing values. Default is 0.

    Returns
    -------
    np.ndarray
        Numpy array where all missing values have been replaced with
        fill_value.

    Examples
    --------
    >>> data = [1, None, 2, '', 3, float('nan'), 4]
    >>> fill_missing_values(data, -1)
    array([-1, 1, 2, -1, 3, -1, 4])

    >>> data = ['a', None, 'b', '', 'c']
    >>> fill_missing_values(data, 'MISSING')
    array(['a', 'MISSING', 'b', 'MISSING', 'c'], dtype=object)

    Notes
    -----
    Non-missing values maintain their original position in the array.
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

    Parameters
    ----------
    values : List[Any]
        List of values that may contain duplicates.

    Returns
    -------
    np.ndarray
        Numpy array of unique values with order of first appearance
        preserved.

    Examples
    --------
    >>> data = [1, 2, 2, 3, 3, 3, 4]
    >>> remove_duplicates(data)
    array([1, 2, 3, 4])

    >>> data = ['apple', 'banana', 'apple', 'cherry', 'banana']
    >>> remove_duplicates(data)
    array(['apple', 'banana', 'cherry'], dtype=object)

    Notes
    -----
    The function uses np.unique with index sorting to maintain the
    original order.
    """
    arr = np.array(values)
    _, indices = np.unique(arr, return_index=True)
    return arr[np.sort(indices)]


# ==================== NUMERICAL TRANSFORMATIONS ====================

def normalize_minmax(values: List[Union[int, float]],
                     new_min: float = 0.0,
                     new_max: float = 1.0) -> np.ndarray:
    """
    Normalize numerical values using the min-max normalization method.

    This function rescales numerical values to a specified range
    [new_min, new_max] using the min-max (feature scaling) formula:
    (x - min) / (max - min) * (new_max - new_min) + new_min

    Parameters
    ----------
    values : List[Union[int, float]]
        List of numerical values to be normalized.
    new_min : float, optional
        The minimum value of the new range. Default is 0.0.
    new_max : float, optional
        The maximum value of the new range. Default is 1.0.

    Returns
    -------
    np.ndarray
        Numpy array of normalized values scaled to the range
        [new_min, new_max].

    Examples
    --------
    >>> data = [1, 2, 3, 4, 5]
    >>> normalize_minmax(data)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])

    >>> data = [1, 2, 3, 4, 5]
    >>> normalize_minmax(data, new_min=10, new_max=20)
    array([10., 12.5, 15., 17.5, 20.])

    Notes
    -----
    If all values are identical, the function returns an array filled with
    new_min. This method is sensitive to outliers in the data.

    See Also
    --------
    standardize_zscore : Standardization using z-score method
                        (more robust to outliers).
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

    This function standardizes values by subtracting the mean and dividing
    by the standard deviation: z = (x - mean) / std. The result has mean 0
    and std 1.

    Parameters
    ----------
    values : List[Union[int, float]]
        List of numerical values to be standardized. Must have at least 2
        values.

    Returns
    -------
    np.ndarray
        Numpy array of standardized values with mean ≈ 0 and standard
        deviation ≈ 1.

    Examples
    --------
    >>> data = [1, 2, 3, 4, 5]
    >>> standardized = standardize_zscore(data)
    >>> standardized.mean()
    0.0
    >>> standardized.std()
    1.0

    >>> data = [10, 20, 30, 40, 50]
    >>> standardize_zscore(data)
    array([-1.41421356, -0.70710678,  0.        ,  0.70710678,  1.41421356])

    Notes
    -----
    Requires at least 2 values to calculate standard deviation. For single
    values or empty arrays, returns zeros. This method is more robust to
    outliers than min-max normalization.

    See Also
    --------
    normalize_minmax : Min-max normalization method
                      (alternative scaling approach).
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


def clip_values(values: List[Union[int, float]],
                min_val: Union[int, float],
                max_val: Union[int, float]) -> np.ndarray:
    """
    Clip numerical values to a specified range.

    This function constrains all values to fall within the interval
    [min_val, max_val]. Values below min_val are set to min_val, and
    values above max_val are set to max_val.

    Parameters
    ----------
    values : List[Union[int, float]]
        List of numerical values to be clipped.
    min_val : Union[int, float]
        The minimum threshold value for clipping.
    max_val : Union[int, float]
        The maximum threshold value for clipping.

    Returns
    -------
    np.ndarray
        Numpy array of clipped values within the range [min_val, max_val].

    Examples
    --------
    >>> data = [1, 5, 10, 15, 20]
    >>> clip_values(data, 5, 15)
    array([ 5,  5, 10, 15, 15])

    >>> data = [-10, -5, 0, 5, 10]
    >>> clip_values(data, -2, 2)
    array([-2, -2,  0,  2,  2])

    Notes
    -----
    The min_val should be less than or equal to max_val.
    Useful for removing outliers or constraining values to a valid range.
    """
    arr = np.array(values, dtype=float)
    return np.clip(arr, min_val, max_val)


def convert_to_integers(values: List[str]) -> np.ndarray:
    """
    Convert string values to integers, excluding non-numerical values.

    This function attempts to convert each string in the input list to an
    integer. Non-numerical strings are silently excluded from the output.

    Parameters
    ----------
    values : List[str]
        List of strings, some of which may be numerical and others
        non-numerical.

    Returns
    -------
    np.ndarray
        Numpy array of successfully converted integers. Non-numerical
        strings are excluded.

    Examples
    --------
    >>> data = ['1', '2', 'abc', '4', 'xyz', '5']
    >>> convert_to_integers(data)
    array([1, 2, 4, 5])

    >>> data = ['10', '20', '30']
    >>> convert_to_integers(data)
    array([10, 20, 30])

    Notes
    -----
    Floating-point strings like '3.14' will raise ValueError and be
    excluded. Use int(float(x)) if you need to convert floating-point
    strings first. Negative numbers in string format are handled correctly:
    '-5' converts to -5.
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

    This function applies the natural logarithm (base e) transformation to
    positive values. Only positive values are included in the output;
    non-positive values are excluded.

    Parameters
    ----------
    values : List[Union[int, float]]
        List of numerical values to be transformed. Non-positive values are
        excluded.

    Returns
    -------
    np.ndarray
        Numpy array of natural logarithm-transformed values (only positive
        inputs included).

    Examples
    --------
    >>> data = [1, 2.718, 10, -5, 0]
    >>> logarithmic_scale(data)
    array([0.        , 1.        , 2.30258509])

    >>> data = [1, 10, 100, 1000]
    >>> logarithmic_scale(data)
    array([0.       , 2.30258509, 4.60517019, 6.90775528])

    Notes
    -----
    Only positive values (> 0) are transformed and included in output.
    Zero and negative values are silently excluded.
    Useful for handling data with exponential or power-law relationships.
    The output contains only the log-transformed positive values.

    See Also
    --------
    np.log : Natural logarithm element-wise.
    np.log10 : Base-10 logarithm element-wise.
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

    This function processes text by:
    1. Converting to lowercase
    2. Removing all non-alphanumeric characters (except spaces)
    3. Removing extra whitespace

    The result is a cleaned text suitable for text analysis or NLP tasks.

    Parameters
    ----------
    input_text : str
        The text string to be processed.

    Returns
    -------
    str
        Processed text containing only lowercase alphanumeric characters
        and spaces.

    Examples
    --------
    >>> input_text = "Hello, World! 123"
    >>> tokenize_alphanumeric(input_text)
    'hello world 123'

    >>> input_text = "Python@2024 is (awesome!)"
    >>> tokenize_alphanumeric(input_text)
    'python2024 is awesome'

    Notes
    -----
    Removes punctuation, special characters, and multiple consecutive
    spaces. Converts all uppercase letters to lowercase.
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

    This function removes all special characters and punctuation from text,
    preserving only alphanumeric characters and spaces. Case is preserved.

    Parameters
    ----------
    input_text : str
        The text string to be processed.

    Returns
    -------
    str
        Text containing only alphanumeric characters and spaces.

    Examples
    --------
    >>> input_text = "Hello, World! 123"
    >>> select_alphanumeric_and_spaces(input_text)
    'Hello World 123'

    >>> input_text = "user@email.com (verified)"
    >>> select_alphanumeric_and_spaces(input_text)
    'useremailcom verified'

    Notes
    -----
    Unlike tokenize_alphanumeric, this function preserves the original
    case. Multiple consecutive spaces are preserved as-is.

    See Also
    --------
    tokenize_alphanumeric : Performs additional lowercase conversion and
                            space normalization.
    """
    return re.sub(r'[^a-zA-Z0-9\s]', '', input_text)


def remove_stopwords(input_text: str, stop_words: Set[str]) -> str:
    """
    Remove stop-words from text (lowercased).

    This function filters out specified stop-words (commonly used words like
    'the', 'a', 'is') from the input text. The text is converted to
    lowercase before filtering.

    Parameters
    ----------
    input_text : str
        The text string to be processed. Will be converted to lowercase.
    stop_words : Set[str]
        Set of stop-word strings to be removed. Should be lowercase for
        matching.

    Returns
    -------
    str
        Text with stop-words removed, whitespace normalized.

    Examples
    --------
    >>> input_text = "the quick brown fox jumps over the lazy dog"
    >>> stop_words = {'the', 'over', 'a'}
    >>> remove_stopwords(input_text, stop_words)
    'quick brown fox jumps lazy dog'

    >>> input_text = "This is a sample text with common words"
    >>> stop_words = {'is', 'a', 'with'}
    >>> remove_stopwords(input_text, stop_words)
    'this sample text common words'

    Notes
    -----
    Input text is converted to lowercase for stop-word matching.
    All words in stop_words set should be lowercase.
    Empty strings are removed from the output.
    Useful preprocessing step for NLP and text analysis tasks.
    """
    processed = input_text.lower()
    words = processed.split()
    filtered_words = [w for w in words if w not in stop_words]
    return ' '.join(filtered_words)


# ==================== LIST OPERATIONS ====================

def flatten_list(nested_list: List[List[Any]]) -> np.ndarray:
    """
    Flatten a list of lists into a single one-dimensional array.

    This function converts a nested list (list of lists) into a flat numpy
    array by concatenating all sublists.

    Parameters
    ----------
    nested_list : List[List[Any]]
        A list containing sublists of any data types.

    Returns
    -------
    np.ndarray
        Flattened numpy array containing all elements from the nested lists.

    Examples
    --------
    >>> data = [[1, 2], [3, 4], [5, 6]]
    >>> flatten_list(data)
    array([1, 2, 3, 4, 5, 6])

    >>> data = [['a', 'b'], ['c', 'd']]
    >>> flatten_list(data)
    array(['a', 'b', 'c', 'd'], dtype=object)

    Notes
    -----
    All sublists must have consistent dtypes for optimal performance.
    Mixed data types will result in object array.
    Requires all elements to be iterable (lists).
    """
    arr = np.array(nested_list, dtype=object)
    return np.concatenate(arr)


def shuffle_list(values: List[Any], seed: int = None) -> np.ndarray:
    """
    Randomly shuffle a list of values.

    This function randomly reorders the elements in the input list. A seed
    can be provided to ensure reproducible shuffling across multiple runs.

    Parameters
    ----------
    values : List[Any]
        List of values to be shuffled.
    seed : int, optional
        Random seed for reproducibility. If provided, the same seed will
        always produce the same shuffle order. Default is None (no seeding).

    Returns
    -------
    np.ndarray
        Numpy array with elements randomly reordered.

    Examples
    --------
    >>> data = [1, 2, 3, 4, 5]
    >>> shuffle_list(data, seed=42)
    array([1, 4, 3, 5, 2])

    >>> shuffle_list(data, seed=42)  # Same seed produces same result
    array([1, 4, 3, 5, 2])

    >>> shuffle_list(data, seed=100)  # Different seed produces different
    array([4, 2, 5, 1, 3])

    Notes
    -----
    The original list is not modified; a shuffled copy is returned.
    Use seed parameter for machine learning cross-validation to ensure
    reproducibility. Without a seed, results vary between function calls
    (non-deterministic).

    See Also
    --------
    np.random.shuffle : In-place shuffling of numpy arrays.
    """
    if seed is not None:
        np.random.seed(seed)

    arr = np.array(values)
    np.random.shuffle(arr)
    return arr


# ==================== EXAMPLE USAGE ====================

if __name__ == "__main__":
    # Missing values
    print("=== Missing Values ===")
    data = [1, None, 2, '', 3, float('nan'), 4]
    print(f"Original: {data}")
    print(f"Removed: {remove_missing_values(data)}")
    print(f"Filled: {fill_missing_values(data, -1)}\n")

    # Duplicates
    print("=== Duplicates ===")
    data = [1, 2, 2, 3, 3, 3, 4]
    print(f"Original: {data}")
    print(f"Unique: {remove_duplicates(data)}\n")

    # Normalization
    print("=== Normalization ===")
    data = [1, 2, 3, 4, 5]
    print(f"Original: {data}")
    print(f"Normalized (0-1): {normalize_minmax(data)}")
    print(f"Normalized (10-20): {normalize_minmax(data, 10, 20)}\n")

    # Standardization
    print("=== Standardization ===")
    data = [1, 2, 3, 4, 5]
    print(f"Original: {data}")
    print(f"Z-score: {standardize_zscore(data)}\n")

    # Clipping
    print("=== Clipping ===")
    data = [1, 5, 10, 15, 20]
    print(f"Original: {data}")
    print(f"Clipped (5-15): {clip_values(data, 5, 15)}\n")

    # String to integer
    print("=== String to Integer ===")
    data = ['1', '2', 'abc', '4', 'xyz', '5']
    print(f"Original: {data}")
    print(f"Converted: {convert_to_integers(data)}\n")

    # Logarithmic scale
    print("=== Logarithmic Scale ===")
    data = [1, 2.718, 10, -5, 0]
    print(f"Original: {data}")
    print(f"Log scale: {logarithmic_scale(data)}\n")

    # Text processing
    print("=== Text Processing ===")
    text = "Hello, World! 123"
    print(f"Original: {text}")
    print(f"Tokenize: {tokenize_alphanumeric(text)}")
    print(f"Alphanumeric: {select_alphanumeric_and_spaces(text)}\n")

    # Stop words
    print("=== Stop Words ===")
    text = "the quick brown fox jumps over the lazy dog"
    stopwords = {'the', 'over', 'a'}
    print(f"Original: {text}")
    print(f"Filtered: {remove_stopwords(text, stopwords)}\n")

    # Flatten
    print("=== Flatten ===")
    data = [[1, 2], [3, 4], [5, 6]]
    print(f"Original: {data}")
    print(f"Flattened: {flatten_list(data)}\n")

    # Shuffle
    print("=== Shuffle ===")
    data = [1, 2, 3, 4, 5]
    print(f"Original: {data}")
    print(f"Shuffled (seed=42): {shuffle_list(data, seed=42)}")
    print(f"Shuffled (seed=42): {shuffle_list(data, seed=42)}")
