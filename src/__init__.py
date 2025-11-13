"""
Data Processing Package

A comprehensive Python package for data cleaning, transformation, and processing.
This package provides utilities for handling missing values, numerical transformations,
text processing, and data structure manipulations.

Modules
-------
preprocessing : Core data processing functions
    - Missing value operations (remove, fill)
    - Numerical transformations (normalize, standardize, clip)
    - Text processing (tokenize, remove punctuation, stopwords)
    - Data structure operations (flatten, shuffle, unique)

cli : Command-line interface
    - Interactive CLI with Click for all preprocessing functions
    - Organized into four command groups: Clean, Numeric, Text, Struct

Examples
--------
Using the preprocessing module directly:

    >>> from preprocessing import normalize_minmax
    >>> data = [1, 2, 3, 4, 5]
    >>> normalize_minmax(data)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])

Using the CLI:

    $ python -m cli numeric normalize "1,2,3,4,5"
    $ python -m cli clean remove-missing "1,2,,3"
    $ python -m cli text tokenize "Hello, World!"
"""

__version__ = "1.0.0"
__author__ = "Melchor Lafuente Duque"
__all__ = [
    "preprocessing",
    "cli",
]
