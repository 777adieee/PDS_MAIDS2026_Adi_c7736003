# Week 5 (Reading Week) - Terminology Recap (Weeks 1 to 4)
# --------------------------------------------------------------

# Week 1 - Code Quality & Built-in Data
# - PEP 8: Python style guide (4-space indent, <79 chars, snake_case).
# - Docstring vs Comment: Docstring explains what a function does; comment explains why/how.
# - Row vs Column: Row = one observation; Column = one feature/variable.
# - Selection vs Filtering: Selection picks by position/label; filtering keeps rows matching a rule.
# --------------------------------------------------------------

# Week 2 - NumPy
# - ndarray: Homogeneous, contiguous-memory N-dimensional array (faster than Python lists).
# - Vectorisation: Batch math across whole arrays without writing for loops.
# - Broadcasting: Applying a scalar or smaller array across a larger shape automatically.
# - View vs Copy: A slice is a view (edits change original); a copy is independent.
# - Axes: axis=0 goes down columns; axis=1 goes across rows.
# - Boolean Masking: Filtering array values using True/False conditions.
# - Min-Max Normalisation: Rescaling values to lie between 0 and 1.
# --------------------------------------------------------------

# Week 3 - Pandas
# - Series vs DataFrame: Series = 1D labeled column; DataFrame = 2D labeled table.
# - iloc vs loc: iloc selects by integer position; loc selects by index/column label.
# - Categorical Data: Limited discrete values (saves memory, supports logical order).
# - Missing Values (NaN): Blank entries handled by dropping or filling (e.g. median).
# - Derived Column: New feature created from existing columns (e.g. age_group).
# - groupby() & Aggregation: Splitting data into groups to compute summaries (count, mean).
# --------------------------------------------------------------

# Week 4 - Descriptive Statistics & EDA
# - Central Tendency: Mean (average, outlier-sensitive), Median (middle, robust), Mode (most frequent).
# - Dispersion: Range, Variance, Standard Deviation (sigma) - measure spread/consistency.
# - Skewness: Asymmetry (0 = symmetric, >0 = right tail, <0 = left tail; outlier-sensitive).
# - Normal Distribution: Bell curve controlled by mean (mu, centre) and std dev (sigma, width).
# - Correlation (r, -1 to +1): Sign = direction, |r| = strength (negative != weak; != causation).
# - Multicollinearity: Strong correlation between two predictors, causing redundancy in models.
# --------------------------------------------------------------
