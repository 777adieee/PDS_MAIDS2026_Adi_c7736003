# 1. Indentation (4 spaces, no tabs)
# Good:
# if x > 5:
#     print("Valid")
# Bad:
# if x > 5:
# print("Valid")
# --------------------------------------------------------------

# 2. Line Length (keep under 79 chars)
# Good:
# if (
#     value > 10
#     and user_is_active
#     and not debug_mode
# ):
# --------------------------------------------------------------

# 3. Whitespace (spaces around operators & after commas)
# Good: x = a + b | numbers = [1, 2, 3, 4]
# Bad:  x=a+b     | numbers = [1,2,3,4]
# --------------------------------------------------------------

# 4. Naming Conventions
# Variables / Functions: snake_case (total_score, calculate_average())
# Classes: CapitalizedWords (StudentRecord) | Constants: UPPERCASE (MAX_SIZE)
# Bad: def CalcAvg():
# --------------------------------------------------------------

# 5. Blank Lines (2 blank lines between top-level functions/classes)
# --------------------------------------------------------------

# 6. Comments (use # + space; explain why, not the obvious)
# Good: # Calculate total marks
# Bad:  # Add x and y
# --------------------------------------------------------------

# 7. Docstrings (triple quotes to explain what a function does)
# --------------------------------------------------------------

# 8. Boolean Comparisons
# Good: if is_active:
# Bad:  if is_active == True:
# --------------------------------------------------------------

# 9. Imports (at the top, one import per line)
# --------------------------------------------------------------

# 10. One Statement per Line
# Good: put print(x) on the next indented line
# Bad:  if x > 5: print(x)
# --------------------------------------------------------------

# 11. String Formatting (prefer f-strings)
# Good:
# name = "Alex"
# print(f"Hello {name}")
# --------------------------------------------------------------

# Task 1
print("Week 1 - Code Quality Lab")

# Task 2
# def calc(a,b,c=[]):
# x=0
# for i in a:
# if(i>10):
# x=x+i
# else:
# x=x-1
# if b==True:print("Result is:",x)
# return x
#
# data=[1,5,12,20,3]
# result=calc(data,True)
# print(result)

# Task 3
def calculate_total(numbers, show=False):
    total = 0

    for num in numbers:
        if num > 10:
            total += num
        else:
            total -= 1

    if show:
        print("Result is:", total)

    return total


data = [1, 5, 12, 20, 3]
result = calculate_total(data, True)
print(result)


# Task 4
def calculate_total(numbers, show=False):
    """Add numbers above 10 to total; subtract 1 otherwise."""
    total = 0

    for num in numbers:
        # Add if above 10, else subtract 1
        if num > 10:
            total += num
        else:
            total -= 1

    if show:
        print("Result is:", total)

    return total


print(calculate_total(data, True))
