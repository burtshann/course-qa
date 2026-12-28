# Values, names, and strings

## Assignment and types

Assignment binds a name to an object. The statement `count = 12` gives the name `count` an integer value. A later assignment can bind the same name to a string. `type(value)` tells you the type of the current object, and `isinstance(value, int)` tests whether it is an instance of `int` or one of its subclasses.

Python uses `/` for true division and `//` for floor division. For example, `7 / 2` gives `3.5`, `7 // 2` gives `3`, and `-7 // 2` gives `-4`. Floor division rounds toward negative infinity. The remainder in `7 % 2` is `1`.

## Strings and slicing

Strings are immutable sequences of Unicode characters. Indexing starts at zero, so `"python"[0]` gives `"p"`. Negative indexing counts from the end, so `"python"[-1]` gives `"n"`. A slice like `"python"[1:4]` includes index `1` and excludes index `4`, producing `"yth"`.

Methods such as `strip()`, `replace()`, and `lower()` return strings. They leave the original string intact. If a transformation should be used later, save its result.

## Conversion and formatting

`int("42")` converts a numeric string to an integer. `int("42.5")` raises `ValueError` because the text is outside the accepted integer format. An f-string interpolates expressions, as in `f"{7 / 2:.1f}"`, which produces `"3.5"`.
