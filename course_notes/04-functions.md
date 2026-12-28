# Functions and exceptions

## Return values and scope

`def` creates a function and gives it a name. A function returns `None` when it reaches the end without an explicit `return`. Parameters and names assigned in a function are local unless the function declares them with `global` or `nonlocal`.

## Default arguments and mutable values

Python evaluates default argument expressions when the function is defined. A default list can therefore preserve mutations across calls. Use `None` as a default and allocate a new list inside the function when a fresh list is required.

```python
def add_note(note, notes=None):
    if notes is None:
        notes = []
    notes.append(note)
    return notes
```

## Catching exceptions and cleanup

Catch the narrow exception you can handle. For example, wrap `int(user_input)` in `try` and catch `ValueError` when the input cannot be parsed. An `else` block runs if the `try` block completes without raising an exception. A `finally` block runs when normal control or an exception leaves the `try` statement, so it can perform cleanup.

Use a context manager to close a file when the suite exits, even if reading fails.

```python
with open("notes.txt", encoding="utf-8") as stream:
    text = stream.read()
```
