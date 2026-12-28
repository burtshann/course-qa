# Decisions and loops

## Conditions and short-circuit evaluation

Use `if`, `elif`, and `else` to choose one branch. Empty sequences and mappings, `None`, `False`, and a numeric zero are false in a Boolean context. The expression `value and value[0]` evaluates the indexing operation only if `value` is truthy. The expression `a or b` evaluates `b` only if `a` is falsey.

## Iteration and range

`for` iterates over an iterable. `range(start, stop, step)` supplies integers and excludes `stop`. For example, `list(range(2, 8, 2))` is `[2, 4, 6]`. `enumerate(values, start=1)` supplies a counter alongside each value, beginning at `1`.

## Break and continue

`break` exits the innermost enclosing loop. `continue` skips the rest of the current iteration. A loop's `else` block runs when the loop finishes without a `break`, including when there are zero iterations.

```python
for name in ["Ada", "Grace"]:
    if name.startswith("G"):
        break
else:
    name = None
```

Here the match leaves `name` set to `"Grace"` and skips the `else` block.
