# Lists, tuples, dictionaries, and sets

## Lists, aliasing, and copies

Lists are mutable, ordered collections. `append(value)` adds a single item and returns `None`. `extend(values)` iterates over its argument and adds each item separately.

When `second = first` and `first` is a list, both names refer to the same list. A write through either name is visible through the other. Use `first.copy()` to copy the outer list. This is a shallow copy, so nested mutable objects are still shared.

```python
first = [[1], [2]]
second = first.copy()
second[0].append(3)
assert first == [[1, 3], [2]]
```

## Tuples and unpacking

A tuple has a fixed sequence of positions. The comma makes a one-item tuple, as in `(10,)`. Unpacking assigns positions to names. `x, y = (10, 20)` binds `x` to `10` and `y` to `20`.

## Dictionaries and missing keys

A dictionary maps hashable keys to values. Indexing with `grades["Ada"]` raises `KeyError` if `"Ada"` is absent. `grades.get("Ada", 0)` returns the default `0` if the key is absent and leaves the dictionary untouched. Use `for name, score in grades.items():` to iterate over key-value pairs.

## Sets and membership

A set stores distinct hashable elements. `set([2, 1, 2])` contains `1` and `2`. Use `set()` for an empty set. The empty literal `{}` creates a dictionary. With sets `a` and `b`, `a & b` computes their intersection and `a | b` computes their union.
