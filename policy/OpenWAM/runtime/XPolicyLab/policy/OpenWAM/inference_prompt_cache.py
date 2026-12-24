"""Inference-only bounded LRU, with no tensor or model-runtime dependency.

Install on an already built native engine as
``engine._prompt_embed_cache = BoundedPromptEmbedCache(maxsize=64)``.
Values are retained and returned by reference: embeddings are not copied,
cast, moved or recomputed by this cache. Training/native source is unchanged.
Composition avoids the pinned OrderedDict subclass's eviction re-entry into
its overridden ``__getitem__`` after an item has already been removed.
"""
from collections import OrderedDict
from collections.abc import MutableMapping


class BoundedPromptEmbedCache(MutableMapping):
    """Prompt -> embedding LRU, using the same hit/set ordering as upstream."""

    def __init__(self, maxsize=64):
        if type(maxsize) is not int or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._entries = OrderedDict()

    def __getitem__(self, key):
        value = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)

    def __delitem__(self, key):
        del self._entries[key]

    def __iter__(self):
        # Mapping consumers may read each value (updating LRU) while iterating.
        return iter(tuple(self._entries))

    def __len__(self):
        return len(self._entries)

    def __contains__(self, key):
        return key in self._entries

    def keys(self):
        return tuple(self._entries)

    def items(self):
        return self._entries.items()

    def values(self):
        return self._entries.values()

    def clear(self):
        self._entries.clear()

    def popitem(self, last=True):
        return self._entries.popitem(last=last)

    def move_to_end(self, key, last=True):
        self._entries.move_to_end(key, last=last)
