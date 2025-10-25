
from __future__ import annotations
try:
    from openfilter import Filter, Pipeline  # type: ignore
    HAVE_OF = True
except Exception:
    HAVE_OF = False
    class Filter:
        def __init__(self, name=None): self.name = name or self.__class__.__name__
        def __call__(self, x): return x
    class Pipeline:
        def __init__(self, nodes=None): self.nodes = nodes or []
        def add(self, n): self.nodes.append(n)
        def run_once(self, x):
            for n in self.nodes: x = n(x)
            return x
        def __repr__(self): return f"Pipeline({[n.__class__.__name__ for n in self.nodes]})"
__all__ = ["Filter","Pipeline","HAVE_OF"]
