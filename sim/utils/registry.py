"""Named entries shared by simulator catalogs and factory dispatch."""

from collections.abc import Callable


class Registry[T](dict[str, T]):
    """An ordered name lookup with decorator support for aliases."""

    def add(self, name: str, value: T) -> None:
        self[name] = value

    def register(self, *names: str) -> Callable[[T], T]:
        def decorate(value: T) -> T:
            for name in names:
                self.add(name, value)
            return value

        return decorate

    def require(self, name: str, kind: str) -> T:
        try:
            return self[name]
        except KeyError:
            raise ValueError(f"Unknown {kind} {name!r}; choose from {sorted(self)}") from None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self)
