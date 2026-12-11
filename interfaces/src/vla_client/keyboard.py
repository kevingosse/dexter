from collections.abc import Sequence

from pynput import keyboard

PynputKey = keyboard.Key | keyboard.KeyCode


def resolve_key(name: str) -> PynputKey:
    if name in keyboard.Key.__members__:
        return keyboard.Key[name]
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"unknown key {name!r}; use a pynput Key name or one character")


def resolve_keys(names: Sequence[str]) -> list[PynputKey]:
    if not names:
        raise ValueError("no keys given")
    return [resolve_key(name) for name in names]

