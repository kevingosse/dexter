import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager

from pynput import keyboard
from pynput.keyboard import Controller as KeyboardController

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


class Keyboard:

    def __init__(self, controller: KeyboardController | None = None) -> None:
        self.keys = KeyboardController() if controller is None else controller
        self.held: list[PynputKey] = []
        self.held_lock = threading.Lock()

    def type_text(self, text: str) -> None:
        try:
            self.keys.type(text)
        except KeyboardController.InvalidCharacterException as error:
            index, character = error.args
            raise ValueError(
                f"cannot type {character!r} at position {index}; the {index} characters before it were typed"
            ) from error

    def press_keys(self, keys: Sequence[str]) -> None:
        with self.pressed(keys):
            pass

    @contextmanager
    def pressed(self, keys: Sequence[str]) -> Iterator[None]:
        pressed: list[PynputKey] = []
        try:
            for key in resolve_keys(keys):
                self.keys.press(key)
                with self.held_lock:
                    self.held.append(key)
                pressed.append(key)
            yield
        finally:
            self.release_keys(pressed)

    def release_held(self) -> None:
        with self.held_lock:
            held = list(self.held)
        self.release_keys(held)

    def release_keys(self, keys: list[PynputKey]) -> None:
        with ExitStack() as releases:
            for key in keys:
                releases.callback(self.release_key, key)

    def release_key(self, key: PynputKey) -> None:
        self.keys.release(key)
        with self.held_lock:
            if key in self.held:
                self.held.remove(key)
