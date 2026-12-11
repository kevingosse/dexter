"""The Windows keyboard: text goes in as characters, and shortcuts as keys.

Text goes in as UTF-16 characters (KEYEVENTF_UNICODE), not as keys. The app in front turns a key into a
character with its own keyboard layout, which need not be this process's: the key that types "1" with a US
layout types "&" with French AZERTY. A character arrives as itself whatever the layout and the Caps Lock
state. Line breaks and tabs go as the Enter and Tab keys, since apps act on those keys.

A shortcut names keys, and Windows apps match shortcuts by virtual-key code. So a letter, a digit or an
unshifted US punctuation mark is the key that types it on a US keyboard, in every layout: ["ctrl", "1"] is
the 1 key, which AZERTY labels "&", and ["ctrl", "/"] is the key that AZERTY labels ":". A capital letter is
the same key as its small letter; name shift to hold it. Other characters go through pynput, which picks the
key that types them with this process's layout.
"""

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager

from pynput import keyboard
from pynput.keyboard import Controller as KeyboardController

from vla_client.config import INJECTED_MARKER
from vla_client.keyboard import PynputKey
from vla_client.keyboard import resolve_key as resolve_pynput_key
from vla_client.windows import win32

US_KEYS = {
    **{letter: ord(letter.upper()) for letter in "abcdefghijklmnopqrstuvwxyz"},
    **{digit: ord(digit) for digit in "0123456789"},
    " ": 0x20,
    ";": 0xBA,
    "=": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}
KEYED_CHARACTERS = {"\n": win32.VK_RETURN, "\t": win32.VK_TAB}


def resolve_key(name: str) -> PynputKey:
    if len(name) == 1 and name.lower() in US_KEYS:
        return keyboard.KeyCode.from_vk(US_KEYS[name.lower()])
    return resolve_pynput_key(name)


def resolve_keys(names: Sequence[str]) -> list[PynputKey]:
    if not names:
        raise ValueError("no keys given")
    return [resolve_key(name) for name in names]


def key_input(vk: int, scan: int, flags: int) -> win32.INPUT:
    event = win32.INPUT(type=win32.INPUT_KEYBOARD)
    event.union.ki = win32.KEYBDINPUT(vk, scan, flags, 0, INJECTED_MARKER)
    return event


def character_inputs(character: str) -> list[win32.INPUT]:
    """The presses and releases that put one character into the app in front.

    A character beyond the Basic Multilingual Plane is two UTF-16 units, pressed in order, then released.
    """
    vk = KEYED_CHARACTERS.get(character)
    if vk is not None:
        scan = win32.user32.MapVirtualKeyW(vk, win32.MAPVK_VK_TO_VSC)
        return [key_input(vk, scan, 0), key_input(vk, scan, win32.KEYEVENTF_KEYUP)]
    encoded = character.encode("utf-16-le", "surrogatepass")
    units = [int.from_bytes(encoded[at : at + 2], "little") for at in range(0, len(encoded), 2)]
    return [
        *(key_input(0, unit, win32.KEYEVENTF_UNICODE) for unit in units),
        *(key_input(0, unit, win32.KEYEVENTF_UNICODE | win32.KEYEVENTF_KEYUP) for unit in units),
    ]


def text_characters(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


class Keyboard:

    def __init__(
        self,
        controller: KeyboardController | None = None,
        send: Callable[[Sequence[win32.INPUT]], None] = win32.send_inputs,
    ) -> None:
        self.keys = KeyboardController() if controller is None else controller
        self.send = send
        self.held: list[PynputKey] = []
        self.held_lock = threading.Lock()

    def type_text(self, text: str) -> None:
        for index, character in enumerate(text_characters(text)):
            try:
                self.send(character_inputs(character))
            except OSError as error:
                raise OSError(
                    f"cannot type {character!r} at position {index}; the {index} characters before it were typed: {error}"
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
