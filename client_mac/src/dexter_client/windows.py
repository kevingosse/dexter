"""The Windows side of the Dexter-1 client: act's own mouse input, and the watch on the user's mouse."""

import ctypes
import threading
import time
from collections.abc import Callable
from ctypes import wintypes

from dexter_client.config import (
    DRAG_HOLD_S,
    DRAG_STEP_S,
    MAX_CLICK_COUNT,
    START_TIMEOUT_S,
    STOP_JOIN_S,
)
from dexter_client.mouse import ButtonName, drag_path
from vla_client.config import INJECTED_MARKER
from vla_client.screen import ScreenPoint
from vla_client.windows import Pointer, win32


class WindowsMouse:
    def __init__(self, pointer: Pointer | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.pointer = Pointer() if pointer is None else pointer
        self.sleep = sleep

    def move(self, to: ScreenPoint) -> None:
        self.pointer.move(to)

    def click(self, at: ScreenPoint, button: ButtonName, count: int) -> None:
        if not 1 <= count <= MAX_CLICK_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_CLICK_COUNT}")
        self.pointer.clicks(at, button, count)

    def drag(self, start: ScreenPoint, end: ScreenPoint) -> None:
        self.pointer.move(start)
        self.pointer.press(start, "left", True)
        last = start
        try:
            self.sleep(DRAG_HOLD_S)
            for point in drag_path(start, end):
                self.pointer.move(point)
                last = point
                self.sleep(DRAG_STEP_S)
        finally:
            self.pointer.press(last, "left", False)


def from_user(extra_info: int) -> bool:
    return extra_info != INJECTED_MARKER


class WindowsUserMouse:
    """Tells the user's mouse from the model's with a low-level mouse hook.

    Every event this client injects carries INJECTED_MARKER, so an event without it is the user's, as on macOS an
    event from another process is. Windows calls the hook on the thread that set it, from that thread's message loop.
    """

    def __init__(self, on_user_mouse: Callable[[float], None]) -> None:
        self.on_user_mouse = on_user_mouse
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.hook: int | None = None
        self.error: str | None = None
        self.thread_id: int | None = None
        self.stopped = False
        self.callback = win32.HOOKPROC(self.seen)
        self.thread = threading.Thread(target=self.run, name="user-mouse", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(START_TIMEOUT_S):
            raise RuntimeError(f"the mouse watch did not start within {START_TIMEOUT_S:g} s")
        if self.hook is None:
            raise RuntimeError(
                f"Windows refused the mouse hook that tells the user's mouse from the model's: {self.error}"
            )

    def run(self) -> None:
        message = wintypes.MSG()
        win32.user32.PeekMessageW(ctypes.byref(message), None, 0, 0, win32.PM_NOREMOVE)
        hook = win32.user32.SetWindowsHookExW(
            win32.WH_MOUSE_LL, self.callback, win32.kernel32.GetModuleHandleW(None), 0
        )
        with self.lock:
            self.thread_id = win32.kernel32.GetCurrentThreadId()
            self.hook = hook or None
            self.error = None if hook else str(win32.last_error("SetWindowsHookExW"))
            stopped = self.stopped
        self.ready.set()
        if not hook:
            return
        try:
            while not stopped and win32.user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                pass
        finally:
            win32.user32.UnhookWindowsHookEx(hook)

    def seen(self, code: int, kind: int, data: int) -> int:
        try:
            if code == win32.HC_ACTION:
                event = ctypes.cast(data, ctypes.POINTER(win32.MSLLHOOKSTRUCT)).contents
                if from_user(event.dwExtraInfo):
                    self.on_user_mouse(time.monotonic())
        finally:
            result = win32.user32.CallNextHookEx(None, code, kind, data)
        return result

    def stop(self) -> None:
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            thread_id = self.thread_id
        if thread_id is not None:
            win32.user32.PostThreadMessageW(thread_id, win32.WM_QUIT, 0, 0)
        if self.thread.is_alive():
            self.thread.join(STOP_JOIN_S)
            if self.thread.is_alive():
                raise RuntimeError(f"the mouse watch did not stop within {STOP_JOIN_S:g} s")
