"""The Windows desktop: Win32 windows and input, and Windows.Graphics.Capture frames.

Dexter-1 was trained on macOS frames taken at point resolution, so the Windows client speaks points too:
a display's physical pixels divided by its own scale (its DPI over 96). A display at 200% that is
3840x2560 pixels is 1920x1280 points. Each display's points start at its physical origin, so displays
never overlap in points even when their scales differ. The process is per-monitor DPI aware, so every
Win32 call here reads and writes physical pixels, and only this module converts.
"""

import ctypes
from ctypes import wintypes
import io
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from windows_capture import WindowsCapture

from vla_client.config import (
    INJECTED_MARKER,
    STREAM_FPS,
    WGC_FIRST_FRAME_TIMEOUT_S,
)
from vla_client.keyboard import Keyboard
from vla_client.screen import (
    JPEG_QUALITY,
    CaptureLost,
    FrameSlot,
    MouseCommand,
    NotStarted,
    PixelFrameSource,
    ScreenPoint,
    ScreenStream,
    StreamEndedBySystem,
    StreamFrame,
    WindowInfo,
    crop_pixels,
    sizeable,
)
from vla_client.windows import win32
from vla_protocol import Rect

log = logging.getLogger(__name__)

SHELL_WINDOW_CLASSES = frozenset({"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"})


def ensure_per_monitor_dpi() -> None:
    if win32.user32.SetProcessDpiAwarenessContext(win32.DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
        return
    awareness = win32.user32.GetAwarenessFromDpiAwarenessContext(win32.user32.GetThreadDpiAwarenessContext())
    if awareness != win32.DPI_AWARENESS_PER_MONITOR_AWARE:
        raise RuntimeError(
            f"this process has DPI awareness {awareness}, not per-monitor awareness, "
            "so Windows would scale the coordinates it reports; start the client in a fresh process"
        )


@dataclass(frozen=True)
class Monitor:
    index: int
    physical: Rect
    scale: float
    primary: bool

    @property
    def points(self) -> Rect:
        return Rect(
            self.physical.x,
            self.physical.y,
            round(self.physical.w / self.scale),
            round(self.physical.h / self.scale),
        )

    def holds_physical(self, x: int, y: int) -> bool:
        return contains(self.physical, x, y)

    def holds_point(self, point: ScreenPoint) -> bool:
        return contains(self.points, point.x, point.y)

    def to_physical(self, point: ScreenPoint) -> tuple[int, int]:
        return (
            self.physical.x + math.floor((point.x - self.physical.x + 0.5) * self.scale),
            self.physical.y + math.floor((point.y - self.physical.y + 0.5) * self.scale),
        )

    def to_point(self, x: int, y: int) -> ScreenPoint:
        return ScreenPoint(
            self.physical.x + math.floor((x - self.physical.x + 0.5) / self.scale),
            self.physical.y + math.floor((y - self.physical.y + 0.5) / self.scale),
        )

    def edge_x(self, x: int) -> int:
        return self.physical.x + round((x - self.physical.x) / self.scale)

    def edge_y(self, y: int) -> int:
        return self.physical.y + round((y - self.physical.y) / self.scale)

    def rect_to_points(self, rect: Rect) -> Rect:
        left, top = self.edge_x(rect.x), self.edge_y(rect.y)
        return Rect(left, top, self.edge_x(rect.x + rect.w) - left, self.edge_y(rect.y + rect.h) - top)


def contains(rect: Rect, x: int, y: int) -> bool:
    return rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h


def distance_squared(rect: Rect, x: int, y: int) -> int:
    dx = max(rect.x - x, 0, x - (rect.x + rect.w - 1))
    dy = max(rect.y - y, 0, y - (rect.y + rect.h - 1))
    return dx * dx + dy * dy


def overlap(a: Rect, b: Rect) -> int:
    width = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    height = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return max(width, 0) * max(height, 0)


@dataclass(frozen=True)
class Layout:
    monitors: tuple[Monitor, ...]

    @property
    def displays(self) -> tuple[Rect, ...]:
        return tuple(monitor.points for monitor in self.monitors)

    @property
    def virtual(self) -> Rect:
        left = min(m.physical.x for m in self.monitors)
        top = min(m.physical.y for m in self.monitors)
        right = max(m.physical.x + m.physical.w for m in self.monitors)
        bottom = max(m.physical.y + m.physical.h for m in self.monitors)
        return Rect(left, top, right - left, bottom - top)

    def at_point(self, point: ScreenPoint) -> Monitor:
        for monitor in self.monitors:
            if monitor.holds_point(point):
                return monitor
        return min(self.monitors, key=lambda m: distance_squared(m.points, point.x, point.y))

    def at_physical(self, x: int, y: int) -> Monitor:
        for monitor in self.monitors:
            if monitor.holds_physical(x, y):
                return monitor
        return min(self.monitors, key=lambda m: distance_squared(m.physical, x, y))

    def showing(self, display: Rect) -> Monitor:
        for monitor in self.monitors:
            if monitor.points == display:
                return monitor
        shown = ", ".join(str(monitor.points) for monitor in self.monitors)
        raise CaptureLost(f"screen capture lost: no display is {display} any more; the displays are {shown}")

    def to_physical(self, point: ScreenPoint) -> tuple[int, int]:
        return self.at_point(point).to_physical(point)

    def to_point(self, x: int, y: int) -> ScreenPoint:
        return self.at_physical(x, y).to_point(x, y)

    def rect_to_points(self, rect: Rect) -> Rect | None:
        monitor = max(self.monitors, key=lambda m: overlap(m.physical, rect))
        return monitor.rect_to_points(rect) if overlap(monitor.physical, rect) else None

    def absolute(self, point: ScreenPoint) -> tuple[int, int]:
        x, y = self.to_physical(point)
        virtual = self.virtual
        return absolute_axis(x - virtual.x, virtual.w), absolute_axis(y - virtual.y, virtual.h)


def absolute_axis(offset: int, span: int) -> int:
    return min(max(-(-offset * win32.ABSOLUTE_SPAN // span), 0), win32.ABSOLUTE_SPAN - 1)


def read_layout() -> Layout:
    handles: list[int] = []

    def collect(handle, _dc, _rect, _data) -> bool:
        handles.append(handle)
        return True

    if not win32.user32.EnumDisplayMonitors(None, None, win32.MONITORENUMPROC(collect), 0):
        raise win32.last_error("EnumDisplayMonitors")
    monitors = [read_monitor(index, handle) for index, handle in enumerate(handles, start=1)]
    if not monitors:
        raise RuntimeError("Windows lists no display")
    return Layout(tuple(sorted(monitors, key=lambda monitor: not monitor.primary)))


def read_monitor(index: int, handle: int) -> Monitor:
    info = win32.MONITORINFO(cbSize=ctypes.sizeof(win32.MONITORINFO))
    if not win32.user32.GetMonitorInfoW(handle, ctypes.byref(info)):
        raise win32.last_error("GetMonitorInfoW")
    dpi_x, dpi_y = ctypes.c_uint(), ctypes.c_uint()
    result = win32.shcore.GetDpiForMonitor(handle, win32.MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
    if result != 0:
        raise OSError(result, f"GetDpiForMonitor failed with HRESULT {result & 0xFFFFFFFF:#010x}")
    bounds = info.rcMonitor
    physical = Rect(bounds.left, bounds.top, bounds.right - bounds.left, bounds.bottom - bounds.top)
    primary = bool(info.dwFlags & win32.MONITORINFOF_PRIMARY)
    return Monitor(index, physical, dpi_x.value / win32.BASE_DPI, primary)


def mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> win32.INPUT:
    event = win32.INPUT(type=win32.INPUT_MOUSE)
    event.union.mi = win32.MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, INJECTED_MARKER)
    return event


MOVE_FLAGS = win32.MOUSEEVENTF_MOVE | win32.MOUSEEVENTF_ABSOLUTE | win32.MOUSEEVENTF_VIRTUALDESK
BUTTON_FLAGS = {
    ("left", True): win32.MOUSEEVENTF_LEFTDOWN,
    ("left", False): win32.MOUSEEVENTF_LEFTUP,
    ("right", True): win32.MOUSEEVENTF_RIGHTDOWN,
    ("right", False): win32.MOUSEEVENTF_RIGHTUP,
}


def move_input(layout: Layout, point: ScreenPoint, flags: int = 0) -> win32.INPUT:
    return mouse_input(MOVE_FLAGS | flags, *layout.absolute(point))


def wheel_input(ticks: int, lines_per_notch: int) -> win32.INPUT:
    return mouse_input(win32.MOUSEEVENTF_WHEEL, data=round(ticks * win32.WHEEL_DELTA / lines_per_notch))


def send_inputs(inputs: Sequence[win32.INPUT]) -> None:
    batch = (win32.INPUT * len(inputs))(*inputs)
    sent = win32.user32.SendInput(len(inputs), batch, ctypes.sizeof(win32.INPUT))
    if sent != len(inputs):
        raise win32.last_error(f"SendInput sent {sent} of {len(inputs)} events and")


def wheel_lines() -> int:
    lines = ctypes.c_uint()
    if not win32.user32.SystemParametersInfoW(win32.SPI_GETWHEELSCROLLLINES, 0, ctypes.byref(lines), 0):
        return win32.DEFAULT_WHEEL_LINES
    if lines.value == 0 or lines.value == win32.WHEEL_PAGESCROLL:
        return win32.DEFAULT_WHEEL_LINES
    return lines.value


def cursor_physical() -> tuple[int, int]:
    point = wintypes.POINT()
    if not win32.user32.GetCursorPos(ctypes.byref(point)):
        raise win32.last_error("GetCursorPos")
    return point.x, point.y


class Pointer:

    def __init__(
        self,
        layout: Callable[[], Layout] = read_layout,
        send: Callable[[Sequence[win32.INPUT]], None] = send_inputs,
        lines_per_notch: Callable[[], int] = wheel_lines,
    ) -> None:
        self.layout = layout
        self.send = send
        self.lines_per_notch = lines_per_notch

    def move(self, point: ScreenPoint) -> None:
        self.send([move_input(self.layout(), point)])

    def press(self, point: ScreenPoint, button: str, down: bool) -> None:
        self.send([move_input(self.layout(), point, BUTTON_FLAGS[button, down])])

    def clicks(self, point: ScreenPoint, button: str, count: int) -> None:
        layout = self.layout()
        events = [move_input(layout, point)]
        for _ in range(count):
            events += [move_input(layout, point, BUTTON_FLAGS[button, True])]
            events += [move_input(layout, point, BUTTON_FLAGS[button, False])]
        self.send(events)

    def scroll(self, point: ScreenPoint, ticks: int) -> None:
        self.send([move_input(self.layout(), point), wheel_input(ticks, self.lines_per_notch())])

    def position(self) -> ScreenPoint:
        return self.layout().to_point(*cursor_physical())


def window_text(handle: int) -> str:
    length = win32.user32.GetWindowTextLengthW(handle)
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    win32.user32.GetWindowTextW(handle, buffer, length + 1)
    return buffer.value


def window_class(handle: int) -> str:
    buffer = ctypes.create_unicode_buffer(win32.CLASS_NAME_CHARS)
    win32.user32.GetClassNameW(handle, buffer, win32.CLASS_NAME_CHARS)
    return buffer.value


def cloaked(handle: int) -> bool:
    value = ctypes.c_uint()
    result = win32.dwmapi.DwmGetWindowAttribute(
        handle, win32.DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value)
    )
    return result == 0 and value.value != 0


def frame_bounds(handle: int) -> Rect | None:
    bounds = wintypes.RECT()
    result = win32.dwmapi.DwmGetWindowAttribute(
        handle, win32.DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(bounds), ctypes.sizeof(bounds)
    )
    if result != 0 and not win32.user32.GetWindowRect(handle, ctypes.byref(bounds)):
        return None
    return Rect(bounds.left, bounds.top, bounds.right - bounds.left, bounds.bottom - bounds.top)


def process_name(handle: int) -> str:
    pid = wintypes.DWORD()
    win32.user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    process = win32.kernel32.OpenProcess(win32.PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not process:
        return f"process {pid.value}"
    try:
        size = wintypes.DWORD(win32.MAX_PATH_CHARS)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not win32.kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size)):
            return f"process {pid.value}"
        return Path(buffer.value).stem
    finally:
        win32.kernel32.CloseHandle(process)


def app_window(handle: int) -> bool:
    if not win32.user32.IsWindowVisible(handle) or win32.user32.IsIconic(handle):
        return False
    style = win32.user32.GetWindowLongPtrW(handle, win32.GWL_EXSTYLE)
    if style & (win32.WS_EX_TOOLWINDOW | win32.WS_EX_NOACTIVATE):
        return False
    if cloaked(handle) or window_class(handle) in SHELL_WINDOW_CLASSES:
        return False
    return bool(window_text(handle))


def top_level_windows() -> list[int]:
    handles: list[int] = []

    def collect(handle, _data) -> bool:
        handles.append(handle)
        return True

    if not win32.user32.EnumWindows(win32.WNDENUMPROC(collect), 0):
        raise win32.last_error("EnumWindows")
    return handles


class WindowsDesktop:

    def __init__(
        self,
        pointer: Pointer | None = None,
        keyboard: Keyboard | None = None,
        layout: Callable[[], Layout] = read_layout,
    ) -> None:
        ensure_per_monitor_dpi()
        self.layout = layout
        self.pointer = Pointer(layout) if pointer is None else pointer
        self.keyboard = Keyboard() if keyboard is None else keyboard
        self.left_down = False
        self.right_down = False
        self.last_commanded_point: ScreenPoint | None = None

    def display_rects(self) -> tuple[Rect, ...]:
        return self.layout().displays

    def list_windows(self) -> tuple[WindowInfo, ...]:
        layout = self.layout()
        found: list[WindowInfo] = []
        for handle in top_level_windows():
            if not app_window(handle):
                continue
            bounds = frame_bounds(handle)
            rect = None if bounds is None else layout.rect_to_points(bounds)
            if rect is not None:
                found.append(WindowInfo(int(handle), process_name(handle), window_text(handle), rect))
        return sizeable(found)

    def position(self) -> ScreenPoint:
        return self.pointer.position()

    def apply(self, command: MouseCommand) -> None:
        self.last_commanded_point = command.position
        self.pointer.move(command.position)
        if command.left_down != self.left_down:
            self.pointer.press(command.position, "left", command.left_down)
            self.left_down = command.left_down
        if command.right_down != self.right_down:
            self.pointer.press(command.position, "right", command.right_down)
            self.right_down = command.right_down
        if command.scroll_ticks:
            self.pointer.scroll(command.position, command.scroll_ticks)

    def commanded_point(self) -> ScreenPoint:
        if self.last_commanded_point is None:
            raise RuntimeError("a button edge or scroll needs a commanded point first")
        return self.last_commanded_point

    def release_all(self) -> None:
        if self.left_down:
            self.pointer.press(self.commanded_point(), "left", False)
            self.left_down = False
        if self.right_down:
            self.pointer.press(self.commanded_point(), "right", False)
            self.right_down = False
        self.keyboard.release_held()

    def type_text(self, text: str) -> None:
        self.keyboard.type_text(text)

    def press_keys(self, keys: Sequence[str]) -> None:
        self.keyboard.press_keys(keys)

    @contextmanager
    def pressed(self, keys: Sequence[str]) -> Iterator[None]:
        with self.keyboard.pressed(keys):
            yield


def to_point_pixels(bgra: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if bgra.shape[1] != width or bgra.shape[0] != height:
        bgra = cv2.resize(bgra, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)


def capture_options(fps: float) -> list[dict[str, Any]]:
    interval_ms = max(1, math.floor(1000 / fps))
    return [
        {"draw_border": False, "minimum_update_interval": interval_ms},
        {"draw_border": False},
        {},
    ]


def open_capture(monitor_index: int, options: dict[str, Any]) -> WindowsCapture:
    return WindowsCapture(cursor_capture=True, monitor_index=monitor_index, **options)


class WgcStream(ScreenStream):

    def __init__(
        self,
        fps: float = STREAM_FPS,
        layout: Callable[[], Layout] = read_layout,
        capture: Callable[[int, dict[str, Any]], Any] = open_capture,
        first_frame_timeout_s: float = WGC_FIRST_FRAME_TIMEOUT_S,
    ) -> None:
        self.fps = fps
        self.layout = layout
        self.capture = capture
        self.first_frame_timeout_s = first_frame_timeout_s
        self.lock = threading.Lock()
        self.slot: FrameSlot | NotStarted = NotStarted()
        self.control: Any = None

    def start(self, display: Rect) -> None:
        with self.lock:
            if self.control is not None:
                raise RuntimeError("screen capture is already started")
        ensure_per_monitor_dpi()
        monitor = self.layout().showing(display)
        slot = FrameSlot(display)
        problems: list[str] = []
        for options in capture_options(self.fps):
            try:
                control = self.start_capture(monitor, slot, options)
            except Exception as error:  # noqa: BLE001
                problems.append(f"{options or 'defaults'}: {type(error).__name__}: {error}")
                log.warning("Windows.Graphics.Capture did not start with %s: %s", options, error)
                slot = FrameSlot(display)
                continue
            with self.lock:
                self.slot, self.control = slot, control
            return
        raise CaptureLost(f"screen capture lost: Windows.Graphics.Capture did not start ({'; '.join(problems)})")

    def start_capture(self, monitor: Monitor, slot: FrameSlot, options: dict[str, Any]) -> Any:
        capture = self.capture(monitor.index, options)
        size = (monitor.points.w, monitor.points.h)
        expected = (monitor.physical.w, monitor.physical.h)

        def on_frame_arrived(frame, control) -> None:
            if (frame.width, frame.height) != expected:
                slot.fail(StreamEndedBySystem(f"the display is now {frame.width}x{frame.height} pixels, not {expected[0]}x{expected[1]}"))
                control.stop()
                return
            try:
                slot.put(to_point_pixels(frame.frame_buffer, size), time.monotonic())
            except Exception as error:  # noqa: BLE001
                slot.fail(error)
                control.stop()

        def on_closed() -> None:
            slot.fail(StreamEndedBySystem("Windows closed the screen capture"))

        capture.event(on_frame_arrived)
        capture.event(on_closed)
        control = capture.start_free_threaded()
        try:
            slot.wait_for_first(self.first_frame_timeout_s)
        except BaseException:
            control.stop()
            raise
        return control

    def latest(self) -> StreamFrame:
        with self.lock:
            slot = self.slot
        try:
            return slot.get()
        except RuntimeError as error:
            if isinstance(slot, NotStarted):
                raise
            raise CaptureLost(f"screen capture lost: {error.__cause__ or error}") from error

    def stop(self) -> None:
        with self.lock:
            control, self.control = self.control, None
            self.slot = NotStarted()
        if control is not None:
            control.stop()


def encode_rgb(rgb: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class WgcFrameSource(PixelFrameSource):

    def __init__(self, fps: float = STREAM_FPS, quality: int = JPEG_QUALITY, stream: ScreenStream | None = None) -> None:
        super().__init__(WgcStream(fps) if stream is None else stream, quality)

    def newest(self, rect: Rect) -> bytes:
        return encode_rgb(crop_pixels(self.stream.latest(), rect), self.quality)
