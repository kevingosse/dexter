import ctypes
import io
import sys

import numpy as np
import pytest
from PIL import Image
from pynput.keyboard import Key, KeyCode

if sys.platform != "win32":
    pytest.skip("the Windows desktop runs on Windows", allow_module_level=True)

from vla_client.config import INJECTED_MARKER
from vla_client.screen import CaptureLost, MouseCommand, ScreenPoint
from vla_client.windows import (
    Layout,
    Monitor,
    Pointer,
    WgcFrameSource,
    WgcStream,
    WindowsDesktop,
    absolute_axis,
    to_point_pixels,
    win32,
)
from vla_client.windows.keyboard import Keyboard, character_inputs, resolve_key
from vla_protocol import Rect

SCALES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.0)
PRIMARY = Monitor(1, Rect(0, 0, 3840, 2560), 2.0, True)
LEFT = Monitor(2, Rect(-1920, 0, 1920, 1080), 1.0, False)
LAYOUT = Layout((PRIMARY, LEFT))
MOVE = win32.MOUSEEVENTF_MOVE | win32.MOUSEEVENTF_ABSOLUTE | win32.MOUSEEVENTF_VIRTUALDESK


@pytest.mark.parametrize("scale", SCALES)
def test_every_point_maps_to_a_pixel_inside_it_and_back(scale):
    monitor = Monitor(1, Rect(0, 0, 3840, 2160), scale, True)
    points = monitor.points
    for x in range(points.w):
        physical_x, _ = monitor.to_physical(ScreenPoint(x, 0))
        assert 0 <= physical_x < monitor.physical.w
        assert monitor.to_point(physical_x, 0).x == x


@pytest.mark.parametrize("scale", SCALES)
def test_the_monitor_edges_map_to_the_display_edges_so_a_maximized_window_fits(scale):
    monitor = Monitor(1, Rect(0, 0, 3840, 2160), scale, True)
    assert monitor.rect_to_points(monitor.physical) == monitor.points
    work_area = Rect(0, 0, 3840, 2160 - 96)
    fitted = monitor.rect_to_points(work_area)
    assert (fitted.x, fitted.y, fitted.w) == (0, 0, monitor.points.w)
    assert fitted.h <= monitor.points.h


def test_each_display_keeps_its_own_scale_and_its_physical_origin():
    assert LAYOUT.displays == (Rect(0, 0, 1920, 1280), Rect(-1920, 0, 1920, 1080))
    assert LAYOUT.to_physical(ScreenPoint(100, 50)) == (201, 101)
    assert LAYOUT.to_physical(ScreenPoint(-1000, 50)) == (-1000, 50)
    assert LAYOUT.to_point(-1000, 50) == ScreenPoint(-1000, 50)
    assert LAYOUT.to_point(201, 101) == ScreenPoint(100, 50)


def test_a_window_maps_with_the_display_it_mostly_covers():
    assert LAYOUT.rect_to_points(Rect(200, 100, 1000, 800)) == Rect(100, 50, 500, 400)
    assert LAYOUT.rect_to_points(Rect(-1900, 10, 1000, 800)) == Rect(-1900, 10, 1000, 800)
    assert LAYOUT.rect_to_points(Rect(-9000, 0, 100, 100)) is None


def test_a_point_off_every_display_belongs_to_the_nearest_one():
    assert LAYOUT.at_point(ScreenPoint(5000, 10)) == PRIMARY
    assert LAYOUT.at_point(ScreenPoint(-5000, 10)) == LEFT


@pytest.mark.parametrize("span", [1024, 1920, 3840, 11520, 2560 + 1920, 7680 + 3840 + 1366])
def test_the_absolute_coordinate_lands_on_the_same_pixel_after_windows_scales_it_back(span):
    offsets = np.arange(span)
    encoded = np.array([absolute_axis(int(offset), span) for offset in offsets])
    assert (encoded >= 0).all()
    assert (encoded < win32.ABSOLUTE_SPAN).all()
    assert ((encoded * span) >> 16 == offsets).all()


class Recorded:
    def __init__(self) -> None:
        self.batches: list[list[tuple[int, int, int, int, int]]] = []

    def __call__(self, inputs) -> None:
        self.batches.append(
            [(e.type, e.union.mi.dwFlags, e.union.mi.dx, e.union.mi.dy, e.union.mi.mouseData) for e in inputs]
        )
        assert all(e.union.mi.dwExtraInfo == INJECTED_MARKER for e in inputs)

    def flags(self) -> list[int]:
        return [flags for batch in self.batches for _, flags, *_ in batch]


def pointer(sent: Recorded, lines: int = 3) -> Pointer:
    return Pointer(lambda: LAYOUT, sent, lambda: lines)


def test_a_move_is_one_absolute_event_on_the_virtual_desktop():
    sent = Recorded()
    pointer(sent).move(ScreenPoint(100, 50))
    [[(kind, flags, dx, dy, _)]] = sent.batches
    virtual = LAYOUT.virtual
    assert (kind, flags) == (win32.INPUT_MOUSE, MOVE)
    assert ((dx * virtual.w) >> 16, (dy * virtual.h) >> 16) == (201 - virtual.x, 101 - virtual.y)


def test_a_double_click_is_one_batch_so_windows_times_it_as_a_double_click():
    sent = Recorded()
    pointer(sent).clicks(ScreenPoint(10, 10), "left", 2)
    down, up = MOVE | win32.MOUSEEVENTF_LEFTDOWN, MOVE | win32.MOUSEEVENTF_LEFTUP
    assert len(sent.batches) == 1
    assert sent.flags() == [MOVE, down, up, down, up]


@pytest.mark.parametrize(("ticks", "lines", "data"), [(1, 3, 40), (-2, 3, -80), (3, 1, 360), (1, 6, 20)])
def test_a_scroll_tick_is_one_line_like_a_macos_line_event(ticks, lines, data):
    sent = Recorded()
    pointer(sent, lines).scroll(ScreenPoint(10, 10), ticks)
    [[move, (_, flags, _, _, raw)]] = sent.batches
    assert move[1] == MOVE
    assert flags == win32.MOUSEEVENTF_WHEEL
    assert ctypes.c_int32(raw).value == data


class FakeKeyboard:
    def __init__(self) -> None:
        self.released = 0

    def release_held(self) -> None:
        self.released += 1


def test_the_desktop_sends_button_edges_and_releases_what_it_holds():
    sent = Recorded()
    keys = FakeKeyboard()
    desktop = WindowsDesktop(pointer(sent), keys, lambda: LAYOUT)
    desktop.apply(MouseCommand(ScreenPoint(10, 10), True, False, 0))
    desktop.apply(MouseCommand(ScreenPoint(20, 10), True, False, 0))
    desktop.release_all()
    left_down, left_up = MOVE | win32.MOUSEEVENTF_LEFTDOWN, MOVE | win32.MOUSEEVENTF_LEFTUP
    assert sent.flags() == [MOVE, left_down, MOVE, left_up]
    assert sent.batches[-1][0][2:4] == sent.batches[-2][0][2:4]
    assert keys.released == 1
    assert desktop.display_rects() == LAYOUT.displays


UNICODE, KEYUP = win32.KEYEVENTF_UNICODE, win32.KEYEVENTF_KEYUP


class SentKeys:
    def __init__(self, fail_at: int | None = None) -> None:
        self.batches: list[list[tuple[int, int, int]]] = []
        self.fail_at = fail_at

    def __call__(self, inputs) -> None:
        if len(self.batches) == self.fail_at:
            raise OSError(5, "SendInput failed")
        assert all(e.type == win32.INPUT_KEYBOARD for e in inputs)
        assert all(e.union.ki.dwExtraInfo == INJECTED_MARKER for e in inputs)
        self.batches.append([(e.union.ki.wVk, e.union.ki.wScan, e.union.ki.dwFlags) for e in inputs])


class PressedKeys:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def press(self, key) -> None:
        self.events.append(("press", key))

    def release(self, key) -> None:
        self.events.append(("release", key))


def test_text_goes_in_as_characters_not_as_keys_of_some_layout():
    sent = SentKeys()
    Keyboard(PressedKeys(), sent).type_text("a1&\u00e9 A")
    assert sent.batches == [[(0, ord(c), UNICODE), (0, ord(c), UNICODE | KEYUP)] for c in "a1&\u00e9 A"]


def test_a_character_beyond_the_basic_plane_is_both_surrogates_pressed_then_released():
    events = [(e.union.ki.wVk, e.union.ki.wScan, e.union.ki.dwFlags) for e in character_inputs("\U0001F600")]
    assert events == [(0, 0xD83D, UNICODE), (0, 0xDE00, UNICODE), (0, 0xD83D, UNICODE | KEYUP), (0, 0xDE00, UNICODE | KEYUP)]


def test_line_breaks_and_tabs_are_the_enter_and_tab_keys():
    sent = SentKeys()
    Keyboard(PressedKeys(), sent).type_text("a\r\nb\rc\td")
    assert [batch[0][0] for batch in sent.batches] == [0, win32.VK_RETURN, 0, win32.VK_RETURN, 0, win32.VK_TAB, 0]
    (vk, scan, down), (_, up_scan, up) = sent.batches[1]
    assert scan == up_scan != 0
    assert (down, up) == (0, KEYUP)


def test_a_failed_send_says_how_much_was_typed():
    with pytest.raises(OSError, match="cannot type 'c' at position 2; the 2 characters before it were typed"):
        Keyboard(PressedKeys(), SentKeys(fail_at=2)).type_text("abcd")


@pytest.mark.parametrize(("name", "vk"), [("a", 0x41), ("A", 0x41), ("1", 0x31), ("/", 0xBF), (";", 0xBA), ("=", 0xBB)])
def test_a_character_in_a_shortcut_is_its_us_key_in_every_layout(name, vk):
    assert resolve_key(name) == KeyCode.from_vk(vk)


def test_named_keys_and_other_characters_resolve_as_pynput_does():
    assert resolve_key("ctrl") == Key.ctrl
    assert resolve_key("\u00e9") == KeyCode.from_char("\u00e9")
    with pytest.raises(ValueError, match="unknown key"):
        resolve_key("hyper")


def test_a_shortcut_presses_in_order_and_releases_in_reverse():
    keys = PressedKeys()
    Keyboard(keys, SentKeys()).press_keys(["ctrl", "shift", "t"])
    t = KeyCode.from_vk(0x54)
    assert keys.events == [
        ("press", Key.ctrl), ("press", Key.shift), ("press", t),
        ("release", t), ("release", Key.shift), ("release", Key.ctrl),
    ]  # fmt: skip


def padded_bgra(width: int, height: int, bgr: tuple[int, int, int], pad: int = 16) -> np.ndarray:
    rows = np.zeros((height, width * 4 + pad), dtype=np.uint8)
    view = rows[:, : width * 4].reshape(height, width, 4)
    view[:, :, :3] = bgr
    view[:, :, 3] = 255
    return view


def test_a_padded_physical_frame_becomes_rgb_points():
    frame = padded_bgra(64, 48, (10, 20, 30))
    assert not frame.flags.c_contiguous
    pixels = to_point_pixels(frame, (32, 24))
    assert pixels.shape == (24, 32, 3)
    assert tuple(pixels[5, 5]) == (30, 20, 10)
    same = to_point_pixels(padded_bgra(32, 24, (1, 2, 3)), (32, 24))
    assert tuple(same[0, 0]) == (3, 2, 1)


class FakeFrame:
    def __init__(self, width: int, height: int, bgr=(10, 20, 30)) -> None:
        self.width, self.height = width, height
        self.frame_buffer = padded_bgra(width, height, bgr)


class FakeControl:
    def __init__(self) -> None:
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1


class FakeCapture:
    def __init__(self, frames: list[FakeFrame], fail: Exception | None = None, close: bool = False) -> None:
        self.frames = frames
        self.fail = fail
        self.close = close
        self.handlers: dict[str, object] = {}
        self.control = FakeControl()

    def event(self, handler):
        self.handlers[handler.__name__] = handler
        return handler

    def start_free_threaded(self) -> FakeControl:
        if self.fail is not None:
            raise self.fail
        for frame in self.frames:
            self.arrive(frame)
        if self.close:
            self.handlers["on_closed"]()
        return self.control

    def arrive(self, frame: FakeFrame) -> FakeControl:
        control = FakeControl()
        self.handlers["on_frame_arrived"](frame, control)
        return control


MONITOR = Monitor(1, Rect(0, 0, 64, 48), 2.0, True)
SMALL = Layout((MONITOR,))


def stream_with(*captures: FakeCapture) -> tuple[WgcStream, list[dict]]:
    tried: list[dict] = []
    queue = list(captures)

    def open_capture(index: int, options: dict):
        assert index == MONITOR.index
        tried.append(options)
        return queue.pop(0)

    return WgcStream(30.0, lambda: SMALL, open_capture, first_frame_timeout_s=0.2), tried


def test_the_stream_holds_the_newest_frame_in_points():
    capture = FakeCapture([FakeFrame(64, 48, (1, 1, 1)), FakeFrame(64, 48, (10, 20, 30))])
    stream, tried = stream_with(capture)
    stream.start(MONITOR.points)
    frame = stream.latest()
    assert frame.pixels.shape == (24, 32, 3)
    assert frame.number == 2
    assert tuple(frame.pixels[0, 0]) == (30, 20, 10)
    assert tried[0] == {"draw_border": False, "minimum_update_interval": 33}
    stream.stop()
    assert capture.control.stopped == 1
    with pytest.raises(RuntimeError, match="not started"):
        stream.latest()


def test_the_stream_drops_options_this_windows_refuses():
    refused = FakeCapture([], fail=RuntimeError("Failed to set border"))
    working = FakeCapture([FakeFrame(64, 48)])
    stream, tried = stream_with(refused, working)
    stream.start(MONITOR.points)
    assert tried == [{"draw_border": False, "minimum_update_interval": 33}, {"draw_border": False}]
    assert stream.latest().number == 1


def test_a_stream_that_never_sends_a_frame_is_lost():
    stream, _ = stream_with(FakeCapture([]), FakeCapture([]), FakeCapture([]))
    with pytest.raises(CaptureLost, match="did not start"):
        stream.start(MONITOR.points)


def test_a_display_that_changes_size_loses_the_capture_and_stops_it():
    capture = FakeCapture([FakeFrame(64, 48)])
    stream, _ = stream_with(capture)
    stream.start(MONITOR.points)
    assert stream.latest().number == 1
    control = capture.arrive(FakeFrame(128, 96))
    assert control.stopped == 1
    with pytest.raises(CaptureLost, match="128x96"):
        stream.latest()


def test_a_capture_windows_closes_is_lost():
    capture = FakeCapture([FakeFrame(64, 48)])
    stream, _ = stream_with(capture)
    stream.start(MONITOR.points)
    capture.handlers["on_closed"]()
    with pytest.raises(CaptureLost, match="Windows closed the screen capture"):
        stream.latest()


def test_a_capture_that_fails_while_starting_is_tried_with_fewer_options():
    stream, tried = stream_with(FakeCapture([FakeFrame(64, 48)], close=True), FakeCapture([FakeFrame(64, 48)]))
    stream.start(MONITOR.points)
    assert len(tried) == 2
    assert stream.latest().number == 1


def test_a_display_that_is_gone_cannot_start():
    stream, _ = stream_with()
    with pytest.raises(CaptureLost, match="no display is"):
        stream.start(Rect(0, 0, 10, 10))


def test_the_frame_source_encodes_the_crop_in_true_colors():
    stream, _ = stream_with(FakeCapture([FakeFrame(64, 48, (200, 100, 50))]))
    source = WgcFrameSource(stream=stream, quality=95)
    source.start(MONITOR.points)
    jpeg = source.newest(Rect(4, 4, 16, 8))
    source.stop()
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.size == (16, 8)
        red, green, blue = image.convert("RGB").getpixel((8, 4))
    assert (abs(red - 50), abs(green - 100), abs(blue - 200)) < (4, 4, 4)
