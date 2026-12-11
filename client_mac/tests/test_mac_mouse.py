import pytest

from dexter_client.config import DRAG_STEPS
from dexter_client.mouse import MacMouse
from vla_client.screen import ScreenPoint

Quartz = pytest.importorskip("Quartz")


def recorded(fail_on: int | None = None) -> tuple[MacMouse, list]:
    events: list = []

    def post(event) -> None:
        if fail_on is not None and len(events) == fail_on:
            events.append(None)
            raise RuntimeError("post failed")
        events.append(event)

    return MacMouse(post, lambda seconds: None), events


def kind(event) -> int:
    return Quartz.CGEventGetType(event)


def click_state(event) -> int:
    return Quartz.CGEventGetIntegerValueField(event, Quartz.kCGMouseEventClickState)


def place(event) -> tuple[int, int]:
    location = Quartz.CGEventGetLocation(event)
    return round(location.x), round(location.y)


def test_a_double_click_counts_its_clicks_so_macos_sees_a_double_click():
    mouse, events = recorded()
    mouse.click(ScreenPoint(40, 50), "left", 2)
    down, up = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp
    assert [Quartz.kCGEventMouseMoved, down, up, down, up] == [kind(e) for e in events]
    assert [1, 1, 2, 2] == [click_state(e) for e in events[1:]]
    assert {(40, 50)} == {place(e) for e in events}


def test_a_right_click_uses_the_right_button_events():
    mouse, events = recorded()
    mouse.click(ScreenPoint(1, 2), "right", 1)
    assert [Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp] == [kind(e) for e in events[1:]]


def test_a_click_count_out_of_range_posts_nothing():
    mouse, events = recorded()
    with pytest.raises(ValueError, match="between 1 and 3"):
        mouse.click(ScreenPoint(1, 2), "left", 4)
    assert events == []


def test_a_drag_holds_the_left_button_along_the_path_and_lets_go_at_the_end():
    mouse, events = recorded()
    mouse.drag(ScreenPoint(0, 0), ScreenPoint(100, 40))
    kinds = [kind(e) for e in events]
    assert [Quartz.kCGEventMouseMoved, Quartz.kCGEventLeftMouseDown] == kinds[:2]
    assert [Quartz.kCGEventLeftMouseDragged] * DRAG_STEPS == kinds[2:-1]
    assert Quartz.kCGEventLeftMouseUp == kinds[-1]
    assert (100, 40) == place(events[-1])
    assert (100, 40) == place(events[-2])


def test_a_drag_lets_go_of_the_button_when_a_move_fails():
    mouse, events = recorded(fail_on=3)
    with pytest.raises(RuntimeError, match="post failed"):
        mouse.drag(ScreenPoint(0, 0), ScreenPoint(100, 40))
    assert Quartz.kCGEventLeftMouseUp == kind(events[-1])
    assert place(events[2]) == place(events[-1])
