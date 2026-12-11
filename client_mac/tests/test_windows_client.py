import ctypes
import subprocess
import sys
import time
from ctypes import wintypes

import pytest

if sys.platform != "win32":
    pytest.skip("the Windows client runs on Windows", allow_module_level=True)

from dexter_client import setup
from dexter_client.config import CUDA_DEVICE, DRAG_STEPS
from dexter_client.permissions import WindowsPermissions, default_permissions
from dexter_client.session import desktop_kit
from dexter_client.windows import WindowsMouse, WindowsUserMouse
from vla_client.config import INJECTED_MARKER
from vla_client.screen import ScreenPoint
from vla_client.windows import WgcFrameSource, WindowsDesktop, win32
from vla_protocol import Platform

WM_MOUSEMOVE = 0x0200


class FakePointer:
    def __init__(self, fail_on_move: int | None = None) -> None:
        self.calls: list[tuple] = []
        self.fail_on_move = fail_on_move

    def move(self, point: ScreenPoint) -> None:
        self.calls.append(("move", point))
        if self.fail_on_move is not None and sum(call[0] == "move" for call in self.calls) == self.fail_on_move:
            raise OSError("SendInput failed")

    def press(self, point: ScreenPoint, button: str, down: bool) -> None:
        self.calls.append(("press", point, button, down))

    def clicks(self, point: ScreenPoint, button: str, count: int) -> None:
        self.calls.append(("clicks", point, button, count))


def test_a_click_count_out_of_range_sends_nothing():
    pointer = FakePointer()
    with pytest.raises(ValueError, match="between 1 and 3"):
        WindowsMouse(pointer).click(ScreenPoint(1, 2), "left", 4)
    assert pointer.calls == []


def test_a_drag_holds_the_left_button_along_the_path_and_lets_go_at_the_end():
    pointer = FakePointer()
    WindowsMouse(pointer, lambda _seconds: None).drag(ScreenPoint(0, 0), ScreenPoint(100, 40))
    assert pointer.calls[:2] == [("move", ScreenPoint(0, 0)), ("press", ScreenPoint(0, 0), "left", True)]
    assert [call[0] for call in pointer.calls[2:-1]] == ["move"] * DRAG_STEPS
    assert pointer.calls[-1] == ("press", ScreenPoint(100, 40), "left", False)


def test_a_drag_lets_go_of_the_button_where_the_last_move_landed_when_a_move_fails():
    pointer = FakePointer(fail_on_move=3)
    with pytest.raises(OSError, match="SendInput failed"):
        WindowsMouse(pointer, lambda _seconds: None).drag(ScreenPoint(0, 0), ScreenPoint(100, 40))
    landed = pointer.calls[-3][1]
    assert pointer.calls[-1] == ("press", landed, "left", False)


def hook_event(extra_info: int) -> win32.MSLLHOOKSTRUCT:
    return win32.MSLLHOOKSTRUCT(wintypes.POINT(10, 10), 0, 0, 0, extra_info)


def test_only_mouse_events_without_the_client_marker_are_the_users():
    seen: list[float] = []
    watch = WindowsUserMouse(seen.append)
    ours, users = hook_event(INJECTED_MARKER), hook_event(0)
    watch.seen(win32.HC_ACTION, WM_MOUSEMOVE, ctypes.addressof(ours))
    assert seen == []
    watch.seen(win32.HC_ACTION, WM_MOUSEMOVE, ctypes.addressof(users))
    watch.seen(-1, WM_MOUSEMOVE, ctypes.addressof(users))
    assert len(seen) == 1


def test_the_hook_starts_on_its_own_thread_and_stops():
    watch = WindowsUserMouse(lambda _at: None)
    watch.start()
    assert watch.hook is not None
    assert watch.thread.is_alive()
    watch.stop()
    assert not watch.thread.is_alive()
    watch.stop()


def test_a_watch_stopped_before_it_starts_ends_its_thread():
    watch = WindowsUserMouse(lambda _at: None)
    watch.stop()
    watch.thread.start()
    watch.thread.join(5)
    assert not watch.thread.is_alive()


def test_windows_gets_the_windows_desktop_and_asks_no_permissions():
    kit = desktop_kit()
    assert (kit.platform, kit.desktop, kit.mouse, kit.frames) == (
        Platform.WINDOWS,
        WindowsDesktop,
        WindowsMouse,
        WgcFrameSource,
    )
    permissions = default_permissions()
    assert isinstance(permissions, WindowsPermissions)
    assert permissions.missing() == []
    permissions.require_trusted_here()


@pytest.mark.parametrize(("nvidia_smi", "device"), [("C:/nvidia-smi.exe", CUDA_DEVICE), (None, None)])
def test_a_local_server_is_offered_with_an_nvidia_gpu(monkeypatch, nvidia_smi, device):
    monkeypatch.setattr(setup.shutil, "which", lambda _name: nvidia_smi)
    assert setup.local_device() == device


def test_the_local_server_runs_on_cuda(monkeypatch):
    monkeypatch.setenv("UV", "C:/uv.exe")
    command = setup.server_command("E:/dexter/server", CUDA_DEVICE)
    assert command[0] == "C:/uv.exe"
    assert command[-2:] == ["--device", CUDA_DEVICE]


SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

SPAWNER = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)
MCP = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "from dexter_client.setup import LocalServer\n"
    "server = LocalServer([sys.executable, '-c', sys.argv[2]], Path(sys.argv[1]))\n"
    "server.start()\n"
    "print(server.process.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def ended(pid: int, within_s: float) -> bool:
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return True
    try:
        return kernel32.WaitForSingleObject(handle, round(within_s * 1000)) == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def started_child(logs, within_s: float = 20.0) -> int:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        for log in logs.glob("dexter-server-*.log"):
            text = log.read_text().strip()
            if text:
                return int(text.splitlines()[0])
        time.sleep(0.05)
    raise AssertionError(f"the server stand-in named no child within {within_s:g} s")


def test_closing_the_local_server_ends_every_process_it_started(tmp_path):
    server = setup.LocalServer([sys.executable, "-c", SPAWNER], tmp_path)
    server.start()
    child = started_child(tmp_path)
    assert not ended(child, 0)
    server.close()
    assert server.process.poll() is not None
    assert ended(child, 5)
    assert server.job is None


def test_killing_the_mcp_ends_the_local_server_and_every_process_it_started(tmp_path):
    mcp = subprocess.Popen([sys.executable, "-c", MCP, str(tmp_path), SPAWNER], stdout=subprocess.PIPE, text=True)
    try:
        server = int(mcp.stdout.readline())
        child = started_child(tmp_path)
        assert not ended(server, 0)
        assert not ended(child, 0)
    finally:
        mcp.kill()
        mcp.wait()
        mcp.stdout.close()
    assert ended(server, 5)
    assert ended(child, 5)
