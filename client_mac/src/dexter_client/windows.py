"""The Windows side of the Dexter-1 client: act's own mouse input, the watch on the user's mouse, and the job
that ends the local server with this process."""

import ctypes
import subprocess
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


class KillOnCloseJob:
    """A job object that ends every process in it when its last handle closes.

    Only this process holds a handle, so what runs in the job ends with this process, even when this process is
    killed. A process joins the job before it runs, so every process it starts is in the job too.
    """

    def __init__(self) -> None:
        handle = win32.kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise win32.last_error("CreateJobObjectW")
        self.handle: int | None = handle
        limits = win32.JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limits.BasicLimitInformation.LimitFlags = win32.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not win32.kernel32.SetInformationJobObject(
            handle, win32.JobObjectExtendedLimitInformation, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            error = win32.last_error("SetInformationJobObject")
            self.close()
            raise error

    def popen(self, command: list[str], creationflags: int = 0, **options) -> subprocess.Popen:
        process = subprocess.Popen(command, creationflags=creationflags | win32.CREATE_SUSPENDED, **options)
        try:
            self.assign(process.pid)
            resume_threads(process.pid)
        except BaseException:
            process.kill()
            process.wait()
            raise
        return process

    def assign(self, pid: int) -> None:
        process = win32.kernel32.OpenProcess(win32.PROCESS_SET_QUOTA | win32.PROCESS_TERMINATE, False, pid)
        if not process:
            raise win32.last_error("OpenProcess")
        try:
            if not win32.kernel32.AssignProcessToJobObject(self.handle, process):
                raise win32.last_error("AssignProcessToJobObject")
        finally:
            win32.kernel32.CloseHandle(process)

    def terminate(self) -> None:
        if not win32.kernel32.TerminateJobObject(self.handle, 1):
            raise win32.last_error("TerminateJobObject")

    def close(self) -> None:
        handle, self.handle = self.handle, None
        if handle:
            win32.kernel32.CloseHandle(handle)


def resume_threads(pid: int) -> None:
    """Resumes a process started suspended. Its one thread is found by a snapshot, as Popen keeps no thread handle."""
    snapshot = win32.kernel32.CreateToolhelp32Snapshot(win32.TH32CS_SNAPTHREAD, 0)
    if snapshot in (None, win32.INVALID_HANDLE_VALUE):
        raise win32.last_error("CreateToolhelp32Snapshot")
    resumed = 0
    try:
        entry = win32.THREADENTRY32(dwSize=ctypes.sizeof(win32.THREADENTRY32))
        found = win32.kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.th32OwnerProcessID == pid:
                resume_thread(entry.th32ThreadID)
                resumed += 1
            found = win32.kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        win32.kernel32.CloseHandle(snapshot)
    if not resumed:
        raise RuntimeError(f"process {pid} has no thread to resume")


def resume_thread(thread_id: int) -> None:
    thread = win32.kernel32.OpenThread(win32.THREAD_SUSPEND_RESUME, False, thread_id)
    if not thread:
        raise win32.last_error("OpenThread")
    try:
        if win32.kernel32.ResumeThread(thread) == win32.RESUME_FAILED:
            raise win32.last_error("ResumeThread")
    finally:
        win32.kernel32.CloseHandle(thread)
