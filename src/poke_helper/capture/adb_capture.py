"""Low-overhead Android screen capture via ADB hardware H.264 stream.

Uses `adb exec-out screenrecord --output-format=h264` (offloaded to the phone's
hardware video encoder, ~150-220 KB/s, no video-out hardware required) and
decodes on PC with PyAV at a target sampling rate (default 2 FPS).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from typing import Iterator

import av
import cv2
import numpy as np

from poke_helper.capture.base import CapturedFrame, FrameSource


def resolve_adb_binary(adb_path: str | None = None) -> str:
    """Locate adb executable on PATH or return explicit path."""
    if adb_path:
        return adb_path
    found = shutil.which("adb")
    if not found:
        raise FileNotFoundError("adb.exe not found on PATH; install Android Platform Tools.")
    return found


def list_adb_devices(adb_path: str | None = None) -> list[dict[str, str]]:
    """Return connected ADB devices and their states."""
    adb = resolve_adb_binary(adb_path)
    out = subprocess.check_output([adb, "devices", "-l"], text=True, timeout=10)
    devices: list[dict[str, str]] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            info = {"serial": parts[0], "state": parts[1]}
            for token in parts[2:]:
                if ":" in token:
                    k, v = token.split(":", 1)
                    info[k] = v
            devices.append(info)
    return devices


def get_installed_game_version(
    package: str = "jp.pokemon.pokemonchampions",
    serial: str | None = None,
    adb_path: str | None = None,
) -> dict[str, str] | None:
    """Read installed Android package versionName and versionCode via ADB (read-only, < 60ms)."""
    try:
        adb = resolve_adb_binary(adb_path)
        cmd = [adb] + (["-s", serial] if serial else []) + ["shell", "dumpsys", "package", package]
        out = subprocess.check_output(cmd, text=True, timeout=6, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    m_name = re.search(r"versionName=([^\s]+)", out)
    m_code = re.search(r"versionCode=(\d+)", out)
    if not m_name:
        return None
    return {
        "package": package,
        "version_name": m_name.group(1),
        "version_code": m_code.group(1) if m_code else "",
    }


def capture_single_screenshot(serial: str | None = None, adb_path: str | None = None) -> np.ndarray:
    """Capture one lossless PNG frame for ROI calibration (not for continuous polling)."""
    adb = resolve_adb_binary(adb_path)
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    cmd += ["exec-out", "screencap", "-p"]
    raw = subprocess.check_output(cmd, timeout=20)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode PNG from adb screencap.")
    return img


class AdbStreamCapture(FrameSource):
    """Continuous hardware-encoded H.264 capture from an Android device via ADB with decoupled decode buffer."""

    def __init__(
        self,
        serial: str | None = None,
        size: str = "1600x720",
        bit_rate: int = 2_000_000,
        target_fps: float = 5.0,
        segment_seconds: int = 170,
        adb_path: str | None = None,
    ) -> None:
        self.serial = serial
        self.size = size
        self.bit_rate = bit_rate
        self.target_fps = max(0.5, target_fps)
        self.segment_seconds = min(175, max(10, segment_seconds))
        self.adb_path = adb_path
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._latest_frame: CapturedFrame | None = None
        self._decoder_thread: threading.Thread | None = None
        self.dropped_frames: int = 0

    def _adb_cmd_prefix(self) -> list[str]:
        adb = resolve_adb_binary(self.adb_path)
        cmd = [adb]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd

    def start(self) -> None:
        self._stop_event.clear()
        self._frame_ready.clear()
        with self._frame_lock:
            self._latest_frame = None
        self.dropped_frames = 0

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_ready.set()
        # Gracefully stop screenrecord on device so stdout flushes cleanly
        try:
            subprocess.run(
                self._adb_cmd_prefix() + ["shell", "pkill", "-SIGINT", "screenrecord"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            pass
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
        if self._decoder_thread is not None and self._decoder_thread.is_alive():
            self._decoder_thread.join(timeout=2.0)
        self._decoder_thread = None
        self._proc = None

    def _decode_loop(self) -> None:
        sample_interval = 1.0 / self.target_fps
        last_emit = 0.0
        frame_idx = 0
        t0 = time.monotonic()

        while not self._stop_event.is_set():
            cmd = self._adb_cmd_prefix() + [
                "exec-out",
                "screenrecord",
                "--output-format=h264",
                "--size",
                self.size,
                "--bit-rate",
                str(self.bit_rate),
                "--time-limit",
                str(self.segment_seconds),
                "-",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=65536,
            )
            try:
                assert self._proc.stdout is not None
                container = av.open(self._proc.stdout, format="h264")
                stream = container.streams.video[0]
                for av_frame in container.decode(stream):
                    if self._stop_event.is_set():
                        break
                    now = time.monotonic()
                    if now - last_emit < sample_interval:
                        continue
                    last_emit = now
                    frame_idx += 1
                    bgr = av_frame.to_ndarray(format="bgr24")
                    cf = CapturedFrame(
                        image=bgr,
                        timestamp_s=now - t0,
                        frame_index=frame_idx,
                        source=f"adb:{self.serial or 'default'}",
                    )
                    with self._frame_lock:
                        if self._latest_frame is not None:
                            self.dropped_frames += 1
                        self._latest_frame = cf
                    self._frame_ready.set()
                container.close()
            except av.error.EOFError:
                pass
            except Exception:
                if self._stop_event.is_set():
                    break
                time.sleep(0.5)
            finally:
                if self._proc is not None and self._proc.poll() is None:
                    self._proc.terminate()
                self._proc = None
            if not self._stop_event.is_set():
                time.sleep(0.15)

    def frames(self) -> Iterator[CapturedFrame]:
        self._decoder_thread = threading.Thread(target=self._decode_loop, daemon=True)
        self._decoder_thread.start()
        while not self._stop_event.is_set():
            if not self._frame_ready.wait(timeout=0.5):
                continue
            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None
                self._frame_ready.clear()
            if frame is not None:
                yield frame
