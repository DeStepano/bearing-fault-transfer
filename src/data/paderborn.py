"""Paderborn Bearing Dataset loading, verification and signal preparation.

Only the three synchronous 64 kHz channels are used, in the fixed order
vibration, current_1, current_2. Channel names come from the MAT ``Y``
structure, not from list position.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from . import catalog

RECORD_RE = re.compile(r"^(N\d{2}_M\d{2}_F\d{2})_(K(?:A|I)?\d{2,3})_(\d+)\.mat$")
CHANNELS = catalog.CHANNELS  # vibration_1, phase_current_1, phase_current_2


@dataclass(frozen=True)
class RecordPath:
    path: Path
    bearing_id: str
    condition: str
    repeat: int
    record_id: str


def parse_record_path(path: Path) -> RecordPath:
    m = RECORD_RE.match(path.name)
    if not m:
        raise ValueError(f"Unrecognized Paderborn MAT filename: {path.name}")
    condition, bearing, repeat = m.group(1), m.group(2), int(m.group(3))
    if bearing not in catalog.BEARINGS:
        raise ValueError(f"Unexpected or excluded bearing {bearing} in {path}")
    if condition not in catalog.CONDITIONS:
        raise ValueError(f"Unexpected condition {condition} in {path}")
    record_id = f"paderborn:{bearing}:{condition}:{repeat:02d}"
    return RecordPath(path, bearing, condition, repeat, record_id)


def iter_record_paths(extracted_root: Path, bearings: list[str] | None = None) -> Iterator[RecordPath]:
    bearings = list(catalog.BEARINGS) if bearings is None else bearings
    for bearing in bearings:
        folder = Path(extracted_root) / bearing
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.mat")):
            yield parse_record_path(path)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_archive(path: Path, bearing: str) -> None:
    spec = catalog.ARCHIVES.get(f"{bearing}.rar")
    if spec is None:
        raise ValueError(f"Unknown archive for {bearing}")
    expected_size, expected_md5 = spec
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{path}: size {actual_size} != {expected_size}")
    actual_md5 = md5_file(path)
    if actual_md5 != expected_md5:
        raise ValueError(f"{path}: md5 {actual_md5} != {expected_md5}")


def download_archive(bearing: str, archives_dir: Path, timeout: int = 120) -> Path:
    archives_dir = Path(archives_dir)
    archives_dir.mkdir(parents=True, exist_ok=True)
    target = archives_dir / f"{bearing}.rar"
    expected_size, _ = catalog.ARCHIVES[f"{bearing}.rar"]
    if target.exists():
        if target.stat().st_size == expected_size:
            verify_archive(target, bearing)
            return target
        target.unlink()
    url = f"{catalog.ZENODO_API}/files/{bearing}.rar/content"
    tmp = target.with_suffix(".part")
    if shutil.which("curl"):
        subprocess.run(
            [
                "curl", "-sSL", "--fail", "--retry", "8", "--retry-delay", "5",
                "-C", "-", "--connect-timeout", str(timeout),
                "-o", str(tmp), url,
            ],
            check=True,
        )
    else:
        req = Request(url, headers={"User-Agent": "bearing-fault-transfer/1.0"})
        with urlopen(req, timeout=timeout) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    if tmp.stat().st_size != expected_size:
        raise ValueError(f"{tmp}: downloaded {tmp.stat().st_size} != {expected_size}")
    verify_archive(tmp, bearing)
    tmp.replace(target)
    return target


def extract_archive(archive: Path, dest_root: Path, bearing: str) -> Path:
    """Extract one verified archive into dest_root/<bearing> using unar."""
    archive = Path(archive)
    dest_root = Path(dest_root)
    dest = dest_root / bearing
    verify_archive(archive, bearing)
    if dest.exists():
        raise FileExistsError(dest)
    dest_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest_root, prefix=".extract_") as tmp:
        tmp_path = Path(tmp)
        if shutil.which("unar"):
            subprocess.run(
                ["unar", "-q", "-o", str(tmp_path), str(archive)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif shutil.which("unrar"):
            subprocess.run(
                ["unrar", "x", "-o+", "-idq", str(archive), str(tmp_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            raise RuntimeError("Install unar or unrar to extract RAR archives")
        if any(p.is_symlink() for p in tmp_path.rglob("*")):
            raise ValueError("Unexpected archive symlink")
        entries = list(tmp_path.iterdir())
        if len(entries) == 1 and entries[0].is_dir() and entries[0].name == bearing:
            entries[0].rename(dest)
        elif len(entries) == 1 and entries[0].is_dir():
            entries[0].rename(dest)
        else:
            # Ensure no file escapes the target directory.
            for item in tmp_path.rglob("*"):
                if item.is_symlink() or ".." in item.parts:
                    raise RuntimeError(f"Unsafe archive entry: {item}")
            tmp_path.rename(dest)
    return dest


def parse_damage_pdf(pdf_path: Path) -> dict[str, str]:
    """Extract damage metadata from the bearing datasheet PDF when pypdf is available."""
    out = {
        "damage_origin": "",
        "damage_mode": "",
        "damage_component": "",
        "damage_combination": "",
        "damage_method": "",
        "damage_length_mm": "",
        "damage_width_mm": "",
        "damage_depth_mm": "",
        "damage_characteristic": "",
        "lifetime": "",
    }
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        return out
    try:
        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages)
    except Exception:
        return out

    def search(pattern: str) -> str:
        m = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        return " ".join(m.group(1).split()) if m else ""

    out["damage_mode"] = search(r"^\s*Mode\s+(\S.*)$")
    out["damage_component"] = search(r"^\s*Component\s+(\S.*)$")
    out["damage_combination"] = search(r"^\s*Damage combination\s+(\S.*)$")
    out["damage_method"] = search(r"Damage method\s+(.+)$")
    out["damage_length_mm"] = search(r"^\s*Length\s+mm\s+(\S.*)$")
    out["damage_width_mm"] = search(r"^\s*Width\s+mm\s+(\S.*)$")
    out["damage_depth_mm"] = search(r"^\s*Depth\s+mm\s+(\S.*)$")
    out["damage_characteristic"] = search(r"^\s*Characteristic of\s+damage\s+(\S.*)$")
    if "artificial damage" in text.lower() or out["damage_mode"].lower() == "artificial":
        out["damage_origin"] = "artificial"
    elif out["damage_mode"]:
        out["damage_origin"] = out["damage_mode"].lower()
    else:
        out["damage_origin"] = "normal" if "no damage" in text.lower() else "unknown"
    return out


def load_record(path: Path, *, max_gap_s: float = .001) -> dict:
    """Read one MAT record, returning raw float64 channels and metadata."""
    path = Path(path)
    rp = parse_record_path(path)
    mat = loadmat(path, simplify_cells=True)
    keys = [k for k in mat if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"{path}: expected one MATLAB struct, got {keys}")
    payload = mat[keys[0]]
    y_list = payload["Y"]
    if isinstance(y_list, dict):
        y_list = [y_list]
    by_name = {}
    for item in y_list:
        name = str(item.get("Name", ""))
        if name:
            by_name[name] = item
    missing = [name for name in CHANNELS if name not in by_name]
    if missing:
        raise ValueError(f"{path}: missing channels {missing}; found {sorted(by_name)}")
    channels = []
    lengths = []
    for name in CHANNELS:
        arr = np.asarray(by_name[name]["Data"], dtype=np.float64).reshape(-1)
        lengths.append(len(arr))
        channels.append(arr)
    if len(set(lengths)) != 1 or min(lengths) < 2:
        raise ValueError(f"{path}: inconsistent lengths {lengths}")
    n = lengths[0]
    channels = np.stack(channels)
    axes = payload["X"]
    if isinstance(axes, dict):
        axes = [axes]
    indices = {int(by_name[name]["XIndex"]) for name in CHANNELS}
    if len(indices) != 1 or not 1 <= min(indices) <= len(axes):
        raise ValueError(f"{path}: inconsistent time axes")
    time_axis = np.asarray(axes[min(indices)-1]["Data"], dtype=float).ravel()
    if (len(time_axis) != n or not np.isfinite(time_axis).all()
            or np.any(np.diff(time_axis) <= 0)
            or time_axis[-1]-time_axis[0] < catalog.DURATION_S - .5
            or np.max(np.diff(time_axis)) > max_gap_s):
        raise ValueError(f"{path}: invalid time axis {n}, dt {np.diff(time_axis).min()}..{np.diff(time_axis).max()}")

    extras = {}
    for name in ("speed", "force", "torque", "temp_2_bearing_module"):
        if name in by_name:
            arr = np.asarray(by_name[name]["Data"], dtype=np.float64).reshape(-1)
            extras[name] = float(np.nanmean(arr)) if arr.size else float("nan")

    return {
        "source": "paderborn",
        "record_id": rp.record_id,
        "bearing_id": rp.bearing_id,
        "condition": rp.condition,
        "repeat": rp.repeat,
        "label": catalog.BEARINGS[rp.bearing_id],
        "path": str(path),
        "signals": channels,
        "n_samples_raw": int(n),
        "lengths_raw": lengths,
        "time_axis": time_axis,
        "duration_time_axis": float(time_axis[-1] - time_axis[0]) if time_axis is not None else float("nan"),
        "fs_nominal": catalog.FS_NOMINAL,
        "fs_effective_time_axis": (
            float((len(time_axis) - 1) / (time_axis[-1] - time_axis[0]))
            if time_axis is not None and len(time_axis) > 1 and time_axis[-1] > time_axis[0]
            else float("nan")
        ),
        "speed_mean_rpm": extras.get("speed", float("nan")),
        "force_mean_n": extras.get("force", float("nan")),
        "torque_mean_nm": extras.get("torque", float("nan")),
    }


def to_12khz(signals: np.ndarray, fs_in: int = catalog.FS_NOMINAL) -> np.ndarray:
    """Anti-aliased polyphase resampling to 12 kHz (float32)."""
    if fs_in == catalog.FS_TARGET:
        return np.asarray(signals, dtype=np.float32)
    from math import gcd

    g = gcd(catalog.FS_TARGET, fs_in)
    up, down = catalog.FS_TARGET // g, fs_in // g
    out = [resample_poly(np.asarray(ch, dtype=np.float64), up, down).astype(np.float32) for ch in signals]
    n = min(map(len, out))
    return np.stack([ch[:n] for ch in out])


def signal_quality(signals: np.ndarray) -> dict:
    """Basic quality checks on raw float signals [3, n]."""
    finite = bool(np.isfinite(signals).all())
    safe = np.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
    std = safe.std(axis=1)
    constant = [bool(s < 1e-12) for s in std]
    max_abs = float(np.max(np.abs(safe))) if safe.size else 0.0
    # A crude clipping flag: fraction of samples at identical extreme values.
    clipped = []
    for ch in safe:
        hi, lo = ch.max(), ch.min()
        eps = max(1e-9, 1e-6 * (hi - lo))
        frac = max(float(np.mean(ch >= hi - eps)), float(np.mean(ch <= lo + eps)))
        clipped.append(bool(frac > 0.001))
    digest = hashlib.sha256(np.ascontiguousarray(signals, dtype=np.float64).tobytes()).hexdigest()
    return {
        "has_nan": not finite,
        "constant": bool(any(constant)),
        "constant_channels": "".join("1" if c else "0" for c in constant),
        "max_abs_raw": max_abs,
        "clipped": bool(any(clipped)),
        "clipped_channels": "".join("1" if c else "0" for c in clipped),
        "signal_sha256": digest,
    }


def select_intervals(n_windows: int, count: int = 4) -> list[int]:
    """Evenly spaced non-overlapping 2048-sample window indices."""
    if n_windows <= 0:
        return []
    if n_windows <= count:
        return list(range(n_windows))
    idx = np.linspace(0, n_windows - 1, count)
    return [int(round(v)) for v in idx]


def block_indices_512(n_samples_12k: int, interval_starts: list[int]) -> list[int]:
    """Start sample indices of 512-sample blocks from 2048 intervals."""
    blocks = []
    for w in interval_starts:
        base = w * 2048
        for j in range(4):
            blocks.append(base + j * 512)
    return blocks
