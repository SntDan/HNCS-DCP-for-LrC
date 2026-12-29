# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Clean-room Adobe DCP reader, writer, and local CameraProfiles discovery."""

from __future__ import annotations

import os
import platform
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import ILLUM_TEMP_CIE, ILLUM_TEMP_SDK

# TIFF/DNG Tag IDs used in Camera Profiles
TAG_UNIQUE_CAMERA_MODEL = 50708
TAG_COLOR_MATRIX_1 = 50721
TAG_COLOR_MATRIX_2 = 50722
TAG_CALIBRATION_ILLUMINANT_1 = 50778
TAG_CALIBRATION_ILLUMINANT_2 = 50779
TAG_PROFILE_CALIBRATION_SIGNATURE = 50932
TAG_PROFILE_NAME = 50936
TAG_PROFILE_HUE_SAT_MAP_DIMS = 50937
TAG_PROFILE_HUE_SAT_MAP_DATA_1 = 50938
TAG_PROFILE_HUE_SAT_MAP_DATA_2 = 50939
TAG_PROFILE_TONE_CURVE = 50940
TAG_PROFILE_EMBED_POLICY = 50941
TAG_PROFILE_COPYRIGHT = 50942
TAG_FORWARD_MATRIX_1 = 50964
TAG_FORWARD_MATRIX_2 = 50965
TAG_PROFILE_LOOK_TABLE_DIMS = 50981
TAG_PROFILE_LOOK_TABLE_DATA = 50982
TAG_PROFILE_HUE_SAT_MAP_ENCODING = 51107
TAG_PROFILE_LOOK_TABLE_ENCODING = 51108
TAG_BASELINE_EXPOSURE_OFFSET = 51109
TAG_DEFAULT_BLACK_RENDER = 51110

_TYPE_SIZE = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
}
_TYPE_FMT = {1: "B", 3: "H", 4: "I", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d"}

X2D_ADOBE_STANDARD_FILENAME = "Hasselblad 100-20-Coated6 Adobe Standard.dcp"


def discover_adobe_standard_dirs(extra_dir: Path | str | None = None) -> list[Path]:
    """Return existing directories likely containing Adobe Standard .dcp files."""
    candidates: list[Path] = []
    if extra_dir is not None:
        candidates.append(Path(extra_dir))
    for env_key in ("HNCS_ADOBE_DIR", "ANYCAM_ADOBE_DIR"):
        if os.environ.get(env_key):
            candidates.append(Path(os.environ[env_key]))

    system = platform.system()
    if system == "Windows":
        program_data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        candidates.extend(
            [
                program_data / "Adobe" / "CameraRaw" / "CameraProfiles" / "Adobe Standard",
                program_files
                / "Adobe"
                / "Adobe Lightroom Classic"
                / "Resources"
                / "CameraProfiles"
                / "Adobe Standard",
                program_files
                / "Adobe"
                / "Adobe DNG Converter"
                / "Resources"
                / "CameraProfiles"
                / "Adobe Standard",
                program_files_x86
                / "Adobe"
                / "Adobe DNG Converter"
                / "Resources"
                / "CameraProfiles"
                / "Adobe Standard",
                Path(os.environ.get("APPDATA", ""))
                / "Adobe"
                / "CameraRaw"
                / "CameraProfiles",
            ]
        )
    elif system == "Darwin":
        candidates.extend(
            [
                Path("/Library/Application Support/Adobe/CameraRaw/CameraProfiles/Adobe Standard"),
                Path.home()
                / "Library"
                / "Application Support"
                / "Adobe"
                / "CameraRaw"
                / "CameraProfiles"
                / "Adobe Standard",
                Path(
                    "/Applications/Adobe Lightroom Classic/Adobe Lightroom Classic.app"
                    "/Contents/Resources/CameraProfiles/Adobe Standard"
                ),
                Path(
                    "/Applications/Adobe DNG Converter.app"
                    "/Contents/Resources/CameraProfiles/Adobe Standard"
                ),
            ]
        )
    else:
        candidates.extend(
            [
                Path.home() / ".adobe" / "CameraRaw" / "CameraProfiles" / "Adobe Standard",
                Path("/usr/share/adobe/CameraRaw/CameraProfiles/Adobe Standard"),
            ]
        )

    out: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        if p and p.is_dir():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def get_user_camera_profiles_dir() -> Path:
    """Return the user's Lightroom Classic / ACR CameraProfiles directory."""
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        return base / "Adobe" / "CameraRaw" / "CameraProfiles"
    if system == "Darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Adobe"
            / "CameraRaw"
            / "CameraProfiles"
        )
    return Path.home() / ".adobe" / "CameraRaw" / "CameraProfiles"


def list_available_cameras(
    search: str | None = None, adobe_dir: Path | str | None = None
) -> list[tuple[str, Path]]:
    """List (camera_model_name, dcp_path) discovered in Adobe Standard directories."""
    dirs = discover_adobe_standard_dirs(adobe_dir)
    found: dict[str, Path] = {}
    q = search.lower().strip() if search else None
    for d in dirs:
        for p in sorted(d.glob("*.dcp")):
            name = p.stem
            if name.endswith(" Adobe Standard"):
                model = name[: -len(" Adobe Standard")].strip()
            elif adobe_dir is None and d == get_user_camera_profiles_dir():
                # Skip user-installed third-party CameraProfiles unless explicitly passed via --adobe-dir
                continue
            else:
                model = name
            if q and q not in model.lower() and q not in p.name.lower():
                continue
            found.setdefault(model, p)
    return sorted(found.items(), key=lambda kv: kv[0].lower())


def find_camera_dcp(query: str, adobe_dir: Path | str | None = None) -> Path:
    """Resolve a camera query (exact filename, model name, or unique substring) to a .dcp path."""
    q_path = Path(query)
    if q_path.is_file():
        return q_path.resolve()

    dirs = discover_adobe_standard_dirs(adobe_dir)
    if not dirs:
        raise FileNotFoundError(
            "Could not locate Adobe Standard CameraProfiles directory. "
            "Install Adobe Lightroom Classic or Adobe DNG Converter, or pass --adobe-dir."
        )

    # Exact filename match first
    for d in dirs:
        for candidate_name in (query, f"{query} Adobe Standard.dcp", f"{query}.dcp"):
            p = d / candidate_name
            if p.is_file():
                return p.resolve()

    # Case-insensitive exact model match, then substring match
    all_cams = list_available_cameras(adobe_dir=adobe_dir)
    ql = query.lower().strip()
    exact = [(m, p) for m, p in all_cams if m.lower() == ql]
    if len(exact) == 1:
        return exact[0][1]

    matches = [(m, p) for m, p in all_cams if ql in m.lower()]
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        preview = ", ".join(m for m, _ in matches[:12])
        more = f" (and {len(matches) - 12} more)" if len(matches) > 12 else ""
        raise ValueError(
            f"Camera query '{query}' matched {len(matches)} cameras: {preview}{more}. "
            "Please pass a more specific model name."
        )

    raise FileNotFoundError(
        f"No Adobe Standard .dcp found matching '{query}' in: "
        + "; ".join(str(d) for d in dirs)
    )


def find_x2d_adobe_dcp(
    src_dcp_path: Path | None = None, adobe_dir: Path | str | None = None
) -> Path:
    """Locate Hasselblad 100-20-Coated6 Adobe Standard.dcp."""
    if src_dcp_path is not None:
        sibling = src_dcp_path.parent / X2D_ADOBE_STANDARD_FILENAME
        if sibling.is_file():
            return sibling.resolve()
    return find_camera_dcp(X2D_ADOBE_STANDARD_FILENAME, adobe_dir=adobe_dir)


def read_dcp_tags(path: Path | str) -> dict[int, Any]:
    """Read all TIFF/DNG IFD0 tags from a .dcp file (little or big endian)."""
    b = Path(path).read_bytes()
    if len(b) < 8 or b[:2] not in (b"II", b"MM"):
        raise ValueError(f"Invalid DCP/TIFF header in {path}")
    bo = "<" if b[:2] == b"II" else ">"
    off = struct.unpack(bo + "I", b[4:8])[0]
    n = struct.unpack(bo + "H", b[off : off + 2])[0]
    tags: dict[int, Any] = {}
    for i in range(n):
        tag, ty, c, v = struct.unpack(bo + "HHII", b[off + 2 + i * 12 : off + 14 + i * 12])
        s = _TYPE_SIZE[ty] * c
        d = b[off + 10 + i * 12 : off + 14 + i * 12] if s <= 4 else b[v : v + s]
        if ty == 2:
            tags[tag] = d.rstrip(b"\x00").decode("utf-8", errors="replace")
        elif ty in (5, 10):
            nums = struct.unpack(f"{bo}{2 * c}{'I' if ty == 5 else 'i'}", d)
            tags[tag] = np.array(
                [nums[2 * k] / nums[2 * k + 1] for k in range(c)], dtype=np.float64
            )
        else:
            tags[tag] = np.asarray(struct.unpack(f"{bo}{c}{_TYPE_FMT[ty]}", d[:s]))
    return tags


@dataclass
class ParsedDcp:
    """Structured view of a dual-illuminant Adobe .dcp profile."""

    model: str
    profile_name: str
    cm1: np.ndarray
    cm2: np.ndarray
    fm1: np.ndarray | None
    fm2: np.ndarray | None
    ill1: int
    ill2: int
    t1_sdk: float
    t2_sdk: float
    t1_cie: float
    t2_cie: float
    hsm1: np.ndarray | None  # (V, H, S, 3)
    hsm2: np.ndarray | None
    hsm_encoding: int
    look: np.ndarray | None  # (V, H, S, 3)
    look_encoding: int
    tone_curve: np.ndarray | None  # (N, 2)
    baseline_exposure_offset: float
    default_black_render: int


def parse_dcp(path: Path | str) -> ParsedDcp:
    """Load and parse a .dcp file into matrices and tables."""
    d = read_dcp_tags(path)
    if TAG_COLOR_MATRIX_1 not in d:
        raise ValueError(f"{path}: missing ColorMatrix1")

    def _mat(tag: int) -> np.ndarray:
        values = np.asarray(d[tag], dtype=np.float64)
        if values.size != 9:
            raise ValueError(f"{path}: expected a three-channel matrix for tag {tag}, got {values.size} entries")
        return values.reshape(3, 3)

    cm1 = _mat(TAG_COLOR_MATRIX_1)
    cm2 = _mat(TAG_COLOR_MATRIX_2) if TAG_COLOR_MATRIX_2 in d else cm1.copy()
    fm1 = _mat(TAG_FORWARD_MATRIX_1) if TAG_FORWARD_MATRIX_1 in d else None
    fm2 = (
        _mat(TAG_FORWARD_MATRIX_2)
        if TAG_FORWARD_MATRIX_2 in d
        else (fm1.copy() if fm1 is not None else None)
    )
    ill1 = int(d[TAG_CALIBRATION_ILLUMINANT_1][0]) if TAG_CALIBRATION_ILLUMINANT_1 in d else 17
    ill2 = int(d[TAG_CALIBRATION_ILLUMINANT_2][0]) if TAG_CALIBRATION_ILLUMINANT_2 in d else 21

    hsm1 = hsm2 = None
    if TAG_PROFILE_HUE_SAT_MAP_DIMS in d and TAG_PROFILE_HUE_SAT_MAP_DATA_1 in d:
        hd, sd, vd = [int(x) for x in d[TAG_PROFILE_HUE_SAT_MAP_DIMS]]
        hsm1 = np.asarray(d[TAG_PROFILE_HUE_SAT_MAP_DATA_1], dtype=np.float64).reshape(
            vd, hd, sd, 3
        )
        if TAG_PROFILE_HUE_SAT_MAP_DATA_2 in d:
            hsm2 = np.asarray(d[TAG_PROFILE_HUE_SAT_MAP_DATA_2], dtype=np.float64).reshape(
                vd, hd, sd, 3
            )
        else:
            hsm2 = hsm1.copy()

    look = None
    if TAG_PROFILE_LOOK_TABLE_DIMS in d and TAG_PROFILE_LOOK_TABLE_DATA in d:
        hd, sd, vd = [int(x) for x in d[TAG_PROFILE_LOOK_TABLE_DIMS]]
        look = np.asarray(d[TAG_PROFILE_LOOK_TABLE_DATA], dtype=np.float64).reshape(
            vd, hd, sd, 3
        )

    tc = None
    if TAG_PROFILE_TONE_CURVE in d:
        tc = np.asarray(d[TAG_PROFILE_TONE_CURVE], dtype=np.float64).reshape(-1, 2)

    return ParsedDcp(
        model=str(d.get(TAG_UNIQUE_CAMERA_MODEL, Path(path).stem)),
        profile_name=str(d.get(TAG_PROFILE_NAME, Path(path).stem)),
        cm1=cm1,
        cm2=cm2,
        fm1=fm1,
        fm2=fm2,
        ill1=ill1,
        ill2=ill2,
        t1_sdk=ILLUM_TEMP_SDK.get(ill1, 2850.0),
        t2_sdk=ILLUM_TEMP_SDK.get(ill2, 6500.0),
        t1_cie=ILLUM_TEMP_CIE.get(ill1, 2856.0),
        t2_cie=ILLUM_TEMP_CIE.get(ill2, 6504.0),
        hsm1=hsm1,
        hsm2=hsm2,
        hsm_encoding=int(d.get(TAG_PROFILE_HUE_SAT_MAP_ENCODING, [0])[0]),
        look=look,
        look_encoding=int(d.get(TAG_PROFILE_LOOK_TABLE_ENCODING, [0])[0]),
        tone_curve=tc,
        baseline_exposure_offset=float(d.get(TAG_BASELINE_EXPOSURE_OFFSET, [0.0])[0]),
        default_black_render=int(d.get(TAG_DEFAULT_BLACK_RENDER, [0])[0]),
    )


def _float_to_srational(val: float, denom: int = 10000) -> tuple[int, int]:
    """Encode float using DNG SDK's fixed 10000 denominator."""
    if abs(val) < 1e-12:
        return 0, 1
    return int(round(float(val) * denom)), denom


def write_dcp(path: Path | str, tags_spec: list[tuple[int, int, Any]]) -> Path:
    """Serialize a clean-room little-endian DNG Camera Profile (.dcp, magic 0x4352).

    Each item in tags_spec is (tag_id, tiff_type, value).
    Forbidden tags (50932 ProfileCalibrationSignature, 51109 BaselineExposureOffset)
    are explicitly rejected to enforce clean-room / PV15.4 safety guarantees.
    """
    seen_tags: set[int] = set()
    for tag_id, _, _ in tags_spec:
        if tag_id == TAG_PROFILE_CALIBRATION_SIGNATURE:
            raise ValueError("Refusing to write tag 50932 (ProfileCalibrationSignature)")
        if tag_id == TAG_BASELINE_EXPOSURE_OFFSET:
            raise ValueError("Refusing to write tag 51109 (BaselineExposureOffset)")
        if tag_id in seen_tags:
            raise ValueError(f"Duplicate tag id {tag_id}")
        seen_tags.add(tag_id)

    sorted_tags = sorted(tags_spec, key=lambda x: x[0])
    encoded_entries: list[tuple[int, int, int, bytes]] = []

    for tag_id, ty, val in sorted_tags:
        if ty == 2:
            raw = (str(val).encode("ascii") if isinstance(val, str) else bytes(val)) + b"\x00"
            count = len(raw)
        elif ty == 3:
            arr = np.atleast_1d(np.asarray(val, dtype=np.uint16)).ravel()
            count = int(arr.size)
            raw = arr.astype("<u2").tobytes()
        elif ty == 4:
            arr = np.atleast_1d(np.asarray(val, dtype=np.uint32)).ravel()
            count = int(arr.size)
            raw = arr.astype("<u4").tobytes()
        elif ty == 10:
            arr = np.atleast_1d(np.asarray(val, dtype=np.float64)).ravel()
            count = int(arr.size)
            pairs: list[int] = []
            for x in arr:
                num, den = _float_to_srational(float(x), denom=10000)
                pairs.extend((num, den))
            raw = struct.pack(f"<{2 * count}i", *pairs)
        elif ty == 11:
            arr = np.atleast_1d(np.asarray(val, dtype=np.float32)).ravel()
            count = int(arr.size)
            raw = arr.astype("<f4").tobytes()
        else:
            raise ValueError(f"Unsupported TIFF type {ty} for tag {tag_id}")
        encoded_entries.append((tag_id, ty, count, raw))

    n_tags = len(encoded_entries)
    header_size = 8
    ifd_offset = header_size
    ifd_size = 2 + n_tags * 12 + 4
    data_cursor = ifd_offset + ifd_size
    if data_cursor % 4 != 0:
        data_cursor += 4 - (data_cursor % 4)

    ifd_records = bytearray()
    payload = bytearray(b"\x00" * (data_cursor - (ifd_offset + ifd_size)))

    for tag_id, ty, count, raw in encoded_entries:
        if len(raw) <= 4:
            padded = raw + b"\x00" * (4 - len(raw))
            ifd_records += struct.pack("<HHII", tag_id, ty, count, 0)[:-4] + padded
        else:
            pad = (4 - (len(payload) % 4)) % 4
            # Align data_cursor
            if data_cursor % 4 != 0:
                align = 4 - (data_cursor % 4)
                payload += b"\x00" * align
                data_cursor += align
            ifd_records += struct.pack("<HHII", tag_id, ty, count, data_cursor)
            payload += raw
            data_cursor += len(raw)

    out_bytes = (
        b"II"
        + struct.pack("<HI", 0x4352, ifd_offset)
        + struct.pack("<H", n_tags)
        + bytes(ifd_records)
        + struct.pack("<I", 0)
        + bytes(payload)
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_bytes)
    return out_path
