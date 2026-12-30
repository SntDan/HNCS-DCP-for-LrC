# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Hasselblad X2D 100C / Phocus HNCS asset loader and unfactorized oracle model.

Reverse-engineered binary asset `hasselblad_x2d.bin` and Phocus 4.1.1 mathematical pipeline
derived from benbaobaoshigemi/AnyCam (GPLNC-1.0, commit 977548db).
"""

from __future__ import annotations

import hashlib
import math
import struct
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import (
    D50_XYZ,
    HASS_TO_P3,
    HASS_TO_PP_NORM,
    P3_LUMA,
    P3_TO_PP_NORM,
    PROPHOTO_TO_XYZ,
    RGB_TO_YCC,
    XYZ_D50_TO_HASS,
    XYZ_TO_PROPHOTO,
    YCC_TO_RGB,
    cat_bradford,
    cct_duv,
    fwd_lstar,
    inv_lstar,
    srgb_encode,
    xyz_to_temp_tint_robertson,
)
from .dcp_io import ParsedDcp
from .dng_sim import (
    apply_hsv_table,
    invert_hsm_2d,
    normalize_color_matrix,
    normalize_forward_matrix,
)

X2D_ASSET_URL = (
    "https://raw.githubusercontent.com/benbaobaoshigemi/AnyCam/977548db/assets/x2d/hasselblad_x2d.bin"
)
EXPECTED_X2D_BIN_SHA256 = (
    "037e5a72cba203581d977b6ddb8d6881d7a90e690c797a02602ef563f517777b"
)
DEFAULT_ASSET_PATH = Path(__file__).resolve().parent.parent / "assets" / "hasselblad_x2d.bin"

LOOKS = (
    "standard",
    "saturated",
    "extra_contrast",
    "lighten",
    "old_standard",
    "reproduction",
)

LOOK_DISPLAY_NAMES = {
    "standard": "HNCS - Standard",
    "saturated": "HNCS - Saturated",
    "extra_contrast": "HNCS - Extra Contrast",
    "lighten": "HNCS - Lighten",
    "old_standard": "HNCS - Old Standard",
    "reproduction": "HNCS - Reproduction",
}

ACR3_GREY_IN = 0.0941414
HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
HNCS_HDR_PEAK = 10.23
GREY_SCENE = float(0.18 * ((math.exp((0.75 - HLG_C) / HLG_A) + HLG_B) / 12.0))
HDR_MAX_GAIN = 10000.0 / 203.0
GAMMA_HASS = 563.0 / 256.0
HDR_RGB_LIMIT = HDR_MAX_GAIN ** (1.0 / GAMMA_HASS)

# Phocus 4.1.1 CColorCorrect: shadow desaturation on Hasselblad RGB [0, HDR_MAX_GAIN] (gray_w disabled).
CC_DARK_DROP = 0.123
CC_DARK_LUMA_LIMIT = 5627.459201214812 / 65535.0


@dataclass
class X2dHncsData:
    """Decoded Phocus X2D 100C HNCS lookup tables and film curves."""

    gw: int
    gh: int
    cb_start: float
    cr_start: float
    div_factor: float
    mat_max: float
    tbl_max: float
    phocus_cam_to_xyz: np.ndarray
    matrices: list[tuple[float, np.ndarray]]
    tables: list[tuple[float, np.ndarray]]
    repro_tables: list[tuple[float, np.ndarray]]
    film_std: np.ndarray
    film_old: np.ndarray
    film_rep: np.ndarray
    hdr_std: np.ndarray
    hdr_old: np.ndarray
    hdr_rep: np.ndarray
    lighten_grad: np.ndarray
    k_std: float
    k_old: float
    k_rep: float


def _build_hdr_filmcurve(
    film: np.ndarray, companding_gamma: bool = False, is_repro: bool = False
) -> np.ndarray:
    """Exact port of x2d.py _build_hdr_filmcurve."""
    if is_repro:
        return np.arange(65536, dtype=np.float64) / 65535.0
    base_lin = (film**GAMMA_HASS) if companding_gamma else inv_lstar(film)
    n = 65535.0
    x_stop = n / math.sqrt(2.0)
    curve = np.zeros(65536, dtype=np.float64)
    join_i = 0
    m_join, b_join = 1.0, 0.0
    for i in range(65536):
        pos = i * HDR_MAX_GAIN
        if pos >= 65535.0:
            break
        lo = int(pos)
        hi = min(lo + 1, 65535)
        f = pos - lo
        curve[i] = base_lin[lo] * (1.0 - f) + base_lin[hi] * f
        join_i = i
        if pos >= 20000.0 and lo >= 20:
            r8 = lo - 20
            m = (base_lin[lo] - base_lin[r8]) / 20.0
            b = base_lin[r8] - m * r8
            if m * x_stop + b < 1.0:
                m_join, b_join = m, b
                break
    for i in range(join_i + 1, 65536):
        curve[i] = m_join * (i * HDR_MAX_GAIN) + b_join
    x1 = max(10, join_i)
    y1 = curve[x1]
    m1 = (curve[x1 + 10] - curve[x1 - 10]) / 20.0
    x2 = n / HDR_MAX_GAIN
    if x2 > x1 + 2:
        dx = x2 - x1
        yt = math.sqrt(2.0)
        a = (yt - y1 - m1 * dx) / (dx * dx)
        b = m1 - 2.0 * a * x1
        c = y1 - a * x1 * x1 - b * x1
        m_end = 2.0 * a * x2 + b
        idx = np.arange(x1, 65536, dtype=np.float64)
        curve[x1:] = np.where(
            idx <= x2, a * idx * idx + b * idx + c, yt + m_end * (idx - x2)
        )
    return curve / HDR_MAX_GAIN


def ensure_x2d_asset(path: Path | str | None = None) -> Path:
    """Ensure hasselblad_x2d.bin exists locally, downloading from AnyCam if absent or stale."""
    is_default = path is None
    target = DEFAULT_ASSET_PATH if is_default else Path(path)
    if target.is_file():
        if not is_default:
            return target
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest == EXPECTED_X2D_BIN_SHA256:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(X2D_ASSET_URL, headers={"User-Agent": "hncs-dcp-generator/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download hasselblad_x2d.bin from {X2D_ASSET_URL}: {exc}. "
            "You can download it manually from benbaobaoshigemi/AnyCam and pass --x2d-bin."
        ) from exc
    if len(data) < 64 or data[:8] != b"X2DHNCS1":
        raise ValueError("Downloaded hasselblad_x2d.bin failed X2DHNCS1 magic verification")
    if is_default:
        digest = hashlib.sha256(data).hexdigest()
        if digest != EXPECTED_X2D_BIN_SHA256:
            raise ValueError(
                f"Downloaded hasselblad_x2d.bin SHA-256 mismatch: expected {EXPECTED_X2D_BIN_SHA256}, got {digest}"
            )
    target.write_bytes(data)
    return target


def load_x2d_hncs(path: Path | str | None = None) -> X2dHncsData:
    """Decode `hasselblad_x2d.bin` into tables and curves."""
    asset_path = ensure_x2d_asset(path)
    b = asset_path.read_bytes()
    if len(b) < 64 or b[:8] != b"X2DHNCS1":
        raise ValueError(f"Invalid X2D HNCS magic in {asset_path}")
    at = 8
    (
        ver,
        gw,
        gh,
        cb_s,
        cr_s,
        div_f,
        mat_max,
        tbl_max,
        k_std,
        k_old,
        k_rep,
        raw_len,
        z_len,
    ) = struct.unpack_from("<IIIffffffffII", b, at)
    at += 52
    if ver != 1 or at + z_len != len(b):
        raise ValueError(f"Corrupt X2D asset header in {asset_path}")
    raw = zlib.decompress(b[at : at + z_len])
    if len(raw) != raw_len:
        raise ValueError(f"Corrupt X2D compressed payload in {asset_path}")

    p = 0
    cam_to_xyz = np.frombuffer(raw, "<f4", 9, p).astype(np.float64).reshape(3, 3).copy()
    p += 36
    n_mat = struct.unpack_from("<I", raw, p)[0]
    p += 4
    matrices = []
    for _ in range(n_mat):
        temp = float(struct.unpack_from("<f", raw, p)[0])
        p += 4
        m = np.frombuffer(raw, "<f4", 9, p).astype(np.float64).reshape(3, 3).copy()
        p += 36
        matrices.append((temp, m))
    n_tbl = struct.unpack_from("<I", raw, p)[0]
    p += 4
    tbl_floats = gw * gh * 2
    tables = []
    for _ in range(n_tbl):
        temp = float(struct.unpack_from("<f", raw, p)[0])
        p += 4
        t = (
            np.frombuffer(raw, "<f4", tbl_floats, p)
            .astype(np.float64)
            .reshape(gh, gw, 2)
            .copy()
        )
        p += tbl_floats * 4
        tables.append((temp, t))
    n_rep = struct.unpack_from("<I", raw, p)[0]
    p += 4
    repro_tables = []
    for _ in range(n_rep):
        temp = float(struct.unpack_from("<f", raw, p)[0])
        p += 4
        t = (
            np.frombuffer(raw, "<f4", tbl_floats, p)
            .astype(np.float64)
            .reshape(gh, gw, 2)
            .copy()
        )
        p += tbl_floats * 4
        repro_tables.append((temp, t))

    film_std = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0
    p += 65536 * 2
    film_old = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0
    p += 65536 * 2
    film_rep = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0
    p += 65536 * 2
    lighten_grad = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0
    p += 65536 * 2
    if p != len(raw):
        raise ValueError(f"Trailing bytes in {asset_path}")

    return X2dHncsData(
        gw=gw,
        gh=gh,
        cb_start=cb_s,
        cr_start=cr_s,
        div_factor=div_f,
        mat_max=mat_max,
        tbl_max=tbl_max,
        phocus_cam_to_xyz=cam_to_xyz,
        matrices=matrices,
        tables=tables,
        repro_tables=repro_tables,
        film_std=film_std,
        film_old=film_old,
        film_rep=film_rep,
        hdr_std=_build_hdr_filmcurve(film_std, False, False),
        hdr_old=_build_hdr_filmcurve(film_old, True, False),
        hdr_rep=_build_hdr_filmcurve(film_rep, False, True),
        lighten_grad=lighten_grad,
        k_std=k_std,
        k_old=k_old,
        k_rep=k_rep,
    )


def interp_anchors(anchors: list[tuple[float, np.ndarray]], t: float) -> np.ndarray:
    """Piecewise linear interpolation over temperature-sorted anchor pairs."""
    if t <= anchors[0][0]:
        return anchors[0][1]
    if t >= anchors[-1][0]:
        return anchors[-1][1]
    for (t0, v0), (t1, v1) in zip(anchors, anchors[1:]):
        if t0 <= t <= t1:
            w = (t - t0) / (t1 - t0)
            return v0 * (1.0 - w) + v1 * w
    return anchors[-1][1]


def eval_1d_np(tbl: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linearly interpolate a uniform [0, 1] 1D table."""
    n = len(tbl)
    p = np.clip(x, 0.0, 1.0) * float(n - 1)
    i0 = np.clip(np.floor(p).astype(np.int64), 0, n - 2)
    f = p - i0
    return tbl[i0] * (1.0 - f) + tbl[i0 + 1] * f


def _rgb2hsl(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mn = np.min(rgb, axis=-1)
    mx = np.max(rgb, axis=-1)
    l = 0.5 * (mx + mn)
    d = mx - mn
    achrom = (d <= 1e-12) | (l <= 1e-12) | (l >= 1.0 - 1e-12)
    sd = np.where(achrom, 1.0, d)
    sl = np.where(achrom, 0.5, l)
    s_raw = np.where(
        sl <= 0.5,
        0.5 * sd / sl,
        0.5 * sd / np.maximum(1.0 - sl, 1e-12),
    )
    s = np.where(achrom, 0.0, np.clip(s_raw, 0.0, 1.0))
    h = np.where(
        mx == r,
        60.0 * (((g - b) / sd) % 6.0),
        np.where(
            mx == g,
            60.0 * ((b - r) / sd + 2.0),
            60.0 * ((r - g) / sd + 4.0),
        ),
    )
    h = np.where(achrom, 0.0, h % 360.0)
    return np.stack([h, s, l], axis=-1)


def _hsl2rgb(hsl: np.ndarray) -> np.ndarray:
    h, s, l = hsl[..., 0], hsl[..., 1], hsl[..., 2]
    q = np.where(l <= 0.5, l * (1.0 + s), l + s - l * s)
    p = 2.0 * l - q
    hk = (h / 360.0) % 1.0

    def _ch(t: np.ndarray) -> np.ndarray:
        u = t % 1.0
        return np.where(
            u < 1.0 / 6.0,
            p + (q - p) * 6.0 * u,
            np.where(
                u < 0.5,
                q,
                np.where(u < 2.0 / 3.0, p + (q - p) * 6.0 * (2.0 / 3.0 - u), p),
            ),
        )

    out = np.stack([_ch(hk + 1.0 / 3.0), _ch(hk), _ch(hk - 1.0 / 3.0)], axis=-1)
    return np.where((s <= 1e-12)[..., None], l[..., None], out)


def _contrast_s6(x: np.ndarray) -> np.ndarray:
    return np.where(
        x < 0.5,
        2.0 * x * x - x,
        np.where(
            x < 0.9267767,
            3.0 * x - 2.0 * x * x - 1.0,
            np.where(
                x < 1.103553,
                2.0 * x * x - (3.0 + math.sqrt(2.0)) * x + 2.43566,
                0.0,
            ),
        ),
    )


def _apply_hs(
    rgb_hdr_norm: np.ndarray, strength: float = 50.0, desat: float = 50.0
) -> np.ndarray:
    """Exact NumPy port of x2d.py _apply_hs_t (HighlightStrength curve + HSL blend)."""
    x1, x2 = 0.0083466849774929425, 0.0203
    y2 = (2.0**0.6) * x2
    p_a = (y2 - x1 - 0.01195331502250706) / 0.00014288174002729295
    p_b = 1.0 - 2.0 * p_a * x1
    p_c = x1 - p_a * x1 * x1 - p_b * x1
    c0 = 0.020284740745262004
    xmm4 = p_a * c0 * c0 + p_b * c0 + p_c
    l_a = (y2 - xmm4) / 1.5259254737998162e-05
    l_b = xmm4 - l_a * c0
    ph_a = ((1.0 - y2) - 0.9797 * l_a) / 0.95981209
    ph_b = l_a - 2.0 * ph_a * x2
    ph_c = y2 - ph_a * x2 * x2 - ph_b * x2
    sb = strength * (strength * 4.5e-5 + 0.01)
    asf = 1.0 - sb
    sat_b = desat / 100.0
    x = np.clip(rgb_hdr_norm, 0.0, 1.0)
    res_p = p_a * x * x + p_b * x + p_c
    res_hi = (ph_a * x * x + ph_b * x + ph_c) if sb > 0.0 else (l_a * x + l_b)
    rgb_hs = np.clip(
        np.where(x < x1, x, np.where(x < x2, res_p, res_hi)), 0.0, 1.0
    )
    hi = _rgb2hsl(x)
    ho = _rgb2hsl(rgb_hs)
    a = ho[..., 1] - hi[..., 1]
    b = hi[..., 1] - 0.5 * a * asf
    s_new = np.clip(a * sat_b + b, 0.0, 1.0)
    l_new = (1.0 - sb) * hi[..., 2] + sb * ho[..., 2]
    return _hsl2rgb(np.stack([hi[..., 0], s_new, l_new], axis=-1))


def _pull_p3_gamut(rgb: np.ndarray, max_val: float = 1.0) -> np.ndarray:
    """Pull out-of-gamut Display P3 colors toward luminance axis."""
    y = np.sum(rgb * P3_LUMA, axis=-1, keepdims=True)
    mn = np.min(rgb, axis=-1, keepdims=True)
    neg_scale = np.where(mn < 0.0, y / np.maximum(y - mn, 1e-12), 1.0)
    rgb = y + (rgb - y) * neg_scale
    mx = np.max(rgb, axis=-1, keepdims=True)
    hi_scale = np.where(
        mx > max_val,
        np.maximum(max_val - y, 0.0) / np.maximum(mx - y, 1e-12),
        1.0,
    )
    rgb = y + (rgb - y) * hi_scale
    rgb = np.where(y <= 0.0, 0.0, np.where(y >= max_val, max_val, rgb))
    return np.clip(rgb, 0.0, max_val)


def lookup_2d_ycc(
    cam_wb: np.ndarray,
    tbl: np.ndarray,
    x2d: X2dHncsData,
    *,
    cam_to_hass: np.ndarray | None = None,
    apply_dark_desat: bool = True,
) -> np.ndarray:
    """Apply Phocus 4.1.1 2D YCbCr ColorMap + CColorCorrect shadow desaturation."""
    rgb = np.clip(cam_wb, 0.0, HDR_MAX_GAIN)
    cam_to_ycc = RGB_TO_YCC @ cam_to_hass if cam_to_hass is not None else RGB_TO_YCC
    ycc = rgb @ cam_to_ycc.T
    y = ycc[..., 0]
    ok = y > 0.0
    safe_y = np.where(ok, y, 1.0)
    px = np.clip(
        x2d.div_factor * ycc[..., 1] / safe_y - x2d.cb_start, 0.0, float(x2d.gw - 1)
    )
    py = np.clip(
        x2d.div_factor * ycc[..., 2] / safe_y - x2d.cr_start, 0.0, float(x2d.gh - 1)
    )
    x0 = np.clip(np.floor(px).astype(np.int64), 0, x2d.gw - 2)
    y0 = np.clip(np.floor(py).astype(np.int64), 0, x2d.gh - 2)
    fx = (px - x0)[..., None]
    fy = (py - y0)[..., None]
    r0 = tbl[y0, x0] * (1.0 - fx) + tbl[y0, x0 + 1] * fx
    r1 = tbl[y0 + 1, x0] * (1.0 - fx) + tbl[y0 + 1, x0 + 1] * fx
    mapped = r0 * (1.0 - fy) + r1 * fy

    if apply_dark_desat:
        t_dark = np.maximum(1.0 - y / CC_DARK_LUMA_LIMIT, 0.0)
        w = np.maximum(1.0 - CC_DARK_DROP * t_dark * t_dark, 0.0)
    else:
        w = np.ones_like(y)

    chroma = mapped * ((y * w)[..., None] / x2d.div_factor)
    out = y[..., None] + chroma @ YCC_TO_RGB[:, 1:].T
    return np.clip(np.where(ok[..., None], out, 0.0), 0.0, HDR_MAX_GAIN)


def apply_shadow_desat_only(hass: np.ndarray) -> np.ndarray:
    """Apply ONLY CColorCorrect dark_w shadow chroma attenuation in BT.601 YCbCr."""
    rgb = np.clip(hass, 0.0, HDR_MAX_GAIN)
    ycc = rgb @ RGB_TO_YCC.T
    y = ycc[..., 0]
    ok = y > 0.0
    t_dark = np.maximum(1.0 - y / CC_DARK_LUMA_LIMIT, 0.0)
    dark_w = np.maximum(1.0 - CC_DARK_DROP * t_dark * t_dark, 0.0)
    chroma = ycc[..., 1:] * dark_w[..., None]
    out = y[..., None] + chroma @ YCC_TO_RGB[:, 1:].T
    return np.clip(np.where(ok[..., None], out, 0.0), 0.0, HDR_MAX_GAIN)


def solve_phocus_cct_from_white(
    white_xyz: np.ndarray,
    x2d_adobe: ParsedDcp,
    x2d: X2dHncsData,
) -> tuple[np.ndarray, float]:
    """Compute (x2d_gain, cct_phocus) for a scene white XYZ."""
    cct_scene = cct_duv(white_xyz)[0]
    w = float(
        np.clip(
            (1.0 / cct_scene - 1.0 / x2d_adobe.t1_cie)
            / (1.0 / x2d_adobe.t2_cie - 1.0 / x2d_adobe.t1_cie),
            0.0,
            1.0,
        )
    )
    cm = normalize_color_matrix(x2d_adobe.cm1) * (1.0 - w) + normalize_color_matrix(
        x2d_adobe.cm2
    ) * w
    n_target = cm @ white_xyz
    n_target = n_target / n_target[1]
    gain_x2d = 1.0 / n_target
    n_ph = np.min(gain_x2d) / gain_x2d
    cct_phocus, _ = xyz_to_temp_tint_robertson(x2d.phocus_cam_to_xyz @ n_ph)
    return gain_x2d, float(cct_phocus)


# Empirical Standard SDR alignment to paired Phocus patch measurements.
# Do not add the RAW file's BaselineExposure here: the host applies it.
STANDARD_SDR_EV = -0.25


def scene_gain(x2d: X2dHncsData, look: str, tone: str, src_baseline_ev: float) -> float:
    """Scale the virtual X2D signal before dark desaturation and the film curve."""
    if look == "old_standard":
        k = x2d.k_old
    elif look == "reproduction":
        k = x2d.k_rep
    else:
        k = x2d.k_std
        if tone == "phocus-sdr":
            src_baseline_ev += STANDARD_SDR_EV
    return 2.0**src_baseline_ev * GREY_SCENE * k / ACR3_GREY_IN


def compute_soft_hdr_p3_peak(x2d: X2dHncsData, look: str, s_hass: float) -> float:
    """Compute neutral Display P3 luminance at u = 1.0 (white sensor clip) in HDR pipeline."""
    hass_peak = np.array([[s_hass, s_hass, s_hass]], dtype=np.float64)
    p3_hdr = _hncs_hdr_to_p3(hass_peak, x2d, look)
    return float(np.sum(p3_hdr[0] * P3_LUMA))


def _adjust_lstar_hsl(
    linear: np.ndarray,
    limit: float,
    grad: np.ndarray | None,
    sat_scale: float,
    contrast: float,
    gamma: float,
) -> np.ndarray:
    """Exact NumPy port of x2d.py _adjust_t (CIE L* gradation/contrast/saturation)."""
    has_curve = grad is not None or gamma != 1.0 or contrast != 0.0
    if not has_curve and sat_scale == 1.0:
        return linear
    perc = np.clip(fwd_lstar(linear) / limit, 0.0, 1.0)
    if has_curve:
        x_sc = np.clip(perc * limit, 0.0, limit)
        if grad is not None:
            y_sc = np.where(x_sc <= 1.0, eval_1d_np(grad, x_sc), x_sc)
        else:
            g = np.power(np.maximum(x_sc, 0.0), 1.0 / gamma)
            y_sc = g + 0.5 * contrast * _contrast_s6(g)
        curved = np.clip(y_sc / limit, 0.0, 1.0)
        hb = _rgb2hsl(perc)
        hc = _rgb2hsl(curved)
        perc = _hsl2rgb(np.stack([hb[..., 0], hc[..., 1], hc[..., 2]], axis=-1))
    if sat_scale != 1.0:
        hsl = _rgb2hsl(perc)
        hsl = np.stack(
            [hsl[..., 0], np.clip(hsl[..., 1] * sat_scale, 0.0, 1.0), hsl[..., 2]],
            axis=-1,
        )
        perc = _hsl2rgb(hsl)
    return inv_lstar(perc * limit)


def _hncs_hdr_to_p3(hass: np.ndarray, x2d: X2dHncsData, look: str) -> np.ndarray:
    """Run HDR film curve + HS50 + L* look -> linear Display P3 HDR."""
    is_repro = look == "reproduction"
    is_old = look == "old_standard"
    hdr_curve = (
        x2d.hdr_old
        if is_old
        else (x2d.hdr_rep if is_repro else x2d.hdr_std)
    )
    sat_scale = 1.10 if look == "saturated" else 1.0
    contrast = 0.20 if look == "extra_contrast" else 0.0
    gamma = 1.20 if look == "extra_contrast" else 1.0
    grad = x2d.lighten_grad if look == "lighten" else None

    hdr_norm = eval_1d_np(hdr_curve, np.clip(hass, 0.0, HDR_MAX_GAIN) / HDR_MAX_GAIN)
    if not is_repro:
        hdr_norm = _apply_hs(hdr_norm, strength=50.0, desat=50.0)
    hdr_lin = _adjust_lstar_hsl(
        hdr_norm * HDR_MAX_GAIN, HDR_RGB_LIMIT, grad, sat_scale, contrast, gamma
    )
    return np.clip(hdr_lin @ HASS_TO_P3.T, 0.0, HNCS_HDR_PEAK)


def hncs_tone_and_look_to_prophoto(
    hass: np.ndarray,
    x2d: X2dHncsData,
    look: str,
    tone: str,
    *,
    y_peak_p3: float | None = None,
) -> np.ndarray:
    """Return linear ProPhoto D50. Only Soft Highlight needs a P3 shoulder."""
    is_repro = look == "reproduction"
    is_old = look == "old_standard"
    sat_scale = 1.10 if look == "saturated" else 1.0
    contrast = 0.20 if look == "extra_contrast" else 0.0
    gamma = 1.20 if look == "extra_contrast" else 1.0
    grad = x2d.lighten_grad if look == "lighten" else None

    if tone == "phocus-sdr":
        if is_repro:
            sdr_lin = np.clip(hass, 0.0, 1.0)
        else:
            encoded = eval_1d_np(x2d.film_old if is_old else x2d.film_std, hass)
            sdr_lin = (
                np.power(np.maximum(encoded, 0.0), GAMMA_HASS)
                if is_old
                else inv_lstar(encoded)
            )
        sdr_lin = _adjust_lstar_hsl(sdr_lin, 1.0, grad, sat_scale, contrast, gamma)
        # Leave output-gamut clipping to the host after the SDR look.
        return np.clip(sdr_lin @ HASS_TO_PP_NORM.T, 0.0, 1.0)
    elif tone == "soft-hdr":
        p3_hdr = _hncs_hdr_to_p3(hass, x2d, look)
        y = np.sum(p3_hdr * P3_LUMA, axis=-1, keepdims=True)
        mn = np.min(p3_hdr, axis=-1, keepdims=True)
        neg_s = np.where(mn < 0.0, y / np.maximum(y - mn, 1e-12), 1.0)
        p3_pos = y + (p3_hdr - y) * neg_s

        # C1-continuous white-normalized rational shoulder: y2(0.35)=0.35, y2'(0.35)=1, y2(y_peak)=1.0
        y0 = 0.35
        r = 1.0 - y0
        if y_peak_p3 is None or y_peak_p3 <= y0 + 1e-6:
            y_peak = 3.0501
        else:
            y_peak = float(y_peak_p3)
        u_max = max(y_peak - y0, 1e-4)
        eps = 0.15
        c_sh = eps / u_max
        d_sh = max((u_max * (1.0 + eps) - r) / (r * u_max), 1e-9)
        u = np.maximum(y - y0, 0.0)
        y_hi = y0 + u * (1.0 + c_sh * u) / (1.0 + d_sh * u)
        y2 = np.where(y <= y0, np.maximum(y, 0.0), y_hi)
        p3_scaled = np.where(y > 0.0, p3_pos * (y2 / np.maximum(y, 1e-12)), 0.0)
        p3_lin = _pull_p3_gamut(p3_scaled, max_val=1.0)
    else:
        raise ValueError(f"Unknown tone mode: {tone}")

    pp = np.clip(p3_lin @ P3_TO_PP_NORM.T, 0.0, 1.0)
    return pp


def render_ground_truth_hncs(
    cam_rgb: np.ndarray,
    wb_neutral: np.ndarray,
    src_dcp: ParsedDcp,
    x2d_adobe: ParsedDcp,
    x2d: X2dHncsData,
    *,
    look: str = "standard",
    tone: str = "phocus-sdr",
    src_baseline_ev: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full unfactorized HNCS reference pipeline (RealSensor -> Virtual X2D 100C -> HNCS -> sRGB).

    Measures factorization error against the model, not a real Phocus export.
    """
    cam = np.atleast_2d(np.asarray(cam_rgb, dtype=np.float64))
    # 1. Solve scene white from source Adobe Standard ColorMatrix
    cm1_s = normalize_color_matrix(src_dcp.cm1)
    cm2_s = normalize_color_matrix(src_dcp.cm2)
    t1_s, t2_s = src_dcp.t1_cie, src_dcp.t2_cie
    last = np.array([0.3457, 0.3585])
    for _ in range(30):
        # Solve XYZ from camera neutral using CIE temperatures as in AnyCam
        cct_guess = cct_duv(
            np.array(
                [last[0] / last[1], 1.0, (1.0 - last[0] - last[1]) / last[1]]
            )
        )[0]
        w_s = float(
            np.clip(
                (1.0 / cct_guess - 1.0 / t1_s) / (1.0 / t2_s - 1.0 / t1_s), 0.0, 1.0
            )
        )
        cm_s = cm1_s * (1.0 - w_s) + cm2_s * w_s
        xyz_g = np.linalg.solve(cm_s, wb_neutral)
        xyz_g /= np.sum(xyz_g)
        last = xyz_g[:2]
    white_xyz = np.array(
        [last[0] / last[1], 1.0, (1.0 - last[0] - last[1]) / last[1]], dtype=np.float64
    )
    cct_scene = cct_duv(white_xyz)[0]

    # 2. Source cam -> ProPhoto D50
    w_src = float(
        np.clip((1.0 / cct_scene - 1.0 / t1_s) / (1.0 / t2_s - 1.0 / t1_s), 0.0, 1.0)
    )
    cm_src = cm1_s * (1.0 - w_src) + cm2_s * w_src
    n_src = cm_src @ white_xyz
    # Match the DNG normalized camera white even when green is not the peak.
    n_src /= np.max(n_src)
    fm_src = normalize_forward_matrix(src_dcp.fm1) * (
        1.0 - w_src
    ) + normalize_forward_matrix(src_dcp.fm2) * w_src
    m_to_pp = XYZ_TO_PROPHOTO @ fm_src @ np.diag(1.0 / n_src)
    pp = np.maximum(cam @ m_to_pp.T, 0.0)
    if src_dcp.hsm1 is not None:
        hsm_s = src_dcp.hsm1 * (1.0 - w_src) + src_dcp.hsm2 * w_src
        pp = apply_hsv_table(pp, hsm_s, clip_value=False)

    # 3. ProPhoto D50 -> Virtual X2D 100C RAW (with inverse HSM)
    gain_x2d, cct_phocus = solve_phocus_cct_from_white(white_xyz, x2d_adobe, x2d)
    w_dst = float(
        np.clip(
            (1.0 / cct_scene - 1.0 / x2d_adobe.t1_cie)
            / (1.0 / x2d_adobe.t2_cie - 1.0 / x2d_adobe.t1_cie),
            0.0,
            1.0,
        )
    )
    if x2d_adobe.hsm1 is not None:
        hsm_d = x2d_adobe.hsm1 * (1.0 - w_dst) + x2d_adobe.hsm2 * w_dst
        pp = invert_hsm_2d(pp, hsm_d)
    fm_dst = normalize_forward_matrix(x2d_adobe.fm1) * (
        1.0 - w_dst
    ) + normalize_forward_matrix(x2d_adobe.fm2) * w_dst
    n_dst = 1.0 / gain_x2d
    m_from_pp = np.diag(n_dst) @ np.linalg.inv(fm_dst) @ PROPHOTO_TO_XYZ
    x2d_raw = np.maximum(pp @ m_from_pp.T, 0.0)

    # 4. Virtual X2D 100C RAW -> Phocus 4.1.1 2D ColorMap (shadow desaturation on all looks)
    if src_baseline_ev is None:
        src_baseline_ev = src_dcp.baseline_exposure_offset
    s_hass = scene_gain(x2d, look, tone, src_baseline_ev)
    ttab = float(int(np.clip(cct_phocus, 2000.0, x2d.tbl_max)))
    tmat = float(np.clip(cct_phocus, 2000.0, x2d.mat_max))
    mat_phocus = interp_anchors(x2d.matrices, tmat)
    cam_to_hass = XYZ_D50_TO_HASS @ mat_phocus
    # Normalize neutral white row sums strictly for fair comparison
    white_hass = cam_to_hass @ np.ones(3)
    cam_to_hass = np.diag(1.0 / white_hass) @ cam_to_hass
    x2d_wb = x2d_raw * (gain_x2d[None, :] * s_hass)

    is_repro = look == "reproduction"
    tbl = interp_anchors(x2d.repro_tables if is_repro else x2d.tables, ttab)
    hass_cm = lookup_2d_ycc(
        x2d_wb,
        tbl,
        x2d,
        cam_to_hass=cam_to_hass,
        apply_dark_desat=True,
    )

    # 5. Post-ColorMap Tone + Look -> ProPhoto D50 -> sRGB
    y_peak = (
        compute_soft_hdr_p3_peak(x2d, look, s_hass) if tone == "soft-hdr" else None
    )
    pp_out = hncs_tone_and_look_to_prophoto(
        hass_cm, x2d, look, tone, y_peak_p3=y_peak
    )
    cat_d50_d65 = cat_bradford(D50_XYZ, np.array([0.95047, 1.0, 1.08883]))
    xyz_d65_to_srgb = np.linalg.inv(
        np.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ]
        )
    )
    pp_to_srgb_lin = xyz_d65_to_srgb @ cat_d50_d65 @ PROPHOTO_TO_XYZ
    srgb_lin = np.clip(pp_out @ pp_to_srgb_lin.T, 0.0, 1.0)
    return srgb_encode(srgb_lin), pp_out
