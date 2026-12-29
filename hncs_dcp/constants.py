# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Colorimetry, Adobe DNG SDK matrices, Robertson CCT tables, and transfer functions."""

from __future__ import annotations

import math
import numpy as np

# DNG SDK D50 PCS chromaticity & tristimulus (dng_xy_coord.cpp)
D50_XY: tuple[float, float] = (0.3457, 0.3585)
D50_XYZ = np.array(
    [D50_XY[0] / D50_XY[1], 1.0, (1.0 - D50_XY[0] - D50_XY[1]) / D50_XY[1]],
    dtype=np.float64,
)

# Exact D65 reference white
XYZ_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
XYZ_D50 = np.array([0.9642, 1.0000, 0.8249], dtype=np.float64)

# dng_color_space.cpp ProPhoto RGB <-> XYZ D50 matrices used by Adobe DNG SDK
PROPHOTO_TO_XYZ_SDK = np.array(
    [
        [0.7977, 0.1352, 0.0313],
        [0.2880, 0.7119, 0.0001],
        [0.0000, 0.0000, 0.8249],
    ],
    dtype=np.float64,
)
# dng_color_space::SetMatrixToPCS adjusts rounded primaries to map white to D50.
PROPHOTO_TO_XYZ_SDK *= (D50_XYZ / PROPHOTO_TO_XYZ_SDK.sum(axis=1))[:, None]
XYZ_TO_PROPHOTO_SDK = np.linalg.inv(PROPHOTO_TO_XYZ_SDK)

# ROMM RGB precise matrices used by AnyCam bridge
PROPHOTO_TO_XYZ = np.array(
    [
        [0.7976749, 0.1351917, 0.0313534],
        [0.2880402, 0.7118741, 0.0000857],
        [0.0000000, 0.0000000, 0.8252100],
    ],
    dtype=np.float64,
)
XYZ_TO_PROPHOTO = np.linalg.inv(PROPHOTO_TO_XYZ)

BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)
BRADFORD_INV = np.linalg.inv(BRADFORD)

# Display P3 (D65) & sRGB (D65) primaries -> XYZ D65
P3_TO_XYZ = np.array(
    [
        [0.4865709, 0.2656677, 0.1982173],
        [0.2289746, 0.6917385, 0.0792869],
        [0.0000000, 0.0451134, 1.0439444],
    ],
    dtype=np.float64,
)
P3_LUMA = P3_TO_XYZ[1].copy()

SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_D65_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ_D65)
P3_TO_SRGB = XYZ_D65_TO_SRGB @ P3_TO_XYZ

# Hasselblad RGB <-> XYZ D50 / Display P3 / ProPhoto D50
XYZ_D50_TO_HASS = np.array(
    [
        [1.768049, -0.490119, -0.260191],
        [-0.805970, 1.750069, 0.032788],
        [0.034066, -0.093962, 1.286342],
    ],
    dtype=np.float64,
)
HASS_TO_XYZ_D50 = np.linalg.inv(XYZ_D50_TO_HASS)

CAT_D50_TO_D65 = (
    BRADFORD_INV @ np.diag((BRADFORD @ XYZ_D65) / (BRADFORD @ XYZ_D50)) @ BRADFORD
)
CAT_D65_TO_D50 = (
    BRADFORD_INV @ np.diag((BRADFORD @ XYZ_D50) / (BRADFORD @ XYZ_D65)) @ BRADFORD
)

HASS_TO_P3 = np.linalg.inv(P3_TO_XYZ) @ CAT_D50_TO_D65 @ HASS_TO_XYZ_D50

# Row-normalized ProPhoto <-> Hasselblad RGB (keeps neutral (1,1,1) invariant)
_HASS_TO_PP_RAW = XYZ_TO_PROPHOTO_SDK @ HASS_TO_XYZ_D50
HASS_TO_PP_NORM = np.diag(1.0 / (_HASS_TO_PP_RAW @ np.ones(3))) @ _HASS_TO_PP_RAW
PP_TO_HASS_NORM = np.linalg.inv(HASS_TO_PP_NORM)

# Row-normalized Display P3 (D65) -> ProPhoto RGB (D50)
_P3_TO_PP_RAW = XYZ_TO_PROPHOTO_SDK @ CAT_D65_TO_D50 @ P3_TO_XYZ
P3_TO_PP_NORM = np.diag(1.0 / (_P3_TO_PP_RAW @ np.ones(3))) @ _P3_TO_PP_RAW

# BT.601 YCbCr used by Phocus 4.1.1 2D ColorMap
RGB_TO_YCC = np.array(
    [
        [0.2989, 0.5866, 0.1145],
        [-0.1687, -0.3312, 0.5],
        [0.5, -0.4183, -0.0816],
    ],
    dtype=np.float64,
)
YCC_TO_RGB = np.linalg.inv(RGB_TO_YCC)

# EXIF LightSource tag -> DNG SDK IlluminantToTemperature() (dng_camera_profile.cpp)
ILLUM_TEMP_SDK: dict[int, float] = {
    1: 5500.0,
    2: 4150.0,
    3: 2850.0,
    4: 5500.0,
    9: 5500.0,
    10: 6500.0,
    11: 7500.0,
    12: 6400.0,
    13: 5050.0,
    14: 4150.0,
    15: 3525.0,
    16: 2900.0,
    17: 2850.0,
    18: 5500.0,
    19: 6500.0,
    20: 5500.0,
    21: 6500.0,
    22: 7500.0,
    23: 5000.0,
    24: 3200.0,
}

# AnyCam DNG illuminant temperature map (matches CIE standard illuminants)
ILLUM_TEMP_CIE: dict[int, float] = {
    17: 2856.0,
    18: 4874.0,
    19: 6774.0,
    20: 5503.0,
    21: 6504.0,
    22: 7504.0,
    23: 5003.0,
    24: 3200.0,
}

# 31-row Robertson isotherm table {mired, u, v, slope} (Wyszecki & Stiles / DNG SDK)
ROBERTSON_TABLE = np.array(
    [
        [0.0, 0.18006, 0.26352, -0.24341],
        [10.0, 0.18066, 0.26589, -0.25479],
        [20.0, 0.18133, 0.26846, -0.26876],
        [30.0, 0.18208, 0.27119, -0.28539],
        [40.0, 0.18293, 0.27407, -0.30470],
        [50.0, 0.18388, 0.27709, -0.32675],
        [60.0, 0.18494, 0.28021, -0.35156],
        [70.0, 0.18611, 0.28342, -0.37915],
        [80.0, 0.18740, 0.28668, -0.40955],
        [90.0, 0.18880, 0.28997, -0.44278],
        [100.0, 0.19032, 0.29326, -0.47888],
        [125.0, 0.19462, 0.30141, -0.58204],
        [150.0, 0.19962, 0.30921, -0.70471],
        [175.0, 0.20525, 0.31647, -0.84901],
        [200.0, 0.21142, 0.32312, -1.01820],
        [225.0, 0.21807, 0.32909, -1.21680],
        [250.0, 0.22511, 0.33439, -1.45120],
        [275.0, 0.23247, 0.33904, -1.72980],
        [300.0, 0.24010, 0.34308, -2.06370],
        [325.0, 0.24702, 0.34655, -2.46810],
        [350.0, 0.25591, 0.34951, -2.96410],
        [375.0, 0.26400, 0.35200, -3.58140],
        [400.0, 0.27218, 0.35407, -4.36330],
        [425.0, 0.28039, 0.35577, -5.37620],
        [450.0, 0.28863, 0.35714, -6.72620],
        [475.0, 0.29685, 0.35823, -8.59550],
        [500.0, 0.30505, 0.35907, -11.3240],
        [525.0, 0.31320, 0.35968, -15.6280],
        [550.0, 0.32129, 0.36011, -23.3250],
        [575.0, 0.32931, 0.36038, -40.7700],
        [600.0, 0.33724, 0.36051, -116.450],
    ],
    dtype=np.float64,
)

# Dense Planckian locus in CIE 1960 uv (Kim et al. cubic fit)
_MIRED_GRID = np.linspace(1e6 / 25000.0, 1e6 / 1667.0, 20001)
_T_GRID = 1e6 / _MIRED_GRID
_PU = (
    0.860117757 + 1.54118254e-4 * _T_GRID + 1.28641212e-7 * (_T_GRID**2)
) / (
    1.0 + 8.42420235e-4 * _T_GRID + 7.08145163e-7 * (_T_GRID**2)
)
_PV = (
    0.317398726 + 4.22806245e-5 * _T_GRID + 4.20481691e-8 * (_T_GRID**2)
) / (
    1.0 - 2.89741816e-5 * _T_GRID + 1.61456053e-7 * (_T_GRID**2)
)


def cat_bradford(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Bradford chromatic adaptation matrix from src XYZ to dst XYZ."""
    s = BRADFORD @ np.asarray(src, dtype=np.float64)
    d = BRADFORD @ np.asarray(dst, dtype=np.float64)
    ratio = np.where(np.abs(s) > 1e-12, d / np.where(np.abs(s) > 1e-12, s, 1.0), 10.0)
    return BRADFORD_INV @ np.diag(np.clip(ratio, 0.1, 10.0)) @ BRADFORD


def cct_duv(xyz: np.ndarray) -> tuple[float, float]:
    """Correlated colour temperature and signed Duv in CIE 1960 uv."""
    v_xyz = np.asarray(xyz, dtype=np.float64)
    denom = max(1e-12, float(v_xyz[0] + 15.0 * v_xyz[1] + 3.0 * v_xyz[2]))
    u = 4.0 * float(v_xyz[0]) / denom
    v = 6.0 * float(v_xyz[1]) / denom
    i = int(np.argmin((_PU - u) ** 2 + (_PV - v) ** 2))
    return float(_T_GRID[i]), float(
        np.sign(v - _PV[i]) * math.hypot(u - float(_PU[i]), v - float(_PV[i]))
    )


def white_xyz_from_cct_duv(cct: float, duv: float = 0.0) -> np.ndarray:
    """Convert (CCT, Duv) in CIE 1960 uv into CIE XYZ (Y=1.0)."""
    tc = float(np.clip(cct, _T_GRID[-1], _T_GRID[0]))
    i = int(np.argmin(np.abs(_T_GRID - tc)))
    u0, v0 = float(_PU[i]), float(_PV[i])
    i_lo = max(0, i - 1)
    i_hi = min(len(_T_GRID) - 1, i + 1)
    tu = float(_PU[i_hi] - _PU[i_lo])
    tv = float(_PV[i_hi] - _PV[i_lo])
    nu, nv = -tv, tu
    n_len = max(1e-12, math.hypot(nu, nv))
    nu, nv = nu / n_len, nv / n_len
    if nv < 0.0:
        nu, nv = -nu, -nv
    u = u0 + duv * nu
    v = v0 + duv * nv
    d = 2.0 * u - 8.0 * v + 4.0
    x = 3.0 * u / d
    y = 2.0 * v / d
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def xy_to_xyz(xy: tuple[float, float] | np.ndarray) -> np.ndarray:
    """Convert CIE xy to XYZ with Y=1.0 using DNG SDK bounds."""
    x = min(max(float(xy[0]), 1e-6), 0.999999)
    y = min(max(float(xy[1]), 1e-6), 0.999999)
    if x + y > 0.999999:
        k = 0.999999 / (x + y)
        x, y = x * k, y * k
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def xyz_to_xy(xyz: np.ndarray) -> tuple[float, float]:
    """Convert CIE XYZ to xy chromaticity."""
    t = float(np.sum(xyz))
    if t <= 0.0:
        return D50_XY
    return float(xyz[0] / t), float(xyz[1] / t)


def xy_to_temp_tint_dng(xy: tuple[float, float]) -> tuple[float, float]:
    """Exact DNG SDK dng_temperature::Set_xy_coord -> (Temperature K, Tint)."""
    x, y = float(xy[0]), float(xy[1])
    den = 1.5 - x + 6.0 * y
    u = 2.0 * x / den
    v = 3.0 * y / den
    last_dt = last_du = last_dv = 0.0
    for i in range(1, 31):
        du = 1.0
        dv = float(ROBERTSON_TABLE[i, 3])
        ln = math.hypot(du, dv)
        du /= ln
        dv /= ln
        uu = u - float(ROBERTSON_TABLE[i, 1])
        vv = v - float(ROBERTSON_TABLE[i, 2])
        dt = -uu * dv + vv * du
        if dt <= 0.0 or i == 30:
            if dt > 0.0:
                dt = 0.0
            dt = -dt
            f = 0.0 if i == 1 else dt / (last_dt + dt)
            mired = ROBERTSON_TABLE[i - 1, 0] * f + ROBERTSON_TABLE[i, 0] * (1.0 - f)
            temp = 1.0e6 / mired if mired > 1e-9 else 50000.0
            uu = u - (ROBERTSON_TABLE[i - 1, 1] * f + ROBERTSON_TABLE[i, 1] * (1.0 - f))
            vv = v - (ROBERTSON_TABLE[i - 1, 2] * f + ROBERTSON_TABLE[i, 2] * (1.0 - f))
            du = du * (1.0 - f) + last_du * f
            dv = dv * (1.0 - f) + last_dv * f
            ln2 = math.hypot(du, dv)
            du /= ln2
            dv /= ln2
            return float(temp), float((uu * du + vv * dv) * (-3000.0))
        last_dt, last_du, last_dv = dt, du, dv
    return 5000.0, 0.0


def temp_tint_to_xy_dng(temp: float, tint: float = 0.0) -> tuple[float, float]:
    """Exact DNG SDK dng_temperature::Get_xy_coord -> (x, y)."""
    r = 1.0e6 / max(float(temp), 1667.0)
    offset = float(tint) / (-3000.0)
    for i in range(30):
        if r < ROBERTSON_TABLE[i + 1, 0] or i == 29:
            f = (ROBERTSON_TABLE[i + 1, 0] - r) / (
                ROBERTSON_TABLE[i + 1, 0] - ROBERTSON_TABLE[i, 0]
            )
            u = ROBERTSON_TABLE[i, 1] * f + ROBERTSON_TABLE[i + 1, 1] * (1.0 - f)
            v = ROBERTSON_TABLE[i, 2] * f + ROBERTSON_TABLE[i + 1, 2] * (1.0 - f)
            v1 = float(ROBERTSON_TABLE[i, 3])
            v2 = float(ROBERTSON_TABLE[i + 1, 3])
            l1, l2 = math.hypot(1.0, v1), math.hypot(1.0, v2)
            uu3 = (1.0 / l1) * f + (1.0 / l2) * (1.0 - f)
            vv3 = (v1 / l1) * f + (v2 / l2) * (1.0 - f)
            l3 = math.hypot(uu3, vv3)
            u += (uu3 / l3) * offset
            v += (vv3 / l3) * offset
            d = float(u - 4.0 * v + 2.0)
            return float(1.5 * u / d), float(v / d)
    return D50_XY


def xyz_to_temp_tint_robertson(xyz: np.ndarray) -> tuple[float, float]:
    """Phocus Robertson CCT & Tint used by x2d.py."""
    den = float(xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2])
    u = 4.0 * float(xyz[0]) / den
    v = 6.0 * float(xyz[1]) / den
    ds = [
        (-(u - ru) * sl + (v - rv)) / math.hypot(1.0, sl)
        for _, ru, rv, sl in ROBERTSON_TABLE
    ]
    for i in range(len(ROBERTSON_TABLE) - 1):
        if ds[i] * ds[i + 1] <= 0.0:
            f = abs(ds[i]) / (abs(ds[i]) + abs(ds[i + 1]) + 1e-18)
            mired = ROBERTSON_TABLE[i, 0] * (1.0 - f) + ROBERTSON_TABLE[i + 1, 0] * f
            temp = 1e6 / mired if mired > 1e-9 else 50000.0
            v0 = np.array([1.0, ROBERTSON_TABLE[i, 3]]) / math.hypot(
                1.0, ROBERTSON_TABLE[i, 3]
            )
            v1 = np.array([1.0, ROBERTSON_TABLE[i + 1, 3]]) / math.hypot(
                1.0, ROBERTSON_TABLE[i + 1, 3]
            )
            vi = v0 * (1.0 - f) + v1 * f
            vi /= np.linalg.norm(vi)
            uv0 = ROBERTSON_TABLE[i, 1:3] * (1.0 - f) + ROBERTSON_TABLE[i + 1, 1:3] * f
            return float(temp), float(np.dot(np.array([u, v]) - uv0, vi))
    return 5500.0, 0.0


def srgb_encode(x: np.ndarray) -> np.ndarray:
    """DNG SDK dng_function_GammaEncode_sRGB (handles values <= 1 and > 1)."""
    c = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.where(
        c <= 0.0031308,
        c * 12.92,
        1.055 * np.power(np.maximum(c, 0.0031308), 1.0 / 2.4) - 0.055,
    )


def srgb_decode(y: np.ndarray) -> np.ndarray:
    """Inverse of srgb_encode."""
    c = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
    thr = 0.0031308 * 12.92
    return np.where(
        c <= thr,
        c / 12.92,
        np.power((np.maximum(c, thr) + 0.055) / 1.055, 2.4),
    )


def fwd_lstar(x: np.ndarray) -> np.ndarray:
    """CIE L* normalized to [0, 1] for x in [0, 1]."""
    c = np.asarray(x, dtype=np.float64)
    lin = c * (24389.0 / 2700.0)
    pw = 1.16 * np.cbrt(np.maximum(c, 0.0)) - 0.16
    return np.where(c <= (216.0 / 24389.0), lin, pw)


def inv_lstar(t: np.ndarray) -> np.ndarray:
    """Inverse CIE L* from [0, 1] back to linear luminance."""
    c = np.asarray(t, dtype=np.float64)
    lin = c * (2700.0 / 24389.0)
    pw = ((c + 0.16) / 1.16) ** 3.0
    return np.where(c <= 0.08, lin, pw)
