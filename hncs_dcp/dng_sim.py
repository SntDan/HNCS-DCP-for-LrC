# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Exact NumPy port of Adobe DNG SDK camera-to-sRGB pipeline and HSV table tools."""

from __future__ import annotations

import numpy as np

from .constants import (
    D50_XY,
    D50_XYZ,
    PROPHOTO_TO_XYZ_SDK,
    XYZ_D65,
    XYZ_TO_PROPHOTO_SDK,
    cat_bradford,
    srgb_decode,
    srgb_encode,
    xy_to_temp_tint_dng,
    xy_to_xyz,
    xyz_to_xy,
)
from .dcp_io import ParsedDcp

# XYZ_D50 -> linear sRGB (Bradford adapted D50 -> D65)
_CAT_D50_D65 = cat_bradford(D50_XYZ, XYZ_D65)
_XYZ_D65_TO_SRGB = np.linalg.inv(
    np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
)
PROPHOTO_TO_SRGB_LINEAR = _XYZ_D65_TO_SRGB @ _CAT_D50_D65 @ PROPHOTO_TO_XYZ_SDK


def normalize_forward_matrix(fm: np.ndarray | None) -> np.ndarray | None:
    """DNG SDK NormalizeForwardMatrix: FM * [1, 1, 1]^T == D50_XYZ."""
    if fm is None:
        return None
    row_sums = fm @ np.ones(3, dtype=np.float64)
    return np.diag(D50_XYZ / row_sums) @ fm


def normalize_color_matrix(cm: np.ndarray) -> np.ndarray:
    """DNG SDK NormalizeColorMatrix: scale so max(CM * D50_XYZ) == 1 if outside [0.99, 1.01]."""
    mx = float(np.max(cm @ D50_XYZ))
    if mx > 0.0 and (mx < 0.99 or mx > 1.01):
        return cm / mx
    return cm.copy()


def rgb_to_hsv_dng(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DNG SDK DNG_RGBtoHSV: returns (h in [0, 6), s in [0, 1], v)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = np.max(rgb, axis=-1)
    gap = v - np.min(rgb, axis=-1)
    ok = gap > 0.0
    sg = np.where(ok, gap, 1.0)
    sv = np.where(v > 0.0, v, 1.0)
    h = np.where(
        r == v,
        (g - b) / sg,
        np.where(g == v, 2.0 + (b - r) / sg, 4.0 + (r - g) / sg),
    )
    h = np.where(h < 0.0, h + 6.0, h)
    h = np.where(ok, h, 0.0)
    s = np.where(ok, gap / sv, 0.0)
    return h, s, v


def hsv_to_rgb_dng(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """DNG SDK DNG_HSVtoRGB."""
    hm = np.mod(h, 6.0)
    i = np.floor(hm).astype(np.int64)
    f = hm - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.choose(i, [v, q, p, p, t, v], mode="clip")
    g = np.choose(i, [t, v, v, q, p, p], mode="clip")
    b = np.choose(i, [p, p, t, v, v, q], mode="clip")
    gray = s <= 0.0
    return np.stack(
        [
            np.where(gray, v, r),
            np.where(gray, v, g),
            np.where(gray, v, b),
        ],
        axis=-1,
    )


def lookup_hsv_table(
    h: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    table: np.ndarray,
    encoding: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lookup (dH_deg, satScale, valScale) and v_encoded from a (V, H, S, 3) table."""
    vd, hd, sd, _ = table.shape
    h_scale = 0.0 if hd < 2 else hd / 6.0
    hs = np.mod(h, 6.0) * h_scale
    ss = np.clip(s, 0.0, 1.0) * (sd - 1)
    h0 = np.floor(hs).astype(np.int64)
    s0 = np.minimum(np.floor(ss).astype(np.int64), max(0, sd - 2))
    h1 = h0 + 1
    wrap = h0 >= hd - 1
    h0 = np.where(wrap, hd - 1, h0)
    h1 = np.where(wrap, 0, h1)
    hf1 = hs - h0
    sf1 = ss - s0
    hf0, sf0 = 1.0 - hf1, 1.0 - sf1

    if vd < 2:
        v_enc = v
        e00 = table[0, h0, s0]
        e01 = table[0, h1, s0]
        e10 = table[0, h0, s0 + 1]
        e11 = table[0, h1, s0 + 1]
        a = hf0[..., None] * e00 + hf1[..., None] * e01
        b = hf0[..., None] * e10 + hf1[..., None] * e11
        return sf0[..., None] * a + sf1[..., None] * b, v_enc

    v_enc = srgb_encode(np.clip(v, 0.0, 1.0)) if encoding == 1 else v
    vs = np.clip(v_enc, 0.0, 1.0) * (vd - 1)
    v0 = np.minimum(np.floor(vs).astype(np.int64), vd - 2)
    vf1 = vs - v0
    vf0 = 1.0 - vf1

    def _plane(vi: np.ndarray) -> np.ndarray:
        e00 = table[vi, h0, s0]
        e01 = table[vi, h1, s0]
        e10 = table[vi, h0, s0 + 1]
        e11 = table[vi, h1, s0 + 1]
        a = hf0[..., None] * e00 + hf1[..., None] * e01
        b = hf0[..., None] * e10 + hf1[..., None] * e11
        return sf0[..., None] * a + sf1[..., None] * b

    deltas = vf0[..., None] * _plane(v0) + vf1[..., None] * _plane(v0 + 1)
    return deltas, v_enc


def apply_hsv_table(rgb: np.ndarray, table: np.ndarray, encoding: int = 0) -> np.ndarray:
    """Exact DNG SDK RefBaselineHueSatMap for HueSatMap (V=1) or LookTable (V>=2)."""
    if table.shape[0] < 2 and encoding == 1:
        x = srgb_encode(np.maximum(rgb, 0.0))
        h, s, v = rgb_to_hsv_dng(x)
        deltas, _ = lookup_hsv_table(h, s, v, table, encoding=0)
        h_out = h + deltas[..., 0] * (6.0 / 360.0)
        s_out = np.clip(s * deltas[..., 1], 0.0, 1.0)
        v_out = np.maximum(v * deltas[..., 2], 0.0)
        return srgb_decode(hsv_to_rgb_dng(h_out, s_out, v_out))
    h, s, v = rgb_to_hsv_dng(rgb)
    deltas, v_enc = lookup_hsv_table(h, s, v, table, encoding=encoding)
    h_out = h + deltas[..., 0] * (6.0 / 360.0)
    s_out = np.clip(s * deltas[..., 1], 0.0, 1.0)
    if table.shape[0] < 2:
        v_out_enc = np.maximum(v_enc * deltas[..., 2], 0.0)
        v_out = srgb_decode(v_out_enc) if encoding == 1 else v_out_enc
    else:
        v_out_enc = np.clip(v_enc * deltas[..., 2], 0.0, 1.0)
        v_out = srgb_decode(v_out_enc) if encoding == 1 else v_out_enc
    return hsv_to_rgb_dng(h_out, s_out, v_out)


def build_inverse_hsm_2d(
    table: np.ndarray, hd_inv: int = 360, sd_inv: int = 101, rounds: int = 80
) -> np.ndarray:
    """Precompute an inverse 2D HueSatMap table (1, hd_inv, sd_inv, 3)."""
    if table.shape[0] != 1:
        raise ValueError("2D inverse requires V=1 HueSatMap")
    hg = np.arange(hd_inv, dtype=np.float64) * (6.0 / hd_inv)
    sg = np.linspace(0.0, 1.0, sd_inv, dtype=np.float64)
    hh, ss = np.meshgrid(hg, sg, indexing="ij")
    h1 = hh.reshape(-1)
    s1 = ss.reshape(-1)
    h = h1.copy()
    s = s1.copy()
    v_dummy = np.ones_like(h)
    for _ in range(rounds):
        deltas, _ = lookup_hsv_table(h, s, v_dummy, table, encoding=0)
        h = np.mod(h1 - deltas[..., 0] * (6.0 / 360.0), 6.0)
        s = np.clip(s1 / np.maximum(deltas[..., 1], 1e-4), 0.0, 1.0)
    deltas, _ = lookup_hsv_table(h, s, v_dummy, table, encoding=0)
    dh = ((h - h1 + 3.0) % 6.0 - 3.0) * (360.0 / 6.0)
    ms = np.where(
        s1 > 1e-6,
        s / np.maximum(s1, 1e-6),
        1.0 / np.maximum(deltas[..., 1], 1e-4),
    )
    mv = 1.0 / np.maximum(deltas[..., 2], 1e-4)
    return np.stack([dh, ms, mv], axis=-1).reshape(1, hd_inv, sd_inv, 3)


def invert_hsm_2d(
    rgb: np.ndarray,
    table: np.ndarray,
    inv_table: np.ndarray | None = None,
    encoding: int = 0,
    rounds: int = 40,
) -> np.ndarray:
    """Invert a 2D (V=1) HueSatMap on linear ProPhoto RGB."""
    x = srgb_encode(np.maximum(rgb, 0.0)) if encoding == 1 else np.maximum(rgb, 0.0)
    h1, s1, v1 = rgb_to_hsv_dng(x)
    if inv_table is not None:
        d0, _ = lookup_hsv_table(h1, s1, v1, inv_table, encoding=0)
        h = np.mod(h1 + d0[..., 0] * (6.0 / 360.0), 6.0)
        s = np.clip(s1 * d0[..., 1], 0.0, 1.0)
        n_iters = 4
    else:
        h = h1.copy()
        s = s1.copy()
        n_iters = rounds
    for _ in range(n_iters):
        deltas, _ = lookup_hsv_table(h, s, v1, table, encoding=0)
        h = np.mod(h1 - deltas[..., 0] * (6.0 / 360.0), 6.0)
        s = np.clip(s1 / np.maximum(deltas[..., 1], 1e-4), 0.0, 1.0)
    deltas, _ = lookup_hsv_table(h, s, v1, table, encoding=0)
    out = hsv_to_rgb_dng(h, s, v1 / np.maximum(deltas[..., 2], 1e-4))
    return srgb_decode(out) if encoding == 1 else out


class SplineAdobe:
    """Exact port of Adobe DNG SDK dng_spline_solver (dng_spline.cpp)."""

    def __init__(self, points: np.ndarray):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self.X = pts[:, 0].copy()
        self.Y = pts[:, 1].copy()
        X, Y = self.X, self.Y
        n = len(X)
        if n < 2:
            raise ValueError("Tone curve must contain at least 2 points")
        S = np.zeros(n, dtype=np.float64)
        A = X[1] - X[0]
        B = (Y[1] - Y[0]) / A
        S[0] = B
        for j in range(2, n):
            C = X[j] - X[j - 1]
            D = (Y[j] - Y[j - 1]) / C
            S[j - 1] = (B * C + D * A) / (A + C)
            A, B = C, D
        S[n - 1] = 2.0 * B - S[n - 2]
        S[0] = 2.0 * S[0] - S[1]
        if n > 2:
            E = np.zeros(n, dtype=np.float64)
            F = np.zeros(n, dtype=np.float64)
            G = np.zeros(n, dtype=np.float64)
            F[0] = 0.5
            E[n - 1] = 0.5
            G[0] = 0.75 * (S[0] + S[1])
            G[n - 1] = 0.75 * (S[n - 2] + S[n - 1])
            for j in range(1, n - 1):
                A = (X[j + 1] - X[j - 1]) * 2.0
                E[j] = (X[j + 1] - X[j]) / A
                F[j] = (X[j] - X[j - 1]) / A
                G[j] = 1.5 * S[j]
            for j in range(1, n):
                A = 1.0 - F[j - 1] * E[j]
                if j != n - 1:
                    F[j] /= A
                G[j] = (G[j] - G[j - 1] * E[j]) / A
            for j in range(n - 2, -1, -1):
                G[j] = G[j] - F[j] * G[j + 1]
            S = G
        self.S = S

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        X, Y, S = self.X, self.Y, self.S
        j = np.clip(np.searchsorted(X, x, side="left"), 1, len(X) - 1)
        x0, x1 = X[j - 1], X[j]
        y0, y1 = Y[j - 1], Y[j]
        s0, s1 = S[j - 1], S[j]
        A = x1 - x0
        B = (x - x0) / A
        C = (x1 - x) / A
        d = (
            (y0 * (2.0 - C + B) + s0 * A * B) * C * C
            + (y1 * (2.0 - B + C) - s1 * A * C) * B * B
        )
        return np.where(x <= X[0], Y[0], np.where(x >= X[-1], Y[-1], d))

    def table_4097(self) -> np.ndarray:
        """Build DNG SDK 4097-entry 1D tone table over [0, 1]."""
        grid = np.arange(4097, dtype=np.float64) / 4096.0
        return np.clip(self(grid), 0.0, 1.0)


def apply_tone_curve_hue_preserving(rgb: np.ndarray, tab_4097: np.ndarray) -> np.ndarray:
    """Exact DNG SDK RefBaselineRGBTone on linear ProPhoto RGB."""
    grid = np.arange(4097, dtype=np.float64) / 4096.0
    hi = np.max(rgb, axis=-1, keepdims=True)
    lo = np.min(rgb, axis=-1, keepdims=True)
    hi_t = np.interp(np.clip(hi, 0.0, 1.0), grid, tab_4097)
    lo_t = np.interp(np.clip(lo, 0.0, 1.0), grid, tab_4097)
    span = hi - lo
    ok = span > 0.0
    return np.where(ok, lo_t + (hi_t - lo_t) * (rgb - lo) / np.where(ok, span, 1.0), hi_t)


def invert_tone_curve_hue_preserving(
    target_rgb: np.ndarray, tab_4097: np.ndarray
) -> np.ndarray:
    """Closed-form inverse of RefBaselineRGBTone on linear ProPhoto RGB."""
    grid = np.arange(4097, dtype=np.float64) / 4096.0
    t_min, t_max = float(tab_4097[0]), float(tab_4097[-1])
    p = np.clip(target_rgb, t_min, t_max)
    hi = np.max(p, axis=-1, keepdims=True)
    lo = np.min(p, axis=-1, keepdims=True)
    x_hi = np.interp(hi, tab_4097, grid)
    x_lo = np.interp(lo, tab_4097, grid)
    span = hi - lo
    ok = span > 1e-12
    return np.where(ok, x_lo + (x_hi - x_lo) * (p - lo) / np.where(ok, span, 1.0), x_hi)


class DngColorSpec:
    """Exact DNG SDK dng_color_spec dual-illuminant engine."""

    def __init__(self, prof: ParsedDcp):
        self.prof = prof
        t1 = prof.t1_sdk
        t2 = prof.t2_sdk
        cm1 = normalize_color_matrix(prof.cm1)
        cm2 = normalize_color_matrix(prof.cm2)
        fm1 = normalize_forward_matrix(prof.fm1)
        fm2 = normalize_forward_matrix(prof.fm2)
        self.swap_hsm = False
        if t1 > t2:
            t1, t2 = t2, t1
            cm1, cm2 = cm2, cm1
            fm1, fm2 = fm2, fm1
            self.swap_hsm = True
        self.t1 = t1
        self.t2 = t2
        self.cm1 = cm1
        self.cm2 = cm2
        self.fm1 = fm1
        self.fm2 = fm2

    def weight(self, xy: tuple[float, float]) -> float:
        t, _ = xy_to_temp_tint_dng(xy)
        if t <= self.t1:
            return 1.0
        if t >= self.t2:
            return 0.0
        return float((1.0 / t - 1.0 / self.t2) / (1.0 / self.t1 - 1.0 / self.t2))

    def xyz_to_camera(self, xy: tuple[float, float]) -> np.ndarray:
        g = self.weight(xy)
        return g * self.cm1 + (1.0 - g) * self.cm2

    def forward_matrix(self, xy: tuple[float, float]) -> np.ndarray | None:
        if self.fm1 is None:
            return None
        g = self.weight(xy)
        return g * self.fm1 + (1.0 - g) * self.fm2

    def neutral_to_xy(self, neutral: np.ndarray) -> tuple[float, float]:
        n = np.asarray(neutral, dtype=np.float64)
        last = D50_XY
        for it in range(30):
            nxt = xyz_to_xy(np.linalg.solve(self.xyz_to_camera(last), n))
            if abs(nxt[0] - last[0]) + abs(nxt[1] - last[1]) < 1e-7:
                return nxt
            if it == 29:
                nxt = ((last[0] + nxt[0]) * 0.5, (last[1] + nxt[1]) * 0.5)
            last = nxt
        return last

    def camera_to_pcs(self, xy: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        cm = self.xyz_to_camera(xy)
        white = cm @ xy_to_xyz(xy)
        mx = float(np.max(white))
        white = np.clip(white / mx, 0.001, 1.0)
        fm = self.forward_matrix(xy)
        if fm is not None:
            return fm @ np.diag(1.0 / white), white
        pcs_to_cam = cm @ cat_bradford(D50_XYZ, xy_to_xyz(xy))
        scale = float(np.max(pcs_to_cam @ D50_XYZ))
        return np.linalg.inv(pcs_to_cam / scale), white

    def interpolated_hsm(self, xy: tuple[float, float]) -> np.ndarray | None:
        if self.prof.hsm1 is None:
            return None
        if self.prof.hsm2 is None:
            return self.prof.hsm1
        g = self.weight(xy)
        if self.swap_hsm:
            g = 1.0 - g
        return g * self.prof.hsm1 + (1.0 - g) * self.prof.hsm2


def render_dcp_to_srgb(
    cam_rgb: np.ndarray,
    wb_neutral: np.ndarray,
    prof: ParsedDcp,
    exposure_ev: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate exact Adobe DNG SDK / LrC rendering of `cam_rgb` through `prof`.

    Returns (srgb_oetf, prophoto_linear_final).
    """
    cam = np.atleast_2d(np.asarray(cam_rgb, dtype=np.float64))
    spec = DngColorSpec(prof)
    xy = spec.neutral_to_xy(wb_neutral)
    cam2pcs, cam_white = spec.camera_to_pcs(xy)

    # 1. Camera RGB -> clipped ProPhoto D50 linear
    cam_clipped = np.minimum(cam, cam_white)
    pp = np.clip(cam_clipped @ (XYZ_TO_PROPHOTO_SDK @ cam2pcs).T, 0.0, 1.0)

    # 2. Dual-illuminant HueSatMap
    hsm = spec.interpolated_hsm(xy)
    if hsm is not None:
        pp = apply_hsv_table(pp, hsm, encoding=prof.hsm_encoding)

    # 3. Exposure ramp (assume 0 EV baseline offset for our clean profiles)
    expo = exposure_ev + prof.baseline_exposure_offset
    if expo > 0.0:
        pp = np.clip(pp * (2.0**expo), 0.0, 1.0)

    # 4. 3D ProfileLookTable
    if prof.look is not None:
        pp = apply_hsv_table(pp, prof.look, encoding=prof.look_encoding)

    # 5. ProfileToneCurve (hue-preserving)
    if prof.tone_curve is not None:
        tab_4097 = SplineAdobe(prof.tone_curve).table_4097()
        pp = apply_tone_curve_hue_preserving(pp, tab_4097)

    # 6. Negative exposure (if expo < 0)
    if expo < 0.0:
        slope = 2.0**expo
        a = (16.0 / 9.0) * (1.0 - slope)
        b = slope - 0.5 * a
        c = 1.0 - a - b
        pp = np.where(pp <= 0.25, pp * slope, (a * pp + b) * pp + c)

    # 7. ProPhoto D50 -> sRGB D65 OETF
    srgb_lin = np.clip(pp @ PROPHOTO_TO_SRGB_LINEAR.T, 0.0, 1.0)
    return srgb_encode(srgb_lin), pp
