# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""4-stage clean-room HNCS DNG Camera Profile (.dcp) compiler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    HASS_TO_PP_NORM,
    PP_TO_HASS_NORM,
    PROPHOTO_TO_XYZ_SDK,
    XYZ_D50_TO_HASS,
    srgb_decode,
    srgb_encode,
    white_xyz_from_cct_duv,
    xy_to_temp_tint_dng,
    xyz_to_xy,
)
from .dcp_io import (
    TAG_CALIBRATION_ILLUMINANT_1,
    TAG_CALIBRATION_ILLUMINANT_2,
    TAG_COLOR_MATRIX_1,
    TAG_COLOR_MATRIX_2,
    TAG_DEFAULT_BLACK_RENDER,
    TAG_FORWARD_MATRIX_1,
    TAG_FORWARD_MATRIX_2,
    TAG_PROFILE_COPYRIGHT,
    TAG_PROFILE_EMBED_POLICY,
    TAG_PROFILE_HUE_SAT_MAP_DATA_1,
    TAG_PROFILE_HUE_SAT_MAP_DATA_2,
    TAG_PROFILE_HUE_SAT_MAP_DIMS,
    TAG_PROFILE_HUE_SAT_MAP_ENCODING,
    TAG_PROFILE_LOOK_TABLE_DATA,
    TAG_PROFILE_LOOK_TABLE_DIMS,
    TAG_PROFILE_LOOK_TABLE_ENCODING,
    TAG_PROFILE_NAME,
    TAG_PROFILE_TONE_CURVE,
    TAG_UNIQUE_CAMERA_MODEL,
    ParsedDcp,
    parse_dcp,
    write_dcp,
)
from .dng_sim import (
    SplineAdobe,
    apply_hsv_table,
    hsv_to_rgb_dng,
    invert_hsm_2d,
    invert_tone_curve_hue_preserving,
    normalize_color_matrix,
    normalize_forward_matrix,
    rgb_to_hsv_dng,
)
from .x2d_hncs import (
    LOOK_DISPLAY_NAMES,
    LOOKS,
    X2dHncsData,
    apply_shadow_desat_only,
    compute_soft_hdr_p3_peak,
    hncs_tone_and_look_to_prophoto,
    interp_anchors,
    lookup_2d_ycc,
    scene_gain,
    solve_phocus_cct_from_white,
)


def _profile_title(
    look: str, tone: str, illuminants: str, auto_black: bool = False
) -> str:
    base = LOOK_DISPLAY_NAMES[look]
    if tone == "soft-hdr":
        base = f"{base} (Soft Highlight)" if look != "standard" else "HNCS - Soft Highlight"
    if auto_black:
        base = f"{base} (Auto Black)"
    if illuminants == "stda-d75":
        base = f"{base} [D75]"
    return base


def _mired_weight(cct: float, t1: float, t2: float) -> float:
    """Weight of the second illuminant, including reversed source order."""
    if t1 == t2:
        raise ValueError("Two distinct calibration temperatures are required")
    return float(np.clip((1 / cct - 1 / t1) / (1 / t2 - 1 / t1), 0, 1))


def _virtual_sensor(
    pp: np.ndarray, cct: float, src_dcp: ParsedDcp, x2d_adobe: ParsedDcp
) -> np.ndarray:
    """Bridge a constant-value grid once per CCT, shared by all tint samples."""
    w_s = _mired_weight(cct, src_dcp.t1_cie, src_dcp.t2_cie)
    if src_dcp.hsm1 is not None:
        hsm_s = src_dcp.hsm1 * (1.0 - w_s) + src_dcp.hsm2 * w_s
        pp = apply_hsv_table(pp, hsm_s, clip_value=False)

    w_d = _mired_weight(cct, x2d_adobe.t1_cie, x2d_adobe.t2_cie)
    if x2d_adobe.hsm1 is not None:
        hsm_d = x2d_adobe.hsm1 * (1.0 - w_d) + x2d_adobe.hsm2 * w_d
        pp = invert_hsm_2d(pp, hsm_d)

    # ProPhoto D50 -> Virtual X2D WB-neutralized RAW -> Hasselblad RGB
    fm_d = normalize_forward_matrix(x2d_adobe.fm1) * (
        1.0 - w_d
    ) + normalize_forward_matrix(x2d_adobe.fm2) * w_d
    # Normalize matrix so neutral (1,1,1) maps to neutral (1,1,1)
    m_pp_to_x2d_wb = np.linalg.inv(fm_d) @ PROPHOTO_TO_XYZ_SDK
    m_pp_to_x2d_wb = np.diag(1.0 / (m_pp_to_x2d_wb @ np.ones(3))) @ m_pp_to_x2d_wb

    return np.maximum(pp @ m_pp_to_x2d_wb.T, 0.0)


def _phocus_hsv(
    x2d_wb: np.ndarray, cct_phocus: float, x2d: X2dHncsData, is_repro: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ttab = float(int(np.clip(cct_phocus, 2000.0, x2d.tbl_max)))
    tmat = float(np.clip(cct_phocus, 2000.0, x2d.mat_max))
    mat_phocus = interp_anchors(x2d.matrices, tmat)
    cam_to_hass = XYZ_D50_TO_HASS @ mat_phocus
    cam_to_hass = np.diag(1.0 / (cam_to_hass @ np.ones(3))) @ cam_to_hass

    # Phocus 4.1.1 2D YCbCr ColorMap (scale-invariant, no dark_w)
    tbl = interp_anchors(x2d.repro_tables if is_repro else x2d.tables, ttab)
    hass_cm = lookup_2d_ycc(
        x2d_wb, tbl, x2d, cam_to_hass=cam_to_hass, apply_dark_desat=False
    )

    # Back to linear ProPhoto D50
    pp_out = np.maximum(hass_cm @ HASS_TO_PP_NORM.T, 0.0)
    return rgb_to_hsv_dng(pp_out)


def _build_stage2_hsm(
    src_dcp: ParsedDcp,
    x2d_adobe: ParsedDcp,
    x2d: X2dHncsData,
    *,
    is_repro: bool,
    illuminants: str,
    hd: int = 180,
    sd: int = 61,
) -> tuple[np.ndarray, np.ndarray]:
    """Compile dual-illuminant Stage 2 ProfileHueSatMapData1/2 (1, hd, sd, 3)."""
    h_vec = np.arange(hd, dtype=np.float64) * (6.0 / hd)
    s_vec = np.linspace(0.0, 1.0, sd, dtype=np.float64)
    hh, ss = np.meshgrid(h_vec, s_vec, indexing="ij")
    h_flat = hh.reshape(-1)
    s_flat = ss.reshape(-1)
    v_flat = np.full_like(h_flat, 0.5)
    pp_grid = hsv_to_rgb_dng(h_flat, s_flat, v_flat)

    # Fit at the illuminants actually written. The host clamps outside them,
    # while Phocus keeps changing. Give the wings limited influence on daylight.
    t1, t2 = src_dcp.t1_sdk, src_dcp.t2_sdk
    if illuminants == "stda-d75":
        t1, t2 = 2850.0, 7500.0
    mireds = np.linspace(1e6 / 6500, 1e6 / 2850, 45)
    core = 1e6 / mireds
    samples = [(t, 2.2 if t > 6000 or t < 3200 else 1.0) for t in core]
    samples.extend([
        (2400, 0.3), (2600, 0.7), (2700, 1.0),
        (7000, 1.0), (7500, 0.7), (8000, 0.3),
    ])

    weights, targets = [], []
    for cct, importance in samples:
        sensor = _virtual_sensor(pp_grid, cct, src_dcp, x2d_adobe)
        for duv, fraction in ((0.0, 0.5), (-0.006, 0.25), (0.006, 0.25)):
            white = white_xyz_from_cct_duv(cct, duv)
            _, temp = solve_phocus_cct_from_white(white, x2d_adobe, x2d)
            h, s, v = _phocus_hsv(sensor, temp, x2d, is_repro)
            dh = ((h - h_flat + 3.0) % 6.0 - 3.0) * 60.0
            ms = s / np.maximum(s_flat, 1e-6)
            mv = np.clip(v / v_flat, 0.1, 4.0)
            targets.append(np.stack([dh, ms, mv], axis=-1))

            sdk_temp, _ = xy_to_temp_tint_dng(xyz_to_xy(white))
            w = _mired_weight(sdk_temp, t1, t2)
            weights.append([1 - w, w, importance * fraction])

    data = np.asarray(targets)
    # Unwrap across illuminants before fitting hue and both scales together.
    hue = data[..., 0]
    ref = hue[len(hue) // 2].copy()
    hue[:] = ref + (hue - ref + 180.0) % 360.0 - 180.0
    design = np.asarray(weights)
    root = np.sqrt(design[:, 2:3])
    fit = np.linalg.pinv(design[:, :2] * root) * root.T
    tables = (fit @ data.reshape(len(data), -1)).reshape(2, 1, hd, sd, 3)
    tables[..., 0] = (tables[..., 0] + 180.0) % 360.0 - 180.0
    tables[..., 1:] = np.maximum(tables[..., 1:], [0.0, 1e-4])
    tables[..., 0, :] = [0.0, 1.0, 1.0]
    return tables[0].astype(np.float32), tables[1].astype(np.float32)


def _build_stage3_and_stage4(
    x2d: X2dHncsData,
    *,
    look: str,
    tone: str,
    src_baseline_ev: float,
    look_dims: tuple[int, int, int] = (144, 49, 64),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build Stage 3 ProfileToneCurve (256, 2) and Stage 4 ProfileLookTable (V, H, S, 3)."""
    s_hass = scene_gain(x2d, look, tone, src_baseline_ev)

    y_peak_p3 = (
        compute_soft_hdr_p3_peak(x2d, look, s_hass) if tone == "soft-hdr" else None
    )

    def _forward_post_to_pp(pp_in: np.ndarray) -> np.ndarray:
        hass = np.maximum(pp_in @ PP_TO_HASS_NORM.T, 0.0) * s_hass
        hass = apply_shadow_desat_only(hass)
        return hncs_tone_and_look_to_prophoto(
            hass, x2d, look, tone, y_peak_p3=y_peak_p3
        )

    # 1. Sample 256 control points along neutral axis with dense shadow spacing
    n_pts = 256
    t_grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    u_pts = 0.40 * t_grid + 0.60 * (t_grid**2)
    u_pts[0] = 0.0
    u_pts[-1] = 1.0
    neutral_in = np.stack([u_pts, u_pts, u_pts], axis=-1)
    pp_neut_out = _forward_post_to_pp(neutral_in)
    y_raw = pp_neut_out[:, 1].copy()
    y_raw[0] = 0.0

    # Keep the SDR spline invertible through a clipped white plateau.
    has_plateau = bool(np.any(y_raw[:-2] >= 0.9995))
    y_max_target = 0.9992 if has_plateau else 1.0
    y_pts = y_raw * y_max_target
    if has_plateau:
        eps_ramp = 1e-3
        for i in range(1, n_pts):
            min_step = eps_ramp * (u_pts[i] - u_pts[i - 1])
            if y_pts[i] <= y_pts[i - 1] + min_step:
                y_pts[i] = y_pts[i - 1] + min_step
        # Rescale so endpoint lands cleanly at 1.0
        y_pts = y_pts / y_pts[-1]
        # Iterative local smoothing around any Bezier ringing region until strictly increasing
        for _ in range(40):
            tab_4097 = SplineAdobe(np.stack([u_pts, y_pts], axis=-1)).table_4097()
            diffs = np.diff(tab_4097)
            if np.all(diffs > 0.0):
                break
            bad_x = (np.where(diffs <= 0.0)[0] + 0.5) / 4096.0
            touched = set()
            for bx in bad_x:
                ci = int(np.argmin(np.abs(u_pts - bx)))
                for idx in range(max(1, ci - 3), min(n_pts - 1, ci + 4)):
                    touched.add(idx)
            y_new = y_pts.copy()
            for idx in touched:
                # 3-point weighted smoothing preserving monotonicity
                y_new[idx] = 0.25 * y_pts[idx - 1] + 0.50 * y_pts[idx] + 0.25 * y_pts[idx + 1]
            y_pts = y_new
            for i in range(1, n_pts):
                min_step = eps_ramp * (u_pts[i] - u_pts[i - 1])
                if y_pts[i] <= y_pts[i - 1] + min_step:
                    y_pts[i] = y_pts[i - 1] + min_step
            y_pts = y_pts / y_pts[-1]
    else:
        for i in range(1, n_pts):
            min_step = 1e-4 * (u_pts[i] - u_pts[i - 1])
            if y_pts[i] <= y_pts[i - 1] + min_step:
                y_pts[i] = y_pts[i - 1] + min_step
        # SDR mandates (1,1). Localize missing headroom to the white end
        # instead of rescaling every midtone (especially Old Standard).
        y_pts += (1.0 - y_pts[-1]) * u_pts**64

    y_pts[0] = 0.0
    y_pts[-1] = 1.0
    tone_pts = np.stack([u_pts, y_pts], axis=-1)
    spline = SplineAdobe(tone_pts)
    tab_4097 = spline.table_4097()

    if not np.all(np.diff(tab_4097) > 0.0):
        raise RuntimeError(
            f"ProfileToneCurve spline failed strict monotonicity for {look}/{tone}"
        )

    # 2. Build 3D ProfileLookTable (Dims = [hd, sd, vd], array shape (vd, hd, sd, 3))
    # DNG SDK ProfileLookTableEncoding = 1 (sRGB):
    #   v_enc = srgb_encode(v_linear), indexed linearly on v_enc in [0, 1],
    #   output v_out_linear = srgb_decode(clip(v_enc * valScale, 0, 1)).
    hd, sd, vd = look_dims
    h_vec = np.arange(hd, dtype=np.float64) * (6.0 / hd)
    s_vec = np.linspace(0.0, 1.0, sd, dtype=np.float64)
    v_enc_vec = np.linspace(0.0, 1.0, vd, dtype=np.float64)
    v_lin_vec = srgb_decode(v_enc_vec)
    # Use small positive floor at v_idx == 0 to capture smooth toe limit
    v_lin_eval = np.maximum(v_lin_vec, 1e-5)
    v_enc_eval = srgb_encode(v_lin_eval)

    # Build (vd, hd, sd) grid
    vv, hh, ss = np.meshgrid(v_lin_eval, h_vec, s_vec, indexing="ij")
    vv_enc = np.broadcast_to(v_enc_eval[:, None, None], vv.shape)

    pp_in = hsv_to_rgb_dng(hh.reshape(-1), ss.reshape(-1), vv.reshape(-1))
    pp_target = _forward_post_to_pp(pp_in)
    # Match slight plateau scaling near peak white so pre-curve targets stay invertible
    pp_target = pp_target * float(y_max_target)
    x_pre_curve = invert_tone_curve_hue_preserving(pp_target, tab_4097)

    h_x, s_x, v_x = rgb_to_hsv_dng(np.clip(x_pre_curve, 0.0, 1.0))
    v_enc_x = srgb_encode(np.clip(v_x, 0.0, 1.0))

    h_in_flat = hh.reshape(-1)
    s_in_flat = ss.reshape(-1)
    v_enc_in_flat = vv_enc.reshape(-1)

    dh = ((h_x - h_in_flat + 3.0) % 6.0 - 3.0) * (360.0 / 6.0)
    ms = np.where(s_in_flat > 1e-6, s_x / np.maximum(s_in_flat, 1e-6), 1.0)
    mv = v_enc_x / np.maximum(v_enc_in_flat, 1e-9)

    # Rounding in the P3 matrix gives clipped whites a tiny residual hue.
    # Do not interpolate that arbitrary angle into neighbouring highlights.
    achromatic = np.ptp(pp_target, axis=1) <= 5e-4 * pp_target.max(axis=1)
    dh[achromatic] = 0.0
    ms[achromatic] = 0.0

    look_tbl = np.stack(
        [dh, np.maximum(ms, 0.0), np.maximum(mv, 0.0)], axis=-1
    ).reshape(vd, hd, sd, 3)

    # Hard-enforce neutral gray axis (s == 0): dH=0, satScale=1, valScale=1
    look_tbl[:, :, 0, 0] = 0.0
    look_tbl[:, :, 0, 1] = 1.0
    look_tbl[:, :, 0, 2] = 1.0

    # At v == 0 (pure black), prevent extreme valScale extrapolation on saturated corners
    look_tbl[0, :, :, 0] = look_tbl[1, :, :, 0]
    look_tbl[0, :, :, 1] = look_tbl[1, :, :, 1]
    look_tbl[0, :, 0, :] = [0.0, 1.0, 1.0]

    return (
        tone_pts.astype(np.float32),
        look_tbl.astype(np.float32),
        s_hass,
    )


def _extrapolate_d75_matrices(src_dcp: ParsedDcp) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute D75 (7500K) ColorMatrix2 & ForwardMatrix2 from source StdA (2850K) + D65 (6500K)."""
    t1 = src_dcp.t1_sdk
    t2 = src_dcp.t2_sdk
    cm1 = normalize_color_matrix(src_dcp.cm1)
    cm2 = normalize_color_matrix(src_dcp.cm2)
    m_d75 = (1.0 / 7500.0 - 1.0 / t1) / (1.0 / t2 - 1.0 / t1)
    cm_d75 = (1.0 - m_d75) * cm1 + m_d75 * cm2

    fm2 = normalize_forward_matrix(src_dcp.fm2)
    # Clamp FM above 6500K (per DNG standard clamped mired behavior) -> matches D65 matrix
    return cm_d75, fm2


def compile_hncs_dcp(
    src_dcp_path: Path | str,
    x2d_dcp_path: Path | str,
    x2d_data: X2dHncsData,
    *,
    look: str = "standard",
    tone: str = "phocus-sdr",
    illuminants: str = "stda-d65",
    auto_black: bool = False,
    profile_name: str | None = None,
    hsm_dims: tuple[int, int] = (180, 61),
    look_dims: tuple[int, int, int] = (144, 49, 64),
    stage2_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[tuple[int, int, Any]], str, float]:
    """Compile a clean-room dual-illuminant HNCS .dcp tag specification.

    Returns (tags_spec, resolved_profile_name, s_hass_scale).
    """
    if look not in LOOKS:
        raise ValueError(f"look must be one of {LOOKS}, got '{look}'")
    if tone not in ("phocus-sdr", "soft-hdr"):
        raise ValueError(f"tone must be 'phocus-sdr' or 'soft-hdr', got '{tone}'")
    if illuminants not in ("stda-d65", "stda-d75"):
        raise ValueError(
            f"illuminants must be 'stda-d65' or 'stda-d75', got '{illuminants}'"
        )

    src_dcp = parse_dcp(src_dcp_path)
    x2d_adobe = parse_dcp(x2d_dcp_path)

    for profile in (src_dcp, x2d_adobe):
        if profile.hsm1 is not None and profile.hsm1.shape[0] != 1:
            raise ValueError(f"{profile.model}: expected a value-independent HueSatMap")
    if x2d_adobe.fm1 is None:
        raise ValueError("The virtual X2D profile requires ForwardMatrix tags")
    if illuminants == "stda-d75" and (src_dcp.ill1, src_dcp.ill2) != (17, 21):
        raise ValueError("The legacy D75 option requires a StdA/D65 source")

    cm1 = src_dcp.cm1
    fm1 = src_dcp.fm1
    if illuminants == "stda-d65":
        ill1 = src_dcp.ill1
        ill2 = src_dcp.ill2
        cm2 = src_dcp.cm2
        fm2 = src_dcp.fm2
    else:
        ill1 = 17  # Standard Light A
        ill2 = 22  # D75
        cm2, fm2 = _extrapolate_d75_matrices(src_dcp)

    is_repro = look == "reproduction"
    hd, sd = hsm_dims
    cache_key = (
        Path(src_dcp_path).resolve(), Path(x2d_dcp_path).resolve(),
        id(x2d_data), is_repro, illuminants, hd, sd,
    )
    if stage2_cache is not None and cache_key in stage2_cache:
        hsm1, hsm2 = stage2_cache[cache_key]
    else:
        hsm1, hsm2 = _build_stage2_hsm(
            src_dcp,
            x2d_adobe,
            x2d_data,
            is_repro=is_repro,
            illuminants=illuminants,
            hd=hd,
            sd=sd,
        )
        if stage2_cache is not None:
            stage2_cache[cache_key] = (hsm1, hsm2)

    tone_curve, look_table, s_hass = _build_stage3_and_stage4(
        x2d_data,
        look=look,
        tone=tone,
        src_baseline_ev=src_dcp.baseline_exposure_offset,
        look_dims=look_dims,
    )

    resolved_name = profile_name or _profile_title(
        look, tone, illuminants, auto_black=auto_black
    )
    l_hd, l_sd, l_vd = look_dims

    tags_spec: list[tuple[int, int, Any]] = [
        (TAG_UNIQUE_CAMERA_MODEL, 2, src_dcp.model),
        (TAG_COLOR_MATRIX_1, 10, cm1.reshape(-1)),
        (TAG_COLOR_MATRIX_2, 10, cm2.reshape(-1)),
        (TAG_CALIBRATION_ILLUMINANT_1, 3, [ill1]),
        (TAG_CALIBRATION_ILLUMINANT_2, 3, [ill2]),
        (TAG_PROFILE_NAME, 2, resolved_name),
        (TAG_PROFILE_HUE_SAT_MAP_DIMS, 4, [hd, sd, 1]),
        (TAG_PROFILE_HUE_SAT_MAP_DATA_1, 11, hsm1.reshape(-1)),
        (TAG_PROFILE_HUE_SAT_MAP_DATA_2, 11, hsm2.reshape(-1)),
        (TAG_PROFILE_TONE_CURVE, 11, tone_curve.reshape(-1)),
        (TAG_PROFILE_EMBED_POLICY, 4, [0]),
        (
            TAG_PROFILE_COPYRIGHT,
            2,
            "Unofficial clean-room HNCS profile (GPLNC-1.0, based on AnyCam X2D 100C reverse engineering; not affiliated with Hasselblad, Canon, or Adobe)",
        ),
        (TAG_PROFILE_LOOK_TABLE_DIMS, 4, [l_hd, l_sd, l_vd]),
        (TAG_PROFILE_LOOK_TABLE_DATA, 11, look_table.reshape(-1)),
        (TAG_PROFILE_HUE_SAT_MAP_ENCODING, 4, [0]),
        (TAG_PROFILE_LOOK_TABLE_ENCODING, 4, [1]),
        (TAG_DEFAULT_BLACK_RENDER, 4, [0 if auto_black else 1]),
    ]
    if fm1 is not None and fm2 is not None:
        tags_spec.append((TAG_FORWARD_MATRIX_1, 10, fm1.reshape(-1)))
        tags_spec.append((TAG_FORWARD_MATRIX_2, 10, fm2.reshape(-1)))

    return tags_spec, resolved_name, s_hass


def save_compiled_dcp(
    out_path: Path | str,
    src_dcp_path: Path | str,
    x2d_dcp_path: Path | str,
    x2d_data: X2dHncsData,
    **kwargs: Any,
) -> tuple[Path, str, float]:
    """Compile and write an HNCS .dcp file to `out_path`."""
    tags_spec, prof_name, s_hass = compile_hncs_dcp(
        src_dcp_path, x2d_dcp_path, x2d_data, **kwargs
    )
    written = write_dcp(out_path, tags_spec)
    return written, prof_name, s_hass
