# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Verification & CIEDE2000 benchmark suite for HNCS-DCP-for-LrC."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hncs_dcp.cli import _parse_targets
from hncs_dcp.compiler import compile_hncs_dcp
from hncs_dcp.constants import (
    D50_XYZ,
    HASS_TO_P3,
    HASS_TO_PP_NORM,
    HASS_TO_XYZ_D50,
    XYZ_D50,
    PROPHOTO_TO_XYZ_SDK,
    SRGB_TO_XYZ_D65,
    XYZ_D65,
    xyz_to_xy,
    srgb_decode,
    white_xyz_from_cct_duv,
    xy_to_temp_tint_dng,
)
from hncs_dcp.dcp_io import (
    TAG_BASELINE_EXPOSURE_OFFSET,
    TAG_PROFILE_CALIBRATION_SIGNATURE,
    find_camera_dcp,
    find_x2d_adobe_dcp,
    parse_dcp,
    read_dcp_tags,
    write_dcp,
)
from hncs_dcp.dng_sim import (
    DngColorSpec,
    SplineAdobe,
    apply_hsv_table,
    apply_tone_curve_hue_preserving,
    build_inverse_hsm_2d,
    invert_hsm_2d,
    render_dcp_to_srgb,
)
from hncs_dcp.x2d_hncs import (
    EXPECTED_X2D_BIN_SHA256,
    apply_shadow_desat_only,
    ensure_x2d_asset,
    eval_1d_np,
    inv_lstar,
    load_x2d_hncs,
    render_ground_truth_hncs,
)


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB OETF [0, 1] -> CIELAB (D65)."""
    lin = srgb_decode(np.clip(srgb, 0.0, 1.0))
    xyz = lin @ SRGB_TO_XYZ_D65.T
    t = xyz / XYZ_D65
    d = 6.0 / 29.0
    f = np.where(t > d**3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * d * d) + 4.0 / 29.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Exact CIEDE2000 delta E between two (N, 3) Lab arrays."""
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cb = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt(Cb**7 / (Cb**7 + 25.0**7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where((C1p * C2p) == 0.0, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2.0))
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hbp = np.where(
        np.abs(h1p - h2p) > 180.0,
        0.5 * (h1p + h2p + 360.0) % 360.0,
        0.5 * (h1p + h2p),
    )
    hbp = np.where((C1p * C2p) == 0.0, h1p + h2p, hbp)
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbp))
        + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0))
    )
    dth = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * np.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))
    SL = 1.0 + 0.015 * (Lbp - 50.0) ** 2 / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dth)) * RC
    return np.sqrt(
        (dLp / SL) ** 2
        + (dCp / SC) ** 2
        + (dHp / SH) ** 2
        + RT * (dCp / SC) * (dHp / SH)
    )


def sample_camera_colors(
    spec_src: DngColorSpec, wb_neutral: np.ndarray, n_colors: int = 2500
) -> tuple[np.ndarray, np.ndarray]:
    """Generate stratified realistic Canon R6 II camera RGB colors + neutral ramp."""
    rng = np.random.default_rng(12345)
    xy = spec_src.neutral_to_xy(wb_neutral)
    cam2pcs, cam_white = spec_src.camera_to_pcs(xy)
    pcs2cam = np.linalg.inv(cam2pcs)

    # Generate valid ProPhoto RGBs inside [0.005, 0.85] with varied saturation
    hues = rng.uniform(0.0, 1.0, n_colors)
    sats = np.concatenate(
        [
            rng.uniform(0.02, 0.20, n_colors // 3),
            rng.uniform(0.20, 0.55, n_colors // 3),
            rng.uniform(0.55, 0.88, n_colors - 2 * (n_colors // 3)),
        ]
    )
    vals = np.concatenate(
        [
            rng.uniform(0.015, 0.12, n_colors // 3),
            rng.uniform(0.12, 0.45, n_colors // 3),
            rng.uniform(0.45, 0.85, n_colors - 2 * (n_colors // 3)),
        ]
    )
    rng.shuffle(vals)
    # Build HSV -> ProPhoto linear
    i = np.floor(hues * 6.0).astype(int) % 6
    f = hues * 6.0 - np.floor(hues * 6.0)
    p = vals * (1.0 - sats)
    q = vals * (1.0 - sats * f)
    t = vals * (1.0 - sats * (1.0 - f))
    r = np.choose(i, [vals, q, p, p, t, vals])
    g = np.choose(i, [t, vals, vals, q, p, p])
    b = np.choose(i, [p, p, t, vals, vals, q])
    pp_samples = np.stack([r, g, b], axis=-1)
    xyz_samples = pp_samples @ PROPHOTO_TO_XYZ_SDK.T
    cam_samples = xyz_samples @ pcs2cam.T
    # Keep inside positive physical sensor bounds
    valid = np.all(cam_samples > 0.0, axis=-1) & np.all(
        cam_samples <= cam_white[None, :] * 0.99, axis=-1
    )
    cam_samples = cam_samples[valid]

    # Neutral ramp from 1% to 98% of white
    ramp_t = np.linspace(0.01, 0.98, 64)[:, None]
    cam_neutrals = ramp_t * cam_white[None, :]
    return cam_samples, cam_neutrals


def lab_d50(xyz: np.ndarray) -> np.ndarray:
    t = xyz / XYZ_D50
    d = 6 / 29
    x, y, z = np.where(t > d**3, np.cbrt(t), t / (3*d*d) + 4/29).T
    return np.column_stack((116*y - 16, 500*(x-y), 200*(y-z)))


def check_standard_gamut(profile, x2d, gain: float) -> None:
    """Isolate the serialized SDR LookTable and curve from the camera transform."""
    hass = np.random.default_rng(2026).random((50000, 3))
    pp = apply_hsv_table(hass @ HASS_TO_PP_NORM.T, profile.look, encoding=profile.look_encoding)
    pp = apply_tone_curve_hue_preserving(pp, SplineAdobe(profile.tone_curve).table_4097())

    # Independent of the compiler's output conversion and any display gamut.
    film = inv_lstar(eval_1d_np(x2d.film_std, apply_shadow_desat_only(hass * gain)))
    ref = lab_d50(film @ HASS_TO_XYZ_D50.T)
    pred = lab_d50(pp @ PROPHOTO_TO_XYZ_SDK.T)
    pred[:, 0] = ref[:, 0]
    errors = ciede2000(ref, pred)
    p3 = film @ HASS_TO_P3.T
    outside = ((p3 < -0.01) | (p3 > 1.01)).any(axis=1)
    for label, mask in (("outside P3 by >1%", outside), ("remaining", ~outside)):
        assert mask.sum() > 10000
        med, p95 = np.percentile(errors[mask], [50, 95])
        print(f"   {label} ({mask.sum()}): same-L* dE00 {med:.4f}, P95 {p95:.4f}")
        assert med < 0.04 and p95 < 0.15


def run_verification() -> int:
    print("1. Locating Canon EOS R6 Mark II & Hasselblad X2D Adobe Standard DCPs...")
    asset_path = ensure_x2d_asset()
    asset_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    assert asset_sha == EXPECTED_X2D_BIN_SHA256, (
        f"Unexpected hasselblad_x2d.bin SHA-256: {asset_sha}"
    )
    print(f"   Verified hasselblad_x2d.bin SHA-256: {asset_sha[:16]}...")

    assert _parse_targets("default", "phocus-sdr") == [("standard", "phocus-sdr")]
    assert len(_parse_targets("all", "both")) == 7
    assert np.allclose(PROPHOTO_TO_XYZ_SDK.sum(axis=1), D50_XYZ, atol=1e-12, rtol=0)
    # V=1 ignores the encoding tag. The DNG renderer clips, the bridge retains headroom.
    rng_rt = np.random.default_rng(7)
    test_hsm = np.zeros((1, 36, 17, 3), dtype=np.float32)
    h_idx = np.arange(36, dtype=np.float32)[:, None]
    s_idx = np.linspace(0.0, 1.0, 17, dtype=np.float32)[None, :]
    test_hsm[0, :, :, 0] = 6.0 * np.sin(2.0 * np.pi * h_idx / 36.0) * s_idx
    test_hsm[0, :, :, 1] = 1.0 + 0.15 * np.cos(2.0 * np.pi * h_idx / 36.0) * s_idx
    test_hsm[0, :, :, 2] = 1.0 + 0.08 * np.sin(4.0 * np.pi * h_idx / 36.0) * s_idx
    pp_rt = rng_rt.uniform(0.12, 0.7, size=(512, 3))
    inv_rt = build_inverse_hsm_2d(test_hsm, hd_inv=180, sd_inv=61, rounds=60)
    pp_fwd = apply_hsv_table(pp_rt, test_hsm, encoding=1)
    assert np.array_equal(pp_fwd, apply_hsv_table(pp_rt, test_hsm))
    bright = np.array([[1.3, 1.3, 1.3]])
    assert apply_hsv_table(bright, test_hsm).max() == 1.0
    assert apply_hsv_table(bright, test_hsm, clip_value=False).max() == 1.3
    pp_rec = invert_hsm_2d(pp_fwd, test_hsm, inv_table=inv_rt, encoding=1)
    assert np.allclose(invert_hsm_2d(pp_fwd, test_hsm), pp_rt, atol=1e-7)
    rt_err = float(np.max(np.abs(pp_rec - pp_rt)))
    assert rt_err < 1e-4, f"Linear 2D HSM roundtrip error too high: {rt_err}"
    print(f"   Linear 2D HSM roundtrip max_err: {rt_err:.2e}")

    src_path = find_camera_dcp("Canon EOS R6 Mark II")
    x2d_path = find_x2d_adobe_dcp(src_dcp_path=src_path)
    src_dcp = parse_dcp(src_path)
    x2d_adobe = parse_dcp(x2d_path)
    x2d_data = load_x2d_hncs()
    spec_src = DngColorSpec(src_dcp)

    tmp_dir = ROOT / "dist" / "_verify_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cache = {}
    for tone in ("phocus-sdr", "soft-hdr"):
        print(f"\n2. Compiling & testing Canon EOS R6 Mark II [standard / {tone}]...")
        out_dcp = tmp_dir / f"r62_test_{tone}.dcp"
        tags_spec, prof_name, s_hass = compile_hncs_dcp(
            src_path, x2d_path, x2d_data, look="standard", tone=tone, stage2_cache=cache
        )
        if tone == "phocus-sdr":
            assert np.isclose(s_hass, 1.09993231626 * 2**src_dcp.baseline_exposure_offset)
        write_dcp(out_dcp, tags_spec)

        # Binary clean-room audit
        raw_bytes = out_dcp.read_bytes()
        assert raw_bytes[:4] == b"II\x52\x43", "Invalid DCP magic"
        raw_tags = read_dcp_tags(out_dcp)
        assert list(raw_tags.keys()) == sorted(raw_tags.keys()), "Tags not sorted!"
        assert TAG_PROFILE_CALIBRATION_SIGNATURE not in raw_tags, "50932 leaked!"
        assert TAG_BASELINE_EXPOSURE_OFFSET not in raw_tags, "51109 leaked!"
        for forbidden in (b"com.adobe", b"Adobe Systems", b"Adobe Standard", b"Adobe Inc"):
            assert forbidden not in raw_bytes, f"Forbidden string {forbidden!r} found in DCP!"

        compiled = parse_dcp(out_dcp)
        if tone == 'phocus-sdr':
            check_standard_gamut(compiled, x2d_data, s_hass)
        assert compiled.default_black_render == 1, f"Expected default DBR=1, got {compiled.default_black_render}"
        assert np.allclose(compiled.hsm1[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "HSM1 gray axis failed!"
        assert np.allclose(compiled.hsm2[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "HSM2 gray axis failed!"
        assert np.allclose(compiled.look[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "LookTable gray axis failed!"
        assert np.all(np.isfinite(compiled.look))
        assert np.max(np.abs(np.diff(compiled.look[..., 0], axis=1))) < 180, "LookTable hue wrap"
        tab_4097 = SplineAdobe(compiled.tone_curve).table_4097()
        assert np.all(np.diff(tab_4097) > 0.0), "ProfileToneCurve not strictly monotonic!"

        spec_comp = DngColorSpec(compiled)
        # With a nonlinear tone curve, halving the input differs from halving
        # the output. Check the SDK's negative exposure order on a neutral.
        gray = spec_comp.camera_to_pcs(xyz_to_xy(XYZ_D65))[1]
        tone_only = replace(compiled, hsm1=None, hsm2=None, look=None)
        _, darkened = render_dcp_to_srgb(gray * 0.125, gray, tone_only, exposure_ev=-1)
        assert np.allclose(darkened, tab_4097[256], atol=1e-6)

        # Render the same file across both sides of the locus and beyond the anchors.
        temperatures = (2400, 2700, 2850, 3100, 3500, 4200, 5000, 5550, 6000, 6500, 7500, 8000)
        whites = [(str(t), white_xyz_from_cct_duv(t), t) for t in temperatures]
        whites += [(f"{t}/{duv:+.3f}", white_xyz_from_cct_duv(t, duv), t)
                   for t in (3100, 5000, 6500) for duv in (-0.010, 0.010)]
        whites.append(("D65", XYZ_D65, 6500))
        print("   White          | valid | gray max C* / abs dL* | color med / P95 / P99 dE00")
        for label, white, cct in whites:
            wb = spec_src.xyz_to_camera(xyz_to_xy(white)) @ white
            wb /= wb[1]
            original = xy_to_temp_tint_dng(spec_src.neutral_to_xy(wb))
            actual = xy_to_temp_tint_dng(spec_comp.neutral_to_xy(wb))
            assert np.all(np.abs(np.subtract(original, actual)) < [0.5, 0.05]), label

            colors, gray = sample_camera_colors(spec_src, wb)
            assert len(colors) > 1500, label
            points = np.vstack([colors, gray])
            rendered, _ = render_dcp_to_srgb(points, wb, compiled)
            reference, _ = render_ground_truth_hncs(points, wb, src_dcp, x2d_adobe, x2d_data, tone=tone)
            pred, ref = srgb_to_lab(rendered), srgb_to_lab(reference)
            n = len(colors)
            max_c = np.linalg.norm(pred[n:, 1:], axis=1).max()
            max_dl = np.abs(pred[n:, 0] - ref[n:, 0]).max()
            med, p95, p99 = np.percentile(ciede2000(ref[:n], pred[:n]), [50, 95, 99])
            print(f"   {label:14} | {n:5} | {max_c:7.4f} / {max_dl:7.4f}       | "
                  f"{med:.3f} / {p95:.3f} / {p99:.3f}")
            assert max_c < 0.25 and max_dl < 0.15, label
            if 2850 <= cct <= 6500:
                assert med < 0.35 and p95 < 1.5 and p99 < 3.5, label
            else:
                assert med < 1.25 and p95 < 4.25 and p99 < 7.5, label

        out_dcp.unlink(missing_ok=True)

    # Extra check: reproduction / phocus-sdr at 5550K
    print("\n2b. Compiling & testing Canon EOS R6 Mark II [reproduction / phocus-sdr @ 5550K]...")
    out_rep = tmp_dir / "r62_test_reproduction.dcp"
    tags_rep, _, _ = compile_hncs_dcp(
        src_path, x2d_path, x2d_data, look="reproduction", tone="phocus-sdr", illuminants="stda-d65"
    )
    write_dcp(out_rep, tags_rep)
    rep_comp = parse_dcp(out_rep)
    tab_rep = SplineAdobe(rep_comp.tone_curve).table_4097()
    assert np.all(np.diff(tab_rep) > 0.0), "reproduction ProfileToneCurve not strictly monotonic!"
    white_5550 = white_xyz_from_cct_duv(5550.0, 0.0)
    cm_s55 = spec_src.xyz_to_camera((white_5550[0] / white_5550.sum(), white_5550[1] / white_5550.sum()))
    wb_5550 = cm_s55 @ white_5550
    wb_5550 /= wb_5550[1]
    cam_pts_55, cam_neut_55 = sample_camera_colors(spec_src, wb_5550)
    srgb_n_rep, _ = render_dcp_to_srgb(cam_neut_55, wb_5550, rep_comp)
    lab_n_rep = srgb_to_lab(srgb_n_rep)
    max_dc_rep = float(np.max(np.hypot(lab_n_rep[:, 1], lab_n_rep[:, 2])))
    srgb_rep_dcp, _ = render_dcp_to_srgb(cam_pts_55, wb_5550, rep_comp)
    srgb_rep_gt, _ = render_ground_truth_hncs(
        cam_pts_55, wb_5550, src_dcp, x2d_adobe, x2d_data, look="reproduction", tone="phocus-sdr"
    )
    de_rep = ciede2000(srgb_to_lab(srgb_rep_gt), srgb_to_lab(srgb_rep_dcp))
    med_rep, p95_rep = float(np.median(de_rep)), float(np.percentile(de_rep, 95))
    print(f"   5550K | Neut max dC*: {max_dc_rep:.4f} | Color med / P95 dE00: {med_rep:.3f} / {p95_rep:.3f}")
    assert max_dc_rep < 0.25, f"Reproduction neutral drift too large: {max_dc_rep}"
    assert med_rep < 0.35, f"Reproduction median dE00 {med_rep:.3f} exceeded 0.35 at 5550K"
    out_rep.unlink(missing_ok=True)

    # Extra check: --auto-black flag (DefaultBlackRender=0, distinct ProfileName)
    print("\n2c. Compiling & checking Canon EOS R6 Mark II [standard / phocus-sdr / --auto-black]...")
    out_ab = tmp_dir / "r62_test_autoblack.dcp"
    tags_ab, name_ab, _ = compile_hncs_dcp(
        src_path, x2d_path, x2d_data, look="standard", tone="phocus-sdr", stage2_cache=cache, auto_black=True
    )
    write_dcp(out_ab, tags_ab)
    raw_ab = out_ab.read_bytes()
    raw_ab_tags = read_dcp_tags(out_ab)
    assert TAG_PROFILE_CALIBRATION_SIGNATURE not in raw_ab_tags, "50932 leaked in auto-black!"
    assert TAG_BASELINE_EXPOSURE_OFFSET not in raw_ab_tags, "51109 leaked in auto-black!"
    for forbidden in (b"com.adobe", b"Adobe Systems", b"Adobe Standard", b"Adobe Inc"):
        assert forbidden not in raw_ab, f"Forbidden string {forbidden!r} found in auto-black DCP!"
    ab_comp = parse_dcp(out_ab)
    assert ab_comp.default_black_render == 0, f"Expected DBR=0, got {ab_comp.default_black_render}"
    assert name_ab == "HNCS - Standard (Auto Black)" and ab_comp.profile_name == "HNCS - Standard (Auto Black)"
    assert np.allclose(ab_comp.hsm1[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6)
    assert np.allclose(ab_comp.hsm2[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6)
    assert np.allclose(ab_comp.look[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6)
    assert np.all(np.diff(SplineAdobe(ab_comp.tone_curve).table_4097()) > 0.0)
    print(f"   [OK] '{ab_comp.profile_name}' DefaultBlackRender={ab_comp.default_black_render}")
    out_ab.unlink(missing_ok=True)
    # Old Standard must not brighten the midtones to reach the required (1,1) endpoint.
    tags_old, _, _ = compile_hncs_dcp(src_path, x2d_path, x2d_data,
                                      look="old_standard", stage2_cache=cache)
    old_path = tmp_dir / "old_standard.dcp"
    write_dcp(old_path, tags_old)
    old = parse_dcp(old_path)
    assert np.all(np.diff(SplineAdobe(old.tone_curve).table_4097()) > 0)
    gray = np.geomspace(0.0001, 0.90, 1024)[:, None] * wb_5550
    pred = render_dcp_to_srgb(gray, wb_5550, old)[0]
    ref = render_ground_truth_hncs(gray, wb_5550, src_dcp, x2d_adobe, x2d_data, look="old_standard")[0]
    delta_l = np.max(np.abs(srgb_to_lab(pred)[:, 0] - srgb_to_lab(ref)[:, 0]))
    print(f"   Old Standard max gray |dL*| through 90% white: {delta_l:.4f}")
    assert delta_l < 0.08
    old_path.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    print("\n3. Running clean-room & git privacy hygiene audit...")
    if (ROOT / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        files = [f.strip() for f in res.stdout.splitlines() if f.strip()]
    else:
        files = [
            str(p.relative_to(ROOT)).replace("\\", "/")
            for p in ROOT.rglob("*")
            if p.is_file()
            and not any(
                part in ("assets", "dist", "__pycache__", ".git")
                for part in p.relative_to(ROOT).parts
            )
        ]

    forbidden_exts = (".dcp", ".bin", ".zip", ".cr3", ".cr2", ".3fr", ".fff", ".dng", ".orf", ".nef", ".arw", ".raf")
    forbidden_text = [
        "C:\\Users",
        "C:/Users",
        "Adobe Systems",
        "com.adobe",
        "X2D II",
        "hasselblad_x2d2",
    ]
    local_user = os.environ.get("USERNAME") or Path.home().name
    if len(local_user) >= 3:
        forbidden_text.append(local_user)
    for rel in files:
        assert not rel.lower().endswith(forbidden_exts), f"Forbidden binary tracked/unignored: {rel}"
        txt = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_text:
            # verify_pipeline.py itself references those literals inside assertions
            if rel.replace("\\", "/") == "tests/verify_pipeline.py":
                continue
            assert pat.lower() not in txt.lower(), f"Privacy/copyright token {pat!r} found in {rel}"
    print(f"   Audited {len(files)} repository files: 0 binaries, 0 leaks.")

    print("\n4. All numerical verification & audit checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_verification())
