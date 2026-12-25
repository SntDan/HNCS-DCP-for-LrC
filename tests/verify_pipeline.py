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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hncs_dcp.compiler import compile_hncs_dcp
from hncs_dcp.constants import (
    D50_XYZ,
    PROPHOTO_TO_XYZ_SDK,
    SRGB_TO_XYZ_D65,
    XYZ_D65,
    cat_bradford,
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
    build_inverse_hsm_2d,
    invert_hsm_2d,
    render_dcp_to_srgb,
)
from hncs_dcp.x2d_hncs import (
    ACR3_GREY_IN,
    EXPECTED_X2D_BIN_SHA256,
    ensure_x2d_asset,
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


def run_verification() -> int:
    print("1. Locating Canon EOS R6 Mark II & Hasselblad X2D Adobe Standard DCPs...")
    asset_path = ensure_x2d_asset()
    asset_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    assert asset_sha == EXPECTED_X2D_BIN_SHA256, (
        f"Unexpected hasselblad_x2d.bin SHA-256: {asset_sha}"
    )
    print(f"   Verified hasselblad_x2d.bin SHA-256: {asset_sha[:16]}...")

    # Check 2D sRGB-encoded (encoding=1) HueSatMap forward/inverse roundtrip
    rng_rt = np.random.default_rng(7)
    test_hsm = np.zeros((1, 36, 17, 3), dtype=np.float32)
    h_idx = np.arange(36, dtype=np.float32)[:, None]
    s_idx = np.linspace(0.0, 1.0, 17, dtype=np.float32)[None, :]
    test_hsm[0, :, :, 0] = 6.0 * np.sin(2.0 * np.pi * h_idx / 36.0) * s_idx
    test_hsm[0, :, :, 1] = 1.0 + 0.15 * np.cos(2.0 * np.pi * h_idx / 36.0) * s_idx
    test_hsm[0, :, :, 2] = 1.0 + 0.08 * np.sin(4.0 * np.pi * h_idx / 36.0) * s_idx
    pp_rt = rng_rt.uniform(0.02, 0.7, size=(512, 3))
    inv_rt = build_inverse_hsm_2d(test_hsm, hd_inv=180, sd_inv=61, rounds=60)
    pp_fwd = apply_hsv_table(pp_rt, test_hsm, encoding=1)
    pp_rec = invert_hsm_2d(pp_fwd, test_hsm, inv_table=inv_rt, encoding=1)
    rt_err = float(np.max(np.abs(pp_rec - pp_rt)))
    assert rt_err < 1e-4, f"2D HSM encoding=1 roundtrip error too high: {rt_err}"
    print(f"   2D HSM encoding=1 roundtrip max_err: {rt_err:.2e}")

    src_path = find_camera_dcp("Canon EOS R6 Mark II")
    x2d_path = find_x2d_adobe_dcp(src_dcp_path=src_path)
    src_dcp = parse_dcp(src_path)
    x2d_adobe = parse_dcp(x2d_path)
    x2d_data = load_x2d_hncs()
    spec_src = DngColorSpec(src_dcp)

    tmp_dir = ROOT / "dist" / "_verify_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for tone in ("phocus-sdr", "soft-hdr"):
        print(f"\n2. Compiling & testing Canon EOS R6 Mark II [standard / {tone}]...")
        out_dcp = tmp_dir / f"r62_test_{tone}.dcp"
        tags_spec, prof_name, s_hass = compile_hncs_dcp(
            src_path, x2d_path, x2d_data, look="standard", tone=tone, illuminants="stda-d65"
        )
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
        assert compiled.default_black_render == 1, f"Expected default DBR=1, got {compiled.default_black_render}"
        assert np.allclose(compiled.hsm1[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "HSM1 gray axis failed!"
        assert np.allclose(compiled.hsm2[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "HSM2 gray axis failed!"
        assert np.allclose(compiled.look[:, :, 0, :], [0.0, 1.0, 1.0], atol=1e-6), "LookTable gray axis failed!"
        tab_4097 = SplineAdobe(compiled.tone_curve).table_4097()
        assert np.all(np.diff(tab_4097) > 0.0), "ProfileToneCurve not strictly monotonic!"

        spec_comp = DngColorSpec(compiled)

        # WB invariance + End-to-end CIEDE2000 across CCTs
        ccts = [2850.0, 3100.0, 3500.0, 4200.0, 5000.0, 5550.0, 6500.0]
        print("   CCT   | WB dTemp / dTint | Neut max dC* | Color med / P95 dE00")
        for cct in ccts:
            white_xyz = white_xyz_from_cct_duv(cct, 0.0)
            cm_s = spec_src.xyz_to_camera((white_xyz[0]/white_xyz.sum(), white_xyz[1]/white_xyz.sum()))
            wb_n = cm_s @ white_xyz
            wb_n /= wb_n[1]

            t_src, ti_src = xy_to_temp_tint_dng(spec_src.neutral_to_xy(wb_n))
            t_cmp, ti_cmp = xy_to_temp_tint_dng(spec_comp.neutral_to_xy(wb_n))
            assert abs(t_src - t_cmp) < 0.5 and abs(ti_src - ti_cmp) < 0.05

            cam_pts, cam_neut = sample_camera_colors(spec_src, wb_n)
            # Neutral ramp check
            srgb_n_dcp, _ = render_dcp_to_srgb(cam_neut, wb_n, compiled)
            lab_n_dcp = srgb_to_lab(srgb_n_dcp)
            max_dc = float(np.max(np.hypot(lab_n_dcp[:, 1], lab_n_dcp[:, 2])))

            # Color oracle comparison
            srgb_dcp, _ = render_dcp_to_srgb(cam_pts, wb_n, compiled)
            srgb_gt, _ = render_ground_truth_hncs(
                cam_pts, wb_n, src_dcp, x2d_adobe, x2d_data, look="standard", tone=tone
            )
            de = ciede2000(srgb_to_lab(srgb_gt), srgb_to_lab(srgb_dcp))
            med_de = float(np.median(de))
            p95_de = float(np.percentile(de, 95))
            print(
                f"   {int(cct):4d}K | {abs(t_src-t_cmp):6.2f}K / {abs(ti_src-ti_cmp):5.2f}  | "
                f"   {max_dc:.4f}    |    {med_de:.3f} / {p95_de:.3f}"
            )
            assert max_dc < 0.25, f"Neutral ramp chroma drift too large: {max_dc}"
            if 3100.0 <= cct <= 6500.0:
                assert med_de < 0.35, f"Median dE00 {med_de:.3f} exceeded 0.35 at {cct}K"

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
        src_path, x2d_path, x2d_data, look="standard", tone="phocus-sdr", illuminants="stda-d65", auto_black=True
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
