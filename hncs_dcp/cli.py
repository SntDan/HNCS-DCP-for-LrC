# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Command-line interface for generating Hasselblad HNCS .dcp profiles for any camera."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .compiler import save_compiled_dcp
from .dcp_io import (
    discover_adobe_standard_dirs,
    find_camera_dcp,
    find_x2d_adobe_dcp,
    get_user_camera_profiles_dir,
    list_available_cameras,
    parse_dcp,
)
from .x2d_hncs import LOOKS, load_x2d_hncs


def _safe_filename(text: str) -> str:
    return "".join(c if c.isalnum() or c in (" ", "-", "_", ".", "(", ")") else "_" for c in text).strip()


def _parse_targets(looks_arg: str, tone_arg: str) -> list[tuple[str, str]]:
    """Expand --looks and --tone into concrete (look, tone) compilation pairs."""
    if looks_arg == "default":
        return [("standard", "phocus-sdr"), ("standard", "soft-hdr")]
    if looks_arg == "all":
        selected_looks = list(LOOKS)
    else:
        selected_looks = [s.strip() for s in looks_arg.split(",") if s.strip()]
        for lk in selected_looks:
            if lk not in LOOKS:
                raise ValueError(f"Unknown look '{lk}'. Valid choices: {', '.join(LOOKS)}")

    if tone_arg == "both":
        pairs = []
        for lk in selected_looks:
            pairs.append((lk, "phocus-sdr"))
            if lk == "standard":
                pairs.append((lk, "soft-hdr"))
        return pairs
    return [(lk, tone_arg) for lk in selected_looks]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build-hncs-dcp",
        description=(
            "Compile clean-room Hasselblad X2D 100C HNCS DNG Camera Profiles (.dcp) "
            "for Adobe Lightroom Classic / Camera Raw."
        ),
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help='Target camera model name or substring (e.g. "Canon EOS R6 Mark II").',
    )
    parser.add_argument(
        "--src-dcp",
        type=Path,
        default=None,
        help="Explicit path to the source camera's Adobe Standard .dcp file.",
    )
    parser.add_argument(
        "--x2d-dcp",
        type=Path,
        default=None,
        help='Explicit path to "Hasselblad 100-20-Coated6 Adobe Standard.dcp".',
    )
    parser.add_argument(
        "--adobe-dir",
        type=Path,
        default=None,
        help="Custom folder containing Adobe Standard .dcp profiles.",
    )
    parser.add_argument(
        "--x2d-bin",
        type=Path,
        default=None,
        help="Path to hasselblad_x2d.bin (auto-downloaded if omitted).",
    )
    parser.add_argument(
        "--looks",
        type=str,
        default="default",
        help=(
            'Preset looks to generate: "default" (Standard + Soft Highlight), '
            '"all", or comma-separated from: ' + ", ".join(LOOKS)
        ),
    )
    parser.add_argument(
        "--tone",
        choices=("phocus-sdr", "soft-hdr", "both"),
        default="both",
        help="Tone mode when --looks specifies explicit look names (default: both).",
    )
    parser.add_argument(
        "--illuminants",
        choices=("stda-d65", "stda-d75"),
        default="stda-d65",
        help="Dual-illuminant anchors (default: stda-d65).",
    )
    parser.add_argument(
        "--auto-black",
        action="store_true",
        help=(
            "Enable Adobe Auto Black rendering (DefaultBlackRender=0) and append "
            '" (Auto Black)" to profile names/filenames so both sets coexist.'
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist"),
        help="Output root directory for generated .dcp files (default: dist).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Also copy compiled .dcp files into your local Adobe CameraProfiles/HNCS folder.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List locally detected Adobe Standard camera models and exit.",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Filter keyword when using --list-cameras.",
    )

    args = parser.parse_args(argv)

    if args.list_cameras:
        dirs = discover_adobe_standard_dirs(args.adobe_dir)
        if not dirs:
            print(
                "No Adobe Standard CameraProfiles directories found. "
                "Install Adobe DNG Converter or Lightroom Classic, or pass --adobe-dir.",
                file=sys.stderr,
            )
            return 1
        cams = list_available_cameras(search=args.search, adobe_dir=args.adobe_dir)
        print(f"Found {len(cams)} cameras across {len(dirs)} Adobe Standard dir(s):")
        for model, path in cams:
            print(f"  {model}  [{path.name}]")
        return 0

    if not args.camera and not args.src_dcp:
        parser.error("Provide --camera <MODEL> or --src-dcp <PATH> (or use --list-cameras).")

    src_dcp_path = (
        args.src_dcp.resolve()
        if args.src_dcp is not None
        else find_camera_dcp(args.camera, adobe_dir=args.adobe_dir)
    )
    x2d_dcp_path = (
        args.x2d_dcp.resolve()
        if args.x2d_dcp is not None
        else find_x2d_adobe_dcp(src_dcp_path=src_dcp_path, adobe_dir=args.adobe_dir)
    )

    src_parsed = parse_dcp(src_dcp_path)
    targets = _parse_targets(args.looks, args.tone)

    print(f"Source camera : {src_parsed.model} ({src_dcp_path.name})")
    print(f"Virtual target: Hasselblad X2D 100C ({x2d_dcp_path.name})")
    print("Loading X2D HNCS binary data...")
    x2d_data = load_x2d_hncs(args.x2d_bin)

    cam_folder = _safe_filename(src_parsed.model)
    out_cam_dir = args.out_dir / cam_folder
    out_cam_dir.mkdir(parents=True, exist_ok=True)

    install_dir: Path | None = None
    if args.install:
        install_dir = get_user_camera_profiles_dir() / "HNCS"
        install_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    stage2_cache: dict = {}
    for look, tone in targets:
        suffix = _safe_filename(
            f"{src_parsed.model} HNCS - {look}"
            + (" (Soft Highlight)" if tone == "soft-hdr" else "")
            + (" (Auto Black)" if args.auto_black else "")
            + (" [D75]" if args.illuminants == "stda-d75" else "")
        )
        out_file = out_cam_dir / f"{suffix}.dcp"
        written, prof_name, s_hass = save_compiled_dcp(
            out_file,
            src_dcp_path,
            x2d_dcp_path,
            x2d_data,
            look=look,
            tone=tone,
            illuminants=args.illuminants,
            auto_black=args.auto_black,
            stage2_cache=stage2_cache,
        )
        generated.append(written)
        print(f"  [OK] {prof_name} -> {written} (s_hass={s_hass:.4f})")
        if install_dir is not None:
            dst_file = install_dir / written.name
            shutil.copy2(written, dst_file)

    if install_dir is not None:
        print(f"\nInstalled {len(generated)} profile(s) to: {install_dir}")
        print(
            "Restart Adobe Lightroom Classic / Camera Raw, then choose Profile -> Browse -> HNCS."
        )
    else:
        print(f"\nGenerated {len(generated)} profile(s) in: {out_cam_dir.resolve()}")
        print("Re-run with --install to copy directly into Adobe CameraProfiles/HNCS.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
