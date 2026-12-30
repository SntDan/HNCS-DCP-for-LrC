# HNCS-DCP-for-LrC  Copyright (C) 2026  SntDan
# Licensed under GPLNC-1.0 (PerryLink edition, revised 2026-12-21;
# LicenseRef-PerryLink-GPLNC-1.0). See LICENSE and NOTICE for full terms.
# No license is granted to Anthropic, PBC or any other Excluded Party. There is NO WARRANTY.

"""Optional comparison to paired camera RGB and Phocus SDR patch means.

Data © Thomas Hammoudi, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
https://github.com/ThomasHMD/hncs-lightroom-profile/tree/main/data
Pass the directory containing samples-pass1.npz and samples-pass2.npz.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from verify_pipeline import ciede2000, lab_d50
from hncs_dcp.compiler import save_compiled_dcp
from hncs_dcp.constants import CAT_D65_TO_D50, PROPHOTO_TO_XYZ_SDK
from hncs_dcp.dcp_io import ParsedDcp, find_x2d_adobe_dcp, parse_dcp
from hncs_dcp.dng_sim import render_dcp_to_srgb
from hncs_dcp.x2d_hncs import load_x2d_hncs

# Public patch measurements at f3e9f7fea33dd13d0e64c447198a63215a451465.
SHA256 = (
    "f9d78db20248fd1c6e7736b190106d41e9174e7df252a451a47e8a7b48f177a6",
    "622d382741441bbdc8577904cbb4f39fa40aba946ab75bc654879abdaa346fb9",
)


def measure(profile: ParsedDcp, folder: Path) -> np.ndarray:
    """Per-photo median errors. Use file exposure once, without a WB correction."""
    # Approximate the reference TIFF gamut at patch level. Keep the original
    # unrestricted comparison too. This cannot reconstruct per-pixel clipping.
    adobe_to_xyz = CAT_D65_TO_D50 @ np.array([
        [0.5767309, 0.1855540, 0.1881852],
        [0.2973769, 0.6273491, 0.0752741],
        [0.0270343, 0.0706872, 0.9911085],
    ])
    pp_to_adobe = np.linalg.solve(adobe_to_xyz, PROPHOTO_TO_XYZ_SDK)
    rows = []
    groups = {0: [], 25: [], 45: []}
    for batch, digest in enumerate(SHA256, 1):
        path = folder / f"samples-pass{batch}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data revision: {path}")
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in (
                "image", "cam_rgb", "phocus_xyz", "wb_as_shot", "baseline_exposure"
            )}
        for i, wb in enumerate(data["wb_as_shot"]):
            mask = data["image"] == i
            count = int(mask.sum())
            if count < 300:
                continue
            neutral = 1.0 / wb[:3].astype(float)
            _, pp = render_dcp_to_srgb(
                data["cam_rgb"][mask], neutral, profile, float(data["baseline_exposure"][i])
            )
            pred = lab_d50(pp @ PROPHOTO_TO_XYZ_SDK.T)
            ref = lab_d50(data["phocus_xyz"][mask].astype(float))
            de = np.median(ciede2000(ref, pred))
            dl = np.median(pred[:, 0] - ref[:, 0])
            pred[:, 0] = ref[:, 0]
            rows.append((batch, count, de, dl, np.median(ciede2000(ref, pred))))
            adobe = np.clip(pp @ pp_to_adobe.T, 0.0, 1.0)
            exported = lab_d50(adobe @ adobe_to_xyz.T)
            exported[:, 0] = ref[:, 0]
            errors = ciede2000(ref, exported)
            chroma = np.linalg.norm(ref[:, 1:], axis=1)
            for threshold, values in groups.items():
                selected = errors[chroma >= threshold]
                if len(selected) >= 30:
                    values.append(np.median(selected))
    for threshold, values in groups.items():
        print(f"Adobe RGB proxy, reference C* >= {threshold} ({len(values)} photos): "
              f"same-L* dE00 {np.median(values):.4f}")
    return np.asarray(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    src = find_x2d_adobe_dcp()
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "standard.dcp"
        save_compiled_dcp(output, src, src, load_x2d_hncs())
        rows = measure(parse_dcp(output), args.data)
    assert len(rows) == 170 and rows[:, 1].sum() == 564651
    print("Simulated SDR vs Phocus patches, unmodified as-shot WB")
    for name, group in (("Pass 1", rows[rows[:, 0] == 1]), ("Pass 2", rows[rows[:, 0] == 2]), ("All", rows)):
        med, dl, chromatic = np.median(group[:, 2:], axis=0)
        p95 = np.percentile(group[:, 2], 95)
        print(f"{name} ({len(group)}): dE00 {med:.3f}, P95 {p95:.3f}, "
              f"dL* {dl:+.3f}, same-L* dE00 {chromatic:.3f}")
    assert np.all(np.isfinite(rows))
    assert np.median(rows[:, 2]) < 3.0 and np.percentile(rows[:, 2], 95) < 5.0
    assert abs(np.median(rows[:, 3])) < 1.5 and np.median(rows[:, 4]) < 2.5


if __name__ == "__main__":
    main()
