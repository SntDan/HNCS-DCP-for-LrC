# HNCS-DCP-for-LrC

将哈苏自然色彩科学（X2D 100C / Phocus 4.1.1 参考模型）编译为 Lightroom Classic / Camera Raw 的原生 `.dcp`。支持具有兼容三通道 Adobe Standard 配置的相机。程序从多色温矩阵、YCbCr 色表、暗部去饱和和胶片曲线计算颜色，不需要用户拍摄色卡。

默认每个机型只生成一份 **HNCS - Standard**。暖光、日光、阴影和手动白平衡共用这一份配置。保留源配置的光源标签和矩阵，Lightroom 使用当前白平衡在两张色表之间插值，不写固定色温或 Tint 偏移。

> 本项目是非官方工具，与 Hasselblad、Canon、Adobe 无关联、无授权。仓库不包含厂商 `.bin` 资源、第三方 `.dcp` 文件或原始 RAW 样片。

[English version below](#hncs-dcp-for-lrc-1)

## Adobe Color 对比 HNCS - Saturated (Auto Black)

作者最喜欢的配置是 **HNCS - Saturated (Auto Black)**。每张照片左半边是 Adobe Color（Adobe 颜色），右半边是这款配置。

[滑动对比](docs/comparison/compare.html) · 下载仓库后，在浏览器中打开 `docs/comparison/compare.html`，拖动分界线即可对比同一位置的颜色。

![石墙与蓝天](docs/comparison/wall.jpg)

![海岸与瞭望塔](docs/comparison/seashore.jpg)

![海滨小镇](docs/comparison/city.jpg)

![暮色中的渡轮](docs/comparison/ship.jpg)

样片由项目作者拍摄，照片版权归作者所有，保留所有权利。项目代码许可不适用于这些照片。

## 使用方法

需要 Python >= 3.10、`numpy`，以及本机已安装的 Adobe Lightroom Classic、Camera Raw 或免费的 [Adobe DNG Converter](https://helpx.adobe.com/camera-raw/using/adobe-dng-converter.html)。

```bash
git clone https://github.com/SntDan/HNCS-DCP-for-LrC.git
cd HNCS-DCP-for-LrC
pip install numpy
```

首次运行时会自动从 `benbaobaoshigemi/AnyCam`（commit `977548db`）下载 `hasselblad_x2d.bin` 到本地已忽略的 `assets/` 目录，并校验 SHA-256（`037e5a72...`）。离线环境可通过 `--x2d-bin` 指定本地文件路径。

```bash
# 查看本机可用的相机型号
python build_hncs_dcp.py --list-cameras --search "R6"

# 生成一份 Standard 并安装到用户 CameraProfiles/HNCS 目录
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --install

# 生成全部 7 款配置并安装
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --install

# 生成 Adobe 自动压黑版本（DefaultBlackRender=0），文件名追加 " (Auto Black)"
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --auto-black --install

# 手动指定输入 .dcp 或 Adobe Standard 目录（Linux 或自定义安装路径）
python build_hncs_dcp.py --src-dcp "/path/to/Camera Adobe Standard.dcp" --adobe-dir "/path/to/Adobe Standard"
```

安装后重启 Lightroom Classic，在「修改照片 → 配置文件 → 浏览 → **HNCS**」分组中选择。

## 配置文件

| 名称 | 参数组合 | 说明 |
| --- | --- | --- |
| `HNCS - Standard` | `standard` + `phocus-sdr` | 参考 Phocus Standard SDR，使用初版曝光基准。 |
| `HNCS - Soft Highlight` | `standard` + `soft-hdr` | HDR 曲线配合前置 `HighlightStrength=50` 与 `Y=0.35` 有理软肩，高光过渡更缓和。 |
| `HNCS - Saturated` | `saturated` + `phocus-sdr` | 在 `Standard` 基础上沿 CIE L\* 保色相提升 `1.10×` 饱和度。 |
| `HNCS - Extra Contrast` | `extra_contrast` + `phocus-sdr` | 应用 Phocus `gamma=1.20` 与 S6 分段反差曲线。 |
| `HNCS - Lighten` | `lighten` + `phocus-sdr` | 叠加 `lighten_grad` 曲线，抬高暗部与中灰。 |
| `HNCS - Old Standard` | `old_standard` + `phocus-sdr` | 对应 Phocus 旧版 Standard（`563/256` gamma 基底）。 |
| `HNCS - Reproduction` | `reproduction` + `phocus-sdr` | 关闭创意曲线与高光重塑，使用 `repro_tables` 二维色表。 |

### 关于暗部渲染（哈苏 vs Adobe 颜色）

哈苏 HNCS（Phocus）的影调偏克制、阴影留得更开，而 Adobe 颜色会额外启用自动压黑（`DefaultBlackRender = 0`）把黑场压得更实、初始反差更强。因此默认版本按哈苏 Phocus 的影调关闭了 Adobe 自动压黑（`DefaultBlackRender = 1`）。如果使用后觉得暗部偏亮、反差偏平，可以尝试加上 `--auto-black` 生成 `(Auto Black)` 版本（`DefaultBlackRender = 0`），两套名称独立，可同时安装在 Lightroom Classic 中按需切换。

## 实现原理

1. **白平衡**。默认沿用源配置的光源顺序、ColorMatrix 和可用的 ForwardMatrix，省略 `ProfileCalibrationSignature`（50932）。带有独立机身校准矩阵的文件仍需核对白平衡。
2. **双光源色表**。在 2850–6500 K 间均匀采样 45 个倒色温点，加入 2400、2600、2700、7000、7500、8000 K。每个色温计算 Duv 为 0 和 ±0.006 的白点，将源 HSM、X2D 逆 HSM、Phocus 矩阵和二维色表合并，按输出光源实际插值权重拟合两张 `180×61×1` HSM。Duv 用于降低拟合对单一白点轨迹的依赖。显影时双光源 DCP 没有独立的 Tint 色表。
3. **影调**。将曝光增益折入 256 点中性曲线和 LookTable，不写 `BaselineExposureOffset`（51109）。采用 Standard 胶片曲线的四种 SDR 风格恢复初版曝光基准。Soft Highlight、Old Standard 和 Reproduction 保留各自的基准。RAW 的逐帧曝光由显影软件处理。
4. **颜色和高光**。`144×49×64` 的 sRGB-V LookTable 包括暗部去饱和、胶片曲线、风格调整和 Adobe 保色相曲线的预逆。SDR 从线性 Hasselblad RGB 直接转到 ProPhoto D50，避免在导出前裁切到 Display P3。Soft Highlight 仍在 P3 中处理高光。接近白色的无彩节点不传递不稳定的色相角。

## 验证和限制

运行 `python tests/verify_pipeline.py` 验证 R6 Mark II 编译文件的读回、白平衡、灰阶、色差分位数和文件标签。每个白点生成 2500 个候选颜色，剔除超出相机范围的点后另测 64 级灰阶。以下为 Standard 与未拆分模型的模拟 ΔE₀₀，不能用于推断真实 LrC 导出的误差。

| 白点 | 中位 | P95 | P99 |
| --- | ---: | ---: | ---: |
| 2400 K | 0.886 | 3.563 | 5.963 |
| 2850 K | 0.185 | 0.909 | 1.634 |
| 4200 K | 0.193 | 0.951 | 1.577 |
| 5000 K | 0.225 | 0.983 | 1.766 |
| 5550 K | 0.108 | 0.499 | 1.091 |
| D65 | 0.229 | 1.012 | 2.398 |
| 8000 K | 1.034 | 3.768 | 5.593 |

另用 5 万个线性 Hasselblad RGB 随机样本，单独检验写入 DCP 的 Standard 色表和曲线。以直接转 XYZ 的胶片曲线输出为参照，将预测 L* 替换为参考 L* 后计算 ΔE₀₀。对 20,978 个任一线性 P3 分量低于 −0.01 或高于 1.01 的样本，中位数为 0.0189，P95 为 0.0932。这项测试不经过相机矩阵。

可选外部对照使用第二代 X2D 的公开色块测量（© [Thomas Hammoudi](https://github.com/ThomasHMD/hncs-lightroom-profile/tree/f3e9f7fea33dd13d0e64c447198a63215a451465/data) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。将两个 `samples-pass*.npz` 放在同一目录，运行 `python tests/verify_phocus.py "数据目录"`。脚本使用初代 X2D 配置作为源和目标，按原始 WB 与逐帧基准曝光模拟，比较每张照片的色块中位 ΔE₀₀。

恢复初版曝光基准后，在 170 张照片、564651 个色块上，照片中位 ΔE₀₀ 为 4.443，P95 为 7.589，中位 ΔL* 为 +4.745。相对 Phocus 偏亮，未通过原有外部对照阈值。该结果仅适用于这批哈苏样本。

为近似 Phocus 的 Adobe RGB TIFF 导出，脚本还将模拟色块均值裁切到 Adobe RGB，再计算等亮度 ΔE₀₀。每组要求每张至少 30 个色块，先取每张中位数再取组中位数。全部、参考 C* ≥ 25 和 C* ≥ 45 三组的结果分别为 2.0995、1.3962、1.3466。色块均值无法复现逐像素裁切。

- 双光源区间外使用最近端点。扩展拟合降低部分极端色温的误差，个别中间色温误差会增加。`--illuminants stda-d75` 保留给旧工作流，默认无需切换。
- 不支持四通道矩阵和随明度变化的源 HSM。荧光灯、窄带 LED、空间降噪和镜头修正超出逐像素双光源模型的覆盖范围。

## 参考与许可

- 色彩管线与资产格式参考 [benbaobaoshigemi/AnyCam](https://github.com/benbaobaoshigemi/AnyCam)（commit `977548db` 中的 `anycam/engines/x2d.py` 与 `assets/x2d/hasselblad_x2d.bin`）。
- 沿用上游协议，以 **[GPLNC-1.0](LICENSE)**（PerryLink edition，2026-12-21 修订版，`LicenseRef-PerryLink-GPLNC-1.0`）发布，第三方声明见 **[NOTICE](NOTICE)**。
- `GPLNC-1.0` 是基于 GPLv3 修改并包含 No-Claude 排除条款的**源码可获取（source-available）**协议，不属于 OSI/FSF 认可的开源协议，也不是 GNU GPL。本协议不向 Anthropic, PBC 或任何其他 Excluded Party 授予任何权利。

---

# HNCS-DCP-for-LrC

This tool compiles the Hasselblad Natural Colour Solution (HNCS) reference model for the X2D 100C and Phocus 4.1.1 into native Lightroom Classic / Camera Raw `.dcp` profiles. The compiler uses compatible three-channel Adobe Standard profiles, multi-temperature matrices, YCbCr maps, shadow desaturation and film curves. You do not need to photograph a color chart.

The default command builds **one HNCS - Standard profile per camera** for warm light, daylight, shade and manual white balance. The original calibration illuminants and camera matrices stay in place. Lightroom interpolates between two color tables using the current white balance. No fixed temperature or tint shift is applied.

> Unofficial tool, not affiliated with or endorsed by Hasselblad, Canon, or Adobe. This repository does not include vendor `.bin` assets, third-party `.dcp` profiles, or RAW sample files.

[中文版本](#hncs-dcp-for-lrc)

## Adobe Color vs. HNCS - Saturated (Auto Black)

The author's favorite profile is **HNCS - Saturated (Auto Black)**. Each photo shows Adobe Color on the left and HNCS - Saturated (Auto Black) on the right.

[Interactive comparison](docs/comparison/compare.html) · After downloading the repository, open `docs/comparison/compare.html` in a browser. Drag the divider to compare the same part of each photo.

![Stone wall and blue sky](docs/comparison/wall.jpg)

![Coastline and watchtower](docs/comparison/seashore.jpg)

![Seaside town](docs/comparison/city.jpg)

![Ferry at dusk](docs/comparison/ship.jpg)

The project author took these photographs and retains all rights to them. The code license does not cover the photographs.

## Usage

Requires Python >= 3.10, `numpy`, and a local installation of Adobe Lightroom Classic, Camera Raw, or the free [Adobe DNG Converter](https://helpx.adobe.com/camera-raw/using/adobe-dng-converter.html).

```bash
git clone https://github.com/SntDan/HNCS-DCP-for-LrC.git
cd HNCS-DCP-for-LrC
pip install numpy
```

On first run, `hasselblad_x2d.bin` is fetched from `benbaobaoshigemi/AnyCam` (commit `977548db`) into the git-ignored `assets/` directory and verified by SHA-256 (`037e5a72...`). For offline use, pass the local file path with `--x2d-bin`.

```bash
# List locally available camera models
python build_hncs_dcp.py --list-cameras --search "R6"

# Build one Standard profile and install to CameraProfiles/HNCS
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --install

# Build and install all 7 profiles
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --install

# Build Adobe auto-black variants (DefaultBlackRender=0, suffixed " (Auto Black)")
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --auto-black --install

# Explicit paths for Linux or custom installations
python build_hncs_dcp.py --src-dcp "/path/to/Camera Adobe Standard.dcp" --adobe-dir "/path/to/Adobe Standard"
```

Restart Lightroom Classic after installing and select profiles under **Develop → Profile → Browse → HNCS**.

## Profiles

| Name | Options | Description |
| --- | --- | --- |
| `HNCS - Standard` | `standard` + `phocus-sdr` | Approximates Phocus Standard SDR using the original exposure baseline. |
| `HNCS - Soft Highlight` | `standard` + `soft-hdr` | HDR curve with pre-applied `HighlightStrength=50` and a `Y=0.35` rational soft shoulder for smoother highlights. |
| `HNCS - Saturated` | `saturated` + `phocus-sdr` | `Standard` with `1.10×` hue-preserving saturation boost in CIE L\*. |
| `HNCS - Extra Contrast` | `extra_contrast` + `phocus-sdr` | Phocus `gamma=1.20` with S6 segmented contrast curve. |
| `HNCS - Lighten` | `lighten` + `phocus-sdr` | Adds `lighten_grad` curve to lift shadows and midtones. |
| `HNCS - Old Standard` | `old_standard` + `phocus-sdr` | Legacy Phocus Standard (`563/256` gamma base). |
| `HNCS - Reproduction` | `reproduction` + `phocus-sdr` | Disables creative curves and highlight shaping; uses `repro_tables` 2D color maps. |

### Black Rendering (HNCS vs. Adobe Color)

Hasselblad HNCS (Phocus) keeps a restrained tonal curve with more open shadows, whereas Adobe Color additionally applies automatic black-point subtraction (`DefaultBlackRender = 0`) for deeper blacks and stronger initial contrast. To match Hasselblad Phocus, the default profiles disable Adobe's auto black (`DefaultBlackRender = 1`). If shadows feel too bright or flat in use, try passing `--auto-black` to generate `(Auto Black)` variants (`DefaultBlackRender = 0`). Both sets use distinct names and can coexist in Lightroom Classic.

## How It Works

1. **White balance.** Preserve source illuminants, ColorMatrix and available ForwardMatrix tags in their original order. Check files with individual camera calibration separately because the generated profile omits `ProfileCalibrationSignature` (50932).
2. **Dual-illuminant fit.** Evaluate 45 samples evenly spaced in reciprocal temperature between 2850 and 6500 K plus 2400, 2600, 2700, 7000, 7500 and 8000 K. At each temperature, evaluate Duv 0 and ±0.006. Fit the source HSM, inverse target HSM, Phocus matrices and YCbCr maps to two `180×61×1` tables using the interpolation weights of the output illuminants. Sampling multiple Duv values reduces dependence on a single white point locus. At render time, the host interpolates by temperature without a separate tint table.
3. **Tone.** Fold gain into a 256-point curve and LookTable. Omit `BaselineExposureOffset` (51109). The four SDR looks based on the Standard film curve use the original exposure baseline. Soft Highlight, Old Standard and Reproduction retain their own gain. The host handles each file’s baseline exposure.
4. **LookTable.** The `144×49×64` sRGB-V table models shadow desaturation, film response, look adjustments and the inverse of the Adobe hue-preserving tone curve. SDR converts linear Hasselblad RGB directly to ProPhoto D50 to avoid premature Display P3 clipping. Soft Highlight retains its P3 shoulder. Nearly achromatic highlights discard unstable hue angles.

## Verification and limits

Run `python tests/verify_pipeline.py` for R6 Mark II round-trip, WB, gray-ramp, color percentile and tag checks. For each white point, the test generates 2,500 candidate colors, excludes those outside the camera range and separately checks 64 gray levels. The table shows simulated ΔE₀₀ between the Standard profile and the unfactorized model. Actual Lightroom Classic exports require separate testing.

| White point | Median | P95 | P99 |
| --- | ---: | ---: | ---: |
| 2400 K | 0.886 | 3.563 | 5.963 |
| 2850 K | 0.185 | 0.909 | 1.634 |
| 4200 K | 0.193 | 0.951 | 1.577 |
| 5000 K | 0.225 | 0.983 | 1.766 |
| 5550 K | 0.108 | 0.499 | 1.091 |
| D65 | 0.229 | 1.012 | 2.398 |
| 8000 K | 1.034 | 3.768 | 5.593 |

A separate test isolates the serialized Standard LookTable and curve using 50,000 synthetic linear Hasselblad RGB samples. For the 20,978 samples with any linear P3 component outside [−0.01, 1.01], median same-L* ΔE₀₀ against the direct film-to-XYZ reference was 0.0189. P95 was 0.0932. The test replaces predicted L* with reference L* before calculating ΔE₀₀ and bypasses the camera matrices.

For an external check, place both `samples-pass*.npz` files from the second-generation X2D measurements (© [Thomas Hammoudi](https://github.com/ThomasHMD/hncs-lightroom-profile/tree/f3e9f7fea33dd13d0e64c447198a63215a451465/data) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) in one directory. Run `python tests/verify_phocus.py "data-directory"`. The simulator uses first-generation X2D profiles for both source and target, with as-shot WB and per-file baseline exposure.

With the original exposure baseline, the median per-photo ΔE₀₀ across 170 photos and 564,651 patches is 4.443, P95 is 7.589 and median ΔL* is +4.745. This brighter rendering fails the existing Phocus thresholds on this Hasselblad dataset. Cross-camera performance remains unverified.

To approximate the Phocus TIFF export, the script also clips simulated patch means to Adobe RGB and replaces predicted L* with reference L*. It takes the median of per-photo median ΔE₀₀ values, requiring at least 30 qualifying patches per photo. The results are 2.0995 overall, 1.3962 for reference C* ≥ 25 and 1.3466 for C* ≥ 45. Patch means cannot reproduce per-pixel clipping.

- Outside the calibration range the host uses the closest endpoint. Extending the fit reduces errors at some extreme temperatures but can increase them at intermediate temperatures. The legacy `--illuminants stda-d75` option remains available.
- Four-channel matrices and value-dependent source HSMs are unsupported. Fluorescent lighting, narrowband LEDs, spatial denoising and lens corrections lie outside this per-pixel dual-illuminant model.

## Attribution & License

- Pipeline math and asset format are derived from [benbaobaoshigemi/AnyCam](https://github.com/benbaobaoshigemi/AnyCam) (commit `977548db`, `anycam/engines/x2d.py` and `assets/x2d/hasselblad_x2d.bin`).
- Licensed following upstream under **[GPLNC-1.0](LICENSE)** (PerryLink edition, revised 2026-12-21, `LicenseRef-PerryLink-GPLNC-1.0`); third-party notices are in **[NOTICE](NOTICE)**.
- `GPLNC-1.0` is a **source-available** license derived from GPLv3 with a No-Claude exclusion. It is not an OSI/FSF-approved open-source license and is not the GNU GPL. No license or right is granted to Anthropic, PBC or any other Excluded Party.
