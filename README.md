# HNCS-DCP-for-LrC

将哈苏自然色彩科学（HNCS，X2D 100C / Phocus 4.1.1）编译为适配 Adobe Lightroom Classic / Camera Raw 的原生 `.dcp` 配置文件，支持任意已被 ACR/DNG 收录的相机（佳能、索尼、尼康、富士等）。工具直接使用逆向还原的 Phocus 色彩管线——包括多色温矩阵、二维 YCbCr 色表、暗部去饱和、16-bit 胶片曲线与高光滚降算法，不依赖拍色卡拟合，也不是手动 HSL 预设。

实现上，程序读取本机已安装的 `Adobe Standard` 配置文件，通过双 DCP 矩阵对消将源相机传感器信号映射到虚拟 X2D 100C 空间，再编译为标准 DNG 1.4 双光源 `.dcp`。导入 Lightroom Classic 后，色温/色调滑块可随现场光源正常插值，曝光、高光、阴影等基础调整也完全保留原生行为，不会因为正 `BaselineExposureOffset` 导致白场变灰。

> 本项目是非官方工具，与 Hasselblad、Canon、Adobe 无关联、无授权。仓库不包含厂商 `.bin` 资源、第三方 `.dcp` 文件或原始 RAW 样片。

[English version below](#hncs-dcp-for-lrc-1)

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

# 生成默认两款（Standard + Soft Highlight）并安装到用户 CameraProfiles/HNCS 目录
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --install

# 生成全部 7 款配置并安装
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --install

# 同步生成 Adobe 自动压黑版本（DefaultBlackRender=0），文件名追加 " (Auto Black)"
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --auto-black --install

# 使用 StdA + D75 双光源锚点（适合冷调阴影或蓝调时刻）
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --illuminants stda-d75 --install

# 手动指定输入 .dcp 或 Adobe Standard 目录（Linux 或自定义安装路径）
python build_hncs_dcp.py --src-dcp "/path/to/Camera Adobe Standard.dcp" --adobe-dir "/path/to/Adobe Standard"
```

安装后重启 Lightroom Classic，在「修改照片 → 配置文件 → 浏览 → **HNCS**」分组中选择。

## 配置文件

| 名称 | 参数组合 | 说明 |
| --- | --- | --- |
| `HNCS - Standard` | `standard` + `phocus-sdr` | Phocus 4.1.1 桌面端 SDR 默认直出曲线与色彩。 |
| `HNCS - Soft Highlight` | `standard` + `soft-hdr` | HDR 曲线配合前置 `HighlightStrength=50` 与 `Y=0.35` 有理软肩，高光过渡更缓和。 |
| `HNCS - Saturated` | `saturated` + `phocus-sdr` | 在 `Standard` 基础上沿 CIE L\* 保色相提升 `1.10×` 饱和度。 |
| `HNCS - Extra Contrast` | `extra_contrast` + `phocus-sdr` | 应用 Phocus `gamma=1.20` 与 S6 分段反差曲线。 |
| `HNCS - Lighten` | `lighten` + `phocus-sdr` | 叠加 `lighten_grad` 曲线，抬高暗部与中灰。 |
| `HNCS - Old Standard` | `old_standard` + `phocus-sdr` | 对应 Phocus 旧版 Standard（`563/256` gamma 基底）。 |
| `HNCS - Reproduction` | `reproduction` + `phocus-sdr` | 关闭创意曲线与高光重塑，使用 `repro_tables` 二维色表。 |

### 关于暗部渲染（哈苏 vs Adobe 颜色）

哈苏 HNCS（Phocus）的影调偏克制、阴影留得更开，而 Adobe 颜色会额外启用自动压黑（`DefaultBlackRender = 0`）把黑场压得更实、初始反差更强。因此默认版本按哈苏 Phocus 的影调关闭了 Adobe 自动压黑（`DefaultBlackRender = 1`）。如果使用后觉得暗部偏亮、反差偏平，可以尝试加上 `--auto-black` 生成 `(Auto Black)` 版本（`DefaultBlackRender = 0`），两套名称独立，可同时安装在 Lightroom Classic 中按需切换。

## 实现原理

DNG 规范中只有 `ColorMatrix1/2`、`ForwardMatrix1/2` 和 `ProfileHueSatMapData1/2` 会随色温插值，`ProfileToneCurve` 与 `ProfileLookTable` 为静态单表。编译器按以下四层拆分 Phocus 4.1.1 HNCS 管线，并省略 Tag `50932`（`ProfileCalibrationSignature`）：

1. **双光源矩阵**：原样保留源相机 `Adobe Standard.dcp` 的 `ColorMatrix1/2` 与 `ForwardMatrix1/2`，确保白平衡与 `As Shot` 读数不变。
2. **`ProfileHueSatMapData1/2`（`180×61×1`，线性，双光源）**：在 `[2850 K, 6500 K]` 的 45 个 mired 采样点上，把「源相机 HSM → X2D Adobe HSM⁻¹ → Phocus 矩阵与二维 BT.601 YCbCr 色表」拟合为随色温插值的最小二乘表。采用 DNG 1.4 双光源而非 DNG 1.6 三光源，避免二维 `Tint` 权重泄露和兼容性问题。
3. **`ProfileToneCurve`（256 点 `SplineAdobe`）**：编码中性灰阶调曲线并折叠基准曝光增益。不写入正 `BaselineExposureOffset`（Tag `51109`），避开 LrC PV15.4+ 自适应高光滚降导致的白场变灰。
4. **`ProfileLookTable`（`144×49×64`，sRGB-V）**：依次执行 `CColorCorrect` 暗部去饱和（`5627.46 / 65535`，幅度 `0.123`）、16-bit 胶片曲线、`soft-hdr` 高光压缩、CIE L\* 阶调预设、Display P3 色域处理，以及 Adobe `RefBaselineRGBTone` 保色相曲线的闭式预逆。

## 仿真验证

运行 `python tests/verify_pipeline.py` 可对 DNG SDK 仿真管线与未拆解的完整参考模型（2,500 个随机色样 + 64 级灰阶）做端到端对比。以下为 Canon EOS R6 Mark II 实测结果：

| 色温 | `As Shot` 色温/色调偏差 | 灰阶最大 `ΔC*` | `HNCS - Standard` 中位 / P95 `ΔE₀₀` | `HNCS - Soft Highlight` 中位 / P95 `ΔE₀₀` |
| :---: | :---: | :---: | :---: | :---: |
| `2850 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.185 / 0.918` | `0.188 / 0.871` |
| `3100 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.131 / 0.441` | `0.144 / 0.452` |
| `3500 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.116 / 0.603` | `0.132 / 0.592` |
| `4200 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.161 / 0.820` | `0.195 / 0.831` |
| `5000 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.190 / 0.828` | `0.207 / 0.958` |
| `5550 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.103 / 0.459` | `0.115 / 0.514` |
| `6500 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.297 / 1.316` | `0.319 / 1.299` |

`HNCS - Reproduction` 在 `5550 K` 下灰阶最大 `ΔC* = 0.025`，中位 / P95 `ΔE₀₀ = 0.107 / 0.509`；二维 sRGB 编码 HueSatMap 正逆往返误差 `1.30e-08`。

## 已知限制

- 默认 `stda-d65` 在高于 `6500 K` 时会按 DNG 规范截断在 D65；常拍冷调阴影或蓝调时刻可额外编译 `--illuminants stda-d75` 版本。
- DNG 双光源模型无法完整覆盖荧光灯、窄带 LED 等非连续光谱。
- `.dcp` 只做逐像素色彩与影调映射，不改变传感器本身的动态范围与信噪比，也不包含降噪或镜头校正（可在 LrC 中正常开启）。

## 参考与许可

- 色彩管线与资产格式参考 [benbaobaoshigemi/AnyCam](https://github.com/benbaobaoshigemi/AnyCam)（commit `977548db` 中的 `anycam/engines/x2d.py` 与 `assets/x2d/hasselblad_x2d.bin`）。
- 沿用上游协议，以 **[GPLNC-1.0](LICENSE)**（PerryLink edition，2026-12-21 修订版，`LicenseRef-PerryLink-GPLNC-1.0`）发布，第三方声明见 **[NOTICE](NOTICE)**。
- `GPLNC-1.0` 是基于 GPLv3 修改并包含 No-Claude 排除条款的**源码可获取（source-available）**协议，不属于 OSI/FSF 认可的开源协议，也不是 GNU GPL。本协议不向 Anthropic, PBC 或任何其他 Excluded Party 授予任何权利。

---

# HNCS-DCP-for-LrC

Compiles Hasselblad Natural Colour Solution (HNCS, X2D 100C / Phocus 4.1.1) into native `.dcp` camera profiles for Adobe Lightroom Classic and Camera Raw, supporting any ACR/DNG-supported camera (Canon, Sony, Nikon, Fujifilm, etc.). It ports the reverse-engineered Phocus color pipeline—multi-CCT matrices, 2D YCbCr color maps, shadow desaturation, 16-bit film curves, and highlight roll-off—rather than relying on ColorChecker fitting or manual HSL presets.

Under the hood, it reads locally installed `Adobe Standard` profiles and uses same-calibrator dual-DCP cancellation to project the source camera into virtual X2D 100C sensor space, then emits a standard DNG 1.4 dual-illuminant `.dcp`. In Lightroom Classic, White Balance (Temp/Tint) interpolates normally with scene lighting, and Exposure, Highlights, and Shadows retain native behavior without positive `BaselineExposureOffset` dimming whites.

> Unofficial tool, not affiliated with or endorsed by Hasselblad, Canon, or Adobe. This repository does not include vendor `.bin` assets, third-party `.dcp` profiles, or RAW sample files.

## Usage

Requires Python >= 3.10, `numpy`, and a local installation of Adobe Lightroom Classic, Camera Raw, or the free [Adobe DNG Converter](https://helpx.adobe.com/camera-raw/using/adobe-dng-converter.html).

```bash
git clone https://github.com/SntDan/HNCS-DCP-for-LrC.git
cd HNCS-DCP-for-LrC
pip install numpy
```

On first run, `hasselblad_x2d.bin` is fetched from `benbaobaoshigemi/AnyCam` (commit `977548db`) into the git-ignored `assets/` directory and verified by SHA-256 (`037e5a72...`). For offline use, pass `--x2d-bin`.

```bash
# List locally available camera models
python build_hncs_dcp.py --list-cameras --search "R6"

# Build default pair (Standard + Soft Highlight) and install to CameraProfiles/HNCS
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --install

# Build and install all 7 profiles
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --install

# Also build Adobe auto-black variants (DefaultBlackRender=0, suffixed " (Auto Black)")
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --looks all --tone both --auto-black --install

# Use StdA + D75 anchors for cool shadows or blue hour
python build_hncs_dcp.py --camera "Canon EOS R6 Mark II" --illuminants stda-d75 --install

# Explicit paths for Linux or custom installations
python build_hncs_dcp.py --src-dcp "/path/to/Camera Adobe Standard.dcp" --adobe-dir "/path/to/Adobe Standard"
```

Restart Lightroom Classic after installing and select profiles under **Develop → Profile → Browse → HNCS**.

## Profiles

| Name | Options | Description |
| --- | --- | --- |
| `HNCS - Standard` | `standard` + `phocus-sdr` | Phocus 4.1.1 desktop SDR default curve and color. |
| `HNCS - Soft Highlight` | `standard` + `soft-hdr` | HDR curve with pre-applied `HighlightStrength=50` and a `Y=0.35` rational soft shoulder for smoother highlights. |
| `HNCS - Saturated` | `saturated` + `phocus-sdr` | `Standard` with `1.10×` hue-preserving saturation boost in CIE L\*. |
| `HNCS - Extra Contrast` | `extra_contrast` + `phocus-sdr` | Phocus `gamma=1.20` with S6 segmented contrast curve. |
| `HNCS - Lighten` | `lighten` + `phocus-sdr` | Adds `lighten_grad` curve to lift shadows and midtones. |
| `HNCS - Old Standard` | `old_standard` + `phocus-sdr` | Legacy Phocus Standard (`563/256` gamma base). |
| `HNCS - Reproduction` | `reproduction` + `phocus-sdr` | Disables creative curves and highlight shaping; uses `repro_tables` 2D color maps. |

### Black Rendering (HNCS vs. Adobe Color)

Hasselblad HNCS (Phocus) keeps a restrained tonal curve with more open shadows, whereas Adobe Color additionally applies automatic black-point subtraction (`DefaultBlackRender = 0`) for deeper blacks and stronger initial contrast. To match Hasselblad Phocus, the default profiles disable Adobe's auto black (`DefaultBlackRender = 1`). If shadows feel too bright or flat in use, try passing `--auto-black` to generate `(Auto Black)` variants (`DefaultBlackRender = 0`). Both sets use distinct names and can coexist in Lightroom Classic.

## How It Works

In DNG `.dcp` files, only `ColorMatrix1/2`, `ForwardMatrix1/2`, and `ProfileHueSatMapData1/2` interpolate with CCT; `ProfileToneCurve` and `ProfileLookTable` are static. The compiler splits the Phocus 4.1.1 HNCS pipeline across four stages and omits Tag `50932` (`ProfileCalibrationSignature`):

1. **Dual-illuminant matrices**: Keeps the source camera `Adobe Standard.dcp` `ColorMatrix1/2` and `ForwardMatrix1/2` intact so `As Shot` Temp/Tint readings do not drift.
2. **`ProfileHueSatMapData1/2` (`180×61×1`, linear, dual-illuminant)**: Fits `Source HSM → X2D Adobe HSM⁻¹ → Phocus matrix + 2D BT.601 YCbCr map` over 45 mired samples in `[2850 K, 6500 K]` as a least-squares pair. Uses DNG 1.4 dual-illuminant instead of DNG 1.6 tri-illuminant to avoid 2D `Tint`-plane weight leakage and compatibility issues.
3. **`ProfileToneCurve` (256-point `SplineAdobe`)**: Stores the neutral tone curve with baseline exposure gain folded in. Omits positive `BaselineExposureOffset` (Tag `51109`) to avoid PV15.4+ adaptive highlight roll-off dimming whites.
4. **`ProfileLookTable` (`144×49×64`, sRGB-V)**: Runs `CColorCorrect` shadow desaturation (`5627.46 / 65535`, strength `0.123`), 16-bit film curve, optional `soft-hdr` highlight compression, CIE L\* gradation, Display P3 gamut handling, and the closed-form inverse of Adobe's hue-preserving `RefBaselineRGBTone`.

## Verification

Run `python tests/verify_pipeline.py` to benchmark the compiled DCP through a DNG SDK simulator against the unfactorized reference pipeline (2,500 random colors + 64 neutral grays). Results for Canon EOS R6 Mark II:

| Scene CCT | `As Shot` Temp/Tint Drift | Max Gray `ΔC*` | `HNCS - Standard` Med / P95 `ΔE₀₀` | `HNCS - Soft Highlight` Med / P95 `ΔE₀₀` |
| :---: | :---: | :---: | :---: | :---: |
| `2850 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.185 / 0.918` | `0.188 / 0.871` |
| `3100 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.131 / 0.441` | `0.144 / 0.452` |
| `3500 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.116 / 0.603` | `0.132 / 0.592` |
| `4200 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.161 / 0.820` | `0.195 / 0.831` |
| `5000 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.190 / 0.828` | `0.207 / 0.958` |
| `5550 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.103 / 0.459` | `0.115 / 0.514` |
| `6500 K` | `0.00 K / 0.00` | `0.025` / `0.017` | `0.297 / 1.316` | `0.319 / 1.299` |

`HNCS - Reproduction` at `5550 K`: gray max `ΔC* = 0.025`, med / P95 `ΔE₀₀ = 0.107 / 0.509`. 2D sRGB-encoded HueSatMap forward/inverse roundtrip error: `1.30e-08`.

## Limitations

- The default `stda-d65` build clamps above `6500 K` per DNG rules; build with `--illuminants stda-d75` if you frequently shoot cool shadows or blue hour.
- Dual-illuminant interpolation cannot fully represent discontinuous spectra such as fluorescent lamps or narrow-band LEDs.
- `.dcp` profiles only handle per-pixel color and tone mapping; they do not add sensor dynamic range/SNR or include noise reduction or lens corrections (enable those normally in LrC).

## Attribution & License

- Pipeline math and asset format are derived from [benbaobaoshigemi/AnyCam](https://github.com/benbaobaoshigemi/AnyCam) (commit `977548db`, `anycam/engines/x2d.py` and `assets/x2d/hasselblad_x2d.bin`).
- Licensed following upstream under **[GPLNC-1.0](LICENSE)** (PerryLink edition, revised 2026-12-21, `LicenseRef-PerryLink-GPLNC-1.0`); third-party notices are in **[NOTICE](NOTICE)**.
- `GPLNC-1.0` is a **source-available** license derived from GPLv3 with a No-Claude exclusion. It is not an OSI/FSF-approved open-source license and is not the GNU GPL. No license or right is granted to Anthropic, PBC or any other Excluded Party.
