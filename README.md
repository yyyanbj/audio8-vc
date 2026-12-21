<p align="center">
  <img src="packaging/windows/assets/audio8_speech.svg" width="84" height="84" alt="Audio8-Speech Icon" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="packaging/windows/assets/audio8_rvc.svg" width="84" height="84" alt="Audio8-RVC Icon" />
</p>

# Audio8 Voice Suite（双版本独立构建）

本仓库共享底层音频直通、ONNX Runtime 跨硬件加速与 Windows 原生桌面框架，并按产品定位彻底拆分为**两个可同时并存安装、依赖与界面完全隔离的独立版本**：

| 版本 | 产品名称 / 可执行文件 | 核心定位与能力 | 默认端口 / 数据目录 | 依赖与模型精简 |
| --- | --- | --- | --- | --- |
| **AI 语音输出版** (`speech`) | `Audio8-Speech.exe` / `a8speech` | **文字直出 AI 语音 (TTS)**（支持直通声卡/VB-Cable 虚拟麦克风、浏览器试听、一键导出 WAV）+ **说话转 AI 语音 (先 ASR 后 TTS)** + 16 款内置 `.a8voice` 音色（含豆包 Vivi 2.0）+ 3~15 秒零样本克隆 | `8025` / `%LOCALAPPDATA%\Audio8-Speech` | 移除 RVC 引擎与模型 |
| **实时语音变声版** (`rvc`) | `Audio8-RVC.exe` / `a8rvc` | **纯 ONNX RVC v2 超低延迟 (100~300ms) 流式实时变声**（保留原声语气/节奏/情感、SOLA 无损拼接、半音变调、FCPE/RMVPE/DSP 音高、静音门限、响度融合、离线音频文件变声试听与 `.onnx` 音色管理） | `8026` / `%LOCALAPPDATA%\Audio8-RVC` | 彻底移除 `sherpa-onnx`、`tokenizers`、Audio8 模型与 `.a8voice` 音色，零 PyTorch |

> 两个版本拥有独立的 Inno Setup `AppId`、桌面图标、开始菜单项、默认本地端口（`8025` / `8026`）和数据目录，支持在同一台 Windows 电脑上**并存安装与同时运行**。

---

## 版本一：`Audio8-Speech`（AI 语音输出版：TTS + 先 ASR 后 TTS）

基于 **Edge0-AI `Audio8-TTS-0.1B` ONNX INT8** + **SenseVoice INT8 ASR** + **Silero VAD** 构建，专注高质量 AI 语音输出：

- **文字直出 AI 语音（TTS 输出）**：
  - 支持直接流式输出到**本机扬声器或 VB-Cable 虚拟麦克风**（`POST /api/tts/speak`、`a8speech speak`，快捷键 `Ctrl+Enter`），并可在播报中随时一键中断（`POST /api/tts/speak/stop`）。
  - 若「先 ASR 后 TTS」已在使用同一输出声卡，文字 TTS 自动复用同一输出队列，无声卡占用冲突。
  - 支持浏览器流式试听（`POST /api/tts/stream`）与一键合成导出标准 PCM16 WAV 文件（`POST /api/tts/wav`）。
- **说话转 AI 语音（先 ASR 后 TTS）**：
  - 流水线：`麦克风 / PCM 流 → Silero VAD 切分 → SenseVoice INT8 ASR → Audio8-0.1B ONNX INT8 流式合成 → 44.1kHz 输出`
  - **内存级前缀 KV/SSM 状态缓存**：加载 `.a8voice` 时仅执行一次前缀 Prefill，后续实时发声跳过 80%+ Prefill 计算。
- **开箱即用音色库 & 零样本克隆**：
  - 内置 **16 款精选 `.a8voice` 音色包**（仅 ~51 KB，含 **豆包 · Vivi 2.0 (`doubao_vivi`)**、二次元、游戏角色、中文与英文精选，详见 [`src/a8vc/voices/builtins/ATTRIBUTION.md`](src/a8vc/voices/builtins/ATTRIBUTION.md)）。
  - 支持上传 3~15 秒干净人声一键打包为便携 `.a8voice` 单文件音色（支持自动 ASR 转写）。

### 快速启动（AI 语音版）

```bash
# 安装完整开发环境
uv sync --extra all --extra dev

# 下载 Audio8-0.1B ONNX INT8 + SenseVoice ASR + Silero VAD（国内可加 --mirror）
uv run a8speech download --all --mirror

# 启动 AI 语音版桌面窗口 / Web 控制台（默认 http://127.0.0.1:8025）
uv run a8speech desktop
uv run a8speech serve

# CLI 文字直接输出到本机声卡 / 虚拟麦克风，或导出 WAV（内置 doubao_vivi 豆包 Vivi 2.0）
uv run a8speech speak --voice doubao_vivi --text "你好呀，我是豆包语音助手！"
uv run a8speech synth --voice doubao_vivi --text "今天的阳光真好啊，一起去散散步吧！" --out outputs/demo.wav

# CLI 本机麦克风先 ASR 后 TTS 直通
uv run a8speech live --voice doubao_vivi
```

---

## 版本二：`Audio8-RVC`（实时语音变声版：纯 ONNX RVC v2）

基于**纯 ONNX Runtime RVC v2** 流式架构构建（端侧**零 PyTorch、零 `sherpa-onnx`、零 `tokenizers`**），无需等待句末停顿或语音识别：

- **100~300ms 超低延迟流式变声**：`16kHz 滑窗输入 → ContentVec-768 + FCPE/RMVPE 并发提取 → skip_head 截断 RVC v2 NetG → SOLA 相位对齐拼接 → 32/40/48kHz 实时输出`。
- **实时热调参数**：运行中无需停机即可热切 `.onnx` 音色、调整变调半音（含「男→女 +12」「女→男 -12」快捷预设）、分块时长（80~240ms）、F0 算法（FCPE / RMVPE / DSP）、静音门限与原声响度融合比例。
- **离线音频文件变声试听**：界面内置离线音频上传转换（`POST /api/rvc/convert`），一键试听与下载变声 WAV。
- **训练与 `.pth → .onnx` 导出**：仓库内置 [`training/rvc/`](training/rvc/README.md) 工具链，可将现有 RVC v2 `.pth` 无损导出为 `.onnx` 或微调专属音色。

### 快速启动（实时语音变声版）

```bash
# 仅需 RVC 轻量依赖（无需 sherpa-onnx）
uv sync --extra audio --extra download --extra desktop

# 下载 RVC 纯 ONNX 基础模型（ContentVec-768 INT8 + FCPE，仅 ~157 MB；GPU 可选 --rvc-hq）
uv run a8rvc download --rvc --mirror

# 导入一个 RVC v2 .onnx 音色模型
uv run a8rvc rvc import path/to/my_voice.onnx --id my_voice --name "我的音色" --default-pitch 12

# 启动实时语音变声版桌面窗口 / Web 控制台（默认 http://127.0.0.1:8026）
uv run a8rvc desktop
uv run a8rvc serve

# CLI 实时变声直通 / 离线转换 / 延迟基准测试（含豆包 Vivi 2.0 RVC 音色 doubao_vivi）
uv run a8rvc live --voice doubao_vivi --pitch 12 --block-ms 160
uv run a8rvc rvc convert --in dry.wav --out morphed.wav --voice doubao_vivi --pitch 12
uv run a8rvc rvc benchmark --voice doubao_vivi --blocks 10

# 双版本全链路自动化基准测试（Audio8-Speech + Audio8-RVC）
uv run python scripts/benchmark_suite.py --output-json outputs/benchmark_report.json
```

> 开发者如需同时调试两套引擎，仍可使用 `a8vc`（`--edition full` 默认模式）或通过 `a8vc --edition speech` / `a8vc --edition rvc` 切换版本。

---

## Windows 双版本独立打包（安装向导 `.exe` + 免安装便携版 `.zip`）

前提：Windows 10/11 x64，Python 3.11+（推荐 `uv`），如需生成 `.exe` 安装向导请安装 [Inno Setup 6](https://jrsoftware.org/isdl.php)。

```powershell
# 1. 一键同时构建两个版本（Audio8-Speech + Audio8-RVC）CPU 版
.\packaging\windows\build_windows.ps1 -Edition all -Provider cpu

# 2. 单独构建「AI 语音输出版 (Audio8-Speech)」（支持 cpu / dml / cuda）
.\packaging\windows\build_windows.ps1 -Edition speech -Provider dml

# 3. 单独构建「实时语音变声版 (Audio8-RVC)」（完全排除 sherpa-onnx 与 Audio8 模型）
.\packaging\windows\build_windows.ps1 -Edition rvc -Provider dml

# 4. 离线全量打包（按版本自动预置对应模型）
.\packaging\windows\build_windows.ps1 -Edition speech -Provider dml -BundleModels -UseMirror
.\packaging\windows\build_windows.ps1 -Edition rvc -Provider dml -BundleModels -UseMirror
```

产物输出至 `dist\release\`：
- **AI 语音版**：`Audio8-Speech-<version>-win64-{cpu,dml,cuda}-{setup.exe,portable.zip}`
- **实时变声版**：`Audio8-RVC-<version>-win64-{cpu,dml,cuda}-{setup.exe,portable.zip}`
- `SHA256SUMS.txt`

### GitHub Actions 云端自动构建与 Win10 / Win11 矩阵验证

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 与 [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml) 会并行构建 **Audio8-Speech** 与 **Audio8-RVC** 的 **CPU / DirectML GPU (`dml`) / NVIDIA CUDA (`cuda`)** 安装包与便携版。
- 发版前自动在 **`windows-2022`（Win10 基线）** 与 **`windows-2025`（Win11 24H2 基线）** 上分别对**两个版本**执行静默安装、覆盖升级 `[InstallDelete]`、静默卸载、便携版 Mark-of-the-Web 解锁、原生桌面窗口 `--smoke-test`、依赖隔离检查以及真实模型 + 无头浏览器端到端测试。

---

## 在 Windows 游戏 / 语音软件中接入虚拟麦克风

1. 安装免费虚拟声卡驱动（如 **VB-CABLE** 或 **VoiceMeeter**）。
2. 在 **Audio8-Speech** 或 **Audio8-RVC** 中将输出设备选为带 `[推荐:虚拟声卡]` 标签的 **`CABLE Input (VB-Audio Virtual Cable)`**。
3. 在 Discord / OBS / QQ / 微信 / 游戏语音设置中，将麦克风输入设为 **`CABLE Output (VB-Audio Virtual Cable)`** 即可实时输出 AI 语音或变声人声。

## 许可证与合规提示

- 本项目自身代码采用 **Apache-2.0** 协议。
- 上游 **Edge0-AI Audio8-TTS-0.1B 模型权重（含 ONNX INT8）** 采用 **Audio8 Community License v1.0**（年营收 200 万美元以下可免费商用），请在使用与分发模型权重前查阅 [Edge0-AI/Audio8_TTS](https://github.com/Edge0-AI/Audio8_TTS) 官方许可条款。
- RVC 基础模型（ContentVec-768 / FCPE）采用 MIT 协议；请勿在未经本人授权的情况下克隆他人声音或用于欺诈、冒充等用途。
