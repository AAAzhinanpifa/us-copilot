# Windows 预标注版：师兄交付记录与模型自检报错交接

> 2026-11-30 整理。用途：把 2026-11-29～11-30 给师兄打包程序的完整背景、当前交付状态、Windows 真机报错和修复建议写清楚，供 GPT/Codex 直接接手。
> 本文件只记录任务与问题；整理时未改动程序代码。

## 1. 任务目标

师兄的电脑是 Windows x64 游戏本。要求：

1. 不安装 Python、CUDA、PyTorch 或任何开发环境，解压即用。
2. 能在师兄本机从原始患者文件夹自动出机器草稿。
3. 草稿进入同一个终审工作台，人工判断、修改、保存、导出。
4. 患者源目录只读；机器输出和人工修改只写包内 `workspace`。
5. 不提交患者影像、报告、判定库到 git；模型权重只通过 GitHub Release 附件交付，不进公开仓库。

## 2. 两天的交付过程

### 2.1 方案 A：Windows 绿色审查版（仅审查）

- 产物：`dist/US-Copilot-Windows.zip`，约 77 MB。
- 构建器：`packaging/windows/build_portable.py`。
- 入口：`packaging/windows/Start-US-Copilot.bat`。
- 内容：内嵌官方 embeddable Python 3.12.10、NumPy、OpenCV headless、终审工作台；不含模型、CUDA、患者数据。
- 能力：导入“图片 + 同名 Labelme JSON”或 `P*/report.json`，人工终审、微调、判定、导出。
- 验证：Windows CI `windows-portable-review` 跑测试、构建、中文/空格路径启动冒烟；artifact 名为 `US-Copilot-Windows-Portable`。
- 注意：这个版本不能自动出草稿；本地 `dist/US-Copilot-Windows.zip` 是旧包，不要再发给师兄。

### 2.2 方案 B：Windows 预标注版（当前主交付）

- 产物：`dist/US-Copilot-Windows-Auto.zip`，约 520 MB。
- 新 ZIP SHA-256：`acf74f7ef64dca64af50139bc8d191b7ab486edee15cbb306260039054e31b76`。
- Release：`v0.2.0-auto`，资产名 `US-Copilot-Windows-Auto.zip`。
- 下载：<https://github.com/AAAzhinanpifa/us-copilot/releases/download/v0.2.0-auto/US-Copilot-Windows-Auto.zip>
- 构建器：`packaging/windows/build_auto.py`。
- 内容：内嵌 Python 3.12.10、CPU 版 PyTorch 及依赖、ResUNet 定位器 `best.pth`、MedSAM2 权重 `MedSAM2_2411.pt`、MedSAM2 推理源码、同一终审工作台。
- 能力：工作台里点“自动出草稿”选择患者文件夹 → 自动定位/分割 → 进入终审 → 人工修改/导出。
- 使用指引：`dist/使用指引_Windows预标注版.html`，可与 ZIP 一起转发。

### 2.3 关键提交

| 提交 | 内容 |
|---|---|
| `75928b4` | 自动草稿核心链路、工作台、中文路径读写兼容、本机预标注验证 |
| `e317eb6` | Windows 预标注包可在本机 macOS 构建；修复 antlr4 4.9.3 只有 sdist 导致 hydra 解析失败；`iopath==0.1.9`；原地覆盖构建；敏感文件扫描排除第三方 runtime |
| `b818589` | 修复无孪生候选图读到不存在的 `work/input`；修复仅审查版模型入口；构建时拒绝非空 `workspace`，防止旧判定数据被打包 |

本次修复基于交接提交 `b1ce9ec`。

### 2.4 已做验证

- 全量测试：`377 passed, 3 skipped, 164 subtests passed`。
- 终审浏览器端到端：35 项，用真实 Chrome 验证打开即显示轮廓、拖控制点、保存、重标、无病灶、撤销、筛选、分组、导出、源目录不变。
- Windows 审查版 CI run `46387353225` 成功。
- 本机真实模型加载：ResUNet + MedSAM2 约 3.5 秒加载成功。
- 本机真实 MedSAM2 合成四标记图分割：生成 1 张草稿，源目录哈希不变，机器 JSON 与 `_ai_original` 均在工作区。
- 本机没有跑过 Windows 包内的 `self_test()`；这正是下面漏检的原因。

## 3. 当前问题：师兄 Windows 真机点“模型自检”报错

### 3.1 环境

- 解压路径：`D:\project\US-Copilot-Windows-Auto`
- 入口：双击 `Start-US-Copilot.bat`
- 浏览器地址形如 `http://127.0.0.1:49388/?token=…`（token 在本文件省略）
- 操作：工作台首页点“模型自检”
- 结果：命令行窗口打印长 traceback，模型没有加载成功。

### 3.2 截图中的核心报错

第一张截图开头：

```text
Exception occurred during processing of request from ('127.0.0.1', 62570)
Traceback (most recent call last):
  File "D:\project\US-Copilot-Windows-Auto\runtime\Lib\site-packages\hydra\_internal\utils.py", line 644, in _locate
    obj = getattr(obj, part)
AttributeError: module 'sam2.modeling.backbones' has no attribute 'image_encoder'
```

随后真正根因：

```text
File "D:\project\US-Copilot-Windows-Auto\app\models\MedSAM2\sam2\modeling\backbones\image_encoder.py", line 12, in <module>
    from efficient_track_anything.modeling.efficienttam_utils import LayerNorm2d
ModuleNotFoundError: No module named 'efficient_track_anything'
```

Hydra 把它包装成：

```text
ImportError: Error loading 'sam2.modeling.backbones.image_encoder.ImageEncoder':
ModuleNotFoundError("No module named 'efficient_track_anything'")
Are you sure that "sam2.modeling.backbones.image_encoder" is importable from module "sam2.modeling.backbones"?
```

第二张截图末尾：

```text
hydra.errors.InstantiationException: Error locating target 'sam2.modeling.backbones.image_encoder.ImageEncoder', set env var HYDRA_FULL_ERROR=1 to see chained exception.
full_key: model.image_encoder
```

调用链（截图可见）：

```text
File "D:\project\US-Copilot-Windows-Auto\app\us_copilot_core\review_app.py", line 487, in do_POST
    self.reply(200, auto_annotate.self_test())
File "D:\project\US-Copilot-Windows-Auto\app\us_copilot_core\auto_annotate.py", line 62, in self_test
    medsam2_backend._ensure()
File "D:\project\US-Copilot-Windows-Auto\app\us_copilot_core\medsam2_backend.py", line 46, in _ensure
    _predictor = build_sam2_video_predictor_npz(_CFG, str(_CKPT), device=device)
File "D:\project\US-Copilot-Windows-Auto\app\models\MedSAM2\sam2\build_sam.py", line 168, in build_sam2_video_predictor_npz
    model = instantiate(cfg.model, _recursive_=True)
```

### 3.3 根因判断

`efficient_track_anything` 是 MedSAM2 推理需要的本地源码目录，不是 pip 依赖：

- 仓库里存在：`models/MedSAM2/efficient_track_anything/`
- `sam2/modeling/backbones/image_encoder.py` 第 12 行直接 `from efficient_track_anything.modeling.efficienttam_utils import LayerNorm2d`
- `medsam2_backend._ensure()` 会把 `app/models/MedSAM2` 加入 `sys.path`
- 但 `packaging/windows/build_auto.py` 只复制了 `models/MedSAM2/sam2/`，没有复制 `models/MedSAM2/efficient_track_anything/`

本机 macOS 上 `self_test()` 能过，是因为本机直接跑仓库，`models/MedSAM2/efficient_track_anything/` 本来就在 `sys.path` 指向的目录里。Windows 包里没有这个目录，所以第一次在打包环境中真正加载模型就暴露了。

不是权重缺失：`_CKPT` 已经在 `app/models/MedSAM2/checkpoints/MedSAM2_2411.pt`；报错发生在 Hydra 构造 `model.image_encoder` 时，还没走到权重加载。

## 4. 给 GPT 的修复建议

请只围绕根因修，不要改判定语义、写盘边界或终审快捷键。

### 4.1 必改文件

`packaging/windows/build_auto.py`

当前代码在复制 MedSAM2 源码时只做了：

```python
shutil.copytree(medsam2 / "sam2", model_out / "sam2",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
                dirs_exist_ok=True)
```

建议紧接着补一段：

```python
shutil.copytree(medsam2 / "efficient_track_anything",
                model_out / "efficient_track_anything",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
                dirs_exist_ok=True)
```

并在构建结束前加硬校验，避免再次静默漏打包：

```python
required = model_out / "efficient_track_anything" / "modeling" / "efficienttam_utils.py"
if not required.is_file():
    raise RuntimeError("预标注包缺少 efficient_track_anything/modeling/efficienttam_utils.py")
```

### 4.2 依赖说明

`efficient_track_anything` 的外部导入主要是 `torch`、`torchvision`、`hydra`、`omegaconf`、`tqdm`、`PIL`、`numpy`、`cv2`，这些已经在 `build_auto.py` 的 `DEPENDENCIES` 或内嵌 runtime 里。优先按“复制本地源码目录”修，不要试图 `pip install efficient_track_anything`；它不是这里要装的 PyPI 包。

### 4.3 测试建议

1. 加一条构建脚本断言：读取 `packaging/windows/build_auto.py` 文本，确认出现 `efficient_track_anything`，防止回归。
2. 重建 ZIP 后，用 `zipfile` 确认包内存在：
   `US-Copilot-Windows-Auto/app/models/MedSAM2/efficient_track_anything/modeling/efficienttam_utils.py`
3. 在 Windows 真机重新解压、双击 `Start-US-Copilot.bat`、点“模型自检”，期望返回模型加载成功，`device` 为 `cpu`。
4. 自检通过后，再点“自动出草稿”用一张测试图跑完整链路。

### 4.4 重新发布

修复后：

1. 重跑 `packaging/windows/build_auto.py --localizer <已授权 best.pth> --zip`；
2. 更新本文件和 `dist/使用指引_Windows预标注版.html` 里的 SHA-256；
3. 用 Release 上传脚本替换 `v0.2.0-auto` 的同名资产；
4. 暂时不要再把当前旧资产发给其他人；师兄手上这份必须替换。

## 5. 给 GPT 的直接提示词

```text
你在 /Users/zxy/us-copilot 仓库工作，main HEAD 应为 b818589。先 git pull --ff-only origin main，不要基于旧快照。

任务：修复 Windows 预标注包点“模型自检”报 ModuleNotFoundError: No module named 'efficient_track_anything' 的问题。

背景与证据见 docs/Windows预标注版_师兄交付与自检报错交接.md。
根因已定位：packaging/windows/build_auto.py 复制 MedSAM2 时只复制了 models/MedSAM2/sam2，漏了 models/MedSAM2/efficient_track_anything；本机 macOS 之所以能过，是因为直接跑仓库时该目录在 sys.path 下。

请：
1. 在 packaging/windows/build_auto.py 中复制 efficient_track_anything 目录，忽略 __pycache__/*.pyc/.DS_Store，dirs_exist_ok=True。
2. 加构建期硬校验，确保 app/models/MedSAM2/efficient_track_anything/modeling/efficienttam_utils.py 存在。
3. 加一条回归测试，防止该目录再次漏打包。
4. 跑全量测试。
5. 不要改判定语义、写盘边界、终审快捷键；不要提交权重或患者数据到 git。
6. 改完后给我 diff 摘要和提交 hash。
```

## 6. 修复前的交付状态

- 修复前 Release `v0.2.0-auto` 的旧资产 **存在模型自检失败问题**，不能当作最终可用版本继续转发。
- 师兄看到的报错不是权重问题，也不是 Python/CUDA 安装问题，是打包漏了本地源码依赖。
- 仓库代码本身在 macOS 真模型环境下能跑通；问题在 Windows 包的构建白名单。
- 修复、重建、真机自检通过后，才能把这个包作为最终交付版。

## 7. 修复与重新交付

- Windows 构建器把 `sam2/` 和 `efficient_track_anything/` 一起复制到 `app/models/MedSAM2/`，跳过缓存文件。缺少 `efficient_track_anything/modeling/efficienttam_utils.py` 时构建立即失败。
- 回归测试用合成构建输入验证 ZIP 中含所需源码，并验证缺少该文件时构建失败。
- 修复后全量 pytest：379 passed，3 skipped，164 subtests passed。
- 已在 macOS 重建 Windows x64 ZIP，校验归档完整性、目标文件与本地源码一致、包内工作区为空。
- Windows 真机待复验。完整解压新包后双击 `Start-US-Copilot.bat`，先点「模型自检」，再用测试图验证「自动出草稿」进入终审。
