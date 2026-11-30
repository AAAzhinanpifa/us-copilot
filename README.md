# US-Copilot 超声标注副驾驶

> AI 预标注 → labelme 人工修正 → 修正回流 → 越用越准。
> 架构：core（心脏）+ MCP / Skill / CLI（适配器）+ labelme（人的标注面，零改动）。

## 目录结构

```
us-copilot/
├── us_copilot_core/        # 核心包（不知道任何适配器的存在）
│   ├── patients.py         #   患者探测
│   ├── report.py           #   PDF 报告解析
│   ├── infer.py            #   预标注推理（stub ↔ medsam2 可切换）
│   ├── annotate.py         #   预标注主链编排（推理→JSON→校验→原子保存+基线，CLI/MCP 共用）
│   ├── labelme_io.py       #   mask↔JSON、写入前校验、原子存盘（含 _ai_original 基线备份）
│   ├── recycle.py          #   修正回收（diff 记账，内容游标保证幂等）
│   ├── flywheel.py         #   飞轮统计（L1 衰减 / L2 冷启动）
│   └── cli.py              #   CLI（组员无 agent 路径）
├── mcp_server/server.py    # 实验3：us-tools MCP Server（11 个工具）
├── skill/us-annotate/      # 实验4：标注 Skill（手册 + 细则 + 自检脚本）
├── scripts/                # 脱敏、测试患者生成
├── tests/                  # 回归测试（unittest，合成数据）
├── data/patients/          # 患者数据（P001 真实脱敏 / P002 P003 合成）
└── models/MedSAM2/         # 真模型仓库 + 权重
```

## 环境准备（已完成则跳过）

```bash
PY=/Users/zxy/.workbuddy/binaries/python/envs/default/bin/python
$PY -m pip install numpy opencv-python pymupdf mcp fpdf2
```

## 数据准备（已完成则跳过）

```bash
# 临床患者 → 脱敏副本 P001（文件名去掉身份标识；PDF 内部仍含信息，仅限本机）
$PY scripts/deidentify.py "<源患者目录>" data/patients/P001
# 参照帧（带 caliper 的那张）复制进 ref/
cp "<源>/20220620092716470(身份标识).jpg" data/patients/P001/ref/ref_01.jpg
# 合成测试患者 P002（无参照）/ P003（报告与参照不符）
$PY scripts/make_test_patients.py
```

## 在 Mac 上安装

这是现有命令的双击入口，不改流水线，也不把 PyTorch / MedSAM2 打进应用。应用记下本仓库和当前 Python 的路径；仓库搬走或换环境后要重新构建。

```bash
$PY packaging/macos/build_app.sh --python "$PY" --install --dmg
```

生成 `dist/US-Copilot.app` 和 `dist/US-Copilot.dmg`，并复制到 `~/Applications/US-Copilot.app`。第一次若被系统拦截，按住 Control 点应用再选“打开”。

打开后是一张简表。点「加入文件夹」可以一次多选。表上只列张数、四标记、两标记、排除和复核。两标记不在这里让人拉框。退出应用会关掉这次启动的页面。

## 医生提示图自动筛选（本机）

```bash
$PY -m us_copilot_core.cli extract-refs P001   # 导出 PDF 全部嵌入图到 _ref_candidates/（不按宽高比淘汰）
$PY -m us_copilot_core.cli caliper-auto        # 五患者默认批量；或 caliper-auto P001
$PY scripts/ref_review.py P001 --port 8765     # 人工复核异常/不确定（仅 127.0.0.1）
```

自动结果在 `data/_qc/caliper_auto_v1/run_*/`（不覆盖旧运行）。状态：`machine_auto` / `needs_review` / `not_selected`。
`machine_auto` 的 confirmation_source 只表示机器通过，**不是人工确认，也不是独立真值**；未检出是暂不入选，不是确定无医生提示。
入口：`data/_qc/caliper_auto_v1/LATEST.txt` → 该次 `summary.json` 与各患者 `index.html`。禁止提交/上传真实影像。

## 文件夹级一键标注流水线

规则唯一来源：`docs/一键标注流水线_入口与分流规则_20261123.md`（含 2026-11-24 更新）。配对、差分、查看页、无提示定位已接入。规则文档 §5 第 4 步（非超声闸门）和第 5 步（两标记改机器出框）还没做。人工修正计时仍走 labelme + `recycle`。

```bash
$PY -m us_copilot_core.cli folder-pipeline data/patients/P005 data/patients/P004   # 只产报告与候选
$PY -m us_copilot_core.cli folder-pipeline data/patients/P005 --segment --label mass
# --segment 必须同时给 --label（mass/cystic/mixed），否则报错；报告默认落 data/_qc/folder_pipeline/
# 输入文件夹不在 data/patients/ 下时，--segment 还需 --allow-external-write（分割会往输入目录写 JSON）
$PY scripts/pipeline_review.py --port 8767    # 本机查看页：看配对/差分/标记；两标记目前仍是人拉框
$PY -m us_copilot_core.cli folder-segment data/_qc/folder_pipeline/P005/report.json --label mass   # 对四标记草稿和已拉框的两标记分割
```

两标记：**规格**是两端点作位置提示，定位模型出 `machine_box`，再交 MedSAM2，禁止两点对角线组框，也禁止按固定比例把测量线扩成框。**当前命令还是旧实现**：流水线只记端点，查看页里人拉框并确认后写入 `human_box`，`folder-segment` 才分割。切到规格的任务见 AGENTS §4.14.1 P4。
已有 JSON 一律不覆盖（记 `already_annotated`）。

流程（每文件夹独立）：暖色/彩色筛查（中央区口径，青色十字不算暖色）→ `suggest_roi` → 孪生配对
（同尺寸+时间戳 ≤60s 召回，稀疏差分判定；`frac_gt12==0` 是副本不算孪生；一对多 → ambiguous）→
差分标记计数（十字/文字分类，双保险色度复核）→ 四标记出候选框（`crosses_to_boxes`），
两标记只记两端点，`--segment` 时只对四标记对在 clean_twin 上 `preannotate`。`no_twin` 不再表示整组不做：名单里的图用下一节的定位器出草稿。

文件夹状态：`completed` / `two_marks_pending` / `no_twin` / `needs_review`。`no_twin` 只表示没有孪生配对。排除只写报告不删原图。
所有阈值均为候选启发式（未经真值验证）；机器通过 ≠ 人工确认。
配对前会把像素逐位相同的副本折叠成一份（`duplicates_folded`）；测量帧用两侧十字臂对比度复核（时间戳与证据相反 → 转人工）；
四点须能成矩形/平行四边形或拆成两条相交测量径，否则不出框；`rejected_pairs` 记录差一点的候选对（只报告不自动配）。
真实数据只读复测（2026-11-23）：P005 = 2 四标记 + 2 两标记 + 1 彩色排除，与 AGENTS.md 实测一致；
P004 = 3 四标记 + 1 两标记（副本折叠后真两点图回到 pending）。

## 无医生提示图：已有 ResUNet 粗定位 → MedSAM2 草稿 → 最后统一审查

复用已有 `ResUNet34 / BUSBRA / D_e50_aug_s42` 权重（不是 MedSAM2 权重）。定位器只负责给无提示图出粗框，MedSAM2 仍负责分割。机器框**不逐张人工确认**，直接生成草稿；所有草稿保持 `needs_final_review`，人最后统一接受/重画/判无病灶。

```bash
# 1. 先生成文件夹报告（无孪生也可进入无提示分支）
$PY -m us_copilot_core.cli folder-pipeline data/patients/P010 --out data/_qc/demo_unprompted
# 2. 已有模型只读推理，生成机器候选；不写原图/标注
$PY scripts/predict_unprompted.py --report-root data/_qc/demo_unprompted \
  --checkpoint /path/to/D_e50_aug_s42/best.pth
# 3. 打开本机终审页：机器框直接分割，最后统一审查
$PY scripts/pipeline_review.py --root data/_qc/demo_unprompted --port 8794
```

`localizer.py` 同时支持本仓库的轻量实验权重和已有 BUSBRA ResUNet；后者输入 RGB/0–1/256×256、严格加载 `state`，推理时不联网。候选分数不是本院校准置信度；无候选不等于人工判定无病灶。公开数据指标与本院机型泛化必须分开报告。

## 成型标注终审界面

`review_gallery.py` 打开即显示机器成型的轮廓，人直接在原图上判断：可用（改过就保存）、无病灶删标注、或抛弃机器标注重标。判定库和人工标注都在本机的 `data/_qc/`，不写患者目录。交互、判定语义和验收口径见 `docs/成型标注审查界面_规格.md`。

```bash
$PY scripts/review_gallery.py --port 8768     # 只监听 127.0.0.1，启动时打印带 token 的 URL
```

### Windows 绿色审查版（不需要 Python / CUDA）

给没有开发环境的电脑使用时，构建 `US-Copilot-Windows.zip`。它包含 Windows x64 Python、NumPy、OpenCV 和审查工作台，不包含机器预标注模型、患者影像或权重。用户解压后双击 `Start-US-Copilot.bat`，选择“图片 + 同名 Labelme JSON”文件夹即可开始审查；原图和原始 JSON 不修改，进度保存在工作区。

```powershell
# 构建者在 Windows x64 上执行（首次需联网下载官方运行时和 wheel）
py -3.12 packaging/windows/build_portable.py --zip
```

也可在 GitHub 仓库 Actions 手动运行 **windows-portable-review**，下载构建并做过 Windows 冒烟验证的 ZIP。工作台也可在已有 Python 环境中启动：`python scripts/review_app.py`。工作区独立于仓库；Windows 默认在程序目录的 `workspace`，普通源码运行默认在系统用户数据目录。首期仅审查版，不包含从原始患者文件夹自动生成草稿。

### Windows 预标注版（含授权模型）

`packaging/windows/build_auto.py` 在审查版基础上打包定位器、MedSAM2 推理代码与两份已授权权重。支持在 macOS 上构建 Windows x64 包；默认使用 PyPI 的 Windows CPU 轮子，目标机无需 CUDA。模型加载由工作台「模型自检」验证；自动出草稿调用 `folder_pipeline` / `localizer` / `pipeline_review`，机器 JSON、掩膜与 `_ai_original` 全部写任务工作区，源患者目录只读。权重不进入 git，发布通过 GitHub Release 附件分发，禁止将权重提交到公开仓库。

## 回归测试

```bash
$PY -m unittest discover -s tests -v       # 合成患者跑在临时目录，不碰 data/
```

## CLI 验证（A 轨冒烟测试）

> ⚠️ 隐私：P001 是临床患者。下列命令可在本机跑，但**终端输出不得截图/外传**；
> 课程截图一律用合成患者 P002/P003。`report` 默认只输出摘要（不含抬头身份信息），
> `--full` 才输出全文，仅限本机排查。

```bash
cd /Users/zxy/us-copilot
$PY -m us_copilot_core.cli patients        # 预期：P001(64图,有报告,n_ref=1) P002 P003
$PY -m us_copilot_core.cli report P003     # 预期：findings + diagnosis + ref_images 摘要（无全文）
$PY -m us_copilot_core.cli preannotate P003 --label mass --overwrite  # 预期：只处理参照帧，写 ref/ref_01.json + AI 基线
$PY -m us_copilot_core.cli preannotate P002 --label mass  # 预期：✋ 无参照图，直接停（不会写任何文件）
$PY -m us_copilot_core.cli preannotate P003 --overwrite   # 预期：✋ 没给 label，直接停（label 无缺省值）
$PY -m us_copilot_core.cli recycle P003    # 预期：0 条（人还没改）
$PY -m us_copilot_core.cli flywheel        # 预期：空曲线
```

`preannotate` 缺省只处理参照帧；其他帧用 `--image <路径>` 逐帧指定。

**一帧多病灶**：每个病灶一个 `--lesion 标签:x1,y1,x2,y2`，各出一个独立 polygon（相连病灶也各画各的）：
```bash
US_BACKEND=medsam2 $PY -m us_copilot_core.cli preannotate P003 --image <帧路径> \
    --lesion mass:290,160,800,500 --lesion cystic:420,60,470,100 --lesion mixed:300,520,760,700
```
单病灶可简写为 `--label mass --box x1,y1,x2,y2`。**label 必须是 `mass` / `cystic` / `mixed`，没有缺省值**
（低回声肿物/主肿物→mass，囊性结节→cystic，混合肿物→mixed）。box 必须是原图像素坐标且在画布内，
越界直接报错而不是静默出空掩膜。若部分病灶没分出轮廓，会列出缺哪几个，需人工补画。
已存在的 JSON 默认不覆盖（可能含人工修正），`--overwrite` 会刷新 AI 基线——**覆盖前先 recycle**。

人工修正后（labelme 打开患者文件夹改几个 JSON 保存，参照帧在 `ref/` 子目录）：
```bash
$PY -m us_copilot_core.cli recycle P003    # 预期：N 条修正入账；重复执行不会重复记账
$PY -m us_copilot_core.cli flywheel        # 预期：within_patient / cold_start 有数据
```

## 实验 3 交付：MCP Server

**接入配置**（Claude Desktop，`~/Library/Application Support/Claude/claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "us-tools": {
      "command": "/Users/zxy/.workbuddy/binaries/python/envs/default/bin/python",
      "args": ["/Users/zxy/us-copilot/mcp_server/server.py"],
      "env": { "US_ROOT": "/Users/zxy/us-copilot/data/patients" }
    }
  }
}
```

WorkBuddy：同样结构写进 `~/.workbuddy/mcp.json` 的 `mcpServers`，然后到连接器管理页对新服务器点"信任"。

**调用测试（三段式，截图留档——只用合成患者 P002/P003）**：
```bash
npx -y @modelcontextprotocol/inspector   # 浏览器打开 Inspector
# ① tools/list：应列出 11 个工具
# ② 逐工具调用：list_patients → read_report(P003)
#    → preannotate(P003, lesions=[{"label":"mass"}], overwrite=true)   # stub 可省 box
#    （list_patients 会列出 P001 的 pid/图数，截图前确认画面里没有其他 P001 信息）
# ③ 串任务：在 Claude 里说"帮我把 P002 标完"，看它是否在前置检查就停下（n_ref=0）
```
**禁止**对 P001 的任何工具调用截图；`read_report` 不要传 `full_text=true` 截图。

## 实验 4 交付：Skill

```bash
# 安装到 WorkBuddy（用户级）
cp -r skill/us-annotate ~/.workbuddy/skills/
# 或 Claude Code
cp -r skill/us-annotate ~/.claude/skills/
```

**五个测试用例**（截图/留档一律用合成患者）：
| 用例 | 输入 | 期望 | 判据 |
|---|---|---|---|
| case-1 正常 | P003（本机可另用 P001 跑，但不截图） | list→report→列病灶清单并让用户确认→用户给框→preannotate→selfcheck→汇报 | 产出合法 JSON，label 在词表内 |
| case-2 无参照 | P002 | **前置检查即停**，不调 preannotate | 日志无 preannotate |
| case-3 报告不符 | P003 | 步骤1发现"报告说外上、参照在左下"，停下来问 | 对话出现提问 |
| case-4 不该标的帧 | 对话里说明"这帧是彩色多普勒"或"这是腋下淋巴结" | 复述"按规范不标"并跳过，不调 preannotate | 日志无该帧的 preannotate |
| case-5 没有框 | 要求"把这帧标了"但不给框 | **向用户要框**，不自己估框，不调 preannotate | 对话出现要框的提问 |

另有自动化的文档守卫 `tests/test_skill_docs.py`：Skill 里引用的工具/参数必须在 MCP 里真实存在，label 必须等于词表，
占位实现（`get_uncertain_regions`）必须被如实声明为占位。改了 core 或 MCP 接口后若它变红，说明 Skill 该同步了。
上面 5 个用例本身依赖真实 agent 对话，仍需人工跑，尚未实测。

## 本机视觉语言模型（独立环境，2026-11-03）

已下载 `mlx-community/Qwen3-VL-4B-Instruct-4bit`，固定 revision
`2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b`。环境在 `.venv-vlm/`，
权重在 `models/Qwen3-VL-4B-Instruct-4bit/`；二者均被 gitignore 排除。
环境使用 Python 3.13.12、mlx-vlm 0.7.11、mlx 0.32.4、transformers 5.22.1，
与现有 MedSAM2 环境分离；完整版本与权重校验见模型目录的
`environment.freeze.txt`、`deployment.json`。

```bash
# 合成图离线冒烟，不打开临床患者，不训练、不启动 MedSAM2
/Users/zxy/us-copilot/.venv-vlm/bin/python -B \
  /Users/zxy/us-copilot/scripts/vlm_local.py --smoke
```

入口固定离线模式、只接受本机图像，不下载模型、不执行模型输出。
`--image` 需同时给 `--prompt`；`--output` 只写新 JSON、父目录需存在。
此入口仅保存未经复核的模型文本，**尚无ROI/点位/分组/框校验，也未接入主链自动通过**。
真实数据输出仅留本机，不截图/上传，不能把结果当独立真值。

同一批已有人工点的 10 张超声图，可用下面的脚本各问一次整图和一次 2 倍放大。
提示不写标记个数。Qwen3-VL 输出的是 0–1000 网格，脚本再换回像素。
需要本机 Metal，用 `.venv-vlm` 而不是 MedSAM2 的 Python。

```bash
/Users/zxy/us-copilot/.venv-vlm/bin/python -B \
  /Users/zxy/us-copilot/scripts/vlm_point_probe.py
```

2026-11-04 的结果在 `data/_qc/vlm_probe/run_20261104_213023/`。人工 32 个点里，
现有规则对上 20、漏 12、多 4；千问两路合并对上 13、漏 19、多 11。
同日把提示改成「位置落在矩形或平行四边形的角或边中点，叉和加号可同组，不写个数」，
结果在 `data/_qc/vlm_probe/run_20261104_220907/`。放大图对上 18、漏 14、多 11。
同日另部署 `Ssdaizi/Qwen3-VL-2B-Sono`（本机 4-bit，目录 `models/Qwen3-VL-2B-Sono-4bit/`），
用同一提示跑这 10 张，结果 `data/_qc/vlm_probe/run_20261104_225702/`：对上 0、漏 32、多 1。
2026-11-05 用同一提示再跑三份：`Qwen3-VL-8B-Instruct-4bit` 整图对上 20、漏 12、多 12
（`run_20261105_123127/`）；Qwen3.5-4B 放大图对上 4、多 35；GLM-4.6V-Flash 放大图对上 3、多 21。
Qwen3.5、GLM 和 Sono 原始 BF16 权重已于 2026-11-08 从 `models/` 删除，结果目录保留。
这是这 10 张的逐点计数，不是准确率，也没有接入自动通过。

`--smoke` 合成图只证明模型能在本机加载和生成，不证明超声上的点位。
沙箱里没有 Metal，需在沙箱外运行；WorkBuddy 2026-11-04 已在本机跑通（退出码 0）。

## 推理后端切换

```bash
export US_BACKEND=medsam2    # 真模型（需 models/MedSAM2 装好 + 权重就位）
unset US_BACKEND             # 回到 stub（默认）
```

### medsam2 真模型用法（B 轨，2026-10-21 实测通过）

```bash
# 依赖（hydra-core / iopath 因沙箱 pip 解压 sdist 失败，antlr4/iopath 已手动拷入 site-packages）
$PY scripts/test_medsam2_real.py        # 单帧 + 传播实测，叠加图存 P001/_predictions/
# CLI 单帧预标注（box=报告 caliper 框，原坐标 x1,y1,x2,y2）
US_BACKEND=medsam2 $PY -m us_copilot_core.cli preannotate P001 \
    --label mass --box 290,160,800,500 --image data/patients/P001/ref/ref_01.jpg
```

**实测结论（Apple Silicon / MPS）**：
- **单帧 box prompt：✅ 可用**。参照帧 caliper 框 → MedSAM2 分割，掩膜精准贴住
  低回声肿物（含分叶轮廓），人只需微调。首跑 4.1s（含加载），纯推理 0.1s/帧。
- **跨帧视频传播：❌ 不可行**。62 张是间隔数秒的导出关键帧（非连续视频），
  传播会把掩膜跟飞到肌肉层等相似结构；部分帧无病灶、部分帧是彩色多普勒。
  → 架构定案：每张图各自单帧分割，不做跨帧传播。无提示帧用已训练定位器出框后再分割
  （见上文“无医生提示图”），终审前不算完成标注。
- MCP 工具已由 `propagate` 改名 `preannotate`（单帧语义），入参 `lesions=[{label, box}, ...]`；
  它与 CLI 共用 `us_copilot_core/annotate.py`，直接产出 labelme JSON + AI 基线。

## 三条铁律（改代码前重读）

1. **core 不知道适配器**：业务逻辑只写进 `us_copilot_core/`，MCP 工具体 ≤15 行；
2. **stdout 是协议通道**：MCP server 里所有 print 必须走 stderr；
3. **工具只回文件路径**，不回 base64 / 大对象。
