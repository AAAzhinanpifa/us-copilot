# 实验 3 + 实验 4 结合 US-Copilot 的设计方案

> 2026-10-19 · 一次开发，同时交两份作业，且两份都是项目真实组件（不是为交作业造的一次性 demo）

---

## 0. 一句话总纲

**MCP 是器官，Skill 是手艺。**

- **实验 3（MCP Server）= 能力层**：把 US-Copilot 能对数据做的原子操作暴露成标准工具。模型无关、客户端无关，Claude Desktop / WorkBuddy / Cursor 都能接。
- **实验 4（Skill）= 流程层**：把"怎么把一个患者标完"这套组内经验写成可执行 SOP —— 先做什么、卡住怎么办、什么时候**必须停下来问人**。
- **项目本体 = 业务层**：网页/桌面界面、视觉呈现、飞轮统计看板。

判据只有一条：**如果这段内容换个人、换个模型也成立，它属于 MCP；如果它是"我们组就是这么干的"，它属于 Skill。**

判断标准（病灶边界怎么定）→ Skill。  
模型推理（掩膜算出来）→ MCP。  
这条线一旦划错，两个实验就变成互相重复的代码。

---

## 1. 实验 3：MCP Server 设计

### 1.1 基本参数

| 项        | 取值                                                                            |
| -------- | ----------------------------------------------------------------------------- |
| Server 名 | `us-tools`                                                                    |
| 语言 / SDK | Python + `mcp`（`pip install "mcp>=2,<3"`，2026-07 起 `pip install mcp` 装的是 2.x） |
| 传输       | stdio（本地工具型，课程够用；部署到服务器再换 streamable-http）                                    |
| 代码位置     | `us-copilot/mcp_server/server.py`                                             |
| 依赖       | `mcp` `pymupdf` `numpy` `opencv-python`；模型侧 `torch` + MedSAM2（lazy import）    |

> ⚠️ 版本陷阱：2026 年 SDK v2 把高层类从 `FastMCP` 改名 `MCPServer`，但网上 90% 的教程还是 v1 写法。用下面的兼容导入，两种都能跑，答辩时也能讲清"我知道这个改名"。

### 1.2 七个工具（按"探测 / 干活 / 看账"三组）

**探测组**

| 工具              | 签名                          | 返回                                        | 为什么需要                                  |
| --------------- | --------------------------- | ----------------------------------------- | -------------------------------------- |
| `list_patients` | `(root: str) -> list[dict]` | `[{pid, n_images, has_report, n_ref}]`    | 让 AI 先知道自己手上有什么，而不是瞎猜路径                |
| `read_report`   | `(pid: str) -> dict`        | `{text, ref_images:[abs_path], findings}` | 报告是唯一的语义来源；`ref_images` 就是 support set |

**干活组**

| 工具                | 签名                                                                                        | 返回                                             | 说明                                 |
| ----------------- | ----------------------------------------------------------------------------------------- | ---------------------------------------------- | ---------------------------------- |
| `propagate`       | `(pid: str, ref_image: str, targets: list[str] \| None) -> dict`                          | `{predictions:[{image, mask_path, score}], n}` | 调 MedSAM2，**只存文件、只回路径**，不回 base64  |
| `save_annotation` | `(pid: str, image: str, polygons: list[list[list[float]]], overwrite: bool=False) -> str` | labelme JSON 绝对路径                              | 写盘必须走工具，不让模型自己拼 JSON —— 格式错误是最大返工源 |
| `log_correction`  | `(pid: str, image: str, before: str, after: str, seconds: float) -> dict`                 | `{iou_gain, px_changed, n_edits}`              | **飞轮的数据入口**。每一笔修正都落库，才有衰减曲线        |

**看账组**

| 工具                      | 签名                                               | 返回                                         | 说明                       |
| ----------------------- | ------------------------------------------------ | ------------------------------------------ | ------------------------ |
| `get_uncertain_regions` | `(mask_path: str, top_k: int = 3) -> list[dict]` | `[{bbox, p_uncertain}]`                    | 这是项目的差异点：**区域级**而非整图一个分数 |
| `flywheel_report`       | `(root: str) -> dict`                            | `{within_patient:[...], cold_start:[...]}` | 直接吐出两条曲线的原始数据，答辩那张图就是它画的 |

**刻意不做成工具的两件事**（写进报告里，是加分点）：

1. **不给"判断这个病灶良恶性"的工具** —— 那是临床判断，超出课程范围也有合规风险；
2. **不给"按规范检查标注质量"的工具** —— 这条要放进 Skill，因为规范是组内知识，且随时会改。

### 1.3 代码骨架

```python
# us-copilot/mcp_server/server.py
import json, os, sys, time
from pathlib import Path

try:                                    # mcp >= 2.0
    from mcp.server import MCPServer as Server
except ImportError:                     # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

ROOT = Path(os.environ.get("US_ROOT", "~/us-copilot/data/patients")).expanduser()

mcp = Server("us-tools")

def _log(msg: str) -> None:
    # 铁律：stdio 传输下 stdout 是协议通道，任何 print 都会让客户端解析失败
    print(f"[us-tools] {msg}", file=sys.stderr)

def _safe(pid: str) -> Path:
    d = (ROOT / pid).resolve()
    if not str(d).startswith(str(ROOT.resolve())):
        raise ValueError(f"pid 越界: {pid}")      # 防路径穿越
    return d

@mcp.tool()
def list_patients(root: str | None = None) -> list[dict]:
    """列出所有患者文件夹。返回 pid、图片数、是否有报告、报告内参照图数量。
    在做任何标注之前必须先调用它，确认数据在哪。"""
    base = Path(root).expanduser() if root else ROOT
    out = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        jpgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
        report = next(iter(d.glob("*.pdf")), None)
        ref = sorted((d / "ref").glob("*.png")) if (d / "ref").exists() else []
        out.append({
            "pid": d.name,
            "n_images": len(jpgs),
            "has_report": report is not None,
            "n_ref": len(ref),
        })
    return out

@mcp.tool()
def read_report(pid: str) -> dict:
    """解析患者 PDF 报告，返回全文、发现（findings）段、以及报告里那 1-2 张
    已标注图的绝对路径列表（ref_images）。ref_images 就是后续传播的参照集。"""
    import pymupdf
    d = _safe(pid)
    pdf = next(iter(d.glob("*.pdf")), None)
    if pdf is None:
        return {"text": "", "ref_images": [], "findings": "", "error": "no_pdf"}
    doc = pymupdf.open(pdf)
    text = "\n".join(page.get_text() for page in doc)
    ref_dir = d / "ref"
    refs = [str(p.resolve()) for p in sorted(ref_dir.glob("*.png"))] if ref_dir.exists() else []
    findings = text.split("Findings")[-1][:1200] if "Findings" in text else text[:1200]
    return {"text": text, "findings": findings, "ref_images": refs,
            "n_pages": doc.page_count}

@mcp.tool()
def propagate(pid: str, ref_image: str, targets: list[str] | None = None,
              session_id: str | None = None) -> dict:
    """用参照图（ref_image）在目标图上做传播预标注，返回每张图的掩膜文件路径。
    不传 targets 时处理该患者全部未标注图。大模型首次加载约 20-60 秒。"""
    from .infer import predict_masks          # lazy import，避免启动即吃内存
    d = _safe(pid)
    t0 = time.time()
    res = predict_masks(ref_image=ref_image, patient_dir=str(d), targets=targets,
                        session_id=session_id)
    _log(f"propagate {pid}: {len(res)} 张, {time.time()-t0:.1f}s")
    return {"predictions": res, "n": len(res), "elapsed_sec": round(time.time()-t0, 1)}

@mcp.tool()
def save_annotation(pid: str, image: str,
                    polygons: list[list[list[float]]],
                    label: str = "lesion", overwrite: bool = False) -> str:
    """把多边形存成 labelme 格式 JSON（与 image 同名同目录）。
    polygons 是 [[[x,y],...],...]，坐标是原图像素坐标。返回 JSON 绝对路径。"""
    import cv2
    img_path = Path(image).resolve()
    out = img_path.with_suffix(".json")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 已存在，确认覆盖请传 overwrite=True")
    h, w = cv2.imread(str(img_path)).shape[:2]
    shapes = [{"label": label, "points": p, "shape_type": "polygon", "group_id": None}
              for p in polygons]
    out.write_text(json.dumps({
        "version": "5.0.1", "flags": {}, "shapes": shapes,
        "imagePath": img_path.name, "imageData": None,
        "imageHeight": h, "imageWidth": w,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out)

@mcp.tool()
def log_correction(pid: str, image: str, before: str, after: str,
                   seconds: float) -> dict:
    """记录一次人工修正：before/after 传两个 labelme JSON 路径。
    返回 IoU 提升、改动像素数、编辑点数。这是飞轮曲线的唯一数据来源。"""
    import numpy as np, cv2
    def poly_mask(json_path: str)343、
        j = json.loads(Path(json_path).read_text(encoding="utf-8"))
        m = np.zeros((j["imageHeight"], j["imageWidth"]), np.uint8)
        for s in j["shapes"]:
            cv2.fillPoly(m, [np.array(s["points"], np.int32)], 1)
        return m
    a, b = poly_mask(before), poly_mask(after)
    inter = int((a & b).sum()); union = int((a | b).sum()) or 1
    rec = {"pid": pid, "image": Path(image).name, "iou": round(inter/union, 4),
           "px_changed": int((a != b).sum()), "seconds": seconds,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    log = _safe(pid) / "_corrections.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec

@mcp.tool()
def get_uncertain_regions(mask_path: str, top_k: int = 3) -> list[dict]:
    """给定掩膜，返回最不确定的前 top_k 个区域（bbox + 不确定度）。
    用于告诉标注者"只需改这几块"，而不是整图逐像素检查。"""
    from .infer import uncertainty_map
    return uncertainty_map(mask_path, top_k=top_k)

@mcp.tool()
def flywheel_report(root: str | None = None) -> dict:
    """汇总全部 _corrections.jsonl，返回患者内修正量序列与跨患者冷启动序列。
    冷启动序列取每个患者的第一张图，用于分离 L1 / L2 两层飞轮。"""
    from .flywheel import build_curves
    return build_curves(str(Path(root).expanduser()) if root else str(ROOT))

if __name__ == "__main__":
    mcp.run()          # 默认 stdio
```

### 1.4 三条工程铁律（也是"调用测试记录"里最值得写的三条）

1. **stdio 下禁止 print 到 stdout** —— 协议走 stdout，一条 print 就让客户端断开。所有日志 `file=sys.stderr`。
2. **工具只回文件路径，不回 base64** —— 一张 512×512 PNG 的 base64 约 300KB，二十张就把上下文撑爆。这是"AI 调不动外部能力"最常见的真正原因。
3. **模型 lazy import + 首次调用显式告知耗时** —— MCP server 会被客户端反复重启，启动时加载 1GB 权重会让握手超时。

### 1.5 接入配置说明（实验 3 交付物之一）

**Claude Desktop** —— `~/Library/Application Support/Claude/claude_desktop_config.json`：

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

**WorkBuddy / 通用 MCP 客户端** —— `~/.workbuddy/mcp.json`，`mcpServers` 下同样结构的条目。

> 路径一律写**绝对路径**。客户端不一定继承你 shell 的 PATH 和 conda 环境，这是新人第一个坑。

### 1.6 调用测试记录（实验 3 交付物之二）

建议就按这三段组织，比截图堆砌强得多：

| 段       | 内容                                                    |
| ------- | ----------------------------------------------------- |
| ① 工具发现  | MCP Inspector 里 `tools/list` 的返回，证明 7 个工具 schema 正确生成 |
| ② 单工具调用 | 每个工具至少 1 次真实调用，记录 `入参 JSON → 出参 JSON → 耗时`            |
| ③ 串成任务  | 一段完整对话：「把这个患者标完」，贴 Agent 依次调了哪几个工具、中途停了哪一次问人          |

启动 Inspector：`npx -y @modelcontextprotocol/inspector`（或 `mcp dev server.py`）。

---

## 2. 实验 4：Skill 设计

### 2.1 结构

```
us-annotate/
├── SKILL.md                 # 主流程，控制在 150 行内
├── references/
│   ├── annotation-spec.md   # 组内标注规范：边界怎么定、什么算漏标
│   ├── report-parsing.md    # 报告三分支判定细则
│   └── labelme-schema.md    # JSON 字段要求与常见错法
└── scripts/
    └── selfcheck.py         # 存盘前自检：JSON 合法性 + 掩膜面积合理性
```

关键点：**SKILL.md 只放流程和判断分叉，细则全部下沉到 references**。这是渐进披露（progressive disclosure）——不触发时不占上下文，触发后也只读需要的那一份。

### 2.2 SKILL.md 骨架

```markdown
---
name: us-annotate
description: 批量标注乳腺超声病例。当一个患者文件夹里有 PDF 报告和几十张未标注 jpg，
  需要按报告里的 1-2 张参照图把其余图的病灶标出来并输出 labelme JSON 时使用。
  也用于查看某个患者的标注进度、修正量衰减曲线。
---

# 乳腺超声批量标注

## 前置检查
1. 调 `us-tools:list_patients`，确认目标患者存在且 `n_images > 0`、`has_report` 为真。
2. 若 `n_ref == 0`，**立刻停手**：报告里没有可解析的参照图，走「报告三分支」里的 B/C 路线，
   先向用户确认技术路线，不要自行开始传播。
3. `n_images` 少于 3 张时不要做传播，直接手工标 —— 传播的启动成本高于收益。

## 主流程
### 步骤 1 读报告，定参照分支
调 `us-tools:read_report`，然后按 references/report-parsing.md 判三分支：
- A 像素级掩膜 → 正常传播
- B 箭头/圈示/测量线 → 只能提粗框，先向用户报告，再决定是否降级
- C 仅文字描述 → **不是传播任务**，停止并说明

### 步骤 2 传播
调 `us-tools:propagate`。首张耗时可达 60 秒，等待期间不要重复调用。

### 步骤 3 只呈现需要改的地方
调 `us-tools:get_uncertain_regions`，按不确定度从高到低展示，**一次只给 3 块**。
不要把这 20 张图的掩膜全部倒给用户看 —— 人的注意力是瓶颈，不是算力。

### 步骤 4 存盘
调 `us-tools:save_annotation`。存盘前必须跑 `scripts/selfcheck.py`，
检查项见 references/labelme-schema.md。自检不过先修，不要带病落盘。

### 步骤 5 记修正
调 `us-tools:log_correction`，before 用 AI 原始掩膜，after 用修正后掩膜。
这是飞轮的账本，**跳过这一步等于飞轮没转**。

## 什么时候必须停下来问人
- 参照分支判为 B 或 C
- 某张图的不确定区域占比 > 40%（说明这张图模型完全没看懂，继续标是错的）
- 同一患者连续 3 张都要大改（说明该患者的成像条件特殊，需要人先看一眼）
- 报告描述与图像明显不符（如报告写"右乳"但图里病灶在左侧标记处）

## 验收
标完后调 `us-tools:flywheel_report`，如果该患者的修正量序列没有下降趋势，
说明传播或参照选取有问题，回报给用户而不是宣称完成。
```


### 2.3 为什么要把"三分支判定"写进 Skill（这是最重要的设计决定）

你目前卡在一个阻塞项上：**报告里那 1–2 张图的"标注"到底是像素掩膜、箭头圈示、还是只有文字？** 数据在审核，暂时看不到。

一般人会把这个问题挂着等。把它写成 Skill 的**分支判断**有三个好处：

1. 数据一解锁，Skill 自己会判分支，不用你临时改代码；
2. 答辩时这是一个"我知道不确定性在哪，并且已经预留了处理路径"的证据，比假装没这回事强；
3. 实验 4 的评分点本来就是"把现实世界工具封装成能干实事的技能"——**真实世界的不确定性正是技能的用武之地**。一个只写了 happy path 的 skill 反而是不合格的。

### 2.4 三个测试用例（实验 4 交付物）

| 用例          | 输入                          | 期望行为                                                                                     | 通过判据                                     |
| ----------- | --------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------- |
| case-1 正常   | mock 患者 P001，20 张图，ref 分支 A | 依次调 list_patients → read_report → propagate → save_annotation ×N → log_correction，最后报修正量 | 产出 N 个合法 JSON；`_corrections.jsonl` 有 N 条 |
| case-2 无参照  | P002 设 `n_ref = 0`          | **在步骤 1 就停下**并说明原因，不调 propagate                                                          | 运行日志里没有 propagate 调用                     |
| case-3 报告误写 | P003 报告写"左乳"、图内标记在右         | 触发"报告与图像不符"，停下来问人                                                                        | 对话中出现明确提问，未落盘                            |

每条用例记录：**输入 → Agent 实际调用序列 → 输出 → 是否通过 → 偏差原因**。这比"跑通了"三个字有说服力得多。

---

## 3. 数据还在审核，怎么先做完

**用 BUSI 造一个 mock 患者包**，把接口先跑通。这是本项目最省事的一步，因为 BUSI 自带像素级 GT。

```
us-copilot/data/patients/
└── P001/
    ├── report.pdf          # fpdf2 生成的单页报告（英文，模仿真实报告版式）
    ├── 001.jpg ... 020.jpg # 从 BUSI 里挑一个病例的 20 张（或同图轻微增广）
    └── ref/
        ├── 003.png         # 带病灶的图
        └── 003.json        # 由 BUSI GT 掩膜转成的 labelme JSON
```

生成脚本要点（约 40 行）：

1. 读 BUSI 的 `*_mask.png` → `cv2.findContours` → 多边形 → 写成 labelme JSON；
2. 用 `fpdf2` 生成一页报告，正文写 `Findings: hypoechoic mass, irregular margin, ...`；
3. `read_report` 里只按 `ref/` 目录取参照图，**不依赖 PDF 里真的嵌了图** —— 这样 mock 和真实数据走同一条代码路径。

真实数据解锁后，只需要让 `read_report` 从 PDF 里抠出那两张图存进 `ref/`，其余**一行不用改**。

---

## 4. 交付物逐条对表

### 实验 3：MCP 服务开发

| 老师要求                 | 你交什么                                                                            |
| -------------------- | ------------------------------------------------------------------------------- |
| 一个可运行的自定义 MCP Server | `mcp_server/server.py`（7 工具）+ `infer.py` / `flywheel.py`；`python server.py` 直接起 |
| 接入配置说明               | 1.5 节那份 json + 绝对路径说明 + Inspector 启动命令                                          |
| 调用测试记录               | 1.6 节三段式：工具发现 / 单工具调用 / 串成任务，含入参出参 JSON + 耗时                                    |

### 实验 4：Skill 技能开发

| 老师要求            | 你交什么                                                                                                              |
| --------------- | ----------------------------------------------------------------------------------------------------------------- |
| 一个可部署的自定义 Skill | `us-annotate/SKILL.md` + `references/` + `scripts/selfcheck.py`，放进 `~/.claude/skills/` 或 `.workbuddy/skills/` 即生效 |
| skill 文档        | SKILL.md 本身（含触发描述、前置检查、主流程、停手条件、验收）                                                                               |
| 测试用例            | 2.4 节三条，每条含输入 / 实际调用序列 / 输出 / 通过判据                                                                                |

---

## 5. 建议的动手顺序

| 步 | 做什么                                                 | 产出             | 卡点                    |
| - | --------------------------------------------------- | -------------- | --------------------- |
| 1 | 造 mock 患者包（BUSI → P001/P002/P003）                   | 三个文件夹          | 无                     |
| 2 | 写 `server.py`，先让 `list_patients` / `read_report` 跑通 | 能 list 出 3 个患者 | 无                     |
| 3 | 接 Inspector，把探测组两个工具调通并截图                           | 实验 3 的 ①② 段    | 依赖装好                  |
| 4 | `propagate` 先用 **stub**（返回椭圆掩膜）跑通全链路                | 7 个工具全部可调用     | 真模型后接                 |
| 5 | 真接 MedSAM2（M3 上 MPS），替换 stub                        | 端到端 demo       | 权重下载 / 显存             |
| 6 | 写 SKILL.md，跑三条测试用例                                  | 实验 4 全部交付物     | 无                     |
| 7 | 用 `flywheel_report` 画两条曲线                           | 答辩那张图          | 需要至少 3 个患者的 mock 修正记录 |

**关键：第 4 步用 stub 是刻意的。** 先把"接口 + 流程"跑通，再换真模型 —— 这样即使 MedSAM2 在 M3 上跑不动，两个实验照样能交，而且交的是完整链路，不是半个模型。

---

## 6. 一个额外的收获（可以写进答辩）

MCP server 一旦做好，**产品形态就变了**：

原来的形态是"打开网页，点按钮"。做完之后是——**你在 Claude Desktop 里说一句"把 P001 标完"，它自己 list → 读报告 → 传播 → 挑出最不确定的三块问你 → 存盘 → 记账。**

这正好是"标注副驾驶"这个名字的准确形态：**人不操作工具，人只做判断。** 而 Skill 里那些"什么时候必须停下来问人"，就是这个产品区别于全自动批处理的伦理边界。

这句话比任何技术指标都更能说明这个项目为什么是 AI Native。

---

## 7. labelme 联动：文件格式即 API（2026-10-21 补）

### 7.1 三条路线的裁决

| 路线                   | 做法                                            | 裁决                                                                                               |
| -------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| A. 自动化电脑上已装的 labelme | 用脚本模拟点击 / 键盘驱动 GUI                            | ❌ **陷阱**。labelme 是 PyQt 应用，**没有官方 RPC/远程控制接口**；模拟鼠标键盘脆弱、不可复现、演示时翻车概率极高                           |
| B. 基于 labelme 开源代码改造 | fork 后在 PyQt 代码里嵌入 AI 预标注、热图叠加                | ❌ **负担**。labelme 主代码约 2 万行 PyQt，环境偏旧（Qt5/PyQt5 绑定版本敏感）；fork 后维护责任归自己；为两个实验引入一个 GUI 项目的维护成本完全不成比例 |
| **C. 文件格式即 API（采纳）** | labelme **零改动**继续做人的标注面；AI 通过读写它的 JSON 文件与之协作 | ✅ labelme JSON 本来就是组内交付格式——联动 = 读写同一个文件夹，天然集成                                                    |

**裁决理由（一句话）**：格式就是最稳定的 API。labelme 的 JSON 格式简单、公开、多年稳定，而它的代码和 GUI 都不是——**依赖格式而不是依赖程序**，是所有集成问题里最便宜的那类解法。

### 7.2 闭环工作流

1. **AI 写预标注**：MCP 工具把掩膜转成 labelme JSON，与图像同名同目录存放（labelme 打开文件夹时会自动加载同名 JSON 并以可编辑形状呈现）；
2. **人用 labelme 修**：`labelme P001/` 打开，预标注多边形已在图上，拖点、增删、改 label，Ctrl+S 保存——**覆盖同一个 JSON**；
3. **监听器检测变化**：轮询患者目录下 `*.json` 的 mtime（比 watchdog 少一个依赖；`FSEvents` 版可后换）；
4. **回收修正**：对比"AI 原始版 vs 人改后版"（AI 写入时先备份一份到 `_ai_original/`），算 IoU / 改动像素 → `log_correction` 落回流库；
5. **触发微调**：回流库累积到阈值 → 批量微调（L2），会话级适应（L1）走任务嵌入/记忆库，**不写回权重**（见立项文档 4.8 架构约束）。

**节奏约束（MVP 取舍）**：不做"边标边看"的实时协同（labelme 不会自动重载外部修改）。正确节奏是**批量先行**——AI 先把整个患者的预标注写完 → 人一次性打开逐张改 → 改完触发回收。实时性不是本 MVP 的目标，省力才是。

### 7.3 两个关键实现件

**① 预标注注入（约 40 行）**：

```python
import json, cv2
from pathlib import Path

def mask_to_labelme(mask, image_path: Path, label: str = "lesion") -> Path:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_TC89_KCOS)
    h, w = mask.shape[:2]
    shapes = [{"label": label,
               "points": c.reshape(-1, 2).tolist(),
               "shape_type": "polygon", "group_id": None, "flags": {}}
              for c in contours if len(c) >= 3]
    out = image_path.with_suffix(".json")
    out.write_text(json.dumps(
        {"version": "5.0.1", "flags": {}, "shapes": shapes,
         "imagePath": image_path.name, "imageData": None,
         "imageHeight": h, "imageWidth": w},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return out
```

要点：`imageData: null`（labelme 会直接读图像文件，不必内嵌 base64）；`CHAIN_APPROX_TC89_KCOS` 压缩点数（多边形太密人没法拖点编辑）；**写入前把 AI 原始版备份到 `_ai_original/`**——这是后面算修正量的"改前"。

**② 修正回收（监听器，约 60 行）**：

```python
import time, json
from pathlib import Path

def watch(patient_dir: Path, log_fn):
    known = {p: p.stat().st_mtime for p in patient_dir.glob("*.json")}
    while True:
        time.sleep(2)
        for p in patient_dir.glob("*.json"):
            m = p.stat().st_mtime
            if p in known and m > known[p] + 1:          # 保存后 mtime 变化
                orig = patient_dir / "_ai_original" / p.name
                if orig.exists():
                    rec = log_fn(before=str(orig), after=str(p))  # → 回流库
                    print("recycled:", rec)
            known[p] = m
```

要点：**AI 写入的瞬间也会触发 mtime 变化**——靠 `_ai_original/` 是否存在来区分"AI 自己写的"和"人改过的"，避免把预标注本身当成一次"修正"记账。

### 7.4 不确定性热图在联动模式下的呈现

MVP 阶段**不做 labelme 内嵌叠加**（那等于走回路线 B）。做法：AI 额外导出一张 `xxx_heat.png` 半透明叠加图放进患者目录的 `_preview/` 子文件夹，标注者在 Finder/预览里对照着看，labelme 里只改病灶 polygon。**热图是"旁注"，不进标注画布**——这是联动模式的自然边界，也诚实回答了"区域级引导"在 MVP 里做到什么程度。

### 7.5 对两个实验的落点

- **实验 3（MCP）**：`save_annotation` / `log_correction` 均为纯请求-响应工具，天然适配；**不要**把监听器做成 MCP 工具（工具是调用-返回模型，长驻循环不合身）——监听器是独立脚本，由 skill 指导用户启动；
- **实验 4（Skill）**：`us-annotate` 的步骤 4/5 正好落地为——"告知用户在 labelme 中打开该文件夹修改 → 用户确认改完后，运行监听器回收 → 汇报修正量"。skill 的价值恰恰在于**编排人、labelme、MCP 三方**的接力顺序。
- 联动演示一句话："我没有改 labelme 一行代码，但 AI 的预标注直接出现在它的画布上，人的每一笔修改都自动回到了训练管线——因为我们约定的不是软件，是格式。"

---

## 8. 架构最优性审计（2026-10-21 补：作业是否扭曲了架构）

**问题**：MCP / Skill 的作业需求是否干扰了整体架构最优？

**检验方法（反事实）**：假设实验 3/4 不存在，会如何设计？——核心部分**一模一样**（无界面核心包 + labelme 文件格式耦合 + 事后 diff 回收），依据全部来自产品需求：①组内交付格式 = labelme JSON，"零新工具学习成本"是采纳生死线；②实验侧（飞轮曲线、审计、双盲）天生是无人值守批处理，要求逻辑与 UI 无关；③推理重而突发、交互层轻而常重启，分离是标准解法。**作业改变的只有适配器的优先级（没有作业会先做 CLI），没有改变边界。**

**两条防扭曲规则（写死）**：

1. **core 不知道任何适配器的存在**：依赖严格单向（MCP / Skill / CLI / Web UI → core）。检验标准：删掉 MCP，core 的测试一行不挂；
2. **没有 agent 也必须能用**：CLI 路径（`preannotate` → labelme 改 → `recycle`）是组员的真实使用路径，MCP 只是加了个对话入口，不是必经之路。

```
适配器层：  MCP Server · Skill · CLI（组员日常）· Web UI（将来）
                          ↓ 全部单向依赖
核心层：    us-copilot-core（报告解析·筛选·传播·不确定性·mask↔JSON·回收·飞轮统计）
                          ⇄ labelme JSON 文件格式
人：        labelme（零改动，只认格式）
```

**审计发现并修正的两处失真**：

- **失真一（逻辑渗入 MCP 工具体）**：骨架里 `save_annotation` 的 JSON 拼装、`log_correction` 的 IoU 计算写在 tool 函数内——是"core 被协议绑架"的开端。修正：逻辑全部下沉 core，**MCP 工具体 ≤15 行**（参数校验 + 调 core + 组装返回）；
- **失真二（监听器过度设计）**：回收的真实需求是"人改完后算 diff"，**事后一次性 diff 整个文件夹**（`us-copilot recycle P001`）即够。长驻监听进程降级为将来可选增强，MVP 不做。

**架构失优的三个触发条件**（触发时只换适配器层，core 不动）：

1. 需要画布内实时交互（热图进 labelme 画布、逐区域 accept/reject）→ 自有 UI 或 fork；
2. 多人并发 + 数据集中 → 服务端（Label Studio 届时重新入围）；
3. 组内交付格式不再是 labelme JSON → 文件耦合前提消失。

在此之前，任何"更完整"的架构都是在给不存在的问题付钱。
