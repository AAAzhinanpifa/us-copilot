# US-Copilot 超声标注副驾驶

> AI 预标注 → labelme 人工修正 → 修正回流 → 越用越准。
> 架构：core（心脏）+ MCP / Skill / CLI（适配器）+ labelme（人的标注面，零改动）。

## 目录结构

```
us-copilot/
├── us_copilot_core/        # 核心包（不知道任何适配器的存在）
│   ├── patients.py         #   患者探测
│   ├── report.py           #   PDF 报告解析
│   ├── infer.py            #   预标注（stub ↔ medsam2 可切换）
│   ├── labelme_io.py       #   mask↔JSON、存盘（含 _ai_original 基线备份）
│   ├── recycle.py          #   修正回收（diff 记账）
│   ├── flywheel.py         #   飞轮统计（L1 衰减 / L2 冷启动）
│   └── cli.py              #   CLI（组员无 agent 路径）
├── mcp_server/server.py    # 实验3：us-tools MCP Server（8 个工具）
├── skill/us-annotate/      # 实验4：标注 Skill（手册 + 细则 + 自检脚本）
├── scripts/                # 脱敏、测试患者生成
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
# 真实患者 → 脱敏副本 P001（文件名去掉姓名；PDF 内部仍含信息，仅限本机）
$PY scripts/deidentify.py "<源患者目录>" data/patients/P001
# 参照帧（带 caliper 的那张）复制进 ref/
cp "<源>/20220620092716470(患者姓名).jpg" data/patients/P001/ref/ref_01.jpg
# 合成测试患者 P002（无参照）/ P003（报告与参照不符）
$PY scripts/make_test_patients.py
```

## CLI 验证（A 轨冒烟测试）

```bash
cd /Users/zxy/us-copilot
$PY -m us_copilot_core.cli patients        # 预期：P001(64图,有报告,n_ref=1) P002 P003
$PY -m us_copilot_core.cli report P001     # 预期：报告全文 + findings + ref_images
$PY -m us_copilot_core.cli preannotate P001  # 预期：64 张推理，64 个 labelme JSON（stub 椭圆）
$PY -m us_copilot_core.cli recycle P001    # 预期：0 条（人还没改）
$PY -m us_copilot_core.cli flywheel        # 预期：空曲线
```

人工修正后（labelme 打开 `data/patients/P001` 改几个 JSON 保存）：
```bash
$PY -m us_copilot_core.cli recycle P001    # 预期：N 条修正入账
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

**调用测试（三段式，截图留档）**：
```bash
npx -y @modelcontextprotocol/inspector   # 浏览器打开 Inspector
# ① tools/list：应列出 8 个工具
# ② 逐工具调用：list_patients → read_report(P001) → preannotate(P001, box=[290,160,800,500])
# ③ 串任务：在 Claude 里说"帮我把 P002 标完"，看它是否在前置检查就停下（n_ref=0）
```

## 实验 4 交付：Skill

```bash
# 安装到 WorkBuddy（用户级）
cp -r skill/us-annotate ~/.workbuddy/skills/
# 或 Claude Code
cp -r skill/us-annotate ~/.claude/skills/
```

**三个测试用例**：
| 用例 | 输入 | 期望 | 判据 |
|---|---|---|---|
| case-1 正常 | P001 | list→report→preannotate→save→汇报 | 产出合法 JSON |
| case-2 无参照 | P002 | **前置检查即停**，不调 preannotate | 日志无 preannotate |
| case-3 报告不符 | P003 | 步骤1发现"报告说外上、参照在左下"，停下来问 | 对话出现提问 |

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
    --box 290,160,800,500 --image data/patients/P001/ref/ref_01.jpg
```

**实测结论（Apple Silicon / MPS）**：
- **单帧 box prompt：✅ 可用**。参照帧 caliper 框 → MedSAM2 分割，掩膜精准贴住
  低回声肿物（含分叶轮廓），人只需微调。首跑 4.1s（含加载），纯推理 0.1s/帧。
- **跨帧视频传播：❌ 不可行**。62 张是间隔数秒的导出关键帧（非连续视频），
  传播会把掩膜跟飞到肌肉层等相似结构；部分帧无病灶、部分帧是彩色多普勒。
  → 架构定案：每张可标注图各自给框做单帧分割；无框无提示的帧留给人工或
  未来加"筛选 + 自动定位"能力。
- MCP 工具已由 `propagate` 改名 `preannotate`（单帧语义），box 为必填提示。

## 三条铁律（改代码前重读）

1. **core 不知道适配器**：业务逻辑只写进 `us_copilot_core/`，MCP 工具体 ≤15 行；
2. **stdout 是协议通道**：MCP server 里所有 print 必须走 stderr；
3. **工具只回文件路径**，不回 base64 / 大对象。
