# AGENTS.md — 多 Agent 协作交接单

> 本文件是 Cursor / WorkBuddy（国内版+海外版）多个 agent 协作的**唯一地面真相**。
> 铁律：**任何需要另一个 agent 知道的结论，必须写进本文件，不能只留在聊天框里。**
> 每个 agent 开工前先读本文件，收工后更新本文件（改状态、补约定、记阻塞）。
> 注意：代码主仓库在 `/Users/zxy/us-copilot/`（本文件最初写于工作区目录，2026-10-27 起以主仓库为准）。

---

## 0. 项目一句话

US-Copilot（超声标注副驾驶）：以患者报告 caliper 框为 box prompt，MedSAM2 单帧分割出预标注掩膜 → 转 labelme JSON → 人工在 labelme 修正 → 修正 diff 回收记账 → 飞轮统计（修正量观测）。
架构：`us_copilot_core/`（纯 core 包）← 单向依赖 ← 适配器（`mcp_server/server.py` 8 工具 / `skill/us-annotate/` / `us_copilot_core/cli.py`）。
完整依据见 `/Users/zxy/WorkBuddy/2026-10-06-13-05-18/超声标注副驾驶_立项文档.md`（v1.9）。

---

## 1. 当前状态（谁在干什么）

> 状态标记：`[todo]` 未开始 · `[doing]` 进行中 · `[done]` 已完成 · `[blocked]` 被阻塞

| 任务 | 状态 | 备注 |
|---|---|---|
| MedSAM2 单帧 box prompt 推理 | `[done]` | `us_copilot_core/medsam2_backend.py` 已落盘并实测：掩膜贴肿物、MPS 0.1s/帧；跨帧传播已否决（导出关键帧间隔大，跟飞） |
| CLI 五命令 + 62 份预标注 JSON | `[done]` | stub 后端全链路 + selfcheck PASS（但 selfcheck 有越界漏检缺陷，见 §4 P0-4） |
| MCP 8 工具协议层 | `[done]` | 内存客户端实测 8 工具可发现可调用 |
| 标注规范（师兄确认） | `[done]` | **2026-10-26/27 全部定案**，见 §3 |
| P0 修复批次（见 §4） | `[todo]` | **建议 Cursor 承接**：主链闭合 / 自检修复 / 回收幂等 / README 隐私指引 |
| 多 box 多病灶支持 | `[todo]` | 规范已定（每病灶独立 polygon），MedSAM2 用不同 obj_id，参数扩展 |
| Skill 细则更新（规范落地） | `[todo]` | label 分类映射 mass/cystic/mixed、相连画两个、淋巴结跳过、彩色图跳过、边界向可疑外缘扩 |
| 不确定性热图（真模型版） | `[todo]` | 当前 infer.py:72-89 是硬编码 stub |
| 修正回流微调（模型更新） | `[todo]` | 远期；当前飞轮仅统计观测 |

---

## 2. 铁律（跨 agent 必须遵守）

### 2.1 隐私红线（最高优先级）
- `data/patients/P001/` 是**同仁医院真实患者数据**（PDF 内部仍含患者信息，文件名已脱敏）。
- **绝对禁止**：把 `data/` 下任何患者数据 `git add`/push/上传/截图/写进课程作业。
- `.gitignore` 已建好（2026-10-27），提交前仍必须 `git status` 肉眼确认无数据文件混入。
- 课程截图一律用合成患者 P002/P003。

### 2.2 数据格式约定（2026-10-27 规范定案后的最终版）
- 支持集 = 报告文字 + caliper 粗框 → box prompt → MedSAM2 单帧分割（路线 (b')）。
- **一帧多病灶 = 多个 shape，每病灶独立 polygon**；**相连病灶也画两个**（人工切分）。
- **label 分类命名**：低回声肿物/主肿物→`mass`，囊性结节→`cystic`，混合肿物→`mixed`。
- **淋巴结不标**（腋下/锁骨上窝帧直接跳过）；**彩色多普勒图不标**（灰阶为准）。
- **边界约定 = 按可疑外缘画**（含浸润区）；注意 MedSAM2 预标注贴可见边缘、系统性偏小，人工修正方向是**向外扩**。
- box 坐标：`add_new_points_or_box` 用默认 `normalize_coords=True` + **原始像素坐标**（传 False 会坐标×image_size 出界 → 空掩膜）。

### 2.3 工程三铁律
1. core 不知道适配器：业务逻辑只写 `us_copilot_core/`，MCP 工具体 ≤15 行；
2. MCP stdio 下 print 必须走 stderr（stdout 是协议通道）；
3. 工具只回文件路径，不回 base64/大对象。

### 2.4 已知的坑（新 agent 必读，别再踩）
- **沙箱/代理环境**：pip 装 sdist 包（antlr4/iopath）会因 mkdir 被拦而失败 → curl 下 tar.gz 手动解压拷 site-packages；git clone 走代理自签证书会失败 → curl -skL 下 zip。
- `mkdir(exist_ok=True)` 在沙箱可能被拦成 PermissionError → 先 `if not dir.exists()`。
- sam2 的 `_C.so` 在 macOS 不可用（警告可忽略，只影响 fill_holes 后处理）。
- MCP SDK v2 的导入是 `from mcp.server import MCPServer`（v1 的 FastMCP 已改名）。

---

## 3. 师兄确认的标注规范（2026-10-26/27，v1.9 定案，数据可批量开工）

1. 一图多病灶存在，**每个病灶都要框出轮廓**（独立 polygon）；
2. **label 分类命名**（按病灶类型）；
3. **相连病灶算两个**（浸润连成一片也画两个，连片区人为切分）；
4. **淋巴结不标**；
5. **边界按可疑边缘画**（含可疑外缘/浸润区）——5 帧双盲 IoU 实验可启动（>0.85 免文档 / <0.75 必写细则）；
6. **彩色图不标**。
- 事务性遗留：数据总量/时间节点未问；组内既有标注的 label 词汇表是否需对齐待确认。

---

## 4. 2026-10-26 审核发现的 P0（搬 Cursor 后的第一批任务，按此优先级）

> 完整审核报告（模块清单/完成度/全部 P1-P3）在 2026-10-26 会话记录中；此处只列必修项。

1. **P0-1 主链断裂**：`mcp_server/server.py:47-76` preannotate 只返回掩膜路径，mask→polygon→labelme JSON 的转换只在 `cli.py:61-67`。修法：把"推理→mask_to_labelme→写入前校验→原子保存+AI 基线"下沉为 core 编排函数，CLI/MCP 共用；缺省 image 只处理参照帧。
2. **P0-4 自检失效**：`skill/us-annotate/scripts/selfcheck.py:21-30` 用 `max(w,1e9)`，越界坐标零错误。修法：改 `< imageWidth/imageHeight` 严格判断 + 表驱动反例测试。
3. **P0-5 回收非幂等 + 冷启动取错首笔**：`recycle.py:53-58` 重复记账（实测 [1,1]）；`flywheel.py:21-24` cold_start 未按 ts 排序取最早（乱序实测错取 30 而非 10）。修法：回收加已回收标记/内容游标；flywheel 排序后取首笔。
4. **P0-7 隐私指引**：README:78-84 让对 `read_report(P001)` 截图，会打印真实患者信息。修法：截图指引改合成患者；read_report 默认摘要化。
5. 顺带修（低成本高价值）：后端名白名单（infer.py:39 未知名静默用 stub）；`cv2.imwrite` 返回值检查；P002 无参照在 MCP 侧也会 IndexError（`server.py:64-66`），与 CLI 行为对齐。

---

## 5. 文档索引（Cursor/其他 agent 按需读）

| 文档 | 内容 | 何时读 |
|---|---|---|
| `docs/超声标注副驾驶_立项文档.md` | v1.9 全量：定位、竞品查重、MedSAM2 收益分解、标注规范定案（2.0b §6）、B 轨实测（4.9）、排期与验收 | **开工前通读**——所有设计决策的依据 |
| `docs/实验3-4_结合US-Copilot设计方案.md` | 实验 3 MCP / 实验 4 Skill 如何落到本项目 + labelme 联动方案 + 架构最优性审计 | 改 MCP/Skill 时读 |
| `docs/实验1_主流模型分析对比报告.md` | MedSAM/MedSAM2/SAM 系模型对比（选型依据） | 涉及模型选型疑问时读 |
| `docs/US-Copilot_创新点审计_Astra评审用.md` | 创新点自查（防止与已有工作重复的论证） | 写报告/答辩材料时读 |
| `README.md` | 环境、CLI 命令、MCP/Skill 交付步骤、B 轨实测结论 | 跑命令前读 |

---

## 6. 更新日志（追加式）

- 2026-10-26：初始化本协作骨架（工作区目录）。
- 2026-10-27（下午）：规范全部定案（§3）；审核 P0 清单落盘（§4）；`.gitignore` + 完整 `requirements.txt` 建好（us-copilot 主仓库）；本文件改为以主仓库 `/Users/zxy/us-copilot/` 为代码地面真相。
- 2026-10-27（晚）：四份核心文档脱敏扫描通过后入仓 `docs/`（立项 v1.9、实验3-4 设计、实验1 对比报告、创新点审计）；新增本 §5 文档索引。**注意：审核 P0 清单中的 P0-7（README 截图指引含真实数据风险）尚未修复，docs/ 与 README 中"Inspector 截图留档"的指引在修复前一律用合成患者 P002/P003 执行。**
