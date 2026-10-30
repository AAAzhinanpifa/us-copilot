# AGENTS.md — 多 Agent 协作交接单

> 本文件是 Cursor / WorkBuddy（国内版+海外版）多个 agent 协作的**唯一地面真相**。
> 铁律：**任何需要另一个 agent 知道的结论，必须写进本文件，不能只留在聊天框里。**
> 每个 agent 开工前先读本文件，收工后更新本文件（改状态、补约定、记阻塞）。
> 注意：代码主仓库在 `/Users/zxy/us-copilot/`（本文件最初写于工作区目录，2026-10-27 起以主仓库为准）。

---

## 0. 项目一句话

US-Copilot（超声标注副驾驶）：以患者报告 caliper 框为 box prompt，MedSAM2 单帧分割出预标注掩膜 → 转 labelme JSON → 人工在 labelme 修正 → 修正 diff 回收记账 → 飞轮统计（修正量观测）。
架构：`us_copilot_core/`（纯 core 包）← 单向依赖 ← 适配器（`mcp_server/server.py` 10 工具 / `skill/us-annotate/` / `us_copilot_core/cli.py`）。
完整依据见 `/Users/zxy/WorkBuddy/2026-10-06-13-05-18/超声标注副驾驶_立项文档.md`（v1.9）。

---

## 1. 当前状态（谁在干什么）

> 状态标记：`[todo]` 未开始 · `[doing]` 进行中 · `[done]` 已完成 · `[blocked]` 被阻塞

| 任务 | 状态 | 备注 |
|---|---|---|
| MedSAM2 单帧 box prompt 推理 | `[done]` | `us_copilot_core/medsam2_backend.py` 已落盘并实测：掩膜贴肿物、MPS 0.1s/帧；跨帧传播已否决（导出关键帧间隔大，跟飞） |
| CLI 五命令 + 62 份预标注 JSON | `[done]` | stub 后端全链路；2026-10-28 用修复后的严格 selfcheck 复检 64 份 JSON 全 PASS |
| MCP 工具协议层 | `[done]` | 内存客户端实测可发现可调用；2026-10-30 起 10 工具（新增 `rank_frames`、`qc_check`） |
| 标注规范（师兄确认） | `[done]` | **2026-10-26/27 全部定案**，见 §3 |
| P0 修复批次（见 §4） | `[done]` | 2026-10-28 Cursor 完成，`tests/test_p0.py` 22 项全过；遗留见 §4 末尾 |
| 多 box 多病灶支持 | `[done]` | 2026-10-30 Cursor 完成（模块 1），见 §4.1；`tests/` 共 74 项（+1 项真模型冒烟需 `US_TEST_MEDSAM2=1`） |
| 账本带符号边界位移 | `[done]` | 2026-10-30 Cursor 完成，见 §4.2；用于验证"MedSAM2 系统性偏小"与后续边界校准实验的前提 |
| 路线B：病灶模板检索（无提示帧排序辅助） | `[done]` | WorkBuddy 做 `retrieval.py`；Cursor 2026-10-30 接入主链并更正结论，见 §4.5。**P001/P005 有区分度，P006 没有；原\"多病灶=每病灶一模板\"结论不成立（0.99 是自匹配）** |
| caliper 十字自动检测（自动读框） | `[done]` | 2026-10-30 WorkBuddy 完成：`us_copilot_core/caliper.py`，P001 实测 3/3 命中 0 假阳性；`tests/test_caliper.py` 6 项。遗留缺口'框的来源'就此解决大半：caliper 帧自动读框，无标帧人工给框（定位=自动提取+人确认，漏检失败安全） |
| 规则质控 `qc.py`（模块 4） | `[done]` | 2026-10-30 Cursor，见 §4.6；彩色帧启发式**未经真值验证**，只当候选提示 |
| 真实数据扩充 P004–P007 | `[done]` | 2026-10-30 Cursor：桌面 `dataset_tongren/` 另 4 位患者脱敏入库 `data/patients/P004~P007`（37/23/21/23 张），PDF 参照图已提取到各自 `ref/`；见 §4.4 |
| caliper 检测泛化 | `[doing]` | WorkBuddy 350cf31 已改为保守（P005/P006 检出 3~4 个、P004/P007 检出 0，漏检交人给框）；**仍无人工真值**，是否准确未知，见 §4.4/§4.5 |
| Skill 细则更新（规范落地） | `[done]` | 2026-10-30 Cursor 完成（模块 2），见 §4.3；文档层已落地，**agent 对话层的 5 个用例（README）尚未实测** |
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

**2026-10-28 修复落地（Cursor）——以上 5 项全部 `[done]`**：
- P0-1：新增 `us_copilot_core/annotate.py::preannotate()`（推理→mask_to_labelme→写前校验→原子保存+AI 基线），CLI/MCP 共用；缺省只处理参照帧；已有 JSON 默认不覆盖；image 必须在患者目录内。
- P0-4：`labelme_io.validate_labelme()` 与 `selfcheck.check_doc()` 同规则（`0<=x<W`、`0<=y<H`、NaN/非数值/畸形点/空 label 均报错）；`save_annotation` 写前必校验，不合法不落盘。
- P0-5：`recycle` 用内容游标 `_recycled.json`（基线+当前 shapes 的 sha256）保证幂等；`log_correction` 同步推进游标；**改为扫描所有 `_ai_original/`（含 `ref/`）——此前参照帧的修正永远回收不到**；flywheel 按 ts 排序后取冷启动首笔。
- P0-7：`read_report` 默认摘要（无 `text`，只给 `text_chars`），`full_text=True` 才回全文；README 截图指引改 P002/P003。实测 P001 摘要不含姓名/住院号/年龄/性别。
- 顺带修：`US_BACKEND` 白名单；`imwrite` 失败抛 IOError；MCP 无参照报"无参照图"。**新坑**：MCP SDK v2 会把非 `ToolError` 异常的原因藏成 "Error executing tool X"，`server.py` 用 `@tool` 装饰器把 core 的 ValueError/FileExistsError/FileNotFoundError 转成 ToolError，新工具一律用 `@tool` 注册。

**遗留（未动真实数据，需人工决定）**：
- P001 现有 `_corrections.jsonl` 可能含修复前重复记账的记录；且 P001 没有游标文件，修复后首次 `recycle P001` 会把已记过的修正再记一次。建议首次回收前人工核对/清理该文件（或先删掉旧账重记）。
- `--overwrite` / `overwrite=True` 会刷新 AI 基线，覆盖前必须先 recycle，否则未回收的人工修正丢失。
- ~~预标注 label 缺省仍为 `lesion`~~ → 2026-10-30 已改为必须显式给 label 且只接受 `mass/cystic/mixed`（见 §4.1）。**遗留**：P001 上已有的 62 份旧预标注 JSON 是 stub 产物，label 仍为 `lesion`，不符合词表；它们不是真标注，正式标注前应删除重做（删除前先 recycle，避免丢人工修正），不要当成有效数据交付。

### 4.1 模块 1：多病灶预标注（2026-10-30，Cursor）

- 入口：`annotate.preannotate(patient_dir, lesions=[{"label","box"},...], image=None, overwrite=False)`；一个元素一个病灶，各出一个独立 polygon（取该病灶掩膜的最大外轮廓，碎块丢弃并计数）；相连病灶也各画各的。
- **设计决定（与旧约定不同，勿改回）**：每个病灶**单独推理**（`medsam2_backend.predict_masks`，各自 `init_state`），**不共用 `obj_id`**。理由：多目标共用一个状态时 SAM2 有互斥后处理（`non_overlap`），会把相连病灶互相切掉，而规范要求相连的两个都完整。实测单框结果与旧实现逐像素一致。
- label 词表常量 `labelme_io.LABELS = ("mass","cystic","mixed")`，**无缺省值**；与组内既有标注词表是否一致仍待师兄确认（冲突时只改这一处）。`selfcheck.py` 只查 label 非空、不查词表（Skill 独立安装，不依赖 core）。
- box 必须是原图像素坐标且落在 `[0,W]×[0,H]` 内，越界/零面积/x1>x2 直接 `ValueError`（此前越界静默出空掩膜）。
- 返回 `status`：`saved` 全部出轮廓；`partial` 部分没出（`empty_lesions` 给下标，已写其余的，需人补画）；`empty_mask` 全部没出、不写 JSON。
- 接口变更（调用方需同步）：CLI 新增可重复 `--lesion 标签:x1,y1,x2,y2`，单病灶简写 `--label X --box ...`；MCP `preannotate(pid, lesions, image, overwrite)`；MCP `save_annotation(pid, image, polygons, labels, overwrite)`（`labels` 与 `polygons` 一一对应、必填、过词表）；core `save_annotation` 新增 `labels` / `allowed_labels`。旧的 `infer.predict_masks` 仍在但主链不再用。
- 已知局限：掩膜可以比框略微外溢（实测约 4 像素），与"向可疑外缘扩"同向，不处理；`recycle` 的 `px_changed` 对"只改 label 不改形状"为 0，但该帧仍会记一笔修正（有测试）。

### 4.2 账本 v2：带符号的边界位移（2026-10-30，Cursor）

- **做什么**：`_corrections.jsonl` 新记录带 `"v": 2`，除原有 `px_changed/iou/area_ratio/seconds/ts` 外增加 `lesions[]`（逐病灶）与 `displacement_px/displacement_rel/n_matched/n_added/n_deleted/n_skipped_shapes`。新模块 `us_copilot_core/boundary.py`（纯函数）。
- **定义**：`displacement_px = (人面积 − AI 面积) / ((人周长 + AI 周长)/2)`，**正 = 人向外扩，负 = 向内缩**；对圆的均匀外扩严格等于外扩距离，无像素采样偏差。`displacement_rel` = 除以 AI 等效半径，无量纲，跨分辨率/病灶大小可比。
- **配对**：AI 多边形与人改后的多边形按 IoU 从高到低贪心一对一配对，`MIN_MATCH_IOU=0.2`；低于它算"删旧+画新"（`deleted`/`added`），**不算修正**，不进偏差统计。label 被人改了会保留 `label_before/label_after`，统计按 `label_after`。顶层 `displacement_*` 是 matched 病灶的简单平均。
- **汇总**：`flywheel.build_curves` 新增 `boundary_bias.by_label`（n、均值/中位数/标准差、`frac_expanded`、`enough`）。`enough` 需该 label ≥10 个可比病灶（`MIN_LESIONS_FOR_BIAS`，经验值而非统计检验）。`frac_expanded` 接近 0.5 = 没有系统性方向，**此时不该做边界校准**。
- **兼容**：没有 `v` 的旧记录不参与统计，只计入 `n_records_without_displacement`（P001 现有 1 条属此类）。旧账不会自动补字段；基线与当前 JSON 都在磁盘上，需要时可另写脚本重算，但 `_recycled.json` 游标会阻止 `recycle` 重记，补算必须走脚本、不要清游标。
- **顺带修**：`labelme_io.shape_polygon` 统一处理矩形（2 点）/圆；此前 `poly_mask` 把人用 labelme 矩形工具画的框当成一条线，`px_changed`/`iou` 会记错。线/点等非面状 shape 跳过并计数。
- **局限**：位移单位是像素，受分辨率/探头深度影响，跨帧用 `displacement_rel` 更稳；一两帧估不出稳定偏差；人的修正可能被 AI 原稿锚定，位移里含这部分偏差，**不能当作真实边界的度量**；这只是测量，不保证"按均值外扩"一定能降低后续修正量，要靠离线实验验证后才能接进预标注。

### 4.3 Skill 细则落地（2026-10-30，Cursor）

- **做什么**：重写 `skill/us-annotate/SKILL.md`，新增 `references/annotation-spec.md`（label 对照、筛选三问、框的来源、边界约定、话术模板、未定事项），`report-parsing.md` 去掉"传播"叙述。
- **三条行为约束**：① agent 看不到图（工具只回路径），彩色/淋巴结/哪些病灶可见由**用户回答**，不得猜；② 框由用户给或确认，**不得自己估框**；③ 没框的帧不自动标。
- **如实披露占位**：`get_uncertain_regions` 目前是占位（`infer.uncertainty_regions` 写死数），Skill 明说"不是模型置信度"，旧的"不确定区域占比 > 40% 就停"规则标为暂时不可用。真实现接入后必须同步改 Skill（`test_skill_docs` 会因 stub 状态与 Skill 说法不一致而变红提醒）。
- **修了一个文档逻辑漏洞**：旧"分支 A = ref 目录下存在同名 .json"不可靠——`preannotate` 对参照帧也会写 `ref/*.json`，且 `read_report` 不返回该信息。改为：默认按分支 B（仅 caliper 框），A 必须用户明说。
- **守卫**：`tests/test_skill_docs.py`（16 项）：Skill 引用的 `us-tools:*` 必须在 MCP 真实存在、`preannotate/save_annotation/read_report` 参数名与文档一致、label 等于词表、占位声明与代码一致、相对链接有效；4 种文档漂移的变异检查均能触发失败。
- **未验证**：README 的 5 个 agent 对话用例（含新增 case-4 不该标的帧、case-5 没有框）依赖真实 agent 运行，**尚未实测**；文档测试只能保证 Skill 与代码不脱节，不能保证 agent 一定照做。
- **遗留缺口**：框的来源。目前框只能由用户在对话里口述/确认；没有"从 labelme 矩形或报告 caliper 读框"的功能（未做，需先问用户要不要做）。

### 4.4 真实数据扩充与 caliper 泛化问题（2026-10-30，Cursor）

- **入库**：P004~P007 ← 桌面 5 组中除 P001 外的 4 组（按目录名顺序）。「编号↔源文件夹」对照只存 `data/source_map.txt`（gitignored），**源目录名含真实姓名+病历号，禁止写进任何入仓文件**。
- **`scripts/deidentify.py` 改为递归扫描**：有的患者把图放 `data/` 子目录，且与顶层是字节级相同的副本（P005 有 2 张、P006 有 1 张）。规则：同名同内容→去重跳过；同名不同内容→报错（不静默覆盖）；报错不带源目录名。
- **参照图在 PDF 里，此前无人提取**：新增 `report.extract_ref_images()` + CLI `extract-refs <pid>`，把 PDF 嵌入图按「短边≥400 且宽高比 1.2~1.5」原样导出到 `ref/ref_NN.jpg`（不重编码）。每份 PDF 都有 logo(~100×55) + 1~3 张约 4:3 的超声帧 + 一张 640×640 方图（方图被剔除，**但这是按尺寸猜的，没看内容，需人确认**）。`ref/` 已有图则拒绝（保护 P001 手工放的）。P001 的 `ref_01` 是手工 `cp` 的。
- **caliper 检测器没有泛化**（`caliper.py` 只在 P001 上标定）。在新数据的参照图上：P004 仅 1 个点→框面积 0（会被 `preannotate` 拒绝）；P005 检出 11 个、P007 检出 14/22 个，其中 P007 有 7 个 y=12~14 是画面顶部文字栏的假阳性；仅 P006 看起来合理。**无真值，不能判断对错。** 另外 `crosses_to_boxes` 把"全部十字的包围盒"当一个框，对多次测量/多病灶不成立（P001 的 3 个十字是否同属一个病灶也只是假设）。
- **核对方式**：`python scripts/caliper_overlay.py` 把检测点画到 `data/_qc/*.png`（含真实影像，仅本机看，禁止截图外传）。**我（agent）没有打开过任何真实影像**，需要人给每张图的真值框后才能标定。
- **本地 git 里发现真实标识符**：`docs/超声标注副驾驶_立项文档.md`（2 处）与 `README.md`（1 处）含 P001 患者的真实姓名/病历号，已进入提交历史（无 remote，尚未外泄）。**推送到任何远端前必须先清理并重写历史**；处理方式待用户决定。

### 4.5 路线 B 接入主链与结论更正（2026-10-30，Cursor）

- **接入**：`annotate.suggest_frames(patient_dir, ref_image=None, box=None, top_k=None)`（core 编排，不写文件）；CLI `rank <pid> [--image] [--box]`；MCP `rank_frames(pid, ref_image, box, top_k)`；Skill 步骤 2 末尾。框缺省取参照帧 caliper 外接框（`box_source=caliper`），检不出或只有 1 个点 → `ValueError` 请人给框；给的框必须在图内且面积>0。
- **WorkBuddy 的结论更正**：P006 "每参照帧模板各自锁定各自段(≈0.99)"是**原件自匹配**——参照帧原图在 jpg 文件夹里也有一份，与模板同图分数≈0.99。扣除后 P006 全部分钟段只在 0.62~0.70，最高分−中位数仅 0.03~0.08，**近乎平坦**；因此"多病灶=每病灶一模板"**没有证据**。原测试 `test_p006_two_templates_two_segments` 只断言 `minute` 非空，什么也没验证，已换成真实断言（P006 必须报告 `distinct=False`）。
- **新增区分度指标**：`retrieval.rank_report` 返回 `gap`（非同图帧最高分−中位数）与 `distinct`（`gap>=0.15`，`DISTINCT_GAP`）。实测 P001 0.24、P005 0.32 → 有明显高分段；P006 → 平坦。**阈值只来自 3 个患者，是经验值**。同图自动识别：分数≥`SAME_IMAGE_SCORE=0.97` 记 `is_ref`，不再依赖调用方传 `ref_names`；返回 `n_same_as_ref`。
- **仍然没有的**：没有"哪些帧真含病灶"的人工真值，所以**无法回答排序命中率**；P001 的"主肿物段 09:27"来自 WorkBuddy 的人工认定，用 caliper 框当模板时第一名是 09:30（0.65）而 09:27 为 0.56——结果对模板范围敏感。要量化只能让人标出含病灶的帧再算 top-k 命中。
- **Skill 约束**：只说"外观相似度排序，非判定"；`distinct=false` 必须如实说"没参考价值，逐帧翻"；框要用户确认。守卫在 `test_skill_docs`。

### 4.6 PII 清理、人工真值协议与待办（2026-10-30 深夜，WorkBuddy）

- **PII 已彻底清除（含历史）**：README 与 `docs/超声标注副驾驶_立项文档.md` 中的 P001 真实姓名/病历号已替换为占位符；`git filter-branch` 重写全部 11 个提交 + `reflog expire` + `gc --prune=now`；`git log -S` 全历史零命中，仓库 159KB。**推送远端前仍需人工确认一次**（`git log -p --all -S "<姓名>"`）。
  - 教训：本环境普通 `grep` 对中文敏感词输出会被过滤（返回 0 但实际存在），核验 PII 必须用 `git grep` 或 `od/hexdump`。
- **人工真值协议（当前唯一阻塞）**：`data/_qc/P001_sheet_1~4.png`（62 帧）、`P006_sheet_1~2.png`（21 帧）为联系表，每帧带 `#序号`。用户圈出"含病灶帧序号"后写入 `data/_qc/ground_truth.json`（结构待定：`{pid: {frames: {name: {has_lesion, lesion_ids}}}}`），然后才能：① 算 `rank_frames` 的 top-k 命中率；② 给 caliper 提供真值框算 IoU。**没有真值前，不得宣称排序准确。**
- **模板敏感性（已知，等真值裁决）**：P001 用 MedSAM2 掩膜模板 Top1=09:27；用 caliper 框模板 Top1=09:30（0.65）而 09:27 为 0.56。原因：caliper 框含周围组织，模板背景占比不同导致漂移；Otsu 自动收紧未改善（最大暗团填满全框）。当前约定：有掩膜优先用掩膜模板；`distinct=false` 时 Skill 必须说"排序无参考价值，逐帧翻"。
- **已撤回的结论**：P006"多病灶=每病灶一模板"（0.99 是参照帧原图自匹配），见 §4.5。


### 4.6 规则质控 qc.py（模块 4，2026-10-30，Cursor）

- **接入**：core `qc.qc_patient(patient_dir, max_issues=50)`（只读）；CLI `qc <pid>`；MCP `qc_check(pid)`；Skill 步骤 7 要求**回收前先调**。
- **检查项**：error=JSON 损坏/结构或坐标非法/label 不在词表；warning=无 shape、过小(<0.05% 图面积)、过大(>50%)、两 shape 重叠(交集/较小面积≥0.2，规范要求相连病灶人工切开)、几乎重合(≥0.9，疑似重复)、非面状 shape、标注落在疑似彩色帧上。跳过 `_ai_original/`、`_predictions/` 等下划线目录。issue 先 error 后 warning，超过 `max_issues` 截断，`by_code`/计数是全量。
- **在 P001 上的实测**（stub 遗留，正好验证了 §4 遗留项）：69 个 shape label 为 `lesion`（不在词表）、3 个 stub 标注落在疑似彩色帧上、5 个过小。**所以 P001 那 62 份 stub JSON 不是有效标注，qc 会一直报错，直到它们被删除重做。**
- **彩色帧启发式没有真值**：中央 80% 区域"三通道最大差>40"的像素占比，阈值 1%。在 P001/P004~P007 共 166 帧上最高仅 3.4%，**没有可分的双峰**，所以只能"按占比排序、超阈值列为候选"，不能自动判定或剔除。阈值是拍的经验值；真正的彩色多普勒帧是否都 >1%、普通帧是否都 <1%，需要人标出彩色帧后才能验证。
- **不能保证的**：qc 无问题≠标得对；不查"病灶数是否与报告一致"（报告文字难可靠解析，没做）；不查淋巴结帧（没有可靠的机械判据）。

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
- 2026-10-28（Cursor）：§4 P0 批次全部修复（见 §4 末尾"修复落地"与"遗留"）；新增 `us_copilot_core/annotate.py`、`tests/test_p0.py`（`python -m unittest discover -s tests`）；P0-7 已修，README 截图指引改为合成患者。
- 2026-10-30（Cursor）：模块 1 多病灶预标注完成（§4.1）；label 改为必填且过词表；README / Skill 步骤 2·4 / `references/` 同步；`tests/test_multilesion.py` 新增 26 项，合计 48 项通过。同日：账本 v2 带符号边界位移完成（§4.2），新增 `boundary.py`、`tests/test_boundary.py`（26 项，含三种变异检查），合计 74 项通过。**下一步（排期顺序）**：模块 2 把规范细则写进 Skill（淋巴结/彩色图跳过、边界向外扩、筛选清单）→ 模块 3 人工闭环演示。待决事项仍是：衰减曲线靠什么出现、P001 旧账、数据总量与组内词表。
- 2026-10-30（Cursor，晚）：模块 2 Skill 细则完成（§4.3）。**下一步**：模块 3 人工闭环演示（合成患者 P002/P003，人记秒数）。
- 2026-10-30（WorkBuddy，深夜）：用户拍板路线B（模板检索无提示帧）→ 新增 `retrieval.py`（build_template/rank_frames/rank_report）；跨机型验证 P001/P005/P006；关键发现：同一分钟=同一扫查目标（文件名时间戳 HHMM 第9-12位），分钟段是实用检索单元。commit 9924b2b。
- 2026-10-30（WorkBuddy）：用户拍板框从 PDF 医生标注图片自动识别 → 新增 `caliper.py`（亮核聚类+标尺带/边缘过滤），P001 参照帧 3 个 caliper 十字全检出、自动组框 (307,170,600,480)；commit f882e48。
- 2026-10-30（Cursor，夜）：另 4 位真实患者入库 P004~P007 并提取参照图（§4.4）；发现 caliper 检测器在新数据上不泛化，阻塞于人工真值；发现入仓文档含真实标识符；`tests/test_refs.py` 8 项，合计 104 项通过。
- 2026-10-30（Cursor，夜）：路线 B 接入 core/CLI/MCP/Skill（§4.5）；更正 P006 自匹配结论并补区分度指标；`tests/test_suggest.py` 13 项，全量 123 项通过。
- 2026-10-30（Cursor，夜）：模块 4 规则质控 `qc.py` 完成（§4.6），CLI `qc` / MCP `qc_check` / Skill 步骤 7；`tests/test_qc.py` 18 项，全量 143 项通过。
- 2026-10-27（晚）：四份核心文档脱敏扫描通过后入仓 `docs/`（立项 v1.9、实验3-4 设计、实验1 对比报告、创新点审计）；新增本 §5 文档索引。**注意：审核 P0 清单中的 P0-7（README 截图指引含真实数据风险）尚未修复，docs/ 与 README 中"Inspector 截图留档"的指引在修复前一律用合成患者 P002/P003 执行。**
- 2026-10-30（WorkBuddy，深夜）：PII 全历史清理完成（filter-branch+gc，11 提交重写）；生成 P001/P006 联系表供人工标真值；复核并接受 Cursor 对 P006 自匹配的更正；记录模板敏感性（§4.6）。
