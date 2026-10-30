# labelme JSON 格式要求与常见错法

## 必备字段

```json
{
  "version": "5.0.1",
  "flags": {},
  "shapes": [
    {"label": "mass", "points": [[x, y], ...],
     "shape_type": "polygon", "group_id": null, "flags": {}}
  ],
  "imagePath": "文件名.jpg",
  "imageData": null,
  "imageHeight": 600,
  "imageWidth": 800
}
```

## 规则

1. `imageData` 必须为 `null`（labelme 直接读图，不要内嵌 base64）；
2. `points` 至少 3 个点才是合法多边形；
3. 坐标是**原图像素坐标**，`0 ≤ x < imageWidth`，`0 ≤ y < imageHeight`；
4. JSON 与图像**同名同目录**（labelme 打开文件夹才能自动加载）；
5. 多病灶 = 多个 shape，每个病灶独立一个 polygon（相连病灶也分开画）；
   工具写盘时 `label` 只接受 `mass` / `cystic` / `mixed`（`selfcheck.py` 只查非空，不查词表；人手工改 label 时自己守这个词表）；
6. 人用 labelme 保存会覆盖主 JSON；`_ai_original/` 里的备份不动——那是修正量的"改前"。

## 常见错法（selfcheck.py 会拦截）

- points 少于 3 个 → 退化成线段；
- 坐标越界（负数或超出图像尺寸）；
- shapes 为空却仍落盘；
- imagePath 写成绝对路径（应为纯文件名）。

## 自检

```bash
python skill/us-annotate/scripts/selfcheck.py <json文件...>
```
输出 `PASS`/`FAIL`，FAIL 附具体原因。存盘前必须过。
