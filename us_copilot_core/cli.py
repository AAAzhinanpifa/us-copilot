"""CLI：没有 agent 也能用的组员路径（架构规则 2）。

用法：
  python -m us_copilot_core.cli patients
  python -m us_copilot_core.cli report P001 [--full]
  python -m us_copilot_core.cli preannotate P001 --lesion mass:x1,y1,x2,y2 [--lesion cystic:...] [--image PATH]
  python -m us_copilot_core.cli preannotate P001 --label mass --box x1,y1,x2,y2   # 单病灶简写
  python -m us_copilot_core.cli folder-pipeline FOLDER [FOLDER...] [--label mass] [--segment] [--out DIR]
  python -m us_copilot_core.cli folder-segment REPORT_JSON --label mass [--allow-external-write]
  python -m us_copilot_core.cli recycle P001
  python -m us_copilot_core.cli flywheel
"""
import argparse
import json
import os
import sys
from pathlib import Path

from . import annotate, flywheel, labelme_io, patients, qc as qc_mod, recycle as recycle_mod
from . import report as report_mod

ROOT = Path(__file__).resolve().parents[1] / "data" / "patients"


def _root() -> Path:
    return Path(os.environ.get("US_ROOT", str(ROOT)))


def _parse_box(s: str) -> list[float]:
    try:
        vals = [float(v) for v in s.split(",")]
    except ValueError:
        raise ValueError(f"box 必须是 x1,y1,x2,y2 四个数: {s!r}") from None
    if len(vals) != 4:
        raise ValueError(f"box 必须是 x1,y1,x2,y2 四个数: {s!r}")
    return vals


def _parse_lesions(a) -> list[dict]:
    """--lesion（可重复）与 --box/--label（单病灶简写）二选一。"""
    if a.lesion and (a.box or a.label):
        raise ValueError("--lesion 与 --box/--label 不能混用")
    if a.lesion:
        out = []
        for s in a.lesion:
            label, _, box = s.partition(":")
            out.append({"label": label.strip(), "box": _parse_box(box) if box else None})
        return out
    if a.label is None:
        raise ValueError("需要指定病灶：--lesion LABEL:x1,y1,x2,y2，或 --label 配 --box"
                         f"（label 取自 {'/'.join(labelme_io.LABELS)}）")
    return [{"label": a.label, "box": _parse_box(a.box) if a.box else None}]


def main() -> None:
    ap = argparse.ArgumentParser(prog="us-copilot",
                                 description="超声标注副驾驶（无 agent 路径）")
    ap.add_argument("cmd", choices=["patients", "report", "extract-refs", "ref-review", "caliper-auto",
                                    "rank", "preannotate", "folder-pipeline", "folder-segment", "qc", "recycle",
                                    "flywheel"])
    ap.add_argument("pid", nargs="?", help="患者编号（folder-pipeline 为第一个文件夹路径）")
    ap.add_argument("extra", nargs="*", help="folder-pipeline 的其余文件夹路径")
    ap.add_argument("--lesion", action="append", metavar="LABEL[:x1,y1,x2,y2]",
                    help="一个病灶，可重复；如 --lesion mass:290,160,800,500 "
                         f"--lesion cystic:40,30,90,70（label 取自 {'/'.join(labelme_io.LABELS)}）")
    ap.add_argument("--box", help="单病灶简写：caliper 框 x1,y1,x2,y2，需配 --label")
    ap.add_argument("--label", help="单病灶简写：label，无缺省值；folder-pipeline 分割用的 label")
    ap.add_argument("--image", help="要分割或排序的图像路径（缺省=参照帧）")
    ap.add_argument("--group", help="rank 使用的已确认测量组，如 G1；多组时必填")
    ap.add_argument("--port", type=int, default=8765, help="ref-review 本机端口")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的 JSON（先 recycle！）")
    ap.add_argument("--segment", action="store_true",
                    help="folder-pipeline：对四标记对跑分割草稿（需同时给 --label）")
    ap.add_argument("--allow-external-write", action="store_true",
                    help="folder-pipeline --segment：允许往 data/patients/ 以外的输入文件夹写 JSON（先确认已备份/脱敏）")
    ap.add_argument("--out", help="folder-pipeline 报告输出目录（缺省 data/_qc/folder_pipeline/）")
    ap.add_argument("--full", action="store_true",
                    help="report 输出全文（含患者身份信息，仅限本机，禁止截图）")
    a = ap.parse_args()
    if a.extra and a.cmd != "folder-pipeline":
        ap.error(f"{a.cmd} 不接受多余的位置参数：{' '.join(a.extra)}")

    if a.cmd == "patients":
        print(json.dumps(patients.list_patients(_root()), ensure_ascii=False, indent=2))

    elif a.cmd == "report":
        rep = report_mod.read_report(patients.safe_pid_dir(_root(), a.pid), full_text=a.full)
        print(json.dumps(rep, ensure_ascii=False, indent=2))

    elif a.cmd == "extract-refs":
        try:
            r = report_mod.extract_ref_images(patients.safe_pid_dir(_root(), a.pid),
                                              overwrite=a.overwrite)
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            sys.exit(str(e))
        print(f"已导出 {len(r['saved'])} 张待选候选图，未自动确认参照。"
              "下一步运行 ref-review 人工选图、确认区域和每组四点。")

    elif a.cmd == "ref-review":
        patients.safe_pid_dir(_root(), a.pid)
        from scripts.ref_review import main as review_main
        review_main(_root(), [a.pid], a.port)

    elif a.cmd == "caliper-auto":
        from scripts.caliper_auto_batch import main as auto_main
        auto_main([a.pid] if a.pid else [])

    elif a.cmd == "rank":
        try:
            r = annotate.suggest_frames(patients.safe_pid_dir(_root(), a.pid),
                                        ref_image=a.image,
                                        box=_parse_box(a.box) if a.box else None, group_id=a.group)
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"✋ {e}")
        print(f"模板：{Path(r['ref_image']).name} 框={r['box']}（{r['box_source']}）  "
              f"共 {r['n_frames']} 帧，同图排除 {r['n_same_as_ref']} 帧")
        if not r["distinct"]:
            print(f"⚠️ 区分度不足（最高分−中位数={r['gap']}）：分数近乎平坦，排序没有参考价值，请逐帧人工翻。")
        print("分钟段（最高分）：" + "  ".join(f"{m['minute']}={m['best']}" for m in r["minutes"][:8]))
        for f in r["top_frames"]:
            print(f"  {f['score']:.3f}  {f['minute']}  {f['name']}")
        print("提示：这只是外观相似度排序，不是'有病灶'的判定。")

    elif a.cmd == "preannotate":
        d = patients.safe_pid_dir(_root(), a.pid)
        try:
            r = annotate.preannotate(d, lesions=_parse_lesions(a), image=a.image,
                                     overwrite=a.overwrite)
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            sys.exit(f"✋ {e}")
        if r["status"] == "empty_mask":
            print(f"⚠️ 模型未分出任何轮廓，未写 JSON：{r['image']}（backend={r['backend']}）")
        else:
            print(f"预标注完成：{r['json_path']}（{r['n_shapes']} 个多边形，"
                  f"backend={r['backend']}）。下一步：labelme 打开该文件夹人工修正。")
            if r["status"] == "partial":
                miss = ", ".join(f"第{i + 1}个({r['lesions'][i]['label']})" for i in r["empty_lesions"])
                print(f"⚠️ 以下病灶没分出轮廓，需人工补画：{miss}")

    elif a.cmd == "folder-pipeline":
        folders = ([a.pid] if a.pid else []) + list(a.extra or [])
        if not folders:
            sys.exit("需要至少一个文件夹路径：folder-pipeline FOLDER [FOLDER...]")
        if a.segment and not a.label:
            sys.exit("✋ --segment 需同时给 --label（mass/cystic/mixed）才跑分割；"
                     "默认只产报告与候选。")
        from . import folder_pipeline
        try:
            total = folder_pipeline.run_folders(folders, a.out,
                                                segment=a.segment, label=a.label,
                                                allow_external_write=a.allow_external_write)
        except ValueError as e:
            sys.exit(f"✋ {e}")
        for r in total["folders"]:
            marks = (f"四标记 {len(r['four_marks_drafts'])} / 两标记 {len(r['two_marks_pending'])} / "
                     f"彩色排除 {len(r['excluded_color'])} / 需复核 {len(r['needs_review'])}")
            print(f"{r['folder_id']}：{r['status']}（输入 {r['n_input']} 张，{marks}）"
                  f"  报告：{r['report_path']}")
        for f in total["failed"]:
            print(f"⚠️ {f['folder']} 失败：{f['error']}")
        print(f"总报告：{total['report_path']}")
        print("提示：机器候选未经真值验证；两标记保持 pending 等人拉框，不自动分割。")

    elif a.cmd == "folder-segment":
        if not a.pid or a.extra:
            sys.exit("用法：folder-segment REPORT_JSON --label mass")
        if not a.label:
            sys.exit("✋ folder-segment 需要显式 --label（mass/cystic/mixed）")
        from . import pipeline_review
        try:
            r = pipeline_review.segment_ready(a.pid, a.label,
                                              allow_external_write=a.allow_external_write)
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"✋ {e}")
        print(f"分割 {r['n_segmented']}/{r['n_attempted']}（已有 JSON 跳过 {r['n_skipped_existing']}，"
              f"等人拉框 {r['n_waiting_box']}）→ 状态 {r['status']}")

    elif a.cmd == "qc":
        r = qc_mod.qc_patient(patients.safe_pid_dir(_root(), a.pid))
        print(f"{r['pid']}：{r['n_json']} 份 JSON / {r['n_images']} 张图，"
              f"错误 {r['n_errors']}，提醒 {r['n_warnings']}  {r['by_code']}")
        for i in r["issues"][:30]:
            print(f"  [{'错误' if i['level'] == 'error' else '提醒'}] {i['image']}  {i['code']}: {i['msg']}")
        if r["truncated"] or len(r["issues"]) > 30:
            print("  …只显示前 30 条，各类问题的总数见首行")
        if r["color_candidates"]:
            print("疑似彩色帧（启发式，需人确认；规范：彩色图不标）：")
            for c in r["color_candidates"][:10]:
                print(f"  {c['color_frac']:.1%}  {c['image']}{'  ← 已有标注' if c['annotated'] else ''}")

    elif a.cmd == "recycle":
        r = recycle_mod.recycle(patients.safe_pid_dir(_root(), a.pid))
        print(f"回收完成：{r['n']} 条修正已入回流库（_corrections.jsonl），"
              f"{r.get('n_already_recycled', 0)} 条此前已回收、跳过")

    elif a.cmd == "flywheel":
        print(json.dumps(flywheel.build_curves(_root()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
