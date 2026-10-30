"""PDF 报告解析。"""
import re
from pathlib import Path

import pymupdf

LESION_KEYWORDS = ["肿物", "结节", "占位", "病灶", "肿块"]


def _dedup_lines(text: str) -> str:
    """去掉 PDF 叠加层导致的连续重复行。"""
    lines = text.splitlines()
    return "\n".join(l for i, l in enumerate(lines) if i == 0 or l != lines[i - 1])


# 参照图筛选（2026-10-30 在 P001/P004~P007 五份真实报告上标定，纯数值判据）：
# 每份报告 PDF 里嵌有 logo(~100x55)、1~3 张约 4:3 的大图（带 caliper 的超声帧）、一张 640x640 的方图。
REF_MIN_SIDE = 400            # 短边小于此值的是 logo/图标
REF_ASPECT = (1.2, 1.5)       # 宽/高在此范围内才当超声帧；方图（≈1.0）剔除


def extract_ref_images(patient_dir: str | Path, overwrite: bool = False) -> dict:
    """把报告 PDF 里嵌入的超声帧原样导出到 ``ref/ref_NN.jpg``（不重编码，不改像素）。

    筛选只看尺寸与宽高比，**不看图像内容**，所以可能误收/漏收，调用方应让人确认。
    ``ref/`` 里已有图像时拒绝执行（P001 的参照图是手工放的），``overwrite=True`` 才清理重做。
    返回 {"saved": [路径], "n_candidates": 报告内嵌图总数, "n_rejected": 被筛掉的数}。
    """
    d = Path(patient_dir)
    pdf = next(iter(d.glob("*.pdf")), None)
    if pdf is None:
        raise FileNotFoundError(f"{d.name} 没有 PDF 报告")
    ref_dir = d / "ref"
    existing = [p for p in ref_dir.glob("*") if p.suffix.lower() in (".jpg", ".png")] if ref_dir.exists() else []
    if existing and not overwrite:
        raise FileExistsError(f"{d.name}/ref/ 已有 {len(existing)} 张参照图，不覆盖（overwrite=True 才重做）")
    doc = pymupdf.open(pdf)
    picked, seen, n_all = [], set(), 0
    for page in doc:
        for im in page.get_images(full=True):
            xref = im[0]
            if xref in seen:
                continue
            seen.add(xref)
            n_all += 1
            info = doc.extract_image(xref)
            w, h = info["width"], info["height"]
            if min(w, h) >= REF_MIN_SIDE and REF_ASPECT[0] <= w / h <= REF_ASPECT[1]:
                picked.append(info)
    if not ref_dir.exists():
        ref_dir.mkdir()
    for p in existing:
        p.unlink()
    saved = []
    for k, info in enumerate(picked, 1):
        out = ref_dir / f"ref_{k:02d}.{'jpg' if info['ext'] in ('jpeg', 'jpg') else info['ext']}"
        out.write_bytes(info["image"])
        saved.append(str(out))
    return {"saved": saved, "n_candidates": n_all, "n_rejected": n_all - len(picked)}


def read_report(patient_dir: str | Path, full_text: bool = False) -> dict:
    """解析患者 PDF 报告。

    默认只回摘要：超声所见/诊断分段、参照图路径（ref/ 目录，即传播参照集）、
    病灶关键词命中、全文字数。报告抬头含姓名/病历号等身份信息，
    full_text=True 才回全文——仅限本机排查，禁止截图或外传。
    无 PDF 时返回 error=no_pdf。
    """
    d = Path(patient_dir)
    pdf = next(iter(d.glob("*.pdf")), None)
    if pdf is None:
        rep = {"findings": "", "diagnosis": "", "ref_images": [],
               "n_pages": 0, "lesion_mentions": [], "text_chars": 0, "error": "no_pdf"}
        return {**rep, "text": ""} if full_text else rep
    doc = pymupdf.open(pdf)
    text = _dedup_lines("\n".join(page.get_text() for page in doc))

    # 按冒号定位段落，避免标题"超声诊断报告"里的四个字造成误切
    m = re.search(r"超声所见[:：](.*?)(?=超声诊断[:：]|$)", text, re.S)
    findings = re.sub(r"^\s*超声所见[:：]?\s*$", "", m.group(1), flags=re.M).strip() if m else ""
    m2 = re.search(r"超声诊断[:：](.*?)(?=报告医生|检查日期|$)", text, re.S)
    diagnosis = m2.group(1).strip() if m2 else ""
    if not findings and "Findings" in text:  # 英文合成报告
        findings = text.split("Findings", 1)[1]

    refs = []
    ref_dir = d / "ref"
    if ref_dir.exists():
        for pat in ("*.png", "*.jpg"):
            refs += [str(p.resolve()) for p in sorted(ref_dir.glob(pat))]

    mentions = sorted({k for k in LESION_KEYWORDS if k in text})
    rep = {
        "findings": findings[:1500],
        "diagnosis": diagnosis[:800],
        "ref_images": refs,
        "n_pages": doc.page_count,
        "lesion_mentions": mentions,
        "text_chars": len(text.strip()),
    }
    return {**rep, "text": text.strip()} if full_text else rep
