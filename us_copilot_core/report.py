"""PDF 报告解析。"""
import re
from pathlib import Path

import pymupdf

LESION_KEYWORDS = ["肿物", "结节", "占位", "病灶", "肿块"]


def _dedup_lines(text: str) -> str:
    """去掉 PDF 叠加层导致的连续重复行。"""
    lines = text.splitlines()
    return "\n".join(l for i, l in enumerate(lines) if i == 0 or l != lines[i - 1])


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
