"""Lắp ráp Poster A2 dọc (1 slide) từ template ``poster_template_v0.pptx``.

Quy trình:
    1. Sinh QR (GitHub + W&B) và sao chép sơ đồ pipeline vào ``poster/assets/``.
    2. Chèn toàn bộ công thức & ký hiệu toán học dưới dạng **Native PowerPoint Math
       Equation (OMML: ``<a14:m><m:oMath>``)** — hiển thị bằng Cambria Math và
       chỉnh sửa trực tiếp được trong PowerPoint Equation Editor.
    3. Khu vực Exp 2C dùng 1 bảng native PowerPoint duy nhất (to, rõ, đầy đủ cả
       AvgAcc & NAcc cho K=5/20/50 và SVHN) kết hợp ảnh 3 biểu đồ (không lặp bảng).

Chạy:
    python -m src.build_poster_pptx
"""

import argparse
import json
import os
import shutil
from typing import List, Tuple, Union

import qrcode
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

CM = 360000
GITHUB_URL = "https://github.com/famevease/Intro2ML_Adopt-ML-paper"
WANDB_URL = "https://wandb.ai/tghien/Intro2ML-Group05"
RUN = {
    "1A": "jr6ytj49",
    "1X": "60ni2lq8",
    "2A": "bl61zi4w",
    "2C": "t5t1js8m",
}
TEXT_HEX = "1E293B"
TEXT = RGBColor(0x1E, 0x29, 0x3B)
WHITE_HEX = "FFFFFF"
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE_HEX = "1E40AF"
BLUE = RGBColor(0x1E, 0x40, 0xAF)
MUTED = RGBColor(0x47, 0x55, 0x69)

FONT_REG = "C:/Windows/Fonts/calibri.ttf"
FONT_BOLD = "C:/Windows/Fonts/calibrib.ttf"

# XML namespaces cho PowerPoint Native Math (OMML)
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
A = f"{{{NS_A}}}"
A14 = f"{{{NS_A14}}}"
M_NS = f"{{{NS_M}}}"


# ----------------------------------------------------------------------------
# Bộ dựng OMML (Native PowerPoint Math Equation)
# ----------------------------------------------------------------------------
def _rpr_a(size_pt: float, color_hex: str, bold: bool = False, italic: bool = False):
    el = etree.Element(f"{A}rPr", lang="en-US", sz=str(int(round(size_pt * 100))))
    if bold:
        el.set("b", "1")
    if italic:
        el.set("i", "1")
    sf = etree.SubElement(el, f"{A}solidFill")
    etree.SubElement(sf, f"{A}srgbClr", val=color_hex)
    etree.SubElement(el, f"{A}latin", typeface="Cambria Math")
    return el


def _ctrl_pr(size_pt: float, color_hex: str):
    cp = etree.Element(f"{M_NS}ctrlPr")
    cp.append(_rpr_a(size_pt, color_hex))
    return cp


class MathNode:
    """Nút trừu tượng để sinh OMML theo kích thước chữ và màu của đoạn văn."""

    def __init__(self, approx_text: str):
        self.approx_text = approx_text

    def to_xml(self, size_pt: float, color_hex: str) -> List[etree._Element]:
        raise NotImplementedError


class MRun(MathNode):
    """Một run toán học <m:r>. sty: 'i' (italic mặc định), 'p' (đứng), 'b' (đậm), 'bi'."""

    def __init__(self, text: str, sty: str = "i"):
        super().__init__(text)
        self.text = text
        self.sty = sty

    def to_xml(self, size_pt: float, color_hex: str):
        r = etree.Element(f"{M_NS}r")
        rpr = etree.SubElement(r, f"{M_NS}rPr")
        if self.sty != "i":
            etree.SubElement(rpr, f"{M_NS}sty", **{f"{M_NS}val": self.sty})
        r.append(_rpr_a(size_pt, color_hex, bold=("b" in self.sty), italic=("i" in self.sty)))
        t = etree.SubElement(r, f"{M_NS}t")
        t.text = self.text
        return [r]


class MSeq(MathNode):
    """Chuỗi nối tiếp các nút toán học."""

    def __init__(self, *items: MathNode):
        super().__init__("".join(i.approx_text for i in items))
        self.items = items

    def to_xml(self, size_pt: float, color_hex: str):
        out = []
        for it in self.items:
            out.extend(it.to_xml(size_pt, color_hex))
        return out


class MSub(MathNode):
    """Chỉ số dưới: base_sub."""

    def __init__(self, base: MathNode, sub: MathNode):
        super().__init__(f"{base.approx_text}_{sub.approx_text}")
        self.base, self.sub = base, sub

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}sSub")
        pr = etree.SubElement(el, f"{M_NS}sSubPr")
        pr.append(_ctrl_pr(size_pt, color_hex))
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.base.to_xml(size_pt, color_hex):
            e.append(n)
        s = etree.SubElement(el, f"{M_NS}sub")
        for n in self.sub.to_xml(size_pt, color_hex):
            s.append(n)
        return [el]


class MSup(MathNode):
    """Chỉ số trên: base^sup."""

    def __init__(self, base: MathNode, sup: MathNode):
        super().__init__(f"{base.approx_text}^{sup.approx_text}")
        self.base, self.sup = base, sup

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}sSup")
        pr = etree.SubElement(el, f"{M_NS}sSupPr")
        pr.append(_ctrl_pr(size_pt, color_hex))
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.base.to_xml(size_pt, color_hex):
            e.append(n)
        sp = etree.SubElement(el, f"{M_NS}sup")
        for n in self.sup.to_xml(size_pt, color_hex):
            sp.append(n)
        return [el]


class MSubSup(MathNode):
    """Vừa chỉ số dưới vừa chỉ số trên: base_sub^sup."""

    def __init__(self, base: MathNode, sub: MathNode, sup: MathNode):
        super().__init__(f"{base.approx_text}_{sub.approx_text}^{sup.approx_text}")
        self.base, self.sub, self.sup = base, sub, sup

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}sSubSup")
        pr = etree.SubElement(el, f"{M_NS}sSubSupPr")
        pr.append(_ctrl_pr(size_pt, color_hex))
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.base.to_xml(size_pt, color_hex):
            e.append(n)
        sb = etree.SubElement(el, f"{M_NS}sub")
        for n in self.sub.to_xml(size_pt, color_hex):
            sb.append(n)
        sp = etree.SubElement(el, f"{M_NS}sup")
        for n in self.sup.to_xml(size_pt, color_hex):
            sp.append(n)
        return [el]


class MFrac(MathNode):
    """Phân số: num / den."""

    def __init__(self, num: MathNode, den: MathNode):
        super().__init__(f"({num.approx_text}/{den.approx_text})")
        self.num, self.den = num, den

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}f")
        pr = etree.SubElement(el, f"{M_NS}fPr")
        pr.append(_ctrl_pr(size_pt, color_hex))
        num_el = etree.SubElement(el, f"{M_NS}num")
        for n in self.num.to_xml(size_pt, color_hex):
            num_el.append(n)
        den_el = etree.SubElement(el, f"{M_NS}den")
        for n in self.den.to_xml(size_pt, color_hex):
            den_el.append(n)
        return [el]


class MRad(MathNode):
    """Căn bậc hai: sqrt(inner)."""

    def __init__(self, inner: MathNode):
        super().__init__(f"√({inner.approx_text})")
        self.inner = inner

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}rad")
        pr = etree.SubElement(el, f"{M_NS}radPr")
        etree.SubElement(pr, f"{M_NS}degHide", **{f"{M_NS}val": "1"})
        pr.append(_ctrl_pr(size_pt, color_hex))
        etree.SubElement(el, f"{M_NS}deg")
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.inner.to_xml(size_pt, color_hex):
            e.append(n)
        return [el]


class MBar(MathNode):
    """Dấu gạch ngang trên đầu (bar): \\bar{inner}."""

    def __init__(self, inner: MathNode):
        super().__init__(inner.approx_text)
        self.inner = inner

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}acc")
        pr = etree.SubElement(el, f"{M_NS}accPr")
        etree.SubElement(pr, f"{M_NS}chr", **{f"{M_NS}val": "\u0304"})
        pr.append(_ctrl_pr(size_pt, color_hex))
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.inner.to_xml(size_pt, color_hex):
            e.append(n)
        return [el]


class MDelim(MathNode):
    """Dấu ngoặc tự co giãn: (inner) hoặc ‖inner‖."""

    def __init__(self, inner: MathNode, beg: str = "(", end: str = ")"):
        super().__init__(f"{beg}{inner.approx_text}{end}")
        self.inner, self.beg, self.end = inner, beg, end

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}d")
        pr = etree.SubElement(el, f"{M_NS}dPr")
        etree.SubElement(pr, f"{M_NS}begChr", **{f"{M_NS}val": self.beg})
        etree.SubElement(pr, f"{M_NS}endChr", **{f"{M_NS}val": self.end})
        pr.append(_ctrl_pr(size_pt, color_hex))
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.inner.to_xml(size_pt, color_hex):
            e.append(n)
        return [el]


class MSum(MathNode):
    """Toán tử tổng Σ với cận dưới/trên và biểu thức bên trong."""

    def __init__(self, sub: MathNode, sup: MathNode, body: MathNode):
        super().__init__(f"Σ_{sub.approx_text}^{sup.approx_text} {body.approx_text}")
        self.sub, self.sup, self.body = sub, sup, body

    def to_xml(self, size_pt: float, color_hex: str):
        el = etree.Element(f"{M_NS}nary")
        pr = etree.SubElement(el, f"{M_NS}naryPr")
        etree.SubElement(pr, f"{M_NS}chr", **{f"{M_NS}val": "∑"})
        etree.SubElement(pr, f"{M_NS}limLoc", **{f"{M_NS}val": "subSup"})
        pr.append(_ctrl_pr(size_pt, color_hex))
        sb = etree.SubElement(el, f"{M_NS}sub")
        for n in self.sub.to_xml(size_pt, color_hex):
            sb.append(n)
        sp = etree.SubElement(el, f"{M_NS}sup")
        for n in self.sup.to_xml(size_pt, color_hex):
            sp.append(n)
        e = etree.SubElement(el, f"{M_NS}e")
        for n in self.body.to_xml(size_pt, color_hex):
            e.append(n)
        return [el]


# Ký hiệu tắt cho dễ đọc
def mi(s: str) -> MathNode:
    return MRun(s, "i")


def mp(s: str) -> MathNode:
    return MRun(s, "p")


def mb(s: str) -> MathNode:
    return MRun(s, "b")


def wrap_omml(node: MathNode, size_pt: float, color_hex: str):
    """Bọc nút toán học thành phần tử <a14:m><m:oMath>...</m:oMath></a14:m>."""
    a14_m = etree.Element(f"{A14}m", nsmap={"a14": NS_A14})
    omath = etree.SubElement(a14_m, f"{M_NS}oMath", nsmap={"m": NS_M})
    for ch in node.to_xml(size_pt, color_hex):
        omath.append(ch)
    return a14_m


# Ký hiệu toán học dùng chung trên toàn Poster
C_N = MSub(mb("c"), mi("n"))
C_B = MSub(mb("c"), mi("b"))
C_BSTAR = MSub(mb("c"), MSup(mi("b"), mp("*")))
C_BAR_N = MSub(MBar(mb("c")), mi("n"))
DELTA_CN = MSeq(mp("Δ"), C_N)
W_BN = MSub(mi("w"), mi("b,n"))
S_BN = MSub(mi("S"), mi("b,n"))
S_MAX = MSubSup(mi("s"), mi("n"), mp("max"))
ALPHA_N = MSub(mi("α"), mi("n"))
ALPHA_0 = MSub(mi("α"), mp("0"))
PHI_THETA = MSub(mi("ϕ"), mi("θ"))
NABLA_THETA = MSub(mp("∇"), mi("θ"))
SIGMA_N = MSub(mi("Σ"), mi("n"))
K_N = MSub(mi("K"), mi("n"))
K_STAR = MSup(mi("K"), mp("*"))
DELTA_MARGIN = MSub(mi("δ"), mp("margin"))


# ----------------------------------------------------------------------------
# Văn bản hỗn hợp (Text + Bold + Native Math Equation)
# ----------------------------------------------------------------------------
Seg = Union[Tuple[str, bool], MathNode]
Para = List[Seg]

_font_cache = {}


def _font(bold: bool) -> ImageFont.FreeTypeFont:
    if bold not in _font_cache:
        _font_cache[bold] = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, 100)
    return _font_cache[bold]


def est_height_cm(paras: List[Para], w_cm: float, size_pt: float,
                  space_after_pt: float = 3.0, margin_cm: float = 0.25) -> float:
    """Ước lượng chiều cao (cm) của khối văn bản (có tính cả độ rộng công thức)."""
    width_pt = (w_cm - 2 * margin_cm) / 0.035278
    total_pt = 0.0
    for segs in paras:
        words: List[Tuple[str, bool]] = []
        has_frac = False
        for seg in segs:
            if isinstance(seg, MathNode):
                if isinstance(seg, (MFrac, MSum, MRad)) or "/" in seg.approx_text or "Σ" in seg.approx_text:
                    has_frac = True
                words.append((seg.approx_text + " ", False))
            else:
                text, bold = seg
                for wd in text.split(" "):
                    if wd:
                        words.append((wd, bold))
        lines, cur = 1, 0.0
        space_w = _font(False).getlength(" ") * size_pt / 100
        for wd, bold in words:
            ww = _font(bold).getlength(wd) * size_pt / 100
            add = ww if cur == 0 else ww + space_w
            if cur + add > width_pt and cur > 0:
                lines += 1
                cur = ww
            else:
                cur += add
        line_mult = 1.48 if has_frac else 1.22
        total_pt += lines * size_pt * line_mult + space_after_pt
    return total_pt * 0.035278 + 2 * 0.1


def fit_size(paras: List[Para], w_cm: float, h_cm: float, max_pt: float = 13.0,
             min_pt: float = 8.0) -> float:
    size = max_pt
    while size > min_pt and est_height_cm(paras, w_cm, size) > h_cm:
        size -= 0.5
    return size


def set_text(shape, paras: List[Para], size: float, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, color: RGBColor = TEXT,
             color_hex: str = TEXT_HEX, space_after: float = 3.0) -> None:
    """Điền đoạn văn hỗn hợp gồm text thường, text đậm và công thức OMML native."""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = int(0.25 * CM)
    tf.margin_top = tf.margin_bottom = int(0.08 * CM)
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    first = tf.paragraphs[0]
    for child in list(first._p):
        if child.tag != f"{A}pPr":
            first._p.remove(child)
    for i, segs in enumerate(paras):
        p = first if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for seg in segs:
            if isinstance(seg, MathNode):
                p._p.append(wrap_omml(seg, size, color_hex))
            else:
                text, bold = seg
                r = p.add_run()
                r.text = text
                r.font.name = "Calibri"
                r.font.size = Pt(size)
                r.font.bold = bold
                r.font.color.rgb = color


def put_text_fit(shape, paras: List[Para], max_pt: float = 13.0, **kw) -> float:
    size = fit_size(paras, shape.width / CM, shape.height / CM, max_pt=max_pt)
    set_text(shape, paras, size, **kw)
    return size


def place(shape, left, top, width, height) -> None:
    shape.left, shape.top = int(left * CM), int(top * CM)
    shape.width, shape.height = int(width * CM), int(height * CM)


def sync_header_corners(card, header) -> None:
    """Bo 2 góc trên của thanh tiêu đề trùng khớp tuyệt đối với bán kính bo góc của Card."""
    radius = card.adjustments[0] * min(card.width, card.height)
    adj1 = min(0.5, radius / min(header.width, header.height))
    prst_geom = header._element.spPr.prstGeom
    prst_geom.set("prst", "round2SameRect")
    av_lst = prst_geom.find(f"{A}avLst")
    if av_lst is None:
        av_lst = etree.SubElement(prst_geom, f"{A}avLst")
    for ch in list(av_lst):
        av_lst.remove(ch)
    etree.SubElement(av_lst, f"{A}gd", name="adj1", fmla=f"val {int(round(adj1 * 100000))}")
    etree.SubElement(av_lst, f"{A}gd", name="adj2", fmla="val 0")


def add_pic_fit(slide, path, box_left, box_top, box_w, box_h):
    iw, ih = Image.open(path).size
    scale = min(box_w / iw, box_h / ih)
    w, h = iw * scale, ih * scale
    left = box_left + (box_w - w) / 2
    top = box_top + (box_h - h) / 2
    slide.shapes.add_picture(path, int(left * CM), int(top * CM), int(w * CM), int(h * CM))
    return w, h


def B(text: str) -> Tuple[str, bool]:
    return (text, True)


def N(text: str) -> Tuple[str, bool]:
    return (text, False)


def set_cell(cell, segs: Para, size_pt: float, align, bg_rgb: RGBColor,
             fg_rgb: RGBColor, fg_hex: str, bold_default: bool = False) -> None:
    """Điền ô bảng PowerPoint (hỗ trợ cả công thức OMML trong ô)."""
    cell.text = ""
    cell.margin_top = cell.margin_bottom = int(0.04 * CM)
    cell.margin_left = cell.margin_right = int(0.08 * CM)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg_rgb
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    for seg in segs:
        if isinstance(seg, MathNode):
            p._p.append(wrap_omml(seg, size_pt, fg_hex))
        else:
            text, is_b = seg
            r = p.add_run()
            r.text = text
            r.font.name = "Calibri"
            r.font.size = Pt(size_pt)
            r.font.bold = is_b or bold_default
            r.font.color.rgb = fg_rgb


# ----------------------------------------------------------------------------
def main(out: str = "poster/poster_Group05_TEEN.pptx") -> None:
    assets = "poster/assets"
    res = "poster/results"
    os.makedirs(assets, exist_ok=True)

    # 1. QR + pipeline
    for name, url in [("qr_github.png", GITHUB_URL), ("qr_wandb.png", WANDB_URL)]:
        qr = qrcode.QRCode(border=1, box_size=12, error_correction=qrcode.constants.ERROR_CORRECT_M)
        qr.add_data(url)
        qr.make(fit=True)
        qr.make_image(fill_color="black", back_color="white").save(os.path.join(assets, name))
    pipe = os.path.join(assets, "method_pipeline.png")
    if not os.path.exists(pipe):
        shutil.copy("slides/assets/teen_pipeline.png", pipe)

    ada = json.load(open(f"{res}/exp2_adaptive_gate.json", encoding="utf-8"))["results"]
    cif, svh = ada["cifar100"], ada["svhn_ood"]

    prs = Presentation("poster/poster_template_v0.pptx")
    slide = prs.slides[0]
    sh = {s.name: s for s in slide.shapes}

    # 2. Header QR
    for key, img, label in [("QR GitHub Placeholder", "qr_github.png", "GitHub Repo"),
                            ("QR W&B Placeholder", "qr_wandb.png", "W&B Project")]:
        s = sh[key]
        left, top = s.left / CM, s.top / CM
        set_text(s, [[B(label)]], 10, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM,
                 color=MUTED, color_hex="475569")
        slide.shapes.add_picture(os.path.join(assets, img), int((left + 0.35) * CM),
                                 int((top + 0.12) * CM), int(2.5 * CM), int(2.5 * CM))

    # 3. Hàng 1: Method + 3 Strengths (dùng toàn bộ OMML native)
    R1, R1H = 7.2, 5.7
    for nm in ["Method Card", "Strength 1 Card", "Strength 2 Card", "Strength 3 Card"]:
        place(sh[nm], sh[nm].left / CM, R1, 9.5, R1H)
    for i in (1, 2, 3):
        x = sh[f"Strength {i} Card"].left / CM
        place(sh[f"Strength {i} Header"], x, R1, 9.5, 1.0)
        place(sh[f"Strength {i} Body"], x + 0.25, R1 + 1.05, 9.0, 3.8)
        place(sh[f"Strength {i} Badge"], x + 0.4, R1 + 4.9, 8.7, 0.65)

    # Method Card (4 phương trình OMML native)
    place(sh["Method Card Header"], 1.2, R1, 9.5, 1.0)
    add_pic_fit(slide, pipe, 1.35, R1 + 1.05, 9.2, 1.85)
    sh["Method Pipeline Placeholder"]._element.getparent().remove(sh["Method Pipeline Placeholder"]._element)
    place(sh["Method Equations Text"], 1.35, R1 + 2.95, 9.2, 2.7)
    eq_raw = MSeq(C_N, mp(" = "), MFrac(mp("1"), mi("K")),
                  MSum(MSeq(mi("j"), mp("=1")), mi("K"),
                       MSeq(PHI_THETA, MDelim(MSub(mb("x"), mi("j"))))))
    eq_sim = MSeq(S_BN, mp(" = cos"), MDelim(MSeq(C_B, mp(", "), C_N)), mp(" · "), mi("τ"))
    eq_w = MSeq(W_BN, mp(" = "), MSub(mp("softmax"), mi("b")), MDelim(S_BN))
    eq_cal = MSeq(C_BAR_N, mp(" = "), mp("𝒩"),
                  MDelim(MSeq(MDelim(MSeq(mp("1−"), mi("α"))), C_N, mp(" + "), mi("α"),
                              MSum(MSeq(mi("b"), mp("=0")), MSeq(mi("B"), mp("−1")),
                                   MSeq(W_BN, C_B)))))
    set_text(sh["Method Equations Text"], [
        [B("• Raw: "), eq_raw],
        [B("• Sim: "), eq_sim, B("  |  "), eq_w],
        [B("• Cal: "), eq_cal],
        [N("("), mp("𝒩"), N(": L2-norm in Cosine Classifier; "), MSeq(mi("b"), mp(" = 0,…, "), mi("B"), mp("−1")), N(")")],
    ], size=8.5, space_after=1.5)

    # Strength 1, 2, 3 Bodies (có OMML native)
    put_text_fit(sh["Strength 1 Body"], [
        [B("Claim: "), N("Permanently freezing "), PHI_THETA, N(" after Session 0 locks historical feature geometry ("),
         MSeq(NABLA_THETA, mp(" = "), mb("0")), N("), preventing parameter overwrite during few-shot updates.")],
        [B("Lab 1 Evidence: "), N("Across 8 CIFAR-100 incremental sessions, BAcc drops only "), B("3.52 pp"),
         N(" (70.67% → 67.15%), matching official PD (25.60% vs. 25.52%).")],
    ], max_pt=11)
    put_text_fit(sh["Strength 2 Body"], [
        [B("Claim: "), N("Incremental adaptation reduces to closed-form cosine-weighted shrinkage ("),
         MSeq(mp("𝒪"), MDelim(MSeq(mi("B"), mp("·"), mi("d")))), N(" vector ops per novel class, zero backpropagation).")],
        [B("Lab 1 Evidence: "), N("All 8 incremental sessions (40 classes) run in "), B("~17 s"),
         N(" total on Colab GPU (<2 ms calibration/session; <26 KB prototype bank).")],
    ], max_pt=11)
    put_text_fit(sh["Strength 3 Body"], [
        [B("Claim: "), N("When base & novel classes share visual priors, convex shrinkage mitigates 5-shot variance ("),
         MSeq(mp("Cov"), MDelim(C_N), mp(" = "), MFrac(mp("1"), mp("5")), SIGMA_N), N(").")],
        [B("Lab 1 Evidence: "), N("At "), MSeq(mi("τ"), mp(" = 16")), N(" on CIFAR-100, calibration lifts S8 NAcc from "),
         B("11.40%"), N(" ("), MSeq(mi("α"), mp("=0")), N(") → "), B("14.68%"), N(" ("), MSeq(mi("α"), mp("=0.7")),
         N(", +3.28 pp) and HMean 19.50% → 23.81%.")],
    ], max_pt=11)

    # 4. Pair 1 & Pair 2 geometry
    P1, P2, PH = 13.3, 30.8, 16.9
    for top, pre in [(P1, "Pair 1"), (P2, "Pair 2")]:
        place(sh[f"{pre} Left Card"], 1.2, top, 19.5, PH)
        place(sh[f"{pre} Left Header"], 1.2, top, 19.5, 1.1)
        place(sh[f"{pre} Left Text"], 1.5, top + 1.2, 18.9, 6.4)
        place(sh[f"{pre} Right Card"], 21.3, top, 19.5, PH)
        place(sh[f"{pre} Right Header"], 21.3, top, 19.5, 1.1)

    # Pair 1 Left (toàn bộ ký hiệu toán học là OMML)
    put_text_fit(sh["Pair 1 Left Text"], [
        [B("• Core flaw: "), N("assumes every novel class lies in the convex hull of base prototypes ("),
         MSeq(C_N, mp(" ≈ "), DELTA_CN, mp(" = "), MSum(MSeq(mi("b"), mp("=0")), MSeq(mi("B"), mp("−1")), MSeq(W_BN, C_B))), N(").")],
        [B("• Forced simplex (Eq. 6): "), MSeq(MSum(MSeq(mi("b"), mp("=0")), MSeq(mi("B"), mp("−1")), W_BN), mp(" = 1")),
         N(" unconditionally — Softmax cannot output zero weights even when "),
         MSeq(mp("cos"), MDelim(MSeq(C_B, mp(", "), C_N)), mp(" ≤ 0")), N(" (orthogonal / OOD classes).")],
        [B("• Hyperspherical distortion: "), N("when weights flatten ("), MSeq(W_BN, mp(" ≈ "), MFrac(mp("1"), mi("B"))),
         N("), "), MSeq(MSub(MDelim(DELTA_CN, "‖", "‖"), mp("2")), mp(" ≪ 1")),
         N(", yet L2-normalisation still drags "), C_BAR_N, N(" toward unrelated base clusters.")],
        [B("• No formal guarantees: "), N("0 theorems/lemmas; no similarity gate (we use corrected "),
         MSeq(mi("b"), mp(" = 0,…, "), mi("B"), mp("−1")), N(" indexing in Eq. 7).")],
        [B("→ Prediction tested (Exp 1A/1B): "), N("under low overlap or OOD shift, TEEN ("), MSeq(mi("α"), mp(" > 0")),
         N(") underperforms NCM ("), MSeq(mi("α"), mp(" = 0")), N("). "),
         B("Verdict: confirmed on grayscale OOD (FashionMNIST, MNIST), refuted on SVHN and inside CIFAR-100.")],
    ], max_pt=12.5)
    add_pic_fit(slide, f"{assets}/diagram_ood_distortion.png", 1.5, P1 + 7.8, 18.9, 8.9)
    sh["Pair 1 Diagram Placeholder"]._element.getparent().remove(sh["Pair 1 Diagram Placeholder"]._element)

    # Pair 1 Right
    set_text(sh["Pair 1 Right Header"], [[B("LAB 2 EMPIRICS: OOD & Semantic-Distance Stress Test (Exp 1A & 1B)")]],
             13, color=WHITE, color_hex=WHITE_HEX, anchor=MSO_ANCHOR.MIDDLE)
    cw = 15.0
    h1 = cw / (4080 / 1657)
    h2 = cw / (4020 / 1598)
    cx = 21.3 + (19.5 - cw) / 2
    y = P1 + 1.2
    add_pic_fit(slide, f"{assets}/exp1a_svhn_ood.png", cx, y, cw, h1)
    sh["Exp 1A Chart Placeholder"]._element.getparent().remove(sh["Exp 1A Chart Placeholder"]._element)
    y += h1 + 0.1
    place(sh["Exp 1A W&B Badge"], 21.8, y, 18.5, 0.6)
    set_text(sh["Exp 1A W&B Badge"], [[B(f"W&B Run 1A: {RUN['1A']} (SVHN) · {RUN['1X']} (MNIST, FashionMNIST)")]], 10,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, color=BLUE, color_hex=BLUE_HEX)
    y += 0.7
    add_pic_fit(slide, f"{assets}/exp1b_semantic_quartiles.png", cx, y, cw, h2)
    sh["Exp 1B Chart Placeholder"]._element.getparent().remove(sh["Exp 1B Chart Placeholder"]._element)
    y += h2 + 0.1
    place(sh["Exp 1B W&B Badge"], 21.8, y, 18.5, 0.6)
    set_text(sh["Exp 1B W&B Badge"], [[B(f"W&B Run 1B: {RUN['1A']}")]], 10, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, color=BLUE, color_hex=BLUE_HEX)
    y += 0.7
    place(sh["Pair 1 Takeaway Text"], 21.6, y, 19.0, P1 + PH - y - 0.1)
    put_text_fit(sh["Pair 1 Takeaway Text"], [
        [B("Key finding: "), N("SVHN is not harmed (mean "), S_MAX, N(" = 0.76): NAcc +1.49 pp at "),
         MSeq(mi("α"), mp("=0.5")), N(", peak +1.71 pp at "), MSeq(mi("α"), mp("=0.7")),
         N(". Negative calibration appears only under grayscale OOD ("), S_MAX,
         N(" = 0.70–0.72): FashionMNIST −2.67 / −11.71 pp and MNIST −2.18 / −14.86 pp NAcc at "),
         MSeq(mi("α"), mp(" = 0.5 / 0.9")),
         N(". Inside CIFAR-100 gain grows with similarity (Q4 +6.6 vs. Q1 +2.6 pp at "),
         MSeq(mi("α"), mp("=0.7")), N(") and never turns negative.")],
    ], max_pt=11.5)

    # Pair 2 Left (OMML native)
    put_text_fit(sh["Pair 2 Left Text"], [
        [B("• Geometric paradox (Sec. 4.1 vs. 5.2): "), N("novel samples are misclassified into similar base classes (high TBR/FPR), yet Eq. (7) pulls "),
         C_N, N(" closer to those base anchors without margin guarantees.")],
        [B("• Hidden Base–New trade-off: "), N("calibration trades Base accuracy (R→W) for Novel accuracy (W→R). Paper Table 1 (CIFAR-100 S8) shows FNR rises 13.78% → 18.75%; Fig. 3b: 76.92% of S1 R→W errors hit Base classes.")],
        [B("• Shot-count blindness & pre-train sensitivity: "), N("fixed "), mi("α"), N(" ignores "),
         MSeq(mp("Cov"), MDelim(C_N), mp(" = "), MFrac(SIGMA_N, mi("K"))), N(" shrinking with "), mi("K"),
         N(", and NAcc depends on the hidden Session 0 budget (600 vs. 100 epochs: 22.40% vs. 11.95%).")],
        [B("→ Predictions tested (Exp 2A/2B): "), B("(1) confirmed: "), N("Base R→W 0.00% → 6.72% and FNR 10.23% → 21.50% as "),
         MSeq(mi("α"), mp(" : 0.0 → 0.9")), N(". "), B("(2) confirmed: "), N("NAcc gain of fixed "), mi("α"),
         N(" inverts at "), MSeq(mi("K"), mp("=50")), N(" (−0.25 / −0.87 pp for "), MSeq(mi("α"), mp("=0.5 / 0.7")), N(").")],
    ], max_pt=12.5)
    add_pic_fit(slide, f"{assets}/diagram_boundary_encroachment.png", 1.5, P2 + 7.8, 18.9, 8.9)
    sh["Pair 2 Diagram Placeholder"]._element.getparent().remove(sh["Pair 2 Diagram Placeholder"]._element)

    # Pair 2 Right
    h3 = cw / (4080 / 1628)
    y = P2 + 1.2
    add_pic_fit(slide, f"{assets}/exp2a_tradeoff_rw_wr.png", cx, y, cw, h3)
    sh["Exp 2A Chart Placeholder"]._element.getparent().remove(sh["Exp 2A Chart Placeholder"]._element)
    y += h3 + 0.1
    place(sh["Exp 2A W&B Badge"], 21.8, y, 18.5, 0.6)
    set_text(sh["Exp 2A W&B Badge"], [[B(f"W&B Run 2A: {RUN['2A']}")]], 10, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, color=BLUE, color_hex=BLUE_HEX)
    y += 0.7
    add_pic_fit(slide, f"{assets}/exp2b_kshot_crossover.png", cx, y, cw, h3)
    sh["Exp 2B Chart Placeholder"]._element.getparent().remove(sh["Exp 2B Chart Placeholder"]._element)
    y += h3 + 0.1
    place(sh["Exp 2B W&B Badge"], 21.8, y, 18.5, 0.6)
    set_text(sh["Exp 2B W&B Badge"], [[B(f"W&B Run 2B: {RUN['2A']}")]], 10, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, color=BLUE, color_hex=BLUE_HEX)
    y += 0.7
    place(sh["Pair 2 Takeaway Text"], 21.6, y, 19.0, P2 + PH - y - 0.1)
    put_text_fit(sh["Pair 2 Takeaway Text"], [
        [B("Key finding: "), N("at "), MSeq(mi("α"), mp("=0.5")), N(" (S8) the net shift is −164 base vs. +115 novel images (AvgAcc −0.49 pp); at "),
         MSeq(mi("α"), mp("=0.7")), N(" BAcc −4.37 pp buys NAcc +3.28 pp. NAcc gain of "), MSeq(mi("α"), mp("=0.7")),
         N(" shrinks +4.03 ("), MSeq(mi("K"), mp("=1")), N(") → +0.75 ("), MSeq(mi("K"), mp("=20")),
         N(") → −0.87 pp ("), MSeq(mi("K"), mp("=50")), N("): crossover "),
         MSeq(K_STAR, mp(" ∈ (20, 50]")), N("; AvgAcc of "), MSeq(mi("α"), mp(" ≥ 0.5")),
         N(" is below "), MSeq(mi("α"), mp("=0")), N(" at every "), mi("K"), N(".")],
    ], max_pt=11.5)

    # 5. Hàng dưới: Future Directions (OMML native) + Exp 2C (3 biểu đồ + 1 bảng native đầy đủ)
    BT, BH = 48.2, 8.0
    place(sh["Future Directions Card"], 1.2, BT, 14.4, BH)
    place(sh["Future Directions Header"], 1.2, BT, 14.4, 0.9)
    place(sh["Future Directions Body"], 1.4, BT + 1.0, 14.0, BH - 1.1)
    set_text(sh["Future Directions Header"], [[B("TWO FUTURE DIRECTIONS (FROM M3 CRITIQUE)")]], 12,
             color=WHITE, color_hex=WHITE_HEX, anchor=MSO_ANCHOR.MIDDLE)

    eq_gate = MSeq(
        ALPHA_N, mp(" = "), ALPHA_0, mp(" · clip"),
        MDelim(MSeq(MFrac(MSeq(S_MAX, mp(" − "), mi("γ")), MSeq(mp("1 − "), mi("γ"))), mp(", 0, 1"))),
        mp(" · min"), MDelim(MSeq(mp("1, "), MRad(MFrac(mp("5"), K_N)))),
    )
    eq_margin = MSeq(
        mp("cos"), MDelim(MSeq(C_BAR_N, mp(", "), C_BSTAR)), mp(" ≤ cos"),
        MDelim(MSeq(C_N, mp(", "), C_BSTAR)), mp(" + "), DELTA_MARGIN,
    )
    put_text_fit(sh["Future Directions Body"], [
        [B("1. Similarity-Gated & Sample-Aware Adaptive Calibration ("), ALPHA_N, B("):")],
        [eq_gate],
        [N("with "), MSeq(ALPHA_0, mp("=0.5")), N(", "), MSeq(mi("γ"), mp("=0.78")),
         N(" (≈ mean "), S_MAX, N(" of CIFAR-100 novel classes). Gates "), MSeq(ALPHA_N, mp(" → 0")),
         N(" on low-similarity classes and decays shrinkage as "), mi("K"), N(" grows (Exp 2C).")],
        [B("2. Margin-Preserving & Inter-Session Prototype Calibration:")],
        [N("Constrain "), eq_margin,
         N(" (or calibrate orthogonally to the nearest base confusion hyperplane) to cap Base R→W, and admit high-confidence previous novel prototypes into the anchor pool.")],
    ], max_pt=11.5)

    # Exp 2C Card: Trái = 3 biểu đồ (không lặp bảng), Phải = 1 bảng native đầy đủ Avg/New + bullets
    place(sh["Exp 2C Card"], 16.0, BT, 24.8, BH)
    place(sh["Exp 2C Header"], 16.0, BT, 24.8, 0.9)
    set_text(sh["Exp 2C Header"], [[B("EXP 2C VALIDATION: Adaptive Gate vs. Fixed TEEN (CIFAR-100 S8 + SVHN OOD)")]], 12,
             color=WHITE, color_hex=WHITE_HEX, anchor=MSO_ANCHOR.MIDDLE)
    add_pic_fit(slide, f"{assets}/exp2c_adaptive_gate.png", 16.2, BT + 1.0, 11.4, 6.1)
    sh["Exp 2C Placeholder"]._element.getparent().remove(sh["Exp 2C Placeholder"]._element)

    # Bảng native DUY NHẤT (to, rõ, đầy đủ AvgAcc / NAcc cho K=5, 20, 50, SVHN + mean α_n K5/SVHN)
    tx, tw = 27.8, 12.8
    gshape = slide.shapes.add_table(5, 6, int(tx * CM), int((BT + 1.05) * CM), int(tw * CM), int(3.2 * CM))
    tbl = gshape.table
    for j, wcm in enumerate([2.7, 2.0, 2.0, 2.0, 2.0, 2.1]):
        tbl.columns[j].width = int(wcm * CM)

    headers: List[Para] = [
        [B("Method")],
        [B("K=5\nAvg / New")],
        [B("K=20\nAvg / New")],
        [B("K=50\nAvg / New")],
        [B("SVHN\nAvg / New")],
        [B("mean "), ALPHA_N, B("\n(K5 / OOD)")],
    ]
    tbl.rows[0].height = int(0.8 * CM)
    for j, hsegs in enumerate(headers):
        set_cell(tbl.cell(0, j), hsegs, 9.0, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER,
                 RGBColor(0x1E, 0x29, 0x3B), WHITE, WHITE_HEX, bold_default=True)

    row_specs: List[Tuple[Para, str]] = [
        ([MSeq(mi("α"), mp("=0")), N(" (NCM)")], "uncalibrated"),
        ([N("TEEN "), MSeq(mi("α"), mp("=0.1"))], "fixed_0.1"),
        ([N("TEEN "), MSeq(mi("α"), mp("=0.5"))], "fixed_0.5"),
        ([B("Adaptive "), ALPHA_N], "adaptive_gate"),
    ]
    best_avg = {k: max(cif[k][key]["session_8"]["avg_acc"] for _, key in row_specs) for k in ("5", "20", "50")}
    best_svhn_avg = max(svh[key]["avg_acc_mean"] for _, key in row_specs)
    for i, (label_segs, key) in enumerate(row_specs, start=1):
        tbl.rows[i].height = int(0.6 * CM)
        is_ours = (key == "adaptive_gate")
        bg = RGBColor(0xDC, 0xFC, 0xE7) if is_ours else (RGBColor(0xF8, 0xFA, 0xFC) if i % 2 == 0 else WHITE)
        set_cell(tbl.cell(i, 0), label_segs, 9.5, PP_ALIGN.LEFT, bg, TEXT, TEXT_HEX, bold_default=is_ours)
        for j, k in enumerate(("5", "20", "50"), start=1):
            s8 = cif[k][key]["session_8"]
            is_best = abs(s8["avg_acc"] - best_avg[k]) < 1e-9
            segs = [B(f"{s8['avg_acc']:.2f}") if is_best else N(f"{s8['avg_acc']:.2f}"), N(f" / {s8['new_acc']:.2f}")]
            set_cell(tbl.cell(i, j), segs, 9.0, PP_ALIGN.CENTER, bg, TEXT, TEXT_HEX)
        sv = svh[key]
        is_best_svhn = abs(sv["avg_acc_mean"] - best_svhn_avg) < 1e-9
        sv_segs = [
            B(f"{sv['avg_acc_mean']:.2f}") if is_best_svhn else N(f"{sv['avg_acc_mean']:.2f}"),
            N(f" / {sv['new_acc_mean']:.2f}"),
        ]
        set_cell(tbl.cell(i, 4), sv_segs, 9.0, PP_ALIGN.CENTER, bg, TEXT, TEXT_HEX)
        a_k5 = cif["5"][key]["session_8"]["mean_alpha_n"]
        a_sv = sv["mean_alpha_n"]
        set_cell(tbl.cell(i, 5), [N(f"{a_k5:.3f} / {a_sv:.3f}")],
                 9.0, PP_ALIGN.CENTER, bg, TEXT, TEXT_HEX)

    cap = slide.shapes.add_textbox(int(tx * CM), int((BT + 4.28) * CM), int(tw * CM), int(0.72 * CM))
    set_text(
        cap,
        [[B("Note: "), N("Cells show AvgAcc / NAcc (%) at S8 (CIFAR-100) & 3-seed mean (SVHN). "),
          B("Bold"), N(" = highest AvgAcc per column; green row = our Adaptive "), ALPHA_N, N(".")]],
        8.5, color=RGBColor(0x33, 0x41, 0x55), color_hex="334155", space_after=0,
    )

    bullets = slide.shapes.add_textbox(int(tx * CM), int((BT + 5.02) * CM), int(tw * CM), int(2.18 * CM))
    a5 = cif["5"]["adaptive_gate"]["session_8"]["mean_alpha_n"]
    a20 = cif["20"]["adaptive_gate"]["session_8"]["mean_alpha_n"]
    a50 = cif["50"]["adaptive_gate"]["session_8"]["mean_alpha_n"]
    put_text_fit(bullets, [
        [B("• CIFAR-100: "), N("fixed "), MSeq(mi("α"), mp("=0.5")), N(" loses −0.49 / −0.80 / −0.95 pp AvgAcc at "),
         MSeq(mi("K"), mp("=5/20/50")), N("; "), B("adaptive "), ALPHA_N,
         N(" gets +0.01 / +0.18 / −0.02 pp (best at "), MSeq(mi("K"), mp("=20")), N(": 47.12%).")],
        [B("• Self-shrinking: "), N("mean "), ALPHA_N, N(f" decays {a5:.3f} → {a20:.3f} → {a50:.3f} as "),
         mi("K"), N(" grows, and 0.038 on SVHN.")],
        [B("• Honest limits: "), N("on SVHN it matches "), MSeq(mi("α"), mp("=0")),
         N(" (23.93 vs. 23.77) and forgoes +0.96–1.07 pp of fixed "), MSeq(mi("α"), mp("≥0.5")),
         N("; not yet tested on MNIST/FashionMNIST; depends on "), mi("γ"), N(".")],
    ], max_pt=10.0)

    place(sh["Exp 2C W&B Badge"], 16.2, BT + BH - 0.72, 24.4, 0.62)
    set_text(sh["Exp 2C W&B Badge"], [
        [B(f"W&B Run 2C: {RUN['2C']}  ·  wandb.ai/tghien/Intro2ML-Group05/runs/{RUN['2C']}  ·  seed 2026, "),
         MSeq(ALPHA_0, mp("=0.5")), B(", "), MSeq(mi("γ"), mp("=0.78"))]
    ], 10, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, color=BLUE, color_hex=BLUE_HEX)

    # 6. References
    place(sh["IEEE References Card"], 1.2, 56.6, 39.6, 1.8)
    place(sh["IEEE References Text"], 1.4, 56.65, 39.2, 1.7)

    # Đồng bộ bán kính bo 2 góc trên của toàn bộ 10 thanh Header khớp tuyệt đối với Card
    for card_name, hdr_name in [
        ("Method Card", "Method Card Header"),
        ("Strength 1 Card", "Strength 1 Header"),
        ("Strength 2 Card", "Strength 2 Header"),
        ("Strength 3 Card", "Strength 3 Header"),
        ("Pair 1 Left Card", "Pair 1 Left Header"),
        ("Pair 1 Right Card", "Pair 1 Right Header"),
        ("Pair 2 Left Card", "Pair 2 Left Header"),
        ("Pair 2 Right Card", "Pair 2 Right Header"),
        ("Future Directions Card", "Future Directions Header"),
        ("Exp 2C Card", "Exp 2C Header"),
    ]:
        sync_header_corners(sh[card_name], sh[hdr_name])

    prs.save(out)
    print("Saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build A2 portrait poster with native OMML math.")
    parser.add_argument("--out", type=str, default="poster/poster_Group05_TEEN.pptx")
    main(parser.parse_args().out)
