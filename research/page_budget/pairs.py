"""Frozen human questions for the bilingual document test, never a training input."""

from hashlib import sha256
from pathlib import Path
import math

import fitz
import numpy as np
from PIL import Image

DIGEST = "78fa3d67468a544ef39e56a4d5f1721c6976c9c786996b4f1954fecd4730b3f4"
USER = Path("../ImagizedLanguageModel/artifacts/puro_2b_sources/puro-2b-v2.pdf")
ROWS = [
    [
        6,
        1,
        "Total Active GPU-h",
        "总计栏下的 Active GPU-h",
        "Puro-2B (UD)",
        "Puro-2B (CMA)",
        "14,262",
        "22,514",
    ],
    [9, 2, "TDP in watts", "TDP（瓦）", "A100 SXM4", "H200 SXM5", "400", "700"],
    [21, 4, "GSM8K", "GSM8K", "Qwen2-1.5B", "Qwen2.5-1.5B", "59.82", "67.70"],
    [22, 5, "Avg", "Avg", "Qwen2-1.5B", "Qwen2.5-1.5B", "60.54", "65.53"],
    [38, 6, "RMB/GPU-hour", "RMB/GPU-hour", "H200", "H100", "27.23", "22.12"],
    [39, 7, "GPU-hours", "GPU-hours", "Qwen2-1.5B", "Qwen2.5-1.5B", "25,939", "66,700"],
    [40, 8, "TFLOP/s/GPU", "TFLOP/s/GPU", "Phase 1", "Phase 2", "238", "192"],
    [44, 11, "Steps", "Steps", "0.17B", "0.33B", "1700", "3100"],
    [47, 13, "C-only", "C-only", "Run 1", "Run 2", "138", "160"],
    [
        48,
        16,
        "Supervised tokens in millions",
        "Supervised tokens（百万）",
        "General",
        "Mathematics",
        "37.01",
        "20.56",
    ],
    [49, 17, "CMA", "CMA", "GSM8K", "MATH", "59.23", "26.18"],
    [
        53,
        18,
        "Total GPU-h",
        "Total GPU-h",
        "Puro-2B-UD-Phase2-1of16",
        "Puro-2B-UD-Phase2-1of8",
        "7,041",
        "8,073",
    ],
    [
        55,
        20,
        "Tokens in billions",
        "Tokens（十亿）",
        "Remaining Phase 2 range",
        "Phase 2 component pool",
        "916.13",
        "938.06",
    ],
    [
        57,
        22,
        "P2 tokens in billions",
        "P2 tokens（十亿）",
        "FineWeb-Edu-CN",
        "FineWeb-Edu-Chinese V2.2",
        "34.79",
        "28.11",
    ],
    [62, 23, "CMMLU", "CMMLU", "ArXiv", "AutoMathText", "30.53", "30.47"],
    [
        63,
        24,
        "Overall avg",
        "Overall avg",
        "MegaMath-Code",
        "MegaMath-Web-Pro",
        "34.46",
        "34.34",
    ],
]


def article(path=USER):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Use the exact Puro-2B v2 PDF")
    return fitz.open(stream=raw, filetype="pdf")


def prompt(row, language, j):
    number, table, en, zh, a, b, *_ = row
    assert j in (0, 1)
    if language == "en":
        return f"In Table {table}, what value is printed for {(a,b)[j]} in the {en} column? Return just the number as printed, without units."
    if language == "zh":
        return f"表{table}中，{(a,b)[j]} 这一行在 {zh} 列的数值是多少？只回答表中的数字，保留原精度，省略单位。"
    raise ValueError(language)


def raster(page):
    p = page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB, alpha=False)
    return Image.frombytes("RGB", (p.width, p.height), p.samples)


def centers(page, row):
    # Locate answers only in corpus preparation. Page numbers 40, 62,
    # 63 contain other instances, so use the documented pair of rows.
    r = []
    for s in row[-2:]:
        units = {48: "M", 55: "B", 57: "B"}
        hits = page.search_for(s + units.get(row[0], ""))
        r.append(hits[-1 if row[0] == 40 else 0] * page.rotation_matrix)
    left = min(i.x0 for i in r)
    right = max(i.x1 for i in r)
    # The factor of two converts PDF points to 144-dpi pixels.
    x, y = math.floor(left * 2) - 1, math.ceil(right * 2)
    first, second = [round(i.y0 + i.y1) for i in r]
    h = min(second - first, round(min(i.height for i in r) * 2))
    assert h >= 14 and y - x > 16
    # Keep the horizontal rule above Table 2, the shading on Table 5,
    # and each tightly kerned unit with its numeral.
    return [(x - 1, m - h // 2 + 2, y + 2, m - h // 2 + h) for m in [first, second]]


def swap(im, boxes):
    (x, t, r, u), (x2, v, r2, w) = boxes
    assert (
        (x, r, u - t) == (x2, r2, w - v)
        and 0 <= t < u <= v < w <= im.height
        and 0 <= x < r <= im.width
    )
    a = np.array(im, copy=True)
    b = a.copy()
    a[t:u, x:r] = b[v:w, x:r]
    a[v:w, x:r] = b[t:u, x:r]
    return Image.fromarray(a)
