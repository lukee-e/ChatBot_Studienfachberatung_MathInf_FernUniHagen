"""
Layout-basierte PDF->Markdown-Konvertierung für tabellarisch aufgebaute
Modulhandbücher 
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf


# Sub-Section-Keywords, die in allen Modulhandbüchern konsistent auftauchen.
MODULE_SECTION_KEYWORDS = [
    r"Modulverantwortliche(?:/r)?",
    r"Lehrveranstaltung(?:\(en\))?",
    r"Detaillierter\s+Zeitaufwand",
    r"Qualifikationsziele",
    r"Inhalte",
    r"Inhaltliche\s+Voraussetzung",
    r"Formale\s+Voraussetzung",
    r"Lehr-?\s+und\s+Betreuungsformen",
    r"Lehrveranstaltungsmaterial",
    r"Anmerkung",
    r"Verwendung\s+des\s+Moduls",
    r"Prüfungsform(?:en)?",
    r"Stellenwert",
    r"Literatur",
]

COLUMN_BOUNDARY_X = 140.0    # Pixel: links vs. rechts 
LINE_CLUSTER_DY  = 15.0      # Max. Y-Abstand 
Y_MATCH_TOLERANCE = 10.0     # Keyword - Content-Matching

_MODULE_ID_RE = re.compile(r"^\d{5}$")
_KEYWORD_MATCH_RE = re.compile(
    r"^(" + "|".join(MODULE_SECTION_KEYWORDS) + r")\s*$",
    flags=re.IGNORECASE,
)


def extract_module_handbook_markdown(pdf_path: Path) -> str:
    
    doc = pymupdf.open(str(pdf_path))
    out: list[str] = []

    try:
        for page in doc:
            page_dict = page.get_text("dict")

            left_lines: list[tuple[float, float, str]] = []
            right_lines: list[tuple[float, float, str]] = []

            for block in page_dict.get("blocks", []):
                if block.get("type", 0) != 0:  # 0=text, 1=image
                    continue
                for line in block.get("lines", []):
                    bbox = line.get("bbox", (0, 0, 0, 0))
                    x0, y0 = bbox[0], bbox[1]
                    text = "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    if not text:
                        continue
                    if x0 < COLUMN_BOUNDARY_X:
                        left_lines.append((y0, x0, text))
                    else:
                        right_lines.append((y0, x0, text))

            left_lines.sort()
            clusters: list[tuple[float, str]] = []
            i = 0
            while i < len(left_lines):
                parts = [left_lines[i][2]]
                y_anchor = left_lines[i][0]
                j = i + 1
                while (
                    j < len(left_lines)
                    and left_lines[j][0] - left_lines[j - 1][0] <= LINE_CLUSTER_DY
                ):
                    parts.append(left_lines[j][2])
                    j += 1
                merged = re.sub(r"\s+", " ", " ".join(parts)).strip()
                clusters.append((y_anchor, merged))
                i = j

            # Klassifikation: Keyword / Modul-ID / Sonstiges
            keywords: list[tuple[float, str]] = []
            module_ids: list[tuple[float, str]] = []
            contents: list[tuple[float, float, str]] = []

            for y_anchor, merged in clusters:
                if _KEYWORD_MATCH_RE.match(merged):
                    keywords.append((y_anchor, merged))
                elif _MODULE_ID_RE.match(merged):
                    module_ids.append((y_anchor, merged))
                else:
                    # Linke Spalte, aber weder Keyword noch ID
                    contents.append((y_anchor, 32.8, merged))

            for y, x, t in right_lines:
                contents.append((y, x, t))

            keywords.sort()
            module_ids.sort()
            contents.sort()

            # Modul: "#### <ID> <Titel>"
            for mid_y, mid in module_ids:
                title_candidates = [
                    (c_y, c_x, c_t)
                    for c_y, c_x, c_t in contents
                    if abs(c_y - mid_y) <= 8.0
                ]
                title = ""
                if title_candidates:
                    title_candidates.sort(key=lambda b: (b[0], b[1]))
                    title = title_candidates[0][2]
                    contents = [c for c in contents if c[2] != title]
                out.append(f"#### {mid} {title}".strip())
                out.append("")

            if not keywords:
                if contents:
                    out.append("\n".join(c[2] for c in contents))
                    out.append("")
                continue

            # Zuordnung via Y-Distanz
            kw_bucket: dict[float, list[str]] = {y: [] for y, _ in keywords}
            prelude: list[str] = []
            keyword_y_sorted = [y for y, _ in keywords]

            for c_y, _, c_text in contents:
                best_kw_y = None
                for kw_y in keyword_y_sorted:
                    if kw_y <= c_y + Y_MATCH_TOLERANCE:
                        best_kw_y = kw_y
                    else:
                        break
                if best_kw_y is None:
                    prelude.append(c_text)
                else:
                    kw_bucket[best_kw_y].append(c_text)

            if prelude:
                out.append("\n".join(prelude))
                out.append("")
            for kw_y, kw_text in keywords:
                out.append(f"##### {kw_text}")
                content_lines = kw_bucket[kw_y]
                if content_lines:
                    out.append("\n".join(content_lines))
                out.append("")
    finally:
        doc.close()

    return "\n".join(out)
