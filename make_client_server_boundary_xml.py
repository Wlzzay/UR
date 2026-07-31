from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(r"E:\2026works\10\QianyiXuexi")
BASE = ROOT / "make_scheme_overview_xml.py"
source = BASE.read_text(encoding="utf-8")
exec(source.split("# full white page plate")[0], globals())

WORK = ROOT / "_work_client_server_boundary"
OUT_DIR = Path(r"E:\2026works\10\Pictures\Qianxi\VSDX")
TEMPLATE = OUT_DIR / "client_server_boundary.vsdx"
UNPACKED = WORK / "pkg"
OUT_VSDX = OUT_DIR / "client_server_boundary_with_dims.vsdx"
OUT_SVG = OUT_DIR / "client_server_boundary_with_dims.svg"
OUT_PNG = OUT_DIR / "client_server_boundary_with_dims_preview.png"
VSDX_FONT_SCALE = 0.64

CLIENT = "#1268FF"
CLIENT_DARK = "#0759D6"
SERVER = "#6B35D8"
SERVER_DARK = "#4D22C7"
GREEN = "#159020"
ORANGE = "#F05A16"
RED = "#D72B2B"
PURPLE = "#5B22E8"
PALE_BLUE = "#F8FBFF"
PALE_PURPLE = "#FCFAFF"
LIGHT_NET = "#D6DEE8"
DIM_BLUE = "#0B56C5"
DIM_PURPLE = "#5A2FC7"


def T(x, y, w, h, text, size=15, bold=False, color=BLACK, align=1, anchor="middle"):
    both_text(x, y, w, h, text, size=size, bold=bold, color=color, align=align, anchor=anchor, font="Cambria")


def rounded(x, y, w, h, line, fill="#FFFFFF", weight=1.1, rx=10):
    both_rect(x, y, w, h, fill, line, weight=weight, rounding=0.08, rx=rx)


def arrow(x1, y1, x2, y2, color=CLIENT, weight=1.35, dash=False):
    both_line(x1, y1, x2, y2, color, weight, arrow=True, dash=dash)


def seg(x1, y1, x2, y2, color=CLIENT, weight=1.1, dash=False):
    both_line(x1, y1, x2, y2, color, weight, arrow=False, dash=dash)


def conv_column(x, y, h=310, n=8, color=CLIENT, w=26):
    rounded(x, y, w, h, color, "#F9FCFF", weight=1.2, rx=8)
    pad = 14
    step = (h - 2 * pad - 11) / (n - 1)
    centers = []
    for i in range(n):
        yy = y + pad + step * i
        rounded(x + 7, yy, 12, 16, color, "#EEF6FF", weight=0.9, rx=2)
        centers.append((x + w / 2, yy + 8))
    return centers


def dense_lines(left_pts, right_pts, color=LIGHT_NET, weight=0.42):
    for i, a in enumerate(left_pts):
        for j, b in enumerate(right_pts):
            if (i + j) % 2 == 0 or len(left_pts) * len(right_pts) < 30:
                seg(a[0], a[1], b[0], b[1], color, weight)


def tiny_marker(x, y, tag, label):
    rounded(x, y, 34, 28, RED, "#FFFFFF", weight=1.0, rx=6)
    T(x + 5, y + 4, 24, 18, tag, 12, True, RED)
    if label:
        T(x + 39, y + 3, 135, 20, label, 11, False, RED, align=0, anchor="start")


def behavioral_input(x, y):
    rounded(x, y, 110, 275, CLIENT, "#FFFFFF", weight=1.25, rx=10)
    T(x + 8, y + 20, 94, 54, "Behavioral\nInput", 13, True, CLIENT)
    both_polyline([(x + 24, y + 105), (x + 45, y + 94), (x + 65, y + 108), (x + 87, y + 99)], CLIENT, 1.6)
    seg(x + 24, y + 153, x + 86, y + 153, GREEN, 1.4, dash=True)
    pts = [(x + 24, y + 225), (x + 38, y + 225), (x + 38, y + 205), (x + 54, y + 205), (x + 54, y + 225), (x + 70, y + 225), (x + 70, y + 205), (x + 86, y + 205), (x + 86, y + 225)]
    both_polyline(pts, ORANGE, 1.5)


def local_model():
    rounded(220, 145, 595, 660, CLIENT, "#FFFFFF", weight=1.25, rx=12)
    T(405, 164, 240, 30, "Local Authentication Model", 17, False, CLIENT)
    rounded(230, 207, 570, 560, CLIENT, "#FFFFFF", weight=1.15, rx=10)
    T(313, 226, 250, 26, "ModernTCN Feature Extractor", 13, True, CLIENT)
    T(647, 226, 140, 26, "Authentication Head", 13, True, CLIENT)
    seg(620, 207, 620, 767, CLIENT, 1.0, dash=True)

    labels = [
        ("Stem\nConv", 258, 277),
        ("Large-kernel\nDWConv", 328, 277),
        ("Grouped\nConv", 406, 277),
        ("GELU", 462, 292),
        ("Grouped\nConv", 522, 277),
        ("Residual\nAdd", 584, 277),
    ]
    for text, x, y in labels:
        T(x - 22, y, 70, 38, text, 10, False, BLACK)

    T(250, 318, 56, 18, "5×48", 9, False, DIM_BLUE)
    T(304, 318, 82, 18, "48×40×5", 9, False, DIM_BLUE)
    T(378, 318, 76, 18, "1920×5", 9, False, DIM_BLUE)
    T(438, 382, 78, 18, "48×40×5", 9, False, DIM_BLUE)
    T(492, 318, 82, 18, "48×40×5", 9, False, DIM_BLUE)
    T(552, 363, 86, 18, "48×40×5", 9, False, DIM_BLUE)

    c1 = conv_column(246, 334, 310, 8)
    c2 = conv_column(316, 334, 310, 8)
    c3 = conv_column(390, 334, 310, 8)
    rounded(454, 403, 18, 202, CLIENT, "#F9FCFF", weight=1.15, rx=8)
    gelu = [(463, 504)]
    c5 = conv_column(502, 334, 310, 8)
    c6 = conv_column(568, 381, 216, 5)
    dense_lines(c1, c2)
    dense_lines(c2, c3)
    dense_lines(c3, gelu)
    dense_lines(gelu, c5)
    dense_lines(c5, c6)

    # Residual shortcut
    seg(258, 619, 258, 690, CLIENT, 1.0, dash=True)
    seg(258, 690, 579, 690, CLIENT, 1.0, dash=True)
    arrow(579, 690, 579, 620, CLIENT, 1.0, dash=True)
    T(356, 708, 165, 24, "Residual shortcut", 11, False, CLIENT)

    T(646, 379, 52, 24, "Flatten", 10, False, BLACK)
    T(636, 393, 46, 18, "9600", 9, False, DIM_BLUE)
    h1 = conv_column(638, 407, 176, 5, CLIENT, 26)
    T(706, 382, 50, 20, "FC (2)", 10, False, BLACK)
    T(696, 405, 42, 18, "2", 9, False, DIM_BLUE)
    h2 = conv_column(698, 454, 60, 2, CLIENT, 34)
    T(754, 384, 70, 20, "Score (1)", 10, False, BLACK)
    T(748, 405, 42, 18, "1", 9, False, DIM_BLUE)
    rounded(754, 477, 28, 28, CLIENT, "#FFFFFF", weight=1.1, rx=6)
    dense_lines(c6, h1)
    dense_lines(h1, h2)
    seg(732, 484, 754, 491, LIGHT_NET, 0.55)
    T(782, 512, 42, 36, "(s_t)", 16, False, BLACK)
    arrow(782, 491, 838, 491, CLIENT, 1.45)


def ur_routing():
    rounded(840, 440, 60, 105, GREEN, "#FFFFFF", weight=1.2, rx=10)
    T(850, 468, 40, 44, "UR\nGate", 14, False, BLACK)

    # local accept
    seg(870, 440, 870, 282, GREEN, 1.1)
    arrow(870, 282, 905, 265, GREEN, 1.1)
    rounded(905, 226, 118, 78, GREEN, "#FFFFFF", weight=1.1, rx=8)
    T(922, 244, 84, 42, "Local Accept\nNo upload", 12, False, BLACK)

    # recheck
    arrow(900, 492, 936, 492, ORANGE, 1.25)
    rounded(936, 438, 100, 94, ORANGE, "#FFFFFF", weight=1.1, rx=8)
    T(956, 466, 60, 42, "UR\nRecheck", 12, False, BLACK)
    T(954, 390, 155, 24, "only uncertain samples", 12, False, ORANGE)
    arrow(1036, 492, 1074, 492, ORANGE, 1.25)
    rounded(1074, 438, 96, 94, ORANGE, "#FFFFFF", weight=1.1, rx=8)
    T(1090, 466, 64, 42, "CKKS\nEncrypt", 12, False, BLACK)
    T(1172, 442, 70, 42, "encrypted\nupload", 11, False, PURPLE)
    arrow(1170, 492, 1274, 492, PURPLE, 1.3)

    # local reject
    seg(870, 545, 870, 680, RED, 1.1)
    arrow(870, 680, 902, 688, RED, 1.1)
    rounded(902, 648, 106, 80, RED, "#FFFFFF", weight=1.1, rx=8)
    T(918, 668, 74, 40, "Local Reject\nNo upload", 12, False, BLACK)

    # decrypt, only connected by return line
    rounded(905, 780, 104, 80, CLIENT, "#FFFFFF", weight=1.1, rx=8)
    T(922, 800, 70, 42, "Decrypt &\nDecision", 13, False, BLACK)


def server_head():
    rounded(1262, 8, 402, 918, SERVER, "#FFFFFF", weight=1.05, rx=10)
    T(1336, 30, 260, 38, "Authentication Server", 23, False, SERVER_DARK)
    tiny_marker(1492, 158, "T2", "Curious server")
    T(1348, 220, 235, 28, "Shared Encrypted Recheck Head", 14, False, SERVER_DARK)

    xs = [1318, 1396, 1468, 1535, 1603]
    labels = ["Ciphertext\nInput", "FC1", "Square", "FC2", "Encrypted\nLogit"]
    for x, lab in zip(xs, labels):
        T(x - 35, 274, 70, 46, lab, 10, False, BLACK)

    T(1266, 336, 38, 18, "728", 10, False, DIM_PURPLE)
    T(1374, 354, 46, 18, "32", 9, False, DIM_PURPLE)
    T(1446, 354, 46, 18, "32", 9, False, DIM_PURPLE)
    T(1513, 455, 46, 18, "1", 9, False, DIM_PURPLE)
    T(1582, 455, 46, 18, "1", 9, False, DIM_PURPLE)

    inp = conv_column(1306, 326, 350, 8, SERVER, 26)
    fc1 = conv_column(1382, 372, 236, 5, SERVER, 30)
    sq = conv_column(1454, 372, 236, 5, SERVER, 30)
    rounded(1524, 477, 24, 28, SERVER, "#FFFFFF", weight=1.1, rx=5)
    fc2 = [(1536, 491)]
    rounded(1593, 477, 24, 28, SERVER, "#FFFFFF", weight=1.1, rx=5)
    logit = [(1605, 491)]
    dense_lines(inp, fc1, "#DFD7F6", 0.45)
    dense_lines(fc1, sq, "#DFD7F6", 0.45)
    dense_lines(sq, fc2, "#DFD7F6", 0.45)
    seg(1548, 491, 1593, 491, SERVER, 1.0, dash=True)
    # Encrypted logit return to client
    seg(1605, 505, 1605, 824, PURPLE, 1.25, dash=True)
    seg(1605, 824, 1045, 824, PURPLE, 1.25, dash=True)
    arrow(1045, 824, 1009, 824, PURPLE, 1.25, dash=True)
    T(1220, 802, 210, 22, "encrypted result return", 11, False, PURPLE)


def build_drawing():
    both_rect(0, 0, W_PX, H_PX, "#FFFFFF", "#FFFFFF", weight=0.1, rounding=0.0, rx=0)

    # Corrected system boundaries.
    rounded(18, 72, 1246, 852, CLIENT, "#FFFFFF", weight=1.0, rx=12)
    T(498, 14, 130, 46, "Client", 28, False, CLIENT_DARK)

    behavioral_input(58, 333)
    T(84, 614, 58, 20, "5×144", 10, False, DIM_BLUE)
    tiny_marker(175, 451, "T1", "")
    arrow(168, 484, 224, 484, CLIENT, 1.45)
    local_model()
    ur_routing()
    server_head()


def build_vsdx():
    if UNPACKED.exists():
        shutil.rmtree(UNPACKED)
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TEMPLATE, "r") as z:
        z.extractall(UNPACKED)

    pages_xml = UNPACKED / "visio" / "pages" / "pages.xml"
    tree = ET.parse(pages_xml)
    root = tree.getroot()
    ns = {"v": VISIO_NS}
    ps = root.find(".//v:PageSheet", ns)
    for name, value in [("PageWidth", PAGE_W), ("PageHeight", PAGE_H)]:
        c = ps.find(f"v:Cell[@N='{name}']", ns)
        c.set("V", str(value))
    tree.write(pages_xml, encoding="utf-8", xml_declaration=True)

    page_root = ET.Element(
        f"{{{VISIO_NS}}}PageContents",
        {f"{{http://www.w3.org/XML/1998/namespace}}space": "preserve"},
    )
    page_root.append(v.shapes)
    ET.ElementTree(page_root).write(UNPACKED / "visio" / "pages" / "page1.xml", encoding="utf-8", xml_declaration=True)

    if OUT_VSDX.exists():
        OUT_VSDX.unlink()
    with zipfile.ZipFile(OUT_VSDX, "w", zipfile.ZIP_DEFLATED) as z:
        for path in UNPACKED.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(UNPACKED).as_posix())


def build_preview():
    s.write(OUT_SVG)
    inkscape = Path(r"D:\software\Inkscape\bin\inkscape.com")
    if inkscape.exists():
        subprocess.run(
            [str(inkscape), str(OUT_SVG), "--export-type=png", f"--export-filename={OUT_PNG}", "--export-width=1672", "--export-height=941"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    build_drawing()
    build_vsdx()
    build_preview()
    print(OUT_VSDX)
    print(OUT_SVG)
    print(OUT_PNG)
