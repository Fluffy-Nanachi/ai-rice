from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.graphics.charts.piecharts import Pie
from pathlib import Path
from datetime import datetime
import csv
import os

# -------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPORT_ROOT = APP_DIR / "reports"
PDF_DIR = REPORT_ROOT / "scans"
CSV_DIR = REPORT_ROOT / "csvScans"

PDF_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)

PAGE_W, PAGE_H = A4
MARGIN = 72  # 1 inch
LEFT = MARGIN
RIGHT = PAGE_W - MARGIN
TOP = PAGE_H - MARGIN
BOTTOM = MARGIN
LINE = 16

COLORS = {
    "Healthy": colors.HexColor("#4CAF50"),
    "BrownSpot": colors.HexColor("#795548"),
    "Hispa": colors.HexColor("#FF9800"),
    "LeafBlast": colors.HexColor("#F44336"),
}

DISCLAIMER = (
    "Disclaimer: This report is generated using AI-based visual analysis "
    "and is intended for advisory purposes only."
)

# -------------------------------------------------
def ensure_space(c, y, needed):
    if y - needed < BOTTOM + 30:
        draw_footer(c)
        c.showPage()
        return TOP
    return y

def divider(c, y):
    c.setStrokeColor(colors.lightgrey)
    c.setLineWidth(0.8)
    c.line(LEFT, y, RIGHT, y)

def draw_footer(c):
    c.setFont("Helvetica-Oblique", 8.5)
    c.setFillColor(colors.grey)
    c.drawCentredString(PAGE_W / 2, BOTTOM - 18, DISCLAIMER)

    page_num = c.getPageNumber()
    c.drawCentredString(
        PAGE_W / 2,
        BOTTOM - 32,
        f"Page {page_num}"
    )
    c.setFillColor(colors.black)

# -------------------------------------------------
def draw_pie(c, summary, y):
    drawing = Drawing(260, 260)
    pie = Pie()
    pie.x = 50
    pie.y = 30
    pie.width = 180
    pie.height = 180
    pie.data = list(summary["distribution"].values())
    pie.labels = None

    for i, k in enumerate(summary["distribution"].keys()):
        pie.slices[i].fillColor = COLORS.get(k, colors.grey)

    drawing.add(pie)
    drawing.drawOn(c, LEFT, y - 260)

    # Legend
    ly = y - 20
    c.setFont("Helvetica", 11)
    for k, v in summary["distribution"].items():
        c.setFillColor(COLORS.get(k))
        c.rect(LEFT + 260, ly - 8, 10, 10, fill=1, stroke=0)
        c.setFillColor(colors.black)
        c.drawString(LEFT + 275, ly, f"{k}: {v}%")
        ly -= LINE

    return y - 260

# -------------------------------------------------
def save_csv(summary, filename):
    path = CSV_DIR / filename.replace(".pdf", ".csv")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Farm Health Index", summary["farm_health"]])
        writer.writerow(["Status", summary["status"]])
        writer.writerow(["Dominant Disease", summary["dominant_disease"]])
        writer.writerow(["Samples Analyzed", summary["total_samples"]])
        writer.writerow([])

        writer.writerow(["Disease", "Percentage"])
        for k, v in summary["distribution"].items():
            writer.writerow([k, v])

    return path

# -------------------------------------------------
def create(summary):
    now = datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H-%M")
    filename = f"Field_Report_{stamp}.pdf"
    path = PDF_DIR / filename

    save_csv(summary, filename)

    c = canvas.Canvas(str(path), pagesize=A4)
    y = TOP

    # ===== HEADER =====
    c.setFont("Helvetica-Bold", 24)
    c.drawString(LEFT, y, "AGRIVISION AI")
    y -= 32
    c.setFont("Helvetica", 13)
    c.drawString(LEFT, y, "Field Health Assessment Report")

    c.setFont("Helvetica", 10)
    c.drawRightString(RIGHT, TOP, now.strftime("%A, %d %B %Y"))
    c.drawRightString(RIGHT, TOP - 14, now.strftime("%I:%M %p"))

    y -= 28
    divider(c, y)
    y -= 30

    # ===== SUMMARY =====
    c.setFont("Helvetica-Bold", 14)
    c.drawString(LEFT, y, "Summary")
    y -= 24

    c.setFont("Helvetica", 11)
    for line in [
        f"Farm Health Index: {summary['farm_health']}%",
        f"Overall Status: {summary['status']}",
        f"Dominant Disease: {summary['dominant_disease']}",
        f"Samples Analyzed: {summary['total_samples']}",
    ]:
        y = ensure_space(c, y, 20)
        c.drawString(LEFT, y, line)
        y -= LINE

    y -= 12
    divider(c, y)
    y -= 28

    # ===== DISTRIBUTION =====
    y = ensure_space(c, y, 280)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(LEFT, y, "Disease Distribution")
    y -= 20
    y = draw_pie(c, summary, y)

    y -= 20
    divider(c, y)
    y -= 30

    # ===== TREND =====
    y = ensure_space(c, y, 160)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(LEFT, y, "Trend Analysis")
    y -= 24

    c.setFont("Helvetica", 11)
    trend = summary.get("trend")
    if trend:
        arrow = "↑" if trend["health_change"] > 0 else "↓" if trend["health_change"] < 0 else "→"
        c.drawString(
            LEFT, y,
            f"Farm Health Change: {trend['health_change']:+.1f}% ({trend['health_trend']} {arrow})"
        )
        y -= LINE * 2
        c.drawString(LEFT, y, "Disease Changes Since Last Scan:")
        y -= LINE
        for k, v in trend["disease_changes"].items():
            y = ensure_space(c, y, 20)
            c.drawString(LEFT + 20, y, f"{k}: {v:+.1f}%")
            y -= LINE
    else:
        c.drawString(LEFT, y, "No previous scan available.")
        y -= LINE

    y -= 12
    divider(c, y)
    y -= 28

    # ===== RECOMMENDATIONS =====
    rec = summary["recommendations"]
    c.setFont("Helvetica-Bold", 14)
    c.drawString(LEFT, y, "Recommendations")
    y -= 24

    c.setFont("Helvetica-Bold", 12)
    c.drawString(LEFT, y, "Immediate Actions")
    y -= LINE
    c.setFont("Helvetica", 11)
    for r in rec["immediate"]:
        y = ensure_space(c, y, 20)
        c.drawString(LEFT + 15, y, f"• {r}")
        y -= LINE

    y -= 12
    c.setFont("Helvetica-Bold", 12)
    c.drawString(LEFT, y, "Farm Management Advice")
    y -= LINE
    c.setFont("Helvetica", 11)
    for r in rec["management"]:
        y = ensure_space(c, y, 20)
        c.drawString(LEFT + 15, y, f"• {r}")
        y -= LINE

    y -= 12
    c.setFont("Helvetica-Bold", 12)
    c.drawString(LEFT, y, "Expected Benefit")
    y -= LINE
    c.setFont("Helvetica", 11)
    c.drawString(LEFT + 15, y, rec["benefit"])

    draw_footer(c)
    c.save()

    try:
        os.startfile(path)
    except Exception:
        pass

    return path
