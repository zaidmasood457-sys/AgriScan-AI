"""PDF reports (ReportLab): poori history ki report aur ek scan ki diagnosis report."""
import io
import os
from collections import Counter
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
                                KeepTogether)

GREEN = colors.HexColor("#15803d")
DARK = colors.HexColor("#0f2a1d")
LIGHT = colors.HexColor("#f0f7f2")
GREY = colors.HexColor("#6b7280")
LINE = colors.HexColor("#d9e3dc")
STATUS_COLOR = {"healthy": colors.HexColor("#16a34a"), "diseased": colors.HexColor("#dc2626"),
                "uncertain": colors.HexColor("#d97706")}

_ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=_ss["Title"], fontSize=20, textColor=DARK, alignment=0, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=_ss["Normal"], fontSize=9.5, textColor=GREY, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=_ss["Heading2"], fontSize=13, textColor=GREEN, spaceBefore=12, spaceAfter=6)
BODY = ParagraphStyle("BODY", parent=_ss["Normal"], fontSize=10, leading=14)
SMALL = ParagraphStyle("SMALL", parent=_ss["Normal"], fontSize=8.5, leading=11)
CELL = ParagraphStyle("CELL", parent=_ss["Normal"], fontSize=8.5, leading=10.5)
NOTE = ParagraphStyle("NOTE", parent=_ss["Normal"], fontSize=8, leading=10, textColor=GREY)


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.05 * cm, "AI Plant Disease Detection  |  ESP32-CAM + Deep Learning")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _doc(buf, title):
    return SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                             topMargin=1.6 * cm, bottomMargin=2 * cm, title=title, author="AI Plant Disease Detection")


def _img(path, w, h):
    if path and os.path.exists(path):
        try:
            return RLImage(path, width=w, height=h, kind="proportional")
        except Exception:
            pass
    return Paragraph("-", CELL)


def _kpi_table(pairs):
    cells = [[Paragraph(f"<font size=17 color='{c}'><b>{v}</b></font><br/><font size=8 color='#6b7280'>{k}</font>",
                        BODY) for k, v, c in pairs]]
    t = Table(cells, colWidths=[(A4[0] - 3.6 * cm) / len(pairs)] * len(pairs))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                           ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
    return t


def history_report(items, filters, capture_dir, model_meta=None, feedback=None):
    buf = io.BytesIO()
    doc = _doc(buf, "Plant Scan Report")
    story = [Paragraph("Plant Disease Scan Report", H1),
             Paragraph(f"Generated {datetime.now().strftime('%d %b %Y, %I:%M %p')}", SUB)]

    active = [f"{k}: <b>{_esc(v)}</b>" for k, v in filters.items() if v]
    story.append(Paragraph("Filters: " + (", ".join(active) if active else "none (all scans)"), SMALL))
    if len(items) >= 500:
        story.append(Paragraph("Showing the latest 500 scans that match the filters.", NOTE))
    story.append(Spacer(1, 8))

    st = Counter(i["status"] for i in items)
    story.append(_kpi_table([("Total scans", len(items), "#0f2a1d"), ("Healthy", st["healthy"], "#16a34a"),
                             ("Diseased", st["diseased"], "#dc2626"), ("Uncertain", st["uncertain"], "#d97706")]))

    if items:
        story.append(Paragraph("Summary by crop", H2))
        crops = Counter(i["plant"] for i in items)
        rows = [["Crop", "Scans", "Healthy", "Diseased", "Uncertain"]]
        for c, n in crops.most_common():
            sub = Counter(i["status"] for i in items if i["plant"] == c)
            rows.append([c, n, sub["healthy"], sub["diseased"], sub["uncertain"]])
        t = Table(rows, colWidths=[6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm], repeatRows=1)
        t.setStyle(_grid_style())
        story.append(t)

        dis = Counter(f"{i['plant']} – {i['disease']}" for i in items if i["status"] == "diseased")
        if dis:
            story.append(Paragraph("Most detected diseases", H2))
            rows = [["#", "Disease", "Count"]] + [[k + 1, n, c] for k, (n, c) in enumerate(dis.most_common(10))]
            t = Table(rows, colWidths=[1 * cm, 12.4 * cm, 3 * cm], repeatRows=1)
            t.setStyle(_grid_style())
            story.append(t)

        story.append(Paragraph("Scan details", H2))
        rows = [["Photo", "Date / time", "Crop", "Result", "Confidence", "Status"]]
        for i in items:
            color = STATUS_COLOR[i["status"]].hexval().replace("0x", "#")
            rows.append([_img(os.path.join(capture_dir, i["image_file"]), 1.6 * cm, 1.2 * cm),
                         Paragraph(_esc(i["timestamp"]), CELL), Paragraph(_esc(i["plant"]), CELL),
                         Paragraph(_esc(i["disease"]), CELL), f"{i['confidence'] * 100:.1f}%",
                         Paragraph(f"<font color='{color}'><b>{i['status'].upper()}</b></font>", CELL)])
        t = Table(rows, colWidths=[2 * cm, 3.2 * cm, 2.8 * cm, 4.6 * cm, 2 * cm, 2.2 * cm], repeatRows=1)
        t.setStyle(_grid_style(valign="MIDDLE"))
        story.append(t)
    else:
        story.append(Spacer(1, 14))
        story.append(Paragraph("No scans match these filters.", BODY))

    story.append(Spacer(1, 14))
    if feedback and feedback.get("verified"):
        story.append(Paragraph(
            f"Field validation: {feedback['verified']} scans verified by users, "
            f"{feedback['correct']} correct, {feedback['wrong']} wrong "
            f"(<b>{feedback['accuracy'] * 100:.1f}%</b> verified accuracy).", SMALL))
        story.append(Spacer(1, 4))
    if model_meta:
        story.append(Paragraph(f"AI model: {model_meta.get('classes')} classes across {model_meta.get('crops')} crops.", NOTE))
    story.append(Paragraph("AI results are decision support only. Confirm serious cases with an agriculture expert.", NOTE))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def _grid_style(valign="TOP"):
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), valign),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])


def scan_report(d, capture_dir, note="", heatmap_file=None):
    buf = io.BytesIO()
    doc = _doc(buf, f"Diagnosis #{d['id']}")
    info = d.get("info", {})
    color = STATUS_COLOR[d["status"]].hexval().replace("0x", "#")
    story = [Paragraph("Plant Diagnosis Report", H1),
             Paragraph(f"Scan #{d['id']}  •  {_esc(d['timestamp'])}  •  Device: {_esc(d['device_id'])}", SUB)]

    result = [Paragraph(f"<font size=9 color='#6b7280'>{_esc(d['plant'])}</font>", BODY),
              Paragraph(f"<font size=18><b>{_esc(d['disease'])}</b></font>", ParagraphStyle("r", leading=22)),
              Spacer(1, 4),
              Paragraph(f"<font color='{color}'><b>{d['status'].upper()}</b></font>  •  "
                        f"Confidence <b>{d['confidence'] * 100:.1f}%</b>", BODY),
              Spacer(1, 6)]
    if d["status"] == "uncertain":
        result.append(Paragraph("Low confidence: retake the photo with a single leaf on a plain background in good light.", SMALL))
    if info.get("type"):
        result.append(Paragraph(f"Type: <b>{_esc(info['type'])}</b>  •  Severity: <b>{_esc(info.get('severity', '-'))}</b>", BODY))
    if d.get("crop_filter"):
        result.append(Paragraph(f"Field crop selected: <b>{_esc(d['crop_filter'])}</b>", SMALL))
    if d.get("feedback") == "correct":
        result.append(Paragraph("<font color='#16a34a'><b>Verified correct by user</b></font>", SMALL))
    elif d.get("feedback") == "wrong":
        result.append(Paragraph(f"<font color='#dc2626'><b>Marked wrong by user</b></font>, correct: "
                                f"<b>{_esc(d.get('corrected_display') or '-')}</b>", SMALL))
    result.append(Spacer(1, 8))
    result.append(Paragraph("<b>Top 3 predictions</b>", SMALL))
    for t in d["top3"]:
        result.append(Paragraph(f"{_esc(t['plant'])} – {_esc(t['disease'])}: {t['confidence'] * 100:.1f}%", SMALL))

    head = Table([[_img(os.path.join(capture_dir, d["image_file"]), 7 * cm, 5.6 * cm), result]],
                 colWidths=[7.6 * cm, 9.8 * cm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                              ("BOX", (0, 0), (-1, -1), 0.5, LINE), ("TOPPADDING", (0, 0), (-1, -1), 10),
                              ("LEFTPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story += [head, Spacer(1, 6)]

    if heatmap_file and os.path.exists(os.path.join(capture_dir, heatmap_file)):
        cam = Table([[_img(os.path.join(capture_dir, heatmap_file), 7 * cm, 5.6 * cm),
                      [Paragraph("<b>AI focus (Grad-CAM)</b>", BODY), Spacer(1, 4),
                       Paragraph("Red/yellow areas show the parts of the leaf the AI model relied on most for this "
                                 "diagnosis. Blue areas had little influence. This makes the AI decision explainable "
                                 "and helps confirm that the model looked at the symptoms, not the background.", SMALL)]]],
                    colWidths=[7.6 * cm, 9.8 * cm])
        cam.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                                 ("TOPPADDING", (0, 0), (-1, -1), 10), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
        story += [cam, Spacer(1, 6)]

    if info:
        story.append(Paragraph("About this condition", H2))
        story.append(Paragraph(f"<b>Cause:</b> {_esc(info.get('cause', '-'))}", BODY))
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Symptoms:</b> {_esc(info.get('symptoms', '-'))}", BODY))
        for title, key in [("Recommended treatment", "treatment"), ("Prevention", "prevention")]:
            block = [Paragraph(title, H2)] + [Paragraph(f"•&nbsp;&nbsp;{_esc(x)}", BODY) for x in info.get(key, [])]
            story.append(KeepTogether(block))

    story.append(Spacer(1, 16))
    story.append(Paragraph(_esc(note or "AI results are decision support only."), NOTE))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
