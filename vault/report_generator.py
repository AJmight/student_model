from datetime import datetime
from pathlib import Path

from fpdf import FPDF


REPORTS_DIR = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

RECOMMENDATIONS = {
    "High LD Risk": "Refer for LD screening and schedule one-on-one academic support.",
    "General At-Risk": "Provide study skills coaching, counselling check-in, and attendance follow-up.",
    "Stable": "Continue routine monitoring and encourage current support habits.",
}


def recommended_action(risk):
    return RECOMMENDATIONS.get(str(risk), "Review the student's profile and assign appropriate support.")


def _risk_color(risk):
    if risk == "High LD Risk":
        return 220, 38, 38
    if risk == "General At-Risk":
        return 249, 115, 22
    if risk == "Stable":
        return 22, 163, 74
    return 107, 114, 128


def _dropout_color(dropout_risk):
    value = str(dropout_risk).strip().lower()
    if value in {"yes", "high", "at risk", "1", "true"}:
        return 185, 28, 28
    if value in {"no", "low", "0", "false"}:
        return 4, 120, 87
    return 107, 114, 128


def _score_color(score):
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 107, 114, 128
    if value >= 75:
        return 22, 163, 74
    if value >= 50:
        return 249, 115, 22
    return 220, 38, 38


def _score_band(score):
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "Unknown"
    if value >= 75:
        return "75-100"
    if value >= 50:
        return "50-74"
    return "0-49"


def _draw_bar_chart(pdf, title, counts, colors, x, y, width, height):
    pdf.set_xy(x, y)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(width, 7, title, ln=1)
    max_count = max(counts.values()) if counts else 1
    max_count = max(max_count, 1)
    bar_area_width = width - 42
    row_y = y + 10
    pdf.set_font("Arial", "", 8)
    for label, count in counts.items():
        color = colors.get(label, (107, 114, 128))
        pdf.set_xy(x, row_y)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(38, 5, str(label)[:18])
        pdf.set_fill_color(*color)
        bar_width = (count / max_count) * bar_area_width
        pdf.rect(x + 40, row_y + 0.8, max(bar_width, 1 if count else 0), 3.8, "F")
        pdf.set_xy(x + 42 + bar_area_width, row_y)
        pdf.cell(12, 5, str(count), align="R")
        row_y += 6
        if row_y > y + height:
            break
    pdf.set_text_color(0, 0, 0)


def _draw_score_strip(pdf, results, x, y, width):
    scores = []
    for result in results:
        try:
            scores.append(float(result.get("predicted_exam_score", 0)))
        except (TypeError, ValueError):
            pass
    if not scores:
        return

    pdf.set_xy(x, y)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(width, 7, "Marks Overview", ln=1)
    min_score = min(scores)
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    metrics = (("Lowest", min_score), ("Average", avg_score), ("Highest", max_score))
    card_width = width / 3 - 3
    for index, (label, value) in enumerate(metrics):
        card_x = x + index * (card_width + 4)
        pdf.set_fill_color(*_score_color(value))
        pdf.rect(card_x, y + 11, card_width, 18, "F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(card_x, y + 13)
        pdf.set_font("Arial", "", 8)
        pdf.cell(card_width, 5, label, align="C")
        pdf.set_xy(card_x, y + 19)
        pdf.set_font("Arial", "B", 13)
        pdf.cell(card_width, 6, f"{value:.1f}", align="C")
    pdf.set_text_color(0, 0, 0)


def generate_report(student_id, student_name, level, prediction, output_dir=None):
    output_dir = Path(output_dir) if output_dir else REPORTS_DIR
    output_dir.mkdir(exist_ok=True, parents=True)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Student Success Prediction Report", ln=1, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Student ID: {student_id}", ln=1)
    pdf.cell(0, 8, f"Student Name: {student_name}", ln=1)
    pdf.cell(0, 8, f"Education Level: {level}", ln=1)
    pdf.cell(0, 8, f"Generated: {datetime.now():%Y-%m-%d %H:%M}", ln=1)
    pdf.ln(5)

    risk = prediction.get("ld_risk", "Unknown")
    r, g, b = _risk_color(risk)
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, f"LD Risk: {risk}", ln=1, fill=True)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "", 11)
    dropout = prediction.get("dropout_risk", "Unknown")
    score = prediction.get("predicted_exam_score", 0)
    pdf.cell(0, 8, f"Dropout Risk: {dropout}", ln=1)
    pdf.cell(0, 8, f"Predicted Exam Score: {score}", ln=1)
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Tracking Snapshot", ln=1)
    y = pdf.get_y()
    cards = (
        ("LD", risk, _risk_color(risk)),
        ("Dropout", dropout, _dropout_color(dropout)),
        ("Marks", str(score), _score_color(score)),
    )
    for index, (label, value, color) in enumerate(cards):
        x = 10 + index * 63
        pdf.set_fill_color(*color)
        pdf.rect(x, y, 58, 20, "F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(x, y + 3)
        pdf.set_font("Arial", "", 8)
        pdf.cell(58, 5, label, align="C")
        pdf.set_xy(x, y + 10)
        pdf.set_font("Arial", "B", 10)
        pdf.cell(58, 6, str(value)[:20], align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.set_y(y + 26)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Recommended Action", ln=1)
    pdf.set_font("Arial", "", 11)
    pdf.multi_cell(0, 7, recommended_action(risk))

    safe_id = "".join(char for char in str(student_id) if char.isalnum() or char in "-_")
    output_path = output_dir / f"{safe_id}_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    pdf.output(str(output_path))
    return output_path


def generate_batch_summary(results, level, output_path=None, title="Student Success Batch Dashboard"):
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True, parents=True)
    else:
        output_path = REPORTS_DIR / f"batch_summary_{datetime.now():%Y%m%d_%H%M%S}.pdf"

    pdf = FPDF(orientation="L")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=12)

    generated_at = datetime.now()
    pdf.set_font("Arial", "B", 18)
    pdf.set_text_color(30, 64, 175)
    pdf.cell(0, 10, title, ln=1, align="C")
    pdf.set_font("Arial", "", 11)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(
        0,
        8,
        f"Level: {level} | Date: {generated_at:%Y-%m-%d %H:%M} | Students: {len(results)}",
        ln=1,
    )
    pdf.ln(3)

    ld_counts = {"High LD Risk": 0, "General At-Risk": 0, "Stable": 0, "Other": 0}
    dropout_counts = {"Yes": 0, "No": 0, "Other": 0}
    score_counts = {"0-49": 0, "50-74": 0, "75-100": 0, "Unknown": 0}
    for result in results:
        risk = result.get("ld_risk", "Other")
        if risk in ld_counts:
            ld_counts[risk] += 1
        else:
            ld_counts["Other"] += 1

        dropout = str(result.get("dropout_risk", "Other")).strip()
        dropout_key = "Yes" if dropout.lower() in {"yes", "high", "at risk", "1", "true"} else "No" if dropout.lower() in {"no", "low", "0", "false"} else "Other"
        dropout_counts[dropout_key] += 1
        score_counts[_score_band(result.get("predicted_exam_score"))] += 1

    _draw_bar_chart(
        pdf,
        "LD Risk Distribution",
        ld_counts,
        {
            "High LD Risk": _risk_color("High LD Risk"),
            "General At-Risk": _risk_color("General At-Risk"),
            "Stable": _risk_color("Stable"),
            "Other": (107, 114, 128),
        },
        12,
        34,
        84,
        42,
    )
    _draw_bar_chart(
        pdf,
        "Dropout Risk",
        dropout_counts,
        {"Yes": (185, 28, 28), "No": (4, 120, 87), "Other": (107, 114, 128)},
        105,
        34,
        76,
        42,
    )
    _draw_bar_chart(
        pdf,
        "Predicted Marks Bands",
        score_counts,
        {"0-49": (220, 38, 38), "50-74": (249, 115, 22), "75-100": (22, 163, 74), "Unknown": (107, 114, 128)},
        190,
        34,
        76,
        42,
    )
    _draw_score_strip(pdf, results, 12, 78, 254)

    pdf.set_y(114)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Student Tracking Table", ln=1)

    widths = [27, 42, 33, 30, 24, 105, 24]
    headers = ["ID", "Name", "LD Risk", "Dropout", "Score", "Recommendation", "Fixes"]
    pdf.set_font("Arial", "B", 10)
    pdf.set_fill_color(30, 64, 175)
    pdf.set_text_color(255, 255, 255)
    for header, width in zip(headers, widths):
        pdf.cell(width, 8, header, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Arial", "", 9)
    for result in results:
        if pdf.get_y() > 188:
            pdf.add_page()
            pdf.set_font("Arial", "B", 10)
            pdf.set_fill_color(30, 64, 175)
            pdf.set_text_color(255, 255, 255)
            for header, width in zip(headers, widths):
                pdf.cell(width, 8, header, border=1, fill=True)
            pdf.ln()
            pdf.set_font("Arial", "", 9)

        risk = result.get("ld_risk", "Unknown")
        pdf.set_fill_color(*_risk_color(risk))
        pdf.set_text_color(255, 255, 255)
        pdf.cell(widths[0], 7, str(result.get("student_id", ""))[:14], border=1, fill=True)
        pdf.cell(widths[1], 7, str(result.get("name", ""))[:22], border=1, fill=True)
        pdf.cell(widths[2], 7, str(risk)[:18], border=1, fill=True)
        pdf.set_fill_color(*_dropout_color(result.get("dropout_risk", "")))
        pdf.cell(widths[3], 7, str(result.get("dropout_risk", ""))[:18], border=1, fill=True)
        pdf.set_fill_color(*_score_color(result.get("predicted_exam_score", "")))
        pdf.cell(widths[4], 7, str(result.get("predicted_exam_score", ""))[:10], border=1, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(widths[5], 7, recommended_action(risk)[:68], border=1)
        fixes = str(result.get("warnings", 0))
        if fixes != "0":
            pdf.set_text_color(249, 115, 22)
        else:
            pdf.set_text_color(0, 0, 0)
        pdf.cell(widths[6], 7, fixes, border=1, align="C")
        pdf.set_text_color(0, 0, 0)
        pdf.ln()

    pdf.output(str(output_path))
    return output_path
