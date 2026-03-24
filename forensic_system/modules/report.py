from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


def generate_report(df, filename="forensic_report.pdf"):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("AI Forensic Analysis Report", styles['Title']))
    elements.append(Spacer(1, 20))

    data = [["Timestamp", "Sender", "Message", "Risk", "Score"]]

    for _, row in df.iterrows():
        data.append([
            str(row["timestamp"]),
            row["sender"],
            row["message"],
            row["risk_label"],
            str(row["risk_score"])
        ])

    table = Table(data)

    table.setStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ])

    elements.append(table)

    doc.build(elements)

    return filename