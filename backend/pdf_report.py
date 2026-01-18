import os
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

def generate_pdf(filename, counts, strategies):
    os.makedirs("reports", exist_ok=True)

    pdf_path = f"reports/{filename}.pdf"
    chart_path = "reports/cluster_chart.png"

    # ----- Generate chart image -----
    labels = list(counts.keys())
    values = list(counts.values())

    plt.figure(figsize=(5, 3))
    plt.bar(labels, values)
    plt.title("Customer Distribution by Cluster")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    # ----- Build PDF -----
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Customer Segmentation Report", styles["Title"]))
    elements.append(Spacer(1, 15))

    elements.append(Paragraph("Cluster Distribution", styles["Heading2"]))
    elements.append(Spacer(1, 10))
    elements.append(Image(chart_path, width=400, height=240))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Marketing Strategy", styles["Heading2"]))
    elements.append(Spacer(1, 10))

    for c, s in strategies.items():
        elements.append(Paragraph(f"Cluster {c}: {s}", styles["Normal"]))
        elements.append(Spacer(1, 8))

    doc.build(elements)

    return pdf_path
