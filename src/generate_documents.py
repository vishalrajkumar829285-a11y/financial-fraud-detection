"""Generate submission-ready PDF report and DOCX presentation content."""
import zipfile
from xml.sax.saxutils import escape
try:
    from docx import Document
except ImportError:
    Document = None
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from .config import REPORT_DIR

SECTIONS = [("Abstract", "This project detects potentially fraudulent financial transactions using supervised machine learning and an interactive dashboard."), ("Introduction", "Financial fraud creates significant loss. Early, explainable risk scoring supports faster review."), ("Problem Statement", "Build a robust system to classify transactions as fraud or legitimate."), ("Objectives", "Analyze data, build models, compare performance, deploy predictions, and communicate insight."), ("Methodology", "Data is profiled, cleaned, encoded, scaled, evaluated with stratified validation, then deployed."), ("Evaluation", "Accuracy, precision, recall, F1 and ROC-AUC are used; F1 is the model-selection metric."), ("Dashboard", "Streamlit provides upload, EDA, training, individual/batch prediction and downloads."), ("Conclusion", "The system provides a reproducible workflow adaptable to new transaction data."), ("Future Scope", "Add live streaming, drift monitoring, human feedback and secure model serving.")]
SLIDES = ["Title & team", "Business problem", "Objectives", "Dataset overview", "Data quality", "EDA insights", "Feature engineering", "Model candidates", "Evaluation metrics", "Model comparison", "Hyperparameter tuning", "Explainability", "Streamlit dashboard", "Power BI dashboard", "Conclusion & future work"]

def generate_documents():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(REPORT_DIR / "Project_Report.pdf"), pagesize=A4); y = 800
    pdf.setFont("Helvetica-Bold", 18); pdf.drawString(60, y, "Financial Fraud Detection"); y -= 45
    for heading, text in SECTIONS:
        pdf.setFont("Helvetica-Bold", 13); pdf.drawString(60, y, heading); y -= 20
        pdf.setFont("Helvetica", 10)
        for line in [text[i:i+95] for i in range(0, len(text), 95)]: pdf.drawString(60, y, line); y -= 15
        y -= 12
        if y < 80: pdf.showPage(); y = 800
    pdf.save()
    document_path = REPORT_DIR / "Presentation_Content.docx"
    if Document:
        doc = Document(); doc.add_heading("Financial Fraud Detection: Presentation Content", 0)
        for index, title in enumerate(SLIDES, 1):
            doc.add_heading(f"Slide {index}: {title}", 1)
            doc.add_paragraph("Key talking points: explain the analysis, evidence, result and business impact for this stage.")
        doc.save(document_path)
    else:
        paragraphs = ["Financial Fraud Detection: Presentation Content"] + [f"Slide {i}: {title} — Key talking points: analysis, evidence, result and business impact." for i, title in enumerate(SLIDES, 1)]
        body = "".join(f"<w:p><w:r><w:t>{escape(item)}</w:t></w:r></w:p>" for item in paragraphs)
        with zipfile.ZipFile(document_path, "w") as archive:
            archive.writestr("[Content_Types].xml", "<?xml version='1.0'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>")
            archive.writestr("_rels/.rels", "<?xml version='1.0'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>")
            archive.writestr("word/document.xml", f"<?xml version='1.0'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body>{body}<w:sectPr/></w:body></w:document>")

if __name__ == "__main__": generate_documents()
