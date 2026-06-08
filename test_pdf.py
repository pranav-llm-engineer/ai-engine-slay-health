import httpx
from fpdf import FPDF

# Create a dummy PDF
pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=12)
pdf.cell(200, 10, txt="This is a test pathology report.", ln=1, align="C")
pdf.output("dummy.pdf")

# Upload it
with open("dummy.pdf", "rb") as f:
    files = {"file": ("dummy.pdf", f, "application/pdf")}
    res = httpx.post("http://127.0.0.1:8000/api/v1/ingestion/extract", files=files, timeout=60.0)
    print(res.status_code)
    print(res.text)
