import asyncio
from app.utils.pdf_parser import extract_pathology_data
import pymupdf

# Create a valid minimal PDF using PyMuPDF to test
doc = pymupdf.open()
page = doc.new_page()
page.insert_text((50, 50), "Patient: Anjali\nAge: 28\nSex: F\nHb: 14.0")
pdf_bytes = doc.write()
doc.close()

async def main():
    try:
        res = await extract_pathology_data(pdf_bytes)
        print("Success:", res)
    except Exception as e:
        import traceback
        traceback.print_exc()

asyncio.run(main())
