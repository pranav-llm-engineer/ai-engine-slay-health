import requests

with open("build.md", "rb") as f:
    files = {"file": ("build.pdf", f, "application/pdf")}
    res = requests.post("http://127.0.0.1:8000/api/v1/ingestion/extract", files=files, timeout=120.0)
    print(res.status_code)
    print(res.text)
