import httpx

with open("README.md", "rb") as f:
    files = {"file": ("README.pdf", f, "application/pdf")}
    res = httpx.post("http://127.0.0.1:8000/api/v1/ingestion/extract", files=files, timeout=60.0)
    print(res.status_code)
    if res.status_code == 422:
        print(res.text)
