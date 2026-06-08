import json
import httpx

with open("tests/fixtures/anjali_hypothyroid.json") as f:
    p1 = json.load(f)
with open("tests/fixtures/amit_asthenozoospermia.json") as f:
    p2 = json.load(f)

res = httpx.post("http://127.0.0.1:8000/api/v1/pathology/couple_analyze", json={"partner_1": p1, "partner_2": p2})
print(res.status_code)
if res.status_code == 422:
    print(json.dumps(res.json(), indent=2))
