import json
from app.schemas.pathology_input import PathologyInput

with open("tests/fixtures/anjali_hypothyroid.json") as f:
    data = json.load(f)

try:
    obj = PathologyInput(**data)
    print("Anjali is valid!")
except Exception as e:
    print("Anjali is invalid:")
    print(e)
