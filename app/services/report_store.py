from typing import Any

class ReportStore:
    def __init__(self):
        self._store = {}
        
    def set_pending(self, report_id: str):
        self._store[report_id] = {"status": "processing"}
        
    def set_completed(self, report_id: str, result: dict):
        self._store[report_id] = {"status": "completed", "domain_report": result}
        
    def get(self, report_id: str) -> dict | None:
        return self._store.get(report_id)

_store_instance = ReportStore()

def get_report_store() -> ReportStore:
    return _store_instance
