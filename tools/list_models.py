"""List the Gemini models your API key can use.  Run:  python tools/list_models.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
from app.config import settings

r = httpx.get(settings.LLM_BASE_URL.rstrip("/") + "/models", headers={"Authorization": f"Bearer {settings.LLM_API_KEY}"}, timeout=30)
print("HTTP", r.status_code)
for m in r.json().get("data", []):
    print(m.get("id"))
