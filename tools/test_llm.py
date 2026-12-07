"""Quick check of the quiz AI provider from .env.  Run:  python tools/test_llm.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings
from app import services_learning as svc

print("provider:", settings.LLM_PROVIDER, "| model:", settings.LLM_MODEL, "| url:", settings.LLM_BASE_URL,
      "| key set:", bool(settings.LLM_API_KEY), "| timeout:", settings.LLM_TIMEOUT_SECONDS)
t = time.time()
try:
    out = svc.llm_generate("Reply with one short word.", "Say hello.")
    print(f"OK in {time.time()-t:.1f}s ->", out[:80])
except Exception as e:
    print(f"FAILED after {time.time()-t:.1f}s ->", e)
