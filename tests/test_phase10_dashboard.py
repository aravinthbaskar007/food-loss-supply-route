"""Phase 10 tests: verifies Streamlit 14-page registration, data loaders, and live HTTP server probe."""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.app import PAGES
from dashboard.data_loader import load_all_dashboard_data


def test_dashboard_structure_and_loaders() -> None:
    """Verify all 14 mandatory pages exist and saved pipeline outputs load without Spark."""
    assert len(PAGES) == 14, f"Expected 14 pages, got {len(PAGES)}"
    data = load_all_dashboard_data()
    assert len(data["trips"]) == 10000
    assert len(data["route_profiles"]) == 150
    assert len(data["recommendations"]) == 900
    assert len(data["fpg_rules"]) >= 5
    assert len(data["cluster_profiles"]) == 6
    assert len(data["weight_sensitivity"]) == 12
    print("Dashboard data loader check PASSED (14 pages, 10,000 trips loaded without Spark)")


def test_streamlit_server_http_probe() -> None:
    """Start Streamlit server briefly on port 8505, probe HTTP 200, and shut down cleanly."""
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(PROJECT_ROOT / "dashboard" / "app.py"),
        "--server.port", "8505",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        ready = False
        for _ in range(25):
            time.sleep(0.6)
            try:
                with urllib.request.urlopen("http://localhost:8505/_stcore/health", timeout=2) as resp:
                    if resp.status == 200 and b"ok" in resp.read().lower():
                        ready = True
                        break
            except Exception:
                continue
        assert ready, "Streamlit server did not respond healthy on port 8505!"

        with urllib.request.urlopen("http://localhost:8505/", timeout=3) as page_resp:
            assert page_resp.status == 200
        print("Streamlit live HTTP probe PASSED (HTTP 200 + /_stcore/health ok)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    test_dashboard_structure_and_loaders()
    test_streamlit_server_http_probe()
    print("PHASE 10 TESTS PASSED")
