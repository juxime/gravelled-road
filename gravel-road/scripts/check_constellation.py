#!/usr/bin/env python3
"""Render the offline Constellation export using CPU WebGL and verify its data."""
import json
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
default_viewer = ROOT / "reports/darkchess_paragons_constellation.html"
if not default_viewer.exists(): default_viewer = ROOT / "reports/darkchess_selfplay_constellation.html"
if not default_viewer.exists(): default_viewer = ROOT / "reports/darkchess_constellation.html"
parser.add_argument("--viewer", type=Path, default=default_viewer)
viewer = parser.parse_args().viewer.resolve()
manifest = json.loads(viewer.with_suffix(".json").read_text())
logs, errors, requests = [], [], []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, timeout=20000,
        args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 1680, "height": 780})
    page.on("console", lambda message: logs.append(message.text))
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url))
    try:
        page.goto(viewer.as_uri(),
                  wait_until="domcontentloaded", timeout=15000)
        page.wait_for_function("window.darkchessCacheLoaded > 0", timeout=10000)
        page.wait_for_timeout(1000)
        assert page.evaluate("window.darkchessCacheLoaded") == manifest["trials"]
        contents = page.evaluate("FS.readFile('/resources/constellation/experiments.ini', {encoding:'utf8'})")
        assert "[darkchess]" in contents and manifest["perf_axis"] in contents
        assert any(f"total points: {manifest['trials']}" in line for line in logs), logs
        assert not errors, errors
        assert not any(url.startswith(("http://", "https://")) for url in requests), requests
        page.screenshot(path=str(viewer.with_suffix(".png")), full_page=True)
        # Mouse interactions run through the upstream canvas GUI.
        canvas = page.locator("canvas")
        canvas.click(position={"x": 400, "y": 250}, button="right")
        page.wait_for_timeout(200)
        assert not errors, errors
        result = {"status": "passed", "trials": manifest["trials"],
                  "canvas": canvas.evaluate("c => [c.width,c.height]"),
                  "network_requests": [], "errors": errors, "logs": logs}
    except Exception as error:
        result = {"status": "failed", "error": str(error), "errors": errors, "logs": logs,
                  "requests": requests}
        raise
    finally:
        viewer.with_suffix(".browser-check.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "logs"}, indent=2), flush=True)
        browser.close()
