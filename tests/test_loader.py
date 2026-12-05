"""The car-and-smoke loading screen: shown only while Streamlit is working, and wired into both dashboards."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import loader  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_it_is_hidden_until_streamlit_is_running_and_blocks_the_screen_then():
    css = loader.LOADER_CSS
    assert ".vc-loader{display:none}" in css                                   # invisible by default
    assert '[data-testid="stApp"][data-test-script-state="running"] .vc-loader{' in css   # shown only while a page is working
    assert "position:fixed;inset:0" in css and "z-index:2147483000" in css     # covers everything, blocking clicks
    assert "animation:vcl-in .3s ease .4s forwards" in css                     # fades in late, so quick loads never flash it


def test_the_scene_has_a_car_with_spinning_wheels_and_smoke():
    html = loader.LOADER_HTML
    assert html.count("vcl-wheel") == 2 and html.count('class="p p') == 5       # two wheels, five smoke puffs
    assert "vcl-car" in html and "vcl-dash" in html and "Fetching the latest data" in html
    assert "@keyframes vcl-puff" in loader.LOADER_CSS and "@keyframes vcl-spin" in loader.LOADER_CSS


def test_it_respects_reduced_motion():
    assert "prefers-reduced-motion:reduce" in loader.LOADER_CSS


def test_injecting_it_adds_the_screen_without_errors():
    app = AppTest.from_string(f"import sys\nsys.path.insert(0, {str(ROOT / 'app')!r})\nfrom loader import inject_loader\ninject_loader()").run(timeout=30)
    assert not app.exception
    assert any("vc-loader" in m.value and "vcl-smoke" in m.value for m in app.markdown)


def test_both_dashboards_use_it():
    for name in ("streamlit_app.py", "streamlit_app_v2.py"):
        src = (ROOT / "app" / name).read_text(encoding="utf-8")
        assert "from loader import inject_loader" in src and "inject_loader()" in src, name
