"""A full-screen loading screen: a car driving with smoke from its exhaust.

Pure HTML and CSS, no scripts and no extra packages. Streamlit marks its root element with
data-test-script-state="running" for as long as a page is working (opening a tab, running a query,
waiting for a model), and the screen is shown only for that time. It blocks clicks underneath and
fades in after a short delay, so loads that finish in a blink never flash it.

    from loader import inject_loader
    inject_loader()        # once, near the top of the script
"""
from __future__ import annotations

import streamlit as st

LOADER_CSS = """
<style>
.st-key-vcloader{position:absolute!important;width:0;height:0;overflow:visible;margin:0;padding:0}
[data-testid="stLayoutWrapper"]:has(>.st-key-vcloader){position:absolute!important;width:0;height:0;margin:0}
.vc-loader{display:none}
[data-testid="stApp"][data-test-script-state="running"] .vc-loader{
  display:flex;position:fixed;inset:0;z-index:2147483000;align-items:center;justify-content:center;
  background:rgba(10,15,31,.9);
  -webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px);
  opacity:0;animation:vcl-in .3s ease .4s forwards}
.vc-loader{color:#e9edf7;cursor:progress}
@media (prefers-color-scheme:light){[data-testid="stApp"][data-test-script-state="running"] .vc-loader{background:rgba(242,245,252,.9)}.vc-loader{color:#10162a}}
.vc-loader .box{display:flex;flex-direction:column;align-items:center;gap:6px}
.vc-loader svg{width:min(560px,88vw);height:auto;overflow:visible}
.vc-loader .vcl-text{font-size:1rem;font-weight:550;letter-spacing:.01em;opacity:.85}
.vc-loader .vcl-dots i{font-style:normal;opacity:.2;animation:vcl-dot 1.2s infinite}
.vc-loader .vcl-dots i:nth-child(2){animation-delay:.2s}
.vc-loader .vcl-dots i:nth-child(3){animation-delay:.4s}
.vcl-car{animation:vcl-bob .45s ease-in-out infinite alternate}
.vcl-wheel{transform-box:fill-box;transform-origin:center;animation:vcl-spin .45s linear infinite}
.vcl-dash{animation:vcl-road .5s linear infinite}
.vcl-speed{animation:vcl-speed .5s linear infinite}
.vcl-smoke .p{transform-box:fill-box;transform-origin:center;opacity:0;animation:vcl-puff 1.7s ease-out infinite}
.vcl-smoke .p2{animation-delay:.34s}.vcl-smoke .p3{animation-delay:.68s}
.vcl-smoke .p4{animation-delay:1.02s}.vcl-smoke .p5{animation-delay:1.36s}
@keyframes vcl-in{to{opacity:1}}
@keyframes vcl-bob{from{transform:translateY(0)}to{transform:translateY(-2.2px)}}
@keyframes vcl-spin{to{transform:rotate(360deg)}}
@keyframes vcl-road{to{transform:translateX(-48px)}}
@keyframes vcl-speed{from{transform:translateX(50px);opacity:0}30%{opacity:.5}to{transform:translateX(-90px);opacity:0}}
@keyframes vcl-puff{0%{transform:translate(0,0) scale(.35);opacity:0}15%{opacity:.8}100%{transform:translate(-100px,-52px) scale(2.3);opacity:0}}
@keyframes vcl-dot{0%,100%{opacity:.2}40%{opacity:1}}
@media (prefers-reduced-motion:reduce){
  .vcl-car,.vcl-wheel,.vcl-dash,.vcl-speed,.vcl-dots i{animation:none}
  .vcl-smoke .p{animation:none;opacity:.35}}
</style>
"""

LOADER_HTML = (
    '<div class="vc-loader" role="status" aria-live="polite"><div class="box">'
    '<svg viewBox="-70 0 450 180" role="img" aria-label="A car driving, with smoke coming from its exhaust">'
    '<defs><clipPath id="vclClip"><rect x="-70" y="0" width="450" height="180"/></clipPath>'
    '<linearGradient id="vclBeam" x1="0" x2="1"><stop offset="0" stop-color="#ffd37a" stop-opacity=".6"/>'
    '<stop offset="1" stop-color="#ffd37a" stop-opacity="0"/></linearGradient>'
    '<linearGradient id="vclFade" gradientUnits="userSpaceOnUse" x1="-70" y1="0" x2="380" y2="0">'
    '<stop offset="0" stop-color="currentColor" stop-opacity="0"/><stop offset=".22" stop-color="currentColor" stop-opacity="1"/>'
    '<stop offset=".78" stop-color="currentColor" stop-opacity="1"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>'
    '<g clip-path="url(#vclClip)">'
    # road, lane markings and speed lines: faded at both ends so the scene has no hard edges
    '<rect x="-70" y="140" width="450" height="40" fill="url(#vclFade)" opacity=".1"/>'
    '<line class="vcl-dash" x1="-130" y1="160" x2="440" y2="160" stroke="url(#vclFade)" stroke-width="3" stroke-dasharray="28 20" opacity=".45"/>'
    '<g class="vcl-speed" stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<line x1="150" y1="58" x2="196" y2="58"/><line x1="120" y1="96" x2="160" y2="96"/><line x1="190" y1="124" x2="226" y2="124"/></g>'
    # smoke, drifting back from the exhaust
    '<g class="vcl-smoke" fill="#9aa3b2">'
    '<circle class="p p1" cx="48" cy="112" r="7"/><circle class="p p2" cx="48" cy="112" r="7"/><circle class="p p3" cx="48" cy="112" r="7"/>'
    '<circle class="p p4" cx="48" cy="112" r="7"/><circle class="p p5" cx="48" cy="112" r="7"/></g>'
    # the car
    '<g class="vcl-car">'
    '<polygon points="252,104 340,86 340,122" fill="url(#vclBeam)"/>'
    '<rect x="48" y="110" width="16" height="5" rx="2.5" fill="#6b7280"/>'
    '<path d="M62 124 L62 104 Q62 96 72 94 L110 90 L130 66 Q134 62 142 62 L186 62 Q194 62 200 68 L216 90 L242 94 Q252 96 252 106 L252 124 Z" fill="#4f7cf7"/>'
    '<rect x="58" y="116" width="198" height="9" rx="4.5" fill="#3a63de"/>'
    '<path d="M118 90 L134 70 L166 70 L166 90 Z" fill="#dbe7ff"/><path d="M172 90 L172 70 L188 70 L206 90 Z" fill="#dbe7ff"/>'
    '<path d="M169 92 V122" stroke="#3a63de" stroke-width="2"/>'
    '<rect x="243" y="98" width="10" height="8" rx="3" fill="#ffd37a"/><rect x="60" y="98" width="6" height="8" rx="2" fill="#ff5d5d"/>'
    '<g class="vcl-wheel"><circle cx="100" cy="126" r="16" fill="#1f2430"/><circle cx="100" cy="126" r="8" fill="#c9d1e0"/>'
    '<path d="M100 118 V134 M92 126 H108" stroke="#1f2430" stroke-width="3" stroke-linecap="round"/></g>'
    '<g class="vcl-wheel"><circle cx="214" cy="126" r="16" fill="#1f2430"/><circle cx="214" cy="126" r="8" fill="#c9d1e0"/>'
    '<path d="M214 118 V134 M206 126 H222" stroke="#1f2430" stroke-width="3" stroke-linecap="round"/></g>'
    '</g></g></svg>'
    '<div class="vcl-text">Fetching the latest data<span class="vcl-dots"><i>.</i><i>.</i><i>.</i></span></div>'
    '</div></div>'
)


def inject_loader() -> None:
    """Add the loading screen to the page. It is invisible until Streamlit is working."""
    with st.container(key="vcloader"):
        st.markdown(LOADER_CSS + LOADER_HTML, unsafe_allow_html=True)
