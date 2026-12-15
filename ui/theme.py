"""Shared look and small UI helpers (CSS, cards, tags)."""
import streamlit as st

CSS = """
<style>
.stApp { background: linear-gradient(135deg, #DCEBFF 0%, #F4F7FF 45%, #EADFFF 100%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1400px; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1B3A 0%, #0A1530 100%); }
[data-testid="stSidebar"] * { color: #D6E2FF !important; }
[data-testid="stSidebar"] hr { border-color: #1E3A6B; }
.brand { text-align:center; padding: 8px 0 4px 0; }
.brand .name { font-size: 1.15rem; font-weight: 700; color: #fff !important; line-height: 1.2; }
.brand .sub { font-size: .75rem; color: #8FA6D6 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 10px 14px; border-radius: 10px; width: 100%; cursor: pointer; transition: background .15s; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #2563EB; box-shadow: 0 4px 12px rgba(37,99,235,.45); }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * { color: #fff !important; font-weight: 600; }
.status-pill { background: rgba(255,255,255,.07); border-radius: 12px; padding: 10px 12px;
               font-size: .8rem; display:flex; gap:10px; align-items:center; }
.dot { width: 11px; height: 11px; border-radius: 50%; flex: none; }
.dot.grey { background: #94A3B8; } .dot.green { background: #22C55E; }

.hero { background: linear-gradient(100deg, #1E40AF 0%, #4F46E5 60%, #7C3AED 100%);
        border-radius: 20px; padding: 22px 30px; margin-bottom: 22px; display:flex;
        align-items:center; gap: 22px; box-shadow: 0 8px 24px rgba(79,70,229,.30); }
.hero .t h1 { color:#fff; font-size: 2rem; margin:0; padding:0; font-weight: 800; }
.hero .t p { color:#DCE6FF; margin: 6px 0 0 0; font-size: 1.05rem; }
.hero .pill { margin-left:auto; background: rgba(255,255,255,.16); color:#fff; padding: 8px 16px;
              border-radius: 999px; font-size: .85rem; white-space: nowrap; display:flex; gap:8px; align-items:center; }

.stat { background: rgba(255,255,255,.85); border-radius: 18px; padding: 16px 18px; display:flex;
        align-items:center; gap: 14px; box-shadow: 0 2px 12px rgba(11,27,58,.08); border: 1px solid #fff; }
.stat .ic { width: 56px; height: 56px; border-radius: 50%; display:flex; align-items:center;
            justify-content:center; font-size: 26px; background: var(--c); flex: none; }
.stat .lb { color:#334155; font-size: .92rem; }
.stat .vl { color:#0B1B3A; font-size: 1.9rem; font-weight: 800; line-height: 1.15; }
.stat .vl.small { font-size: 1.15rem; padding-top: 6px; }

.mcard { background:#fff; border-radius: 16px; overflow:hidden; box-shadow: 0 2px 12px rgba(11,27,58,.10);
         margin-bottom: 18px; }
.mcard .h { padding: 12px 18px; color:#fff; font-weight: 700; font-size: 1.05rem; background: var(--c); }
.mcard .b { padding: 16px 18px; min-height: 250px; color:#0B1B3A; }
.tag { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .7rem; font-weight: 700; margin-bottom: 10px; }
.tag.demo { background:#FEF3C7; color:#92400E; } .tag.live { background:#D1FAE5; color:#065F46; }
.tag.int { background:#DBEAFE; color:#1E40AF; } .tag.sim { background:#EDE9FE; color:#5B21B6; }
.tag.dep { background:#E2E8F0; color:#334155; }
.upload { border: 2px dashed #60A5FA; border-radius: 12px; text-align:center; padding: 14px; color:#1E3A8A;
          background:#F5F9FF; margin-bottom: 12px; font-size: .92rem; }
.upload small { color:#64748B; display:block; }
.out { background:#E8F8F0; border-radius: 10px; padding: 12px 14px; font-size: .9rem; line-height: 1.6; }
.out.purple { background:#EFEAFE; } .out.green { background:#E8F8F0; }
.out b.t { display:block; margin-bottom: 4px; }
.out ul { margin: 4px 0 0 0; padding-left: 20px; }
.metrics-row { display:flex; gap: 22px; align-items:center; flex-wrap: wrap; }
.gauge { width: 120px; height: 120px; border-radius: 50%; flex:none;
         background: conic-gradient(#10B981 calc(var(--p) * 1%), #E5E7EB 0); display:flex;
         align-items:center; justify-content:center; }
.gauge .in { width: 90px; height: 90px; border-radius: 50%; background:#fff; display:flex;
             flex-direction:column; align-items:center; justify-content:center; font-weight: 800; font-size: 1.4rem; }
.gauge .in small { font-size: .7rem; font-weight: 500; color:#64748B; }
.bars { display:flex; align-items:flex-end; gap: 8px; height: 90px; margin-left:auto; }
.bars span { width: 18px; background:#10B981; border-radius: 4px 4px 0 0; }
.two { display:flex; gap: 20px; }
.two > div { flex:1; display:flex; gap: 12px; align-items:flex-start; }
.chk { width: 34px; height: 34px; border-radius:50%; display:flex; align-items:center; justify-content:center;
       flex:none; font-size: 18px; }
.chk.ok { background:#D1FAE5; } .chk.no { background:#E2E8F0; }
.chips span { display:inline-block; background:#EFEAFE; color:#5B21B6; padding: 3px 12px; border-radius: 999px;
              margin: 0 6px 6px 0; font-size: .85rem; font-weight: 600; }
.panel { background: rgba(255,255,255,.88); border-radius: 16px; padding: 16px 20px; margin-bottom: 14px;
         box-shadow: 0 2px 10px rgba(11,27,58,.07); }
</style>
"""

LOGO_SVG = """
<svg width="64" height="64" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
<path d="M18 46h30a10 10 0 0 0 1-19.9A14 14 0 0 0 22 22a12 12 0 0 0-4 24z" fill="none" stroke="#fff" stroke-width="3.2" stroke-linejoin="round"/>
<rect x="25" y="25" width="14" height="14" rx="2" fill="none" stroke="#7DD3FC" stroke-width="2.6"/>
<text x="32" y="36" text-anchor="middle" font-size="8.5" font-weight="800" fill="#7DD3FC" font-family="Arial">AI</text>
<g stroke="#7DD3FC" stroke-width="2" stroke-linecap="round">
<path d="M29 25v-4M35 25v-4M29 39v4M35 39v4M25 29h-4M25 35h-4M39 29h4M39 35h4"/></g></svg>
"""

TAGS = {
    "live": "✅ LIVE DATA",
    "demo": "🧪 SAMPLE PREVIEW",
    "local": "✅ LOCAL AI (WORKING)",
    "int": "🔌 HUAWEI INTEGRATION POINT",
    "sim": "🧪 SIMULATED DEMONSTRATION",
    "dep": "☁️ OPTIONAL DEPLOYMENT",
}


def html(markup: str) -> None:
    """Render HTML safely: strips indentation so Markdown never treats it as a code block."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def tag(kind: str) -> str:
    css = {"local": "live"}.get(kind, kind)
    return f'<span class="tag {css}">{TAGS[kind]}</span>'


def show_tag(kind: str) -> None:
    html(tag(kind))


def stat_card(icon: str, label: str, value, color: str, small: bool = False) -> None:
    cls = "vl small" if small else "vl"
    html(f'<div class="stat"><div class="ic" style="--c:{color}">{icon}</div>'
         f'<div><div class="lb">{label}</div><div class="{cls}">{value}</div></div></div>')


def install_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
