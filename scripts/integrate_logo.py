import re
import os

BASE_DIR = r"C:\Cieri-llm-main"
SVG_FILE = os.path.join(BASE_DIR, "frontend", "assets", "cieri-icon.svg")
INDEX_FILE = os.path.join(BASE_DIR, "frontend", "index.html")
STYLE_FILE = os.path.join(BASE_DIR, "frontend", "style.css")
MJS_FILE = os.path.join(BASE_DIR, "frontend", "salivo_browser.mjs")

# 1. Read SVG path data
with open(SVG_FILE, "r", encoding="utf-8") as f:
    svg_raw = f.read()

m = re.search(r'd="([^"]+)"', svg_raw)
if not m:
    raise ValueError("Could not extract path from cieri-icon.svg")
path_d = m.group(1)

# 2. Update frontend/index.html
with open(INDEX_FILE, "r", encoding="utf-8") as f:
    html = f.read()

# Replace favicon
html = re.sub(
    r'<link rel="icon" href="data:,">',
    '''<link rel="icon" type="image/svg+xml" href="favicon.svg">
    <link rel="icon" type="image/png" sizes="32x32" href="favicon.png">
    <link rel="shortcut icon" href="favicon.ico">
    <link rel="apple-touch-icon" href="assets/cieri-icon-192.png">''',
    html
)

# Insert SVG symbol definition after <body class="theme-dark">
symbol_svg = f'''<body class="theme-dark">
    <!-- Cieri Sovereign Brand Vector Symbol -->
    <svg style="display: none;" xmlns="http://www.w3.org/2000/svg">
        <symbol id="cieri-logo" viewBox="0 0 512 512">
            <path fill-rule="evenodd" d="{path_d}" />
        </symbol>
    </svg>'''

if '<symbol id="cieri-logo"' not in html:
    html = re.sub(r'<body class="theme-dark">', symbol_svg, html, count=1)

# Replace brand-monogram
html = re.sub(
    r'<span class="brand-monogram">&gt;&lt;</span>',
    '<span class="brand-monogram"><svg class="brand-logo-icon" viewBox="0 0 512 512" aria-hidden="true"><use href="#cieri-logo"/></svg></span>',
    html
)

# Replace engine-card-avatar
html = re.sub(
    r'<span class="engine-card-avatar">&gt;&lt;</span>',
    '<span class="engine-card-avatar"><svg class="engine-card-logo" viewBox="0 0 512 512" aria-hidden="true"><use href="#cieri-logo"/></svg></span>',
    html
)

# Insert empty-state-brand above hero-title
if 'class="empty-state-brand"' not in html:
    html = re.sub(
        r'(<div id="empty-state" class="empty-state">\s*)<h1 class="hero-title">',
        r'\1<div class="empty-state-brand"><svg class="hero-logo-icon" viewBox="0 0 512 512" aria-hidden="true"><use href="#cieri-logo"/></svg></div>\n                    <h1 class="hero-title">',
        html
    )

with open(INDEX_FILE, "w", encoding="utf-8") as f:
    f.write(html)
print("Updated frontend/index.html")

# 3. Update frontend/salivo_browser.mjs
with open(MJS_FILE, "r", encoding="utf-8") as f:
    mjs = f.read()

mjs = re.sub(
    r'<div class="assistant-avatar">&gt;&lt;</div>',
    '<div class="assistant-avatar"><svg class="assistant-logo-icon" viewBox="0 0 512 512" aria-hidden="true"><use href="#cieri-logo"/></svg></div>',
    mjs
)

with open(MJS_FILE, "w", encoding="utf-8") as f:
    f.write(mjs)
print("Updated frontend/salivo_browser.mjs")

# 4. Update frontend/style.css
with open(STYLE_FILE, "r", encoding="utf-8") as f:
    css = f.read()

# Add styles for logo SVGs
logo_styles = """
/* Cieri Sovereign Logo & Vector Brand System */
.brand-monogram {
    width: 24px;
    height: 24px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.14), rgba(255, 255, 255, 0.05));
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #ffffff;
    border-radius: var(--radius-sm);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    padding: 3px;
    transition: border-color var(--transition), transform var(--transition);
}
.brand-monogram:hover {
    border-color: rgba(255, 255, 255, 0.28);
    transform: scale(1.04);
}
.brand-monogram .brand-logo-icon {
    width: 100%;
    height: 100%;
    display: block;
    fill: currentColor;
}

.engine-card-avatar {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(145deg, #f5f5f5, #cccccc);
    color: #111111;
    padding: 5px;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
    transition: transform var(--transition);
}
.engine-card:hover .engine-card-avatar {
    transform: scale(1.05);
}
.engine-card-avatar .engine-card-logo {
    width: 100%;
    height: 100%;
    display: block;
    fill: currentColor;
}

.assistant-avatar {
    width: 28px;
    height: 28px;
    background: linear-gradient(145deg, #ffffff, #e2e2e2);
    color: #111111;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
    padding: 4px;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.14);
}
.assistant-avatar .assistant-logo-icon {
    width: 100%;
    height: 100%;
    display: block;
    fill: currentColor;
}

.empty-state-brand {
    width: 68px;
    height: 68px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-primary);
    filter: drop-shadow(0 0 24px rgba(255, 255, 255, 0.12));
    transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), filter 0.3s ease;
}
.empty-state-brand:hover {
    transform: scale(1.08) rotate(-2deg);
    filter: drop-shadow(0 0 36px rgba(255, 255, 255, 0.28));
}
.empty-state-brand .hero-logo-icon {
    width: 100%;
    height: 100%;
    display: block;
    fill: currentColor;
}
"""

# Replace existing .brand-monogram and .engine-card-avatar rules or append nicely
if "/* Cieri Sovereign Logo & Vector Brand System */" not in css:
    css = css + "\n" + logo_styles

with open(STYLE_FILE, "w", encoding="utf-8") as f:
    f.write(css)
print("Updated frontend/style.css")
