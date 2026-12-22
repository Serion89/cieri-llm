"""Real programmatic media generation tools for Cieri's harness.

Uses installed local libraries with zero cloud dependencies:
  - PDF:       reportlab (structured text/markdown) or Playwright (HTML/CSS -> PDF)
  - Image:     Playwright (HTML/CSS/SVG/Canvas -> PNG) or CairoSVG (raw SVG -> PNG)
  - Animation: Playwright / Python frame generator -> animated GIF
  - Video:     Playwright / Python frame generator -> H.264 MP4 via imageio-ffmpeg

All outputs are strictly jailed inside CIERI_WORKSPACE.
"""
import os
import re
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_out(rel_path: str, allowed_exts: set[str]) -> tuple[Path | None, str | None]:
    workspace = Path(os.environ.get("CIERI_WORKSPACE", str(BASE_DIR))).resolve()
    try:
        target = (workspace / rel_path).resolve()
        target.relative_to(workspace)
    except (ValueError, OSError):
        return None, f"error: output path '{rel_path}' escapes workspace '{workspace}'."
    if target.suffix.lower() not in allowed_exts:
        return None, f"error: output extension must be one of {sorted(allowed_exts)}, got '{target.suffix}'."
    target.parent.mkdir(parents=True, exist_ok=True)
    return target, None


def _wrap_html(code: str) -> str:
    if "<html" in code.lower():
        return code
    if code.lstrip().lower().startswith("<svg"):
        return f"<!DOCTYPE html><html><body style='margin:0;padding:0;display:flex;align-items:center;justify-content:center;background:#0f172a'>{code}</body></html>"
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body style='margin:0'>{code}</body></html>"


def is_html_code(code: str) -> bool:
    """HTML/Canvas/SVG animations render in the browser; anything else is a Python draw_frame script."""
    return any(tok in code.lower() for tok in ("<html", "<canvas", "<svg", "<div", "<style"))


def _launch_browser(playwright):
    """Use Playwright's Chromium if installed, else reuse system Chrome or Edge (zero extra download)."""
    last_err = None
    for kwargs in ({}, {"channel": "chrome"}, {"channel": "msedge"}):
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:
            last_err = exc
    raise last_err


def generate_pdf(output_path: str, title: str, content: str) -> str:
    """Generate a PDF inside the workspace from Markdown-like text (reportlab) or HTML (Playwright)."""
    target, err = _resolve_out(output_path, {".pdf"})
    if err:
        return err
    if "<html" in content.lower() or "<div" in content.lower() or "<style" in content.lower():
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = _launch_browser(p)
                page = browser.new_page()
                page.set_content(_wrap_html(content), wait_until="load")
                page.pdf(path=str(target), format="A4", print_background=True, margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
                browser.close()
            return f"OK: wrote HTML PDF {output_path} ({target.stat().st_size} bytes)"
        except Exception as exc:
            return f"error: HTML PDF generation failed: {exc}"

    try:
        from xml.sax.saxutils import escape
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer

        styles = getSampleStyleSheet()
        code_style = ParagraphStyle("CodeBlock", parent=styles["Code"], fontSize=8.5, leading=11, backColor="#f3f4f6", leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=6)
        doc = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm, title=title)
        story = [Paragraph(escape(title), styles["Title"]), Spacer(1, 6)]

        in_code = False
        code_buf = []
        for raw_line in content.splitlines():
            if raw_line.strip().startswith("```"):
                if in_code:
                    story.append(Preformatted("\n".join(code_buf), code_style))
                    code_buf = []
                    in_code = False
                else:
                    in_code = True
                continue
            if in_code:
                code_buf.append(raw_line)
                continue
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 4))
            elif line.startswith("## "):
                story.append(Paragraph(escape(line[3:]), styles["Heading2"]))
            elif line.startswith("# "):
                story.append(Paragraph(escape(line[2:]), styles["Heading1"]))
            elif re.match(r"^[-*•]\s+", line):
                story.append(Paragraph("&bull; " + escape(re.sub(r"^[-*•]\s+", "", line)), styles["BodyText"]))
            else:
                story.append(Paragraph(escape(line), styles["BodyText"]))
        if code_buf:
            story.append(Preformatted("\n".join(code_buf), code_style))
        doc.build(story)
        return f"OK: wrote PDF {output_path} ({target.stat().st_size} bytes)"
    except Exception as exc:
        return f"error: PDF generation failed: {exc}"


def render_html_image(output_path: str, code: str, width: str = "1280", height: str = "720") -> str:
    """Render HTML/CSS/SVG/Canvas code to a crisp PNG image inside the workspace."""
    target, err = _resolve_out(output_path, {".png"})
    if err:
        return err
    w = max(64, min(3840, int(float(width))))
    h = max(64, min(2160, int(float(height))))

    # Fast path for raw SVG via CairoSVG
    if code.lstrip().lower().startswith("<svg"):
        try:
            import cairosvg
            cairosvg.svg2png(bytestring=code.encode("utf-8"), write_to=str(target), output_width=w, output_height=h)
            return f"OK: rendered SVG->PNG {output_path} ({w}x{h}, {target.stat().st_size} bytes)"
        except Exception:
            pass  # Fall through to Playwright

    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": w, "height": h})
            page.set_content(_wrap_html(code), wait_until="load")
            page.screenshot(path=str(target), full_page=False)
            browser.close()
        return f"OK: rendered HTML->PNG {output_path} ({w}x{h}, {target.stat().st_size} bytes)"
    except Exception as exc:
        return f"error: image rendering failed: {exc}"


def render_animation_or_video(
    output_path: str,
    code: str,
    width: str = "640",
    height: str = "360",
    fps: str = "20",
    duration_s: str = "2",
) -> str:
    """Render an animated GIF or H.264 MP4 video from HTML/CSS/Canvas or Python draw_frame(t, w, h).

    HTML mode: if `window.renderFrame(t)` is defined, calls it with t in [0, duration_s]; otherwise advances wall clock.
    Python mode: script defines `draw_frame(t: float, width: int, height: int)` returning a PIL Image or HxWx3 uint8 numpy array.
    """
    target, err = _resolve_out(output_path, {".gif", ".mp4"})
    if err:
        return err
    w = max(64, min(1920, int(float(width))))
    h = max(64, min(1080, int(float(height))))
    fps_i = max(1, min(60, int(float(fps))))
    dur = max(0.2, min(15.0, float(duration_s)))
    n_frames = max(2, min(360, int(round(fps_i * dur))))

    frames = []
    is_html = is_html_code(code)  # Python scripts run in-process: tools.py allows them only at permission level full
    try:
        import io
        import numpy as np
        from PIL import Image

        if is_html:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = _launch_browser(p)
                page = browser.new_page(viewport={"width": w, "height": h})
                page.set_content(_wrap_html(code), wait_until="load")
                has_hook = bool(page.evaluate("() => typeof window.renderFrame === 'function'"))
                for i in range(n_frames):
                    t = i / fps_i
                    if has_hook:
                        page.evaluate(f"(t) => window.renderFrame(t)", t)
                    else:
                        page.wait_for_timeout(int(1000 / fps_i))
                    png = page.screenshot(type="png")
                    frames.append(np.array(Image.open(io.BytesIO(png)).convert("RGB")))
                browser.close()
        else:
            ns = {}
            exec(compile(code, "<cieri_media_script>", "exec"), ns)
            fn = ns.get("draw_frame")
            if not callable(fn):
                return "error: Python animation script must define `draw_frame(t, width, height)`."
            for i in range(n_frames):
                t = i / fps_i
                out = fn(t, w, h)
                arr = np.array(out.convert("RGB")) if isinstance(out, Image.Image) else np.asarray(out, dtype=np.uint8)
                frames.append(arr)

        if target.suffix.lower() == ".gif":
            pil_frames = [Image.fromarray(f) for f in frames]
            pil_frames[0].save(
                str(target),
                save_all=True,
                append_images=pil_frames[1:],
                duration=int(1000 / fps_i),
                loop=0,
            )
        else:
            import imageio.v2 as imageio
            writer = imageio.get_writer(str(target), fps=fps_i, codec="libx264", pixelformat="yuv420p")
            for f in frames:
                # Ensure even dimensions for libx264
                fh, fw = f.shape[:2]
                f_even = f[: fh - (fh % 2), : fw - (fw % 2)]
                writer.append_data(f_even)
            writer.close()

        return f"OK: rendered {target.suffix.upper()} {output_path} ({n_frames} frames, {w}x{h}@{fps_i}fps, {target.stat().st_size} bytes)"
    except Exception as exc:
        return f"error: animation/video rendering failed: {exc}"
