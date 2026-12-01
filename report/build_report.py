"""Render report.md to report.html and report.pdf (headless Edge or Chrome).

    python report/build_report.py
"""
import os
import shutil
import subprocess

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
CSS = """
@page { size: Letter; margin: 0.6in 0.65in; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.38; color: #111; }
h1 { font-size: 16pt; margin: 0 0 4px; }
h2 { font-size: 12.5pt; margin: 14px 0 4px; border-bottom: 1px solid #ccc; padding-bottom: 2px; }
h3 { font-size: 10.8pt; margin: 10px 0 3px; }
p, li { margin: 3px 0; }
ul { padding-left: 18px; margin: 3px 0; }
table { border-collapse: collapse; margin: 6px 0; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2px 5px; text-align: left; vertical-align: top; }
th { background: #f1f1f1; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f6f6f6; border: 1px solid #ddd; padding: 5px 7px; font-size: 7.8pt; line-height: 1.3;
      white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
p.figs { text-align: center; margin: 6px 0 0; page-break-inside: avoid; }
p.figs img { margin: 0 6px; }
em { color: #333; }
"""


def find_browser():
    for path in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if os.path.exists(path):
            return path
    return shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("msedge")


def main():
    src = open(os.path.join(HERE, "report.md"), encoding="utf-8").read()
    body = markdown.markdown(src, extensions=["tables", "fenced_code"])
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>COMP 580 A2 report</title>"
            "<style>%s</style></head><body>%s</body></html>" % (CSS, body))
    html_path = os.path.join(HERE, "report.html")
    open(html_path, "w", encoding="utf-8").write(html)
    browser = find_browser()
    pdf_path = os.path.join(HERE, "report.pdf")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--print-to-pdf=" + pdf_path, "file:///" + html_path.replace(os.sep, "/")],
                   check=True, timeout=120)
    print("wrote", pdf_path)


if __name__ == "__main__":
    main()
