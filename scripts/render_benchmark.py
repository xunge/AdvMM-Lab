"""Optional offline report renderer. Requires Markdown 3.x."""

from pathlib import Path

import markdown

root = Path(__file__).resolve().parents[1] / "docs/benchmark"
notes, appendix = (root / "README.md").read_text().split("## 复核", 1)
tables = (root / "tables.md").read_text().split("\n", 1)[1]
body = markdown.markdown(
    notes + "\n" + tables + "\n## 复核" + appendix, extensions=["tables", "fenced_code"]
)
html = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>多模态模型定向扰动评测 · VL Lab</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:4vw 22px 90px;max-width:1090px;color:#1a2637;font:16px/1.8 system-ui,sans-serif}
header{font:600 13px monospace;letter-spacing:.13em;color:#146558;border-top:5px solid;padding:20px 0}
h1{font-size:clamp(26px,4vw,40px);margin:0}h2{margin:2em 0 .7em;font-size:21px;break-after:avoid}
a{color:#12695d;text-underline-offset:4px}li{margin-bottom:8px}
div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font:14px/1.6 system-ui;width:100%;font-variant-numeric:tabular-nums}
tr{break-inside:avoid}th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #dee5ea}
th{background:#e5f1ee;color:#164a44}th:first-child,td:first-child{text-align:left}
tr:nth-child(even){background:#f7f9fa}pre{padding:16px;overflow:auto;background:#f3f6f7;font-size:13px}
@media print{body{padding:0;font-size:11pt}table{font-size:9pt}td,th{padding:5px}pre{white-space:pre-wrap;overflow-wrap:anywhere}@page{size:A4 landscape;margin:14mm}}
</style>
<header>VL LAB &nbsp; / &nbsp; 2026.12.27 &nbsp; / &nbsp; 400 PAIRS</header>
"""
(root / "report.html").write_text(
    html
    + body.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    + "\n</html>\n"
)
