"""Standalone review page with embedded real PNGs. No external requests."""

import base64
import html
import json
import sys
from hashlib import sha256
from pathlib import Path


def report(folder):
    r = json.loads((folder / "result.json").read_text())

    def e(a):
        return html.escape(str(a))

    def link(name):
        data = (folder / name).read_bytes()
        return (
            "data:"
            + ("image/png" if name.endswith(".png") else "application/octet-stream")
            + ";base64,"
            + base64.b64encode(data).decode()
        )

    def picture(name, title, checksum=None):
        if checksum and sha256((folder / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(name)
        return f'<figure><a download="{name}" href="{link(name)}"><img src="{link(name)}"></a><figcaption>{e(title)}</figcaption></figure>'

    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VL Lab · 实验复核</title><style>
    body{margin:0;background:#f2f5f7;color:#172f42;font:16px/1.6 system-ui}header{background:#102838;color:#8aedd5;padding:18px 6%;font-size:22px;font-weight:bold}main{margin:2rem auto;max-width:1060px;padding:0 20px}section{background:white;border:1px solid #dbe4e8;padding:22px;border-radius:14px;margin:16px 0}article{display:flex;gap:16px}figure{margin:0;flex:1}img{display:block;width:100%;border-radius:10px}figcaption,p{color:#516b7f;margin-top:9px}b,a{color:#00796d}a{margin-right:14px}figure a{margin:0}h2{margin:0 0 15px}span{color:#a34813}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:600px){article{display:grid;grid-template-columns:1fr 1fr}}</style>
    <header>VL Lab　/　单样本复核</header><main>"""
    page += f"<h1>{e(r['source'])} → {e(r['target'])}　目标类别实验</h1><p>{e(r['id'])}　·　{e(r['device'])}　·　{e(r.get('qwen_path', 'Qwen2.5-VL'))}　·　预算 {r['eps']}/255　·　迭代方法 {r['steps']} 步</p>"
    page += f"<section><b>{e(r['prompt'])}</b><p>原图回答　{e(r.get('original'))}　　 目标图回答　{e(r.get('reference'))}</p>点击图片下载 PNG。单样本结果不能估计总体成功率。single 为单编码器实验，mini 为自训网络。官方运行版本见原始记录。</section>"
    for x in r["rows"]:
        m = x["method"]
        page += f"<section><h2>{e(m)}　<span>{e(x['status'])}</span></h2>"
        if "sha256" in x:
            page += (
                "<article>"
                + picture("source.png", "原图", r["source_sha"])
                + picture("target.png", "目标图", r["target_sha"])
                + picture(m + "-diff.png", "像素绝对差 ×12")
                + picture(m + ".png", "模型回答 · " + x.get("answer", "无"), x["sha256"])
                + "</article>"
            )
            page += f"<p>L∞　{x['linf']}/255　　 PSNR　{x['psnr']} dB　　 SSIM　{x['ssim']}　　 LPIPS　{e(x.get('lpips', '—'))}　　 生成阶段（含进程启动与保存）　{x['seconds']} s</p>"
        if "error" in x:
            page += e(x["error"])
        page += "</section>"
    for f in ("results.csv", "result.json"):
        page += f'<a download="{f}" href="{link(f)}">下载 {f}</a>'
    page += (
        "<section><details><summary>查看原始记录与损失曲线数据</summary><pre>"
        + e(json.dumps(r, ensure_ascii=False, indent=2))
        + "</pre></details></section></main></html>"
    )
    (folder / "report.html").write_text(page)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
