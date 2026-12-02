"""Render the Vision Agent's report as a self-contained HTML file."""
from __future__ import annotations

import base64
import html
from pathlib import Path


def _img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(path.stem)}">'


def write_html(report: dict, out_path: Path) -> None:
    d = out_path.parent
    e = html.escape
    cards = []
    for f in report["findings"]:
        badge = "pos" if f["positive"] else "neg"
        flag = ('<p class="warn">Image type does not match this model - output not reliable.</p>'
                if f["in_domain"] is False else "")
        probs = "".join(f"<li>{e(k)}: {v:.1%}</li>" for k, v in f["probabilities"].items())
        maps = "".join(f"<figure>{_img(d / fn)}<figcaption>{e(m.replace('_', ' '))}</figcaption></figure>"
                       for m, fn in f["explanations"].items())
        cards.append(f"""<section class="card">
  <h2>{e(f['disease'])}</h2>
  <p><span class="badge {badge}">{e(f['prediction'])}</span> confidence {f['confidence']:.1%}</p>
  {flag}<ul>{probs}</ul><div class="maps">{maps}</div></section>""")
    trace = "".join(f"<li><b>{e(s['step'])}</b> - {e(s['detail'])}</li>" for s in report["decision_trace"])
    mod = (f"{e(report['modality'])} ({report['modality_confidence']:.1%})"
           if report["modality"] else "not determined")
    out_path.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Multi-disease detection report</title>
<style>
 body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1d2433}}
 .card{{border:1px solid #d6dbe4;border-radius:8px;padding:1rem 1.25rem;margin:1rem 0}}
 .badge{{padding:.15rem .6rem;border-radius:4px;font-weight:600}}
 .pos{{background:#fde2e1;color:#9b1c1c}} .neg{{background:#def7ec;color:#03543f}}
 .warn{{color:#9a6700;font-weight:600}} .maps{{display:flex;gap:1rem;flex-wrap:wrap}}
 figure{{margin:0}} img{{width:224px;height:224px;border-radius:4px}} figcaption{{text-align:center;font-size:.85rem}}
 .note{{font-size:.85rem;color:#5b6475}}
</style></head><body>
<h1>Multi-disease detection report</h1>
<p class="note">{e(report['image'])} &middot; {e(report['generated_at'])} &middot; {report['runtime_s']} s</p>
<div style="display:flex;gap:1.5rem;align-items:flex-start">
 <figure>{_img(d / 'input.png')}<figcaption>input</figcaption></figure>
 <div><p><b>Detected modality:</b> {mod}</p><p>{e(report['summary'])}</p></div>
</div>
{''.join(cards)}
<section class="card"><h2>Agent decision trace</h2><ol>{trace}</ol></section>
<p class="note">Research prototype for an academic project. Not a medical device and not for clinical diagnosis.</p>
</body></html>""", encoding="utf-8")
