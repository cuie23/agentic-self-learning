# SPDX-License-Identifier: Apache-2.0
"""``asl-watch``: every live Drake episode on this machine, side by side in one page.

    uv run asl-watch            # then open http://localhost:8800
    uv run asl-watch --open --port 8800

Episodes run with ``execution.visualize`` (or ``asl.drake.bench --visualize``)
each draw to their own Meshcat; this page finds them in the viewer registry
(:mod:`asl.drake.viewers`) and tiles them, one to four per row, adding each
new episode as it starts and dropping it when it ends. Each pane's title
links to the full viewer. Everything listens on localhost only.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .viewers import live_viewers

__all__ = ["main"]

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>asl-watch</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 13px/1.4 system-ui, sans-serif; background: #111418; color: #d8dde3; }
  header { display: flex; gap: 16px; align-items: center; padding: 8px 14px; background: #1a1f25;
           border-bottom: 1px solid #2a3139; position: sticky; top: 0; z-index: 2; }
  header h1 { font-size: 14px; margin: 0; font-weight: 600; }
  header label { display: flex; gap: 6px; align-items: center; color: #9aa4ae; }
  select, input { background: #111418; color: #d8dde3; border: 1px solid #2a3139; border-radius: 4px; padding: 2px 6px; }
  #count { color: #9aa4ae; margin-left: auto; }
  #grid { display: grid; gap: 8px; padding: 8px; }
  .pane { background: #1a1f25; border: 1px solid #2a3139; border-radius: 6px; overflow: hidden;
          display: flex; flex-direction: column; }
  .pane .title { display: flex; justify-content: space-between; padding: 4px 8px; border-bottom: 1px solid #2a3139; }
  .pane .title a { color: #7fb4ff; text-decoration: none; }
  .pane .title .meta { color: #9aa4ae; }
  .pane iframe { border: 0; width: 100%; flex: 1; background: #1a1f25; }
  #empty { padding: 40px; text-align: center; color: #9aa4ae; }
  code { background: #1a1f25; padding: 1px 4px; border-radius: 3px; }
</style></head>
<body>
<header>
  <h1>asl-watch</h1>
  <label>per row <select id="cols"><option>1</option><option selected>2</option><option>3</option><option>4</option></select></label>
  <label>at most <select id="max"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>9</option><option>12</option></select></label>
  <label>filter <input id="filter" placeholder="task, batch, iteration" size="22"></label>
  <span id="count"></span>
</header>
<div id="grid"></div>
<div id="empty">No episodes are being drawn right now. Run with <code>execution.visualize</code> &gt; 0
(the Drake examples draw six per batch); new episodes appear here as they start.</div>
<script>
const grid = document.getElementById('grid'), panes = new Map();
const ctl = id => document.getElementById(id);
for (const id of ['cols', 'max']) ctl(id).value = localStorage.getItem('aslwatch.' + id) || ctl(id).value;
function layout() {
  const cols = +ctl('cols').value;
  grid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  const h = Math.max(260, (window.innerHeight - 60) / Math.ceil(Math.max(1, panes.size) / cols) - 12);
  for (const p of panes.values()) p.style.height = h + 'px';
}
function label(v) {
  return [v.task, v.iteration, v.batch].filter(Boolean).join(' · ') + ' · episode ' + v.episode;
}
async function refresh() {
  let viewers = [];
  try { viewers = await (await fetch('viewers.json', {cache: 'no-store'})).json(); } catch (e) { return; }
  const f = ctl('filter').value.toLowerCase();
  const shown = viewers.filter(v => !f || label(v).toLowerCase().includes(f) || (v.run || '').includes(f))
                       .slice(-(+ctl('max').value));
  const keep = new Set(shown.map(v => v.id));
  for (const [id, p] of panes) if (!keep.has(id)) { p.remove(); panes.delete(id); }
  for (const v of shown) {
    if (panes.has(v.id)) continue;
    const p = document.createElement('div');
    p.className = 'pane';
    p.innerHTML = `<div class="title"><a target="_blank"></a><span class="meta"></span></div><iframe></iframe>`;
    p.querySelector('a').href = v.url;
    p.querySelector('a').textContent = label(v);
    p.querySelector('.meta').textContent = v.run || '';
    p.querySelector('iframe').src = v.url;
    grid.appendChild(p);
    panes.set(v.id, p);
  }
  ctl('count').textContent = `${shown.length} shown / ${viewers.length} live`;
  ctl('empty').style.display = panes.size ? 'none' : 'block';
  layout();
}
for (const id of ['cols', 'max', 'filter'])
  ctl(id).addEventListener('input', () => { localStorage.setItem('aslwatch.' + id, ctl(id).value); refresh(); });
window.addEventListener('resize', layout);
refresh();
setInterval(refresh, 2000);
</script>
</body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - the http.server hook
        if self.path.split("?")[0] == "/viewers.json":
            body, kind = json.dumps(live_viewers()).encode(), "application/json"
        elif self.path.split("?")[0] in ("/", "/index.html"):
            body, kind = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asl-watch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("localhost", args.port), _Handler)
    url = f"http://localhost:{args.port}"
    print(f"asl-watch: {url}  ({len(live_viewers())} live episode viewers now; Ctrl-C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
