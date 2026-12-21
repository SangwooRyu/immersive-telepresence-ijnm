"""Small live dashboard for simulation experiment metadata and rewards."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VV-Sim</title>
  <style>
    :root { color-scheme: light; --bg:#f5f6f8; --panel:#fff; --ink:#1d2430; --muted:#667085; --line:#d9dee7; --blue:#2563eb; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--ink); font:14px system-ui,sans-serif; }
    header { padding:18px 24px; background:var(--panel); border-bottom:1px solid var(--line); }
    h1 { margin:0 0 10px; font-size:20px; }
    .info { display:flex; flex-wrap:wrap; gap:8px 24px; color:var(--muted); }
    .info strong { color:var(--ink); font-weight:600; }
    main { max-width:1200px; margin:20px auto; padding:0 20px; }
    section { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px; }
    .title { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
    h2 { margin:0; font-size:16px; }
    #status { color:var(--muted); font-size:12px; }
    .charts { display:grid; grid-template-columns:1fr; gap:18px; }
    canvas { width:100%; height:280px; display:block; }
  </style>
</head>
<body>
  <header>
    <h1>VV-Sim Training</h1>
    <div class="info" id="experiment">Loading experiment...</div>
  </header>
  <main>
    <div class="charts">
      <section><div class="title"><h2>Episode mean reward</h2><span id="status">Waiting for rewards...</span></div><canvas id="rewardChart" width="1100" height="280"></canvas></section>
      <section><div class="title"><h2>Reward components</h2></div><canvas id="componentChart" width="1100" height="280"></canvas></section>
      <section><div class="title"><h2>Live reward components</h2></div><canvas id="liveComponentChart" width="1100" height="280"></canvas></section>
    </div>
  </main>
  <script>
    function draw(canvasId, series, xLabel) {
      const chart = document.getElementById(canvasId), ctx = chart.getContext("2d");
      const w = chart.width, h = chart.height, pad = 48;
      ctx.clearRect(0, 0, w, h); ctx.strokeStyle = "#d9dee7"; ctx.fillStyle = "#667085";
      ctx.font = "12px system-ui";
      const values = series.flatMap(s => s.values);
      if (!values.length) { ctx.fillText("No data yet", pad, h / 2); return; }
      const ys = values;
      const dataLo = Math.min(...ys), dataHi = Math.max(...ys);
      const dataSpan = Math.max(dataHi - dataLo, 1e-6);
      const yPad = Math.max(dataSpan * 0.05, 0.02);
      const lo = dataLo - yPad, hi = dataHi + yPad;
      const span = hi - lo;
      for (let i = 0; i <= 4; i++) {
        const y = pad + (h - 2 * pad) * i / 4, value = hi - span * i / 4;
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
        ctx.fillText(value.toFixed(2), 4, y + 4);
      }
      series.forEach((s, si) => { ctx.strokeStyle = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c"][si % 5]; ctx.lineWidth = 2; ctx.beginPath();
        s.values.forEach((value, i) => { const x = pad + (w - 2 * pad) * (s.values.length === 1 ? 0.5 : i / (s.values.length - 1)); const y = pad + (h - 2 * pad) * (hi - value) / span; if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }); ctx.stroke();
        ctx.fillStyle = ctx.strokeStyle; ctx.fillText(s.name, pad + si * 100, 16);
      });
      ctx.fillStyle = "#667085"; ctx.fillText(xLabel || "episode", w / 2 - 20, h - 8);
    }
    const LIVE_WINDOW_POINTS = 100;
    async function refresh() {
      const [summary, rewards, live] = await Promise.all([
        fetch("/api/summary", {cache:"no-store"}).then(r => r.json()),
        fetch("/api/rewards", {cache:"no-store"}).then(r => r.json()),
        fetch("/api/live", {cache:"no-store"}).then(r => r.json())
      ]);
      const fields = [["run", summary.run_name], ["episodes", summary.train_episodes],
        ["episode length", summary.episode_length], ["timestep", summary.timestep_ms + " ms"],
        ["max clients", summary.max_num_clients], ["status", summary.status]];
      document.getElementById("experiment").innerHTML = fields.map(x => `<span>${x[0]}: <strong>${x[1] ?? "-"}</strong></span>`).join("");
      document.getElementById("status").textContent = rewards.length || live.length
        ? `episodes: ${rewards.length}, live points: ${live.length}`
        : "Waiting for rewards...";
      draw("rewardChart", [{name:"mean reward", values:rewards.map(r => Number(r.episode_mean_reward))}]);
      const names = ["received_qoe", "provided_qoe", "resource_violation"];
      draw("componentChart", names.map(name => ({name, values:rewards.map(r => Number((r.components || {})[name] || 0))})));
      const currentEpisode = live.length ? live[live.length - 1].episode : null;
      const currentEpisodeRows = currentEpisode === null
        ? []
        : live.filter(r => r.episode === currentEpisode);
      const episodePoints = Number(summary.episode_length) || LIVE_WINDOW_POINTS;
      const liveWindow = currentEpisodeRows.slice(-Math.max(episodePoints, LIVE_WINDOW_POINTS));
      draw("liveComponentChart", names.map(name => ({name, values:liveWindow.map(r => Number((r.components || {})[name] || 0))})), "time");
    }
    refresh(); setInterval(refresh, 2000);
  </script>
</body>
</html>"""


def read_rewards(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                if "episode" in row and "episode_mean_reward" in row:
                    rows.append(row)
            except json.JSONDecodeError:
                continue
    return rows


def read_live(path, max_bytes=8 * 1024 * 1024):
    if not path or not os.path.exists(path):
        return []
    # The dashboard only displays the current episode. Reading the entire
    # append-only history every two seconds becomes increasingly expensive.
    # A tail large enough for a full episode keeps the endpoint bounded.
    with open(path, "rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - max_bytes), os.SEEK_SET)
        if size > max_bytes:
            stream.readline()
        data = stream.read().decode("utf-8", errors="ignore")
    rows = []
    for line in data.splitlines():
        try:
            row = json.loads(line)
            if "episode" in row and "interval" in row:
                rows.append(row)
        except json.JSONDecodeError:
            continue
    return rows


class DashboardServer:
    def __init__(
        self,
        rewards_path,
        experiment,
        host="127.0.0.1",
        port=8765,
        live_metrics_path=None,
    ):
        self.rewards_path = rewards_path
        self.live_metrics_path = live_metrics_path
        self.experiment = dict(experiment)
        self.host = host
        self.port = int(port)
        self.httpd = None
        self.thread = None

    @property
    def url(self):
        return f"http://{self.host}:{self.port}"

    def start(self):
        html = INDEX_HTML
        rewards_path = self.rewards_path
        live_metrics_path = self.live_metrics_path
        experiment = self.experiment

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self._send(200, html.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/summary":
                    self._send(200, json.dumps(experiment).encode(), "application/json")
                elif self.path == "/api/rewards":
                    self._send(200, json.dumps(read_rewards(rewards_path)).encode(), "application/json")
                elif self.path == "/api/live":
                    self._send(200, json.dumps(read_live(live_metrics_path)).encode(), "application/json")
                else:
                    self._send(404, b"not found", "text/plain")

            def log_message(self, *_args):
                return

            def _send(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
