"""Small, dependency-free experiment dashboard served by the Edge process.

The browser reads one cached snapshot from the Edge.  It never contacts clients;
client resource/QoE data comes from the telemetry already pushed to EdgeService.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Any, Callable


HTML = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VV Emulation Dashboard</title><style>
:root{--ink:#183b4b;--muted:#6b7d85;--line:#d7e1e5;--edge:#e8f2f6;--client:#f3f7f8;--accent:#147d92}
*{box-sizing:border-box}body{margin:0;background:#f7fafb;color:var(--ink);font:13px/1.35 Inter,system-ui,sans-serif}
.wrap{max-width:1800px;margin:auto;padding:20px}.top{display:flex;justify-content:space-between;align-items:end;border-bottom:2px solid var(--ink);padding:4px 4px 14px;margin-bottom:16px}.top h1{font-size:25px;margin:0}.meta{color:var(--muted)}
.client-panel{padding-top:128px}
.columns{display:grid;grid-template-columns:minmax(440px,1.1fr) 150px minmax(520px,1.35fr);gap:14px;align-items:start}.section-title{text-align:center;font-weight:800;font-size:18px;margin:0 0 9px}.edge-panel,.client-panel{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:white}.edge-status{height:128px;padding:14px;background:var(--edge);border-bottom:1px solid var(--line)}.node-title{font-weight:800;font-size:18px;margin-bottom:9px}.metric{display:flex;justify-content:space-between;color:var(--muted);gap:12px}.metric b{color:var(--ink);font-variant-numeric:tabular-nums}.edge-status .metric{display:inline-flex;margin-right:16px}.pipe-grid{display:grid;grid-template-columns:92px 1fr;grid-template-rows:repeat(3,1fr);height:130px;min-height:130px;background:var(--edge);border-top:1px solid var(--line)}.pipe-grid .label{padding:12px 8px;font-weight:700;color:var(--muted);border-right:1px dashed #abc0c7}.row-label{grid-row:span 3}.pipe-name-cell{padding:8px;color:var(--muted);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;border-bottom:1px dashed #abc0c7}.pipe-name-cell:nth-last-child(2){border-bottom:0}.pipe{padding:8px;border-bottom:1px dashed #abc0c7}.pipe:last-child{border:0}.tasks{display:flex;flex-wrap:wrap;gap:5px;align-content:flex-start}.task{border:1px solid #82aab4;border-radius:5px;padding:5px 6px;background:white;font-size:11px;font-weight:650}.task.edge{background:#d4eef3;border-color:#16859a}.task.inactive{opacity:.48;border-style:dashed}.task-state{display:block;font-size:10px;color:var(--muted);font-weight:500}.empty{height:26px;border:1px dashed #c7d5d9;border-radius:5px;color:#a3b1b6;text-align:center;padding:4px;font-size:11px}
.client-row{border-top:1px solid var(--line);padding:10px 12px;background:#fff;height:130px;min-height:130px}.client-row:first-child{border-top:0}.client-row h3{margin:0 0 8px;font-size:14px}.client-content{display:grid;grid-template-columns:minmax(280px,1fr) 180px;gap:12px}.client-pipes{display:grid;grid-template-columns:92px 1fr;grid-template-rows:repeat(3,1fr);height:96px;background:var(--client);border:1px solid var(--line);border-radius:8px;overflow:hidden}.client-status{border-left:1px dashed #abc0c7;padding-left:12px}.status-label{color:var(--muted);font-weight:700;font-size:11px;margin:8px 0 3px;text-transform:uppercase}.qoe{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px}.qoe .metric{display:block}.qoe .metric b{display:block;margin-top:2px}.network{padding-top:128px}.network-row{height:130px;display:flex;align-items:center;justify-content:center;border-top:1px solid var(--line)}.net-card{width:132px;border:1px solid var(--line);border-radius:10px;background:white;padding:8px;text-align:center}.arrow{font-size:22px;color:var(--accent);line-height:1}.net-label{font-size:11px;color:var(--muted);font-weight:700}.net-value{font-size:14px;font-weight:800;margin-top:2px}.offline{color:#b85b4f}@media(max-width:1100px){.columns{grid-template-columns:1fr}.network{padding-top:0}.network-row{display:inline-flex;width:49%;border-top:0}.client-content{grid-template-columns:1fr}.client-status{border-left:0;border-top:1px dashed #abc0c7;padding:8px 0 0}.columns>.section-title{margin-top:8px}}
/* The three pipeline bands and the client row share one fixed vertical rhythm. */
.edge-panel{display:grid;grid-template-columns:132px 1fr}.edge-panel>.edge-status{grid-column:1;grid-row:1;height:auto}.edge-panel>#edgeRows{grid-column:2;grid-row:1}.client-panel{padding-top:0}.network{padding-top:0}.pipe-grid{height:145px;min-height:145px}.edge-client-rows .client-row{height:180px;min-height:180px;padding:10px 12px}.client-row{height:180px;min-height:180px}.client-pipes{height:145px}.network-row{height:180px}.client-status{display:grid;grid-template-columns:1fr 1fr;gap:14px;border-left:1px dashed #abc0c7;padding-left:12px}.client-status>.status-label{grid-column:auto}.client-status>.qoe{min-width:0}.task.edge{background:#d4eef3;border-color:#16859a}
.edge-panel{display:grid;grid-template-columns:145px minmax(0,1fr)}.edge-panel>.edge-status{grid-column:1;grid-row:1}.edge-panel>#edgeRows{grid-column:2;grid-row:1}.client-panel{padding:0}.network{padding:0}.side-row,.client-side-row{height:150px;min-height:150px;border-bottom:1px solid var(--line);overflow:hidden}.side-row:last-child,.client-side-row:last-child{border-bottom:0}.side-row{display:grid;grid-template-columns:64px 78px minmax(0,1fr);grid-template-rows:repeat(3,1fr);background:var(--edge)}.side-client-id{grid-row:1/4;padding:10px 8px;font-weight:800;color:var(--ink);border-right:1px dashed #abc0c7}.side-pipeline-label{padding:9px 7px;color:var(--muted);font-size:11px;font-weight:800;text-transform:uppercase;border-bottom:1px dashed #abc0c7}.side-tasks{min-width:0;padding:7px 8px;border-bottom:1px dashed #abc0c7;display:flex;flex-wrap:wrap;gap:5px;align-content:flex-start}.side-row>*:nth-last-child(-n+2){border-bottom:0}.client-side-row{display:grid;grid-template-columns:52px minmax(245px,1fr) minmax(280px,.85fr);background:#fff}.client-side-row>.side-client-id{grid-column:1;grid-row:1;padding:10px 5px;border-right:1px dashed #abc0c7}.client-task-area{display:grid;grid-template-columns:78px minmax(0,1fr);grid-template-rows:repeat(3,1fr);min-width:0;background:var(--client);border-right:1px dashed #abc0c7}.client-task-area .side-pipeline-label{padding-left:8px}.client-task-area .side-tasks{padding-left:8px}.client-info-area{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px 12px;min-width:0}.client-info-area .metric{font-size:12px}.client-info-title{font-size:10px;color:var(--muted);font-weight:800;text-transform:uppercase;margin-bottom:6px}.network-row{height:150px}.network .net-card{width:118px}
.edge-panel>.edge-status{height:auto;align-self:stretch}
.edge-panel{grid-template-columns:175px minmax(0,1fr)}.edge-status .metric{display:flex;margin:7px 0;white-space:nowrap}.edge-status .edge-network-metric{display:block;margin-top:14px}.edge-network-metric span,.edge-network-metric b{display:block}.side-row{grid-template-columns:64px 105px minmax(0,1fr)}.client-side-row{grid-template-columns:72px minmax(245px,1fr) minmax(280px,.85fr)}.client-task-area{grid-template-columns:105px minmax(0,1fr)}.task-state{display:inline-block;width:7px;height:7px;margin-left:5px;border-radius:50%;background:#e04c4c;vertical-align:middle}.task.inactive .task-state{background:#cbd4d7}.task-state:empty{display:none}.net-card{display:flex;flex-direction:column;align-items:center;gap:0;padding:6px 8px}.net-flow{display:flex;flex-direction:column;align-items:center;gap:0;line-height:1.05}.net-flow+.net-flow{margin-top:8px;padding-top:7px;border-top:1px dashed #abc0c7}.net-card .arrow{font-size:17px}.qoe{display:grid;grid-template-columns:1fr 1fr;gap:4px 10px}.qoe .metric{display:block}.qoe .metric b{display:block;margin-top:1px}
</style></head><body><main class="wrap"><div class="top"><h1>VV Emulation · Experiment Dashboard</h1><div class="meta" id="meta">connecting…</div></div>
<div class="columns"><section><h2 class="section-title">Edge</h2><div class="edge-panel"><div class="edge-status"><div class="node-title">Edge status</div><div id="edgeMetrics"></div></div><div id="edgeRows"></div></div></section>
<section><h2 class="section-title">Network</h2><div id="network" class="network"></div></section>
<section><h2 class="section-title">Clients</h2><div class="client-panel" id="clients"></div></section></div></main>
<script>
const names={self:['Landmark Detection','Motion Estimation'],peer:['Deformation','Rendering'],personalization:['Personalization']};
const labels={self:'Self',peer:'Peer',personalization:'Personalization'};
const f=(v,suffix='')=>`${Number(v||0).toFixed(1)}${suffix}`;
function metrics(r){return `<div class="metric"><span>CPU</span><b>${f(r.cpu_util,'%')}</b></div><div class="metric"><span>GPU</span><b>${f(r.gpu_util,'%')}</b></div><div class="metric"><span>RAM</span><b>${f(r.ram_util,'%')}</b></div><div class="metric"><span>VRAM</span><b>${f(r.vram_util,'%')}</b></div>`}
function tasks(list){return list.length?list.map(t=>`<span class="task ${t.placement==='edge'?'edge':''} ${t.active===false?'inactive':''}">${t.name||t}${t.active===undefined?'':`<span class="task-state" title="${t.active?'active':'inactive'}"></span>`}</span>`).join(''):'<div class="empty">—</div>'}
function pipeCells(c,side){return Object.keys(names).map(k=>`<div class="pipe-name-cell">${labels[k]}</div><div class="pipe"><div class="tasks">${tasks((c.pipelines[k]||[]).filter(t=>t.placement===side))}</div></div>`).join('')}
function placementTasks(c,key,side){return tasks((c.pipelines[key]||[]).filter(t=>t.placement===side))}
function sideRow(c,side){return `<div class="${side==='client'?'client-side-row':'side-row'}"><div class="side-client-id">${c.id}</div>${side==='client'?`<div class="client-task-area"><div class="side-pipeline-label">Self</div><div class="side-tasks">${placementTasks(c,'self','client')}</div><div class="side-pipeline-label">Peer</div><div class="side-tasks">${placementTasks(c,'peer','client')}</div><div class="side-pipeline-label">Personalization</div><div class="side-tasks">${placementTasks(c,'personalization','client')}</div></div><div class="client-info-area"><div><div class="client-info-title">Resources</div>${metrics(c.resources||{})}</div><div><div class="client-info-title">QoE / QoS · peer avg.</div><div class="qoe"><div class="metric"><span>PSNR</span><b>${f((c.qoe||{}).psnr,' dB')}</b></div><div class="metric"><span>E2E Latency</span><b>${f((c.qoe||{}).latency,' ms')}</b></div><div class="metric"><span>Peer FPS</span><b>${f((c.qoe||{}).fps)}</b></div><div class="metric"><span>Self FPS</span><b>${f((c.qoe||{}).self_fps)}</b></div></div></div></div>`:`<div class="side-pipeline-label">Self</div><div class="side-tasks">${placementTasks(c,'self','edge')}</div><div class="side-pipeline-label">Peer</div><div class="side-tasks">${placementTasks(c,'peer','edge')}</div><div class="side-pipeline-label">Personalization</div><div class="side-tasks">${placementTasks(c,'personalization','edge')}</div>`}</div>`}
function pipeLabels(){return `<div class="label">Pipeline</div>${Object.keys(names).map(k=>`<div class="label">${labels[k]}</div>`).join('')}`}
function render(d){let edge=d.edge||{}, clients=Object.values(d.clients||{});document.getElementById('meta').textContent=`${d.experiment_id||'experiment'} · updated ${new Date(d.timestamp_ms).toLocaleTimeString()}`;
document.getElementById('edgeMetrics').innerHTML=metrics(edge)+`<div class="edge-network-metric"><span>Uplink Tx</span><b>${f(d.network?.uplink_mbps,' Mbps')}</b></div><div class="edge-network-metric"><span>Downlink Tx</span><b>${f(d.network?.downlink_mbps,' Mbps')}</b></div>`;document.getElementById('edgeRows').innerHTML=clients.map(c=>sideRow(c,'edge')).join('');
document.getElementById('clients').innerHTML=clients.map(c=>sideRow(c,'client')).join('')||'<div class="client-side-row offline">Waiting for client telemetry…</div>';
document.getElementById('network').innerHTML=Object.values(clients).map(c=>`<div class="network-row"><div class="net-card"><div class="net-flow"><div class="net-label">uplink Tx</div><div class="arrow">←</div><div class="net-value">${f(c.network?.uplink_mbps,' Mbps')}</div></div><div class="net-flow"><div class="net-label">downlink Tx</div><div class="arrow">→</div><div class="net-value">${f(c.network?.downlink_mbps,' Mbps')}</div></div></div></div>`).join('')||'<div class="offline">Waiting for client telemetry…</div>'}
async function poll(){try{let r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error(r.status);render(await r.json())}catch(e){document.getElementById('meta').textContent='dashboard state unavailable'}setTimeout(poll,1000)}poll();
</script></body></html>'''


def _rendering_tasks(placement: dict[str, Any]) -> list[dict[str, str]]:
    """Summarize the number of peers rendered at each execution location."""
    peer_ids = list(placement.get("rendering_peer_ids", []))
    edge_peer_ids = set(placement.get("edge_rendering_peer_ids", []))
    edge_count = sum(peer_id in edge_peer_ids for peer_id in peer_ids)
    client_count = len(peer_ids) - edge_count
    return [
        {"name": f"rendering ({count})", "placement": location}
        for location, count in (("client", client_count), ("edge", edge_count))
        if count
    ]


class DashboardServer:
    """HTTP server with a one-second cached state sampler."""

    def __init__(self, bind: str, runtime: Any, experiment_id: str, client_ids: list[str], interval_sec: float = 1.0):
        self.runtime = runtime
        self.experiment_id = experiment_id
        self.client_ids = list(client_ids)
        self.interval_sec = max(float(interval_sec), 0.25)
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {"experiment_id": experiment_id, "timestamp_ms": int(time.time() * 1000), "clients": {}}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/" or self.path == "/index.html":
                    owner._send(self, 200, HTML.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/state":
                    with owner.lock:
                        body = json.dumps(owner.state, separators=(",", ":")).encode()
                    owner._send(self, 200, body, "application/json")
                else:
                    owner._send(self, 404, b"not found", "text/plain")
            def log_message(self, *_args):
                return

        self.http = ThreadingHTTPServer((bind.split(":")[0], int(bind.rsplit(":", 1)[1])), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, name="emulation-dashboard", daemon=True)
        self.sampler = threading.Thread(target=self._sample_loop, name="emulation-dashboard-sampler", daemon=True)
        self.stop_event = threading.Event()

    def start(self) -> None:
        self.thread.start(); self.sampler.start()

    def close(self) -> None:
        self.stop_event.set(); self.http.shutdown(); self.http.server_close()
        self.thread.join(timeout=1); self.sampler.join(timeout=1)

    def _send(self, handler, status: int, body: bytes, content_type: str) -> None:
        handler.send_response(status); handler.send_header("Content-Type", content_type); handler.send_header("Content-Length", str(len(body))); handler.send_header("Cache-Control", "no-store"); handler.end_headers(); handler.wfile.write(body)

    def _sample_loop(self) -> None:
        while not self.stop_event.is_set():
            snapshot = self._snapshot()
            with self.lock: self.state = snapshot
            self.stop_event.wait(self.interval_sec)

    def _snapshot(self) -> dict[str, Any]:
        monitor = self.runtime.resource_monitor
        latest = monitor.latest_client_samples()
        raw = monitor.snapshot()
        uplink = dict(raw.get("uplink", {}).get("uplink_mbps_by_client", {}))
        placement_state = dict(self.runtime.orchestrator.status().get("placements", {}))
        clients: dict[str, dict[str, Any]] = {}
        for client_id in self.client_ids or sorted(set(latest) | set(placement_state)):
            sample = dict(latest.get(client_id, {}))
            peer_values = [
                dict(value)
                for value in dict(sample.get("peer_quality", {})).values()
                if isinstance(value, dict)
            ]

            def avg(key: str) -> float:
                values = [float(value[key]) for value in peer_values if value.get(key) is not None]
                return sum(values) / len(values) if values else 0.0

            placement = dict(placement_state.get(client_id, {}))
            self_placement = dict(placement.get("self_pipeline", {}))
            peer_placement = dict(placement.get("peer_rendering", {}))
            personalization_placement = dict(placement.get("personalization", {}))
            pipelines = {
                "self": [
                    {"name": name, "placement": "edge" if name in self_placement.get("edge_task_names", []) else "client"}
                    for name in self_placement.get("task_names", ["landmark", "motion"])
                ],
                "peer": _rendering_tasks(peer_placement),
                "personalization": [
                    {"name": name, "placement": "edge" if name in personalization_placement.get("edge_task_names", []) else "client"}
                    for name in personalization_placement.get("task_names", [])
                ],
            }
            resources = dict(sample.get("resources", {}))
            network = dict(sample.get("network", {}))
            clients[client_id] = {
                "id": client_id,
                "pipelines": pipelines,
                "resources": resources,
                "network": {
                    "uplink_mbps": float(dict(uplink).get(client_id, 0.0)),
                    "downlink_mbps": float(network.get("downlink_mbps", resources.get("downlink_mbps", 0.0))),
                },
                "qoe": {"psnr": avg("psnr_avg"), "latency": avg("e2e_avg_ms"), "fps": avg("rendering_fps"), "self_fps": float(dict(sample.get("self", {})).get("fps", 0.0))},
            }
        downlink = sum(client["network"]["downlink_mbps"] for client in clients.values())
        return {"experiment_id": self.experiment_id, "timestamp_ms": int(time.time() * 1000), "edge": dict(raw.get("edge_resources", {})), "network": {"uplink_mbps": sum(float(v) for v in uplink.values()), "downlink_mbps": downlink}, "clients": clients}
