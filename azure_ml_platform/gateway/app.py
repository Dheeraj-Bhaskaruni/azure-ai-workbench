"""Platform API Gateway — single entry point for all services.

Routes requests to appropriate microservices and provides:
- Service health dashboard
- Cross-service workflow triggers
- Unified API documentation
- Event history
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from azure_ml_platform.shared.config import PlatformConfig
from azure_ml_platform.shared.event_bus import EventBus
from azure_ml_platform.shared.service_registry import ServiceRegistry, ServiceStatus
from azure_ml_platform.orchestrator.workflows import PlatformOrchestrator

# ── Globals ──────────────────────────────────────────────────────

config = PlatformConfig()
event_bus = EventBus()
registry = ServiceRegistry()
orchestrator = PlatformOrchestrator(config, event_bus)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Register all services
    registry.register("data-pipeline", config.services.data_pipeline, description="LLM Data Pipeline & NLP")
    registry.register("rag-assistant", config.services.rag_assistant, description="RAG Product Assistant")
    registry.register("mlops-platform", config.services.mlops_platform, description="MLOps & Model Registry")
    registry.register("model-serving", config.services.model_serving, health_endpoint="/live", description="Model Optimization & Serving")
    yield


app = FastAPI(
    title="Azure ML Platform Gateway",
    description="Unified API gateway for the Azure ML Platform — routes to all microservices",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ───────────────────────────────────────────────

class ProxyRequest(BaseModel):
    method: str = "GET"
    path: str = "/"
    body: Optional[dict[str, Any]] = None


class WorkflowRequest(BaseModel):
    workflow: str = "full_pipeline"
    params: dict[str, Any] = {}


# ── Health & Status ──────────────────────────────────────────────

@app.get("/health")
async def gateway_health():
    return {"status": "healthy", "service": "gateway", "platform": config.name}


@app.get("/status")
async def platform_status():
    """Check health of all platform services."""
    await registry.check_all()
    return registry.summary()


@app.get("/services")
async def list_services():
    """List all registered services."""
    return [
        {
            "name": svc.name,
            "url": svc.url,
            "status": svc.status.value,
            "response_time_ms": round(svc.response_time_ms, 1),
            "metadata": svc.metadata,
        }
        for svc in registry.all_services()
    ]


# ── Service Proxy ────────────────────────────────────────────────

@app.api_route("/proxy/{service_name}/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy_to_service(service_name: str, path: str, request: Request):
    """Proxy requests to any registered service."""
    svc = registry.get(service_name)
    if not svc:
        raise HTTPException(status_code=404, detail=f"Service '{service_name}' not found")

    url = f"{svc.url}/{path}"
    body = await request.body()

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.request(
                method=request.method,
                url=url,
                content=body,
                headers={"content-type": request.headers.get("content-type", "application/json")},
            )
            return resp.json()
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail=f"Service '{service_name}' is unreachable")
        except Exception as e:
            raise HTTPException(status_code=502, detail=str(e))


# ── Workflows ────────────────────────────────────────────────────

@app.post("/workflows/run")
async def run_workflow(req: WorkflowRequest):
    """Trigger a cross-service workflow."""
    if req.workflow == "full_pipeline":
        result = await orchestrator.run_full_pipeline(**req.params)
    elif req.workflow == "model_comparison":
        result = await orchestrator.run_model_comparison()
    else:
        raise HTTPException(status_code=400, detail=f"Unknown workflow: {req.workflow}")
    return result.to_dict()


@app.get("/workflows/history")
async def workflow_history():
    """Get history of all workflow runs."""
    return orchestrator.get_runs()


# ── Events ───────────────────────────────────────────────────────

@app.get("/events")
async def event_history(event_type: Optional[str] = None, limit: int = 50):
    """Get platform event history."""
    return event_bus.get_history(event_type=event_type, limit=limit)


# ── Dashboard ────────────────────────────────────────────────────

DASHBOARD_HTML = """<!DOCTYPE html>
<html>
<head>
    <title>LLM Forge - Azure ML Platform</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        *{margin:0;padding:0;box-sizing:border-box}
        :root{
            --bg:#0a0e17;--bg2:#111827;--bg3:#1a2332;--bg4:#0d1520;
            --border:#1e2d3d;--border2:#2a3a4a;
            --text:#e8edf3;--text2:#8899aa;--text3:#5a6a7a;
            --blue:#3b82f6;--blue-dim:#1e3a5f;
            --green:#10b981;--green-dim:#064e3b;
            --red:#ef4444;--red-dim:#7f1d1d;
            --amber:#f59e0b;--amber-dim:#78350f;
            --purple:#8b5cf6;--purple-dim:#4c1d95;
            --cyan:#06b6d4;
        }
        html,body{height:100%;font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text)}
        body{overflow-x:hidden}

        /* Header */
        .header{
            background:linear-gradient(135deg,#0c1929 0%,#122244 40%,#1a1040 100%);
            padding:32px 40px;position:relative;overflow:hidden;
            border-bottom:1px solid rgba(59,130,246,0.15);
        }
        .header::before{
            content:'';position:absolute;top:-50%;right:-20%;width:600px;height:600px;
            background:radial-gradient(circle,rgba(59,130,246,0.08) 0%,transparent 70%);
            pointer-events:none;
        }
        .header::after{
            content:'';position:absolute;bottom:-50%;left:10%;width:400px;height:400px;
            background:radial-gradient(circle,rgba(139,92,246,0.06) 0%,transparent 70%);
            pointer-events:none;
        }
        .header-inner{max-width:1280px;margin:0 auto;position:relative;display:flex;justify-content:space-between;align-items:center}
        .header-left h1{font-size:28px;font-weight:800;letter-spacing:-0.03em;
            background:linear-gradient(135deg,#60a5fa 0%,#a78bfa 50%,#06b6d4 100%);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
        }
        .header-left p{color:var(--text2);margin-top:6px;font-size:14px;font-weight:400}
        .header-right{display:flex;gap:12px;align-items:center}
        .header-badge{
            display:flex;align-items:center;gap:6px;
            background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.2);
            border-radius:20px;padding:6px 14px;font-size:12px;font-weight:600;color:var(--green);
        }
        .header-badge .dot{width:8px;height:8px;border-radius:50%;background:var(--green);
            animation:pulse 2s ease-in-out infinite;box-shadow:0 0 8px rgba(16,185,129,0.4)}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
        .azure-badge{
            background:rgba(59,130,246,0.1);border:1px solid rgba(59,130,246,0.2);
            border-radius:20px;padding:6px 14px;font-size:12px;font-weight:500;color:var(--blue);
        }

        .container{max-width:1280px;margin:0 auto;padding:28px 40px 60px}

        /* Metric Cards */
        .metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:36px}
        .metric{
            background:var(--bg2);border:1px solid var(--border);border-radius:14px;
            padding:22px 24px;position:relative;overflow:hidden;transition:border-color .2s;
        }
        .metric:hover{border-color:var(--border2)}
        .metric::after{
            content:'';position:absolute;top:0;right:0;width:80px;height:80px;
            border-radius:0 0 0 80px;opacity:0.06;
        }
        .metric:nth-child(1)::after{background:var(--blue)}
        .metric:nth-child(2)::after{background:var(--green)}
        .metric:nth-child(3)::after{background:var(--purple)}
        .metric:nth-child(4)::after{background:var(--amber)}
        .metric-label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:var(--text3);margin-bottom:8px}
        .metric-value{font-size:36px;font-weight:800;letter-spacing:-0.02em;line-height:1}
        .metric-sub{font-size:12px;color:var(--text3);margin-top:6px}
        .metric:nth-child(1) .metric-value{color:var(--blue)}
        .metric:nth-child(2) .metric-value{color:var(--green)}
        .metric:nth-child(3) .metric-value{color:var(--purple)}
        .metric:nth-child(4) .metric-value{color:var(--amber)}

        /* Section */
        .section{margin-bottom:36px}
        .section-title{font-size:16px;font-weight:700;margin-bottom:16px;color:var(--text);display:flex;align-items:center;gap:10px}
        .section-title::before{content:'';width:3px;height:18px;border-radius:2px;background:var(--blue)}

        /* Pipeline Flow */
        .flow{display:flex;align-items:center;gap:0;background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:20px 24px;overflow-x:auto}
        .flow-step{
            flex:1;text-align:center;padding:16px 12px;border-radius:10px;
            border:1.5px solid var(--border);background:var(--bg4);
            transition:all .3s;min-width:150px;position:relative;
        }
        .flow-step .step-name{font-size:14px;font-weight:600;margin-bottom:2px}
        .flow-step .step-desc{font-size:11px;color:var(--text3)}
        .flow-step .step-icon{font-size:22px;margin-bottom:8px;display:block}
        .flow-step.done{border-color:var(--green);background:rgba(16,185,129,0.06)}
        .flow-step.done .step-name{color:var(--green)}
        .flow-step.fail{border-color:var(--red);background:rgba(239,68,68,0.06)}
        .flow-step.fail .step-name{color:var(--red)}
        .flow-arrow{color:var(--text3);font-size:18px;padding:0 10px;flex-shrink:0;font-weight:300}

        /* Service Cards */
        .services-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
        .svc-card{
            background:var(--bg2);border:1px solid var(--border);border-radius:14px;
            padding:20px 22px;display:flex;flex-direction:column;gap:14px;transition:all .2s;
        }
        .svc-card:hover{border-color:var(--border2);transform:translateY(-1px)}
        .svc-top{display:flex;justify-content:space-between;align-items:flex-start}
        .svc-info h3{font-size:16px;font-weight:700;margin-bottom:3px}
        .svc-info .svc-url{font-size:11px;color:var(--text3);word-break:break-all;max-width:320px}
        .svc-badge{
            padding:5px 14px;border-radius:20px;font-size:11px;font-weight:700;
            text-transform:uppercase;letter-spacing:0.05em;flex-shrink:0;
        }
        .svc-badge.healthy{background:rgba(16,185,129,0.12);color:var(--green);border:1px solid rgba(16,185,129,0.2)}
        .svc-badge.unhealthy{background:rgba(239,68,68,0.12);color:var(--red);border:1px solid rgba(239,68,68,0.2)}
        .svc-bottom{display:flex;gap:8px;align-items:center}
        .svc-btn{
            padding:7px 16px;border-radius:8px;font-size:12px;font-weight:600;
            text-decoration:none;border:none;cursor:pointer;transition:all .15s;
            font-family:inherit;display:inline-flex;align-items:center;gap:5px;
        }
        .svc-btn.primary{background:var(--blue);color:#fff}
        .svc-btn.primary:hover{background:#2563eb}
        .svc-btn.secondary{background:var(--bg4);color:var(--text2);border:1px solid var(--border)}
        .svc-btn.secondary:hover{border-color:var(--text3);color:var(--text)}
        .svc-latency{font-size:11px;color:var(--text3);margin-left:auto}

        /* Workflow */
        .wf-actions{display:flex;gap:10px;margin-bottom:14px}
        .wf-btn{
            padding:10px 22px;border-radius:10px;font-size:13px;font-weight:600;
            border:none;cursor:pointer;font-family:inherit;transition:all .15s;
            display:inline-flex;align-items:center;gap:6px;
        }
        .wf-btn.run{background:linear-gradient(135deg,var(--blue),#6366f1);color:#fff}
        .wf-btn.run:hover{box-shadow:0 4px 20px rgba(59,130,246,0.3)}
        .wf-btn.compare{background:var(--bg3);color:var(--text);border:1px solid var(--border)}
        .wf-btn.compare:hover{border-color:var(--blue)}
        .wf-btn:disabled{opacity:0.4;cursor:not-allowed;box-shadow:none}
        .wf-log{
            background:var(--bg4);border:1px solid var(--border);border-radius:12px;
            padding:18px 20px;font-family:'SF Mono',Menlo,monospace;font-size:12.5px;
            max-height:350px;overflow-y:auto;white-space:pre-wrap;line-height:1.7;
            color:var(--text2);scrollbar-width:thin;scrollbar-color:var(--border) transparent;
        }
        .wf-log::-webkit-scrollbar{width:6px}
        .wf-log::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

        /* Architecture */
        .arch-box{
            background:var(--bg2);border:1px solid var(--border);border-radius:14px;
            padding:28px;overflow-x:auto;
        }
        .arch-diagram{
            display:grid;grid-template-columns:1fr 1fr;gap:20px;max-width:700px;margin:0 auto;
        }
        .arch-node{
            background:var(--bg4);border:1px solid var(--border);border-radius:12px;
            padding:16px 20px;text-align:center;position:relative;
        }
        .arch-node h4{font-size:13px;font-weight:700;margin-bottom:2px}
        .arch-node p{font-size:11px;color:var(--text3)}
        .arch-node .arch-azure{font-size:10px;color:var(--blue);font-weight:600;margin-top:6px;
            background:rgba(59,130,246,0.08);padding:3px 10px;border-radius:4px;display:inline-block}
        .arch-gateway{
            grid-column:1/3;background:linear-gradient(135deg,rgba(59,130,246,0.08),rgba(139,92,246,0.08));
            border-color:rgba(59,130,246,0.25);text-align:center;
        }
        .arch-gateway h4{color:var(--blue)}
        .arch-resources{
            grid-column:1/3;display:flex;gap:12px;flex-wrap:wrap;justify-content:center;
            padding:12px;background:var(--bg4);border-radius:10px;border:1px solid var(--border);
        }
        .arch-res-tag{font-size:11px;color:var(--text2);background:var(--bg);padding:4px 12px;border-radius:6px;border:1px solid var(--border)}

        @media(max-width:900px){
            .metrics{grid-template-columns:repeat(2,1fr)}
            .services-grid{grid-template-columns:1fr}
            .header-inner{flex-direction:column;align-items:flex-start;gap:12px}
            .container{padding:20px 16px 40px}
            .header{padding:24px 16px}
        }
        @media(max-width:500px){
            .metrics{grid-template-columns:1fr}
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-inner">
            <div class="header-left">
                <h1>LLM Forge</h1>
                <p>Azure ML Platform &mdash; Data Pipeline &rarr; RAG &rarr; MLOps &rarr; Serving</p>
            </div>
            <div class="header-right">
                <div class="header-badge"><span class="dot"></span> Live on Azure</div>
                <div class="azure-badge">southcentralus</div>
            </div>
        </div>
    </div>

    <div class="container">
        <!-- Metrics -->
        <div class="metrics">
            <div class="metric">
                <div class="metric-label">Total Services</div>
                <div class="metric-value" id="svc-count">--</div>
                <div class="metric-sub">Microservices deployed</div>
            </div>
            <div class="metric">
                <div class="metric-label">Healthy</div>
                <div class="metric-value" id="healthy-count">--</div>
                <div class="metric-sub">Passing health checks</div>
            </div>
            <div class="metric">
                <div class="metric-label">Azure Resources</div>
                <div class="metric-value">6</div>
                <div class="metric-sub">OpenAI, ML, Storage, ACR...</div>
            </div>
            <div class="metric">
                <div class="metric-label">Avg Latency</div>
                <div class="metric-value" id="avg-latency">--</div>
                <div class="metric-sub">Service response time</div>
            </div>
        </div>

        <!-- Pipeline Flow -->
        <div class="section">
            <div class="section-title">Platform Architecture</div>
            <div class="flow">
                <div class="flow-step" id="fs-data">
                    <span class="step-icon">&#x1F4CA;</span>
                    <div class="step-name">Data Pipeline</div>
                    <div class="step-desc">NLP &amp; Text Analytics</div>
                </div>
                <div class="flow-arrow">&#x2192;</div>
                <div class="flow-step" id="fs-rag">
                    <span class="step-icon">&#x1F50D;</span>
                    <div class="step-name">RAG Assistant</div>
                    <div class="step-desc">Retrieval &amp; Generation</div>
                </div>
                <div class="flow-arrow">&#x2192;</div>
                <div class="flow-step" id="fs-mlops">
                    <span class="step-icon">&#x2699;</span>
                    <div class="step-name">MLOps Platform</div>
                    <div class="step-desc">Registry &amp; Pipelines</div>
                </div>
                <div class="flow-arrow">&#x2192;</div>
                <div class="flow-step" id="fs-serving">
                    <span class="step-icon">&#x1F680;</span>
                    <div class="step-name">Model Serving</div>
                    <div class="step-desc">Optimization &amp; Inference</div>
                </div>
            </div>
        </div>

        <!-- Services -->
        <div class="section">
            <div class="section-title">Services</div>
            <div class="services-grid" id="services"></div>
        </div>

        <!-- Workflows -->
        <div class="section">
            <div class="section-title">Workflows</div>
            <div class="wf-actions">
                <button class="wf-btn run" id="run-btn" onclick="runWorkflow()">&#x25B6; Run Full Pipeline</button>
                <button class="wf-btn compare" onclick="runComparison()">&#x2194; Compare Models</button>
            </div>
            <div class="wf-log" id="workflow-log">Ready to run workflows. Click a button above to start...</div>
        </div>

        <!-- Architecture -->
        <div class="section">
            <div class="section-title">Infrastructure</div>
            <div class="arch-box">
                <div class="arch-diagram">
                    <div class="arch-node">
                        <h4>Data Pipeline</h4>
                        <p>NLP enrichment &amp; cleaning</p>
                        <div class="arch-azure">Azure Text Analytics</div>
                    </div>
                    <div class="arch-node">
                        <h4>RAG Assistant</h4>
                        <p>Retrieval-augmented generation</p>
                        <div class="arch-azure">Azure OpenAI GPT-4o</div>
                    </div>
                    <div class="arch-node">
                        <h4>MLOps Platform</h4>
                        <p>Model registry &amp; CI/CD</p>
                        <div class="arch-azure">Azure ML Workspace</div>
                    </div>
                    <div class="arch-node">
                        <h4>Model Serving</h4>
                        <p>Optimization &amp; inference</p>
                        <div class="arch-azure">Azure Blob Storage</div>
                    </div>
                    <div class="arch-node arch-gateway">
                        <h4>API Gateway</h4>
                        <p>Unified entry point &mdash; routing, health checks, workflow orchestration</p>
                    </div>
                    <div class="arch-resources">
                        <span class="arch-res-tag">Azure Container Apps</span>
                        <span class="arch-res-tag">Azure Container Registry</span>
                        <span class="arch-res-tag">Azure OpenAI (GPT-4o)</span>
                        <span class="arch-res-tag">Azure ML Workspace</span>
                        <span class="arch-res-tag">Azure Text Analytics</span>
                        <span class="arch-res-tag">Azure Blob Storage</span>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const svcIcons = {'data-pipeline':'&#x1F4CA;','rag-assistant':'&#x1F50D;','mlops-platform':'&#x2699;','model-serving':'&#x1F680;'};
        const svcDescs = {'data-pipeline':'NLP &amp; Text Analytics','rag-assistant':'RAG with Azure OpenAI','mlops-platform':'Model Registry &amp; Pipelines','model-serving':'Optimization &amp; Inference'};

        async function fetchStatus() {
            try {
                const r = await fetch('/status');
                const d = await r.json();
                document.getElementById('svc-count').textContent = d.total_services;
                document.getElementById('healthy-count').textContent = d.healthy;

                let totalMs=0, count=0;
                const grid = document.getElementById('services');
                grid.innerHTML = '';
                for (const [name, svc] of Object.entries(d.services)) {
                    const ok = svc.status === 'healthy';
                    totalMs += svc.response_time_ms; count++;
                    grid.innerHTML += `
                        <div class="svc-card">
                            <div class="svc-top">
                                <div class="svc-info">
                                    <h3>${svcIcons[name]||''} ${name}</h3>
                                    <div class="svc-url">${svcDescs[name]||''}</div>
                                </div>
                                <span class="svc-badge ${ok?'healthy':'unhealthy'}">${svc.status}</span>
                            </div>
                            <div class="svc-bottom">
                                <a href="${svc.url}" target="_blank" class="svc-btn primary">Open UI</a>
                                <a href="${svc.url}/docs" target="_blank" class="svc-btn secondary">API Docs</a>
                                <span class="svc-latency">${svc.response_time_ms.toFixed(0)}ms</span>
                            </div>
                        </div>`;
                }
                if(count) document.getElementById('avg-latency').textContent = Math.round(totalMs/count)+'ms';

                const flowMap = {'data-pipeline':'fs-data','rag-assistant':'fs-rag','mlops-platform':'fs-mlops','model-serving':'fs-serving'};
                for (const [name, svc] of Object.entries(d.services)) {
                    const el = document.getElementById(flowMap[name]);
                    if(el) el.className = 'flow-step ' + (svc.status==='healthy'?'done':'fail');
                }
            } catch(e) {}
        }

        async function runWorkflow() {
            const log = document.getElementById('workflow-log');
            const btn = document.getElementById('run-btn');
            btn.disabled = true;
            log.textContent = '> Starting full pipeline workflow...\\n';
            try {
                const r = await fetch('/workflows/run', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({workflow:'full_pipeline'})});
                const d = await r.json();
                log.textContent += '\\n  Workflow: ' + d.name + '  Status: ' + d.status + '\\n';
                log.textContent += '  Total time: ' + (d.total_duration_ms||0).toFixed(0) + 'ms\\n\\n';
                for (const s of d.steps||[]) {
                    const icon = s.status==='completed' ? '  [PASS]' : '  [FAIL]';
                    log.textContent += icon+' '+s.name+' ('+s.service+') - '+s.duration_ms.toFixed(0)+'ms\\n';
                    if(s.error) log.textContent += '         '+s.error+'\\n';
                }
            } catch(e) { log.textContent += '  Error: '+e.message; }
            btn.disabled = false;
        }

        async function runComparison() {
            const log = document.getElementById('workflow-log');
            log.textContent = '> Running model comparison...\\n';
            try {
                const r = await fetch('/workflows/run', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({workflow:'model_comparison'})});
                const d = await r.json();
                log.textContent += '\\n  Workflow: '+d.name+'  Status: '+d.status+'\\n';
                for (const s of d.steps||[]) {
                    log.textContent += (s.status==='completed'?'  [PASS] ':'  [FAIL] ')+s.name+'\\n';
                }
            } catch(e) { log.textContent += '  Error: '+e.message; }
        }

        fetchStatus();
        setInterval(fetchStatus, 15000);
    </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return DASHBOARD_HTML
