"""
FastAPI application entry point.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from src.api.middleware import (
    AuthMiddleware,
    CORSConfigMiddleware,
    RateLimitMiddleware,
    RequestLoggingMiddleware,
)
from src.api.routes import datasets, experiments, models, monitoring, pipelines
from src.api.routes import azure_ml as azure_ml_routes
from src.api.schemas import HealthResponse
from src.config.logging_config import setup_logging
from src.config.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup and shutdown."""
    settings = get_settings()
    setup_logging(
        log_level=settings.log_level,
        json_output=settings.is_production,
    )
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="ML Operations Platform - Experiment tracking, model registry, CI/CD, and monitoring",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Middleware (order matters - first added = outermost)
    app.add_middleware(RequestLoggingMiddleware)
    if settings.secret_key != "change-me-in-production":
        app.add_middleware(AuthMiddleware, api_key=settings.secret_key)
    app.add_middleware(RateLimitMiddleware, max_requests=200, window_seconds=60)
    CORSConfigMiddleware.setup(app, origins=settings.cors_origins)

    # Routes
    app.include_router(experiments.router, prefix="/api/v1/experiments", tags=["Experiments"])
    app.include_router(models.router, prefix="/api/v1/models", tags=["Model Registry"])
    app.include_router(pipelines.router, prefix="/api/v1/pipelines", tags=["CI/CD Pipelines"])
    app.include_router(monitoring.router, prefix="/api/v1/monitoring", tags=["Monitoring"])
    app.include_router(datasets.router, prefix="/api/v1/datasets", tags=["Datasets"])
    app.include_router(azure_ml_routes.router, prefix="/api/v1", tags=["Azure ML"])

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            version="0.1.0",
            environment=settings.environment.value,
        )

    @app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
    async def dashboard():
        return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Azure ML Operations Platform</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg-primary:#0f1117;--bg-secondary:#161822;--bg-card:#1c1f2e;--bg-card-hover:#242840;
  --border:#2a2e3f;--text-primary:#e8eaf0;--text-secondary:#9ca3b4;--text-muted:#6b7280;
  --accent:#f59e0b;--accent-light:#fbbf24;--accent-dark:#d97706;
  --gradient:linear-gradient(135deg,#f59e0b,#ef4444);
  --gradient-subtle:linear-gradient(135deg,rgba(245,158,11,.12),rgba(239,68,68,.08));
  --success:#10b981;--error:#ef4444;--info:#3b82f6;
  --radius:12px;--radius-sm:8px;
}
body{font-family:'Inter',system-ui,-apple-system,sans-serif;background:var(--bg-primary);color:var(--text-primary);min-height:100vh;overflow-x:hidden}
a{color:var(--accent);text-decoration:none}
a:hover{color:var(--accent-light)}

/* Header */
.header{background:var(--bg-secondary);border-bottom:1px solid var(--border);padding:0 2rem;position:sticky;top:0;z-index:100;backdrop-filter:blur(12px);background:rgba(22,24,34,.85)}
.header-inner{max-width:1400px;margin:0 auto;display:flex;align-items:center;justify-content:space-between;height:64px}
.logo{display:flex;align-items:center;gap:.75rem}
.logo-icon{width:36px;height:36px;border-radius:var(--radius-sm);background:var(--gradient);display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1rem;color:#fff}
.logo-text{font-size:1.1rem;font-weight:600;letter-spacing:-.02em}
.logo-text span{background:var(--gradient);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.header-right{display:flex;align-items:center;gap:1.25rem}
.status-badge{display:flex;align-items:center;gap:.5rem;padding:.375rem .875rem;border-radius:20px;font-size:.8rem;font-weight:500;border:1px solid var(--border);background:var(--bg-card)}
.status-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.status-dot.connected{background:var(--success);box-shadow:0 0 8px rgba(16,185,129,.5)}
.status-dot.disconnected{background:var(--error);box-shadow:0 0 8px rgba(239,68,68,.5)}
.status-dot.loading{background:var(--accent);animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.docs-link{padding:.375rem .875rem;border-radius:var(--radius-sm);font-size:.8rem;font-weight:500;border:1px solid var(--border);color:var(--text-secondary);transition:all .2s}
.docs-link:hover{border-color:var(--accent);color:var(--accent)}

/* Main */
.main{max-width:1400px;margin:0 auto;padding:2rem}

/* Stats Bar */
.stats-bar{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2rem}
.stat-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:1.25rem 1.5rem;transition:all .25s ease;position:relative;overflow:hidden}
.stat-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--gradient);opacity:0;transition:opacity .25s}
.stat-card:hover{border-color:rgba(245,158,11,.3);transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.3)}
.stat-card:hover::before{opacity:1}
.stat-label{font-size:.75rem;font-weight:500;text-transform:uppercase;letter-spacing:.08em;color:var(--text-muted);margin-bottom:.5rem}
.stat-value{font-size:1.5rem;font-weight:700;letter-spacing:-.02em}
.stat-value.gradient{background:var(--gradient);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.stat-sub{font-size:.8rem;color:var(--text-secondary);margin-top:.25rem}

/* Sections */
.section{margin-bottom:2.5rem}
.section-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:1.25rem}
.section-title{font-size:1.25rem;font-weight:600;display:flex;align-items:center;gap:.625rem}
.section-title .icon{width:28px;height:28px;border-radius:var(--radius-sm);background:var(--gradient-subtle);display:flex;align-items:center;justify-content:center;font-size:.875rem}
.section-badge{background:var(--bg-card);border:1px solid var(--border);border-radius:20px;padding:.25rem .75rem;font-size:.75rem;color:var(--text-secondary);font-weight:500}
.refresh-btn{padding:.5rem 1rem;border-radius:var(--radius-sm);font-size:.8rem;font-weight:500;border:1px solid var(--border);background:var(--bg-card);color:var(--text-secondary);cursor:pointer;transition:all .2s;display:flex;align-items:center;gap:.375rem}
.refresh-btn:hover{border-color:var(--accent);color:var(--accent)}
.refresh-btn.spinning svg{animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* Models Grid */
.models-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1rem}
.model-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:1.5rem;transition:all .25s ease;cursor:default}
.model-card:hover{border-color:rgba(245,158,11,.3);transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.3)}
.model-card-header{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:.875rem}
.model-name{font-size:1.05rem;font-weight:600;color:var(--text-primary)}
.model-version{background:var(--gradient-subtle);color:var(--accent);padding:.2rem .6rem;border-radius:6px;font-size:.7rem;font-weight:600;letter-spacing:.03em;white-space:nowrap}
.model-desc{font-size:.85rem;color:var(--text-secondary);line-height:1.5;margin-bottom:1rem;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.model-meta{display:flex;flex-wrap:wrap;gap:.5rem;margin-bottom:1rem}
.model-meta-item{display:flex;align-items:center;gap:.35rem;font-size:.75rem;color:var(--text-muted)}
.model-meta-item svg{width:14px;height:14px;opacity:.6}
.tags-row{display:flex;flex-wrap:wrap;gap:.375rem}
.tag{padding:.2rem .6rem;border-radius:6px;font-size:.7rem;font-weight:500;border:1px solid}
.tag-0{background:rgba(245,158,11,.1);color:#fbbf24;border-color:rgba(245,158,11,.25)}
.tag-1{background:rgba(59,130,246,.1);color:#60a5fa;border-color:rgba(59,130,246,.25)}
.tag-2{background:rgba(16,185,129,.1);color:#34d399;border-color:rgba(16,185,129,.25)}
.tag-3{background:rgba(168,85,247,.1);color:#c084fc;border-color:rgba(168,85,247,.25)}
.tag-4{background:rgba(236,72,153,.1);color:#f472b6;border-color:rgba(236,72,153,.25)}
.tag-5{background:rgba(20,184,166,.1);color:#2dd4bf;border-color:rgba(20,184,166,.25)}

/* Workspace Info */
.workspace-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:1rem}
.ws-item{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:1.25rem 1.5rem;transition:all .25s}
.ws-item:hover{border-color:rgba(245,158,11,.2)}
.ws-item-label{font-size:.75rem;font-weight:500;text-transform:uppercase;letter-spacing:.08em;color:var(--text-muted);margin-bottom:.375rem}
.ws-item-value{font-size:.95rem;font-weight:500;color:var(--text-primary);word-break:break-all}

/* Empty & Loading States */
.empty-state{text-align:center;padding:3rem;color:var(--text-muted)}
.empty-state .icon{font-size:2.5rem;margin-bottom:1rem;opacity:.5}
.empty-state p{font-size:.9rem}
.skeleton{background:linear-gradient(90deg,var(--bg-card) 25%,var(--bg-card-hover) 50%,var(--bg-card) 75%);background-size:200% 100%;animation:shimmer 1.5s infinite;border-radius:var(--radius-sm);height:1rem;margin-bottom:.5rem}
.skeleton.lg{height:2rem;width:60%}
.skeleton.sm{height:.75rem;width:40%}
@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}

/* Toast */
.toast{position:fixed;bottom:1.5rem;right:1.5rem;padding:.875rem 1.25rem;border-radius:var(--radius-sm);font-size:.85rem;font-weight:500;z-index:200;transform:translateY(120%);opacity:0;transition:all .3s ease;border:1px solid}
.toast.show{transform:translateY(0);opacity:1}
.toast.error{background:rgba(239,68,68,.15);color:#fca5a5;border-color:rgba(239,68,68,.3)}
.toast.success{background:rgba(16,185,129,.15);color:#6ee7b7;border-color:rgba(16,185,129,.3)}

/* Responsive */
@media(max-width:768px){
  .stats-bar{grid-template-columns:repeat(2,1fr)}
  .models-grid{grid-template-columns:1fr}
  .workspace-grid{grid-template-columns:1fr}
  .main{padding:1rem}
  .header{padding:0 1rem}
}
@media(max-width:480px){
  .stats-bar{grid-template-columns:1fr}
}
</style>
</head>
<body>

<header class="header">
  <div class="header-inner">
    <div class="logo">
      <div class="logo-icon">ML</div>
      <div class="logo-text"><span>Azure ML Operations</span> Platform</div>
    </div>
    <div class="header-right">
      <div class="status-badge" id="conn-badge">
        <span class="status-dot loading" id="conn-dot"></span>
        <span id="conn-text">Checking...</span>
      </div>
      <a href="/docs" class="docs-link">API Docs</a>
    </div>
  </div>
</header>

<main class="main">

  <!-- Stats Bar -->
  <div class="stats-bar">
    <div class="stat-card">
      <div class="stat-label">Workspace Status</div>
      <div class="stat-value" id="stat-status" style="font-size:1.1rem">
        <div class="skeleton lg"></div>
      </div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Registered Models</div>
      <div class="stat-value gradient" id="stat-models">
        <div class="skeleton lg"></div>
      </div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Workspace Name</div>
      <div class="stat-value" id="stat-ws-name" style="font-size:1.1rem">
        <div class="skeleton lg"></div>
      </div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Region</div>
      <div class="stat-value" id="stat-region" style="font-size:1.1rem">
        <div class="skeleton lg"></div>
      </div>
    </div>
  </div>

  <!-- Models Section -->
  <section class="section">
    <div class="section-header">
      <div class="section-title">
        <span class="icon">&#x1f4e6;</span>
        Model Registry
        <span class="section-badge" id="model-count-badge">loading...</span>
      </div>
      <button class="refresh-btn" onclick="refreshAll()" id="refresh-btn">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
        Refresh
      </button>
    </div>
    <div class="models-grid" id="models-container">
      <div class="empty-state">
        <div class="icon">&#x23f3;</div>
        <p>Loading models...</p>
      </div>
    </div>
  </section>

  <!-- Workspace Info Section -->
  <section class="section">
    <div class="section-header">
      <div class="section-title">
        <span class="icon">&#x2699;</span>
        Workspace Configuration
      </div>
    </div>
    <div class="workspace-grid" id="workspace-container">
      <div class="empty-state">
        <div class="icon">&#x23f3;</div>
        <p>Loading workspace info...</p>
      </div>
    </div>
  </section>

</main>

<div class="toast" id="toast"></div>

<script>
const API = '/api/v1/azure-ml';

function showToast(msg, type='error') {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast ' + type + ' show';
  setTimeout(() => t.classList.remove('show'), 4000);
}

function formatDate(d) {
  if (!d) return 'N/A';
  try {
    const dt = new Date(d);
    return dt.toLocaleDateString('en-US', {year:'numeric',month:'short',day:'numeric'});
  } catch { return d; }
}

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

function renderTags(tags) {
  if (!tags || typeof tags !== 'object') return '';
  const entries = Object.entries(tags);
  if (entries.length === 0) return '';
  return '<div class="tags-row">' + entries.map(([k,v], i) =>
    `<span class="tag tag-${i % 6}">${k}: ${v}</span>`
  ).join('') + '</div>';
}

function renderModelCard(m) {
  const name = m.name || 'Unnamed';
  const version = m.version || m.latest_version || '?';
  const desc = m.description || 'No description provided.';
  const type = m.type || 'custom';
  const created = m.creation_context?.created_at || m.created_time || null;
  return `
    <div class="model-card">
      <div class="model-card-header">
        <div class="model-name">${name}</div>
        <div class="model-version">v${version}</div>
      </div>
      <div class="model-desc">${desc}</div>
      <div class="model-meta">
        <span class="model-meta-item">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>
          ${type}
        </span>
        ${created ? `<span class="model-meta-item">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
          ${formatDate(created)}
        </span>` : ''}
      </div>
      ${renderTags(m.tags)}
    </div>`;
}

async function loadVerify() {
  try {
    const data = await fetchJSON(API + '/workspace/verify');
    const dot = document.getElementById('conn-dot');
    const txt = document.getElementById('conn-text');
    const stat = document.getElementById('stat-status');
    if (data.connected) {
      dot.className = 'status-dot connected';
      txt.textContent = 'Connected';
      stat.innerHTML = '<span style="color:var(--success)">&#x2713; Connected</span>';
    } else {
      dot.className = 'status-dot disconnected';
      txt.textContent = 'Disconnected';
      stat.innerHTML = '<span style="color:var(--error)">&#x2717; Disconnected</span>';
    }
    if (data.workspace) {
      document.getElementById('stat-ws-name').textContent = data.workspace.name || data.workspace;
    }
  } catch(e) {
    document.getElementById('conn-dot').className = 'status-dot disconnected';
    document.getElementById('conn-text').textContent = 'Error';
    document.getElementById('stat-status').innerHTML = '<span style="color:var(--error)">&#x2717; Error</span>';
  }
}

async function loadModels() {
  const c = document.getElementById('models-container');
  try {
    const models = await fetchJSON(API + '/models');
    const list = Array.isArray(models) ? models : (models.models || models.value || []);
    document.getElementById('stat-models').textContent = list.length;
    document.getElementById('model-count-badge').textContent = list.length + ' model' + (list.length !== 1 ? 's' : '');
    if (list.length === 0) {
      c.innerHTML = '<div class="empty-state"><div class="icon">&#x1f4e6;</div><p>No models registered yet. Deploy your first model to get started.</p></div>';
      return;
    }
    c.innerHTML = list.map(renderModelCard).join('');
  } catch(e) {
    c.innerHTML = '<div class="empty-state"><div class="icon">&#x26a0;</div><p>Could not load models. ' + e.message + '</p></div>';
    document.getElementById('stat-models').textContent = '-';
    document.getElementById('model-count-badge').textContent = 'error';
  }
}

async function loadWorkspace() {
  const c = document.getElementById('workspace-container');
  try {
    const ws = await fetchJSON(API + '/workspace');
    const fields = [
      ['Workspace Name', ws.name],
      ['Location', ws.location],
      ['Resource Group', ws.resource_group],
      ['Storage Account', ws.storage_account],
      ['Key Vault', ws.key_vault],
      ['App Insights', ws.application_insights],
    ].filter(([,v]) => v);
    if (fields.length === 0) {
      c.innerHTML = '<div class="empty-state"><div class="icon">&#x2139;</div><p>No workspace details available.</p></div>';
      return;
    }
    c.innerHTML = fields.map(([label, value]) => `
      <div class="ws-item">
        <div class="ws-item-label">${label}</div>
        <div class="ws-item-value">${value}</div>
      </div>`).join('');
    if (ws.location) document.getElementById('stat-region').textContent = ws.location;
    if (ws.name) document.getElementById('stat-ws-name').textContent = ws.name;
  } catch(e) {
    c.innerHTML = '<div class="empty-state"><div class="icon">&#x26a0;</div><p>Could not load workspace info. ' + e.message + '</p></div>';
    document.getElementById('stat-region').textContent = '-';
  }
}

async function refreshAll() {
  const btn = document.getElementById('refresh-btn');
  btn.classList.add('spinning');
  try {
    await Promise.allSettled([loadVerify(), loadModels(), loadWorkspace()]);
    showToast('Dashboard refreshed', 'success');
  } catch(e) {
    showToast('Refresh failed: ' + e.message, 'error');
  } finally {
    btn.classList.remove('spinning');
  }
}

// Initial load
refreshAll();
</script>

</body>
</html>"""

    return app


app = create_app()
