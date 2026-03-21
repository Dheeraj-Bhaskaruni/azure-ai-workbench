"""FastAPI application entry point with embedded AI Agent System dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from src.api.middleware import APIKeyMiddleware, RateLimitMiddleware, RequestLoggingMiddleware
from src.api.routes import agents, chat, memory, tasks, tools
from src.api.schemas import HealthResponse
from src.api.websocket import task_websocket_endpoint, ws_manager
from src.azure_integration.api_routes import router as azure_router
from src.config.logging_config import setup_logging
from src.config.settings import get_settings

# ── Application-level singletons (initialised in lifespan) ───────────────────
_orchestrator: Optional[Any] = None
_tool_registry: Optional[Any] = None
_memories: Optional[dict[str, Any]] = None


def get_orchestrator() -> Any:
    if _orchestrator is None:
        raise RuntimeError("Orchestrator not initialised")
    return _orchestrator


def get_tool_registry() -> Any:
    if _tool_registry is None:
        raise RuntimeError("Tool registry not initialised")
    return _tool_registry


def get_memories() -> dict[str, Any]:
    if _memories is None:
        raise RuntimeError("Memory stores not initialised")
    return _memories


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Bootstrap all singletons on startup; clean up on shutdown."""
    global _orchestrator, _tool_registry, _memories

    settings = get_settings()
    setup_logging(log_level=settings.log_level, json_output=settings.is_production)

    # ── Tool Registry ─────────────────────────────────────────────────────
    from src.tools.registry import ToolRegistry
    from src.tools.builtin import (
        CalculatorTool,
        CodeExecutorTool,
        FileReadTool,
        FileWriteTool,
        HttpRequestTool,
        WebSearchTool,
    )
    from src.tools.azure import (
        AzureOpenAIChatTool,
        AzureFunctionsTool,
        BlobStorageTool,
        CosmosQueryTool,
    )

    _tool_registry = ToolRegistry.get_instance()
    for t in [
        CalculatorTool(),
        CodeExecutorTool(),
        FileReadTool(),
        FileWriteTool(),
        HttpRequestTool(),
        WebSearchTool(),
        AzureOpenAIChatTool(),
        CosmosQueryTool(),
        BlobStorageTool(),
        AzureFunctionsTool(),
    ]:
        _tool_registry.register(t)

    # ── Memory Stores ─────────────────────────────────────────────────────
    from src.memory.episodic import EpisodicMemory
    from src.memory.semantic import SemanticMemory

    episodic = EpisodicMemory()
    semantic = SemanticMemory()
    _memories = {"episodic": episodic, "semantic": semantic}

    # ── Agent Registry ────────────────────────────────────────────────────
    from src.agents.registry import AgentRegistry
    from src.agents.research import ResearchAgent
    from src.agents.code import CodeAgent
    from src.agents.data import DataAgent
    from src.agents.reviewer import ReviewerAgent

    agent_registry = AgentRegistry.get_instance()
    for agent in [ResearchAgent(), CodeAgent(), DataAgent(), ReviewerAgent()]:
        agent_registry.register(agent)

    # ── Orchestrator ──────────────────────────────────────────────────────
    from src.agents.orchestrator import Orchestrator

    _orchestrator = Orchestrator(
        agent_registry=agent_registry,
        tool_registry=_tool_registry,
        episodic_memory=episodic,
    )
    # Also register orchestrator itself so plans can fall back to it
    agent_registry.register(_orchestrator)  # type: ignore[arg-type]

    yield
    # Shutdown: nothing to clean up for in-memory stores


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Enterprise-grade multi-agent AI orchestration system",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Custom middleware
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window,
    )
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    app.add_middleware(APIKeyMiddleware, api_key=api_key)

    # Routes
    app.include_router(tasks.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(agents.router, prefix="/api/v1")
    app.include_router(memory.router, prefix="/api/v1")
    app.include_router(tools.router, prefix="/api/v1")
    app.include_router(azure_router, prefix="/api/v1")

    # WebSocket
    @app.websocket("/ws/tasks/{task_id}")
    async def ws_endpoint(websocket: WebSocket, task_id: str) -> None:
        await task_websocket_endpoint(websocket, task_id)

    # Health check
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        services: dict[str, str] = {}
        try:
            reg = get_tool_registry()
            services["tool_registry"] = f"{len(reg)} tools"
        except Exception:
            services["tool_registry"] = "unavailable"
        try:
            orch = get_orchestrator()
            services["agent_registry"] = f"{len(orch._agents)} agents"
        except Exception:
            services["agent_registry"] = "unavailable"
        status = "ok" if all(v != "unavailable" for v in services.values()) else "degraded"
        return HealthResponse(status=status, version=settings.app_version, services=services)

    # Dashboard UI
    @app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
    async def dashboard() -> str:
        return _DASHBOARD_HTML

    return app


app = create_app()


# ── Embedded Dashboard HTML ───────────────────────────────────────────────────

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Agent System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0a0d14;--bg2:#0f1320;--card:#141927;--card2:#1a2035;--border:#1e2840;
  --text:#e2e8f0;--muted:#64748b;--dim:#94a3b8;
  --blue:#3b82f6;--blue-dim:rgba(59,130,246,.12);
  --purple:#a855f7;--purple-dim:rgba(168,85,247,.12);
  --green:#10b981;--green-dim:rgba(16,185,129,.12);
  --amber:#f59e0b;--amber-dim:rgba(245,158,11,.12);
  --red:#ef4444;--red-dim:rgba(239,68,68,.12);
  --cyan:#06b6d4;--cyan-dim:rgba(6,182,212,.12);
  --radius:12px;--radius-sm:8px;
}
html,body{height:100%;font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text);overflow:hidden}
a{color:var(--blue);text-decoration:none}

/* Layout */
.layout{display:grid;grid-template-columns:260px 1fr;grid-template-rows:60px 1fr;height:100vh}
.header{grid-column:1/-1;background:var(--bg2);border-bottom:1px solid var(--border);
  display:flex;align-items:center;padding:0 20px;gap:16px;position:relative;z-index:10}
.sidebar{background:var(--bg2);border-right:1px solid var(--border);padding:16px 0;overflow-y:auto}
.main{overflow-y:auto;padding:24px}

/* Header */
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:34px;height:34px;border-radius:var(--radius-sm);
  background:linear-gradient(135deg,#3b82f6,#a855f7);
  display:flex;align-items:center;justify-content:center;font-size:16px;font-weight:700;color:#fff}
.logo-name{font-size:1rem;font-weight:700;letter-spacing:-.02em}
.logo-name span{background:linear-gradient(135deg,#3b82f6,#a855f7);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.header-right{margin-left:auto;display:flex;align-items:center;gap:12px}
.status-pill{display:flex;align-items:center;gap:6px;padding:5px 12px;
  border-radius:20px;background:var(--green-dim);border:1px solid rgba(16,185,129,.2);
  font-size:.75rem;font-weight:500;color:var(--green)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--green);
  box-shadow:0 0 8px var(--green);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

/* Sidebar nav */
.nav-section{padding:0 12px;margin-bottom:8px}
.nav-label{font-size:.65rem;font-weight:600;color:var(--muted);text-transform:uppercase;
  letter-spacing:.08em;padding:0 8px;margin-bottom:6px}
.nav-item{display:flex;align-items:center;gap:10px;padding:8px 12px;border-radius:var(--radius-sm);
  cursor:pointer;font-size:.85rem;color:var(--dim);transition:all .15s;margin-bottom:2px}
.nav-item:hover{background:var(--card);color:var(--text)}
.nav-item.active{background:var(--blue-dim);color:var(--blue);border:1px solid rgba(59,130,246,.2)}
.nav-item svg{width:16px;height:16px;flex-shrink:0}
.nav-badge{margin-left:auto;background:var(--border);color:var(--muted);
  font-size:.65rem;padding:1px 7px;border-radius:20px}

/* Main panels */
.panel{display:none}
.panel.active{display:block}

/* Cards */
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:20px;margin-bottom:16px}
.card-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px}
.card-title{font-size:.9rem;font-weight:600;color:var(--text)}
.card-sub{font-size:.75rem;color:var(--muted);margin-top:2px}

/* Grid */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}

/* Stat cards */
.stat-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
  padding:16px;position:relative;overflow:hidden}
.stat-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px}
.stat-card.blue::before{background:linear-gradient(90deg,#3b82f6,#60a5fa)}
.stat-card.purple::before{background:linear-gradient(90deg,#a855f7,#c084fc)}
.stat-card.green::before{background:linear-gradient(90deg,#10b981,#34d399)}
.stat-card.amber::before{background:linear-gradient(90deg,#f59e0b,#fbbf24)}
.stat-num{font-size:1.8rem;font-weight:700;letter-spacing:-.04em;margin:8px 0 4px}
.stat-label{font-size:.75rem;color:var(--muted);font-weight:500}

/* Agent cards */
.agent-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.agent-card{background:var(--card2);border:1px solid var(--border);border-radius:var(--radius);
  padding:16px;transition:border-color .2s}
.agent-card:hover{border-color:var(--blue)}
.agent-header{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.agent-icon{width:38px;height:38px;border-radius:10px;display:flex;align-items:center;
  justify-content:center;font-size:18px;flex-shrink:0}
.agent-name{font-size:.85rem;font-weight:600}
.agent-role{font-size:.72rem;color:var(--muted)}
.agent-tools{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px}
.tool-chip{font-size:.65rem;padding:2px 7px;border-radius:20px;background:var(--border);color:var(--dim)}

/* Activity feed */
.feed{max-height:360px;overflow-y:auto;display:flex;flex-direction:column;gap:6px;
  scrollbar-width:thin;scrollbar-color:var(--border) transparent}
.feed-item{display:flex;gap:10px;padding:8px 10px;border-radius:var(--radius-sm);
  background:var(--card2);border:1px solid var(--border);align-items:flex-start;
  animation:slideIn .25s ease}
@keyframes slideIn{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:translateY(0)}}
.feed-icon{width:28px;height:28px;border-radius:7px;display:flex;align-items:center;
  justify-content:center;font-size:13px;flex-shrink:0;margin-top:1px}
.feed-content{flex:1;min-width:0}
.feed-title{font-size:.8rem;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.feed-meta{font-size:.7rem;color:var(--muted);margin-top:2px}
.feed-badge{padding:2px 8px;border-radius:20px;font-size:.65rem;font-weight:600;flex-shrink:0}
.badge-running{background:var(--blue-dim);color:var(--blue);border:1px solid rgba(59,130,246,.2)}
.badge-done{background:var(--green-dim);color:var(--green);border:1px solid rgba(16,185,129,.2)}
.badge-failed{background:var(--red-dim);color:var(--red);border:1px solid rgba(239,68,68,.2)}
.badge-pending{background:var(--amber-dim);color:var(--amber);border:1px solid rgba(245,158,11,.2)}

/* Task form */
.form-group{margin-bottom:14px}
.form-label{font-size:.75rem;font-weight:600;color:var(--dim);margin-bottom:6px;display:block}
.form-input,.form-textarea{width:100%;background:var(--bg);border:1px solid var(--border);
  border-radius:var(--radius-sm);padding:10px 12px;font-size:.85rem;font-family:inherit;
  color:var(--text);outline:none;transition:border-color .2s;resize:none}
.form-input:focus,.form-textarea:focus{border-color:var(--blue)}
.form-input::placeholder,.form-textarea::placeholder{color:var(--muted)}

/* Buttons */
.btn{padding:9px 18px;border-radius:var(--radius-sm);border:none;cursor:pointer;
  font-size:.85rem;font-weight:600;font-family:inherit;transition:all .2s}
.btn-primary{background:linear-gradient(135deg,#3b82f6,#6366f1);color:#fff}
.btn-primary:hover{opacity:.9;transform:translateY(-1px);box-shadow:0 4px 20px rgba(99,102,241,.35)}
.btn-primary:disabled{opacity:.4;cursor:not-allowed;transform:none;box-shadow:none}
.btn-ghost{background:transparent;color:var(--dim);border:1px solid var(--border)}
.btn-ghost:hover{border-color:var(--blue);color:var(--blue)}

/* Step timeline */
.timeline{display:flex;flex-direction:column;gap:8px}
.step{display:flex;gap:12px;align-items:flex-start}
.step-num{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;
  justify-content:center;font-size:.7rem;font-weight:700;flex-shrink:0;margin-top:2px}
.step-num.thought{background:var(--purple-dim);color:var(--purple);border:1px solid rgba(168,85,247,.2)}
.step-num.action{background:var(--blue-dim);color:var(--blue);border:1px solid rgba(59,130,246,.2)}
.step-num.obs{background:var(--green-dim);color:var(--green);border:1px solid rgba(16,185,129,.2)}
.step-body{flex:1}
.step-label{font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;margin-bottom:3px}
.step-text{font-size:.8rem;color:var(--dim);background:var(--bg);border:1px solid var(--border);
  border-radius:var(--radius-sm);padding:8px 10px;word-break:break-word}

/* Memory panel */
.mem-result{background:var(--card2);border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:12px;margin-bottom:8px}
.mem-content{font-size:.82rem;color:var(--text);line-height:1.5;margin-bottom:6px}
.mem-meta{font-size:.7rem;color:var(--muted);display:flex;gap:12px}

/* Tabs */
.tabs{display:flex;gap:4px;margin-bottom:16px;background:var(--card);
  border-radius:var(--radius-sm);padding:4px}
.tab{padding:7px 16px;border-radius:6px;cursor:pointer;font-size:.8rem;font-weight:500;
  color:var(--muted);transition:all .15s}
.tab.active{background:var(--blue-dim);color:var(--blue)}

/* Scrollbars */
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* Result box */
.result-box{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:14px;font-size:.83rem;line-height:1.6;color:var(--text);white-space:pre-wrap;
  word-break:break-word;max-height:320px;overflow-y:auto}

/* Spinner */
@keyframes spin{to{transform:rotate(360deg)}}
.spinner{width:16px;height:16px;border:2px solid var(--border);border-top-color:var(--blue);
  border-radius:50%;animation:spin .7s linear infinite;display:inline-block;vertical-align:middle}
</style>
</head>
<body>
<div class="layout">

<!-- Header -->
<header class="header">
  <div class="logo">
    <div class="logo-icon">AI</div>
    <div>
      <div class="logo-name"><span>AI Agent</span> System</div>
    </div>
  </div>
  <div class="header-right">
    <div class="status-pill"><div class="dot"></div>System Online</div>
  </div>
</header>

<!-- Sidebar -->
<nav class="sidebar">
  <div class="nav-section">
    <div class="nav-label">Navigation</div>
    <div class="nav-item active" onclick="showPanel('overview')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>
      Overview
    </div>
    <div class="nav-item" onclick="showPanel('submit')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="16"/><line x1="8" y1="12" x2="16" y2="12"/></svg>
      Submit Task
    </div>
    <div class="nav-item" onclick="showPanel('agents')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
      Agents
      <span class="nav-badge" id="agentCount">4</span>
    </div>
    <div class="nav-item" onclick="showPanel('memory')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>
      Memory
    </div>
    <div class="nav-item" onclick="showPanel('tools')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>
      Tools
      <span class="nav-badge" id="toolCount">10</span>
    </div>
  </div>
  <div class="nav-section" style="margin-top:16px">
    <div class="nav-label">Recent Tasks</div>
    <div id="recentTasks"></div>
  </div>
</nav>

<!-- Main -->
<main class="main">

  <!-- Overview panel -->
  <div class="panel active" id="panel-overview">
    <div class="grid4" style="margin-bottom:16px">
      <div class="stat-card blue">
        <div class="stat-label">Total Tasks</div>
        <div class="stat-num" id="statTasks">0</div>
        <div style="font-size:.72rem;color:var(--muted)">submitted</div>
      </div>
      <div class="stat-card purple">
        <div class="stat-label">Active Agents</div>
        <div class="stat-num" id="statAgents">4</div>
        <div style="font-size:.72rem;color:var(--muted)">specialised</div>
      </div>
      <div class="stat-card green">
        <div class="stat-label">Tools Available</div>
        <div class="stat-num" id="statTools">10</div>
        <div style="font-size:.72rem;color:var(--muted)">registered</div>
      </div>
      <div class="stat-card amber">
        <div class="stat-label">Memory Entries</div>
        <div class="stat-num" id="statMemory">0</div>
        <div style="font-size:.72rem;color:var(--muted)">stored</div>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">Agent Activity Feed</div>
            <div class="card-sub">Real-time execution events</div>
          </div>
          <button class="btn btn-ghost" style="font-size:.72rem;padding:5px 10px" onclick="clearFeed()">Clear</button>
        </div>
        <div class="feed" id="activityFeed">
          <div style="text-align:center;padding:30px;color:var(--muted);font-size:.82rem">
            Submit a task to see live agent activity here.
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">Quick Submit</div>
            <div class="card-sub">Send a task to the agent system</div>
          </div>
        </div>
        <div class="form-group">
          <label class="form-label">Goal</label>
          <textarea class="form-textarea" id="quickGoal" rows="3"
            placeholder="e.g. Research the latest advances in transformer architectures and write a summary..."></textarea>
        </div>
        <div style="display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap">
          <button class="btn btn-ghost" style="font-size:.72rem;padding:5px 10px"
            onclick="setQuickGoal('Search the web for the top 5 Python libraries for data analysis in 2025 and summarise their key features.')">Research</button>
          <button class="btn btn-ghost" style="font-size:.72rem;padding:5px 10px"
            onclick="setQuickGoal('Write a Python function that implements binary search with full type hints, docstring, and unit tests.')">Code</button>
          <button class="btn btn-ghost" style="font-size:.72rem;padding:5px 10px"
            onclick="setQuickGoal('Generate a statistical analysis plan for a dataset with 10000 rows and 20 columns, including recommended visualisations.')">Data</button>
        </div>
        <button class="btn btn-primary" id="quickSubmitBtn" onclick="quickSubmit()" style="width:100%">
          Submit Task
        </button>
        <div id="quickResult" style="margin-top:12px;display:none">
          <div class="card-sub" style="margin-bottom:6px">Result</div>
          <div class="result-box" id="quickResultText"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Submit Task panel -->
  <div class="panel" id="panel-submit">
    <div class="card" style="max-width:700px">
      <div class="card-header">
        <div>
          <div class="card-title">Submit New Task</div>
          <div class="card-sub">The orchestrator will decompose and route your task to specialised agents</div>
        </div>
      </div>
      <div class="form-group">
        <label class="form-label">Goal Description</label>
        <textarea class="form-textarea" id="taskGoal" rows="4"
          placeholder="Describe what you want to accomplish in detail..."></textarea>
      </div>
      <div class="form-group">
        <label class="form-label">Additional Context (JSON, optional)</label>
        <textarea class="form-textarea" id="taskContext" rows="3"
          placeholder='{"language": "Python", "framework": "FastAPI"}'></textarea>
      </div>
      <div style="display:flex;gap:10px">
        <button class="btn btn-primary" id="submitBtn" onclick="submitTask()">Submit Task</button>
        <button class="btn btn-ghost" onclick="clearForm()">Clear</button>
      </div>
      <div id="submitResult" style="margin-top:16px;display:none">
        <div class="card" style="background:var(--card2)">
          <div class="card-header">
            <div>
              <div class="card-title">Task Result</div>
              <div class="card-sub" id="submitTaskId"></div>
            </div>
            <span class="feed-badge" id="submitStatusBadge"></span>
          </div>
          <div class="result-box" id="submitResultText"></div>
          <div style="margin-top:12px">
            <div class="card-sub" style="margin-bottom:8px">Execution Steps</div>
            <div class="timeline" id="stepsTimeline"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Agents panel -->
  <div class="panel" id="panel-agents">
    <div class="card-title" style="margin-bottom:16px">Registered Agents</div>
    <div class="agent-grid" id="agentGrid">
      <div style="color:var(--muted);font-size:.85rem">Loading agents...</div>
    </div>
    <div class="card" style="margin-top:20px;max-width:700px">
      <div class="card-header">
        <div>
          <div class="card-title">Direct Agent Invocation</div>
          <div class="card-sub">Bypass orchestration and call a specific agent</div>
        </div>
      </div>
      <div class="form-group">
        <label class="form-label">Agent</label>
        <select class="form-input" id="agentSelect" style="appearance:auto">
          <option value="research_agent">Research Agent</option>
          <option value="code_agent">Code Agent</option>
          <option value="data_agent">Data Agent</option>
          <option value="reviewer_agent">Reviewer Agent</option>
        </select>
      </div>
      <div class="form-group">
        <label class="form-label">Task</label>
        <textarea class="form-textarea" id="agentTask" rows="3" placeholder="Describe the task for this agent..."></textarea>
      </div>
      <button class="btn btn-primary" id="agentInvokeBtn" onclick="invokeAgent()">Invoke Agent</button>
      <div id="agentResult" style="margin-top:12px;display:none">
        <div class="result-box" id="agentResultText"></div>
      </div>
    </div>
  </div>

  <!-- Memory panel -->
  <div class="panel" id="panel-memory">
    <div class="card" style="max-width:700px">
      <div class="card-header">
        <div>
          <div class="card-title">Memory Browser</div>
          <div class="card-sub">Search across episodic and semantic memory tiers</div>
        </div>
      </div>
      <div class="tabs">
        <div class="tab active" onclick="setMemTab('episodic',this)">Episodic Memory</div>
        <div class="tab" onclick="setMemTab('semantic',this)">Semantic Memory</div>
      </div>
      <div class="form-group">
        <label class="form-label">Search Query</label>
        <div style="display:flex;gap:8px">
          <input class="form-input" id="memQuery" placeholder="Search past tasks and knowledge..."
            onkeydown="if(event.key==='Enter')searchMemory()" style="flex:1">
          <button class="btn btn-primary" onclick="searchMemory()">Search</button>
        </div>
      </div>
      <div id="memResults">
        <div style="color:var(--muted);font-size:.82rem;text-align:center;padding:20px">
          Enter a query to search memory.
        </div>
      </div>
    </div>
  </div>

  <!-- Tools panel -->
  <div class="panel" id="panel-tools">
    <div class="card-title" style="margin-bottom:16px">Available Tools</div>
    <div id="toolsGrid" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px">
      <div style="color:var(--muted);font-size:.85rem">Loading tools...</div>
    </div>
  </div>

</main>
</div>

<script>
const API = '/api/v1';
let currentMemTab = 'episodic';
let taskCount = 0;
let memCount = 0;

// ── Panel navigation ────────────────────────────────────────────────────────
function showPanel(name) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('panel-' + name).classList.add('active');
  event.currentTarget.classList.add('active');
}

// ── Feed ────────────────────────────────────────────────────────────────────
const agentIcons = {
  research_agent: {icon:'🔍', color:'#3b82f6'},
  code_agent: {icon:'💻', color:'#a855f7'},
  data_agent: {icon:'📊', color:'#06b6d4'},
  reviewer_agent: {icon:'🔍', color:'#f59e0b'},
  orchestrator: {icon:'🧠', color:'#10b981'},
};

function addFeedItem(event) {
  const feed = document.getElementById('activityFeed');
  const placeholder = feed.querySelector('div[style*="text-align:center"]');
  if (placeholder) placeholder.remove();

  const info = agentIcons[event.agent || event.event] || {icon:'⚡', color:'#64748b'};
  const badgeClass =
    event.status === 'completed' || event.event === 'task_completed' ? 'badge-done' :
    event.status === 'failed' || event.event === 'task_failed' ? 'badge-failed' :
    event.event === 'task_started' || event.event === 'plan_started' ? 'badge-running' :
    'badge-pending';
  const badgeText =
    event.event === 'task_completed' || event.event === 'plan_completed' ? 'Done' :
    event.event === 'task_failed' ? 'Failed' :
    event.event === 'task_started' ? 'Running' :
    event.event === 'plan_ready' ? 'Planned' : 'Event';

  const item = document.createElement('div');
  item.className = 'feed-item';
  item.innerHTML = `
    <div class="feed-icon" style="background:${info.color}20;color:${info.color}">${info.icon}</div>
    <div class="feed-content">
      <div class="feed-title">${escHtml(event.goal || event.task_name || event.event || 'Event')}</div>
      <div class="feed-meta">${event.agent || event.task_id?.slice(0,8) || ''} &bull; ${new Date().toLocaleTimeString()}</div>
    </div>
    <span class="feed-badge ${badgeClass}">${badgeText}</span>
  `;
  feed.insertBefore(item, feed.firstChild);
  if (feed.children.length > 30) feed.lastChild.remove();
}

function clearFeed() {
  document.getElementById('activityFeed').innerHTML =
    '<div style="text-align:center;padding:30px;color:var(--muted);font-size:.82rem">Feed cleared.</div>';
}

// ── Quick Submit ─────────────────────────────────────────────────────────────
function setQuickGoal(text) {
  document.getElementById('quickGoal').value = text;
}

async function quickSubmit() {
  const goal = document.getElementById('quickGoal').value.trim();
  if (!goal) return;
  const btn = document.getElementById('quickSubmitBtn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Running…';
  document.getElementById('quickResult').style.display = 'none';

  addFeedItem({event:'task_started', goal});
  taskCount++;
  document.getElementById('statTasks').textContent = taskCount;

  try {
    const res = await fetch(`${API}/tasks/execute`, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({goal})
    });
    const data = await res.json();
    const answer = data.result?.answer || data.error || 'No result.';
    document.getElementById('quickResultText').textContent = answer;
    document.getElementById('quickResult').style.display = 'block';
    addFeedItem({event:'task_completed', goal, status:'completed'});
    addRecentTask(goal, data.status || 'completed');
    memCount++;
    document.getElementById('statMemory').textContent = memCount;
  } catch(e) {
    document.getElementById('quickResultText').textContent = 'Error: ' + e.message;
    document.getElementById('quickResult').style.display = 'block';
    addFeedItem({event:'task_failed', goal});
  }
  btn.disabled = false;
  btn.innerHTML = 'Submit Task';
}

// ── Full Task Submit ─────────────────────────────────────────────────────────
async function submitTask() {
  const goal = document.getElementById('taskGoal').value.trim();
  if (!goal) return;
  let context = null;
  const ctxRaw = document.getElementById('taskContext').value.trim();
  if (ctxRaw) { try { context = JSON.parse(ctxRaw); } catch(e) {} }

  const btn = document.getElementById('submitBtn');
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Running…';
  document.getElementById('submitResult').style.display = 'none';

  taskCount++;
  document.getElementById('statTasks').textContent = taskCount;
  addFeedItem({event:'task_started', goal});

  try {
    const res = await fetch(`${API}/tasks/execute`, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({goal, context})
    });
    const data = await res.json();
    const answer = data.result?.answer || data.error || 'No result.';
    const status = data.status || 'unknown';

    document.getElementById('submitTaskId').textContent = 'Task ID: ' + (data.id || 'N/A');
    const badge = document.getElementById('submitStatusBadge');
    badge.textContent = status;
    badge.className = 'feed-badge ' + (status === 'completed' ? 'badge-done' : status === 'failed' ? 'badge-failed' : 'badge-pending');
    document.getElementById('submitResultText').textContent = answer;

    // Render plan subtasks
    const timeline = document.getElementById('stepsTimeline');
    timeline.innerHTML = '';
    const plan = data.plan;
    if (plan && plan.subtasks) {
      plan.subtasks.forEach((t, i) => {
        const st = t.status === 'completed' ? 'obs' : t.status === 'failed' ? 'action' : 'thought';
        const el = document.createElement('div');
        el.className = 'step';
        el.innerHTML = `
          <div class="step-num ${st}">${i+1}</div>
          <div class="step-body">
            <div class="step-label" style="color:${t.status==='completed'?'var(--green)':t.status==='failed'?'var(--red)':'var(--amber)'}">${t.status} &bull; ${t.agent_name}</div>
            <div class="step-text">${escHtml(t.name + ': ' + t.description)}</div>
          </div>
        `;
        timeline.appendChild(el);
      });
    }

    document.getElementById('submitResult').style.display = 'block';
    addFeedItem({event:'task_completed', goal, status});
    addRecentTask(goal, status);
    memCount++;
    document.getElementById('statMemory').textContent = memCount;
  } catch(e) {
    document.getElementById('submitResultText').textContent = 'Error: ' + e.message;
    document.getElementById('submitResult').style.display = 'block';
  }
  btn.disabled = false; btn.innerHTML = 'Submit Task';
}

function clearForm() {
  document.getElementById('taskGoal').value = '';
  document.getElementById('taskContext').value = '';
  document.getElementById('submitResult').style.display = 'none';
}

// ── Recent tasks sidebar ─────────────────────────────────────────────────────
function addRecentTask(goal, status) {
  const container = document.getElementById('recentTasks');
  const item = document.createElement('div');
  item.className = 'nav-item';
  item.style.fontSize = '.75rem';
  const short = goal.length > 28 ? goal.slice(0,28)+'…' : goal;
  const color = status === 'completed' ? 'var(--green)' : status === 'failed' ? 'var(--red)' : 'var(--amber)';
  item.innerHTML = `<span style="width:7px;height:7px;border-radius:50%;background:${color};flex-shrink:0;display:inline-block"></span>${escHtml(short)}`;
  container.insertBefore(item, container.firstChild);
  if (container.children.length > 5) container.lastChild.remove();
}

// ── Load agents ──────────────────────────────────────────────────────────────
const agentMeta = {
  research_agent: {icon:'🔍', color:'#3b82f6', colorDim:'var(--blue-dim)'},
  code_agent:     {icon:'💻', color:'#a855f7', colorDim:'var(--purple-dim)'},
  data_agent:     {icon:'📊', color:'#06b6d4', colorDim:'var(--cyan-dim)'},
  reviewer_agent: {icon:'🛡️', color:'#f59e0b', colorDim:'var(--amber-dim)'},
  orchestrator:   {icon:'🧠', color:'#10b981', colorDim:'var(--green-dim)'},
};

async function loadAgents() {
  try {
    const res = await fetch(`${API}/agents`);
    const agents = await res.json();
    const grid = document.getElementById('agentGrid');
    grid.innerHTML = '';
    agents.forEach(a => {
      const m = agentMeta[a.name] || {icon:'🤖',color:'#64748b',colorDim:'rgba(100,116,139,.12)'};
      const card = document.createElement('div');
      card.className = 'agent-card';
      card.innerHTML = `
        <div class="agent-header">
          <div class="agent-icon" style="background:${m.colorDim};font-size:20px">${m.icon}</div>
          <div>
            <div class="agent-name">${escHtml(a.name.replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase()))}</div>
            <div class="agent-role" style="color:${m.color}">${a.allowed_tools.length} tools</div>
          </div>
        </div>
        <div style="font-size:.75rem;color:var(--muted);line-height:1.5;margin-bottom:8px">${escHtml(a.description||'')}</div>
        <div class="agent-tools">${a.allowed_tools.map(t=>`<span class="tool-chip">${escHtml(t)}</span>`).join('')}</div>
      `;
      grid.appendChild(card);
    });
    document.getElementById('statAgents').textContent = agents.length;
    document.getElementById('agentCount').textContent = agents.length;
  } catch(e) {}
}

// ── Invoke agent ─────────────────────────────────────────────────────────────
async function invokeAgent() {
  const name = document.getElementById('agentSelect').value;
  const task = document.getElementById('agentTask').value.trim();
  if (!task) return;
  const btn = document.getElementById('agentInvokeBtn');
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Running…';
  document.getElementById('agentResult').style.display = 'none';
  try {
    const res = await fetch(`${API}/agents/${name}/invoke`, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({task})
    });
    const data = await res.json();
    document.getElementById('agentResultText').textContent = data.answer || data.detail || 'No answer.';
    document.getElementById('agentResult').style.display = 'block';
    addFeedItem({event:'task_completed', agent:name, goal:task, status:'completed'});
  } catch(e) {
    document.getElementById('agentResultText').textContent = 'Error: ' + e.message;
    document.getElementById('agentResult').style.display = 'block';
  }
  btn.disabled = false; btn.innerHTML = 'Invoke Agent';
}

// ── Load tools ───────────────────────────────────────────────────────────────
const toolColors = {
  calculator:'#10b981', code_execute:'#a855f7', file_read:'#3b82f6',
  file_write:'#3b82f6', http_request:'#f59e0b', web_search:'#06b6d4',
  azure_openai_chat:'#ef4444', cosmos_db_query:'#f97316',
  blob_storage:'#8b5cf6', azure_functions_invoke:'#ec4899'
};
const toolIcons = {
  calculator:'🧮', code_execute:'💻', file_read:'📄', file_write:'✏️',
  http_request:'🌐', web_search:'🔍', azure_openai_chat:'🤖',
  cosmos_db_query:'🗃️', blob_storage:'☁️', azure_functions_invoke:'⚡'
};

async function loadTools() {
  try {
    const res = await fetch(`${API}/tools`);
    const tools = await res.json();
    const grid = document.getElementById('toolsGrid');
    grid.innerHTML = '';
    tools.forEach(t => {
      const color = toolColors[t.name] || '#64748b';
      const icon = toolIcons[t.name] || '🔧';
      const card = document.createElement('div');
      card.className = 'agent-card';
      card.innerHTML = `
        <div class="agent-header">
          <div class="agent-icon" style="background:${color}20;font-size:20px">${icon}</div>
          <div>
            <div class="agent-name">${escHtml(t.name)}</div>
            <div class="agent-role" style="color:${color}">Tool</div>
          </div>
        </div>
        <div style="font-size:.75rem;color:var(--muted);line-height:1.5">${escHtml(t.description||'')}</div>
      `;
      grid.appendChild(card);
    });
    document.getElementById('statTools').textContent = tools.length;
    document.getElementById('toolCount').textContent = tools.length;
  } catch(e) {}
}

// ── Memory search ────────────────────────────────────────────────────────────
function setMemTab(type, el) {
  currentMemTab = type;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  el.classList.add('active');
}

async function searchMemory() {
  const query = document.getElementById('memQuery').value.trim();
  if (!query) return;
  const container = document.getElementById('memResults');
  container.innerHTML = '<div style="color:var(--muted);font-size:.82rem;text-align:center;padding:12px"><span class="spinner"></span> Searching…</div>';
  try {
    const res = await fetch(`${API}/memory/search?query=${encodeURIComponent(query)}&memory_type=${currentMemTab}&top_k=10`);
    const data = await res.json();
    container.innerHTML = '';
    if (!data.results || data.results.length === 0) {
      container.innerHTML = '<div style="color:var(--muted);font-size:.82rem;text-align:center;padding:20px">No results found.</div>';
      return;
    }
    data.results.forEach(r => {
      const el = document.createElement('div');
      el.className = 'mem-result';
      el.innerHTML = `
        <div class="mem-content">${escHtml(r.content)}</div>
        <div class="mem-meta">
          <span>Source: ${escHtml(r.source || 'unknown')}</span>
          <span>ID: ${r.id.slice(0,8)}</span>
          ${r.created_at ? `<span>${new Date(r.created_at).toLocaleString()}</span>` : ''}
        </div>
      `;
      container.appendChild(el);
    });
  } catch(e) {
    container.innerHTML = `<div style="color:var(--red);font-size:.82rem;padding:12px">Error: ${e.message}</div>`;
  }
}

// ── Utilities ─────────────────────────────────────────────────────────────────
function escHtml(t) {
  const d = document.createElement('div'); d.textContent = String(t||''); return d.innerHTML;
}

// ── Init ─────────────────────────────────────────────────────────────────────
loadAgents();
loadTools();
</script>
</body>
</html>"""
