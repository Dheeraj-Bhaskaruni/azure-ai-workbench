"""FastAPI application entry point with CORS, middleware, and health check."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from src.api.dependencies import get_container
from src.api.middleware import APIKeyMiddleware, RateLimitMiddleware, RequestLoggingMiddleware
from src.api.routes import collections, documents, evaluation, query
from src.api.schemas import HealthResponse
from src.config.logging_config import setup_logging
from src.config.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: setup on startup, teardown on shutdown."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level, json_output=not settings.debug)
    # Pre-warm the service container
    get_container()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="RAG-powered product assistant API",
        lifespan=lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Custom middleware (order matters: outermost first) ────────────────
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window,
    )
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    app.add_middleware(APIKeyMiddleware, api_key=api_key)

    # ── Routes ───────────────────────────────────────────────────────────
    app.include_router(query.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(collections.router, prefix="/api/v1")
    app.include_router(evaluation.router, prefix="/api/v1")

    # ── Health check ─────────────────────────────────────────────────────
    @app.get("/health", response_model=HealthResponse, tags=["health"])
    async def health_check() -> HealthResponse:
        services: dict[str, str] = {}
        try:
            container = get_container()
            # Check vector store
            try:
                container.vector_store.list_collections()
                services["vector_store"] = "ok"
            except Exception:
                services["vector_store"] = "unavailable"

            # Check Redis
            try:
                if container.embedding_cache.ping():
                    services["redis"] = "ok"
                else:
                    services["redis"] = "unavailable"
            except Exception:
                services["redis"] = "unavailable"
        except Exception:
            services["initialization"] = "failed"

        status = "ok" if all(v == "ok" for v in services.values()) else "degraded"
        return HealthResponse(
            status=status,
            version=settings.app_version,
            services=services,
        )

    # ── Chat UI ──────────────────────────────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def chat_ui():
        return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Azure RAG Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg-primary:#0a0f1a;
  --bg-secondary:#111827;
  --bg-card:#1a2332;
  --bg-input:#0d1520;
  --border:#1e2d3d;
  --text-primary:#e8edf3;
  --text-secondary:#8899aa;
  --text-muted:#5a6a7a;
  --accent:#10b981;
  --accent-dim:#065f46;
  --accent-glow:rgba(16,185,129,0.15);
  --user-bubble:#0f766e;
  --user-bubble-border:#14b8a6;
  --assistant-bubble:#1a2332;
  --assistant-bubble-border:#2a3a4a;
  --citation-bg:rgba(16,185,129,0.12);
  --citation-border:#10b981;
  --source-bg:#0f1a2a;
  --source-border:#1a3a4a;
  --shadow:0 4px 24px rgba(0,0,0,0.4);
}
html,body{height:100%;font-family:'Inter',system-ui,sans-serif;background:var(--bg-primary);color:var(--text-primary)}
body{display:flex;flex-direction:column;overflow:hidden}

/* Header */
.header{
  background:linear-gradient(135deg,#0a1628 0%,#112240 50%,#0a1628 100%);
  border-bottom:1px solid var(--border);
  padding:20px 24px;
  text-align:center;
  flex-shrink:0;
  position:relative;
  overflow:hidden;
}
.header::before{
  content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;
  background:radial-gradient(circle at 50% 120%,rgba(16,185,129,0.06) 0%,transparent 60%);
  pointer-events:none;
}
.header h1{
  font-size:1.6rem;font-weight:700;
  background:linear-gradient(135deg,#10b981 0%,#2dd4bf 40%,#67e8f9 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;letter-spacing:-0.02em;position:relative;
}
.header .subtitle{
  font-size:0.8rem;color:var(--text-muted);margin-top:4px;font-weight:400;
  letter-spacing:0.04em;position:relative;
}
.header .status-dot{
  display:inline-block;width:7px;height:7px;border-radius:50%;
  background:#10b981;margin-right:6px;vertical-align:middle;
  box-shadow:0 0 6px rgba(16,185,129,0.5);
  animation:pulse-dot 2s ease-in-out infinite;
}
@keyframes pulse-dot{0%,100%{opacity:1}50%{opacity:0.4}}

/* Chat area */
.chat-area{
  flex:1;overflow-y:auto;padding:24px 16px;
  display:flex;flex-direction:column;gap:16px;
  scrollbar-width:thin;scrollbar-color:var(--border) transparent;
}
.chat-area::-webkit-scrollbar{width:6px}
.chat-area::-webkit-scrollbar-track{background:transparent}
.chat-area::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* Welcome */
.welcome{
  text-align:center;padding:40px 20px;
  animation:fadeIn 0.6s ease;
}
.welcome-icon{
  width:64px;height:64px;margin:0 auto 16px;
  border-radius:16px;
  background:linear-gradient(135deg,var(--accent-dim),#0f766e);
  display:flex;align-items:center;justify-content:center;
  font-size:28px;box-shadow:0 0 30px rgba(16,185,129,0.15);
}
.welcome h2{font-size:1.2rem;font-weight:600;color:var(--text-primary);margin-bottom:6px}
.welcome p{font-size:0.85rem;color:var(--text-secondary);max-width:400px;margin:0 auto;line-height:1.5}

/* Messages */
.msg-row{display:flex;gap:10px;animation:slideUp 0.3s ease}
.msg-row.user{justify-content:flex-end}
.msg-row.assistant{justify-content:flex-start}

.msg-avatar{
  width:32px;height:32px;border-radius:10px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
  font-size:14px;font-weight:600;margin-top:2px;
}
.msg-row.assistant .msg-avatar{background:linear-gradient(135deg,var(--accent-dim),#0f766e);color:#a7f3d0}
.msg-row.user .msg-avatar{background:linear-gradient(135deg,#1e3a5f,#1e40af);color:#93c5fd}

.msg-bubble{
  max-width:75%;padding:12px 16px;border-radius:16px;
  font-size:0.9rem;line-height:1.6;position:relative;
  word-wrap:break-word;
}
.msg-row.user .msg-bubble{
  background:linear-gradient(135deg,#0f766e,#0d6e64);
  border:1px solid rgba(20,184,166,0.25);
  border-bottom-right-radius:4px;color:#d1fae5;
}
.msg-row.assistant .msg-bubble{
  background:var(--assistant-bubble);
  border:1px solid var(--assistant-bubble-border);
  border-bottom-left-radius:4px;color:var(--text-primary);
}

/* Citations in answer text */
.citation-mark{
  background:var(--citation-bg);border:1px solid rgba(16,185,129,0.3);
  border-radius:4px;padding:1px 5px;font-size:0.78rem;
  color:var(--accent);font-weight:600;cursor:default;
}

/* Sources card */
.sources-card{
  margin-top:10px;background:var(--source-bg);
  border:1px solid var(--source-border);border-radius:12px;
  padding:10px 14px;
}
.sources-title{
  font-size:0.72rem;font-weight:600;color:var(--accent);
  text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;
  display:flex;align-items:center;gap:6px;
}
.sources-title svg{width:14px;height:14px;fill:var(--accent)}
.source-item{
  display:flex;align-items:center;justify-content:space-between;
  padding:6px 10px;border-radius:8px;margin-bottom:4px;
  background:rgba(16,185,129,0.04);border:1px solid rgba(30,45,61,0.6);
  transition:background 0.2s;
}
.source-item:hover{background:rgba(16,185,129,0.08)}
.source-name{font-size:0.78rem;color:var(--text-secondary);font-weight:500}
.source-score{
  font-size:0.7rem;font-weight:600;padding:2px 8px;border-radius:20px;
  background:rgba(16,185,129,0.12);color:var(--accent);
}

/* Not relevant badge */
.not-relevant{
  display:inline-block;margin-top:8px;font-size:0.72rem;
  color:#f59e0b;background:rgba(245,158,11,0.1);
  border:1px solid rgba(245,158,11,0.25);border-radius:6px;
  padding:3px 10px;
}

/* Loading */
.loading-row{display:flex;gap:10px;animation:slideUp 0.3s ease}
.loading-dots{display:flex;gap:5px;padding:14px 18px}
.loading-dots span{
  width:8px;height:8px;border-radius:50%;background:var(--accent);
  animation:bounce 1.4s ease-in-out infinite;opacity:0.4;
}
.loading-dots span:nth-child(2){animation-delay:0.16s}
.loading-dots span:nth-child(3){animation-delay:0.32s}
@keyframes bounce{0%,80%,100%{transform:scale(0.6);opacity:0.4}40%{transform:scale(1);opacity:1}}
.loading-text{font-size:0.78rem;color:var(--text-muted);align-self:center}

/* Input area */
.input-area{
  flex-shrink:0;padding:12px 16px 16px;
  background:linear-gradient(180deg,transparent 0%,var(--bg-secondary) 20%);
  border-top:1px solid var(--border);
}
.chips{
  display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;justify-content:center;
}
.chip{
  font-size:0.75rem;padding:6px 14px;border-radius:20px;
  background:var(--bg-card);border:1px solid var(--border);
  color:var(--text-secondary);cursor:pointer;
  transition:all 0.2s;font-family:inherit;white-space:nowrap;
}
.chip:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-glow)}

.input-row{
  display:flex;gap:10px;max-width:800px;margin:0 auto;
}
.input-row textarea{
  flex:1;resize:none;border:1px solid var(--border);
  border-radius:14px;padding:12px 16px;font-size:0.9rem;
  font-family:inherit;background:var(--bg-input);color:var(--text-primary);
  outline:none;transition:border-color 0.2s;
  min-height:46px;max-height:120px;line-height:1.4;
}
.input-row textarea::placeholder{color:var(--text-muted)}
.input-row textarea:focus{border-color:var(--accent)}
.send-btn{
  width:46px;height:46px;border-radius:14px;border:none;
  background:linear-gradient(135deg,#10b981,#0d9488);
  color:#fff;cursor:pointer;display:flex;align-items:center;justify-content:center;
  transition:all 0.2s;flex-shrink:0;align-self:flex-end;
}
.send-btn:hover{transform:scale(1.05);box-shadow:0 0 20px rgba(16,185,129,0.3)}
.send-btn:disabled{opacity:0.4;cursor:not-allowed;transform:none;box-shadow:none}
.send-btn svg{width:20px;height:20px}

@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes slideUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}

/* Responsive */
@media(max-width:600px){
  .msg-bubble{max-width:88%}
  .header h1{font-size:1.3rem}
  .welcome{padding:24px 16px}
}
</style>
</head>
<body>

<div class="header">
  <h1>Azure RAG Assistant</h1>
  <div class="subtitle"><span class="status-dot"></span>Powered by Azure OpenAI GPT-4o</div>
</div>

<div class="chat-area" id="chatArea">
  <div class="welcome" id="welcome">
    <div class="welcome-icon">&#x1F50D;</div>
    <h2>Ask me anything</h2>
    <p>I search through your documents using retrieval-augmented generation to give accurate, sourced answers.</p>
  </div>
</div>

<div class="input-area">
  <div class="chips" id="chips">
    <button class="chip" onclick="askQuestion(this.textContent)">What is Azure ML?</button>
    <button class="chip" onclick="askQuestion(this.textContent)">Tell me about Qwen2.5</button>
    <button class="chip" onclick="askQuestion(this.textContent)">MLOps best practices</button>
  </div>
  <div class="input-row">
    <textarea id="userInput" placeholder="Ask a question..." rows="1"
      onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"></textarea>
    <button class="send-btn" id="sendBtn" onclick="sendMessage()">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"
        stroke-linecap="round" stroke-linejoin="round">
        <line x1="22" y1="2" x2="11" y2="13"></line>
        <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
      </svg>
    </button>
  </div>
</div>

<script>
const chatArea=document.getElementById('chatArea');
const userInput=document.getElementById('userInput');
const sendBtn=document.getElementById('sendBtn');
const welcome=document.getElementById('welcome');
const chips=document.getElementById('chips');
let busy=false;

// Auto-resize textarea
userInput.addEventListener('input',()=>{
  userInput.style.height='auto';
  userInput.style.height=Math.min(userInput.scrollHeight,120)+'px';
});

function askQuestion(q){userInput.value=q;sendMessage()}

function escapeHtml(t){
  const d=document.createElement('div');d.textContent=t;return d.innerHTML;
}

function highlightCitations(text,citations){
  if(!citations||!citations.length)return escapeHtml(text);
  let safe=escapeHtml(text);
  // Highlight [n] style refs
  safe=safe.replace(/\\[(\\d+)\\]/g,'<span class="citation-mark">[$1]</span>');
  return safe;
}

function renderSources(sources){
  if(!sources||!sources.length)return '';
  let items=sources.map(s=>{
    const name=s.metadata&&s.metadata.source?s.metadata.source:'Unknown';
    const score=s.score!=null?(s.score*100).toFixed(1)+'%':'N/A';
    return `<div class="source-item">
      <span class="source-name">${escapeHtml(name)}</span>
      <span class="source-score">${score}</span>
    </div>`;
  }).join('');
  return `<div class="sources-card">
    <div class="sources-title">
      <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8" fill="none" stroke="currentColor" stroke-width="2"/></svg>
      Sources
    </div>
    ${items}
  </div>`;
}

function addMessage(role,content,extra=''){
  if(welcome)welcome.style.display='none';
  const row=document.createElement('div');
  row.className='msg-row '+role;
  const avatarLabel=role==='user'?'U':'AI';
  row.innerHTML=`
    ${role==='assistant'?`<div class="msg-avatar">${avatarLabel}</div>`:''}
    <div class="msg-bubble">${content}${extra}</div>
    ${role==='user'?`<div class="msg-avatar">${avatarLabel}</div>`:''}
  `;
  chatArea.appendChild(row);
  chatArea.scrollTop=chatArea.scrollHeight;
  return row;
}

function showLoading(){
  const row=document.createElement('div');
  row.className='loading-row';
  row.id='loadingIndicator';
  row.innerHTML=`
    <div class="msg-avatar" style="background:linear-gradient(135deg,var(--accent-dim),#0f766e);color:#a7f3d0;font-size:14px;font-weight:600;width:32px;height:32px;border-radius:10px;display:flex;align-items:center;justify-content:center;flex-shrink:0">AI</div>
    <div class="loading-dots"><span></span><span></span><span></span></div>
    <span class="loading-text">Searching documents...</span>
  `;
  chatArea.appendChild(row);
  chatArea.scrollTop=chatArea.scrollHeight;
}
function hideLoading(){
  const el=document.getElementById('loadingIndicator');
  if(el)el.remove();
}

async function sendMessage(){
  const q=userInput.value.trim();
  if(!q||busy)return;
  busy=true;sendBtn.disabled=true;
  chips.style.display='none';

  addMessage('user',escapeHtml(q));
  userInput.value='';userInput.style.height='auto';
  showLoading();

  try{
    const res=await fetch('/api/v1/query',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({query:q,top_k:3})
    });
    hideLoading();
    if(!res.ok){
      const err=await res.text();
      addMessage('assistant','Sorry, something went wrong: '+escapeHtml(err));
    }else{
      const data=await res.json();
      const answerHtml=highlightCitations(data.answer||'No answer returned.',data.citations);
      let extra='';
      if(data.is_relevant===false){
        extra+='<div class="not-relevant">&#x26A0; The question may not be fully covered by available documents</div>';
      }
      extra+=renderSources(data.sources);
      addMessage('assistant',answerHtml,extra);
    }
  }catch(e){
    hideLoading();
    addMessage('assistant','Connection error. Please check that the API is running.');
  }
  busy=false;sendBtn.disabled=false;
  userInput.focus();
}

userInput.focus();
</script>
</body>
</html>"""

    return app


app = create_app()
