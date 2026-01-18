"""FastAPI application for the LLM Data Pipeline."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from src.api.routes import datasets, evaluations, pipelines
from src.azure_integration.api_routes import router as azure_nlp_router
from src.config.logging_config import get_logger, setup_logging
from src.config.settings import settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    setup_logging(settings.log_level)
    logger.info("app_starting", app_name=settings.app_name)
    yield
    logger.info("app_shutting_down")


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Production LLM Data Pipeline & Evaluation Framework",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing."""
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round(duration * 1000, 2),
    )
    return response


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "app": settings.app_name}


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the NLP Data Pipeline dashboard UI."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Azure NLP Data Pipeline</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg-primary:#0f1117;--bg-secondary:#161822;--bg-card:#1c1f2e;
  --bg-input:#12141f;--border:#2a2d3e;--border-focus:#5b6abf;
  --text-primary:#e8eaed;--text-secondary:#9aa0b4;--text-muted:#636880;
  --accent:#6c63ff;--accent-hover:#7b73ff;--accent-glow:rgba(108,99,255,0.25);
  --gradient:linear-gradient(135deg,#6c63ff 0%,#3b82f6 50%,#8b5cf6 100%);
  --positive:#22c55e;--negative:#ef4444;--neutral:#6b7280;--mixed:#f59e0b;
  --radius:12px;--radius-sm:8px;--shadow:0 4px 24px rgba(0,0,0,0.3);
}
body{font-family:'Inter',sans-serif;background:var(--bg-primary);color:var(--text-primary);min-height:100vh;overflow-x:hidden}
.bg-glow{position:fixed;width:600px;height:600px;border-radius:50%;filter:blur(120px);opacity:.08;pointer-events:none;z-index:0}
.bg-glow-1{top:-200px;left:-100px;background:#6c63ff}
.bg-glow-2{bottom:-200px;right:-100px;background:#3b82f6}
.container{max-width:1100px;margin:0 auto;padding:2rem 1.5rem;position:relative;z-index:1}

/* Header */
header{text-align:center;margin-bottom:2.5rem}
.logo{display:inline-flex;align-items:center;gap:.75rem;margin-bottom:.75rem}
.logo-icon{width:48px;height:48px;background:var(--gradient);border-radius:var(--radius-sm);display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-weight:700;color:#fff;box-shadow:0 0 24px var(--accent-glow)}
h1{font-size:1.75rem;font-weight:700;background:var(--gradient);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.subtitle{color:var(--text-secondary);font-size:.9rem;font-weight:400;margin-top:.25rem}
.status-bar{display:flex;justify-content:center;gap:1.5rem;margin-top:1rem}
.status-item{display:flex;align-items:center;gap:.4rem;font-size:.75rem;color:var(--text-muted)}
.status-dot{width:7px;height:7px;border-radius:50%;background:var(--positive);box-shadow:0 0 6px var(--positive)}

/* Main grid */
.main-grid{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;align-items:start}
@media(max-width:768px){.main-grid{grid-template-columns:1fr}}

/* Cards */
.card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:1.5rem;box-shadow:var(--shadow)}
.card-title{font-size:.85rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--text-secondary);margin-bottom:1rem;display:flex;align-items:center;gap:.5rem}
.card-title svg{width:16px;height:16px;stroke:var(--accent);stroke-width:2;fill:none}

/* Textarea */
textarea{width:100%;min-height:200px;background:var(--bg-input);border:1px solid var(--border);border-radius:var(--radius-sm);padding:1rem;color:var(--text-primary);font-family:'Inter',monospace;font-size:.875rem;line-height:1.6;resize:vertical;transition:border-color .2s}
textarea:focus{outline:none;border-color:var(--border-focus);box-shadow:0 0 0 3px var(--accent-glow)}
textarea::placeholder{color:var(--text-muted)}
.char-count{text-align:right;font-size:.7rem;color:var(--text-muted);margin-top:.4rem}

/* Buttons */
.btn-grid{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;margin-top:1rem}
.btn{padding:.65rem 1rem;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--bg-secondary);color:var(--text-primary);font-family:'Inter',sans-serif;font-size:.8rem;font-weight:500;cursor:pointer;transition:all .2s;display:flex;align-items:center;justify-content:center;gap:.4rem}
.btn:hover{border-color:var(--accent);background:rgba(108,99,255,.08);transform:translateY(-1px)}
.btn:active{transform:translateY(0)}
.btn-primary{grid-column:1/-1;background:var(--gradient);border:none;color:#fff;font-weight:600;padding:.75rem;font-size:.85rem}
.btn-primary:hover{opacity:.9;transform:translateY(-1px);box-shadow:0 4px 20px var(--accent-glow)}
.btn:disabled{opacity:.5;cursor:not-allowed;transform:none!important}
.btn svg{width:15px;height:15px;stroke:currentColor;stroke-width:2;fill:none}

/* Results */
.results-card{min-height:400px;display:flex;flex-direction:column}
.results-content{flex:1;overflow:auto;max-height:600px}
.empty-state{display:flex;flex-direction:column;align-items:center;justify-content:center;height:300px;color:var(--text-muted);gap:.75rem}
.empty-state svg{width:48px;height:48px;stroke:var(--border);stroke-width:1.5;fill:none;opacity:.5}
.empty-state p{font-size:.85rem}

/* Loading */
.spinner-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;height:200px;gap:1rem}
.spinner{width:36px;height:36px;border:3px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.spinner-text{font-size:.8rem;color:var(--text-secondary)}

/* Sentiment */
.sentiment-result{display:flex;flex-direction:column;gap:1rem}
.sentiment-badge{display:inline-flex;align-items:center;gap:.5rem;padding:.5rem 1rem;border-radius:20px;font-weight:600;font-size:.95rem}
.sentiment-positive{background:rgba(34,197,94,.12);color:var(--positive);border:1px solid rgba(34,197,94,.25)}
.sentiment-negative{background:rgba(239,68,68,.12);color:var(--negative);border:1px solid rgba(239,68,68,.25)}
.sentiment-neutral{background:rgba(107,114,128,.12);color:var(--neutral);border:1px solid rgba(107,114,128,.25)}
.sentiment-mixed{background:rgba(245,158,11,.12);color:var(--mixed);border:1px solid rgba(245,158,11,.25)}
.confidence-bars{display:flex;flex-direction:column;gap:.5rem;margin-top:.5rem}
.conf-row{display:flex;align-items:center;gap:.75rem}
.conf-label{font-size:.75rem;font-weight:500;width:60px;color:var(--text-secondary)}
.conf-track{flex:1;height:6px;background:var(--bg-input);border-radius:3px;overflow:hidden}
.conf-fill{height:100%;border-radius:3px;transition:width .6s ease}
.conf-pct{font-size:.7rem;color:var(--text-muted);width:40px;text-align:right}

/* Entities / chips */
.chips{display:flex;flex-wrap:wrap;gap:.5rem}
.chip{padding:.35rem .75rem;border-radius:16px;font-size:.78rem;font-weight:500;border:1px solid;display:flex;align-items:center;gap:.35rem}
.chip-cat{font-size:.6rem;text-transform:uppercase;font-weight:600;opacity:.7;letter-spacing:.04em}
.chip-person{background:rgba(99,102,241,.12);color:#818cf8;border-color:rgba(99,102,241,.25)}
.chip-org{background:rgba(59,130,246,.12);color:#60a5fa;border-color:rgba(59,130,246,.25)}
.chip-location{background:rgba(16,185,129,.12);color:#34d399;border-color:rgba(16,185,129,.25)}
.chip-datetime{background:rgba(245,158,11,.12);color:#fbbf24;border-color:rgba(245,158,11,.25)}
.chip-quantity{background:rgba(236,72,153,.12);color:#f472b6;border-color:rgba(236,72,153,.25)}
.chip-default{background:rgba(148,163,184,.12);color:#94a3b8;border-color:rgba(148,163,184,.25)}

/* PII */
.pii-result{line-height:1.8}
.pii-redacted{background:rgba(239,68,68,.15);color:var(--negative);padding:.15rem .4rem;border-radius:4px;font-weight:500;border:1px solid rgba(239,68,68,.2);font-size:.85rem}
.pii-category{font-size:.6rem;text-transform:uppercase;opacity:.7;margin-left:.2rem}

/* Key phrases */
.phrase-list{display:flex;flex-wrap:wrap;gap:.5rem}
.phrase{padding:.4rem .8rem;border-radius:16px;font-size:.8rem;background:rgba(108,99,255,.1);color:var(--accent);border:1px solid rgba(108,99,255,.2);font-weight:500}

/* Language */
.lang-result{display:flex;align-items:center;gap:1rem;padding:1rem;background:var(--bg-input);border-radius:var(--radius-sm);border:1px solid var(--border)}
.lang-name{font-size:1.1rem;font-weight:600}
.lang-iso{font-size:.8rem;color:var(--text-muted);font-family:monospace}
.lang-conf{font-size:.8rem;color:var(--accent)}

/* Full analysis */
.analysis-section{margin-bottom:1.25rem}
.analysis-section-title{font-size:.75rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--accent);margin-bottom:.6rem;padding-bottom:.4rem;border-bottom:1px solid var(--border)}

/* JSON view */
.json-view{background:var(--bg-input);border:1px solid var(--border);border-radius:var(--radius-sm);padding:1rem;font-family:'SF Mono','Fira Code',monospace;font-size:.75rem;line-height:1.6;overflow-x:auto;white-space:pre-wrap;color:var(--text-secondary);max-height:300px}
.json-toggle{font-size:.7rem;color:var(--text-muted);cursor:pointer;text-align:right;margin-top:.4rem}
.json-toggle:hover{color:var(--accent)}

/* Error */
.error-msg{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.2);border-radius:var(--radius-sm);padding:1rem;color:var(--negative);font-size:.85rem}
</style>
</head>
<body>
<div class="bg-glow bg-glow-1"></div>
<div class="bg-glow bg-glow-2"></div>
<div class="container">
  <header>
    <div class="logo">
      <div class="logo-icon">NLP</div>
      <div>
        <h1>Azure NLP Data Pipeline</h1>
        <p class="subtitle">Production Text Analytics &amp; Intelligence Platform</p>
      </div>
    </div>
    <div class="status-bar">
      <span class="status-item"><span class="status-dot"></span> Pipeline Active</span>
      <span class="status-item"><span class="status-dot"></span> Azure AI Connected</span>
      <span class="status-item" id="latency-display"><span class="status-dot"></span> Ready</span>
    </div>
  </header>

  <div class="main-grid">
    <!-- Input Panel -->
    <div class="card">
      <div class="card-title">
        <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
        Input Text
      </div>
      <textarea id="inputText" placeholder="Paste or type your text here for NLP analysis...&#10;&#10;Example: Microsoft announced record quarterly earnings today. CEO Satya Nadella expressed optimism about AI growth. The company reported $56.5 billion in revenue, exceeding analyst expectations by 3%. Shares rose 4% in after-hours trading."></textarea>
      <div class="char-count"><span id="charCount">0</span> characters</div>
      <div class="btn-grid">
        <button class="btn" onclick="analyze('sentiment')">
          <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>
          Sentiment
        </button>
        <button class="btn" onclick="analyze('entities')">
          <svg viewBox="0 0 24 24"><path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
          Entities
        </button>
        <button class="btn" onclick="analyze('key-phrases')">
          <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/></svg>
          Key Phrases
        </button>
        <button class="btn" onclick="analyze('pii')">
          <svg viewBox="0 0 24 24"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0110 0v4"/></svg>
          PII Redaction
        </button>
        <button class="btn" onclick="analyze('detect-language')">
          <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 014 10 15.3 15.3 0 01-4 10 15.3 15.3 0 01-4-10 15.3 15.3 0 014-10z"/></svg>
          Language
        </button>
        <button class="btn btn-primary" onclick="analyze('analyze')">
          <svg viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          Full Analysis
        </button>
      </div>
    </div>

    <!-- Results Panel -->
    <div class="card results-card">
      <div class="card-title">
        <svg viewBox="0 0 24 24"><path d="M21.21 15.89A10 10 0 118 2.83"/><polyline points="22 2 22 12 12 12"/></svg>
        Results
      </div>
      <div class="results-content" id="results">
        <div class="empty-state">
          <svg viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          <p>Enter text and select an analysis type to begin</p>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const input = document.getElementById('inputText');
const results = document.getElementById('results');
const charCount = document.getElementById('charCount');
const latency = document.getElementById('latency-display');

input.addEventListener('input', () => { charCount.textContent = input.value.length; });

function showLoading(type) {
  const labels = {'sentiment':'Analyzing Sentiment','entities':'Extracting Entities','key-phrases':'Extracting Key Phrases','pii':'Scanning for PII','detect-language':'Detecting Language','analyze':'Running Full Analysis'};
  results.innerHTML = `<div class="spinner-wrap"><div class="spinner"></div><p class="spinner-text">${labels[type] || 'Processing'}...</p></div>`;
}

async function analyze(type) {
  const text = input.value.trim();
  if (!text) { results.innerHTML = '<div class="error-msg">Please enter some text to analyze.</div>'; return; }
  document.querySelectorAll('.btn').forEach(b => b.disabled = true);
  showLoading(type);
  const start = performance.now();
  try {
    const endpoint = type === 'analyze' ? '/api/v1/azure-nlp/analyze' : `/api/v1/azure-nlp/${type}`;
    const res = await fetch(endpoint, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({documents:[text]})});
    const ms = Math.round(performance.now() - start);
    latency.innerHTML = `<span class="status-dot"></span> ${ms}ms`;
    if (!res.ok) { const e = await res.text(); throw new Error(e); }
    const data = await res.json();
    renderResults(type, data);
  } catch (err) {
    results.innerHTML = `<div class="error-msg"><strong>Error:</strong> ${err.message}</div>`;
  } finally {
    document.querySelectorAll('.btn').forEach(b => b.disabled = false);
  }
}

function renderResults(type, data) {
  const renderers = {sentiment:renderSentiment,entities:renderEntities,'key-phrases':renderKeyPhrases,pii:renderPII,'detect-language':renderLanguage,analyze:renderFullAnalysis};
  const renderer = renderers[type];
  if (renderer) { renderer(data); } else { results.innerHTML = `<pre class="json-view">${JSON.stringify(data,null,2)}</pre>`; }
}

function renderSentiment(data) {
  let docs = data.results || data.documents || data;
  if (!Array.isArray(docs)) docs = [docs];
  const doc = docs[0] || {};
  const sent = (doc.sentiment || 'neutral').toLowerCase();
  const scores = doc.confidence_scores || doc.confidenceScores || {};
  const cls = `sentiment-${sent}`;
  const icon = sent==='positive'?'\\u2191':sent==='negative'?'\\u2193':'\\u2194';
  let html = `<div class="sentiment-result">
    <div><span class="sentiment-badge ${cls}">${icon} ${sent.charAt(0).toUpperCase()+sent.slice(1)}</span></div>
    <div class="confidence-bars">`;
  const colors = {positive:'var(--positive)',negative:'var(--negative)',neutral:'var(--neutral)',mixed:'var(--mixed)'};
  for (const [k,v] of Object.entries(scores)) {
    const pct = (v*100).toFixed(1);
    html += `<div class="conf-row"><span class="conf-label">${k}</span><div class="conf-track"><div class="conf-fill" style="width:${pct}%;background:${colors[k]||'var(--accent)'}"></div></div><span class="conf-pct">${pct}%</span></div>`;
  }
  html += `</div></div>`;
  html += jsonToggle(data);
  results.innerHTML = html;
}

function renderEntities(data) {
  let docs = data.results || data.documents || data;
  if (!Array.isArray(docs)) docs = [docs];
  const doc = docs[0] || {};
  const ents = doc.entities || [];
  if (!ents.length) { results.innerHTML = '<p style="color:var(--text-muted);font-size:.85rem;">No entities found.</p>'; return; }
  const catClass = c => {
    c = (c||'').toLowerCase();
    if (c.includes('person')) return 'chip-person';
    if (c.includes('org')) return 'chip-org';
    if (c.includes('location')||c.includes('geo')) return 'chip-location';
    if (c.includes('date')||c.includes('time')) return 'chip-datetime';
    if (c.includes('quantity')||c.includes('number')) return 'chip-quantity';
    return 'chip-default';
  };
  let html = '<div class="chips">';
  for (const e of ents) {
    html += `<span class="chip ${catClass(e.category)}"><span class="chip-cat">${e.category||'entity'}</span> ${e.text}</span>`;
  }
  html += '</div>';
  html += jsonToggle(data);
  results.innerHTML = html;
}

function renderKeyPhrases(data) {
  let docs = data.results || data.documents || data;
  if (!Array.isArray(docs)) docs = [docs];
  const doc = docs[0] || {};
  const phrases = doc.key_phrases || doc.keyPhrases || [];
  if (!phrases.length) { results.innerHTML = '<p style="color:var(--text-muted);font-size:.85rem;">No key phrases found.</p>'; return; }
  let html = '<div class="phrase-list">';
  for (const p of phrases) { html += `<span class="phrase">${p}</span>`; }
  html += '</div>';
  html += jsonToggle(data);
  results.innerHTML = html;
}

function renderPII(data) {
  let docs = data.results || data.documents || data;
  if (!Array.isArray(docs)) docs = [docs];
  const doc = docs[0] || {};
  const redacted = doc.redacted_text || doc.redactedText || '';
  const entities = doc.entities || [];
  let html = '<div class="pii-result">';
  if (redacted) {
    let display = redacted;
    for (const e of entities) {
      const placeholder = '\\u2588'.repeat(e.text ? e.text.length : 5);
      const cat = e.category || 'PII';
      display = display.replace(placeholder, `<span class="pii-redacted">[${cat}]<span class="pii-category">${placeholder}</span></span>`);
      display = display.replace(/\\*{3,}/g, match => `<span class="pii-redacted">[REDACTED]</span>`);
    }
    html += `<p style="font-size:.9rem;line-height:1.8;margin-bottom:.75rem;"><strong style="color:var(--text-secondary);font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;display:block;margin-bottom:.4rem;">Redacted Text</strong>${display}</p>`;
  }
  if (entities.length) {
    html += '<p style="margin-top:.75rem;"><strong style="color:var(--text-secondary);font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;display:block;margin-bottom:.4rem;">Detected PII</strong></p><div class="chips">';
    for (const e of entities) {
      html += `<span class="chip chip-person"><span class="chip-cat">${e.category||'PII'}</span> ${e.text||'[redacted]'}</span>`;
    }
    html += '</div>';
  }
  html += '</div>';
  html += jsonToggle(data);
  results.innerHTML = html;
}

function renderLanguage(data) {
  let docs = data.results || data.documents || data;
  if (!Array.isArray(docs)) docs = [docs];
  const doc = docs[0] || {};
  const lang = doc.detected_language || doc.detectedLanguage || {};
  const name = lang.name || doc.primary_language || 'Unknown';
  const iso = lang.iso6391_name || lang.iso6391Name || doc.language || '--';
  const conf = lang.confidence_score || lang.confidenceScore || doc.score || 0;
  let html = `<div class="lang-result">
    <div style="font-size:2rem">${getFlagEmoji(iso)}</div>
    <div><div class="lang-name">${name}</div><div class="lang-iso">${iso}</div></div>
    <div style="margin-left:auto"><div class="lang-conf">${(conf*100).toFixed(1)}% confidence</div></div>
  </div>`;
  html += jsonToggle(data);
  results.innerHTML = html;
}

function renderFullAnalysis(data) {
  let html = '';
  if (data.sentiment) { html += `<div class="analysis-section"><div class="analysis-section-title">Sentiment</div><div id="s_sent"></div></div>`; }
  if (data.entities) { html += `<div class="analysis-section"><div class="analysis-section-title">Entities</div><div id="s_ent"></div></div>`; }
  if (data.key_phrases || data.keyPhrases) { html += `<div class="analysis-section"><div class="analysis-section-title">Key Phrases</div><div id="s_kp"></div></div>`; }
  if (data.pii) { html += `<div class="analysis-section"><div class="analysis-section-title">PII Detection</div><div id="s_pii"></div></div>`; }
  if (data.language_detection || data.languageDetection) { html += `<div class="analysis-section"><div class="analysis-section-title">Language</div><div id="s_lang"></div></div>`; }
  html += jsonToggle(data);
  results.innerHTML = html;
  // Render sub-sections
  const r = results;
  if (data.sentiment && r.querySelector('#s_sent')) {
    const tmp = document.createElement('div');
    const old = results; results = tmp;
    renderSentiment(data.sentiment); r.querySelector('#s_sent').innerHTML = tmp.innerHTML.replace(/<div class="json-toggle".*?<\\/div>/g,'');
    results = old;
  }
  if (data.entities && r.querySelector('#s_ent')) {
    const tmp = document.createElement('div');
    const old = results; results = tmp;
    renderEntities(data.entities); r.querySelector('#s_ent').innerHTML = tmp.innerHTML.replace(/<div class="json-toggle".*?<\\/div>/g,'');
    results = old;
  }
  if ((data.key_phrases||data.keyPhrases) && r.querySelector('#s_kp')) {
    const tmp = document.createElement('div');
    const old = results; results = tmp;
    renderKeyPhrases(data.key_phrases||data.keyPhrases); r.querySelector('#s_kp').innerHTML = tmp.innerHTML.replace(/<div class="json-toggle".*?<\\/div>/g,'');
    results = old;
  }
  if (data.pii && r.querySelector('#s_pii')) {
    const tmp = document.createElement('div');
    const old = results; results = tmp;
    renderPII(data.pii); r.querySelector('#s_pii').innerHTML = tmp.innerHTML.replace(/<div class="json-toggle".*?<\\/div>/g,'');
    results = old;
  }
  if ((data.language_detection||data.languageDetection) && r.querySelector('#s_lang')) {
    const tmp = document.createElement('div');
    const old = results; results = tmp;
    renderLanguage(data.language_detection||data.languageDetection); r.querySelector('#s_lang').innerHTML = tmp.innerHTML.replace(/<div class="json-toggle".*?<\\/div>/g,'');
    results = old;
  }
}

function getFlagEmoji(iso) {
  const flags = {en:'\\ud83c\\uddfa\\ud83c\\uddf8',es:'\\ud83c\\uddea\\ud83c\\uddf8',fr:'\\ud83c\\uddeb\\ud83c\\uddf7',de:'\\ud83c\\udde9\\ud83c\\uddea',it:'\\ud83c\\uddee\\ud83c\\uddf9',pt:'\\ud83c\\udde7\\ud83c\\uddf7',ja:'\\ud83c\\uddef\\ud83c\\uddf5',ko:'\\ud83c\\uddf0\\ud83c\\uddf7',zh:'\\ud83c\\udde8\\ud83c\\uddf3',ar:'\\ud83c\\uddf8\\ud83c\\udde6',hi:'\\ud83c\\uddee\\ud83c\\uddf3',ru:'\\ud83c\\uddf7\\ud83c\\uddfa'};
  return flags[iso] || '\\ud83c\\udf10';
}

function jsonToggle(data) {
  const id = 'json_' + Math.random().toString(36).slice(2,8);
  return `<div class="json-toggle" onclick="let el=document.getElementById('${id}');el.style.display=el.style.display==='none'?'block':'none';">Show/Hide Raw JSON</div><pre class="json-view" id="${id}" style="display:none">${JSON.stringify(data,null,2)}</pre>`;
}
</script>
</body>
</html>"""


app.include_router(datasets.router, prefix="/api/v1/datasets", tags=["datasets"])
app.include_router(evaluations.router, prefix="/api/v1/evaluations", tags=["evaluations"])
app.include_router(pipelines.router, prefix="/api/v1/pipelines", tags=["pipelines"])
app.include_router(azure_nlp_router, prefix="/api/v1", tags=["azure-nlp"])
