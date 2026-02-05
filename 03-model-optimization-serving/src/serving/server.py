"""FastAPI server with OpenAI-compatible API endpoints."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

from src.config.logging_config import setup_logging
from src.config.settings import Settings, get_settings
from src.monitoring.metrics import (
    REQUESTS_IN_PROGRESS,
    REQUESTS_TOTAL,
    REQUEST_LATENCY,
    TOKENS_GENERATED,
    record_request,
)
from src.serving.batcher import BatchRequest, DynamicBatcher
from src.serving.engine import InferenceEngine, create_engine
from src.serving.request_models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    ModelListResponse,
    Role,
    Usage,
)
from src.serving.streaming import SSEStreamHandler
from src.serving.tokenizer_service import TokenizerService

logger = logging.getLogger(__name__)

_engine: InferenceEngine | None = None
_batcher: DynamicBatcher | None = None
_stream_handler: SSEStreamHandler | None = None
_tokenizer_service: TokenizerService | None = None
_settings: Settings | None = None
_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: load model on startup, cleanup on shutdown."""
    global _engine, _batcher, _stream_handler, _tokenizer_service, _settings, _start_time

    _settings = get_settings()
    setup_logging(
        level=_settings.monitoring.log_level,
        log_format=_settings.monitoring.log_format,
    )

    logger.info("Starting model serving pipeline")
    _start_time = time.time()

    _engine = create_engine(
        backend=_settings.serving.backend.value,
        model_name_or_path=_settings.model.model_name_or_path,
        torch_dtype=_settings.model.torch_dtype,
        device_map=_settings.model.device_map,
        max_model_len=_settings.model.max_model_len,
        trust_remote_code=_settings.model.trust_remote_code,
    )

    _batcher = DynamicBatcher(
        engine=_engine,
        max_batch_size=_settings.serving.max_batch_size,
        batch_timeout_ms=_settings.serving.batch_timeout_ms,
    )
    await _batcher.start()

    _stream_handler = SSEStreamHandler(
        engine=_engine,
        model_name=_settings.model.model_name_or_path,
        chunk_size=_settings.serving.stream_chunk_size,
    )

    _tokenizer_service = TokenizerService(_settings.model.model_name_or_path)

    logger.info("Model serving pipeline ready")
    yield

    logger.info("Shutting down model serving pipeline")
    if _batcher is not None:
        await _batcher.stop()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Model Optimization & Serving Pipeline",
        description="OpenAI-compatible API for optimized LLM inference",
        version="1.0.0",
        lifespan=lifespan,
    )

    settings = get_settings()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.serving.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(_build_router())
    app.include_router(_build_azure_routes())
    return app


def _build_router():
    """Build the API router with all endpoints."""
    from fastapi import APIRouter

    router = APIRouter()

    @router.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse | StreamingResponse:
        """OpenAI-compatible chat completions endpoint."""
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        start_time = time.time()

        REQUESTS_TOTAL.labels(endpoint="/v1/chat/completions", method="POST", status="200").inc()
        REQUESTS_IN_PROGRESS.labels(endpoint="/v1/chat/completions").inc()

        try:
            if _tokenizer_service is None or _engine is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            messages = [{"role": m.role.value, "content": m.content} for m in request.messages]

            try:
                prompt = _tokenizer_service.apply_chat_template(messages)
            except Exception:
                prompt = _format_messages_fallback(request.messages)

            if request.stream:
                assert _stream_handler is not None

                async def generate():
                    async for chunk in _stream_handler.stream_chat_completion(
                        prompt=prompt,
                        request_id=request_id,
                        max_new_tokens=request.max_tokens or 512,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        top_k=request.top_k,
                        stop=_normalize_stop(request.stop),
                    ):
                        yield chunk

                return StreamingResponse(
                    generate(),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Request-ID": request_id,
                    },
                )

            text = await _engine.generate(
                prompt=prompt,
                max_new_tokens=request.max_tokens or 512,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stop=_normalize_stop(request.stop),
            )

            prompt_tokens = _tokenizer_service.count_tokens(prompt)
            completion_tokens = _tokenizer_service.count_tokens(text)
            TOKENS_GENERATED.inc(completion_tokens)

            response = ChatCompletionResponse(
                id=request_id,
                model=request.model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(role=Role.ASSISTANT, content=text),
                        finish_reason="stop",
                    )
                ],
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            )

            elapsed = time.time() - start_time
            REQUEST_LATENCY.labels(endpoint="/v1/chat/completions").observe(elapsed)
            record_request("/v1/chat/completions", "POST", 200, elapsed)

            return response

        except HTTPException:
            raise
        except Exception as e:
            logger.error("Chat completion error: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            REQUESTS_IN_PROGRESS.labels(endpoint="/v1/chat/completions").dec()

    @router.post("/v1/completions", response_model=None)
    async def completions(request: CompletionRequest) -> CompletionResponse | StreamingResponse:
        """OpenAI-compatible text completions endpoint."""
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        start_time = time.time()

        REQUESTS_TOTAL.labels(endpoint="/v1/completions", method="POST", status="200").inc()
        REQUESTS_IN_PROGRESS.labels(endpoint="/v1/completions").inc()

        try:
            if _engine is None or _tokenizer_service is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            prompt = request.prompt if isinstance(request.prompt, str) else request.prompt[0]

            if request.stream:
                assert _stream_handler is not None

                async def generate():
                    async for chunk in _stream_handler.stream_completion(
                        prompt=prompt,
                        request_id=request_id,
                        max_new_tokens=request.max_tokens or 512,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        top_k=request.top_k,
                        stop=_normalize_stop(request.stop),
                    ):
                        yield chunk

                return StreamingResponse(
                    generate(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Request-ID": request_id},
                )

            text = await _engine.generate(
                prompt=prompt,
                max_new_tokens=request.max_tokens or 512,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stop=_normalize_stop(request.stop),
            )

            prompt_tokens = _tokenizer_service.count_tokens(prompt)
            completion_tokens = _tokenizer_service.count_tokens(text)
            TOKENS_GENERATED.inc(completion_tokens)

            elapsed = time.time() - start_time
            REQUEST_LATENCY.labels(endpoint="/v1/completions").observe(elapsed)

            return CompletionResponse(
                id=request_id,
                model=request.model,
                choices=[
                    CompletionChoice(index=0, text=text, finish_reason="stop")
                ],
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error("Completion error: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            REQUESTS_IN_PROGRESS.labels(endpoint="/v1/completions").dec()

    @router.get("/v1/models")
    async def list_models() -> ModelListResponse:
        """List available models."""
        if _settings is None:
            raise HTTPException(status_code=503, detail="Not initialized")

        model_id = _settings.model.model_name_or_path
        return ModelListResponse(
            data=[
                ModelInfo(
                    id=model_id,
                    owned_by="local",
                    root=model_id,
                )
            ]
        )

    @router.get("/health")
    async def health_check() -> HealthResponse:
        """Health check endpoint."""
        model_loaded = _engine is not None
        healthy = model_loaded

        if _engine is not None:
            healthy = await _engine.health_check()

        gpu_available = torch.cuda.is_available()
        gpu_memory_used = None
        gpu_memory_total = None

        if gpu_available:
            gpu_memory_used = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_memory_total = torch.cuda.get_device_properties(0).total_mem / (1024 * 1024)

        return HealthResponse(
            status="healthy" if healthy else "unhealthy",
            model_loaded=model_loaded,
            uptime_seconds=time.time() - _start_time,
            version="1.0.0",
            gpu_available=gpu_available,
            gpu_memory_used_mb=gpu_memory_used,
            gpu_memory_total_mb=gpu_memory_total,
        )

    @router.get("/ready")
    async def readiness() -> dict[str, bool]:
        """Readiness probe for Kubernetes."""
        if _engine is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        ready = await _engine.health_check()
        if not ready:
            raise HTTPException(status_code=503, detail="Model not ready")
        return {"ready": True}

    @router.get("/live")
    async def liveness() -> dict[str, bool]:
        """Liveness probe for Kubernetes."""
        return {"alive": True}

    @router.get("/", response_class=HTMLResponse)
    async def chat_ui() -> HTMLResponse:
        """Serve the Qwen2.5 LLM chat interface."""
        html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qwen2.5 LLM Serving</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg-primary:#0a0a0f;
  --bg-secondary:#12121a;
  --bg-tertiary:#1a1a26;
  --bg-input:#16161f;
  --surface:#1e1e2a;
  --surface-hover:#252535;
  --border:#2a2a3a;
  --border-light:#3a3a4a;
  --text-primary:#e8e8ed;
  --text-secondary:#a0a0b0;
  --text-muted:#666680;
  --accent:#e63946;
  --accent-light:#ff6b6b;
  --accent-glow:rgba(230,57,70,0.15);
  --accent-gradient:linear-gradient(135deg,#e63946,#c2185b);
  --accent-gradient-soft:linear-gradient(135deg,rgba(230,57,70,0.12),rgba(194,24,91,0.08));
  --user-bubble:linear-gradient(135deg,#e63946,#ad1457);
  --bot-bubble:#1a1a28;
  --success:#4caf50;
  --warning:#ff9800;
  --radius:12px;
  --radius-lg:16px;
  --shadow:0 4px 24px rgba(0,0,0,0.4);
}
html,body{height:100%;font-family:'Inter',system-ui,sans-serif;background:var(--bg-primary);color:var(--text-primary)}
body{display:flex;flex-direction:column;overflow:hidden}

/* ── Header ── */
.header{
  background:var(--bg-secondary);
  border-bottom:1px solid var(--border);
  padding:14px 24px;
  display:flex;align-items:center;justify-content:space-between;
  flex-shrink:0;
}
.header-left{display:flex;align-items:center;gap:16px}
.logo{
  width:40px;height:40px;border-radius:10px;
  background:var(--accent-gradient);
  display:flex;align-items:center;justify-content:center;
  font-weight:700;font-size:16px;color:#fff;
  box-shadow:0 0 20px var(--accent-glow);
}
.header-text h1{font-size:18px;font-weight:700;letter-spacing:-0.3px}
.header-text p{font-size:12px;color:var(--text-muted);margin-top:1px}

/* ── Status badge ── */
.status-badge{
  display:flex;align-items:center;gap:10px;
  background:var(--bg-tertiary);border:1px solid var(--border);
  border-radius:var(--radius);padding:8px 14px;font-size:12px;
}
.status-dot{
  width:8px;height:8px;border-radius:50%;
  background:var(--text-muted);
  flex-shrink:0;
}
.status-dot.healthy{background:var(--success);box-shadow:0 0 8px rgba(76,175,80,0.5)}
.status-dot.loading{background:var(--warning);animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.status-info{display:flex;flex-direction:column;gap:1px}
.status-info span:first-child{color:var(--text-primary);font-weight:500}
.status-info span:last-child{color:var(--text-muted);font-size:11px}

/* ── Chat area ── */
.chat-container{
  flex:1;overflow-y:auto;padding:24px;
  display:flex;flex-direction:column;gap:16px;
  scroll-behavior:smooth;
}
.chat-container::-webkit-scrollbar{width:6px}
.chat-container::-webkit-scrollbar-track{background:transparent}
.chat-container::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* ── Welcome ── */
.welcome{
  display:flex;flex-direction:column;align-items:center;
  justify-content:center;flex:1;gap:20px;text-align:center;
  padding:40px 20px;
}
.welcome-icon{
  width:72px;height:72px;border-radius:20px;
  background:var(--accent-gradient);
  display:flex;align-items:center;justify-content:center;
  font-size:32px;box-shadow:0 0 40px var(--accent-glow);
}
.welcome h2{font-size:22px;font-weight:600}
.welcome p{color:var(--text-muted);font-size:14px;max-width:400px;line-height:1.5}

/* ── Sample chips ── */
.sample-prompts{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:4px}
.chip{
  background:var(--surface);border:1px solid var(--border);
  border-radius:20px;padding:8px 16px;font-size:13px;
  color:var(--text-secondary);cursor:pointer;
  transition:all .2s;
}
.chip:hover{border-color:var(--accent);color:var(--accent-light);background:var(--accent-glow)}

/* ── Messages ── */
.message{display:flex;gap:10px;max-width:720px;animation:fadeIn .3s ease}
.message.user{align-self:flex-end;flex-direction:row-reverse}
.message.bot{align-self:flex-start}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

.avatar{
  width:32px;height:32px;border-radius:8px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
  font-size:14px;font-weight:600;
}
.message.user .avatar{background:var(--accent-gradient);color:#fff}
.message.bot .avatar{background:var(--bg-tertiary);border:1px solid var(--border);color:var(--accent-light)}

.bubble{
  padding:12px 16px;border-radius:var(--radius-lg);
  font-size:14px;line-height:1.6;
  word-wrap:break-word;white-space:pre-wrap;
}
.message.user .bubble{
  background:var(--user-bubble);color:#fff;
  border-bottom-right-radius:4px;
}
.message.bot .bubble{
  background:var(--bot-bubble);border:1px solid var(--border);
  color:var(--text-primary);border-bottom-left-radius:4px;
}

/* ── Token usage ── */
.token-usage{
  display:flex;gap:12px;margin-top:6px;padding-left:42px;
  font-size:11px;color:var(--text-muted);
}
.token-usage span{
  background:var(--bg-tertiary);border:1px solid var(--border);
  border-radius:6px;padding:3px 8px;
}

/* ── Thinking indicator ── */
.thinking{display:flex;align-items:center;gap:10px;padding-left:42px}
.thinking-dots{display:flex;gap:4px}
.thinking-dots span{
  width:7px;height:7px;border-radius:50%;
  background:var(--accent);animation:bounce .6s infinite alternate;
}
.thinking-dots span:nth-child(2){animation-delay:.2s}
.thinking-dots span:nth-child(3){animation-delay:.4s}
@keyframes bounce{to{opacity:.3;transform:translateY(-4px)}}
.thinking-text{font-size:13px;color:var(--text-muted);font-style:italic}

/* ── Input area ── */
.input-area{
  flex-shrink:0;padding:16px 24px 20px;
  background:var(--bg-secondary);border-top:1px solid var(--border);
}
.input-wrapper{
  max-width:760px;margin:0 auto;display:flex;gap:10px;align-items:flex-end;
}
.input-wrapper textarea{
  flex:1;resize:none;border:1px solid var(--border);
  background:var(--bg-input);color:var(--text-primary);
  border-radius:var(--radius);padding:12px 16px;
  font-family:inherit;font-size:14px;line-height:1.5;
  min-height:48px;max-height:140px;
  transition:border-color .2s;outline:none;
}
.input-wrapper textarea::placeholder{color:var(--text-muted)}
.input-wrapper textarea:focus{border-color:var(--accent)}

.send-btn{
  width:48px;height:48px;border:none;border-radius:var(--radius);
  background:var(--accent-gradient);color:#fff;
  cursor:pointer;display:flex;align-items:center;justify-content:center;
  transition:transform .15s,box-shadow .15s;flex-shrink:0;
}
.send-btn:hover{transform:scale(1.05);box-shadow:0 0 16px var(--accent-glow)}
.send-btn:disabled{opacity:.4;cursor:not-allowed;transform:none;box-shadow:none}
.send-btn svg{width:20px;height:20px}

.footer-hint{
  text-align:center;font-size:11px;color:var(--text-muted);
  margin-top:8px;max-width:760px;margin-left:auto;margin-right:auto;
}
</style>
</head>
<body>

<!-- Header -->
<div class="header">
  <div class="header-left">
    <div class="logo">Q</div>
    <div class="header-text">
      <h1>Qwen2.5 LLM Serving</h1>
      <p>494M Parameter Model &mdash; OpenAI-Compatible API</p>
    </div>
  </div>
  <div class="status-badge" id="statusBadge">
    <div class="status-dot loading" id="statusDot"></div>
    <div class="status-info">
      <span id="statusText">Checking...</span>
      <span id="uptimeText">--</span>
    </div>
  </div>
</div>

<!-- Chat -->
<div class="chat-container" id="chat">
  <div class="welcome" id="welcome">
    <div class="welcome-icon">Q</div>
    <h2>Qwen2.5 LLM</h2>
    <p>A 494M parameter language model served with an OpenAI-compatible API. Ask anything to get started.</p>
    <div class="sample-prompts">
      <div class="chip" onclick="usePrompt(this)">What is MLOps?</div>
      <div class="chip" onclick="usePrompt(this)">Explain transformers</div>
      <div class="chip" onclick="usePrompt(this)">Write a Python function</div>
    </div>
  </div>
</div>

<!-- Input -->
<div class="input-area">
  <div class="input-wrapper">
    <textarea id="userInput" placeholder="Send a message..." rows="1"
      onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"></textarea>
    <button class="send-btn" id="sendBtn" onclick="sendMessage()">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
           stroke-linecap="round" stroke-linejoin="round">
        <line x1="22" y1="2" x2="11" y2="13"/>
        <polygon points="22 2 15 22 11 13 2 9 22 2"/>
      </svg>
    </button>
  </div>
  <div class="footer-hint">Qwen2.5-0.5B &middot; Optimized inference &middot; Press Enter to send, Shift+Enter for new line</div>
</div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const welcome = document.getElementById('welcome');
let conversationHistory = [];
let busy = false;

/* ── Auto-resize textarea ── */
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 140) + 'px';
});

/* ── Health polling ── */
async function checkHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    const dot = document.getElementById('statusDot');
    const txt = document.getElementById('statusText');
    const up  = document.getElementById('uptimeText');
    if (d.status === 'healthy') {
      dot.className = 'status-dot healthy';
      txt.textContent = d.model_loaded ? 'Qwen/Qwen2.5-0.5B' : 'Model loading...';
    } else {
      dot.className = 'status-dot loading';
      txt.textContent = 'Loading...';
    }
    const secs = Math.floor(d.uptime_seconds || 0);
    const h = Math.floor(secs/3600), m = Math.floor((secs%3600)/60), s = secs%60;
    up.textContent = 'Uptime ' + (h?h+'h ':'') + m + 'm ' + s + 's';
    if (d.gpu_available) up.textContent += ' \\u00b7 GPU';
  } catch {
    document.getElementById('statusDot').className = 'status-dot';
    document.getElementById('statusText').textContent = 'Offline';
    document.getElementById('uptimeText').textContent = 'Cannot reach server';
  }
}
checkHealth();
setInterval(checkHealth, 10000);

/* ── Send message ── */
async function sendMessage() {
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;

  if (welcome) welcome.remove();

  appendMessage('user', text);
  conversationHistory.push({role:'user', content:text});
  input.value = '';
  input.style.height = 'auto';

  const thinkingEl = showThinking();

  try {
    const res = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        model:'Qwen/Qwen2.5-0.5B',
        messages: conversationHistory,
        max_tokens:200,
        temperature:0.7
      })
    });

    if (!res.ok) {
      const err = await res.json().catch(()=>({detail:'Request failed'}));
      throw new Error(err.detail || 'Error ' + res.status);
    }

    const data = await res.json();
    thinkingEl.remove();

    const reply = data.choices[0].message.content;
    conversationHistory.push({role:'assistant', content:reply});
    appendMessage('bot', reply, data.usage);

  } catch (e) {
    thinkingEl.remove();
    appendMessage('bot', 'Error: ' + e.message);
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

/* ── Append a chat bubble ── */
function appendMessage(role, text, usage) {
  const wrap = document.createElement('div');
  wrap.className = 'message ' + role;

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'user' ? 'U' : 'Q';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;

  wrap.appendChild(avatar);
  wrap.appendChild(bubble);
  chat.appendChild(wrap);

  if (usage) {
    const tok = document.createElement('div');
    tok.className = 'token-usage';
    tok.innerHTML =
      '<span>Prompt: ' + usage.prompt_tokens + '</span>' +
      '<span>Completion: ' + usage.completion_tokens + '</span>' +
      '<span>Total: ' + usage.total_tokens + '</span>';
    chat.appendChild(tok);
  }

  chat.scrollTop = chat.scrollHeight;
}

/* ── Thinking dots ── */
function showThinking() {
  const el = document.createElement('div');
  el.className = 'message bot';
  el.innerHTML =
    '<div class="avatar">Q</div>' +
    '<div>' +
      '<div class="thinking">' +
        '<div class="thinking-dots"><span></span><span></span><span></span></div>' +
        '<span class="thinking-text">Qwen is thinking...</span>' +
      '</div>' +
    '</div>';
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

/* ── Sample prompt chips ── */
function usePrompt(chip) {
  input.value = chip.textContent;
  input.focus();
  sendMessage();
}
</script>
</body>
</html>"""
        return HTMLResponse(content=html)

    return router


def _normalize_stop(stop: str | list[str] | None) -> list[str] | None:
    """Normalize stop sequences to a list."""
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    return stop


def _format_messages_fallback(messages: list[ChatMessage]) -> str:
    """Simple fallback message formatter when chat template is unavailable."""
    parts: list[str] = []
    for msg in messages:
        if msg.role == Role.SYSTEM:
            parts.append(f"System: {msg.content}")
        elif msg.role == Role.USER:
            parts.append(f"User: {msg.content}")
        elif msg.role == Role.ASSISTANT:
            parts.append(f"Assistant: {msg.content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def _build_azure_routes():
    """Azure Blob Storage and ML Registry routes."""
    from fastapi import APIRouter
    from pydantic import BaseModel

    azure_router = APIRouter(prefix="/azure", tags=["azure"])
    _blob_store = None
    _ml_sync = None

    def _get_blob():
        nonlocal _blob_store
        if _blob_store is not None:
            return _blob_store
        import os
        url = os.getenv("AZURE_STORAGE_URL")
        key = os.getenv("AZURE_STORAGE_KEY")
        if not url:
            raise HTTPException(status_code=503, detail="Azure Blob Storage not configured")
        from src.azure_integration.blob_storage import AzureBlobModelStore
        _blob_store = AzureBlobModelStore(storage_account_url=url, container_name="model-artifacts", credential=key)
        return _blob_store

    def _get_ml_sync():
        nonlocal _ml_sync
        if _ml_sync is not None:
            return _ml_sync
        import os
        sub = os.getenv("AZURE_ML_SUBSCRIPTION_ID")
        rg = os.getenv("AZURE_ML_RESOURCE_GROUP")
        ws = os.getenv("AZURE_ML_WORKSPACE_NAME")
        if not sub:
            raise HTTPException(status_code=503, detail="Azure ML not configured")
        from src.azure_integration.ml_registry import AzureMLModelSync
        _ml_sync = AzureMLModelSync(subscription_id=sub, resource_group=rg, workspace_name=ws)
        return _ml_sync

    @azure_router.get("/blob/models")
    def list_blob_models():
        return _get_blob().list_models()

    class UploadModelRequest(BaseModel):
        local_dir: str
        model_name: str
        version: str

    @azure_router.post("/blob/upload-model")
    def upload_model(req: UploadModelRequest):
        prefix = _get_blob().upload_model(req.local_dir, req.model_name, req.version)
        return {"prefix": prefix, "status": "uploaded"}

    @azure_router.get("/ml/models")
    def list_ml_models():
        sync = _get_ml_sync()
        return sync.compare_models()

    class RegisterModelRequest(BaseModel):
        name: str
        version: str
        path: str = ""
        description: str = ""
        accuracy: float = 0.0
        optimization: str = "none"

    @azure_router.post("/ml/register")
    def register_model(req: RegisterModelRequest):
        sync = _get_ml_sync()
        result = sync.register_optimized_model(
            name=req.name, version=req.version, path=req.path,
            description=req.description, tags={"accuracy": str(req.accuracy), "optimization": req.optimization},
        )
        return result

    return azure_router


app = create_app()
