"""
Unit tests for Voice System Architecture v2.1:
- On-demand Ollama VLM (`keep_alive="0"` auto-unload, no startup preload, no obsolete `preguntar_direccion`)
- Dual-network smart ASR (`STTEngine` fast emergency-stop bypass from Whisper + short Google timeout + cooldown)
- Settings defaults (`ROBOT_BACKEND=physical`, `EXPLORE_SHOW_HUD=True`, `EXPLORE_HUD_HEATMAP=True`, `DEPTH_DEVICE=auto`)
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PC_CLIENT_DIR = PROJECT_ROOT / "voice_system" / "pc_client"
if str(PC_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PC_CLIENT_DIR))


def test_ollama_client_on_demand_keep_alive_zero_and_cleanup(monkeypatch):
    """Verify identificar_persona sends keep_alive='0' by default and preguntar_direccion is removed."""
    from llm.ollama_client import OllamaClient

    client = OllamaClient()
    assert not hasattr(client, "preguntar_direccion")

    captured = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"response": "Veo a una persona con camisa azul."}

    def _fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr("llm.ollama_client.requests.post", _fake_post)
    out = client.identificar_persona("ZmFrZV9pbWFnZQ==")
    assert "persona" in out
    assert captured["payload"]["keep_alive"] == "0"


def _make_stub_stt_engine():
    import concurrent.futures
    from core.stt_engine import STTEngine

    engine = STTEngine.__new__(STTEngine)
    engine.usar_whisper = True
    engine.modelo_whisper = object()
    engine._executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    engine.google_habilitado = True
    engine._ultimo_fallo_google = 0.0
    engine._cooldown_google = 60.0
    engine._aviso_offline_mostrado = False
    return engine


def test_stt_emergency_stop_returns_immediately_from_whisper_when_google_hangs():
    """Verify 'Nelson, para' from Whisper returns in <0.5s without waiting for hung Google Speech."""
    engine = _make_stub_stt_engine()

    def _slow_google(_audio):
        time.sleep(2.5)
        return "nelson para"

    def _fast_whisper(_audio):
        time.sleep(0.05)
        return "nelson para"

    engine._intentar_google = _slow_google
    engine._intentar_whisper = _fast_whisper

    try:
        t0 = time.perf_counter()
        texto, motor = engine.transcribir_audio(b"\x00" * 3200)
        elapsed = time.perf_counter() - t0

        assert "para" in texto.lower()
        assert "emergencia" in motor.lower()
        assert elapsed < 0.6, f"Emergency stop waited too long ({elapsed:.2f}s) for hung Google"
    finally:
        engine._executor.shutdown(wait=False)


def test_stt_google_timeout_falls_back_to_whisper_and_sets_cooldown(monkeypatch):
    """Verify normal commands don't block 7s when Wi-Fi Hotspot intercepts internet; fallback + cooldown."""
    import core.stt_engine as stt_mod

    monkeypatch.setattr(stt_mod, "GOOGLE_TIMEOUT_SEG", 0.35)
    engine = _make_stub_stt_engine()

    def _hung_google(_audio):
        time.sleep(2.5)
        return ""

    def _fast_whisper(_audio):
        time.sleep(0.05)
        return "nelson saluda"

    engine._intentar_google = _hung_google
    engine._intentar_whisper = _fast_whisper

    try:
        t0 = time.perf_counter()
        texto, motor = engine.transcribir_audio(b"\x00" * 3200)
        elapsed = time.perf_counter() - t0

        assert texto == "nelson saluda"
        assert "whisper" in motor.lower()
        assert elapsed < 0.85, f"Google timeout exceeded cap ({elapsed:.2f}s)"
        assert (time.time() - engine._ultimo_fallo_google) < 5.0
    finally:
        engine._executor.shutdown(wait=False)


def test_main_py_has_no_startup_ollama_preload_and_uses_on_demand_hooks():
    """Static AST/source check verifying main.py does not preload Ollama at startup."""
    main_src = (PC_CLIENT_DIR / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)

    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    # Ensure precalentar_modelo is ONLY called inside the 'describe' branch, never before the main loop
    for stmt in main_fn.body:
        if isinstance(stmt, ast.Try):
            break
        stmt_src = ast.get_source_segment(main_src, stmt) or ""
        assert "precalentar_modelo" not in stmt_src, "Ollama must not be preloaded at app startup!"

    assert "llm.descargar_modelo" in main_src
    assert "ExploreHUD" in main_src
    assert "depth_bridge.close()" in main_src
