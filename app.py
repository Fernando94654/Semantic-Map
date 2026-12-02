"""Interfaz gráfica del Semantic-Map: escribe una orden y mira cada paso.

    pip install gradio plotly
    python app.py            # abre http://localhost:7860
    python app.py --share    # además da un link público (72 h) para compartir

Necesita lo mismo que eval.run: Ollama corriendo con qwen3:8b (y qwen2.5vl:7b)
y CLIP. No cambia nada del pipeline: solo llama a SemanticGraph y muestra
lo que regresa cada paso.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from typing import Any, Iterable

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import requests

from adapters.clip_encoder import ClipEncoder
from adapters.files import load_snapshot
from adapters.llm import OllamaLLM
from core.config import SemanticMapConfig
from core.graph import PARSE_PROMPT, PARSE_SCHEMA, SemanticGraph
from main import MOCK_SNAPSHOT

OLLAMA = "http://localhost:11434"
PARSER, VERIFIER = "qwen3:8b", "qwen2.5vl:7b"

EJEMPLOS = [
    "tráeme la taza de la mesa del comedor",
    "bring me the red drink in the kitchen",
    "lo que está al lado de la cama",
    "tráeme una lata que no sea roja",
    "something to light up the room",
]


# --------------------------------------------------------------------------
# Cargar el grafo una sola vez, igual que eval/run.py
# --------------------------------------------------------------------------

def cargar_grafo(parser: str, verifier: str) -> SemanticGraph:
    config = SemanticMapConfig()
    snapshot = load_snapshot(MOCK_SNAPSHOT, config)
    return SemanticGraph.from_snapshot(
        snapshot,
        config=config,
        encoder=ClipEncoder(),
        llm=OllamaLLM(parser),
        vlm=OllamaLLM(verifier),
    )


# --------------------------------------------------------------------------
# Utilidades para mostrar cualquier resultado (dataclass, lista, dict...)
# --------------------------------------------------------------------------

def a_json(x: Any) -> Any:
    """Convierte lo que regrese el pipeline en algo que se pueda mostrar como JSON."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: a_json(getattr(x, f.name)) for f in dataclasses.fields(x)
                if f.name != "embedding"}
    if isinstance(x, dict):
        return {str(k): a_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [a_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return f"<vector {x.shape}>"
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if hasattr(x, "value") and type(x).__module__ != "builtins":  # Enum
        return x.value
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def ids_en(x: Any, objetos: dict) -> list[str]:
    """Todos los ids de objeto que aparecen dentro de un resultado, en orden."""
    vistos: list[str] = []

    def visitar(v: Any) -> None:
        if isinstance(v, str):
            if v in objetos and v not in vistos:
                vistos.append(v)
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            for f in dataclasses.fields(v):
                if f.name != "embedding":
                    visitar(getattr(v, f.name))
        elif isinstance(v, dict):
            for k, w in v.items():
                visitar(k)
                visitar(w)
        elif isinstance(v, (list, tuple, set)):
            for w in v:
                visitar(w)
        elif hasattr(v, "id"):
            visitar(getattr(v, "id"))

    visitar(x)
    return vistos


def etiqueta(obj: Any) -> str:
    for campo in ("label", "name", "category", "cls", "class_name"):
        valor = getattr(obj, campo, None)
        if isinstance(valor, str) and valor:
            return valor
    return getattr(obj, "id", "?")


# --------------------------------------------------------------------------
# Paso 0: cómo piensa Qwen3 (modo thinking de Ollama)
# --------------------------------------------------------------------------

def pensar(grafo: SemanticGraph, modelo: str, texto: str) -> tuple[str, str, float]:
    """Le hace al LLM la misma pregunta que el parser, pero con think=True.

    Regresa (razonamiento, respuesta, segundos). Es solo para mirar: el JSON
    que usa el pipeline sale de grafo.parse, igual que en el benchmark.
    """
    prompt = PARSE_PROMPT.format(rooms=", ".join(grafo.rooms), text=texto)
    cuerpo = {
        "model": modelo,
        "messages": [{"role": "user", "content": prompt}],
        "think": True,
        "stream": False,
        "format": PARSE_SCHEMA,
    }
    inicio = time.perf_counter()
    try:
        r = requests.post(f"{OLLAMA}/api/chat", json=cuerpo, timeout=300)
        if r.status_code != 200:  # algunas versiones no aceptan think + format juntos
            cuerpo.pop("format")
            r = requests.post(f"{OLLAMA}/api/chat", json=cuerpo, timeout=300)
        r.raise_for_status()
        mensaje = r.json()["message"]
        return (mensaje.get("thinking") or "(el modelo no regresó razonamiento)",
                mensaje.get("content", ""), time.perf_counter() - inicio)
    except Exception as e:  # noqa: BLE001
        return f"No se pudo pedir el razonamiento: {e}", "", time.perf_counter() - inicio


# --------------------------------------------------------------------------
# El mapa: cuartos, muebles y objetos
# --------------------------------------------------------------------------

def poligono(cosa: Any) -> list | None:
    p = getattr(cosa, "polygon", None)
    return list(p) if p else None


def dibujar_mapa(grafo: SemanticGraph, candidatos: Iterable[str] = (),
                 elegido: str | None = None) -> go.Figure:
    fig = go.Figure()
    candidatos = set(candidatos)

    for nombre, cuarto in grafo.rooms.items():
        p = poligono(cuarto)
        if not p:
            continue
        xs, ys = zip(*p)
        fig.add_trace(go.Scatter(
            x=list(xs) + [xs[0]], y=list(ys) + [ys[0]], fill="toself", mode="lines",
            line=dict(color="#8a8f98", width=1.5), fillcolor="rgba(138,143,152,0.08)",
            name=nombre, hoverinfo="name", showlegend=False))
        fig.add_annotation(x=float(np.mean(xs)), y=float(np.max(ys)), text=f"<b>{nombre}</b>",
                           showarrow=False, yshift=-12, font=dict(size=13))

        # Muebles / superficies, si el cuarto los trae con polígono
        superficies = getattr(cuarto, "surfaces", None) or {}
        if isinstance(superficies, dict):
            superficies = superficies.values()
        for s in superficies:
            ps = poligono(s)
            if not ps:
                continue
            sx, sy = zip(*ps)
            fig.add_trace(go.Scatter(
                x=list(sx) + [sx[0]], y=list(sy) + [sy[0]], mode="lines",
                line=dict(color="#b08a5a", width=1, dash="dot"),
                name=getattr(s, "name", "mueble"), hoverinfo="name", showlegend=False))

    grupos = {"otros": [], "candidatos": [], "elegido": []}
    for oid, obj in grafo.objects.items():
        clave = "elegido" if oid == elegido else "candidatos" if oid in candidatos else "otros"
        grupos[clave].append((oid, obj))

    estilos = {
        "otros": dict(color="#c4c7cc", size=8, symbol="circle"),
        "candidatos": dict(color="#e8912d", size=12, symbol="circle"),
        "elegido": dict(color="#1f9d55", size=20, symbol="star"),
    }
    nombres = {"otros": "descartados / sin filtrar", "candidatos": "candidatos",
               "elegido": "elegido"}
    for clave, lista in grupos.items():
        if not lista:
            continue
        fig.add_trace(go.Scatter(
            x=[o.position.x for _, o in lista], y=[o.position.y for _, o in lista],
            mode="markers+text", marker=estilos[clave], name=nombres[clave],
            text=[etiqueta(o) for _, o in lista], textposition="top center",
            textfont=dict(size=9 if clave == "otros" else 11),
            hovertext=[f"{oid}<br>{etiqueta(o)}<br>{getattr(o, 'area', '')} · "
                       f"{getattr(o, 'sublocation', '')}" for oid, o in lista],
            hoverinfo="text"))

    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.05),
                      plot_bgcolor="white", xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x"))
    return fig


# --------------------------------------------------------------------------
# Una orden, paso por paso
# --------------------------------------------------------------------------

def crear_app(grafo: SemanticGraph, modelo: str) -> gr.Blocks:

    def correr(texto: str, ver_pensamiento: bool):
        texto = (texto or "").strip()
        if not texto:
            return "Escribe una orden.", "", {}, {}, dibujar_mapa(grafo), ""
        tiempos: dict[str, float] = {}

        razonamiento = ""
        if ver_pensamiento:
            razonamiento, _, tiempos["pensar (solo para ver)"] = pensar(grafo, modelo, texto)

        # Paso 1: el LLM traduce la orden a JSON (sin caché, para ver la latencia real)
        grafo.parse_cache.clear()
        t = time.perf_counter()
        parsed = grafo.parse(texto)
        tiempos["1. parser (LLM)"] = time.perf_counter() - t

        # Paso 2: geometría + conjunto de candidatos
        t = time.perf_counter()
        try:
            candidatos = grafo.candidates(parsed)
        except Exception as e:  # noqa: BLE001
            candidatos = f"(no se pudo calcular: {e})"
        tiempos["2. geometría + candidatos"] = time.perf_counter() - t
        ids_candidatos = ids_en(candidatos, grafo.objects)

        # Pasos 3 y 4: CLIP elige y, si hay duda, el VLM desempata
        t = time.perf_counter()
        try:
            respuesta = grafo.answer(texto)
        except Exception as e:  # noqa: BLE001  p. ej. si falta calibrar
            respuesta = {"aviso": f"answer() falló ({e}); uso resolve()",
                         "ranking": grafo.resolve(texto)}
        tiempos["3-4. CLIP / VLM"] = time.perf_counter() - t

        ids_respuesta = ids_en(respuesta, grafo.objects)
        elegido = ids_respuesta[0] if ids_respuesta else None

        if elegido:
            o = grafo.objects[elegido]
            resumen = (f"### ✅ {etiqueta(o)}  \n`{elegido}` · cuarto **{getattr(o, 'area', '?')}**"
                       f" · **{getattr(o, 'sublocation', '?')}**")
        else:
            resumen = "### 🤔 No encontró un objeto (o el robot preguntaría)"

        tabla = "| Paso | Tiempo |\n|---|---|\n" + "\n".join(
            f"| {k} | {v:.2f} s |" for k, v in tiempos.items())

        return (resumen, razonamiento, a_json(parsed),
                {"candidatos": [f"{i} ({etiqueta(grafo.objects[i])})" for i in ids_candidatos],
                 "respuesta_completa": a_json(respuesta)},
                dibujar_mapa(grafo, ids_candidatos, elegido), tabla)

    with gr.Blocks(title="Semantic-Map") as app:
        gr.Markdown("# 🤖 Semantic-Map\nEscribe una orden y mira cómo la resuelve el robot.")
        with gr.Row():
            texto = gr.Textbox(label="Orden", placeholder="tráeme la taza roja de la cocina",
                               scale=4)
            ver = gr.Checkbox(label="Mostrar cómo piensa (más lento)", value=True, scale=1)
            boton = gr.Button("Pedir", variant="primary", scale=1)
        gr.Examples(EJEMPLOS, inputs=texto)

        resultado = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=3):
                mapa = gr.Plot(value=dibujar_mapa(grafo), label="Mapa de la casa")
            with gr.Column(scale=2):
                pensamiento = gr.Textbox(label="🧠 Cómo pensó Qwen3", lines=12)
                parseado = gr.JSON(label="1. JSON del parser")
                busqueda = gr.JSON(label="2-4. Candidatos y respuesta")
                tiempos = gr.Markdown()

        salidas = [resultado, pensamiento, parseado, busqueda, mapa, tiempos]
        boton.click(correr, [texto, ver], salidas)
        texto.submit(correr, [texto, ver], salidas)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default=PARSER)
    ap.add_argument("--verifier", default=VERIFIER)
    ap.add_argument("--share", action="store_true", help="link público de Gradio")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    print("Cargando el mapa y CLIP...")
    grafo = cargar_grafo(args.parser, args.verifier)
    print(f"{len(grafo.rooms)} cuartos, {len(grafo.objects)} objetos")
    crear_app(grafo, args.parser).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()