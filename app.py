"""Interfaz gráfica del Semantic-Map: escribe una orden y mira cada paso.

    pip install gradio plotly
    python app.py                                        # http://localhost:7860
    python app.py --parser qwen3:4b-thinking-2507-q4_K_M # otro parser
    python app.py --share                                # link público (72 h)

Necesita lo mismo que eval.run: Ollama con el parser y qwen2.5vl:7b, y CLIP.
No cambia nada del pipeline: solo llama a SemanticGraph y muestra cada paso
en cuanto termina.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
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

# Paleta: fondo casi negro, un solo acento (verde agua) y ámbar para candidatos.
C = {
    "bg": "#0d0f12", "panel": "#14171c", "line": "#242931", "line2": "#323844",
    "text": "#e4e6ea", "muted": "#7d8591", "dim": "#4b525d",
    "accent": "#5ec4b0", "amber": "#e0a84f", "red": "#e06c6c",
}


# --------------------------------------------------------------------------
# Cargar el grafo una sola vez, igual que eval/run.py
# --------------------------------------------------------------------------

def cargar_grafo(parser: str, verifier: str) -> SemanticGraph:
    config = SemanticMapConfig()
    snapshot = load_snapshot(MOCK_SNAPSHOT, config)
    return SemanticGraph.from_snapshot(
        snapshot, config=config, encoder=ClipEncoder(),
        llm=OllamaLLM(parser), vlm=OllamaLLM(verifier),
    )


# --------------------------------------------------------------------------
# Utilidades para mostrar cualquier resultado (dataclass, lista, dict...)
# --------------------------------------------------------------------------

def a_json(x: Any) -> Any:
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


def texto_json(x: Any) -> str:
    return json.dumps(a_json(x), ensure_ascii=False, indent=2)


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


def bonito(s: Any) -> str:
    return str(s or "—").replace("_", " ")


# --------------------------------------------------------------------------
# Razonamiento de Qwen3 en vivo (modo thinking de Ollama, con stream)
# --------------------------------------------------------------------------

def pensar_en_vivo(grafo: SemanticGraph, modelo: str, texto: str):
    """Va regresando el razonamiento conforme el modelo lo escribe.

    Es solo para mirar: el JSON que usa el pipeline sale de grafo.parse,
    igual que en el benchmark.
    """
    prompt = PARSE_PROMPT.format(rooms=", ".join(grafo.rooms), text=texto)
    cuerpo = {"model": modelo, "messages": [{"role": "user", "content": prompt}],
              "think": True, "stream": True, "format": PARSE_SCHEMA}
    r = requests.post(f"{OLLAMA}/api/chat", json=cuerpo, stream=True, timeout=600)
    if r.status_code != 200:
        # El modelo no piensa (p. ej. un "instruct") o esta versión no acepta
        # think + format juntos: se intenta sin format y, si no, se avisa.
        cuerpo.pop("format")
        r = requests.post(f"{OLLAMA}/api/chat", json=cuerpo, stream=True, timeout=600)
        if r.status_code != 200:
            yield f"[Este modelo no tiene modo de pensar: {r.text.strip()[:160]}]"
            return
    pensado = ""
    for linea in r.iter_lines():
        if not linea:
            continue
        trozo = json.loads(linea).get("message", {})
        if trozo.get("thinking"):
            pensado += trozo["thinking"]
            yield pensado
        elif trozo.get("content") and pensado:
            break  # ya terminó de pensar; la respuesta la da parse()
    if not pensado:
        yield "[El modelo no regresó razonamiento. Usa una versión que piense, como qwen3:8b.]"


# --------------------------------------------------------------------------
# Piezas de HTML
# --------------------------------------------------------------------------

PASOS = [
    ("think", "00", "Razonamiento", "Qwen3 piensa la orden"),
    ("parse", "01", "Parser", "frase → JSON"),
    ("geo", "02", "Geometría", "filtra por cuarto y mueble"),
    ("clip", "03", "CLIP · VLM", "elige el objeto"),
]


def html_pasos(estado: dict[str, tuple[str, float | None]]) -> str:
    celdas = []
    for clave, num, nombre, sub in PASOS:
        st, seg = estado.get(clave, ("idle", None))
        if st == "skip":
            info = "omitido"
        elif st == "run":
            info = "en curso" + (f" · {seg:.0f} s" if seg else "")
        elif st == "done":
            info = f"{seg:.2f} s" if seg is not None else "listo"
        elif st == "error":
            info = "error"
        else:
            info = "en espera"
        celdas.append(
            f'<div class="sm-step sm-{st}"><div class="sm-num">{num}</div>'
            f'<div><div class="sm-name">{nombre}</div><div class="sm-sub">{sub}</div></div>'
            f'<div class="sm-time">{info}</div></div>')
    return f'<div class="sm-steps">{"".join(celdas)}</div>'


def partes_respuesta(resp: Any) -> tuple[str, list, bool]:
    """Answer(status, matches, escalated) sin depender de los nombres de los campos."""
    if dataclasses.is_dataclass(resp):
        valores = [getattr(resp, f.name) for f in dataclasses.fields(resp)]
        status = next((v for v in valores if isinstance(v, str)), "")
        matches = next((v for v in valores if isinstance(v, list)), [])
        escalo = next((v for v in valores if isinstance(v, bool)), False)
        return status, matches, escalo
    return "", [], False


def html_resultado(grafo: SemanticGraph, elegido: str | None, estado: str,
                   status: str = "", n_preguntas: int = 0, escalo: bool = False,
                   score: float | None = None) -> str:
    if estado == "idle":
        return ('<div class="sm-card sm-empty"><div class="sm-kicker">Resultado</div>'
                '<div class="sm-big">Esperando una orden</div></div>')
    if estado == "run":
        return ('<div class="sm-card sm-empty"><div class="sm-kicker">Resultado</div>'
                '<div class="sm-big">Buscando…</div></div>')
    if status == "vacio":
        return ('<div class="sm-card sm-none"><div class="sm-kicker">Resultado</div>'
                '<div class="sm-big">No entendí la orden</div>'
                '<div class="sm-meta">El parser no sacó ni un objeto, ni un mueble, ni un '
                'cuarto (mira la pestaña JSON), así que no hay nada que buscar. '
                'Prueba nombrar el objeto o usar otro parser.</div></div>')
    if status == "ask":
        return ('<div class="sm-card sm-none"><div class="sm-kicker">Resultado · ask</div>'
                f'<div class="sm-big">Preguntaría entre {n_preguntas}</div>'
                '<div class="sm-meta">Ni CLIP ni el VLM están seguros; el robot pregunta '
                'antes de ir. Están en ámbar en el mapa.</div></div>')
    if not elegido:
        return ('<div class="sm-card sm-none"><div class="sm-kicker">Resultado</div>'
                '<div class="sm-big">Sin objeto</div>'
                '<div class="sm-meta">Ningún objeto cumple la orden.</div></div>')
    o = grafo.objects[elegido]
    return (
        '<div class="sm-card sm-hit"><div class="sm-kicker">Resultado</div>'
        f'<div class="sm-big">{html.escape(bonito(etiqueta(o)))}</div>'
        '<div class="sm-grid">'
        f'<span>id</span><code>{html.escape(elegido)}</code>'
        f'<span>cuarto</span><b>{html.escape(bonito(getattr(o, "area", "")))}</b>'
        f'<span>dónde</span><b>{html.escape(bonito(getattr(o, "sublocation", "")))}</b>'
        f'<span>clip</span><b>{"—" if score is None else f"{score:.3f}"}</b>'
        f'<span>vlm</span><b>{"sí, desempató" if escalo else "no hizo falta"}</b>'
        '</div></div>')


def html_pensamiento(texto: str, vivo: bool) -> str:
    if not texto:
        return '<div class="sm-think sm-muted">Activa “Razonamiento” y ejecuta una orden.</div>'
    cursor = '<span class="sm-cursor">▍</span>' if vivo else ""
    return f'<div class="sm-think">{html.escape(texto)}{cursor}</div>'


def html_candidatos(grafo: SemanticGraph, ranking: list[tuple[str, float]],
                    en_set: set[str], elegido: str | None, total_geo: int | None = None) -> str:
    if not ranking:
        return '<div class="sm-muted sm-pad">Sin candidatos todavía.</div>'
    maximo = max((s for _, s in ranking), default=1.0) or 1.0
    filas = []
    for i, (oid, score) in enumerate(ranking[:12], 1):
        o = grafo.objects[oid]
        clase = "sm-row"
        if oid == elegido:
            clase += " sm-row-hit"
        elif oid in en_set:
            clase += " sm-row-set"
        ancho = max(2, int(100 * max(score, 0) / maximo))
        filas.append(
            f'<div class="{clase}"><span class="sm-rank">{i:02d}</span>'
            f'<span class="sm-lbl">{html.escape(bonito(etiqueta(o)))}</span>'
            f'<span class="sm-where">{html.escape(bonito(getattr(o, "area", "")))} · '
            f'{html.escape(bonito(getattr(o, "sublocation", "")))}</span>'
            f'<code>{score:.3f}</code>'
            f'<span class="sm-bar"><i style="width:{ancho}%"></i></span></div>')
    pie = (f'<div class="sm-foot">Ranking de CLIP entre los {total_geo} objetos que dejó la '
           'geometría. En ámbar, el conjunto calibrado (conformal).</div>'
           if total_geo is not None else "")
    return f'<div class="sm-list">{"".join(filas)}</div>{pie}'


# --------------------------------------------------------------------------
# El mapa: plano de la casa
# --------------------------------------------------------------------------

def poligono(cosa: Any) -> list | None:
    p = getattr(cosa, "polygon", None)
    return list(p) if p else None


def dibujar_mapa(grafo: SemanticGraph, candidatos: Iterable[str] = (),
                 elegido: str | None = None, geometria: Iterable[str] | None = None) -> go.Figure:
    fig = go.Figure()
    candidatos = set(candidatos)
    geometria = set(geometria) if geometria is not None else None
    hay_busqueda = bool(candidatos or elegido or geometria is not None)

    for nombre, cuarto in grafo.rooms.items():
        p = poligono(cuarto)
        if not p:
            continue
        xs, ys = zip(*p)
        fig.add_trace(go.Scatter(
            x=list(xs) + [xs[0]], y=list(ys) + [ys[0]], fill="toself", mode="lines",
            line=dict(color="#3a414d", width=1.4), fillcolor="rgba(255,255,255,0.025)",
            hoverinfo="skip", showlegend=False))
        fig.add_annotation(
            x=min(xs), y=max(ys), xanchor="left", yanchor="top", xshift=8, yshift=-6,
            text=bonito(nombre).upper(), showarrow=False,
            font=dict(size=10, color=C["muted"], family="JetBrains Mono, monospace"))

        superficies = getattr(cuarto, "surfaces", None) or {}
        if isinstance(superficies, dict):
            superficies = superficies.values()
        for s in superficies:
            ps = poligono(s)
            if not ps:
                continue
            sx, sy = zip(*ps)
            fig.add_trace(go.Scatter(
                x=list(sx) + [sx[0]], y=list(sy) + [sy[0]], mode="lines", fill="toself",
                line=dict(color=C["line"], width=1), fillcolor="rgba(255,255,255,0.025)",
                hovertext=bonito(getattr(s, "name", "mueble")), hoverinfo="text",
                showlegend=False))

    grupos: dict[str, list] = {"otros": [], "geometria": [], "candidatos": [], "elegido": []}
    for oid, obj in grafo.objects.items():
        if oid == elegido:
            clave = "elegido"
        elif oid in candidatos:
            clave = "candidatos"
        elif geometria is not None and oid in geometria:
            clave = "geometria"
        else:
            clave = "otros"
        grupos[clave].append((oid, obj))

    estilos = {
        "otros": dict(color="#353b45" if hay_busqueda else C["muted"], size=6),
        "geometria": dict(color=C["muted"], size=7),
        "candidatos": dict(color=C["amber"], size=11, line=dict(color=C["bg"], width=1.5)),
        "elegido": dict(color=C["accent"], size=17, line=dict(color=C["bg"], width=2)),
    }
    for clave, lista in grupos.items():
        if not lista:
            continue
        # Solo se escriben los nombres de candidatos y elegido; el resto, al pasar el mouse
        mostrar_texto = clave in ("candidatos", "elegido")
        fig.add_trace(go.Scatter(
            x=[o.position.x for _, o in lista], y=[o.position.y for _, o in lista],
            mode="markers+text" if mostrar_texto else "markers",
            marker=estilos[clave], showlegend=False,
            text=[bonito(etiqueta(o)) for _, o in lista], textposition="top center",
            textfont=dict(size=11 if clave == "elegido" else 9,
                          color=C["accent"] if clave == "elegido" else C["text"],
                          family="Inter, sans-serif"),
            customdata=[[oid, bonito(getattr(o, "area", "")),
                         bonito(getattr(o, "sublocation", ""))] for oid, o in lista],
            hovertemplate="<b>%{text}</b><br>%{customdata[0]}<br>"
                          "%{customdata[1]} · %{customdata[2]}<extra></extra>"))

    fig.update_layout(
        height=600, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        hoverlabel=dict(bgcolor=C["bg"], bordercolor=C["line2"],
                        font=dict(color=C["text"], family="Inter, sans-serif")),
        dragmode="pan", uirevision="plano")
    return fig


# --------------------------------------------------------------------------
# Vista 3D: paredes, muebles y objetos a su altura real
# --------------------------------------------------------------------------

ALTO_PARED = 2.4
ALTURA_POR_TIPO = {"surface": 0.75, "shelf": 1.10, "low_surface": 0.45,
                   "appliance": 0.90, "floor": 0.20}


def superficies_de(grafo: SemanticGraph) -> list:
    """Los muebles del mapa, vengan de donde vengan."""
    try:
        return list(grafo._surfaces())
    except Exception:  # noqa: BLE001
        todas = []
        for cuarto in grafo.rooms.values():
            s = getattr(cuarto, "surfaces", None) or []
            todas += list(s.values()) if isinstance(s, dict) else list(s)
        return todas


def altura_mueble(grafo: SemanticGraph, s: Any) -> float:
    for campo in ("height", "top_z", "z"):
        v = getattr(s, campo, None)
        if isinstance(v, (int, float)) and 0.05 < v < 3:
            return float(v)
    tipo = getattr(s, "type", None) or getattr(s, "surface_type", None)
    tipo = getattr(tipo, "value", tipo)
    if isinstance(tipo, str) and tipo in ALTURA_POR_TIPO:
        return ALTURA_POR_TIPO[tipo]
    # Si no, justo debajo del objeto más bajo que tiene encima
    nombre = getattr(s, "name", None)
    zs = [o.position.z for o in grafo.objects.values()
          if nombre and getattr(o, "sublocation", None) == nombre]
    return max(0.2, min(zs) - 0.02) if zs else 0.75


def muebles(grafo: SemanticGraph) -> list[tuple[str, list, float]]:
    """(nombre, polígono, altura) de cada mueble.

    Usa el polígono del mueble si el mapa lo trae. Si no, arma una caja
    alrededor de los objetos que tiene encima, justo debajo del más bajo.
    """
    salida, con_forma = [], set()
    for s in superficies_de(grafo):
        ps = poligono(s)
        if ps:
            nombre = getattr(s, "name", "mueble")
            salida.append((nombre, [tuple(map(float, v)) for v in ps], altura_mueble(grafo, s)))
            con_forma.add((getattr(s, "area", None), nombre))
    grupos: dict[tuple, list] = {}
    for o in grafo.objects.values():
        clave = (getattr(o, "area", None), getattr(o, "sublocation", None))
        if clave[1] and clave not in con_forma and (None, clave[1]) not in con_forma:
            grupos.setdefault(clave, []).append(o)
    for (area, nombre), objs in grupos.items():
        xs = [o.position.x for o in objs]
        ys = [o.position.y for o in objs]
        zs = [o.position.z for o in objs]
        h = min(zs) - 0.02
        if h < 0.15:  # cosas en el piso: no hay mueble que dibujar
            continue
        m = 0.25  # margen alrededor de los objetos
        x0, x1, y0, y1 = min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m
        salida.append((nombre, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], h))
    return salida


def _malla(caras: list[list[tuple[float, float, float]]]):
    """Lista de polígonos 3D -> vértices e índices de triángulos para Mesh3d."""
    x, y, z, i, j, k = [], [], [], [], [], []
    for cara in caras:
        base = len(x)
        for px, py, pz in cara:
            x.append(px); y.append(py); z.append(pz)
        for n in range(1, len(cara) - 1):
            i.append(base); j.append(base + n); k.append(base + n + 1)
    return dict(x=x, y=y, z=z, i=i, j=j, k=k)


def _lados(p: list, z0: float, z1: float) -> list:
    return [[(*p[n], z0), (*p[(n + 1) % len(p)], z0), (*p[(n + 1) % len(p)], z1), (*p[n], z1)]
            for n in range(len(p))]


def dibujar_3d(grafo: SemanticGraph, candidatos: Iterable[str] = (),
               elegido: str | None = None, geometria: Iterable[str] | None = None) -> go.Figure:
    fig = go.Figure()
    candidatos = set(candidatos)
    geometria = set(geometria) if geometria is not None else None
    hay_busqueda = bool(candidatos or elegido or geometria is not None)
    cuarto_elegido = getattr(grafo.objects.get(elegido), "area", None) if elegido else None
    luz = dict(ambient=0.55, diffuse=0.7, specular=0.15, roughness=0.8, fresnel=0.1)

    pisos, pisos_hit, paredes, bordes = [], [], [], ([], [], [])
    for nombre, cuarto in grafo.rooms.items():
        p = poligono(cuarto)
        if not p:
            continue
        p = [tuple(map(float, v)) for v in p]
        (pisos_hit if nombre == cuarto_elegido else pisos).append([(*v, 0.0) for v in p])
        paredes += _lados(p, 0.0, ALTO_PARED)
        for v in p + [p[0]]:
            bordes[0].append(v[0]); bordes[1].append(v[1]); bordes[2].append(ALTO_PARED)
        bordes[0].append(None); bordes[1].append(None); bordes[2].append(None)
        xs, ys = zip(*p)
        fig.add_trace(go.Scatter3d(
            x=[float(np.mean(xs))], y=[float(np.mean(ys))], z=[ALTO_PARED + 0.35],
            mode="text", text=[bonito(nombre).upper()], hoverinfo="skip", showlegend=False,
            textfont=dict(size=11, color=C["muted"], family="JetBrains Mono, monospace")))

    if pisos:
        fig.add_trace(go.Mesh3d(**_malla(pisos), color="#1b1f26", flatshading=True,
                                lighting=luz, hoverinfo="skip", showscale=False))
    if pisos_hit:
        fig.add_trace(go.Mesh3d(**_malla(pisos_hit), color="#17332e", flatshading=True,
                                lighting=luz, hoverinfo="skip", showscale=False))
    if paredes:
        fig.add_trace(go.Mesh3d(**_malla(paredes), color="#9aa3b2", opacity=0.10,
                                flatshading=True, hoverinfo="skip", showscale=False))
        fig.add_trace(go.Scatter3d(x=bordes[0], y=bordes[1], z=bordes[2], mode="lines",
                                   line=dict(color="#4a5260", width=2), hoverinfo="skip",
                                   showlegend=False))

    # Muebles: prismas a su altura
    caras, etiquetas = [], ([], [], [], [])
    for nombre_m, ps, h in muebles(grafo):
        caras += _lados(ps, 0.0, h) + [[(*v, h) for v in ps]]
        xs, ys = zip(*ps)
        etiquetas[0].append(float(np.mean(xs))); etiquetas[1].append(float(np.mean(ys)))
        etiquetas[2].append(h / 2); etiquetas[3].append(bonito(nombre_m))
    if caras:
        fig.add_trace(go.Mesh3d(**_malla(caras), color="#7a6a55", opacity=0.95,
                                flatshading=True, lighting=luz, hoverinfo="skip",
                                showscale=False))
        fig.add_trace(go.Scatter3d(x=etiquetas[0], y=etiquetas[1], z=etiquetas[2],
                                   mode="markers", marker=dict(size=1, opacity=0),
                                   hovertext=etiquetas[3], hoverinfo="text", showlegend=False))

    # Objetos a su altura real
    grupos: dict[str, list] = {"otros": [], "geometria": [], "candidatos": [], "elegido": []}
    for oid, obj in grafo.objects.items():
        if oid == elegido:
            clave = "elegido"
        elif oid in candidatos:
            clave = "candidatos"
        elif geometria is not None and oid in geometria:
            clave = "geometria"
        else:
            clave = "otros"
        grupos[clave].append((oid, obj))
    estilos = {
        "otros": dict(color="#3a414c" if hay_busqueda else "#aab2bf", size=3),
        "geometria": dict(color="#aab2bf", size=4),
        "candidatos": dict(color=C["amber"], size=7),
        "elegido": dict(color=C["accent"], size=11, line=dict(color="#ffffff", width=2)),
    }
    for clave, lista in grupos.items():
        if not lista:
            continue
        fig.add_trace(go.Scatter3d(
            x=[o.position.x for _, o in lista], y=[o.position.y for _, o in lista],
            z=[max(o.position.z, 0.05) for _, o in lista],
            mode="markers+text" if clave in ("candidatos", "elegido") else "markers",
            marker=estilos[clave], showlegend=False,
            text=[bonito(etiqueta(o)) for _, o in lista], textposition="top center",
            textfont=dict(size=13 if clave == "elegido" else 10,
                          color=C["accent"] if clave == "elegido" else C["text"],
                          family="Inter, sans-serif"),
            customdata=[[oid, bonito(getattr(o, "area", "")),
                         bonito(getattr(o, "sublocation", ""))] for oid, o in lista],
            hovertemplate="<b>%{text}</b><br>%{customdata[0]}<br>"
                          "%{customdata[1]} · %{customdata[2]}<extra></extra>"))

    # Haz de luz sobre el elegido, para encontrarlo de un vistazo
    if elegido:
        o = grafo.objects[elegido]
        fig.add_trace(go.Scatter3d(
            x=[o.position.x, o.position.x], y=[o.position.y, o.position.y],
            z=[max(o.position.z, 0.05), ALTO_PARED + 0.8], mode="lines",
            line=dict(color=C["accent"], width=6), opacity=0.55, hoverinfo="skip",
            showlegend=False))

    invisible = dict(visible=False, showbackground=False, showgrid=False, zeroline=False)
    fig.update_layout(
        height=520, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        uirevision="casa",  # conserva el giro de cámara entre búsquedas
        scene=dict(xaxis=invisible, yaxis=invisible, zaxis=invisible, aspectmode="data",
                   bgcolor="rgba(0,0,0,0)", dragmode="turntable",
                   camera=dict(eye=dict(x=1.05, y=-1.45, z=1.55),
                               center=dict(x=0, y=0, z=-0.05), up=dict(x=0, y=0, z=1))),
        hoverlabel=dict(bgcolor=C["bg"], bordercolor=C["line2"],
                        font=dict(color=C["text"], family="Inter, sans-serif")))
    return fig


def dibujar(grafo: SemanticGraph, vista: str, *args: Any) -> go.Figure:
    return dibujar_3d(grafo, *args) if vista == "3D" else dibujar_mapa(grafo, *args)


# --------------------------------------------------------------------------
# Estilo
# --------------------------------------------------------------------------

CSS = f"""
.gradio-container {{ max-width: 1440px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}

.sm-head {{ display:flex; justify-content:space-between; align-items:flex-end;
  border-bottom:1px solid {C['line']}; padding:6px 0 18px; margin-bottom:6px; }}
.sm-title {{ font-size:22px; font-weight:600; letter-spacing:-0.01em; color:{C['text']}; }}
.sm-title span {{ color:{C['muted']}; font-weight:400; }}
.sm-tags {{ display:flex; gap:8px; font-family:'JetBrains Mono',monospace; font-size:11px; }}
.sm-tags span {{ border:1px solid {C['line2']}; color:{C['muted']}; padding:3px 8px; border-radius:4px; }}
.sm-tags b {{ color:{C['text']}; font-weight:500; }}

.sm-steps {{ display:grid; grid-template-columns:repeat(4,1fr); border:1px solid {C['line']};
  border-radius:8px; overflow:hidden; background:{C['panel']}; }}
.sm-step {{ display:grid; grid-template-columns:auto 1fr; grid-template-rows:auto auto;
  column-gap:12px; padding:12px 14px; border-right:1px solid {C['line']}; position:relative; }}
.sm-step:last-child {{ border-right:none; }}
.sm-num {{ font-family:'JetBrains Mono',monospace; font-size:11px; color:{C['dim']}; padding-top:2px; }}
.sm-name {{ font-size:13px; font-weight:600; color:{C['muted']}; }}
.sm-sub {{ font-size:11.5px; color:{C['dim']}; }}
.sm-time {{ grid-column:2; margin-top:6px; font-family:'JetBrains Mono',monospace; font-size:11px; color:{C['dim']}; }}
.sm-step::after {{ content:''; position:absolute; left:0; right:0; bottom:0; height:2px; background:transparent; }}
.sm-run .sm-name, .sm-done .sm-name {{ color:{C['text']}; }}
.sm-run .sm-time {{ color:{C['amber']}; }}
.sm-run::after {{ background:{C['amber']}; animation:sm-pulse 1.2s ease-in-out infinite; }}
.sm-done .sm-time {{ color:{C['accent']}; }}
.sm-done::after {{ background:{C['accent']}; }}
.sm-done .sm-num {{ color:{C['accent']}; }}
.sm-skip {{ opacity:.45; }}
.sm-error .sm-time {{ color:{C['red']}; }}
@keyframes sm-pulse {{ 0%,100% {{ opacity:.35 }} 50% {{ opacity:1 }} }}

.sm-card {{ border:1px solid {C['line']}; border-radius:8px; padding:16px 18px; background:{C['panel']}; }}
.sm-kicker {{ font-family:'JetBrains Mono',monospace; font-size:10.5px; letter-spacing:.08em;
  text-transform:uppercase; color:{C['muted']}; }}
.sm-big {{ font-size:26px; font-weight:600; letter-spacing:-0.02em; margin:4px 0 2px; color:{C['text']}; }}
.sm-empty .sm-big {{ color:{C['dim']}; font-weight:500; }}
.sm-hit {{ border-left:3px solid {C['accent']}; }}
.sm-none {{ border-left:3px solid {C['amber']}; }}
.sm-meta {{ color:{C['muted']}; font-size:13px; }}
.sm-grid {{ display:grid; grid-template-columns:70px 1fr; gap:4px 10px; margin-top:10px; font-size:13px; }}
.sm-grid span {{ color:{C['muted']}; font-family:'JetBrains Mono',monospace; font-size:11px; padding-top:2px; }}
.sm-grid b {{ font-weight:500; color:{C['text']}; }}
.sm-card code, .sm-row code {{ font-family:'JetBrains Mono',monospace; font-size:12px; color:{C['accent']};
  background:none; padding:0; }}

.sm-think {{ font-family:'JetBrains Mono',monospace; font-size:12px; line-height:1.65;
  color:#b9bec6; white-space:pre-wrap; max-height:420px; overflow-y:auto; padding:4px 2px; }}
.sm-cursor {{ color:{C['amber']}; animation:sm-pulse 1s infinite; }}
.sm-muted {{ color:{C['dim']}; font-size:13px; }}
.sm-pad {{ padding:8px 2px; }}

.sm-list {{ display:flex; flex-direction:column; }}
.sm-row {{ display:grid; grid-template-columns:28px 1fr auto; grid-template-rows:auto auto;
  column-gap:10px; padding:9px 4px; border-bottom:1px solid {C['line']}; font-size:13px; }}
.sm-row:last-child {{ border-bottom:none; }}
.sm-rank {{ font-family:'JetBrains Mono',monospace; font-size:11px; color:{C['dim']}; grid-row:span 2; padding-top:2px; }}
.sm-lbl {{ color:{C['text']}; font-weight:500; }}
.sm-where {{ grid-column:2; color:{C['muted']}; font-size:12px; }}
.sm-row code {{ grid-column:3; grid-row:1; color:{C['muted']}; }}
.sm-row-hit .sm-lbl, .sm-row-hit .sm-rank {{ color:{C['accent']}; }}
.sm-row-set .sm-lbl, .sm-row-set .sm-rank {{ color:{C['amber']}; }}
.sm-bar {{ grid-column:2 / span 2; height:3px; background:{C['line']}; border-radius:2px; margin-top:6px; }}
.sm-bar i {{ display:block; height:100%; background:{C['dim']}; border-radius:2px; }}
.sm-row-set .sm-bar i {{ background:{C['amber']}; }}
.sm-row-hit .sm-bar i {{ background:{C['accent']}; }}
.sm-foot {{ color:{C['dim']}; font-size:11.5px; padding:10px 4px 2px; }}

.sm-legend {{ display:flex; gap:16px; font-size:12px; color:{C['muted']}; padding:2px 4px 0; }}
.sm-legend i {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }}

#sm-run {{ min-height:44px; }}
#sm-vista {{ width:fit-content; }}
#sm-vista label {{ font-size:12px !important; padding:4px 12px !important; }}
#sm-input textarea {{ font-size:15px !important; }}
"""

FORZAR_OSCURO = """() => { document.body.classList.add('dark');
  const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'dark') {
  u.searchParams.set('__theme','dark'); window.history.replaceState({}, '', u); } }"""


def tema() -> gr.themes.Base:
    t = gr.themes.Base(
        primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.zinc,
        radius_size=gr.themes.sizes.radius_sm,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )
    ajustes = dict(
        body_background_fill=C["bg"], background_fill_primary=C["panel"],
        background_fill_secondary=C["bg"], block_background_fill=C["panel"],
        block_border_color=C["line"], border_color_primary=C["line"],
        block_label_background_fill=C["panel"], block_label_text_color=C["muted"],
        block_title_text_color=C["muted"], body_text_color=C["text"],
        body_text_color_subdued=C["muted"], input_background_fill=C["bg"],
        input_border_color=C["line2"], input_border_color_focus=C["accent"],
        button_primary_background_fill=C["text"], button_primary_background_fill_hover="#ffffff",
        button_primary_text_color=C["bg"], button_primary_border_color=C["text"],
        button_secondary_background_fill=C["panel"], button_secondary_text_color=C["text"],
        button_secondary_border_color=C["line2"], checkbox_background_color=C["bg"],
        checkbox_background_color_selected=C["accent"],
        checkbox_border_color_selected=C["accent"], color_accent=C["accent"],
        color_accent_soft="rgba(94,196,176,0.15)", block_shadow="none",
        shadow_drop="none", shadow_drop_lg="none", layout_gap="14px",
    )
    # Igual en claro y oscuro, para que se vea igual en cualquier navegador
    ajustes |= {f"{k}_dark": v for k, v in ajustes.items()}
    # Cada versión de Gradio acepta variables distintas: solo se mandan las que existen
    import inspect
    validas = set(inspect.signature(t.set).parameters)
    return t.set(**{k: v for k, v in ajustes.items() if k in validas})


# --------------------------------------------------------------------------
# Una orden, paso por paso (cada paso se muestra en cuanto termina)
# --------------------------------------------------------------------------

def crear_app(grafo: SemanticGraph, modelo: str, verificador: str,
              estilo: dict) -> gr.Blocks:

    def correr(texto: str, ver_pensamiento: bool, vista: str):
        texto = (texto or "").strip()
        if not texto:
            return
        estado = {k: ("idle", None) for k, *_ in PASOS}
        if not ver_pensamiento:
            estado["think"] = ("skip", None)
        pensado, parsed_txt, crudo_txt = "", "", ""
        ids_cand: list[str] = []
        ranking: list[tuple[str, float]] = []
        geo: list[str] | None = None
        elegido, status, escalo = None, "", False

        def salida(res_estado: str, vivo: bool = False, mapa_nuevo: bool = True):
            puntaje = dict(ranking).get(elegido) if elegido else None
            return (html_pasos(estado),
                    html_resultado(grafo, elegido, res_estado, status, len(ids_cand),
                                   escalo, puntaje),
                    html_pensamiento(pensado, vivo), parsed_txt,
                    html_candidatos(grafo, ranking, set(ids_cand), elegido,
                                    None if geo is None else len(geo)),
                    crudo_txt,
                    # El mapa solo se redibuja cuando cambia (no en cada token)
                    dibujar(grafo, vista, ids_cand, elegido, geo) if mapa_nuevo else gr.update(),
                    (ids_cand, elegido, geo))

        # 00 · razonamiento en vivo
        if ver_pensamiento:
            t0 = ultimo = time.perf_counter()
            estado["think"] = ("run", 0.0)
            yield salida("run", vivo=True)
            try:
                for pensado in pensar_en_vivo(grafo, modelo, texto):
                    ahora = time.perf_counter()
                    if ahora - ultimo > 0.2:  # no refrescar en cada token
                        ultimo = ahora
                        estado["think"] = ("run", ahora - t0)
                        yield salida("run", vivo=True, mapa_nuevo=False)
                estado["think"] = ("done", time.perf_counter() - t0)
            except Exception as e:  # noqa: BLE001
                pensado += f"\n[No se pudo pedir el razonamiento: {e}]"
                estado["think"] = ("error", None)

        # 01 · parser
        estado["parse"] = ("run", None)
        yield salida("run", mapa_nuevo=False)
        grafo.parse_cache.clear()  # sin caché, para ver la latencia real
        t = time.perf_counter()
        parsed = grafo.parse(texto)
        estado["parse"] = ("done", time.perf_counter() - t)
        parsed_txt = texto_json(parsed)

        # Sin objeto, mueble ni cuarto, select() devolvería todos los objetos con
        # el mismo puntaje y el "resultado" sería solo el primero de la lista.
        if not (parsed.target or parsed.anchor or parsed.room):
            estado["geo"] = estado["clip"] = ("skip", None)
            status = "vacio"
            yield salida("done")
            return

        # 02 · geometría + candidatos
        estado["geo"] = ("run", None)
        yield salida("run", mapa_nuevo=False)
        t = time.perf_counter()
        try:
            # select: geometría (cuarto, mueble, exclusiones) y luego ranking de CLIP
            ranked = grafo.select(parsed, len(grafo.objects), gated=False)
            ranking = [(m.obj.id, float(getattr(m, "score", 0.0))) for m in ranked]
            geo = [oid for oid, _ in ranking]
            # candidates: el conjunto calibrado (sin calibrar, solo el primero)
            ids_cand = ids_en(grafo.candidates(parsed), grafo.objects)
            estado["geo"] = ("done", time.perf_counter() - t)
        except Exception as e:  # noqa: BLE001
            crudo_txt = f"select()/candidates() falló: {e}"
            estado["geo"] = ("error", None)

        # 03 · CLIP y, si hay duda, VLM
        estado["clip"] = ("run", None)
        yield salida("run")
        t = time.perf_counter()
        try:
            respuesta = grafo.answer(texto)
        except Exception as e:  # noqa: BLE001  p. ej. si falta calibrar
            respuesta = {"aviso": f"answer() falló ({e}); se usó resolve()",
                         "ranking": grafo.resolve(texto)}
        estado["clip"] = ("done", time.perf_counter() - t)
        status, matches, escalo = partes_respuesta(respuesta)
        ids_resp = ids_en(matches if matches else respuesta, grafo.objects)
        if status == "ask":
            ids_cand, elegido = ids_resp or ids_cand, None
        else:
            elegido = ids_resp[0] if ids_resp else None
        crudo_txt = texto_json(respuesta)
        yield salida("done")

    with gr.Blocks(title="Semantic-Map", **estilo) as app:
        gr.HTML(
            '<div class="sm-head"><div class="sm-title">Semantic-Map '
            '<span>/ consola de consultas</span></div><div class="sm-tags">'
            f'<span>parser <b>{html.escape(modelo)}</b></span>'
            f'<span>vlm <b>{html.escape(verificador)}</b></span>'
            f'<span><b>{len(grafo.rooms)}</b> cuartos · <b>{len(grafo.objects)}</b> objetos</span>'
            '</div></div>')

        with gr.Row(equal_height=True):
            texto = gr.Textbox(show_label=False, container=False, scale=6, elem_id="sm-input",
                               placeholder="Escribe una orden, p. ej. “tráeme la taza roja de la cocina”")
            ver = gr.Checkbox(label="Razonamiento", value=True, container=False, scale=1,
                              min_width=140)
            boton = gr.Button("Ejecutar", variant="primary", scale=1, min_width=120,
                              elem_id="sm-run")
        gr.Examples(EJEMPLOS, inputs=texto, label="Prueba con")

        pasos = gr.HTML(html_pasos({"think": ("idle", None)}))

        with gr.Row():
            with gr.Column(scale=3):
                vista = gr.Radio(["3D", "Plano"], value="3D", show_label=False,
                                 container=False, elem_id="sm-vista")
                mapa = gr.Plot(value=dibujar_3d(grafo), show_label=False, container=False)
                gr.HTML(
                    '<div class="sm-legend">'
                    f'<span><i style="background:{C["accent"]}"></i>elegido</span>'
                    f'<span><i style="background:{C["amber"]}"></i>candidatos</span>'
                    f'<span><i style="background:{C["muted"]}"></i>pasan la geometría</span>'
                    '<span><i style="background:#353b45"></i>descartados</span></div>')
            with gr.Column(scale=2):
                resultado = gr.HTML(html_resultado(grafo, None, "idle"))
                with gr.Tabs():
                    with gr.Tab("Candidatos"):
                        candidatos = gr.HTML(html_candidatos(grafo, [], set(), None))
                    with gr.Tab("Razonamiento"):
                        pensamiento = gr.HTML(html_pensamiento("", False))
                    with gr.Tab("JSON"):
                        parseado = gr.Code(language="json", show_label=False, lines=12)
                    with gr.Tab("Respuesta cruda"):
                        crudo = gr.Code(language="json", show_label=False, lines=16)

        busqueda = gr.State(([], None, None))
        salidas = [pasos, resultado, pensamiento, parseado, candidatos, crudo, mapa, busqueda]
        for evento in (boton.click, texto.submit):
            evento(correr, [texto, ver, vista], salidas, show_progress="hidden")
        vista.change(lambda v, b: dibujar(grafo, v, *b), [vista, busqueda], mapa,
                     show_progress="hidden")
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default=PARSER)
    ap.add_argument("--verifier", default=VERIFIER)
    ap.add_argument("--share", action="store_true", help="link público de Gradio")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    # Gradio 6 movió theme/css/js de Blocks() a launch()
    estilo = dict(theme=tema(), css=CSS, js=FORZAR_OSCURO)
    gradio6 = int(gr.__version__.split(".")[0]) >= 6

    print("Cargando el mapa y CLIP...")
    grafo = cargar_grafo(args.parser, args.verifier)
    print(f"{len(grafo.rooms)} cuartos, {len(grafo.objects)} objetos")
    app = crear_app(grafo, args.parser, args.verifier, {} if gradio6 else estilo)
    app.launch(share=args.share, server_port=args.port, **(estilo if gradio6 else {}))


if __name__ == "__main__":
    main()