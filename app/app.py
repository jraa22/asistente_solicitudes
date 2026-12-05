"""
Interfaz web (Streamlit) - Proyecto Final.

Arranque:
  1. Inicia la API Flask (puerto 5001) en un hilo de fondo.
  2. Presenta un chat al estilo Genie One: columna central, burbujas del usuario a la
     derecha, respuestas con tarjetas (tickets, listas, analisis de capturas) y un bloque
     plegable y discreto con los detalles tecnicos del agente.
  3. Permite adjuntar capturas con el boton + del cuadro de mensaje.
  4. Barra lateral con tickets de prueba y metricas de monitoreo.
"""
from __future__ import annotations

import base64
import html
import inspect
import os
import re
import threading
import time
import uuid
from collections import Counter

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuración de página (debe ser lo primero)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Asistente AD · Administración de Datos",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

API = "http://localhost:5001"

# ---------------------------------------------------------------------------
# Inicio de Flask (una sola vez por proceso, hilo daemon)
# ---------------------------------------------------------------------------
_flask_started = False
_flask_lock_global = threading.Lock()

def _ensure_flask() -> None:
    global _flask_started
    if not _flask_started:
        with _flask_lock_global:
            if not _flask_started:
                try:
                    from api import iniciar_flask
                    iniciar_flask(5001)
                    time.sleep(1.5)   # espera breve para que Flask levante
                except Exception as exc:
                    print(f"[WARN] No se pudo iniciar Flask: {exc}")
                _flask_started = True

_ensure_flask()

# ---------------------------------------------------------------------------
# Estilo (inspirado en Genie One)
# ---------------------------------------------------------------------------
CSS = """
<style>
:root { --ad-acento:#e8306b; --ad-texto:#1b1b1f; --ad-suave:#6b6f76; --ad-borde:#e7e7ea; }
html, body, .stApp { font-family: "Inter", "Segoe UI", -apple-system, Roboto, sans-serif; color: var(--ad-texto); }
.stApp { background: #ffffff; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
.block-container { max-width: 840px; padding-top: 1.2rem; padding-bottom: 6rem; }
section[data-testid="stSidebar"] { background: #f7f7f8; border-right: 1px solid var(--ad-borde); }

.ad-top { display:flex; align-items:center; gap:10px; padding: 4px 0 14px; border-bottom: 1px solid var(--ad-borde); margin-bottom: 8px; }
.ad-logo { width:28px; height:28px; border-radius:8px; background: linear-gradient(135deg,#ff7a45,#e8306b); color:#fff;
           display:flex; align-items:center; justify-content:center; font-weight:700; font-size:12px; flex-shrink:0; }
.ad-top .nombre { font-weight:650; font-size:16px; }
.ad-top .pill { margin-left:auto; font-size:12px; color:#0b6e4f; background:#e6f5ee; padding:3px 10px; border-radius:999px; }

.ad-hero { text-align:center; margin: 8vh 0 22px; }
.ad-hero h1 { font-size: 30px; font-weight: 650; margin-bottom: 6px; }
.ad-hero p { color: var(--ad-suave); font-size: 15px; }

.ad-user { display:flex; flex-direction:column; align-items:flex-end; margin: 22px 0 4px; }
.ad-user .burbuja { background:#f1f1f3; border-radius:18px; padding:10px 16px; max-width:78%; font-size:15px;
                    line-height:1.55; white-space:pre-wrap; }
.ad-user img { max-width:220px; border-radius:12px; margin-top:8px; border:1px solid var(--ad-borde); }
.ad-bot { display:flex; align-items:center; gap:8px; margin: 18px 0 0; color: var(--ad-suave); font-size:13px; }
.ad-bot .ad-logo { width:22px; height:22px; font-size:10px; border-radius:6px; }

.ad-cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap:10px; margin: 12px 0 14px; }
.ad-card { border:1px solid var(--ad-borde); border-radius:12px; padding:16px 12px; text-align:center; background:#fff;
           box-shadow: 0 1px 2px rgba(16,24,40,.05); }
.ad-card .v { font-size:19px; font-weight:650; line-height:1.25; }
.ad-card .l { font-size:13px; color: var(--ad-suave); margin-top:6px; }
.ad-sec { font-size:17px; font-weight:650; margin: 10px 0 2px; }
.ad-sub { color: var(--ad-suave); font-size:14px; margin-bottom: 4px; }
.ad-badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600;
            vertical-align:middle; margin-left:8px; }
.b-New { background:#eef1ff; color:#3446b4; } .b-Active { background:#e6f5ee; color:#0b6e4f; }
.b-Blocked { background:#fff3e0; color:#9a5800; } .b-Resolved { background:#e7f1ff; color:#0b5cad; }
.b-Closed { background:#f0f0f2; color:#55585e; }
.p-Alta { color:#c62828; } .p-Media { color:#b26a00; } .p-Baja { color:#2e7d32; }
.ad-nota { border-left:3px solid #f0a020; background:#fff8ec; padding:10px 14px; border-radius:8px; font-size:14px; margin:10px 0; }
.ad-ok { border-left:3px solid #2e9e6a; background:#effaf4; padding:10px 14px; border-radius:8px; font-size:14px; margin:10px 0; }
.ad-tabla { width:100%; border-collapse:collapse; font-size:14px; margin: 6px 0; }
.ad-tabla td { padding:8px 6px; border-bottom:1px solid #f0f0f2; vertical-align:middle; }
.ad-tabla td.id { font-weight:600; white-space:nowrap; width:72px; }
.ad-linea { display:flex; gap:14px; padding:9px 0; border-bottom:1px solid #f0f0f2; font-size:14px; }
.ad-linea .f { color: var(--ad-suave); white-space:nowrap; min-width:92px; }
.ad-hr { border:none; border-top:1px solid var(--ad-borde); margin: 16px 0 6px; }
.ad-tec { font-size:12.5px; color: var(--ad-suave); line-height:1.8; }
.ad-tec code { font-size:12px; background:#f3f3f5; padding:1px 5px; border-radius:4px; color:#3b3b40; }
.ad-pie { text-align:center; font-size:12px; color:#8b8e94; margin-top: 26px; }

[data-testid="stExpander"] details { border:none !important; background:transparent; }
[data-testid="stExpander"] summary { padding: 2px 0 !important; font-size:13px; color: var(--ad-suave); }
[data-testid="stExpander"] summary:hover { color: var(--ad-acento); }

div[data-testid="stButton"] > button { border-radius:12px; border:1px solid var(--ad-borde); background:#fff;
    color: var(--ad-texto); padding: 10px 14px; width:100%; justify-content:flex-start; text-align:left;
    box-shadow: 0 1px 2px rgba(16,24,40,.05); }
div[data-testid="stButton"] > button:hover { border-color: var(--ad-acento); color: var(--ad-acento); }
div[data-testid="stButton"] > button p { font-size:14px; text-align:left; }

[data-testid="stChatInput"] { border-radius:20px !important; border:1px solid #dcdce0 !important;
    background:#f4f4f6 !important; box-shadow: 0 2px 8px rgba(16,24,40,.06); }
[data-testid="stChatInput"] textarea { font-size:15px !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Textos y etiquetas amigables
# ---------------------------------------------------------------------------
ESTADOS = {
    "New": ("Nueva", "Está registrada y pendiente de asignarse a un analista."),
    "Active": ("En atención", "Un analista ya está trabajando en ella."),
    "Blocked": ("En espera", "Se requiere información o una acción tuya o de un tercero para continuar."),
    "Resolved": ("Resuelta", "El entregable está listo y pendiente de tu validación."),
    "Closed": ("Cerrada", "Fue atendida y validada; no requiere más acciones."),
}
CLASES = {"mensaje_error": "Mensaje de error", "tablero_graficas": "Tablero con gráficas",
          "tabla_datos": "Tabla de datos", "editor_sql": "Código SQL", "formulario": "Formulario de solicitudes"}
INTENCIONES = {"reportar_incidencia": "reportar una incidencia", "solicitud_sabana": "pedir una sábana de datos",
               "solicitud_etl": "pedir un ETL", "solicitud_accesos": "pedir accesos",
               "llenado_formulario": "llenar el formulario", "campos_obligatorios": "los campos del formulario",
               "tipos_solicitud": "conocer los tipos de solicitud"}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
SUGERENCIAS = [
    ("🔍 Consultar un estatus", "¿Cómo va mi solicitud 48213?"),
    ("💬 Ver comentarios del analista", "¿Qué comentarios tiene la 48333?"),
    ("📨 Ver mis solicitudes", "Mi correo es maria.lopez@empresa.com"),
    ("📋 Llenar el formulario", "¿Cómo lleno el formulario?"),
]
# Las respuestas base no llevan acentos; se corrigen solo para mostrarlas.
ACENTOS = [
    ("Area", "Área"), ("Administracion", "Administración"), ("atencion", "atención"), ("Atencion", "Atención"),
    ("resolucion", "resolución"), ("Resolucion", "Resolución"), ("Ultima", "Última"), ("ultima", "última"),
    ("ultimo", "último"), ("actualizacion", "actualización"), ("asignacion", "asignación"),
    ("informacion", "información"), ("accion", "acción"), ("validacion", "validación"), ("sabanas", "sábanas"),
    ("sabana", "sábana"), ("Sabana", "Sábana"), ("dias", "días"), ("dia", "día"), ("habiles", "hábiles"),
    ("segun", "según"), ("detecto", "detectó"), ("criticas", "críticas"), ("critica", "crítica"),
    ("erroneo", "erróneo"), ("catalogo", "catálogo"), ("codigo", "código"), ("graficas", "gráficas"),
    ("excepcion", "excepción"), ("ocurrio", "ocurrió"), ("Encontre", "Encontré"), ("encontre", "encontré"),
    ("mas", "más"), ("Preguntame", "Pregúntame"), ("tecnologica", "tecnológica"), ("Modificacion", "Modificación"),
    ("modificacion", "modificación"), ("region", "región"), ("podria", "podría"), ("agregare", "agregaré"),
    ("numero", "número"), ("limite", "límite"), ("unica", "única"), ("esta listo", "está listo"),
    ("Que necesitas", "Qué necesitas"), ("En que", "En qué"), ("de que se trata", "de qué se trata"),
    ("que informacion", "qué información"), ("que información", "qué información"), ("electronico", "electrónico"),
    ("Tambien", "También"), ("tambien", "también"), ("aqui", "aquí"), ("Dejame", "Déjame"), ("dejame", "déjame"),
]


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def _md(x: str) -> str:
    """Escapa caracteres que Markdown interpretaría (fórmulas y cursivas accidentales)."""
    return str(x).replace("$", "\\$").replace("_", "\\_")


def acentuar(t: str) -> str:
    for a, b in ACENTOS:
        t = re.sub(rf"(?<![/\w]){a}\b", b, t)   # no toca rutas como /sabanas/123
    lineas = []
    for linea in t.split("\n"):
        partes = re.split(r"(?<=[.!?:])\s+", linea)
        partes = [("¿" + p) if p.endswith("?") and "¿" not in p else p for p in partes]
        lineas.append(" ".join(partes))
    return "\n".join(lineas)


def _partir(s: str) -> list[str]:
    """Divide por comas que no estén dentro de paréntesis."""
    partes, prof, act = [], 0, ""
    for ch in s:
        if ch == "(":
            prof += 1
        elif ch == ")":
            prof = max(0, prof - 1)
        if ch == "," and prof == 0:
            partes.append(act)
            act = ""
        else:
            act += ch
    partes.append(act)
    return [p.strip() for p in partes if p.strip()]


def _fin_oracion(s: str) -> int:
    prof = 0
    for i, ch in enumerate(s):
        if ch == "(":
            prof += 1
        elif ch == ")":
            prof = max(0, prof - 1)
        elif ch == "." and prof == 0 and (i + 1 == len(s) or s[i + 1] == " "):
            return i
    return len(s)


def _cap(s: str) -> str:
    s = s.strip()
    return s[:1].upper() + s[1:]


def _lista(intro: str, items: list[str], cola: str) -> str:
    cuerpo = "\n".join(f"- {_cap(i)}" for i in items if i.strip())
    return f"{intro.strip()}:\n\n{cuerpo}" + (f"\n\n{cola}" if cola else "")


def _formatear_linea(linea: str) -> str:
    # Enumeraciones "1) a, 2) b" o "(1) a, (2) b"
    m = re.search(r"\(?1\)\s", linea)
    if m:
        intro = linea[:m.start()].rstrip(" :")
        items = [x.strip(" ,;") for x in re.split(r"\(?\d+\)\s", linea[m.start():]) if x.strip(" ,;")]
        cola = ""
        if items:
            k = _fin_oracion(items[-1])
            cola, items[-1] = items[-1][k + 1:].strip(), items[-1][:k]
        return _lista(intro, [i.rstrip(",. ") for i in items], cola)
    # Enumeraciones después de dos puntos: "intro: a, b, c y d. Resto"
    m = re.search(r":\s", linea)
    if m:
        intro, resto = linea[:m.start()], linea[m.end():]
        k = _fin_oracion(resto)
        items, cola = _partir(resto[:k]), resto[k + 1:].strip()
        if len(items) >= 3:
            j = items[-1].rfind(" y ")
            if j > 0:
                items[-1:] = [items[-1][:j], items[-1][j + 3:]]
            return _lista(intro, items, cola)
    return linea


def formatear_texto(texto: str) -> str:
    """Convierte la respuesta plana del chatbot en Markdown legible."""
    if not texto:
        return ""
    texto = acentuar(texto)
    texto = re.sub(r"entra a (https?://[^\s:]+)", r"entra al [formulario de solicitudes](\1)", texto)
    texto = re.sub(r"(?<!\()(https?://[^\s:)]+)", r"[\1](\1)", texto)
    salida = []
    for linea in (l.strip() for l in texto.split("\n")):
        if not linea:
            continue
        if linea.startswith("- "):
            m = re.match(r"- (\w+):\s*(.*)", linea)
            salida.append(f"- **{m.group(1)}** · {m.group(2)}" if m else linea)
        else:
            salida.append("\n" + _formatear_linea(linea) + "\n")
    return "\n".join(salida).replace("$", "\\$").strip()


def _fecha(s) -> str:
    try:
        a, m, d = str(s)[:10].split("-")
        return f"{int(d)} {MESES[int(m) - 1]} {a}"
    except Exception:
        return str(s) if s else "—"


def _tarjetas(pares) -> str:
    """pares = [(valor_html, etiqueta)]; el valor ya debe venir escapado."""
    celdas = "".join(f'<div class="ad-card"><div class="v">{v}</div><div class="l">{_e(l)}</div></div>'
                     for v, l in pares)
    return f'<div class="ad-cards">{celdas}</div>'


def _html(contenido: str) -> None:
    st.markdown(contenido, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Componentes de respuesta
# ---------------------------------------------------------------------------
def mostrar_ticket(t: dict) -> None:
    estado, explicacion = ESTADOS.get(t.get("estado"), (t.get("estado"), ""))
    encabezado = (f'<div class="ad-sec">Solicitud #{_e(t["id"])}'
                  f'<span class="ad-badge b-{_e(t.get("estado"))}">{_e(estado)}</span></div>'
                  f'<div class="ad-sub">{_e(acentuar(t.get("titulo") or ""))}</div>')
    vista = t.get("vista")
    if vista == "comentarios":
        comentarios = t.get("comentarios") or []
        filas = ""
        for c in comentarios:
            fecha, _, texto = c.partition(" - ")
            filas += f'<div class="ad-linea"><div class="f">{_e(_fecha(fecha))}</div><div>{_e(acentuar(texto))}</div></div>'
        _html(encabezado + (f'<div style="margin-top:10px">{filas}</div>' if filas else ""))
        if not comentarios:
            st.markdown("Todavía no hay comentarios del analista en esta solicitud.")
        st.caption("También puedo decirte su estatus o cómo se resolvió.")
    elif vista == "resolucion":
        _html(encabezado)
        if t.get("resolucion"):
            _html(f'<div class="ad-ok">✅ {_e(acentuar(t["resolucion"]))}</div>')
        else:
            st.markdown(f"Aún no tiene resolución: está **{estado.lower()}**. {explicacion}")
    else:
        _html(encabezado + _tarjetas([(_e(estado), "Estado"), (_e(t.get("asignado")), "Asignada a"),
                                      (_e(_fecha(t.get("actualizado"))), "Última actualización")]))
        st.markdown(f"{explicacion} Se registró el **{_fecha(t.get('alta'))}** como "
                    f"**{_md(acentuar(t.get('tipo_solicitud') or ''))}**.")
        st.caption("Pregúntame por sus comentarios o su resolución.")


def mostrar_lista(t: dict, maximo: int = 8) -> None:
    items = t.get("items") or []
    n = len(items)
    conteo = Counter(i["estado"] for i in items)
    st.markdown(f"Encontré **{n} solicitud{'es' if n != 1 else ''}** asociadas a **{_md(t.get('correo'))}**.")
    _html(_tarjetas([
        (str(n), "Solicitudes"),
        (str(conteo["New"] + conteo["Active"]), "En curso"),
        (str(conteo["Blocked"]), "En espera"),
        (str(conteo["Resolved"] + conteo["Closed"]), "Resueltas o cerradas"),
    ]))
    filas = "".join(
        f'<tr><td class="id">#{_e(i["id"])}</td><td>{_e(acentuar(i["titulo"]))}</td>'
        f'<td style="text-align:right"><span class="ad-badge b-{_e(i["estado"])}">'
        f'{_e(ESTADOS.get(i["estado"], (i["estado"],))[0])}</span></td></tr>'
        for i in items[:maximo])
    _html(f'<table class="ad-tabla">{filas}</table>')
    resto = f"Y {n - maximo} más. " if n > maximo else ""
    st.caption(f"{resto}Escribe el número de una solicitud para ver su detalle.")


def mostrar_imagen(a: dict) -> None:
    if a.get("dudosa"):
        alt = a.get("alternativas") or []
        opciones = " o ".join(f"**{CLASES.get(x['clase'], x['clase'])}** ({x['probabilidad']:.0%})" for x in alt[:2])
        st.markdown(f"Revisé tu captura, pero **no estoy seguro** de qué muestra. Podría ser {opciones}. "
                    "¿Me confirmas de qué se trata?")
        return
    prioridad = a.get("prioridad", "")
    _html('<div class="ad-sec">Análisis de tu captura</div>' + _tarjetas([
        (_e(CLASES.get(a["clase"], a["clase"])), "Lo que identifiqué"),
        (_e(acentuar(a.get("tipo", ""))), "Tipo sugerido"),
        (f'<span class="p-{_e(prioridad)}">{_e(prioridad)}</span>', "Prioridad sugerida"),
    ]))
    st.markdown(f"Para registrarla, incluye {_md(acentuar(a.get('pide', '')))}.")
    if a.get("advertencia"):
        quiere = INTENCIONES.get(a.get("intencion_texto"), "otra cosa")
        _html(f'<div class="ad-nota">⚠️ Tu mensaje parece ser para <b>{_e(quiere)}</b>, pero la captura muestra '
              f'<b>{_e(CLASES.get(a["clase"], a["clase"]).lower())}</b>. Verifica que adjuntaste la imagen correcta.</div>')
    if a.get("solicitud_relacionada"):
        st.markdown(f"📎 La agregaré como evidencia de la solicitud **#{a['solicitud_relacionada']}**.")


def mostrar_detalles(d: dict, con_texto: bool) -> None:
    partes = []
    if con_texto and d.get("intencion"):
        partes.append(f"Intención <code>{_e(d['intencion'])}</code> · confianza {float(d.get('confianza') or 0):.0%}")
    if d.get("clase_imagen"):
        top = ", ".join(f"{_e(x['clase'])} {x['probabilidad']:.0%}" for x in d.get("top3_imagen") or [])
        partes.append(f"Imagen <code>{_e(d['clase_imagen'])}</code> · confianza "
                      f"{float(d.get('confianza_imagen') or 0):.0%}" + (f" · top 3: {top}" if top else ""))
    partes.append(f"Capa del agente: {_e(d.get('capa', '-'))} · {float(d.get('latencia_ms') or 0) / 1000:.1f} s")
    with st.expander("Detalles del análisis"):
        _html('<div class="ad-tec">' + "<br>".join(partes) + "</div>")


def mostrar_usuario(msg: dict) -> None:
    texto = f'<div class="burbuja">{_e(msg["content"])}</div>' if msg.get("content") else ""
    imagen = (f'<img src="data:{_e(msg.get("mime") or "image/png")};base64,{msg["imagen_b64"]}">'
              if msg.get("imagen_b64") else "")
    _html(f'<div class="ad-user">{texto}{imagen}</div>')


def mostrar_asistente(msg: dict) -> None:
    _html('<div class="ad-bot"><div class="ad-logo">AD</div>Asistente AD</div>')
    if msg.get("error"):
        st.markdown(msg["error"])
        if msg.get("detalle"):
            with st.expander("Detalles del error"):
                _html(f'<div class="ad-tec">{_e(msg["detalle"])}</div>')
        return
    d = msg["datos"]
    mostrar_detalles(d, msg.get("con_texto", True))
    tarjeta = d.get("tarjeta")
    texto = d.get("texto", d.get("respuesta", ""))
    if tarjeta and tarjeta.get("tipo") == "ticket":
        mostrar_ticket(tarjeta)
    elif tarjeta and tarjeta.get("tipo") == "lista":
        mostrar_lista(tarjeta)
    elif texto:
        st.markdown(formatear_texto(texto))
    if d.get("analisis_imagen"):
        if tarjeta or texto:
            _html('<hr class="ad-hr">')
        mostrar_imagen(d["analisis_imagen"])
    elif not (tarjeta or texto):
        st.markdown("¿En qué te puedo ayudar?")


def llamar_api(texto: str, img_bytes: bytes | None, nombre: str | None, mime: str | None) -> dict:
    base = {"role": "assistant", "con_texto": bool(texto)}
    try:
        if img_bytes:
            r = requests.post(f"{API}/api/chat-imagen",
                              data={"mensaje": texto, "session_id": st.session_state.session_id},
                              files={"imagen": (nombre or "captura.png", img_bytes, mime or "image/png")},
                              timeout=90)
        else:
            r = requests.post(f"{API}/api/chat",
                              json={"mensaje": texto, "session_id": st.session_state.session_id}, timeout=60)
        if r.ok:
            return {**base, "datos": r.json()}
        try:
            detalle = r.json().get("detalle") or r.json().get("error")
        except Exception:
            detalle = r.text[:300]
        return {**base, "error": "No pude procesar tu mensaje. Intenta de nuevo en unos segundos.",
                "detalle": f"HTTP {r.status_code}: {detalle}"}
    except requests.exceptions.ConnectionError:
        return {**base, "error": "Estoy terminando de iniciar. Espera unos segundos y vuelve a intentarlo."}
    except requests.exceptions.Timeout:
        return {**base, "error": "La respuesta está tardando más de lo normal. Intenta de nuevo."}
    except Exception as exc:
        return {**base, "error": "Ocurrió un error inesperado.", "detalle": str(exc)}


# ---------------------------------------------------------------------------
# Estado de la sesión
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# AD_SIN_ADJUNTOS=1 desactiva el boton + (lo usan las pruebas con AppTest, que no lo soporta)
SOPORTA_ARCHIVOS = ("accept_file" in inspect.signature(st.chat_input).parameters
                    and not os.environ.get("AD_SIN_ADJUNTOS"))


@st.cache_data(show_spinner=False)
def _tickets_demo():
    """Tickets simulados de la base de conocimiento (5 de demostracion + muestra de los generados)."""
    import pandas as pd
    from base_conocimiento import cargar_base
    base = cargar_base()
    ids = sorted(i for i in base if i < 49000) + sorted(i for i in base if i >= 49000)[:10]
    filas = [{"ID": i, "Tipo": base[i]["tipo"], "Estado": base[i]["estado"],
              "Solicitante": base[i]["solicitante"]} for i in ids]
    generados = [i for i in base if i >= 49000]
    rango = (min(generados), max(generados)) if generados else None
    return pd.DataFrame(filas), len(base), rango


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
uploaded = None
with st.sidebar:
    _html('<div class="ad-top" style="border:none"><div class="ad-logo">AD</div>'
          '<div class="nombre">Asistente AD</div></div>')
    if st.button("＋  Nueva conversación", key="nueva"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.markdown("**Tickets de prueba**")
    try:
        df_demo, total, rango = _tickets_demo()
        st.caption(f"La app usa {total} tickets simulados (no datos productivos). "
                   + (f"IDs válidos: 48120, 48213, 48250, 48301, 48333 y del {rango[0]} al {rango[1]}."
                      if rango else ""))
        with st.expander("Ver ejemplos"):
            st.dataframe(df_demo, hide_index=True)
    except Exception as exc:
        st.caption(f"No se pudo cargar la lista de tickets: {exc}")

    if SOPORTA_ARCHIVOS:
        st.caption("Para adjuntar una captura usa el botón ＋ del cuadro de mensaje.")
    else:
        st.markdown("**Adjuntar captura**")
        uploaded = st.file_uploader("Captura (PNG/JPG)", type=["png", "jpg", "jpeg"],
                                    label_visibility="collapsed")
        if uploaded:
            st.caption("Se enviará junto con tu próximo mensaje.")

    st.markdown("**Monitoreo**")
    try:
        r = requests.get(f"{API}/api/metricas", timeout=2)
        if r.ok:
            m = r.json()
            st.caption(f"{m.get('total_turnos', 0)} turnos · {m.get('sesiones_activas', 0)} sesiones · "
                       f"{m.get('latencia_media_ms') or 0:.0f} ms de latencia media · "
                       f"{m.get('turnos_con_imagen', 0)} con imagen")
            top = m.get("top_intenciones") or {}
            if top:
                st.caption("Intenciones más frecuentes: " + ", ".join(f"{k} ({v})" for k, v in top.items()))
    except Exception:
        st.caption("La API está iniciando…")
    st.caption(f"API REST: localhost:5001 · sesión {st.session_state.session_id[:8]}")

# ---------------------------------------------------------------------------
# Entrada del usuario (se lee antes de dibujar el historial)
# ---------------------------------------------------------------------------
MARCADOR = "Pregunta por tu solicitud o adjunta una captura…"
if SOPORTA_ARCHIVOS:
    entrada = st.chat_input(MARCADOR, accept_file=True, file_type=["png", "jpg", "jpeg"])
else:
    entrada = st.chat_input(MARCADOR)

texto_usuario, archivo = "", None
if entrada is not None:
    if SOPORTA_ARCHIVOS:
        texto_usuario = (entrada.text or "").strip()
        archivo = entrada.files[0] if entrada.files else None
    else:
        texto_usuario, archivo = str(entrada).strip(), uploaded
elif st.session_state.get("pendiente"):
    texto_usuario = st.session_state.pop("pendiente")

img_bytes = archivo.getvalue() if archivo is not None else None
mime = (getattr(archivo, "type", None) or "image/png") if archivo is not None else None
hay_entrada = bool(texto_usuario or img_bytes)
if hay_entrada:
    st.session_state.messages.append({
        "role": "user", "content": texto_usuario, "mime": mime,
        "imagen_b64": base64.b64encode(img_bytes).decode() if img_bytes else None,
    })

# ---------------------------------------------------------------------------
# Área principal
# ---------------------------------------------------------------------------
_html('<div class="ad-top"><div class="ad-logo">AD</div><div class="nombre">Asistente del Área de '
      'Administración de Datos</div><span class="pill">Datos simulados</span></div>')

if not st.session_state.messages:
    _html('<div class="ad-hero"><h1>Hola, ¿en qué te ayudo hoy?</h1>'
          '<p>Consulta tus solicitudes o adjunta una captura con el botón ＋ y te digo cómo registrarla.</p></div>')
    columnas = st.columns(2)
    for i, (titulo, ejemplo) in enumerate(SUGERENCIAS):
        if columnas[i % 2].button(f"**{titulo}**\n\n{ejemplo}", key=f"sugerencia_{i}"):
            st.session_state.pendiente = ejemplo
            st.rerun()

for msg in st.session_state.messages:
    if msg["role"] == "user":
        mostrar_usuario(msg)
    else:
        mostrar_asistente(msg)

if hay_entrada:
    _html('<div class="ad-bot"><div class="ad-logo">AD</div>Asistente AD</div>')
    with st.spinner("Analizando tu solicitud…"):
        respuesta = llamar_api(texto_usuario, img_bytes, getattr(archivo, "name", None), mime)
    st.session_state.messages.append(respuesta)
    st.rerun()

if st.session_state.messages:
    _html('<div class="ad-pie">Respuestas generadas con modelos de IA sobre datos simulados. '
          'Verifica siempre con el equipo de Administración de Datos.</div>')
