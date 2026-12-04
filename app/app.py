"""
Interfaz web (Streamlit) - Proyecto Final.

Arranque:
  1. Inicia la API Flask (puerto 5001) en un hilo de fondo.
  2. Presenta el chat con soporte de texto e imagen.
  3. Muestra metadatos de cada turno (intención, confianza, clase visual, latencia).
  4. Panel lateral con instrucciones, carga de imagen y métricas de monitoreo.
"""
from __future__ import annotations

import threading
import time
import uuid

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuración de página (debe ser lo primero)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Asistente – Adm. de Datos",
    page_icon="🤖",
    layout="wide",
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
# Estado de la sesión de Streamlit
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []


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
with st.sidebar:
    st.title("🤖 Asistente AD")
    st.caption("Administración de Datos · Proyecto Final")
    st.divider()

    st.markdown("### ¿En qué te ayudo?")
    st.markdown("""
- 🔍 Estatus de tu solicitud
- 💬 Comentarios del analista
- ✅ Resolución de tu ticket
- 📋 Llenado del formulario
- ⚡ ETL, sábanas, incidencias, accesos
- 🖼️ Análisis de capturas de pantalla
    """)
    st.divider()

    st.markdown("### 🎫 Tickets de prueba")
    try:
        df_demo, total, rango = _tickets_demo()
        st.caption(
            f"La app usa {total} tickets simulados (no datos productivos). "
            + (f"IDs válidos: 48120, 48213, 48250, 48301, 48333 y del {rango[0]} al {rango[1]}." if rango else "")
        )
        with st.expander("Ver ejemplos", expanded=False):
            st.dataframe(df_demo, hide_index=True, use_container_width=True)
            st.caption("Prueba: 'estatus 48213', 'comentarios 48333' o "
                       "'mi correo es maria.lopez@empresa.com'.")
    except Exception as exc:
        st.caption(f"No se pudo cargar la lista de tickets: {exc}")
    st.divider()

    st.markdown("### 📎 Adjuntar imagen")
    uploaded = st.file_uploader(
        "Sube una captura de pantalla (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )
    if uploaded:
        st.image(uploaded, caption="Imagen adjunta", use_container_width=True)
        st.caption("ℹ️ Se enviará junto con tu próximo mensaje.")

    st.divider()
    if st.button("🗑️ Nueva conversación", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    # Métricas de monitoreo
    st.divider()
    st.markdown("### 📊 Monitoreo")
    try:
        r = requests.get(f"{API}/api/metricas", timeout=2)
        if r.ok:
            m = r.json()
            col1, col2 = st.columns(2)
            col1.metric("Turnos", m.get("total_turnos", 0))
            col2.metric("Sesiones", m.get("sesiones_activas", 0))
            lat = m.get("latencia_media_ms")
            st.metric("Latencia media", f"{lat} ms" if lat else "-")
            top = m.get("top_intenciones", {})
            if top:
                st.caption("Top intenciones:")
                for k, v in top.items():
                    st.caption(f"  {k}: {v}")
    except Exception:
        st.caption("API iniciando...")

    st.divider()
    st.caption("API REST en http://localhost:5001")
    st.caption(f"Sesión: `{st.session_state.session_id[:8]}...`")

# ---------------------------------------------------------------------------
# Área principal de chat
# ---------------------------------------------------------------------------
st.title("💬 Asistente del Área de Administración de Datos")
st.caption(
    "Consulta el estatus de tus solicitudes, pide orientación para llenar el formulario "
    "o adjunta una captura de pantalla para que el asistente la analice."
)

# Muestra historial
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("imagen_b64"):
            import base64, io
            from PIL import Image
            datos = base64.b64decode(msg["imagen_b64"])
            st.image(Image.open(io.BytesIO(datos)), width=240)
        if msg.get("meta") and msg["role"] == "assistant":
            meta = msg["meta"]
            with st.expander("🔍 Detalle del análisis", expanded=False):
                c1, c2 = st.columns(2)
                c1.metric("Intención", meta.get("intencion", "-"))
                conf = meta.get("confianza", 0)
                c1.metric("Confianza NLP", f"{conf:.0%}" if conf else "-")
                if meta.get("clase_imagen"):
                    c2.metric("Clase visual", meta["clase_imagen"])
                    cv = meta.get("confianza_imagen", 0)
                    c2.metric("Confianza visual", f"{cv:.0%}" if cv else "-")
                st.caption(
                    f"⚡ {meta.get('latencia_ms', '-')} ms · "
                    f"Capa: {meta.get('capa', '-')}"
                )

# Input
prompt = st.chat_input(
    "Escribe tu mensaje (ej. 'estatus de la 48213', 'como lleno el formulario'…)"
)

if prompt:
    # --- Muestra el mensaje del usuario ---
    img_b64 = None
    if uploaded:
        import base64
        uploaded.seek(0)
        img_b64 = base64.b64encode(uploaded.read()).decode()

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "imagen_b64": img_b64,
    })
    with st.chat_message("user"):
        st.markdown(prompt)
        if img_b64:
            import base64, io
            from PIL import Image
            datos = base64.b64decode(img_b64)
            st.image(Image.open(io.BytesIO(datos)), width=200)

    # --- Llama a la API Flask ---
    with st.chat_message("assistant"):
        with st.spinner("🧠 Procesando..."):
            try:
                if img_b64:
                    import base64
                    uploaded.seek(0)
                    resp = requests.post(
                        f"{API}/api/chat-imagen",
                        data={
                            "mensaje": prompt,
                            "session_id": st.session_state.session_id,
                        },
                        files={"imagen": (uploaded.name, base64.b64decode(img_b64), "image/png")},
                        timeout=60,
                    )
                else:
                    resp = requests.post(
                        f"{API}/api/chat",
                        json={
                            "mensaje": prompt,
                            "session_id": st.session_state.session_id,
                        },
                        timeout=60,
                    )

                if resp.ok:
                    datos = resp.json()
                    respuesta = datos.get("respuesta", "Sin respuesta.")
                    st.markdown(respuesta)

                    # Metadatos del análisis
                    with st.expander("🔍 Detalle del análisis", expanded=True):
                        c1, c2 = st.columns(2)
                        c1.metric("Intención detectada", datos.get("intencion", "-"))
                        conf = datos.get("confianza", 0)
                        c1.metric("Confianza NLP", f"{conf:.0%}" if conf else "-")
                        if datos.get("clase_imagen"):
                            c2.metric("Clase visual", datos["clase_imagen"])
                            cv = datos.get("confianza_imagen", 0)
                            c2.metric("Confianza visual", f"{cv:.0%}" if cv else "-")
                            top3 = datos.get("top3_imagen", [])
                            if top3:
                                st.caption("Top 3 clases: " + ", ".join(
                                    f"{t['clase']} ({t['probabilidad']:.0%})" for t in top3
                                ))
                        st.caption(
                            f"⚡ {datos.get('latencia_ms', '-')} ms · "
                            f"Capa del agente: {datos.get('capa', '-')}"
                        )

                    # Borrador de solicitud
                    if datos.get("borrador"):
                        b = datos["borrador"]
                        with st.expander("📝 Borrador de solicitud sugerido", expanded=True):
                            st.info(
                                f"**Tipo sugerido:** {b.get('tipo_sugerido', '-')}  \n"
                                f"**Prioridad:** {b.get('prioridad_sugerida', '-')}  \n"
                                f"**Evidencia:** {b.get('evidencia', '-')}  \n"
                                f"**Confianza:** {b.get('confianza', 0):.0%}"
                            )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": respuesta,
                        "meta": datos,
                    })

                else:
                    err = f"Error en la API ({resp.status_code}): {resp.text[:200]}"
                    st.error(err)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": err,
                    })

            except requests.exceptions.ConnectionError:
                msg_err = "La API aún está iniciando. Espera unos segundos e intenta de nuevo."
                st.warning(msg_err)
                st.session_state.messages.append({"role": "assistant", "content": msg_err})
            except Exception as exc:
                msg_err = f"Error inesperado: {exc}"
                st.error(msg_err)
                st.session_state.messages.append({"role": "assistant", "content": msg_err})
