"""
Agente Híbrido - Proyecto Final.

Arquitectura híbrida:
  Capa reactiva  : detecta patrones inmediatos (saludos simples, ID solo, petición de ayuda)
                   y los marca para que el deliberativo priorice la respuesta correctamente.
  Capa deliberativa: coordina el clasificador NLP (SVM + TF-IDF), el clasificador visual
                   (EfficientNet-B0) y el gestor de diálogo (contexto, intención pendiente,
                   fallback) para construir respuestas complejas y mantener el estado de cada
                   sesión de usuario.

El agente registra cada interacción (timestamp, intención, confianza, latencia) y expone
métricas de monitoreo a través de la API REST.
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Modelos de datos
# ---------------------------------------------------------------------------
@dataclass
class Turno:
    ts: str
    session_id: str
    mensaje: str
    tiene_imagen: bool
    intencion: str
    confianza: float
    clase_imagen: Optional[str]
    confianza_imagen: Optional[float]
    respuesta: str
    latencia_ms: float
    capa: str  # "reactiva" | "deliberativa"


@dataclass
class Sesion:
    id: str
    creada: str = field(default_factory=lambda: datetime.now().isoformat())
    asistente: object = field(default=None, init=False)
    turnos: list[Turno] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Patrones de la capa reactiva
# ---------------------------------------------------------------------------
_PATRON_REACTIVO = re.compile(
    r"^(hola|buenas|hey|saludos|buenos dias|buenas tardes|buenas noches"
    r"|adios|bye|salir|hasta luego|chao"
    r"|gracias|ok|perfecto|excelente|de nada"
    r"|ayuda|menu|opciones|que puedes hacer)$",
    re.IGNORECASE,
)
_PATRON_SOLO_ID = re.compile(r"^#?\d{4,6}$")


# ---------------------------------------------------------------------------
# Agente principal
# ---------------------------------------------------------------------------
class AgenteHibrido:
    """Coordina los tres componentes: chatbot (NLP), clasificador visual y gestor de diálogo."""

    def __init__(self) -> None:
        self._sesiones: dict[str, Sesion] = {}
        self._log: list[Turno] = []
        self._lock = threading.Lock()

    # -- gestión de sesiones --------------------------------------------------
    def _obtener_sesion(self, session_id: str) -> Sesion:
        if session_id not in self._sesiones:
            self._sesiones[session_id] = Sesion(id=session_id)
        sesion = self._sesiones[session_id]
        # Inicializa el asistente multimodal una vez por sesión
        if sesion.asistente is None:
            from asistente_multimodal import AsistenteMultimodal
            sesion.asistente = AsistenteMultimodal()
        return sesion

    # -- capa reactiva ---------------------------------------------------------
    def _es_reactivo(self, mensaje: str) -> bool:
        """Detecta si el mensaje es un patrón simple que puede tratarse sin imagen."""
        txt = mensaje.strip()
        return bool(_PATRON_REACTIVO.match(txt) or _PATRON_SOLO_ID.match(txt))

    # -- interfaz pública -----------------------------------------------------
    def procesar(
        self,
        session_id: str,
        mensaje: str,
        imagen_bytes: Optional[bytes] = None,
    ) -> dict:
        """Procesa un turno y devuelve un dict con la respuesta y metadatos."""
        t0 = time.perf_counter()

        with self._lock:
            sesion = self._obtener_sesion(session_id)

        bot = sesion.asistente

        # -- capa reactiva: determinar si es simple --------------------------
        capa = "reactiva" if self._es_reactivo(mensaje) and imagen_bytes is None else "deliberativa"

        # -- guardar imagen en archivo temporal si llega -------------------
        tmp_path: Optional[Path] = None
        if imagen_bytes:
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            tmp_path = Path(tmp)
            tmp_path.write_bytes(imagen_bytes)

        # -- capa deliberativa: llama al asistente multimodal --------------
        try:
            if tmp_path:
                respuesta = bot.responder(mensaje, tmp_path)
            else:
                respuesta = bot.responder(mensaje)
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        intencion = getattr(bot, "ultima_intencion", "desconocida")
        confianza = float(getattr(bot, "ultimo_score", 0.0))
        analisis = getattr(bot, "ultimo_analisis", None)
        borrador = getattr(bot, "borrador", None)
        clase_img = analisis.get("clase") if analisis else None
        conf_img = float(analisis.get("probabilidad", 0)) if analisis else None
        top3_img = analisis.get("top3") if analisis else None

        latencia = round((time.perf_counter() - t0) * 1000, 1)

        turno = Turno(
            ts=datetime.now().isoformat(),
            session_id=session_id,
            mensaje=mensaje,
            tiene_imagen=imagen_bytes is not None,
            intencion=intencion,
            confianza=confianza,
            clase_imagen=clase_img,
            confianza_imagen=conf_img,
            respuesta=respuesta,
            latencia_ms=latencia,
            capa=capa,
        )
        with self._lock:
            sesion.turnos.append(turno)
            self._log.append(turno)

        return {
            "respuesta": respuesta,
            "intencion": intencion,
            "confianza": round(confianza, 3),
            "clase_imagen": clase_img,
            "confianza_imagen": round(conf_img, 3) if conf_img else None,
            "top3_imagen": [
                {"clase": c, "probabilidad": round(float(p), 3)} for c, p in (top3_img or [])
            ],
            "latencia_ms": latencia,
            "capa": capa,
            "borrador": borrador,
            "session_id": session_id,
        }

    def metricas(self) -> dict:
        """Métricas de monitoreo para el panel de la app."""
        log = self._log
        if not log:
            return {"total_turnos": 0, "sesiones_activas": 0, "latencia_media_ms": 0,
                    "latencia_max_ms": 0, "turnos_con_imagen": 0, "top_intenciones": {}}
        latencias = [t.latencia_ms for t in log]
        return {
            "total_turnos": len(log),
            "sesiones_activas": len(self._sesiones),
            "latencia_media_ms": round(sum(latencias) / len(latencias), 1),
            "latencia_max_ms": max(latencias),
            "turnos_con_imagen": sum(1 for t in log if t.tiene_imagen),
            "top_intenciones": dict(Counter(t.intencion for t in log).most_common(5)),
        }

    def historial(self, session_id: str) -> list[dict]:
        """Devuelve el historial de una sesión como lista de dicts."""
        sesion = self._sesiones.get(session_id)
        if not sesion:
            return []
        return [
            {"role": "user" if i % 2 == 0 else "assistant",
             "content": t.mensaje if i % 2 == 0 else t.respuesta,
             "meta": {"intencion": t.intencion, "confianza": t.confianza,
                      "clase_imagen": t.clase_imagen, "latencia_ms": t.latencia_ms}}
            for i, t in enumerate(sesion.turnos)
        ]


# ---------------------------------------------------------------------------
# Singleton global (compartido entre hilos de Flask y Streamlit)
# ---------------------------------------------------------------------------
_agente: Optional[AgenteHibrido] = None
_agente_lock = threading.Lock()


def get_agente() -> AgenteHibrido:
    global _agente
    if _agente is None:
        with _agente_lock:
            if _agente is None:
                _agente = AgenteHibrido()
    return _agente
