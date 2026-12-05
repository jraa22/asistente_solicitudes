"""
API REST (Flask) - Proyecto Final.

Endpoints:
  GET  /api/health            Estado del servicio y versión.
  GET  /api/metricas          Métricas de uso (turnos, latencia, sesiones).
  POST /api/chat              Procesa un mensaje de texto.
                              Body JSON: {"mensaje": str, "session_id": str (opcional)}
  POST /api/chat-imagen       Procesa texto + imagen.
                              Form-data: mensaje (str), session_id (str), imagen (file)
  GET  /api/historial/<sid>   Historial de una sesión.

El agente se mantiene como singleton: todas las sesiones y los modelos se cargan
una única vez en el proceso y se comparten entre las peticiones.
"""
from __future__ import annotations

import threading
import uuid

from flask import Flask, jsonify, request

from agente import get_agente

app = Flask(__name__)
_lock = threading.Lock()  # serializa el acceso al agente por seguridad


@app.errorhandler(Exception)
def _error_interno(exc):
    """Devuelve errores como JSON (la interfaz muestra un mensaje amigable)."""
    app.logger.exception("Error no controlado en la API")
    return jsonify({"error": "Error interno al procesar la solicitud", "detalle": str(exc)}), 500


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "servicio": "Asistente del Área de Administración de Datos",
        "version": "3.0 - Proyecto Final",
    })


@app.route("/api/metricas", methods=["GET"])
def metricas():
    return jsonify(get_agente().metricas())


@app.route("/api/chat", methods=["POST"])
def chat():
    datos = request.get_json(silent=True) or {}
    mensaje = str(datos.get("mensaje", "")).strip()
    session_id = str(datos.get("session_id") or uuid.uuid4())
    if not mensaje:
        return jsonify({"error": "El campo 'mensaje' es requerido"}), 400
    with _lock:
        resultado = get_agente().procesar(session_id, mensaje)
    return jsonify(resultado)


@app.route("/api/chat-imagen", methods=["POST"])
def chat_imagen():
    mensaje = (request.form.get("mensaje") or "").strip()
    session_id = str(request.form.get("session_id") or uuid.uuid4())
    imagen_bytes = None
    if "imagen" in request.files:
        imagen_bytes = request.files["imagen"].read() or None
    if not mensaje and not imagen_bytes:
        return jsonify({"error": "Se requiere 'mensaje' y/o 'imagen'"}), 400
    with _lock:
        resultado = get_agente().procesar(session_id, mensaje, imagen_bytes)
    return jsonify(resultado)


@app.route("/api/historial/<session_id>", methods=["GET"])
def historial(session_id: str):
    return jsonify(get_agente().historial(session_id))


# ---------------------------------------------------------------------------
# Inicio en hilo de fondo
# ---------------------------------------------------------------------------
_flask_thread: threading.Thread | None = None
_flask_lock = threading.Lock()


def iniciar_flask(port: int = 5001) -> None:
    """Lanza el servidor Flask en un hilo daemon (no bloquea el hilo principal)."""
    global _flask_thread
    with _flask_lock:
        if _flask_thread is not None and _flask_thread.is_alive():
            return  # ya está corriendo
        _flask_thread = threading.Thread(
            target=lambda: app.run(
                host="0.0.0.0", port=port, debug=False, use_reloader=False
            ),
            daemon=True,
            name="flask-api",
        )
        _flask_thread.start()
        from agente import precargar_modelos
        precargar_modelos()   # carga los modelos en segundo plano al arrancar


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
