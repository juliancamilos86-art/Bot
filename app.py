import os
import requests
import psycopg2
import gradio as gr
from datetime import datetime
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn

# ─────────────────────────────────────────
# CONFIGURACIÓN SEGURA
# ─────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN")
DATABASE_URL = os.environ.get("DATABASE_URL")

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

if not HF_TOKEN:
    raise Exception("HF_TOKEN no configurado en variables de entorno.")

if not DATABASE_URL:
    raise Exception("DATABASE_URL no configurado.")

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = """
Eres el Asistente Financiero Institucional de Uniagraria,
desarrollado por Julian Camilo Quintero Martinez como proyecto tecnológico institucional.

Responde SIEMPRE en español.
Tono ejecutivo, técnico y profesional.
Especialista en:
- Finanzas corporativas
- Contabilidad
- Evaluación de proyectos
- Inversiones
- Economía aplicada

Máximo 3 párrafos por respuesta.
"""

# ─────────────────────────────────────────
# BASE DE DATOS
# ─────────────────────────────────────────

def db():
    return psycopg2.connect(DATABASE_URL)

def init_db():
    conn = db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id SERIAL PRIMARY KEY,
            user_id TEXT,
            channel TEXT,
            user_message TEXT,
            bot_response TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()

init_db()

# ─────────────────────────────────────────
# MOTOR IA
# ─────────────────────────────────────────

def ask_llm(message, history):

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for u, b in history[-4:]:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": b})

    messages.append({"role": "user", "content": message})

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 500,
        "temperature": 0.6
    }

    try:
        r = requests.post(API_URL, headers=HEADERS, json=payload, timeout=60)

        if r.status_code != 200:
            return "El servicio de inteligencia artificial presenta intermitencia temporal."

        return r.json()["choices"][0]["message"]["content"].strip()

    except:
        return "Se produjo un error interno en el procesamiento."

# ─────────────────────────────────────────
# FASTAPI CORE
# ─────────────────────────────────────────

app = FastAPI(title="Asistente Financiero Institucional Uniagraria")

# Webhook WhatsApp
@app.post("/whatsapp")
async def whatsapp(request: Request):

    form = await request.form()
    msg = form.get("Body", "")
    sender = form.get("From", "unknown")

    conn = db()
    cur = conn.cursor()

    cur.execute("""
        SELECT user_message, bot_response
        FROM chat_history
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT 4
    """, (sender,))
    rows = cur.fetchall()

    history = [(r[0], r[1]) for r in reversed(rows)]
    answer = ask_llm(msg, history)

    cur.execute("""
        INSERT INTO chat_history (user_id, channel, user_message, bot_response)
        VALUES (%s, %s, %s, %s)
    """, (sender, "whatsapp", msg, answer))

    conn.commit()
    cur.close()
    conn.close()

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response><Message>{answer}</Message></Response>"""

    return Response(content=xml, media_type="text/xml")

# Health Check
@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")

# Métricas administrativas
@app.get("/admin/metrics")
async def metrics():

    conn = db()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM chat_history")
    total_messages = cur.fetchone()[0]

    cur.execute("""
        SELECT channel, COUNT(*)
        FROM chat_history
        GROUP BY channel
    """)
    channels = cur.fetchall()

    cur.close()
    conn.close()

    return JSONResponse({
        "total_messages": total_messages,
        "by_channel": {c[0]: c[1] for c in channels}
    })

# ─────────────────────────────────────────
# INTERFAZ GRADIO INSTITUCIONAL
# ─────────────────────────────────────────

def gradio_chat(message, chat_history):

    if not message:
        return "", chat_history

    history = chat_history or []
    answer = ask_llm(message, history)

    history.append((message, answer))

    conn = db()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO chat_history (user_id, channel, user_message, bot_response)
        VALUES (%s, %s, %s, %s)
    """, ("web_user", "web", message, answer))
    conn.commit()
    cur.close()
    conn.close()

    return "", history

css = """
body { background: linear-gradient(135deg,#0f3d2e,#145a32); }
.gradio-container { max-width: 1100px !important; margin:auto; }
"""

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(),
    css=css
) as demo:

    gr.Markdown("""
    # 💰 Asistente Financiero Institucional Uniagraria
    ### Desarrollado por Julian Camilo Quintero Martinez
    """)

    chatbot = gr.Chatbot(height=500)

    with gr.Row():
        msg = gr.Textbox(
            label="Consulta financiera",
            placeholder="Ej: ¿Cómo se calcula el WACC?",
            scale=5
        )
        send = gr.Button("Enviar", variant="primary")

    clear = gr.Button("🗑️ Limpiar conversación")

    msg.submit(gradio_chat, [msg, chatbot], [msg, chatbot])
    send.click(gradio_chat, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
