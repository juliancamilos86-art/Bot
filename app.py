import os
import requests
import psycopg2
import gradio as gr
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
import uvicorn

# ─────────────────────────────────────────
# CONFIGURACIÓN GENERAL
# ─────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN")
API_URL  = "https://router.huggingface.co/v1/chat/completions"
MODEL    = "meta-llama/Llama-3.1-8B-Instruct"

DATABASE_URL = os.environ.get("DATABASE_URL")

HF_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria, "
    "desarrollado por Julian Camilo Quintero Martinez como proyecto tecnológico institucional. "
    "Responde SIEMPRE en español, con claridad profesional, precisión técnica y enfoque ejecutivo. "
    "Especialízate en finanzas corporativas, contabilidad, inversiones y economía. "
    "Máximo 3 párrafos por respuesta."
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON
# ─────────────────────────────────────────

def get_db_connection():
    return psycopg2.connect(DATABASE_URL)

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id SERIAL PRIMARY KEY,
            user_id TEXT,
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
# FUNCIÓN CENTRAL IA
# ─────────────────────────────────────────

def ask_llm(message: str, history: list) -> str:

    if not message or not message.strip():
        return "Por favor, escribe una pregunta financiera."

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Últimos 4 intercambios
        for user_msg, bot_msg in history[-4:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

        messages.append({"role": "user", "content": message})

        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.6,
            "stream": False
        }

        response = requests.post(
            API_URL,
            headers=HF_HEADERS,
            json=payload,
            timeout=60
        )

        if response.status_code != 200:
            return "Actualmente el servicio de IA presenta intermitencia. Intente nuevamente en unos minutos."

        data = response.json()
        return data["choices"][0]["message"]["content"].strip()

    except Exception:
        return "Se produjo un error interno al procesar la consulta."

# ─────────────────────────────────────────
# FASTAPI
# ─────────────────────────────────────────

app = FastAPI(title="Asistente Financiero Institucional Uniagraria")

@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):
    form = await request.form()
    incoming_msg = form.get("Body", "").strip()
    sender = form.get("From", "unknown")

    # Obtener historial
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT user_message, bot_response
        FROM chat_history
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT 4
    """, (sender,))
    rows = cur.fetchall()
    history = [(row[0], row[1]) for row in reversed(rows)]

    answer = ask_llm(incoming_msg, history)

    # Guardar conversación
    cur.execute("""
        INSERT INTO chat_history (user_id, user_message, bot_response)
        VALUES (%s, %s, %s)
    """, (sender, incoming_msg, answer))

    conn.commit()
    cur.close()
    conn.close()

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
<Message>{answer}</Message>
</Response>"""

    return Response(content=twiml, media_type="text/xml")


@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")


# ─────────────────────────────────────────
# INTERFAZ GRADIO PREMIUM
# ─────────────────────────────────────────

def gradio_respond(message, image, chat_history):

    if not message or not message.strip():
        return "", None, chat_history

    answer = ask_llm(message, chat_history)
    chat_history.append((message, answer))

    return "", None, chat_history


custom_css = """
body {
    background: linear-gradient(135deg, #0f3d2e, #145a32);
}
.gradio-container {
    max-width: 1000px !important;
    margin: auto !important;
}
"""

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(),
    css=custom_css
) as demo:

    gr.Markdown("""
    # 💰 Asistente Financiero Institucional Uniagraria
    ### Desarrollado por Julian Camilo Quintero Martinez
    """)

    chatbot = gr.Chatbot(height=450)

    with gr.Row():
        msg = gr.Textbox(
            label="Tu consulta financiera",
            placeholder="Ej: ¿Qué es el EBITDA?",
            scale=4
        )
        image = gr.Image(type="filepath", label="Adjuntar imagen (opcional)", scale=2)
        send_btn = gr.Button("Enviar", variant="primary", scale=1)

    clear = gr.Button("🗑️ Limpiar conversación")

    msg.submit(gradio_respond, [msg, image, chatbot], [msg, image, chatbot])
    send_btn.click(gradio_respond, [msg, image, chatbot], [msg, image, chatbot])
    clear.click(lambda: [], None, chatbot)

# Montar Gradio en FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE RENDER
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
