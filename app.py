import gradio as gr
import requests
import os
import psycopg2
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn

# ─────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN")
DATABASE_URL = os.environ.get("DATABASE_URL")

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

HF_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria, "
    "desarrollado por Julian Camilo Quintero Martinez como proyecto tecnológico institucional. "
    "Responde SIEMPRE en español tambien en cualquier idioma si te preguntan , de forma ejecutiva, clara y profesional. "
    "Especialízate en finanzas corporativas, inversiones, economía y contabilidad, asi como tambien en matematicas programacion eres experto en todo. "
    "Máximo 3 párrafos por respuesta."
)

whatsapp_histories = {}

# ─────────────────────────────────────────
# BASE DE DATOS NEON
# ─────────────────────────────────────────

def get_db_connection():
    return psycopg2.connect(
        DATABASE_URL,
        sslmode="require"
    )

def init_db():
    conn = get_db_connection()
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
# FUNCIÓN IA
# ─────────────────────────────────────────

def ask_llm(message: str, history: list) -> str:

    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for user_msg, bot_msg in history[-4:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

        messages.append({"role": "user", "content": message})

        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.7,
            "stream": False
        }

        resp = requests.post(API_URL, headers=HF_HEADERS, json=payload, timeout=60)

        if resp.status_code == 503:
            return "⏳ Modelo cargándose. Espera 20 segundos e intenta de nuevo."
        if resp.status_code == 401:
            return "❌ Token inválido."
        if resp.status_code == 429:
            return "⚠️ Límite alcanzado. Espera un momento."
        if resp.status_code != 200:
            return f"Error {resp.status_code}"

        return resp.json()["choices"][0]["message"]["content"].strip()

    except Exception as e:
        return f"Error interno: {str(e)}"


# ─────────────────────────────────────────
# FASTAPI
# ─────────────────────────────────────────

app = FastAPI(title="Asistente Financiero Institucional Uniagraria")

@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):

    form = await request.form()
    incoming_msg = form.get("Body", "").strip()
    sender = form.get("From", "unknown")

    history = whatsapp_histories.get(sender, [])
    answer = ask_llm(incoming_msg, history)

    history.append((incoming_msg, answer))
    whatsapp_histories[sender] = history[-10:]

    # Guardar en DB
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO chat_history (user_id, channel, user_message, bot_response)
            VALUES (%s, %s, %s, %s)
        """, (sender, "whatsapp", incoming_msg, answer))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print("DB error:", e)

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response><Message>{answer}</Message></Response>"""

    return Response(content=twiml, media_type="text/xml")

@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")

@app.get("/admin/metrics")
async def metrics():

    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM chat_history")
    total = cur.fetchone()[0]

    cur.execute("SELECT channel, COUNT(*) FROM chat_history GROUP BY channel")
    rows = cur.fetchall()

    cur.close()
    conn.close()

    return JSONResponse({
        "total_messages": total,
        "by_channel": {r[0]: r[1] for r in rows}
    })


# ─────────────────────────────────────────
# GRADIO INTERFAZ PROFESIONAL
# ─────────────────────────────────────────

def gradio_respond(message, chat_history, image):

    if not message and image is None:
        return "", chat_history

    history = chat_history or []

    if image is not None:
        message = f"{message}\n\n[Usuario adjuntó una imagen para análisis financiero.]"

    answer = ask_llm(message, history)
    history.append((message, answer))

    # Guardar en DB
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO chat_history (user_id, channel, user_message, bot_response)
            VALUES (%s, %s, %s, %s)
        """, ("web_user", "web", message, answer))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print("DB error:", e)

    return "", history


custom_css = """
body {
    background: linear-gradient(135deg,#0f3d2e,#145a32);
    font-family: Arial, sans-serif;
}
.gradio-container {
    max-width: 1100px !important;
    margin: auto;
}
footer {visibility: hidden;}
"""

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(primary_hue="green"),
    css=custom_css
) as demo:

    gr.Markdown("""
    # 💰 Asistente Financiero Institucional Uniagraria  
    ### Sistema Inteligente de Consultoría Financiera  
    #### Desarrollado por Julian Camilo Quintero Martinez
    ---
    """)

    chatbot = gr.Chatbot(height=450)

    msg = gr.Textbox(
        label="Consulta Financiera",
        placeholder="Ej: ¿Cómo se calcula el WACC? ¿Qué es el ROI?"
    )

    image = gr.Image(
        label="Adjuntar imagen (opcional)",
        type="numpy",
        height=200
    )

    with gr.Row():
        send_btn = gr.Button("Enviar Consulta", variant="primary")
        clear = gr.Button("🗑️ Limpiar conversación")

    msg.submit(gradio_respond, [msg, chatbot, image], [msg, chatbot])
    send_btn.click(gradio_respond, [msg, chatbot, image], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

    gr.Markdown("🟢 Sistema activo | Base de datos en la nube | IA operativa")

app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print(f"🚀 Servidor en puerto {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
