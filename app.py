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

if not HF_TOKEN:
    raise Exception("HF_TOKEN no configurado en Render")

if not DATABASE_URL:
    raise Exception("DATABASE_URL no configurado en Render")

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

HF_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria, "
    "desarrollado por Julian Camilo Quintero Martinez como proyecto tecnológico institucional. "
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional. y en cualquier idioma si te lo piden  "
    "Especialízate en finanzas corporativas, inversiones, economía y contabilidad. "
    "Debes usar el historial de conversación como memoria válida del usuario durante esta sesión. "
    "Si el usuario proporciona información como códigos o datos propios, puedes recordarlos dentro de la conversación. "
    "Nunca inventes saldos bancarios ni datos financieros reales. "
    "Máximo 3 párrafos por respuesta."
)
# ─────────────────────────────────────────
# BASE DE DATOS NEON
# ─────────────────────────────────────────

def get_db_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")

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
            image_uploaded BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()

init_db()

def save_to_db(user_id, channel, user_message, bot_response, image_flag=False):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO chat_history 
            (user_id, channel, user_message, bot_response, image_uploaded)
            VALUES (%s, %s, %s, %s, %s)
        """, (user_id, channel, user_message, bot_response, image_flag))
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Guardado en Neon")
    except Exception as e:
        print("❌ Error DB:", e)

def get_last_messages(user_id, limit=6):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT user_message, bot_response
            FROM chat_history
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT %s
        """, (user_id, limit))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows[::-1]
    except Exception as e:
        print("Error obteniendo historial:", e)
        return []

# ─────────────────────────────────────────
# FUNCIÓN IA
# ─────────────────────────────────────────

def ask_llm(user_id: str, message: str) -> str:

    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 🔥 MEMORIA DESDE NEON
        history = get_last_messages(user_id)

        for user_msg, bot_msg in history:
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
            return "⏳ Modelo cargándose. Espera unos segundos."
        if resp.status_code == 401:
            return "❌ Token inválido."
        if resp.status_code == 429:
            return "⚠️ Límite alcanzado."
        if resp.status_code != 200:
            return f"Error modelo {resp.status_code}"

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

    answer = ask_llm(sender, incoming_msg)

    save_to_db(sender, "whatsapp", incoming_msg, answer)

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
# GRADIO
# ─────────────────────────────────────────

def gradio_respond(message, chat_history, image):

    if not message and image is None:
        return "", chat_history

    user_id = "web_user"
    image_flag = False

    if image is not None:
        message = f"{message}\n\n[Usuario adjuntó imagen]"
        image_flag = True

    answer = ask_llm(user_id, message)

    save_to_db(user_id, "web", message, answer, image_flag)

    chat_history = chat_history or []
    chat_history.append((message, answer))

    return "", chat_history

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(primary_hue="green")
) as demo:

    gr.Markdown("""
    # 💰 Sistema Inteligente de Consultoría Financiera  
    ### Asistente Institucional Uniagraria  
    #### Desarrollado por Julian Camilo Quintero Martinez
    ---
    """)

    chatbot = gr.Chatbot(height=450)

    msg = gr.Textbox(
        label="Consulta Financiera",
        placeholder="Ej: ¿Cómo se calcula el WACC?"
    )

    image = gr.Image(
        label="Adjuntar imagen (opcional)",
        type="numpy",
        height=200
    )

    send_btn = gr.Button("Enviar Consulta", variant="primary")
    clear = gr.Button("🗑️ Limpiar conversación")

    msg.submit(gradio_respond, [msg, chatbot, image], [msg, chatbot])
    send_btn.click(gradio_respond, [msg, chatbot, image], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print(f"🚀 Servidor en puerto {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
