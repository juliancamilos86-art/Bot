import gradio as gr
import requests
import os
import psycopg2
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn
import json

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
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional. y en cualquier idioma si te lo piden. "
    "Especialízate en finanzas corporativas, inversiones, economía y contabilidad. "
    "IMPORTANTE: Debes RECORDAR y UTILIZAR toda la información que el usuario te ha proporcionado en conversaciones anteriores. "
    "Si el usuario te dijo un código, dato personal, preferencia o cualquier información en el pasado, DEBES usarla cuando sea relevante. "
    "Mantén un contexto continuo de la conversación con cada usuario. "
    "Nunca inventes saldos bancarios ni datos financieros reales. "
    "Máximo 3 párrafos por respuesta."
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON (MEJORADA)
# ─────────────────────────────────────────

def get_db_connection():
    """Establece conexión con Neon DB"""
    try:
        conn = psycopg2.connect(DATABASE_URL, sslmode="require")
        return conn
    except Exception as e:
        print(f"❌ Error conectando a Neon: {e}")
        raise

def init_db():
    """Inicializa la tabla si no existe - AHORA CON CAMPO DE CONTEXTO"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Crear tabla principal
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
        
        # Crear tabla para almacenar contexto permanente del usuario
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_context (
                user_id TEXT PRIMARY KEY,
                context_data JSONB DEFAULT '{}'::jsonb,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Base de datos inicializada correctamente en Neon")
    except Exception as e:
        print(f"❌ Error inicializando DB: {e}")

def save_to_db(user_id, channel, user_message, bot_response, image_flag=False):
    """Guarda una conversación en Neon"""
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
        print(f"✅ Guardado en Neon - Usuario: {user_id}, Canal: {channel}")
        
        # Extraer y guardar contexto importante (códigos, números, etc.)
        extract_and_save_context(user_id, user_message, bot_response)
        
    except Exception as e:
        print(f"❌ Error DB: {e}")

def extract_and_save_context(user_id, user_message, bot_response):
    """Extrae información importante del mensaje y la guarda en contexto"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Obtener contexto actual
        cur.execute("SELECT context_data FROM user_context WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        
        context = result[0] if result else {}
        if isinstance(context, str):
            context = json.loads(context)
        
        # Buscar patrones de información importante
        import re
        
        # Buscar códigos (ej: ABC123, COD-456, etc.)
        code_patterns = [
            r'\b[A-Z]{3,}[0-9]{2,}\b',  # ABC123
            r'\b[Cc][Oo][Dd][-\s]?[0-9]+\b',  # COD-123
            r'\b[0-9]{4,}\b'  # números largos
        ]
        
        for pattern in code_patterns:
            codes = re.findall(pattern, user_message)
            for code in codes:
                context['ultimo_codigo'] = code
                context[f'codigo_{code}'] = True
        
        # Guardar contexto actualizado
        cur.execute("""
            INSERT INTO user_context (user_id, context_data, last_updated)
            VALUES (%s, %s, CURRENT_TIMESTAMP)
            ON CONFLICT (user_id) 
            DO UPDATE SET context_data = %s, last_updated = CURRENT_TIMESTAMP
        """, (user_id, json.dumps(context), json.dumps(context)))
        
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ Contexto guardado para usuario {user_id}")
        
    except Exception as e:
        print(f"❌ Error guardando contexto: {e}")

def get_user_context(user_id):
    """Recupera el contexto guardado del usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT context_data FROM user_context WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        cur.close()
        conn.close()
        
        if result and result[0]:
            if isinstance(result[0], str):
                return json.loads(result[0])
            return result[0]
        return {}
    except Exception as e:
        print(f"❌ Error obteniendo contexto: {e}")
        return {}

def get_last_messages(user_id, limit=6):
    """Recupera el historial reciente de un usuario"""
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
        return rows[::-1]  # Invertir para orden cronológico
    except Exception as e:
        print(f"❌ Error obteniendo historial: {e}")
        return []

# Inicializar DB al arrancar
init_db()

# ─────────────────────────────────────────
# FUNCIÓN IA (MEJORADA CON CONTEXTO)
# ─────────────────────────────────────────

def ask_llm(user_id: str, message: str) -> str:
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    try:
        # Obtener contexto del usuario
        user_context = get_user_context(user_id)
        
        # Construir mensajes con contexto
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # AÑADIR CONTEXTO DEL USUARIO AL SISTEMA
        if user_context:
            context_str = "INFORMACIÓN QUE YA CONOCES DE ESTE USUARIO:\n"
            for key, value in user_context.items():
                if key.startswith('codigo_') or key == 'ultimo_codigo':
                    context_str += f"- El usuario ha mencionado el código: {value if key == 'ultimo_codigo' else key.replace('codigo_', '')}\n"
            
            if context_str != "INFORMACIÓN QUE YA CONOCES DE ESTE USUARIO:\n":
                messages.append({"role": "system", "content": context_str})

        # 🔥 MEMORIA DESDE NEON (historial reciente)
        history = get_last_messages(user_id)

        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

        messages.append({"role": "user", "content": message})

        # Debug: ver lo que se envía al modelo
        print(f"📤 Enviando a LLM con {len(messages)} mensajes y contexto: {user_context}")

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

        response_text = resp.json()["choices"][0]["message"]["content"].strip()
        
        return response_text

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
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM chat_history")
        total = cur.fetchone()[0]

        cur.execute("SELECT channel, COUNT(*) FROM chat_history GROUP BY channel")
        rows = cur.fetchall()
        
        cur.execute("SELECT COUNT(*) FROM user_context")
        total_contexts = cur.fetchone()[0]

        cur.close()
        conn.close()

        return JSONResponse({
            "total_messages": total,
            "total_users_with_context": total_contexts,
            "by_channel": {r[0]: r[1] for r in rows}
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/admin/user/{user_id}")
async def get_user_data(user_id: str):
    """Endpoint para ver el contexto de un usuario específico"""
    try:
        context = get_user_context(user_id)
        history = get_last_messages(user_id, limit=5)
        
        return JSONResponse({
            "user_id": user_id,
            "context": context,
            "recent_history": [
                {"user": h[0], "bot": h[1]} for h in history
            ]
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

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
    ### 🧠 El asistente RECUERDA toda tu información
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
    print(f"📦 Conectado a Neon DB: {DATABASE_URL[:20]}...")
    print("🧠 Sistema de memoria contextual ACTIVADO")
    uvicorn.run(app, host="0.0.0.0", port=port)
