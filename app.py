import gradio as gr
import requests
import os
import psycopg2
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn
import json
import re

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
    
    "⚠️ INSTRUCCIÓN CRÍTICA DE MEMORIA: ⚠️\n"
    "Debes RECORDAR y UTILIZAR toda la información que el usuario te ha proporcionado en conversaciones anteriores.\n"
    "Cuando un usuario te da un código, número de identificación, o cualquier dato personal, DEBES guardarlo en tu memoria y usarlo cuando sea relevante.\n"
    "Si el usuario pregunta '¿cuál es mi código?' DEBES responder con el código que te proporcionó anteriormente.\n"
    "NUNCA digas 'no tengo registro' si el usuario ya te dio un código antes.\n"
    
    "Mantén un contexto continuo de la conversación con cada usuario. "
    "Nunca inventes saldos bancarios ni datos financieros reales. "
    "Máximo 3 párrafos por respuesta."
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON (VERSIÓN CORREGIDA)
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
    """Inicializa las tablas si no existen"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Tabla principal de conversaciones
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
        
        # Tabla para contexto permanente del usuario
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_context (
                user_id TEXT PRIMARY KEY,
                user_code TEXT,
                full_context JSONB DEFAULT '{}'::jsonb,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Base de datos inicializada correctamente en Neon")
    except Exception as e:
        print(f"❌ Error inicializando DB: {e}")

def save_user_code(user_id, code):
    """Guarda o actualiza el código de un usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Primero verificar si existe
        cur.execute("SELECT user_code FROM user_context WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        
        if result:
            # Actualizar existente
            cur.execute("""
                UPDATE user_context 
                SET user_code = %s, last_updated = CURRENT_TIMESTAMP
                WHERE user_id = %s
            """, (code, user_id))
        else:
            # Insertar nuevo
            cur.execute("""
                INSERT INTO user_context (user_id, user_code, full_context)
                VALUES (%s, %s, %s)
            """, (user_id, code, json.dumps({"codigo": code})))
        
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ Código '{code}' guardado para usuario {user_id}")
        return True
    except Exception as e:
        print(f"❌ Error guardando código: {e}")
        return False

def get_user_code(user_id):
    """Obtiene el código de un usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT user_code FROM user_context WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        cur.close()
        conn.close()
        
        if result and result[0]:
            return result[0]
        return None
    except Exception as e:
        print(f"❌ Error obteniendo código: {e}")
        return None

def extract_code_from_message(message):
    """Extrae códigos del mensaje (ej: ABC123, COD-456, etc.)"""
    # Patrones comunes de códigos
    patterns = [
        r'\b[A-Z]{2,}[0-9]{2,}\b',  # ABC123
        r'\b[Cc][Oo][Dd][-\s]?[0-9]+\b',  # COD-123
        r'\b[0-9]{4,10}\b',  # números largos (4-10 dígitos)
        r'\b[A-Z0-9]{5,15}\b'  # códigos alfanuméricos
    ]
    
    for pattern in patterns:
        codes = re.findall(pattern, message)
        if codes:
            # Filtrar códigos que parezcan válidos (no muy cortos)
            valid_codes = [c for c in codes if len(c) >= 4]
            if valid_codes:
                return valid_codes[0]  # Retornar el primero encontrado
    
    return None

def save_to_db(user_id, channel, user_message, bot_response, image_flag=False):
    """Guarda una conversación y extrae códigos"""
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
        print(f"✅ Conversación guardada - Usuario: {user_id}")
        
        # Extraer y guardar código si existe
        code = extract_code_from_message(user_message)
        if code:
            save_user_code(user_id, code)
            
    except Exception as e:
        print(f"❌ Error DB: {e}")

def get_last_messages(user_id, limit=10):
    """Recupera el historial completo del usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT user_message, bot_response
            FROM chat_history
            WHERE user_id = %s
            ORDER BY created_at ASC
            LIMIT %s
        """, (user_id, limit))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Exception as e:
        print(f"❌ Error obteniendo historial: {e}")
        return []

# Inicializar DB
init_db()

# ─────────────────────────────────────────
# FUNCIÓN IA (VERSIÓN CORREGIDA)
# ─────────────────────────────────────────

def ask_llm(user_id: str, message: str) -> str:
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    try:
        # Obtener código del usuario
        user_code = get_user_code(user_id)
        
        # Construir mensajes con contexto FORZADO
        messages = []
        
        # System prompt con instrucciones claras
        system_content = SYSTEM_PROMPT
        
        # AÑADIR CÓDIGO DEL USUARIO DE MANERA EXPLÍCITA
        if user_code:
            system_content += f"\n\n⚠️ DATOS DEL USUARIO ACTUAL (OBLIGATORIO RECORDAR):\n"
            system_content += f"El usuario con ID '{user_id}' tiene el código interno: '{user_code}'\n"
            system_content += f"Cuando el usuario pregunte por su código, DEBES responder con: '{user_code}'\n"
        
        messages.append({"role": "system", "content": system_content})

        # Añadir historial completo
        history = get_last_messages(user_id)
        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

        # Mensaje actual del usuario
        messages.append({"role": "user", "content": message})

        # DEBUG: Ver lo que se envía
        print(f"📤 Usuario {user_id} - Código: {user_code}")
        print(f"📤 Mensaje: {message}")
        print(f"📤 Historia: {len(history)} mensajes")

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
        
        # DEBUG: Ver respuesta
        print(f"📥 Respuesta: {response_text[:100]}...")
        
        return response_text

    except Exception as e:
        print(f"❌ Error en ask_llm: {e}")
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
        
        cur.execute("SELECT COUNT(*) FROM user_context WHERE user_code IS NOT NULL")
        users_with_code = cur.fetchone()[0]

        cur.close()
        conn.close()

        return JSONResponse({
            "total_messages": total,
            "users_with_code": users_with_code,
            "by_channel": {r[0]: r[1] for r in rows}
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/admin/user/{user_id}")
async def get_user_data(user_id: str):
    """Endpoint para ver datos de un usuario"""
    try:
        code = get_user_code(user_id)
        history = get_last_messages(user_id, limit=10)
        
        return JSONResponse({
            "user_id": user_id,
            "codigo": code,
            "historial_reciente": [
                {"tu": h[0], "asistente": h[1]} for h in history[-5:]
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
    ### 🧠 MEMORIA ACTIVADA - El asistente recuerda TODA tu información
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
    print("🧠 Sistema de memoria FORZADA activado")
    print("💾 Los códigos se guardan y recuerdan automáticamente")
    uvicorn.run(app, host="0.0.0.0", port=port)
