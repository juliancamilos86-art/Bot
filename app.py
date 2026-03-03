import gradio as gr
import requests
import os
import psycopg2
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn
import json
import re
import uuid
from datetime import datetime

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

CREADOR = "Julian Camilo Quintero Martinez"

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria, "
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional. y en cualquier idioma si te lo piden. "
    "Especialízate en finanzas corporativas, inversiones, economía, contabilidad. "
    "Debes usar el historial de conversación como memoria válida del usuario durante esta sesión. "
    "Si el usuario proporciona información como códigos o datos propios, puedes recordarlos dentro de la conversación. "
    "Si el usuario pregunta quién te creó, menciona a Julian Camilo Quintero Martinez. "
    "Nunca inventes saldos bancarios ni datos financieros reales. "
    "Máximo 3 párrafos por respuesta."
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON - VERSIÓN CORREGIDA
# ─────────────────────────────────────────

def get_db_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")

def init_db():
    """Inicializa las tablas y verifica que exista created_at"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Crear tabla chat_history si no existe
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id SERIAL PRIMARY KEY,
            user_id TEXT,
            channel TEXT,
            user_message TEXT,
            bot_response TEXT,
            image_uploaded BOOLEAN DEFAULT FALSE
        );
    """)
    
    # Verificar si la columna created_at existe
    cur.execute("""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name='chat_history' AND column_name='created_at'
    """)
    column_exists = cur.fetchone()
    
    # Si no existe, agregarla
    if not column_exists:
        print("🔄 Agregando columna created_at a chat_history...")
        cur.execute("""
            ALTER TABLE chat_history 
            ADD COLUMN created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        """)
        print("✅ Columna created_at agregada correctamente")
    
    # Crear tabla users
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            session_id TEXT UNIQUE,
            user_name TEXT,
            user_code TEXT,
            first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    
    # Índices
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_user_id ON chat_history(user_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_session_id ON users(session_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_user_name ON users(user_name);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_user_code ON users(user_code);")
    
    conn.commit()
    cur.close()
    conn.close()
    print("✅ Base de datos inicializada correctamente")

# Ejecutar inicialización
init_db()

def save_to_db(user_id, channel, user_message, bot_response, image_flag=False):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO chat_history 
            (user_id, channel, user_message, bot_response, image_uploaded, created_at)
            VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
        """, (user_id, channel, user_message, bot_response, image_flag))
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ Mensaje guardado para usuario {user_id}")
    except Exception as e:
        print(f"❌ Error DB: {e}")

def get_last_messages(user_id, limit=10):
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
        print(f"Error obteniendo historial: {e}")
        return []

def create_session():
    return str(uuid.uuid4())

def get_or_create_user(session_id):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT user_id, user_name, user_code FROM users WHERE session_id = %s", (session_id,))
        result = cur.fetchone()
        
        if result:
            user_id, user_name, user_code = result
            cur.execute("UPDATE users SET last_seen = CURRENT_TIMESTAMP WHERE user_id = %s", (user_id,))
            conn.commit()
            cur.close()
            conn.close()
            return user_id, user_name, user_code
        else:
            user_id = f"user_{uuid.uuid4().hex[:10]}"
            cur.execute("""
                INSERT INTO users (user_id, session_id, last_seen)
                VALUES (%s, %s, CURRENT_TIMESTAMP)
            """, (user_id, session_id))
            conn.commit()
            cur.close()
            conn.close()
            return user_id, None, None
    except Exception as e:
        print(f"❌ Error en get_or_create_user: {e}")
        return None, None, None

def update_user_info(user_id, user_name=None, user_code=None):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        updates = []
        params = []
        
        if user_name:
            updates.append("user_name = %s")
            params.append(user_name)
        if user_code:
            updates.append("user_code = %s")
            params.append(user_code)
        
        if updates:
            updates.append("last_seen = CURRENT_TIMESTAMP")
            query = f"UPDATE users SET {', '.join(updates)} WHERE user_id = %s"
            params.append(user_id)
            cur.execute(query, tuple(params))
            conn.commit()
        
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Error actualizando usuario: {e}")
        return False

def get_user_by_name(user_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT user_id, user_name, user_code FROM users WHERE user_name ILIKE %s", (user_name,))
        result = cur.fetchone()
        cur.close()
        conn.close()
        if result:
            return {"user_id": result[0], "name": result[1], "code": result[2]}
        return None
    except Exception as e:
        print(f"❌ Error buscando usuario: {e}")
        return None

def get_user_by_code(user_code):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT user_id, user_name, user_code FROM users WHERE user_code = %s", (user_code,))
        result = cur.fetchone()
        cur.close()
        conn.close()
        if result:
            return {"user_id": result[0], "name": result[1], "code": result[2]}
        return None
    except Exception as e:
        print(f"❌ Error buscando usuario: {e}")
        return None

def extract_info_from_message(message):
    extracted = {"name": None, "code": None}
    
    name_patterns = [
        r'(?:soy|me llamo|mi nombre es)\s+([A-Za-zÁÉÍÓÚáéíóúÑñ]+)',
        r'llamo\s+([A-Za-zÁÉÍÓÚáéíóúÑñ]+)',
        r'nombre\s+es\s+([A-Za-zÁÉÍÓÚáéíóúÑñ]+)'
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, message.lower())
        if match:
            extracted["name"] = match.group(1).capitalize()
            break
    
    code_patterns = [
        r'\b[A-Z]{2,}[0-9]{2,}\b',
        r'\b[0-9]{4,10}\b',
        r'\b[A-Z0-9]{5,15}\b'
    ]
    
    for pattern in code_patterns:
        match = re.search(pattern, message.upper())
        if match:
            extracted["code"] = match.group(0)
            break
    
    return extracted

# ─────────────────────────────────────────
# FUNCIÓN IA
# ─────────────────────────────────────────

def ask_llm(user_id: str, user_name: str, user_code: str, message: str, history: list) -> str:
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    message_lower = message.lower()
    
    if any(word in message_lower for word in ['quien te creo', 'quién te creó', 'tu creador', 'desarrollador']):
        return f"Fui desarrollado por **{CREADOR}** como proyecto tecnológico institucional para Uniagraria."
    
    if "quien soy" in message_lower or "quién soy" in message_lower:
        if user_name:
            return f"Tú eres **{user_name}**."
        else:
            return "Aún no me has dicho tu nombre. ¿Cómo te llamas?"
    
    if "mi codigo" in message_lower or "mi código" in message_lower:
        if user_code:
            return f"Tu código interno es **{user_code}**."
        else:
            return "Aún no me has proporcionado un código interno."

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if user_name or user_code:
            context = "Información que conozco de ti:"
            if user_name:
                context += f" Te llamas {user_name}."
            if user_code:
                context += f" Tu código interno es {user_code}."
            messages.append({"role": "system", "content": context})

        for user_msg, bot_msg in history[-8:]:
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
    
    user_info = get_user_by_code(sender) or get_user_by_name(sender) or {"user_id": sender, "name": None, "code": None}
    user_id = user_info["user_id"]
    user_name = user_info["name"]
    user_code = user_info["code"]
    
    history = get_last_messages(user_id)
    extracted = extract_info_from_message(incoming_msg)
    
    if extracted["name"] and not user_name:
        update_user_info(user_id, user_name=extracted["name"])
        user_name = extracted["name"]
    if extracted["code"] and not user_code:
        update_user_info(user_id, user_code=extracted["code"])
        user_code = extracted["code"]
    
    answer = ask_llm(user_id, user_name, user_code, incoming_msg, history)
    save_to_db(user_id, "whatsapp", incoming_msg, answer)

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
    
    cur.execute("SELECT COUNT(*) FROM users")
    total_users = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM users WHERE user_code IS NOT NULL")
    users_with_code = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM users WHERE user_name IS NOT NULL")
    users_with_name = cur.fetchone()[0]

    cur.close()
    conn.close()

    return JSONResponse({
        "total_messages": total,
        "total_users": total_users,
        "users_with_name": users_with_name,
        "users_with_code": users_with_code,
        "by_channel": {r[0]: r[1] for r in rows}
    })

@app.get("/admin/users")
async def list_users():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT user_id, user_name, user_code, last_seen 
        FROM users 
        WHERE user_name IS NOT NULL OR user_code IS NOT NULL
        ORDER BY last_seen DESC 
        LIMIT 100
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    
    users = []
    for row in rows:
        users.append({
            "user_id": row[0],
            "name": row[1],
            "code": row[2],
            "last_seen": str(row[3])
        })
    
    return JSONResponse({"users": users})

@app.get("/admin/user/{user_id}")
async def get_user(user_id: str):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT user_name, user_code FROM users WHERE user_id = %s", (user_id,))
    result = cur.fetchone()
    cur.close()
    conn.close()
    
    if result:
        return JSONResponse({
            "user_id": user_id,
            "name": result[0],
            "code": result[1]
        })
    return JSONResponse({"error": "Usuario no encontrado"}, status_code=404)

# ─────────────────────────────────────────
# GRADIO
# ─────────────────────────────────────────

def gradio_respond(message, chat_history, session_state):
    if not message:
        return "", chat_history, session_state
    
    if not session_state:
        session_id = create_session()
        session_state = {"session_id": session_id}
    
    user_id, user_name, user_code = get_or_create_user(session_state["session_id"])
    
    if not user_id:
        return "", chat_history, session_state
    
    history = get_last_messages(user_id)
    extracted = extract_info_from_message(message)
    
    if extracted["name"] and not user_name:
        update_user_info(user_id, user_name=extracted["name"])
        user_name = extracted["name"]
    if extracted["code"] and not user_code:
        update_user_info(user_id, user_code=extracted["code"])
        user_code = extracted["code"]
    
    answer = ask_llm(user_id, user_name, user_code, message, history)
    save_to_db(user_id, "web", message, answer)
    
    chat_history = chat_history or []
    chat_history.append((message, answer))
    
    return "", chat_history, session_state

with gr.Blocks(title="Asistente Financiero Uniagraria", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown("""
    # 💰 Sistema Inteligente de Consultoría Financiera
    ### Asistente Institucional Uniagraria
    ---
    """)
    
    chatbot = gr.Chatbot(height=450)
    
    with gr.Row():
        msg = gr.Textbox(
            label="Tu mensaje",
            placeholder="Ej: hola soy Ana, mi código es ABC123",
            scale=4,
            container=False
        )
        send_btn = gr.Button("Enviar", variant="primary", scale=1)
    
    clear = gr.Button("🗑️ Limpiar")
    session_state = gr.State({})
    
    msg.submit(gradio_respond, [msg, chatbot, session_state], [msg, chatbot, session_state])
    send_btn.click(gradio_respond, [msg, chatbot, session_state], [msg, chatbot, session_state])
    clear.click(lambda: [], None, chatbot)

app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print(f"🚀 Servidor en puerto {port}")
    print("✅ Sistema listo - Memoria por usuario activada")
    uvicorn.run(app, host="0.0.0.0", port=port)
