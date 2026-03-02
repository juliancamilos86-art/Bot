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
import hashlib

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
    "Eres el Asistente Financiero Institucional de Uniagraria.\n\n"
    "⚠️ INSTRUCCIÓN CRÍTICA - MEMORIA POR USUARIO:\n"
    "1. Cada usuario tiene su PROPIA memoria individual.\n"
    "2. Debes recordar TODO lo que CADA usuario te dice en TODAS sus conversaciones.\n"
    "3. Cuando un usuario te da un código (ej: ABC123), lo guardas en su memoria personal.\n"
    "4. Si el usuario pregunta '¿cuál es mi código?', respondes con SU código personal.\n"
    "5. Si el usuario dice su nombre (ej: 'soy Ana'), recuerdas su nombre para siempre.\n"
    "6. NUNCA mezcles información entre diferentes usuarios.\n"
    "7. NUNCA digas 'no tengo registro' si el usuario ya te ha hablado antes.\n\n"
    "Especialízate en finanzas corporativas, inversiones, economía, contabilidad, fisica, quimica, programacion, matematicas, derecho, desarrollo de software, ingeniero ambiental, ingeniero quimico, ingeniero de sistemas.\n"
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional, y tambien en cualquier idioma si el usuario lo pide "
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON - MULTI-USUARIO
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
    """Inicializa las tablas para múltiples usuarios"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Tabla de perfiles de usuario (cada usuario tiene su propio perfil)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                user_name TEXT,
                user_code TEXT,
                session_id TEXT,
                known_facts JSONB DEFAULT '{}'::jsonb,
                first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Tabla de conversaciones (cada mensaje asociado a un usuario)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id SERIAL PRIMARY KEY,
                user_id TEXT,
                session_id TEXT,
                channel TEXT,
                user_message TEXT,
                bot_response TEXT,
                image_uploaded BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Índices para búsquedas rápidas
        cur.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON chat_history(user_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_session_id ON chat_history(session_id);")
        
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Base de datos inicializada para múltiples usuarios")
    except Exception as e:
        print(f"❌ Error inicializando DB: {e}")

def generate_session_id():
    """Genera un ID de sesión único"""
    return str(uuid.uuid4())

def get_or_create_user_id(username=None):
    """
    Crea o recupera un ID de usuario.
    Si no hay username, genera uno nuevo.
    """
    if username and username.strip():
        # Crear un hash del nombre de usuario para tener un ID consistente
        hash_object = hashlib.md5(username.encode())
        user_id = f"user_{hash_object.hexdigest()[:10]}"
        return user_id, username
    else:
        # Usuario anónimo - generar ID único
        session_id = generate_session_id()
        return f"anon_{session_id[:8]}", None

def update_user_profile(user_id, user_name=None, message=None):
    """Actualiza el perfil del usuario con información extraída"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Obtener perfil actual
        cur.execute("SELECT user_name, user_code, known_facts FROM user_profiles WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        
        current_name = result[0] if result else user_name
        user_code = result[1] if result else None
        known_facts = result[2] if result and result[2] else {}
        
        if isinstance(known_facts, str):
            try:
                known_facts = json.loads(known_facts)
            except:
                known_facts = {}
        
        # Si hay mensaje, extraer información
        if message:
            # Extraer nombre (ej: "soy Ana", "me llamo Pedro")
            name_match = re.search(r'(?:soy|me llamo|mi nombre es)\s+([A-Za-z]+)', message.lower())
            if name_match and not current_name:
                current_name = name_match.group(1).capitalize()
                print(f"✅ Nombre detectado para {user_id}: {current_name}")
            
            # Extraer código (ej: ABC123, COD-456)
            code_match = re.search(r'\b[A-Z]{2,}[0-9]{2,}\b', message)
            if code_match and not user_code:
                user_code = code_match.group(0)
                print(f"✅ Código detectado para {user_id}: {user_code}")
        
        # Guardar o actualizar perfil
        cur.execute("""
            INSERT INTO user_profiles (user_id, user_name, user_code, known_facts, last_seen)
            VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
            ON CONFLICT (user_id) 
            DO UPDATE SET 
                user_name = COALESCE(%s, user_profiles.user_name),
                user_code = COALESCE(%s, user_profiles.user_code),
                known_facts = user_profiles.known_facts || %s,
                last_seen = CURRENT_TIMESTAMP
        """, (user_id, current_name, user_code, json.dumps(known_facts), 
              current_name, user_code, json.dumps(known_facts)))
        
        conn.commit()
        cur.close()
        conn.close()
        
        return current_name, user_code
    except Exception as e:
        print(f"❌ Error actualizando perfil para {user_id}: {e}")
        return None, None

def get_user_profile(user_id):
    """Obtiene el perfil completo de un usuario específico"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT user_name, user_code, known_facts FROM user_profiles WHERE user_id = %s", (user_id,))
        result = cur.fetchone()
        cur.close()
        conn.close()
        
        if result:
            facts = result[2]
            if isinstance(facts, str):
                try:
                    facts = json.loads(facts)
                except:
                    facts = {}
            
            return {
                "name": result[0],
                "code": result[1],
                "facts": facts
            }
        return {"name": None, "code": None, "facts": {}}
    except Exception as e:
        print(f"❌ Error obteniendo perfil para {user_id}: {e}")
        return {"name": None, "code": None, "facts": {}}

def save_conversation(user_id, session_id, channel, user_message, bot_response, image_flag=False):
    """Guarda la conversación para un usuario específico"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            INSERT INTO chat_history 
            (user_id, session_id, channel, user_message, bot_response, image_uploaded)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (user_id, session_id, channel, user_message, bot_response, image_flag))
        
        conn.commit()
        cur.close()
        conn.close()
        
        # Actualizar perfil con información extraída
        update_user_profile(user_id, None, user_message)
        
        print(f"✅ Conversación guardada para usuario: {user_id}")
        
    except Exception as e:
        print(f"❌ Error guardando conversación para {user_id}: {e}")

def get_conversation_history(user_id, limit=20):
    """Obtiene el historial completo de un usuario específico"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT user_message, bot_response, created_at
            FROM chat_history
            WHERE user_id = %s
            ORDER BY created_at ASC
            LIMIT %s
        """, (user_id, limit))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [(r[0], r[1]) for r in rows]  # Solo mensajes, sin timestamp
    except Exception as e:
        print(f"❌ Error obteniendo historial para {user_id}: {e}")
        return []

# Inicializar DB
init_db()

# ─────────────────────────────────────────
# FUNCIÓN IA - MULTI-USUARIO
# ─────────────────────────────────────────

def ask_llm(user_id: str, message: str, session_id: str = None, channel="web") -> str:
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."

    try:
        # Obtener perfil del usuario ESPECÍFICO
        profile = get_user_profile(user_id)
        user_name = profile["name"]
        user_code = profile["code"]
        
        print(f"👤 Usuario: {user_id} - Nombre: {user_name}, Código: {user_code}")
        
        # RESPUESTAS DIRECTAS USANDO LA MEMORIA DE ESTE USUARIO
        if user_code:
            if any(word in message.lower() for word in ['código', 'codigo', 'cod']):
                if '?' in message or 'cuál' in message.lower() or 'cual' in message.lower():
                    return f"Tu código interno es **{user_code}**. ¿En qué más puedo ayudarte?"
        
        if user_name:
            if "con quien" in message.lower() or "quién eres" in message.lower():
                return f"Estás hablando con el Asistente Financiero de Uniagraria. Y sé que tú eres {user_name}. ¿Necesitas ayuda con algo?"
        
        # Construir contexto con la información de ESTE usuario
        context_parts = []
        if user_name:
            context_parts.append(f"El usuario se llama {user_name}")
        if user_code:
            context_parts.append(f"El usuario tiene el código interno {user_code}")
        
        # Obtener historial de ESTE usuario
        history = get_conversation_history(user_id)
        
        # Construir mensajes para el modelo
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Añadir contexto específico de ESTE usuario
        if context_parts:
            context_str = f"INFORMACIÓN DEL USUARIO ACTUAL (ID: {user_id}): " + ". ".join(context_parts)
            messages.append({"role": "system", "content": context_str})
        
        # Añadir historial de ESTE usuario (últimas 10 interacciones)
        for user_msg, bot_msg in history[-10:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})
        
        # Añadir mensaje actual
        messages.append({"role": "user", "content": message})
        
        # DEBUG
        print(f"📤 Enviando a LLM - Usuario: {user_id}, Historia: {len(history)} mensajes")
        
        # Llamar a la API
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

        response_text = resp.json()["choices"][0]["message"]["content"].strip()
        
        return response_text

    except Exception as e:
        print(f"❌ Error en ask_llm para {user_id}: {e}")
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

    # En WhatsApp, usamos el número como ID único
    user_id = f"wa_{sender.replace('+', '')}"
    session_id = generate_session_id()
    
    answer = ask_llm(user_id, incoming_msg, session_id, "whatsapp")
    save_conversation(user_id, session_id, "whatsapp", incoming_msg, answer)

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response><Message>{answer}</Message></Response>"""
    return Response(content=twiml, media_type="text/xml")

@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")

@app.get("/admin/metrics")
async def metrics():
    """Métricas de todos los usuarios"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("SELECT COUNT(DISTINCT user_id) FROM chat_history")
        total_users = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM chat_history")
        total_msgs = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM user_profiles WHERE user_code IS NOT NULL")
        users_with_code = cur.fetchone()[0]
        
        cur.execute("SELECT user_id, user_name, user_code FROM user_profiles ORDER BY last_seen DESC LIMIT 10")
        recent_users = cur.fetchall()

        cur.close()
        conn.close()

        return JSONResponse({
            "total_usuarios": total_users,
            "total_mensajes": total_msgs,
            "usuarios_con_codigo": users_with_code,
            "usuarios_recientes": [
                {"user_id": u[0], "nombre": u[1], "codigo": u[2]} for u in recent_users
            ]
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/admin/user/{user_id}")
async def get_user_data(user_id: str):
    """Ver información de un usuario específico"""
    profile = get_user_profile(user_id)
    history = get_conversation_history(user_id, limit=20)
    
    return JSONResponse({
        "user_id": user_id,
        "perfil": profile,
        "historial": [
            {"tú": h[0], "asistente": h[1]} for h in history[-10:]
        ]
    })

# ─────────────────────────────────────────
# GRADIO - INTERFAZ WEB MULTI-USUARIO
# ─────────────────────────────────────────

# Diccionario para mantener sesiones en memoria (para la web)
web_sessions = {}

def gradio_respond(message, chat_history, image, session_state):
    if not message and image is None:
        return "", chat_history, session_state
    
    # Obtener o crear sesión para este usuario web
    if not session_state or "user_id" not in session_state:
        # Nuevo usuario - preguntar nombre o generar anónimo
        session_id = generate_session_id()
        user_id = f"web_{session_id[:8]}"
        session_state = {
            "user_id": user_id,
            "session_id": session_id,
            "username": None
        }
        print(f"🆕 Nueva sesión web: {user_id}")
    
    user_id = session_state["user_id"]
    session_id = session_state["session_id"]
    
    # Procesar imagen si existe
    image_flag = False
    if image is not None:
        message = f"{message}\n\n[Usuario adjuntó imagen]"
        image_flag = True
    
    # Obtener respuesta
    answer = ask_llm(user_id, message, session_id, "web")
    
    # Guardar en DB
    save_conversation(user_id, session_id, "web", message, answer, image_flag)
    
    # Actualizar historial
    chat_history = chat_history or []
    chat_history.append((message, answer))
    
    return "", chat_history, session_state

# Interfaz Gradio con manejo de sesiones
with gr.Blocks(title="Asistente Financiero Uniagraria", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown("""
    # 💰 Sistema Inteligente de Consultoría Financiera  
    ### Asistente Institucional Uniagraria  
    #### Desarrollado por Julian Camilo Quintero Martinez
    ---
    ### 🧠 MEMORIA MULTI-USUARIO - Cada persona tiene su propia memoria
    """)
    
    gr.Markdown("""
    **🔑 Instrucciones:**
    - Cada persona que hable aquí tendrá su propia memoria
    - Puedes decir "soy [tu nombre]" para que te recuerde
    - Puedes dar tu código interno y lo recordará
    - Vuelve cuando quieras y recordará todo
    """)

    chatbot = gr.Chatbot(height=400)
    
    with gr.Row():
        msg = gr.Textbox(
            label="Tu consulta",
            placeholder="Ej: Mi código interno es ABC123",
            scale=4
        )
        send_btn = gr.Button("Enviar", variant="primary", scale=1)
    
    image = gr.Image(label="Adjuntar imagen (opcional)", type="numpy", height=150)
    clear = gr.Button("🗑️ Limpiar esta conversación")
    
    # Estado de sesión (se mantiene por usuario)
    session_state = gr.State({})

    msg.submit(gradio_respond, [msg, chatbot, image, session_state], [msg, chatbot, session_state])
    send_btn.click(gradio_respond, [msg, chatbot, image, session_state], [msg, chatbot, session_state])
    clear.click(lambda: [], None, chatbot)

# Montar Gradio en FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print("="*50)
    print("🚀 ASISTENTE FINANCIERO UNIAGRARIA")
    print("="*50)
    print(f"📡 Puerto: {port}")
    print(f"📦 Base de datos: Neon PostgreSQL")
    print(f"🧠 Modo: MEMORIA MULTI-USUARIO")
    print(f"👥 Cada persona tiene su propia memoria")
    print(f"💾 Los datos persisten para siempre")
    print("="*50)
    uvicorn.run(app, host="0.0.0.0", port=port)
