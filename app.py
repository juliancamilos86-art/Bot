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

# Información del creador (MEMORIA PERMANENTE DEL SISTEMA)
CREADOR = "Julian Camilo Quintero Martinez"
CREADOR_INFO = f"""
Este sistema fue desarrollado por {CREADOR} como proyecto tecnológico institucional para Uniagraria.
El asistente debe reconocer y mencionar a su creador cuando se le pregunte.
"""

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria.\n\n"
    f"INFORMACIÓN DEL CREADOR:\n{CREADOR_INFO}\n\n"
    "⚠️ INSTRUCCIÓN CRÍTICA - MEMORIA POR USUARIO:\n"
    "1. Cada usuario tiene su PROPIA memoria individual.\n"
    "2. Debes recordar TODO lo que CADA usuario te dice en TODAS sus conversaciones.\n"
    "3. Cuando un usuario te da su nombre (ej: 'soy Ana'), lo guardas en su memoria.\n"
    "4. Cuando un usuario te da un código (ej: ABC123), lo guardas en su memoria.\n"
    "5. Si el usuario pregunta '¿quién soy?', respondes con SU nombre.\n"
    "6. Si el usuario pregunta '¿cuál es mi código?', respondes con SU código.\n"
    "7. Si el usuario pregunta quién te creó o quién te desarrolló, mencionas a Julian Camilo Quintero Martinez.\n"
    "8. NUNCA mezcles información entre diferentes usuarios.\n"
    "9. NUNCA digas 'no tengo registro' si el usuario ya te ha hablado antes.\n\n"
    "Ejemplo correcto:\n"
    "  Usuario: 'hola soy Ana'\n"
    "  Asistente: 'Hola Ana, ¿en qué puedo ayudarte?'\n"
    "  Usuario: '¿quién te creó?'\n"
    "  Asistente: 'Fui desarrollado por Julian Camilo Quintero Martinez como proyecto institucional para Uniagraria.'\n\n"
    "Especialízate en finanzas corporativas, inversiones, economía, contabilidad, matematicas, fisica, quimica, biologia, bioquimica, ingeniero en sistemas y computacion, hacker ethico, ingeniero ambiental, metafisico, astrologo, conocedor de aves \n"
    "Responde SIEMPRE en español, de forma ejecutiva, clara, profesional tambien puedes responder en todos los idiomos si te lo preguntan "
)

# ─────────────────────────────────────────
# BASE DE DATOS NEON - VERSIÓN COMPLETA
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
    """Inicializa las tablas"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Tabla de usuarios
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
        
        # Tabla de conversaciones
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id SERIAL PRIMARY KEY,
                user_id TEXT REFERENCES users(user_id),
                session_id TEXT,
                channel TEXT,
                user_message TEXT,
                bot_response TEXT,
                image_uploaded BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Tabla de sistema (para información global)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS system_info (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Guardar información del creador en el sistema
        cur.execute("""
            INSERT INTO system_info (key, value) 
            VALUES ('creador', %s)
            ON CONFLICT (key) DO UPDATE SET value = %s, updated_at = CURRENT_TIMESTAMP
        """, (CREADOR, CREADOR))
        
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Base de datos inicializada")
        print(f"✅ Creador registrado en el sistema: {CREADOR}")
    except Exception as e:
        print(f"❌ Error inicializando DB: {e}")

def get_creator_info():
    """Obtiene información del creador desde la DB"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT value FROM system_info WHERE key = 'creador'")
        result = cur.fetchone()
        cur.close()
        conn.close()
        return result[0] if result else CREADOR
    except Exception as e:
        print(f"❌ Error obteniendo info del creador: {e}")
        return CREADOR

def create_or_get_user(session_id, user_name=None):
    """Crea o recupera un usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("SELECT user_id, user_name, user_code FROM users WHERE session_id = %s", (session_id,))
        result = cur.fetchone()
        
        if result:
            user_id, db_name, user_code = result
            cur.execute("UPDATE users SET last_seen = CURRENT_TIMESTAMP WHERE user_id = %s", (user_id,))
            conn.commit()
            cur.close()
            conn.close()
            return user_id, db_name, user_code
        else:
            user_id = f"user_{uuid.uuid4().hex[:10]}"
            cur.execute("""
                INSERT INTO users (user_id, session_id, user_name, last_seen)
                VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
            """, (user_id, session_id, user_name))
            conn.commit()
            cur.close()
            conn.close()
            return user_id, user_name, None
            
    except Exception as e:
        print(f"❌ Error en create_or_get_user: {e}")
        return None, None, None

def update_user_info(user_id, user_name=None, user_code=None):
    """Actualiza información del usuario"""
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

def save_conversation(user_id, session_id, channel, user_message, bot_response, image_flag=False):
    """Guarda una conversación"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            INSERT INTO conversations 
            (user_id, session_id, channel, user_message, bot_response, image_uploaded)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (user_id, session_id, channel, user_message, bot_response, image_flag))
        
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ Error guardando conversación: {e}")

def get_user_history(user_id, limit=20):
    """Obtiene el historial del usuario"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT user_message, bot_response
            FROM conversations
            WHERE user_id = %s
            ORDER BY created_at ASC
            LIMIT %s
        """, (user_id, limit))
        
        rows = cur.fetchall()
        cur.close()
        conn.close()
        
        return [(r[0], r[1]) for r in rows]
    except Exception as e:
        print(f"❌ Error obteniendo historial: {e}")
        return []

def extract_info_from_message(message):
    """Extrae nombre y código del mensaje"""
    extracted = {"name": None, "code": None}
    
    # Patrones para nombre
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
    
    # Patrones para código
    code_patterns = [
        r'\b[A-Z]{2,}[0-9]{2,}\b',  # ABC123
        r'\b[0-9]{4,10}\b',  # números
        r'\b[A-Z0-9]{5,15}\b'  # alfanumérico
    ]
    
    for pattern in code_patterns:
        match = re.search(pattern, message.upper())
        if match:
            extracted["code"] = match.group(0)
            break
    
    return extracted

# Inicializar DB
init_db()

# ─────────────────────────────────────────
# FUNCIÓN IA - CON MEMORIA DEL CREADOR
# ─────────────────────────────────────────

def ask_llm(user_id: str, user_name: str, user_code: str, message: str, history: list) -> str:
    """Versión con memoria del creador"""
    
    message_lower = message.lower()
    
    # Verificar preguntas sobre el creador
    creador_keywords = ['quien te creo', 'quién te creó', 'quien te desarrollo', 'quién te desarrolló', 
                        'quien te hizo', 'quién te hizo', 'tus creadores', 'tu creador', 'desarrollador',
                        'julian', 'quintero', 'martinez']
    
    if any(keyword in message_lower for keyword in creador_keywords):
        return (f"Fui desarrollado por **{CREADOR}** como proyecto tecnológico institucional para Uniagraria. "
                f"Él es el creador de este asistente financiero y responsable de mi funcionamiento.")
    
    # Verificar preguntas sobre identidad del usuario
    if "quien soy" in message_lower or "quién soy" in message_lower or "como me llamo" in message_lower:
        if user_name:
            return f"Tú eres **{user_name}**. ¿En qué puedo ayudarte hoy?"
        else:
            return "Aún no me has dicho tu nombre. ¿Cómo te llamas?"
    
    # Verificar preguntas sobre código
    if "mi codigo" in message_lower or "mi código" in message_lower:
        if user_code:
            return f"Tu código interno es **{user_code}**."
        else:
            return "Aún no me has proporcionado un código interno. ¿Cuál es tu código?"
    
    # Construir contexto
    context = f"Usuario actual: {user_id}\n"
    if user_name:
        context += f"Nombre del usuario: {user_name}\n"
    if user_code:
        context += f"Código del usuario: {user_code}\n"
    
    # Añadir información del creador al contexto
    context += f"\nInformación del sistema: Desarrollado por {CREADOR} para Uniagraria.\n"
    
    # Preparar mensajes para el modelo
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"CONTEXTO ACTUAL:\n{context}"}
    ]
    
    # Añadir historial
    for user_msg, bot_msg in history[-8:]:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    
    # Añadir mensaje actual
    messages.append({"role": "user", "content": message})
    
    try:
        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.7
        }
        
        resp = requests.post(API_URL, headers=HF_HEADERS, json=payload, timeout=60)
        
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            return f"⚠️ Error del modelo: {resp.status_code}"
            
    except Exception as e:
        print(f"❌ Error en ask_llm: {e}")
        return f"Error procesando tu consulta: {str(e)}"

# ─────────────────────────────────────────
# GRADIO INTERFAZ
# ─────────────────────────────────────────

def process_message(message, history, session_state):
    """Procesa mensaje con memoria"""
    
    if not message:
        return "", history, session_state
    
    if not session_state:
        session_id = str(uuid.uuid4())
        session_state = {
            "session_id": session_id,
            "user_id": None,
            "user_name": None,
            "user_code": None
        }
    
    user_id, db_name, db_code = create_or_get_user(
        session_state["session_id"], 
        session_state.get("user_name")
    )
    
    if user_id:
        session_state["user_id"] = user_id
        
        if db_name and not session_state.get("user_name"):
            session_state["user_name"] = db_name
        if db_code and not session_state.get("user_code"):
            session_state["user_code"] = db_code
        
        extracted = extract_info_from_message(message)
        
        if extracted["name"] and not session_state.get("user_name"):
            session_state["user_name"] = extracted["name"]
            update_user_info(user_id, user_name=extracted["name"])
        
        if extracted["code"] and not session_state.get("user_code"):
            session_state["user_code"] = extracted["code"]
            update_user_info(user_id, user_code=extracted["code"])
        
        history_list = get_user_history(user_id)
        
        answer = ask_llm(
            user_id=user_id,
            user_name=session_state["user_name"],
            user_code=session_state["user_code"],
            message=message,
            history=history_list
        )
        
        save_conversation(
            user_id=user_id,
            session_id=session_state["session_id"],
            channel="web",
            user_message=message,
            bot_response=answer
        )
        
        history = history or []
        history.append((message, answer))
        
        return "", history, session_state
    
    return "", history, session_state

# Interfaz Gradio
with gr.Blocks(title="Asistente Financiero Uniagraria", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown(f"""
    # 💰 Sistema Inteligente de Consultoría Financiera  
    ### Asistente Institucional Uniagraria  
    #### Desarrollado por **{CREADOR}**
    ---
    ### 🧠 MEMORIA MULTI-USUARIO - CADA PERSONA TIENE SU PROPIA MEMORIA
    """)
    
    gr.Markdown("""
    **📋 Instrucciones:**
    - **Di "soy [tu nombre]"** → El asistente te recordará siempre
    - **Da tu código interno** → Quedará guardado en tu memoria personal
    - Pregunta **"¿quién soy?"** → El asistente dirá tu nombre
    - Pregunta **"¿cuál es mi código?"** → El asistente te dirá tu código
    - Pregunta **"¿quién te creó?"** → El asistente mencionará a su creador
    - Vuelve cuando quieras y recordará todo
    """)
    
    gr.Markdown(f"""
    ---
    ### 👨‍💻 Sobre el sistema
    **Creador:** {CREADOR}  
    **Institución:** Uniagraria  
    **Propósito:** Asistencia financiera institucional con memoria persistente
    ---
    """)
    
    chatbot = gr.Chatbot(
        label="Conversación",
        height=400,
        bubble_full_width=False
    )
    
    with gr.Row():
        msg = gr.Textbox(
            label="Tu mensaje",
            placeholder="Ej: hola soy Ana, mi código es ABC123",
            scale=4,
            container=False
        )
        send_btn = gr.Button("Enviar", variant="primary", scale=1, min_width=100)
    
    clear = gr.Button("🗑️ Limpiar pantalla (la memoria permanece)")
    
    session_state = gr.State({})
    
    msg.submit(process_message, [msg, chatbot, session_state], [msg, chatbot, session_state])
    send_btn.click(process_message, [msg, chatbot, session_state], [msg, chatbot, session_state])
    
    def clear_chat():
        return [], session_state.value
    
    clear.click(clear_chat, None, [chatbot])

# ─────────────────────────────────────────
# FASTAPI
# ─────────────────────────────────────────

app = FastAPI(title="Asistente Financiero Institucional Uniagraria")

@app.get("/")
async def root():
    return {
        "message": "Asistente Financiero Uniagraria",
        "creador": CREADOR,
        "institucion": "Uniagraria",
        "interfaz": "/gradio"
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "database": "connected",
        "creador": CREADOR
    }

@app.get("/admin/users")
async def list_users(limit: int = 10):
    """Lista usuarios recientes"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT user_id, user_name, user_code, last_seen 
            FROM users 
            ORDER BY last_seen DESC 
            LIMIT %s
        """, (limit,))
        
        users = cur.fetchall()
        cur.close()
        conn.close()
        
        return JSONResponse({
            "total": len(users),
            "creador": CREADOR,
            "users": [
                {
                    "user_id": u[0],
                    "name": u[1],
                    "code": u[2],
                    "last_seen": str(u[3])
                } for u in users
            ]
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/admin/system")
async def system_info():
    """Información del sistema"""
    return JSONResponse({
        "creador": CREADOR,
        "institucion": "Uniagraria",
        "proyecto": "Asistente Financiero Institucional",
        "desarrollador": "Julian Camilo Quintero Martinez",
        "version": "2.0 - Memoria Multi-Usuario",
        "database": "Neon PostgreSQL"
    })

# Montar Gradio
app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print("="*60)
    print("🚀 ASISTENTE FINANCIERO UNIAGRARIA")
    print("="*60)
    print(f"👨‍💻 DESARROLLADO POR: {CREADOR}")
    print("="*60)
    print(f"📡 Puerto: {port}")
    print(f"📦 Base de datos: Neon PostgreSQL")
    print(f"🧠 MEMORIA MULTI-USUARIO ACTIVADA")
    print(f"👥 Cada usuario tiene su propia memoria")
    print(f"💾 Los datos persisten para siempre")
    print("="*60)
    print("📊 Endpoints:")
    print("   - /           → Información del sistema")
    print("   - /gradio     → Interfaz de chat")
    print("   - /health     → Health check")
    print("   - /admin/users → Lista de usuarios")
    print("   - /admin/system → Info del sistema")
    print("="*60)
    
    uvicorn.run(app, host="0.0.0.0", port=port)
