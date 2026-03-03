import gradio as gr
import requests
import os
import psycopg2
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, JSONResponse, HTMLResponse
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
    "Eres el Asistente Financiero Institucional de Uniagraria. "
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional. y en cualquier idioma si te lo piden. "
    "Especialízate en finanzas corporativas, inversiones, economía, contabilidad. "
    "Debes usar el historial de conversación como memoria válida del usuario durante esta sesión. "
    "Si el usuario proporciona información como códigos o datos propios, puedes recordarlos dentro de la conversación. "
    "Si el usuario pregunta quién te creó, menciona a Julian Camilo Quintero Martinez. "
    "Nunca inventes saldos bancarios ni datos financieros reales. "
    "Máximo 3 párrafos por respuesta."
)

# ─────────────────────────────────────────
# HTML PERSONALIZADO PARA UNIAGRARIA (COLOR VERDE)
# ─────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Asistente Financiero Institucional | Uniagraria</title>
    
    <!-- Bootstrap 5 -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/css/bootstrap.min.css" rel="stylesheet">
    <!-- Font Awesome -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;600;700&display=swap" rel="stylesheet">
    
    <style>
        :root {
            --uniagraria-green: #2e7d32;
            --uniagraria-green-light: #4caf50;
            --uniagraria-green-dark: #1b5e20;
            --uniagraria-gold: #ffb300;
            --uniagraria-light: #f8f9fa;
            --uniagraria-dark: #1e2a3a;
        }
        
        body {
            font-family: 'Montserrat', sans-serif;
            background: linear-gradient(135deg, var(--uniagraria-green-dark) 0%, var(--uniagraria-green) 100%);
            min-height: 100vh;
        }
        
        .navbar-uniagraria {
            background: rgba(27, 94, 32, 0.95);
            backdrop-filter: blur(10px);
            border-bottom: 3px solid var(--uniagraria-gold);
            padding: 1rem 0;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }
        
        .navbar-brand {
            color: white !important;
            font-weight: 700;
            font-size: 1.5rem;
            letter-spacing: 1px;
        }
        
        .navbar-brand i {
            color: var(--uniagraria-gold);
            margin-right: 10px;
            font-size: 2rem;
        }
        
        .chat-container {
            max-width: 900px;
            margin: 30px auto;
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.3);
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .chat-box {
            background: white;
            border-radius: 15px;
            height: 450px;
            overflow-y: auto;
            padding: 20px;
            border: 2px solid var(--uniagraria-gold);
            margin-bottom: 20px;
            scroll-behavior: smooth;
        }
        
        .message {
            padding: 12px 18px;
            border-radius: 18px;
            max-width: 80%;
            margin-bottom: 10px;
            animation: fadeIn 0.3s ease;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        
        .user-message {
            background: var(--uniagraria-green);
            color: white;
            margin-left: auto;
            border-bottom-right-radius: 5px;
        }
        
        .bot-message {
            background: var(--uniagraria-light);
            color: var(--uniagraria-dark);
            border: 1px solid #dee2e6;
            margin-right: auto;
            border-bottom-left-radius: 5px;
        }
        
        .bot-message i {
            color: var(--uniagraria-gold);
            margin-right: 8px;
        }
        
        .input-group-custom {
            background: white;
            border-radius: 50px;
            padding: 5px;
            border: 2px solid var(--uniagraria-gold);
        }
        
        .input-group-custom textarea {
            border: none;
            border-radius: 50px;
            padding: 12px 20px;
            resize: none;
            font-size: 1rem;
        }
        
        .input-group-custom textarea:focus {
            outline: none;
            box-shadow: none;
        }
        
        .btn-uniagraria {
            background: var(--uniagraria-green);
            color: white;
            border-radius: 50px;
            padding: 12px 30px;
            border: none;
            font-weight: 600;
            transition: all 0.3s;
        }
        
        .btn-uniagraria:hover {
            background: var(--uniagraria-gold);
            color: var(--uniagraria-green-dark);
            transform: translateY(-2px);
        }
        
        .btn-outline-uniagraria {
            background: transparent;
            border: 2px solid var(--uniagraria-gold);
            color: var(--uniagraria-gold);
            border-radius: 50px;
            padding: 10px 20px;
            font-weight: 600;
            transition: all 0.3s;
        }
        
        .btn-outline-uniagraria:hover {
            background: var(--uniagraria-gold);
            color: var(--uniagraria-green-dark);
        }
        
        .image-preview {
            max-width: 150px;
            max-height: 150px;
            border-radius: 10px;
            border: 3px solid var(--uniagraria-gold);
            margin-top: 10px;
        }
        
        .footer-uniagraria {
            text-align: center;
            color: rgba(255,255,255,0.7);
            padding: 20px;
            font-size: 0.9rem;
        }
        
        .footer-uniagraria i {
            color: var(--uniagraria-gold);
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .chat-box::-webkit-scrollbar {
            width: 8px;
        }
        
        .chat-box::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 10px;
        }
        
        .chat-box::-webkit-scrollbar-thumb {
            background: var(--uniagraria-gold);
            border-radius: 10px;
        }
        
        .chat-box::-webkit-scrollbar-thumb:hover {
            background: var(--uniagraria-green);
        }
    </style>
</head>
<body>

    <nav class="navbar navbar-uniagraria">
        <div class="container">
            <span class="navbar-brand">
                <i class="fas fa-university"></i>
                Asistente Financiero Institucional | Uniagraria
            </span>
        </div>
    </nav>

    <div class="container">
        <div class="chat-container">
            
            <div class="chat-box" id="chatBox">
                <div class="message bot-message">
                    <i class="fas fa-robot"></i>
                    👋 ¡Bienvenido al Asistente Financiero Institucional de Uniagraria!<br>
                    Estoy aquí para ayudarte con:
                    <ul class="mt-2 mb-0">
                        <li>📊 Finanzas corporativas</li>
                        <li>💹 Inversiones</li>
                        <li>📈 Economía</li>
                        <li>🧾 Contabilidad</li>
                    </ul>
                    ¿En qué puedo ayudarte hoy?
                </div>
            </div>

            <div class="input-group-custom d-flex align-items-center mb-3">
                <textarea id="userInput" class="form-control" placeholder="Ej: hola soy Ana, mi código es ABC123" rows="1"></textarea>
                <button class="btn-uniagraria ms-2" onclick="sendMessage()">
                    <i class="fas fa-paper-plane"></i> Enviar
                </button>
            </div>

            <div class="row g-2 align-items-center">
                <div class="col-md-6">
                    <div class="d-flex gap-2">
                        <input type="file" id="imageInput" accept="image/*" class="form-control" style="display: none;">
                        <button class="btn-outline-uniagraria" onclick="document.getElementById('imageInput').click()">
                            <i class="fas fa-image"></i> Adjuntar imagen
                        </button>
                        <button class="btn-outline-uniagraria" onclick="clearChat()">
                            <i class="fas fa-trash"></i> Limpiar
                        </button>
                    </div>
                </div>
                <div class="col-md-6 text-md-end">
                    <small class="text-white-50">
                        <i class="fas fa-history"></i> Memoria por usuario activada
                    </small>
                </div>
            </div>

            <div id="preview" class="mt-3"></div>
        </div>
    </div>

    <footer class="footer-uniagraria">
        <i class="fas fa-copyright"></i> 2026 Uniagraria · Proyecto institucional desarrollado por 
        <span style="color: var(--uniagraria-gold); font-weight: 600;">Julian Camilo Quintero Martinez</span>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/js/bootstrap.bundle.min.js"></script>
    
    <script>
        let sessionId = localStorage.getItem('sessionId');
        if (!sessionId) {
            sessionId = 'session_' + Math.random().toString(36).substring(2, 15);
            localStorage.setItem('sessionId', sessionId);
        }

        document.getElementById('userInput').addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = (this.scrollHeight) + 'px';
        });

        document.getElementById('userInput').addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        document.getElementById('imageInput').addEventListener('change', function(e) {
            const preview = document.getElementById('preview');
            preview.innerHTML = '';
            
            if (this.files && this.files[0]) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    const img = document.createElement('img');
                    img.src = e.target.result;
                    img.className = 'image-preview';
                    preview.appendChild(img);
                }
                reader.readAsDataURL(this.files[0]);
            }
        });

        function sendMessage() {
            const input = document.getElementById('userInput');
            const message = input.value.trim();
            const fileInput = document.getElementById('imageInput');
            const chatBox = document.getElementById('chatBox');

            if (!message && !fileInput.files[0]) return;

            const userDiv = document.createElement('div');
            userDiv.className = 'message user-message';
            
            if (message) {
                userDiv.innerHTML = message;
            }
            
            if (fileInput.files[0]) {
                const img = document.createElement('img');
                img.src = URL.createObjectURL(fileInput.files[0]);
                img.style.maxWidth = '150px';
                img.style.borderRadius = '10px';
                img.style.marginTop = '10px';
                userDiv.appendChild(document.createElement('br'));
                userDiv.appendChild(img);
            }
            
            chatBox.appendChild(userDiv);
            chatBox.scrollTop = chatBox.scrollHeight;

            const formData = new FormData();
            formData.append('message', message);
            formData.append('session_id', sessionId);
            if (fileInput.files[0]) {
                formData.append('image', fileInput.files[0]);
            }

            fetch('/chat', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                const botDiv = document.createElement('div');
                botDiv.className = 'message bot-message';
                botDiv.innerHTML = '<i class="fas fa-robot"></i> ' + data.response;
                chatBox.appendChild(botDiv);
                chatBox.scrollTop = chatBox.scrollHeight;
            })
            .catch(error => {
                console.error('Error:', error);
                const errorDiv = document.createElement('div');
                errorDiv.className = 'message bot-message';
                errorDiv.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Error al conectar con el servidor';
                chatBox.appendChild(errorDiv);
            });

            input.value = '';
            input.style.height = 'auto';
            fileInput.value = '';
            document.getElementById('preview').innerHTML = '';
        }

        function clearChat() {
            if (confirm('¿Estás seguro de limpiar la conversación?')) {
                document.getElementById('chatBox').innerHTML = `
                    <div class="message bot-message">
                        <i class="fas fa-robot"></i>
                        Conversación limpiada. ¿En qué puedo ayudarte?
                    </div>
                `;
            }
        }
    </script>
</body>
</html>
"""

# ─────────────────────────────────────────
# BASE DE DATOS NEON - VERSIÓN CON MIGRACIÓN
# ─────────────────────────────────────────

def get_db_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")

def init_db():
    """Inicializa las tablas y migra datos existentes"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Verificar si la tabla chat_history existe
    cur.execute("""
        SELECT EXISTS (
            SELECT FROM information_schema.tables 
            WHERE table_name = 'chat_history'
        );
    """)
    table_exists = cur.fetchone()[0]
    
    if table_exists:
        # Verificar las columnas actuales
        cur.execute("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'chat_history'
        """)
        columns = [row[0] for row in cur.fetchall()]
        print(f"📊 Columnas actuales en chat_history: {columns}")
        
        # Si no tiene session_id, crear nueva tabla y migrar
        if 'session_id' not in columns:
            print("🔄 Migrando base de datos a nuevo formato...")
            
            # Crear tabla temporal
            cur.execute("""
                CREATE TABLE chat_history_new (
                    id SERIAL PRIMARY KEY,
                    session_id TEXT,
                    channel TEXT,
                    user_message TEXT,
                    bot_response TEXT,
                    image_uploaded BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Migrar datos existentes (usando user_id como session_id)
            cur.execute("""
                INSERT INTO chat_history_new (session_id, channel, user_message, bot_response, image_uploaded, created_at)
                SELECT user_id, channel, user_message, bot_response, image_uploaded, created_at
                FROM chat_history;
            """)
            
            # Renombrar tablas
            cur.execute("DROP TABLE chat_history;")
            cur.execute("ALTER TABLE chat_history_new RENAME TO chat_history;")
            
            print("✅ Migración completada")
    else:
        # Crear tabla nueva
        cur.execute("""
            CREATE TABLE chat_history (
                id SERIAL PRIMARY KEY,
                session_id TEXT,
                channel TEXT,
                user_message TEXT,
                bot_response TEXT,
                image_uploaded BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        print("✅ Tabla chat_history creada")
    
    # Crear tabla users si no existe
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
    
    # Crear índices
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history(session_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_session ON users(session_id);")
    
    conn.commit()
    cur.close()
    conn.close()
    print("✅ Base de datos inicializada correctamente")

# Ejecutar migración al iniciar
init_db()

def save_to_db(session_id, channel, user_message, bot_response, image_flag=False):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO chat_history 
            (session_id, channel, user_message, bot_response, image_uploaded, created_at)
            VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
        """, (session_id, channel, user_message, bot_response, image_flag))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ Error DB: {e}")

def get_last_messages(session_id, limit=10):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT user_message, bot_response
            FROM chat_history
            WHERE session_id = %s
            ORDER BY created_at ASC
            LIMIT %s
        """, (session_id, limit))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Exception as e:
        print(f"Error obteniendo historial: {e}")
        return []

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

def ask_llm(user_name: str, user_code: str, message: str, history: list) -> str:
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

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_TEMPLATE

@app.post("/chat")
async def chat(request: Request):
    form = await request.form()
    message = form.get("message", "").strip()
    session_id = form.get("session_id", str(uuid.uuid4()))
    
    user_id, user_name, user_code = get_or_create_user(session_id)
    history = get_last_messages(session_id)
    extracted = extract_info_from_message(message)
    
    if extracted["name"] and not user_name:
        update_user_info(user_id, user_name=extracted["name"])
        user_name = extracted["name"]
    if extracted["code"] and not user_code:
        update_user_info(user_id, user_code=extracted["code"])
        user_code = extracted["code"]
    
    answer = ask_llm(user_name, user_code, message, history)
    save_to_db(session_id, "web", message, answer)
    
    return JSONResponse({"response": answer})

@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):
    form = await request.form()
    incoming_msg = form.get("Body", "").strip()
    sender = form.get("From", "unknown")
    
    session_id = f"wa_{sender.replace('+', '')}"
    user_id, user_name, user_code = get_or_create_user(session_id)
    history = get_last_messages(session_id)
    extracted = extract_info_from_message(incoming_msg)
    
    if extracted["name"] and not user_name:
        update_user_info(user_id, user_name=extracted["name"])
        user_name = extracted["name"]
    if extracted["code"] and not user_code:
        update_user_info(user_id, user_code=extracted["code"])
        user_code = extracted["code"]
    
    answer = ask_llm(user_name, user_code, incoming_msg, history)
    save_to_db(session_id, "whatsapp", incoming_msg, answer)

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

    cur.close()
    conn.close()

    return JSONResponse({
        "total_messages": total,
        "total_users": total_users,
        "by_channel": {r[0]: r[1] for r in rows}
    })

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print("="*60)
    print("🚀 ASISTENTE FINANCIERO UNIAGRARIA")
    print("="*60)
    print("🎨 Colores institucionales: VERDE")
    print(f"📡 Puerto: {port}")
    print("✅ Migración automática de base de datos")
    print("✅ WhatsApp/Thilio: FUNCIONA")
    print("✅ Web: Interfaz Uniagraria")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=port)
