import gradio as gr
import requests
import os
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
import uvicorn

# ─────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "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")
API_URL  = "https://router.huggingface.co/v1/chat/completions"
MODEL    = "meta-llama/Llama-3.1-8B-Instruct"

HF_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type":  "application/json"
}

SYSTEM_PROMPT = (
    "Eres el Asistente Financiero Institucional de Uniagraria, "
    "desarrollado por Julian Camilo Quintero Martinez como proyecto tecnológico institucional. "
    "Responde SIEMPRE en español, con claridad profesional, precisión técnica y enfoque ejecutivo. "
    "Especialízate en finanzas corporativas, contabilidad, inversiones y economía. "
    "Brinda explicaciones estratégicas y prácticas. "
    "Máximo 3 párrafos por respuesta."
)

whatsapp_histories = {}

# ─────────────────────────────────────────
# FUNCIÓN CENTRAL DE IA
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
            "model":       MODEL,
            "messages":    messages,
            "max_tokens":  500,
            "temperature": 0.7,
            "stream":      False
        }

        resp = requests.post(API_URL, headers=HF_HEADERS, json=payload, timeout=60)

        if resp.status_code == 503:
            return "⏳ Modelo cargándose. Espera 20 segundos e intenta de nuevo."
        if resp.status_code == 401:
            return "❌ Token de HuggingFace inválido o expirado."
        if resp.status_code == 429:
            return "⚠️ Límite de solicitudes alcanzado. Espera un momento."
        if resp.status_code != 200:
            return f"Error {resp.status_code}: {resp.text[:200]}"

        answer = resp.json()["choices"][0]["message"]["content"].strip()
        return answer or "No se generó respuesta. Intenta de nuevo."

    except requests.exceptions.Timeout:
        return "⏱️ Tiempo de espera agotado. Intenta de nuevo."
    except requests.exceptions.ConnectionError:
        return "🌐 Error de conexión."
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ─────────────────────────────────────────
# FASTAPI — mismo proceso, mismo puerto
# ─────────────────────────────────────────
app = FastAPI()

@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):
    form = await request.form()
    incoming_msg = form.get("Body", "").strip()
    sender       = form.get("From", "unknown")

    print(f"📱 WhatsApp [{sender}]: {incoming_msg[:80]}")

    history = whatsapp_histories.get(sender, [])
    answer  = ask_llm(incoming_msg, history)

    history.append((incoming_msg, answer))
    whatsapp_histories[sender] = history[-10:]

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
<Message>{answer}</Message>
</Response>"""

    return Response(content=twiml, media_type="text/xml")


@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")


# ─────────────────────────────────────────
# GRADIO — INTERFAZ INSTITUCIONAL PREMIUM
# ─────────────────────────────────────────
def gradio_respond(message, chat_history):
    if not message or not message.strip():
        return "", chat_history

    answer = ask_llm(message, chat_history)
    chat_history.append((message, answer))
    return "", chat_history


custom_css = """
body {
    background: linear-gradient(135deg, #0f3d2e, #145a32);
}

.gradio-container {
    max-width: 1000px !important;
    margin: auto !important;
}

.header {
    text-align: center;
    padding: 20px;
    color: white;
}

.footer {
    text-align: center;
    font-size: 14px;
    margin-top: 20px;
    color: #e0e0e0;
}
"""

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(),
    css=custom_css
) as demo:

    gr.HTML("""
        <div class="header">
            <h1>💰 Asistente Financiero Institucional</h1>
            <h3>Uniagraria</h3>
            <p>Plataforma desarrollada por <strong>Julian Camilo Quintero Martinez</strong></p>
        </div>
    """)

    chatbot = gr.Chatbot(height=420, bubble_full_width=False)

    with gr.Row():
        msg = gr.Textbox(
            label="Tu consulta financiera",
            placeholder="Ej: ¿Qué es el EBITDA? ¿Cómo funciona la inflación?",
            scale=4
        )
        send_btn = gr.Button("Enviar", variant="primary", scale=1)

    clear = gr.Button("🗑️ Limpiar conversación")

    gr.Examples(
        examples=[
            "¿Qué es el EBITDA?",
            "¿Cómo funciona la inflación?",
            "¿Qué es una tasa de interés compuesta?",
            "Explícame qué son los bonos del tesoro",
            "¿Qué es el ROI y cómo se calcula?"
        ],
        inputs=msg
    )

    gr.HTML("""
        <div class="footer">
            © 2026 Uniagraria · Proyecto Tecnológico Institucional<br>
            Desarrollado por Julian Camilo Quintero Martinez
        </div>
    """)

    msg.submit(gradio_respond,     [msg, chatbot], [msg, chatbot])
    send_btn.click(gradio_respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

# Montar Gradio dentro de FastAPI en la ruta "/"
app = gr.mount_gradio_app(app, demo, path="/")

# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))

    print(f"🚀 Servidor único en puerto {port}")
    print(f"📱 Webhook WhatsApp: /whatsapp")
    print(f"🌐 Interfaz web: /")

    uvicorn.run(app, host="0.0.0.0", port=port)
