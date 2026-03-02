import gradio as gr
import requests
import os
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
import uvicorn

# ─────────────────────────────────────────
# CONFIGURACIÓN final 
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
    "Responde SIEMPRE en español, de forma ejecutiva, clara y profesional. "
    "Especialízate en finanzas corporativas, inversiones, economía y contabilidad. "
    "Máximo 3 párrafos por respuesta."
)

whatsapp_histories = {}

# ─────────────────────────────────────────
# FUNCIÓN CENTRAL DE IA (NO MODIFICADA)
# ─────────────────────────────────────────
def ask_llm(message: str, history: list) -> str:
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for user_msg, bot_msg in history[-4:]:
            messages.append({"role": "user",      "content": user_msg})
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
# FASTAPI — SIN CAMBIOS
# ─────────────────────────────────────────
app = FastAPI(title="Asistente Financiero Institucional Uniagraria")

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
<Response><Message>{answer}</Message></Response>"""
    return Response(content=twiml, media_type="text/xml")

@app.get("/ping")
async def ping():
    return PlainTextResponse("OK")


# ─────────────────────────────────────────
# INTERFAZ ULTRA INSTITUCIONAL PREMIUM
# ─────────────────────────────────────────

def gradio_respond(message, chat_history, image):
    if not message and image is None:
        return "", chat_history

    history = chat_history or []

    # Si el usuario adjunta imagen
    if image:
        message = f"{message}\n\n[El usuario adjuntó una imagen para análisis financiero.]"

    answer = ask_llm(message, history)
    history.append((message, answer))
    return "", history


custom_css = """
body {
    background: linear-gradient(135deg,#0f3d2e,#145a32,#1e8449);
    font-family: 'Segoe UI', sans-serif;
}

.gradio-container {
    max-width: 1200px !important;
    margin: auto;
}

#header-box {
    background: white;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 20px;
}

footer {visibility: hidden;}
"""

with gr.Blocks(
    title="Asistente Financiero Institucional Uniagraria",
    theme=gr.themes.Soft(primary_hue="green"),
    css=custom_css
) as demo:

    with gr.Column(elem_id="header-box"):
        gr.Markdown("""
        # 💰 Asistente Financiero Institucional Uniagraria  
        ### Sistema Inteligente de Consultoría Financiera  
        #### Desarrollado por **Julian Camilo Quintero Martinez**
        """)

    chatbot = gr.Chatbot(
        height=500,
        bubble_full_width=False,
        avatar_images=(None, None)
    )

    with gr.Row():
        msg = gr.Textbox(
            label="Consulta Financiera",
            placeholder="Ej: ¿Cómo se calcula el WACC? ¿Qué es el ROI?",
            scale=4
        )
        image = gr.Image(
            label="Adjuntar imagen (opcional)",
            type="filepath",
            scale=2
        )

    with gr.Row():
        send_btn = gr.Button("Enviar Consulta", variant="primary")
        clear = gr.Button("🗑️ Limpiar conversación")

    gr.Markdown("🟢 Sistema activo | IA operativa | Proyecto institucional Uniagraria")

    gr.Examples(
        examples=[
            "¿Qué es el EBITDA?",
            "Explícame el WACC",
            "¿Cómo se calcula el VAN?",
            "¿Qué es el ROI?",
            "Diferencia entre TIR y VAN"
        ],
        inputs=msg
    )

    msg.submit(gradio_respond,     [msg, chatbot, image], [msg, chatbot])
    send_btn.click(gradio_respond, [msg, chatbot, image], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

    gr.Markdown("""
    ---
    © 2026 Uniagraria  
    Plataforma desarrollada como proyecto tecnológico académico.
    """)

# Montar Gradio dentro de FastAPI en la ruta "/"
app = gr.mount_gradio_app(app, demo, path="/")


# ─────────────────────────────────────────
# ARRANQUE — SIN CAMBIOS
# ─────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print(f"🚀 Servidor único en puerto {port}")
    print(f"📱 Webhook WhatsApp: /whatsapp")
    print(f"🌐 Interfaz web: /")
    uvicorn.run(app, host="0.0.0.0", port=port)
