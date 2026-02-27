import gradio as gr
import requests
import os
import threading
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse

# ─────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────
HF_TOKEN    = os.environ.get("HF_TOKEN", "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")
API_URL     = "https://router.huggingface.co/v1/chat/completions"
MODEL       = "meta-llama/Llama-3.1-8B-Instruct"

HF_HEADERS  = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type":  "application/json"
}

SYSTEM_PROMPT = (
    "Eres un asistente financiero experto de Uniagraria. "
    "Responde SIEMPRE en español, de forma clara, educativa y concisa. "
    "Especialízate en finanzas corporativas, inversiones, economía y contabilidad. "
    "Máximo 3 párrafos por respuesta."
)

# Historial por número de WhatsApp  {numero: [(user, bot), ...]}
whatsapp_histories = {}

print(f"🚀 Chatbot Financiero Uniagraria")
print(f"📡 HF URL: {API_URL} | Modelo: {MODEL}")


# ─────────────────────────────────────────
# FUNCIÓN CENTRAL DE IA
# ─────────────────────────────────────────
def ask_llm(message: str, history: list) -> str:
    """Llama al LLM y devuelve la respuesta en texto."""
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
# FLASK — WEBHOOK WHATSAPP (puerto 5000)
# ─────────────────────────────────────────
flask_app = Flask(__name__)

@flask_app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    incoming_msg = request.form.get("Body", "").strip()
    sender       = request.form.get("From", "unknown")  # ej: whatsapp:+57300...

    print(f"📱 WhatsApp de {sender}: {incoming_msg[:60]}")

    # Recuperar historial del remitente
    history = whatsapp_histories.get(sender, [])

    # Obtener respuesta IA
    answer = ask_llm(incoming_msg, history)

    # Guardar en historial (máx 10 turnos)
    history.append((incoming_msg, answer))
    whatsapp_histories[sender] = history[-10:]

    # Responder a Twilio
    twiml = MessagingResponse()
    twiml.message(answer)
    return str(twiml), 200, {"Content-Type": "text/xml"}

@flask_app.route("/ping")
def ping():
    return "OK", 200

def run_flask():
    flask_app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)


# ─────────────────────────────────────────
# GRADIO — INTERFAZ WEB (puerto principal)
# ─────────────────────────────────────────
def gradio_respond(message, chat_history):
    if not message or not message.strip():
        return "", chat_history
    answer = ask_llm(message, chat_history)
    chat_history.append((message, answer))
    return "", chat_history

with gr.Blocks(title="Chatbot Financiero Uniagraria", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    ### Pregúntame sobre finanzas, inversiones y economía
    """)

    chatbot = gr.Chatbot(height=400, bubble_full_width=False)

    with gr.Row():
        msg = gr.Textbox(
            label="Tu pregunta",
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

    msg.submit(gradio_respond, [msg, chatbot], [msg, chatbot])
    send_btn.click(gradio_respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)


# ─────────────────────────────────────────
# ARRANQUE
# ─────────────────────────────────────────
if __name__ == "__main__":
    # Flask en hilo separado (puerto 5000 → webhook WhatsApp)
    t = threading.Thread(target=run_flask, daemon=True)
    t.start()
    print("✅ Flask webhook corriendo en :5000/whatsapp")

    # Gradio en puerto principal (Render usa PORT)
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port, quiet=True)
