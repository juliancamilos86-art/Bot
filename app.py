import gradio as gr
import requests
import os

# Configuración
HF_TOKEN = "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"

# URL CORRECTA: OpenAI-compatible Chat Completions via HF Router
API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct:hf-inference"  # Modelo gratuito y confiable

headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = """Eres un asistente financiero experto de Uniagraria. 
Responde en español de forma clara y educativa sobre finanzas, inversiones, economía y contabilidad.
Sé conciso pero completo."""

print(f"🚀 Chatbot Financiero Uniagraria")
print(f"📡 URL: {API_URL}")
print(f"🤖 Modelo: {MODEL_NAME}")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Construir historial en formato OpenAI
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Agregar historial previo (últimos 4 turnos para no exceder tokens)
        for user_msg, bot_msg in history[-4:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})
        
        # Agregar mensaje actual
        messages.append({"role": "user", "content": message})
        
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "max_tokens": 400,
            "temperature": 0.7,
            "stream": False
        }
        
        print(f"📤 Pregunta: {message[:60]}...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        print(f"📥 Status: {response.status_code}")

        if response.status_code == 503:
            return "⏳ El modelo está cargándose. Espera 20 segundos e intenta de nuevo."
        if response.status_code == 401:
            return "❌ Token de HuggingFace inválido o expirado."
        if response.status_code == 429:
            return "⚠️ Límite de solicitudes alcanzado. Espera un momento e intenta de nuevo."
        if response.status_code != 200:
            return f"Error {response.status_code}: {response.text[:300]}"
            
        result = response.json()
        answer = result["choices"][0]["message"]["content"].strip()
        return answer if answer else "No se generó respuesta. Intenta de nuevo."
        
    except requests.exceptions.Timeout:
        return "⏱️ Tiempo de espera agotado. Intenta de nuevo."
    except requests.exceptions.ConnectionError:
        return "🌐 Error de conexión. Verifica tu internet."
    except KeyError as e:
        return f"❌ Respuesta inesperada del servidor: {str(e)}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


# Interfaz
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

    def respond(message, chat_history):
        if not message or not message.strip():
            return "", chat_history
        response = predict(message, chat_history)
        chat_history.append((message, response))
        return "", chat_history
    
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    send_btn.click(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port, quiet=True)
