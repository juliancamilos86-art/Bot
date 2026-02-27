import gradio as gr
import requests
import os

# Configuración
HF_TOKEN = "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"
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

# URL CORRECTA para Inference API
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"
headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

print(f"🚀 Chatbot Financiero Uniagraria")
print(f"📡 URL: {API_URL}")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Formato específico para Phi-3
        prompt = f"<|user|>\n{message}<|end|>\n<|assistant|>\n"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 300,
                "temperature": 0.7,
                "top_p": 0.9,
                "do_sample": True,
                "return_full_text": False,  # Solo devuelve la respuesta, no el prompt
            },
            "options": {
                "wait_for_model": True  # Espera si el modelo está cargando
            }
        }
        
        print(f"📤 Enviando pregunta: {message[:50]}...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        
        print(f"📥 Status: {response.status_code}")

        # Modelo cargándose
        if response.status_code == 503:
            return "⏳ El modelo está cargándose. Espera 30 segundos y vuelve a intentar."
        
        # Error de autenticación
        if response.status_code == 401:
            return "❌ Token de HuggingFace inválido o expirado."

        # Error de cuota
        if response.status_code == 429:
            return "⚠️ Límite de solicitudes alcanzado. Espera un momento."

        if response.status_code != 200:
            return f"Error {response.status_code}: {response.text[:200]}"
            
        result = response.json()
        print(f"📦 Respuesta recibida: {str(result)[:100]}")
        
        # Extraer respuesta
        if isinstance(result, list) and len(result) > 0:
            generated_text = result[0].get("generated_text", "")
        elif isinstance(result, dict):
            generated_text = result.get("generated_text", "")
        else:
            return "No pude interpretar la respuesta del modelo."

        # Limpiar texto generado
        answer = generated_text.strip()
        
        # Si accidentalmente incluye el prompt, cortarlo
        if "<|assistant|>" in answer:
            answer = answer.split("<|assistant|>")[-1].strip()
        
        return answer if answer else "No pude generar una respuesta. Intenta de nuevo."
        
    except requests.exceptions.Timeout:
        return "⏱️ Tiempo de espera agotado (60s). El modelo puede estar sobrecargado."
    except requests.exceptions.ConnectionError:
        return "🌐 Error de conexión. Verifica tu internet."
    except Exception as e:
        return f"❌ Error inesperado: {str(e)}"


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
