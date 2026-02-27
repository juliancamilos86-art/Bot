import gradio as gr
import requests
import os

# Configuración - USANDO LA API ORIGINAL QUE SÍ FUNCIONA
HF_TOKEN = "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"
MODEL_NAME = "microsoft/phi-2"  # Volvemos a phi-2 que es excelente para finanzas

# API ORIGINAL de Hugging Face (la que siempre ha funcionado)
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

print(f"🚀 Usando modelo: {MODEL_NAME}")
print(f"🔑 Conectando a API original de Hugging Face...")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Prompt para finanzas
        prompt = f"Instrucción: Eres un asistente financiero experto. Responde:\nPregunta: {message}\nRespuesta:"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 200,
                "temperature": 0.7,
                "top_p": 0.9,
            }
        }
        
        print(f"📤 Enviando: {message}")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        
        # Si el modelo está cargándose, esperar
        if response.status_code == 503:
            return "⏳ El modelo está cargándose. Espera 20 segundos y vuelve a intentar."
        
        response.raise_for_status()
        result = response.json()
        
        # Extraer respuesta
        if isinstance(result, list):
            generated_text = result[0]["generated_text"]
        else:
            generated_text = result["generated_text"]
        
        answer = generated_text.split("Respuesta:")[-1].strip()
        return answer if answer else "No pude generar una respuesta."
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            return "❌ Error de autenticación. Verifica el token."
        return f"❌ Error: {e.response.status_code}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Interfaz simple
with gr.Blocks(title="Chatbot Financiero Uniagraria") as demo:
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    ### Pregúntame sobre finanzas, inversiones y economía
    """)
    
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Tu pregunta", placeholder="Ej: ¿Qué es el EBITDA?")
    clear = gr.Button("Limpiar")
    
    def respond(message, chat_history):
        if not message:
            return "", chat_history
        response = predict(message, chat_history)
        chat_history.append((message, response))
        return "", chat_history
    
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port, quiet=True)
