import gradio as gr
import requests
import os

# Configuración - MODELO CORRECTO (1.1B, NO 1TB)
HF_TOKEN = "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"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # ¡ASEGÚRATE QUE SEA 1.1B!

# URL de la API
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

print(f"🚀 Usando modelo: {MODEL_NAME}")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        prompt = f"<|user|>\n{message}\n<|assistant|>\n"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 150,
                "temperature": 0.7,
                "do_sample": True,
            }
        }
        
        print(f"📤 Enviando: {message}")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        # Extraer respuesta
        if isinstance(result, list):
            generated_text = result[0]["generated_text"]
        else:
            generated_text = result["generated_text"]
        
        answer = generated_text.split("<|assistant|>")[-1].strip()
        print(f"📥 Respuesta: {answer[:50]}...")
        return answer if answer else "No pude generar una respuesta."
        
    except requests.exceptions.HTTPError as e:
        return f"❌ Error HTTP {e.response.status_code}: Verifica que el modelo sea 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Interfaz
with gr.Blocks(title="Chatbot Financiero Uniagraria", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    ### Especializado en finanzas, inversiones y economía
    *Asistente educativo - No constituye asesoría profesional*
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
