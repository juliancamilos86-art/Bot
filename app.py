import gradio as gr
import requests
import os

# Configuración - MODELO CONFIRMADO QUE FUNCIONA
HF_TOKEN = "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"
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"  # ¡ESTE SÍ FUNCIONA!

# URL de la API de Hugging Face Inference Providers
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

print(f"🚀 Iniciando Chatbot con modelo: {MODEL_NAME}")
print(f"🔑 Token válido con permisos de Inference Providers")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Formato del prompt para Qwen
        prompt = f"<|im_start|>system\nEres un asistente financiero experto de Uniagraria. Responde de forma clara y concisa.<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 200,
                "temperature": 0.7,
                "top_p": 0.9,
                "do_sample": True,
            }
        }
        
        print(f"📤 Enviando pregunta...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        # Extraer respuesta
        if isinstance(result, list):
            generated_text = result[0]["generated_text"]
        else:
            generated_text = result["generated_text"]
        
        answer = generated_text.split("<|im_start|>assistant\n")[-1].strip()
        return answer if answer else "No pude generar una respuesta."
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return f"❌ El modelo no está disponible. Contacta al administrador."
        return f"❌ Error HTTP: {e.response.status_code}"
    except requests.exceptions.Timeout:
        return "⏱️ La API está tardando mucho. Intenta de nuevo."
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Interfaz de usuario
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
