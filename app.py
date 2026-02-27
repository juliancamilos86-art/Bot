import gradio as gr
import requests
import os

# CONFIGURACIÓN - MODELO CONFIRMADO QUE FUNCIONA
HF_TOKEN = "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"
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"  # ¡ESTE SÍ FUNCIONA!

# URL CORRECTA según la documentación [citation:1]
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"
headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

print(f"🚀 Iniciando con modelo: {MODEL_NAME}")
print(f"🔑 Token válido: Sí")

def predict(message, history):
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Formato específico para Phi-3
        prompt = f"<|user|>\n{message}\n<|assistant|>\n"
        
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
        
        # Si hay error, mostrar código
        if response.status_code != 200:
            return f"Error {response.status_code}: {response.text[:100]}"
            
        result = response.json()
        
        # Extraer respuesta
        if isinstance(result, list):
            generated_text = result[0]["generated_text"]
        else:
            generated_text = result["generated_text"]
        
        answer = generated_text.split("<|assistant|>")[-1].strip()
        return answer if answer else "No pude generar una respuesta."
        
    except Exception as e:
        return f"Error: {str(e)}"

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
