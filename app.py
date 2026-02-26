import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# Configuración
HF_TOKEN = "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"
MODEL_NAME = "microsoft/phi-2"

print("🚀 Iniciando Chatbot Financiero Uniagraria...")

# Cargar modelo
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    token=HF_TOKEN,
    trust_remote_code=True
)
print("✅ Modelo cargado!")

def predict(message, history):
    """Función del chat"""
    if not message:
        return ""
    
    prompt = f"Pregunta financiera: {message}\nRespuesta:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=200)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("Respuesta:")[-1].strip()
    
    return response

# Interfaz
iface = gr.ChatInterface(
    fn=predict,
    title="💰 Chatbot Financiero Uniagraria",
    description="Pregúntame sobre finanzas, inversiones y economía",
    theme="soft"
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    iface.launch(server_name="0.0.0.0", server_port=port)
