import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# Configuración
HF_TOKEN = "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"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("🚀 Iniciando...")

# Cargar modelo (versión simplificada)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    token=HF_TOKEN,
    trust_remote_code=True
)
print("✅ Modelo listo")

def chat(message, history):
    if not message:
        return "", history
    prompt = f"<|user|>\n{message}\n<|assistant|>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).split("<|assistant|>")[-1].strip()
    history.append((message, response))
    return "", history

# Interfaz
with gr.Blocks() as demo:
    gr.Markdown("# Chatbot Financiero")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Pregunta")
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    # Usar el puerto de Render o 10000 por defecto
    port = int(os.environ.get("PORT", 10000))
    print(f"Abriendo puerto {port}...")
    demo.launch(server_name="0.0.0.0", server_port=port)
