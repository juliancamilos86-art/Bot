import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

HF_TOKEN = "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"
MODEL_NAME = "microsoft/phi-2"

print("🔄 Cargando modelo...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto", token=HF_TOKEN, trust_remote_code=True)

def chat(message, history):
    if not message.strip():
        return "", history
    prompt = f"Instrucción: Eres asistente financiero de Uniagraria.\nPregunta: {message}\nRespuesta:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=300)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).split("Respuesta:")[-1].strip()
    history.append((message, response))
    return "", history

with gr.Blocks(title="Chatbot Uniagraria") as demo:
    gr.Markdown("# 💰 Chatbot Financiero Uniagraria")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Pregunta")
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
