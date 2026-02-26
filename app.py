import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# Configuración - MODELO MÁS RÁPIDO PARA RENDER
HF_TOKEN = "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"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Modelo ultra rápido (1.1GB)

print("🚀 Iniciando Chatbot Financiero Uniagraria...")
print(f"📥 Cargando modelo {MODEL_NAME}...")

try:
    # Cargar modelo optimizado para velocidad
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        token=HF_TOKEN,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        token=HF_TOKEN,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    print("✅ Modelo cargado exitosamente!")
    
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    raise e

def predict(message, history):
    """
    Función optimizada para respuestas rápidas
    """
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Prompt optimizado para respuestas cortas
        prompt = f"""<|system|>
Eres un asistente financiero experto de Uniagraria. Responde de forma clara y concisa.</s>
<|user|>
{message}</s>
<|assistant|>"""
        
        # Tokenizar
        inputs = tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=256
        ).to(model.device)
        
        # Generar respuesta RÁPIDA
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,  # Respuestas cortas
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decodificar
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = full_response.split("<|assistant|>")[-1].strip()
        
        # Validar respuesta
        if not response:
            response = "No pude generar una respuesta. ¿Podrías ser más específico?"
        
        return response
        
    except Exception as e:
        print(f"Error: {e}")
        return f"Error: {str(e)}"

# Interfaz ultra simple
with gr.Blocks(title="Chatbot Financiero Uniagraria", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    ### Respuestas rápidas sobre finanzas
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
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        quiet=True
    )
