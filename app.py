import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
import time

# Configuración
HF_TOKEN = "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"
MODEL_NAME = "microsoft/phi-2"  # Modelo pequeño y eficiente

print("🔄 Iniciando Chatbot Financiero Uniagraria...")
print(f"📥 Cargando modelo {MODEL_NAME}...")

try:
    # Cargar tokenizer y modelo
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
        trust_remote_code=True
    )
    
    print("✅ Modelo cargado exitosamente!")
    print("🚀 Chatbot listo para usar")
    
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    raise e

def chat(message, history):
    """Función principal del chat"""
    if not message.strip():
        return "", history
    
    try:
        # Prompt especializado en finanzas
        prompt = f"""Instrucción: Eres un asistente financiero experto de Uniagraria. 
Responde preguntas sobre finanzas, inversiones, economía y negocios de forma clara, precisa y educativa.

Pregunta: {message}

Respuesta:"""
        
        # Tokenizar
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        
        # Generar respuesta
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decodificar respuesta
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = full_response.split("Respuesta:")[-1].strip()
        
        # Si la respuesta está vacía, dar mensaje por defecto
        if not response:
            response = "Lo siento, no pude generar una respuesta. ¿Podrías reformular tu pregunta?"
        
        history.append((message, response))
        return "", history
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        history.append((message, error_msg))
        return "", history

# Interfaz de usuario mejorada
with gr.Blocks(
    title="Chatbot Financiero Uniagraria",
    theme=gr.themes.Soft(),
    css="footer {visibility: hidden}"
) as demo:
    
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    
    ### Especializado en:
    - 📊 **Análisis financiero** (EBITDA, VPN, TIR, ROI)
    - 📈 **Inversiones** (acciones, bonos, diversificación)
    - 💵 **Planificación personal** (ahorro, jubilación, presupuestos)
    - 🏦 **Finanzas corporativas** (estructura de capital, valoración)
    - 📉 **Economía** (inflación, tasas de interés, PIB)
    
    ---
    *🤖 Asistente educativo - No constituye asesoría financiera profesional*
    """)
    
    chatbot = gr.Chatbot(
        label="Conversación",
        height=450,
        bubble_full_width=False,
        avatar_images=(None, "🤖")
    )
    
    with gr.Row():
        msg = gr.Textbox(
            label="Tu pregunta financiera",
            placeholder="Ej: ¿Qué es el EBITDA y cómo se calcula?",
            scale=4,
            lines=2
        )
        submit = gr.Button("Enviar", variant="primary", scale=1)
    
    with gr.Row():
        clear = gr.Button("🧹 Limpiar conversación")
        examples = gr.Examples(
            examples=[
                ["¿Qué es el flujo de caja libre y por qué es importante?"],
                ["Explica la diferencia entre acciones comunes y preferentes"],
                ["¿Cómo calcular el Valor Presente Neto (VPN) de un proyecto?"],
                ["¿Qué es la diversificación en inversiones?"],
                ["Explica el interés compuesto con un ejemplo"],
                ["¿Qué factores afectan la tasa de cambio?"],
                ["¿Cómo analizar el estado de resultados de una empresa?"],
                ["Diferencia entre tasa fija y variable en préstamos"]
            ],
            inputs=msg,
            label="Ejemplos de preguntas"
        )
    
    # Eventos
    msg.submit(chat, [msg, chatbot], [msg, chatbot])
    submit.click(chat, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        quiet=True  # Elimina warnings innecesarios
    )
