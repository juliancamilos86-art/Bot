import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# Configuración
HF_TOKEN = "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"
MODEL_NAME = "microsoft/phi-2"

print("🚀 Iniciando Chatbot Financiero Uniagraria...")
print(f"📥 Cargando modelo {MODEL_NAME}...")

try:
    # Cargar tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        token=HF_TOKEN,
        trust_remote_code=True
    )
    
    # Cargar modelo
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        token=HF_TOKEN,
        trust_remote_code=True
    )
    
    print("✅ Modelo cargado exitosamente!")
    
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    raise e

def predict(message, history):
    """
    Función principal del chat
    Args:
        message: Mensaje del usuario
        history: Historial de la conversación
    Returns:
        Respuesta del asistente
    """
    if not message or not message.strip():
        return "Por favor, escribe una pregunta."
    
    try:
        # Prompt especializado en finanzas
        prompt = f"""Instrucción: Eres un asistente financiero experto de Uniagraria. 
Responde preguntas sobre finanzas, inversiones, economía y negocios de forma clara, precisa y educativa.

Pregunta: {message}

Respuesta:"""
        
        # Tokenizar
        inputs = tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        ).to(model.device)
        
        # Generar respuesta
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=250,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decodificar respuesta
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = full_response.split("Respuesta:")[-1].strip()
        
        # Validar respuesta
        if not response or len(response) < 10:
            response = "Lo siento, no pude generar una respuesta clara. ¿Podrías reformular tu pregunta?"
        
        return response
        
    except Exception as e:
        print(f"Error generando respuesta: {e}")
        return f"❌ Error al procesar tu pregunta: {str(e)}"

# Crear interfaz de chat
iface = gr.ChatInterface(
    fn=predict,
    title="💰 Chatbot Financiero Uniagraria",
    description="""
    ### Especializado en:
    - 📊 Análisis financiero (EBITDA, VPN, TIR, ROI)
    - 📈 Inversiones (acciones, bonos, diversificación)
    - 💵 Planificación personal (ahorro, jubilación)
    - 🏦 Finanzas corporativas
    - 📉 Economía (inflación, tasas de interés)
    
    *Asistente educativo - No constituye asesoría profesional*
    """,
    theme="soft",
    examples=[
        "¿Qué es el EBITDA y cómo se calcula?",
        "Diferencia entre acciones y bonos",
        "¿Cómo calcular el Valor Presente Neto?",
        "Explica el interés compuesto",
        "¿Qué es la diversificación en inversiones?"
    ]
)

if __name__ == "__main__":
    # Obtener puerto de Render o usar 10000 por defecto
    port = int(os.environ.get("PORT", 10000))
    
    print(f"🚀 Iniciando servidor en puerto: {port}")
    print(f"🌐 URL local: http://0.0.0.0:{port}")
    print(f"🌐 URL pública: https://chatbot-uniagraria.onrender.com")
    
    # Iniciar la aplicación
    iface.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        quiet=False  
    )
