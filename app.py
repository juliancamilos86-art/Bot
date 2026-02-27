import gradio as gr
import requests
import os

# Configuración
API_URL = "https://api-inference.huggingface.co/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0"
headers = {"Authorization": "Bearer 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"}

def predict(message, history):
    """Envía la pregunta a la API de Hugging Face y devuelve la respuesta."""
    if not message:
        return ""

    # Prepara el prompt en el formato que entiende TinyLlama
    prompt = f"<|user|>\n{message}\n<|assistant|>\n"

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 150,
            "temperature": 0.7,
            "do_sample": True
        }
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        response.raise_for_status()  # Lanza una excepción si hay error HTTP
        result = response.json()
        # La API puede devolver una lista o un dict, extraemos el texto
        if isinstance(result, list):
            generated_text = result[0]["generated_text"]
        else:
            generated_text = result["generated_text"]

        # Extrae solo la parte del asistente
        answer = generated_text.split("<|assistant|>")[-1].strip()
        return answer

    except requests.exceptions.RequestException as e:
        return f"Error de conexión con la API: {e}"
    except (KeyError, IndexError, TypeError) as e:
        return f"Error al procesar la respuesta de la API: {e}"

# Interfaz de usuario (igual que antes, pero sin cargar el modelo)
with gr.Blocks(title="Chatbot Financiero Uniagraria", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 💰 Chatbot Financiero Uniagraria
    ### Especializado en:
    - 📊 Análisis financiero (EBITDA, VPN, TIR, ROI)
    - 📈 Inversiones (acciones, bonos, diversificación)
    - 💵 Planificación personal (ahorro, jubilación)
    - 🏦 Finanzas corporativas
    - 📉 Economía (inflación, tasas de interés)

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
    demo.launch(server_name="0.0.0.0", server_port=port)
