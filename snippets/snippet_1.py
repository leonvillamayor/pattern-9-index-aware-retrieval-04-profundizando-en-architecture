from openai import OpenAI

client = OpenAI()

def hyde(question: str, n: int = 3, temperature: float = 0.7) -> list[str]:
    prompt = (
        "Escribe una respuesta breve y factual a la siguiente pregunta, "
        "como si fuera un fragmento de una guía de viajes bien documentada. "
        "No inventes datos que no sepas con seguridad.\n\n"
        f"Pregunta: {question}\n\nRespuesta:"
    )
    out = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        n=n,
        temperature=temperature,
    )
    return [c.message.content for c in out.choices]