def expand_query(question: str) -> str:
    prompt = (
        "Reescribe la siguiente pregunta añadiendo contexto relevante y "
        "traduciendo términos coloquiales a lenguaje técnico. "
        "Devuelve solo la consulta reescrita.\n\n"
        f"Original: {question}\n\nReescrita:"
    )
    out = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return out.choices[0].message.content