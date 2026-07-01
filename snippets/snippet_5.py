from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List

class Entity(BaseModel):
    name: str = Field(description="Nombre canónico de la entidad")
    type: str = Field(description="Tipo: persona, lugar, evento, etc.")

class Relation(BaseModel):
    source: str
    target: str
    relation: str

class Graph(BaseModel):
    entities: List[Entity]
    relations: List[Relation]

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extrae entidades y relaciones del siguiente fragmento. "
               "Usa nombres canónicos y deduplica variantes."),
    ("human", "{chunk}")
])
llm = prompt | ChatOpenAI(model="gpt-4o").with_structured_output(Graph)
graph_doc = llm.invoke({"chunk": "Alejandro entró en Babilonia en 331 a.C..."})