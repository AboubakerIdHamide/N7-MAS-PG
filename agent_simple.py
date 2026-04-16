from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def rag_search_opt(query: str) -> str:
    """Recherche des informations dans le texte."""
    results = "Le personnage principale est un jeune homme nommé Jack, qui dé-couvre un ancien artefact magique. "
    return results


llm = ChatOllama(model="llama3.2:latest", temperature=0)
agent = create_react_agent(
    model=llm,
    tools=[rag_search_opt],
    prompt=(
        "Tu es un assistant spécialisé dans l'analyse de texte. "
        "Utilise l'outil rag_search_opt pour répondre aux questions en te ba-sant sur le texte. "
        "Réponds de manière précise et cite les informations du contexte."
    ),
)
