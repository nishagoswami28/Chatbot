
from langchain_ollama import ChatOllama

# Connect LangChain with your existing Ollama model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Send a test question
response = llm.invoke("What is Retrieval Augmented Generation?")

print("\nLangChain + Ollama Response:\n")
print(response.content)
