import sys
from pathlib import Path

print("interpreter :", sys.prefix)
print("project     :", Path(__file__).parent.resolve())

import streamlit
import chromadb
from langchain_ollama import ChatOllama, OllamaEmbeddings

print("streamlit   :", streamlit.__version__)
print("chromadb    :", chromadb.__version__)

vector = OllamaEmbeddings(model="nomic-embed-text").embed_query("hello")
print("embedding   :", len(vector), "dimensions")

reply = ChatOllama(model="qwen3:8b", reasoning=False).invoke("Say OK")
print("chat model  :", reply.content.strip()[:40])