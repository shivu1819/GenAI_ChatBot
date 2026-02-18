import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Ollama Chatbot", page_icon="🤖")

st.title("🤖 LangChain + Ollama Chatbot (Gemma 2B)")
st.write("Ask anything to the local Gemma model running via Ollama.")

# -----------------------------
# Create Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Give clear and correct answers."),
    ("human", "{input}")
])

# -----------------------------
# Load Ollama Model
# -----------------------------
try:
    llm = Ollama(model="gemma2:2b")
except Exception as e:
    st.error("❌ Ollama model not found or Ollama server not running.")
    st.stop()

# -----------------------------
# Output Parser
# -----------------------------
output_parser = StrOutputParser()

# -----------------------------
# Create Chain
# -----------------------------
chain = prompt | llm | output_parser

# -----------------------------
# User Input
# -----------------------------
user_input = st.text_input("💬 Enter your question:")

# -----------------------------
# Generate Response
# -----------------------------
if user_input:
    with st.spinner("Thinking... 🤔"):
        try:
            response = chain.invoke({"input": user_input})
            st.success("✅ AI Response:")
            st.write(response)
        except Exception as e:
            st.error("❌ Error generating response. Make sure Ollama is running.")
