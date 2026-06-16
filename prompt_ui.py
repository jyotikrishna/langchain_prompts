#Static prompt

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-4-31B-it",
    task="text-generation",
    provider="auto",
    max_new_tokens=256,
    temperature=0.2,
)
model = ChatHuggingFace(llm=llm)

st.header('Research Tool')

user_input = st.text_input('Enter your prompt')

#crete button

if st.button('Summarise'):
    result = model.invoke(user_input)
    st.write(result.content)




#Best work with paid version such as OpenAI