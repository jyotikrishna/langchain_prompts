from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import load_prompt
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-4-31B-it",
    task="text-generation",
    provider="auto",
    max_new_tokens=256,
    temperature=0.2,
)

model = ChatHuggingFace(llm=llm)

while True:
    user_input = input('You:')
    if user_input == 'exit':
        break
    result = model.invoke(user_input)
    print("AI:", result.content)
