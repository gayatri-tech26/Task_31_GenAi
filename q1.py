from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# Load API token from .env
load_dotenv()

# Connect to DeepSeek model using Hugging Face API
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1",
    task="text-generation",
    max_new_tokens=200
)

# Convert into chat model
chat_model = ChatHuggingFace(llm=llm)

# Ask the model to introduce itself
response = chat_model.invoke("Introduce yourself.")

# Print response
print(response.content)