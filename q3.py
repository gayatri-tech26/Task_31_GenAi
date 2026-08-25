from dotenv import load_dotenv
from langchain_huggingface import (
    HuggingFaceEndpoint,
    HuggingFacePipeline,
    ChatHuggingFace
)

# Load environment variables
load_dotenv()

question = "What is the difference between AI and Machine Learning?"

# ---------------- API MODEL ----------------

api_llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1",
    task="text-generation",
    max_new_tokens=250
)

api_chat = ChatHuggingFace(llm=api_llm)

api_response = api_chat.invoke(question)


# ---------------- LOCAL MODEL ----------------

local_llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 250,
        "temperature": 0.7
    }
)

local_chat = ChatHuggingFace(llm=local_llm)

local_response = local_chat.invoke(question)


# ---------------- RESULTS ----------------

print("\nAPI Model Response:")
print(api_response.content)

print("\nLocal Model Response:")
print(local_response.content)

#The API model DeepSeek-R1 generally provides a more detailed and accurate answer because it is a much larger and more powerful model. TinyLlama is smaller, so its answers may be simpler and less detailed. The API model requires an internet connection, while TinyLlama can run locally after downloading. Speed depends on the internet connection and the computer's hardware.