from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

# Load TinyLlama locally
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

# Convert into a chat model
chat_model = ChatHuggingFace(llm=llm)

# Ask the model
response = chat_model.invoke("Introduce Yourself in 100 words")

# Print response
print(response.content)