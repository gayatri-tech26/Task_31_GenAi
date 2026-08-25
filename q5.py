import os
from dotenv import load_dotenv

from langchain_huggingface import (
    HuggingFaceEndpoint,
    HuggingFacePipeline,
    ChatHuggingFace
)

from langchain_core.prompts import ChatPromptTemplate


# Load environment variables from .env
load_dotenv()


# Create a polite prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a very polite and helpful AI assistant."),
    ("human", "{user_input}")
])


# Function for API Mode
def create_api_model():

    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

    # Check whether API token exists
    if not token:
        raise ValueError(
            "Hugging Face API token is missing. "
            "Please add it to the .env file."
        )

    llm = HuggingFaceEndpoint(
        repo_id="deepseek-ai/DeepSeek-R1",
        task="text-generation",
        max_new_tokens=250
    )

    return ChatHuggingFace(llm=llm)


# Function for Local Mode
def create_local_model():

    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 250,
            "temperature": 0.7
        }
    )

    return ChatHuggingFace(llm=llm)


# Display options
print("===== Dual Mode AI Chatbot =====")
print("1. API Mode - DeepSeek-R1")
print("2. Local Mode - TinyLlama")

choice = input("Choose mode (1 or 2): ")


# Create selected model
try:

    if choice == "1":
        print("Starting API Mode...")
        chat_model = create_api_model()

    elif choice == "2":
        print("Starting Local Mode...")
        chat_model = create_local_model()

    else:
        print("Invalid choice!")
        exit()


except Exception as e:
    print("Error while loading model:", e)
    exit()


print("\nChatbot is ready!")
print("Type 'exit' to stop.\n")


# Main chatbot loop
while True:

    user_input = input("You: ")

    # Exit condition
    if user_input.lower() == "exit":
        print("AI: Goodbye! Have a nice day.")
        break

    try:
        # Create formatted prompt
        formatted_prompt = prompt.invoke({
            "user_input": user_input
        })

        # Send it to the selected model
        response = chat_model.invoke(formatted_prompt)

        # Display AI response
        print("AI:", response.content)

    except Exception as e:
        print("Error:", e)