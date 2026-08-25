from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Create the Hugging Face model
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1",
    task="text-generation",
    max_new_tokens=200
)

chat_model = ChatHuggingFace(llm=llm)

# Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a very polite and helpful AI assistant."),
    ("human", "{user_input}")
])

# Take input from the user
user_input = input("You: ")

# Format the prompt
formatted_prompt = prompt.invoke({
    "user_input": user_input
})

# Send the formatted prompt to the model
response = chat_model.invoke(formatted_prompt)

# Print the response
print("AI:", response.content)