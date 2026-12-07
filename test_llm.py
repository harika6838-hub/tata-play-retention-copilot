
from llm_client import chat

system_prompt = "You are a helpful assistant."
user_prompt = "Say hello in one short sentence."

try:
    result = chat(system_prompt, user_prompt)
    print("LLM CONNECTION SUCCESSFUL")
    print("Response:", result)
except Exception as error:
    print("LLM CONNECTION FAILED")
    print(error)
