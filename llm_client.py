
import time
from mock_llm import URL, post


def chat(
    system_prompt,
    user_prompt,
    max_tokens=300,
    retries=3,
    extra_user_messages=None
):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    for message in extra_user_messages or []:
        messages.append({"role": "user", "content": message})

    payload = {
        "model": "offline-mock-model",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens
    }

    headers = {
        "Authorization": "Bearer local-demo-token",
        "Content-Type": "application/json"
    }

    for attempt in range(retries):
        response = post(
            URL,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        if response.status_code == 429 and attempt < retries - 1:
            time.sleep(0.1)
            continue

        raise RuntimeError(
            f"Mock LLM request failed: {response.status_code} - {response.text}"
        )

    raise RuntimeError("Mock LLM request failed after retries.")
