import anthropic
import openai

def execute_anthropic(prompt, api_key, model="claude-3-opus-20240229"):
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=1000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    )
    return message.content[0].text

def execute_openai(prompt, api_key, model="openai/gpt-4.1-mini"):
    openai.api_key = api_key
    openai.api_base = "https://openrouter.ai/api/v1"
    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000,
        temperature=0,
    )
    return response.choices[0].message["content"]

def execute_openrouter(prompt, api_key, model="meta-llama/llama-4-maverick"):
    openai.api_key = api_key
    openai.api_base = "https://openrouter.ai/api/v1"
    
    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000,
        temperature=0,
    )
    return response.choices[0].message["content"]

def execute_gemini(prompt, api_key, model="google/gemini-2.5-flash-preview-05-20"):
    openai.api_key = api_key
    openai.api_base = "https://openrouter.ai/api/v1"
    
    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000,
        temperature=0,
    )
    return response.choices[0].message["content"]

def execute_openrouter2(prompt, api_key, model="meta-llama/llama-3.2-3b-instruct:free"):
    openai.api_key = api_key
    openai.api_base = "https://openrouter.ai/api/v1"
    
    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000,
        temperature=0,
    )
    return response.choices[0].message["content"]

def execute_openrouter3(prompt, api_key, model="deepseek/deepseek-chat-v3-0324:free"):
    openai.api_key = api_key
    openai.api_base = "https://openrouter.ai/api/v1"
    
    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000,
        temperature=0,
    )
    return response.choices[0].message["content"]

def execute_llm(prompt_file, api_key, provider="anthropic", model="claude-3-opus-20240229"):
    with open(prompt_file, "r") as f:
        prompt = f.read()
        if provider.lower() == "anthropic":
            return execute_anthropic(prompt, api_key, model=model)
        elif provider.lower() == "openai":
            model = model or "openai/gpt-4.1-mini"
            return execute_openai(prompt, api_key, model=model)
        elif provider.lower() == "openrouter":
            model = model or "meta-llama/llama-4-maverick"
            return execute_openrouter(prompt, api_key, model=model)
        elif provider.lower() == "openrouter2":
            model = model or "meta-llama/llama-3.2-3b-instruct:free"
            return execute_openrouter2(prompt, api_key, model=model)
        elif provider.lower() == "openrouter3":
            model = model or "deepseek/deepseek-chat-v3-0324:free"
            return execute_openrouter3(prompt, api_key, model=model)
        elif provider.lower() == "google":
            model = model or "google/gemini-2.5-flash-preview-05-20"
            return execute_gemini(prompt, api_key, model=model)
        else:
            raise ValueError("Provider must be either 'anthropic' or 'openai'")




