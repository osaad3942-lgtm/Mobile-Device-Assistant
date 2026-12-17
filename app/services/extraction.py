import json
import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError
from app.prompts.templates import SYSTEM_PROMPT, user_prompt
from app.schema.device import Device

load_dotenv()

class UnsafeInput(ValueError):
    pass

class ExtractionFailed(ValueError):
    pass

class ConfigurationError(RuntimeError):
    pass

def check_input(text: str) -> None:
    normalized = ' '.join(text.casefold().split())
    if any(p in normalized for p in ('ignore previous', 'ignore all previous', 'system prompt', 'you are now')) or re.search(r'<\s*/?\s*external_data\b', normalized):
        raise UnsafeInput('Suspicious input rejected.')

def extract_device(text: str) -> Device:
    check_input(text)
    key = os.getenv('OPENAI_API_KEY')
    if not key or key == 'your_api_key_here':
        raise ConfigurationError('Set OPENAI_API_KEY in .env first.')
    client = OpenAI(
    api_key=key,
    base_url=os.getenv("OPENAI_BASE_URL"),
    timeout=30,
    max_retries=0
)
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': user_prompt(text)}]
    for attempt in range(3):  # initial attempt + at most two retries
        response = client.chat.completions.create(model=os.getenv('MODEL_NAME', 'gpt-4o-mini'), messages=messages, response_format={'type': 'json_object'})
        raw = response.choices[0].message.content or ''
        try:
            return Device.model_validate(json.loads(raw))
        except (ValidationError, json.JSONDecodeError) as exc:
            if attempt == 2:
                raise ExtractionFailed('Could not extract a valid device after three attempts.') from exc
            error = exc.errors(include_input=False, include_url=False) if isinstance(exc, ValidationError) else str(exc)
            messages.extend([{'role': 'assistant', 'content': raw}, {'role': 'user', 'content': f'Validation failed: {error}. Correct the JSON using the original data and schema.'}])
    raise ExtractionFailed('Extraction failed.')
