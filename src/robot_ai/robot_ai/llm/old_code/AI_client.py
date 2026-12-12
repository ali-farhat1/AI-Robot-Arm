# Made By Faith Makes


import json
import sys
import time
import base64
import logging
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from typing import Optional
import threading
import requests
from .memory_manager import *
from dotenv import load_dotenv
from .hybrid_memory import SkyeMemory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("openrouter_client")

memory = SkyeMemory()

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(dotenv_path=BASE_DIR / "api_keys.env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY_4")


BASE = str(Path(__file__).resolve().parent.parent / "memory")
MEMORY_PATH = os.path.join(BASE, "memory.json")

ROOT = Path(__file__).resolve().parent.parent

PROMPT_PATH = ROOT / "prompts" / "prompt.txt"
MEMORY_PROMPT_PATH = ROOT / "prompts" / "memoryprompt.txt"
FORMAT_CORRECTOR_PROMPT = ROOT / "prompts" / "formatcorrectorprompt.txt"
SPIRIT_PROMPT = ROOT / "prompts" / "spirit.txt"
SAFTEY_PROMPT = ROOT / "prompts" / "saftey.txt"

def _load_api_key() -> str:
    try:
        with open(API_KEY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        key = data.get("openrouter_api_key", "").strip()
        if not key:
            raise ValueError("openrouter_api_key is empty in api_keys.json")
        return key
    except FileNotFoundError:
        raise RuntimeError(f"api_keys.json not found at: {API_KEY_PATH}")
    except Exception as e:
        raise RuntimeError(f"Failed to load OpenRouter API key: {e}")


# TODO: split these Ai's in three levels of intelligence, and use the 2nd level Ai as the main one to decide what to use for each task.
TEXT_MODELS: list[str] = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "inclusionai/ling-3.0-flash-vl:free",
    "thinkingmachines/inkling:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "arcee-ai/trinity-large-preview:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "minimax/minimax-m2.5:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "qwen/qwen3-coder:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-3-27b-it:free",
    "z-ai/glm-4.5-air:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free",
    "google/gemma-3-12b-it:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "nvidia/nemotron-nano-9b-v2:free",
    "google/gemma-3-4b-it:free",
    "google/gemma-3n-e4b-it:free",
    "meta-llama/llama-3.2-3b-instruct:free",
    "google/gemma-3n-e2b-it:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
    "liquid/lfm-2.5-1.2b-thinking:free",
]

VISION_MODELS: list[str] = [
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "nvidia/llama-nemotron-embed-vl-1b-v2:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-3n-e4b-it:free",
    "google/gemma-3n-e2b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
]

API_URL               = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MAX_TOKENS    = 3000
DEFAULT_TEMPERATURE   = 0.7
REQUEST_TIMEOUT       = 60   # seconds per request
MAX_RETRIES_PER_MODEL = 2    # attempts before moving to next model
RETRY_DELAY           = 3    # seconds between retries
RATE_LIMIT_COOLDOWN   = 200   # seconds before retrying a rate-limited model

_rate_limited: dict[str, float] = {}


def load_system_prompt(PROMPT_PATH = PROMPT_PATH) -> str:
    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.warning(f"⚠️ prompt.txt couldn't be loaded: {e}")
        return "You are Skye, a helpful AI assistant."



class OpenRouterClient:

    def __init__(self) -> None:
        self.api_key  = OPENROUTER_API_KEY
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://github.com/mark-xxv",
            "X-Title":       "SKYE",
        }

        # Current chat stored in memory for less delay
        self.chat_history = []

        self.last_reasoning_details = None

    def _is_rate_limited(self, model: str) -> bool:
        ts = _rate_limited.get(model)
        if ts is None:
            return False
        if time.time() - ts > RATE_LIMIT_COOLDOWN:
            del _rate_limited[model]
            return False
        return True

    def _mark_rate_limited(self, model: str) -> None:
        _rate_limited[model] = time.time()
        logger.warning(
            f"[OpenRouter] Rate limited: {model} — "
            f"cooling down for {RATE_LIMIT_COOLDOWN}s"
        )

    def _call(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Optional[dict] = None,
    ) -> Optional[str]:

        payload: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if response_format:
            payload["response_format"] = response_format

        for attempt in range(1, MAX_RETRIES_PER_MODEL + 1):
            try:
                resp = requests.post(
                    API_URL,
                    headers=self._headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                if resp.status_code == 429:
                    self._mark_rate_limited(model)
                    return None

                if resp.status_code == 200:
                    data = resp.json()
                    message = data.get("choices", [{}])[0].get("message", {})

                    # Save reasoning details for the next turn
                    self.last_reasoning_details = message.get("reasoning_details")

                    content = message.get("content", "")
                    return content.strip() if content else None


                logger.warning(
                    f"[OpenRouter] {model} → HTTP {resp.status_code} "
                    f"(attempt {attempt}/{MAX_RETRIES_PER_MODEL})"
                )

            except requests.exceptions.Timeout:
                logger.warning(
                    f"[OpenRouter] {model} → Timeout "
                    f"(attempt {attempt}/{MAX_RETRIES_PER_MODEL})"
                )
            except Exception as e:
                logger.error(f"[OpenRouter] {model} → Unexpected error: {e}")

            if attempt < MAX_RETRIES_PER_MODEL:
                time.sleep(RETRY_DELAY)

        return None

    def _call_with_fallback(
        self,
        pool: list[str],
        messages: list[dict],
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Optional[dict] = None,
    ) -> str:
        if model and not self._is_rate_limited(model):
            result = self._call(model, messages, max_tokens, temperature, response_format)
            if result:
                return result
            logger.info(
                f"[OpenRouter] Requested model failed, "
                f"falling back to pool: {model}"
            )

        for m in pool:
            if self._is_rate_limited(m):
                continue
            #logger.info(f"[OpenRouter] Trying: {m}")
            result = self._call(m, messages, max_tokens, temperature, response_format)
            if result:
                return result

        raise RuntimeError(
            "[OpenRouter] All models failed or are rate-limited. "
            "Check your API key and network connection."
        )

    ### NEED TO IMPLEMENT
    def _background_memory_saver(self):
        pass

    def chat(
        self,
        prompt: str,
        system: str = (
            "You are Skye, an AI assistant inspired by Wall-E. "
            "Be concise, helpful, and precise."
        ),
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ]
        return self._call_with_fallback(
            TEXT_MODELS, messages, model, max_tokens, temperature
        )

    def recall_memory(self, query):
        reponse = memory.recall(query)

        return reponse

    def validate_response(self, data: dict) -> bool:
        if not isinstance(data, dict):
            logger.warning(f"Validation failed: not a dict, got {type(data)}")
            return False

        required = {"mood", "intent", "action_sequence", "memory_query", "text"}
        if set(data.keys()) != required:
            missing = required - set(data.keys())
            extra = set(data.keys()) - required
            logger.warning(f"Validation failed: key mismatch. missing={missing} extra={extra}")
            return False

        if not isinstance(data["mood"], str):
            logger.warning(f"Validation failed: mood is {type(data['mood'])}")
            return False
        if data["intent"] is not None and not isinstance(data["intent"], list):
            logger.warning(f"Validation failed: intent is {type(data['intent'])}")
            return False
        if not isinstance(data["action_sequence"], list):
            logger.warning(f"Validation failed: action_sequence is {type(data['action_sequence'])}")
            return False
        if not isinstance(data["memory_query"], str):
            logger.warning(f"Validation failed: memory_query is {type(data['memory_query'])}")
            return False
        if not isinstance(data["text"], str):
            logger.warning(f"Validation failed: text is {type(data['text'])}")
            return False

        if data["intent"] is not None:
            for goal in data["intent"]:
                if not isinstance(goal, dict) or set(goal.keys()) != {"goal", "tasks"}:
                    logger.warning(f"Validation failed: bad goal shape: {goal}")
                    return False
                if not isinstance(goal["goal"], str):
                    logger.warning("Validation failed: goal.goal not str")
                    return False
                if not isinstance(goal["tasks"], list):
                    logger.warning("Validation failed: goal.tasks not list")
                    return False
                for task in goal["tasks"]:
                    if not isinstance(task, dict) or set(task.keys()) != {"name", "status", "notes"}:
                        logger.warning(f"Validation failed: bad task shape: {task}")
                        return False
                    if not isinstance(task["name"], str):
                        logger.warning("Validation failed: task.name not str")
                        return False
                    if task["status"] not in {"pending", "active", "done"}:
                        logger.warning(f"Validation failed: bad status {task['status']!r}")
                        return False
                    if not isinstance(task["notes"], str):
                        logger.warning("Validation failed: task.notes not str")
                        return False
        return True

    def chat_json(
        self,
        prompt: str,
        system: str = load_system_prompt(),
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        addtional_ai_context: dict = {}
    ) -> dict:

        if system == "FORMAT_CORRECTOR_PROMPT" or system == "MEMORY_PROMPT_PATH":
            load_system_prompt(system)

        messages = [
            {"role": "system", "content": system + str(addtional_ai_context)},
            {"role": "user", "content": prompt},
        ]

        raw = self._call_with_fallback(
                TEXT_MODELS, messages, model, max_tokens, temperature=0.2
           )


        clean = ""

        MAX_FORMAT_RETRIES = 3
        for attempt in range(MAX_FORMAT_RETRIES):

            try:
                clean = raw.strip()

                if clean.startswith("```"):
                    parts = clean.split("```")
                    clean = parts[1] if len(parts) > 1 else clean
                    if clean.startswith("json"):
                        clean = clean[4:]

                clean = clean.strip().rstrip("`").strip()

                clean = json.loads(clean)

                # Additinoal checks
                check = self.validate_response(clean)
                if not check:
                    raise ValueError("Wrong Format")
                

                return clean

            except Exception as e:
                logger.warning(f"Invalid JSON: {e}")

                # Send it to an AI to clean
                messages = [
                    {"role": "system", "content": load_system_prompt(FORMAT_CORRECTOR_PROMPT)},
                    {"role": "user", "content": str(clean)},
                ]

                raw = self._call_with_fallback(
                        TEXT_MODELS, messages, model, max_tokens, temperature=0.2
                    )
                

                continue
        
        raise RuntimeError("Could not get valid JSON after format-correction retries")


           
    

    def vision(
        self,
        prompt: str,
        image_b64: str,
        mime: str = "image/png",
        system: str = "Analyze the image and describe what you see clearly and concisely.",
        model: Optional[str] = None,
        max_tokens: int = 1024,
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{image_b64}"
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        return self._call_with_fallback(
            VISION_MODELS, messages, model, max_tokens, temperature=0.2
        )

    def vision_from_file(
        self,
        prompt: str,
        image_path: str,
        system: str = "Analyze the image and describe what you see clearly and concisely.",
        model: Optional[str] = None,
        max_tokens: int = 1024,
    ) -> str:
        path = Path(image_path)
        mime_map = {
            ".png":  "image/png",
            ".jpg":  "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif":  "image/gif",
        }
        mime = mime_map.get(path.suffix.lower(), "image/png")

        with open(path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        return self.vision(prompt, image_b64, mime, system, model, max_tokens)

    def multi_turn(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
    
        return self._call_with_fallback(
            TEXT_MODELS, messages, model, max_tokens, temperature
        )

    def available_models(self) -> dict:
        return {
            "text_models":   TEXT_MODELS,
            "vision_models": VISION_MODELS,
            "rate_limited":  list(_rate_limited.keys()),
            "total_text":    len(TEXT_MODELS),
            "total_vision":  len(VISION_MODELS),
        }

    
    def chat_main(self,
        prompt: str,
        system: str = load_system_prompt(),
        add_chat_history : bool = True,
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        addtional_ai_context: dict = {}
        ) -> dict:

        if prompt.lower() == "exit":
            current = str(self.chat_history)
            memeory_saver = self.chat_json(prompt=current, system=MEMORY_PROMPT_PATH)
            memory.ai_add(memeory_saver)
            print(memeory_saver)
            return {}
        
        # 
        ai_context = str(addtional_ai_context)

        if add_chat_history:
            ai_context = str(addtional_ai_context) + ", " + "current chat: " + str(self.chat_history)

        # call AI normally with build in function
        result = self.chat_json(prompt, system, model, max_tokens, ai_context)

        self.chat_history.append({"User": prompt, "Skye": result})

        # Save chat memory in .json
        threading.Thread(target=short_term_memory, args=(prompt, result)).start()

        return result
        



def main():
    rclpy.init()
    node = AI_client()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
