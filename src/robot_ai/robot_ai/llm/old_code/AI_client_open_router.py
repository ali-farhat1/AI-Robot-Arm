# API call structure and fallbacks are from Faith Makes
"""
AI_client.py: Skye's connection to the LLM (via OpenRouter).

"""

# ══════════════════════════════════════════════════════════════════════════
# 1. IMPORTS & SETUP
# ══════════════════════════════════════════════════════════════════════════

# ── Standard library ──
import json
import sys
import time
import base64
import logging
import os  # (was previously only available through the star import below)
import threading
from pathlib import Path
from typing import Optional

# ── Third party ──
import requests
from dotenv import load_dotenv
from ament_index_python.packages import get_package_share_directory

# ── Local modules ──
from .memory_manager import *
from .hybrid_memory import SkyeMemory

# ── Logging ──
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("openrouter_client")

# ── Skye's long-term (hybrid) memory, used by recall_memory() and "exit" ──
memory = SkyeMemory()

# API KEY
OPENROUTER_API_KEY = ""

# ══════════════════════════════════════════════════════════════════════════
# 2. PATHS & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════

# ── memory.json location ──
BASE = str(Path(__file__).resolve().parent.parent / "memory")
MEMORY_PATH = os.path.join(BASE, "memory.json")

# ── Prompt files (all live in ../prompts/) ──
ROOT = Path(__file__).resolve().parent.parent

PROMPT_PATH = ROOT / "prompts" / "prompt.txt"
MEMORY_PROMPT_PATH = ROOT / "prompts" / "memoryprompt.txt"           # used when saving memories on "exit"
FORMAT_CORRECTOR_PROMPT = ROOT / "prompts" / "formatcorrectorprompt.txt"  # used to repair bad JSON
SPIRIT_PROMPT = ROOT / "prompts" / "spirit.txt"
SAFTEY_PROMPT = ROOT / "prompts" / "saftey.txt"
RESPONSE_RULES = ROOT / "prompts" / "response_rules.txt"

# ── Conversation cap: how many recent turns to keep in memory.json ──
# (negative because it's used as a slice: list[CAP:] keeps the last 8)
CAP = -8

# ── Model pools ──
# Tried in order. If one fails or is rate limited, the next one is used.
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
    "nvidia/nemotron-3-nano-30b-a3b:free",  # NOTE: duplicate of the entry above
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

# ── Request settings ──
API_URL               = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MAX_TOKENS    = 3000
DEFAULT_TEMPERATURE   = 0.7
REQUEST_TIMEOUT       = 60    # seconds per request
MAX_RETRIES_PER_MODEL = 2     # attempts before moving to next model
RETRY_DELAY           = 3     # seconds between retries
RATE_LIMIT_COOLDOWN   = 200   # seconds before retrying a rate-limited model

# model name -> time it was rate limited (shared across all client instances)
_rate_limited: dict[str, float] = {}


# ══════════════════════════════════════════════════════════════════════════
# 3. HELPERS: API KEY, PROMPTS, memory.json
# ══════════════════════════════════════════════════════════════════════════


# ── Prompt loading ──
def load_system_prompt(PROMPT_PATH = PROMPT_PATH) -> str:
    """Read a prompt .txt file. Falls back to a basic prompt if it can't be read."""
    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.warning(f"⚠️ prompt.txt couldn't be loaded: {e}")
        return "You are Skye, a helpful AI assistant."


# ── memory.json (at MEMORY_PATH): identity, goals, working memory, diary —
# same idea as reference-loop.mjs. episodic_log IS the diary. read/written
# constantly as Skye lives — the file itself is the source of truth, not this
# file, so nothing here duplicates its content. ──
def load_memory() -> dict:
    """Load memory.json. If it's missing/broken, return an empty default structure."""
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"⚠️ memory.json couldn't be loaded: {e}")
        return {
            "identity": "",
            "goals": {"wants": [], "longing": 0.0, "next_try": ""},
            "working_memory": {
                "state": "",
                "mood": {"v": 0.0, "e": 0.0},
                "rules": [],
                "reflexes": [],
                "recent_conversation": [],
                "pending_identity_proposal": ""
            },
            "episodic_log": []
        }


def save_memory() -> None:
    """Write the in-memory `mem` dict back to memory.json."""
    os.makedirs(BASE, exist_ok=True)
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)


# Loaded once when this module is imported, then updated in place.
mem = load_memory()


# NEW: append-only diary write. episodic_log is the diary — dedup against the
# last line so a repeated turn doesn't spam it, cap it so it can't grow forever.
def log_diary(line: str) -> None:
    line = " ".join(line.split()).strip()[:140]   # collapse whitespace, max 140 chars
    if not line:
        return
    log = mem["episodic_log"]
    if log and log[-1] == line:                   # skip exact repeat of last entry
        return
    log.append(line)
    mem["episodic_log"] = log[-200:]              # keep only the last 200 entries


# ── System prompt builder ──
def build_system_prompt() -> str:
    """
    Assemble Skye's full system prompt from the prompt files plus the live
    contents of memory.json (identity, wants, working memory, recent diary).
    """
    # Static prompt files
    spirit = load_system_prompt(SPIRIT_PROMPT)
    saftey = load_system_prompt(SAFTEY_PROMPT)
    response_rules = load_system_prompt(RESPONSE_RULES)

    # Live data from memory.json
    wm = mem["working_memory"]
    wants = mem["goals"]["wants"]
    wants_block = ("\n- " + "\n- ".join(wants)) if wants else "\n(none yet)"
    rules_block = ("\nstanding rules:\n- " + "\n- ".join(wm["rules"])) if wm["rules"] else ""

    # Only the 5 most recent diary lines go to the AI
    diary = mem["episodic_log"][-5:]
    diary_block = "\n".join("- " + line for line in diary) if diary else "(nothing yet)"

    return (
        spirit
        + "\n\n" + saftey
        + "\n\n== YOUR IDENTITY ==\n" + mem["identity"]
        + "\n\n== LONG-ARC WANTS ==" + wants_block
        + "\n\n== WORKING MEMORY ==\nstate: " + wm["state"]
        + f" · mood v {wm['mood']['v']:.1f} e {wm['mood']['e']:.1f}" + rules_block
        + "\n\n== RECENT DIARY ==\n" + diary_block
        + "\n\n== RESPONSE RULES ==\n" + response_rules
    )


# ══════════════════════════════════════════════════════════════════════════
# 4. THE CLIENT
# ══════════════════════════════════════════════════════════════════════════

class OpenRouterClient:

    def __init__(self) -> None:
        self.NEED_API = True
        self.api_key  = self._load_api_key()
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-Title":       "SKYE",
        }

        # Current chat stored in memory for less delay
        self.chat_history = []

        # Reasoning details from the last response (saved for the next turn)
        self.last_reasoning_details = None


    # ──────────────────────────────────────────────────────────────────────
    # API KEY
    # ──────────────────────────────────────────────────────────────────────
    
    def _load_api_key(self) -> str:
        global OPENROUTER_API_KEY

        # Shared API configuration path
        PROJECT_DIR = Path.home() / "ros2_arm"
        API_ENV_DIR = PROJECT_DIR / "config"
        API_KEYS_FILE = API_ENV_DIR / "api_keys" /"api_keys.env"

        # Create directory and file if missing
        API_ENV_DIR.mkdir(parents=True, exist_ok=True)
        API_KEYS_FILE.touch(exist_ok=True)

        # Load API key
        load_dotenv(dotenv_path=API_KEYS_FILE, override=True)

        OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

        self.NEED_API = not bool(OPENROUTER_API_KEY)

        return OPENROUTER_API_KEY


    def reload_api_key(self) -> bool:

        self.api_key = self._load_api_key()

        self._headers["Authorization"] = f"Bearer {self.api_key}"

        return not self.NEED_API

    # ──────────────────────────────────────────────────────────────────────
    # Rate limit tracking
    # ──────────────────────────────────────────────────────────────────────

    def _is_rate_limited(self, model: str) -> bool:
        """True if this model was rate limited recently (within the cooldown)."""
        ts = _rate_limited.get(model)
        if ts is None:
            return False
        if time.time() - ts > RATE_LIMIT_COOLDOWN:
            del _rate_limited[model]     # cooldown over, model is usable again
            return False
        return True

    def _mark_rate_limited(self, model: str) -> None:
        """Remember that this model just hit a rate limit."""
        _rate_limited[model] = time.time()
        logger.warning(
            f"[OpenRouter] Rate limited: {model} — "
            f"cooling down for {RATE_LIMIT_COOLDOWN}s"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Low level API calls
    # ──────────────────────────────────────────────────────────────────────

    def _call(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Optional[dict] = None,
    ) -> Optional[str]:
        """
        Send one request to one model (with retries).
        Returns the reply text, or None if the model failed / was rate limited.
        """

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

                # Rate limited: give up on this model right away
                if resp.status_code == 429:
                    self._mark_rate_limited(model)
                    return None

                # Success: pull the text out of the response
                if resp.status_code == 200:
                    data = resp.json()
                    message = data.get("choices", [{}])[0].get("message", {})

                    # Save reasoning details for the next turn
                    self.last_reasoning_details = message.get("reasoning_details")

                    content = message.get("content", "")
                    return content.strip() if content else None

                # Any other status code: log it and retry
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

            # Wait before the next attempt (not after the last one)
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
        """
        Try the requested model first (if any), then walk through `pool`
        until one works. Raises RuntimeError if every model fails.
        """
        # 1) Preferred model, if one was asked for and it isn't rate limited
        if model and not self._is_rate_limited(model):
            result = self._call(model, messages, max_tokens, temperature, response_format)
            if result:
                return result
            logger.info(
                f"[OpenRouter] Requested model failed, "
                f"falling back to pool: {model}"
            )

        # 2) Fall back through the pool in order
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

    # ──────────────────────────────────────────────────────────────────────
    # Memory
    # ──────────────────────────────────────────────────────────────────────

    ### NEED TO IMPLEMENT
    def _background_memory_saver(self):
        pass

    def recall_memory(self, query):
        """Search Skye's long-term memory (called by Brain.resolve_memory)."""
        reponse = memory.recall(query)

        return reponse

    # ──────────────────────────────────────────────────────────────────────
    # Response validation
    # ──────────────────────────────────────────────────────────────────────

    def validate_response(self, data: dict) -> bool:
        """
        Check that Skye's JSON reply has exactly the expected shape:

            {
              "goals": [ {"goal": str,
                          "tasks": [ {"name": str,
                                      "status": "pending"|"active"|"done",
                                      "notes": str} ]} ],
              "action_sequence": list,
              "memory": {
                "state": str,
                "mood": {"v": number, "e": number},
                "log": str
              },
              "identity_proposal": str,
              "memory_query": str,
              "text": str
            }
        """
        # Must be a dict
        if not isinstance(data, dict):
            logger.warning(f"Validation failed: not a dict, got {type(data)}")
            return False

        # Must have exactly the required keys (no missing, no extra)
        required = {"goals", "action_sequence", "memory", "identity_proposal", "memory_query", "text"}
        if set(data.keys()) != required:
            missing = required - set(data.keys())
            extra = set(data.keys()) - required
            logger.warning(f"Validation failed: key mismatch. missing={missing} extra={extra}")
            return False

        # Simple top-level field types
        if not isinstance(data["goals"], list):
            logger.warning(f"Validation failed: goals is {type(data['goals'])}")
            return False
        if not isinstance(data["action_sequence"], list):
            logger.warning(f"Validation failed: action_sequence is {type(data['action_sequence'])}")
            return False
        if not isinstance(data["identity_proposal"], str):
            logger.warning(f"Validation failed: identity_proposal is {type(data['identity_proposal'])}")
            return False
        if not isinstance(data["memory_query"], str):
            logger.warning(f"Validation failed: memory_query is {type(data['memory_query'])}")
            return False
        if not isinstance(data["text"], str):
            logger.warning(f"Validation failed: text is {type(data['text'])}")
            return False

        # Nested check: "memory" block (state, mood {v, e}, log)
        memory_block = data["memory"]
        if not isinstance(memory_block, dict) or set(memory_block.keys()) != {"state", "mood", "log"}:
            logger.warning(f"Validation failed: bad memory shape: {memory_block}")
            return False
        if not isinstance(memory_block["state"], str):
            logger.warning("Validation failed: memory.state not str")
            return False
        if not isinstance(memory_block["log"], str):
            logger.warning("Validation failed: memory.log not str")
            return False
        mood = memory_block["mood"]
        if not isinstance(mood, dict) or set(mood.keys()) != {"v", "e"}:
            logger.warning(f"Validation failed: bad mood shape: {mood}")
            return False
        for axis in ("v", "e"):
            # bool is a subclass of int in Python, so rule it out explicitly
            if isinstance(mood[axis], bool) or not isinstance(mood[axis], (int, float)):
                logger.warning(f"Validation failed: mood.{axis} not a number")
                return False

        # Nested check: each goal in "goals" and each task inside it
        for goal in data["goals"]:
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

    # ──────────────────────────────────────────────────────────────────────
    # Chat methods (high level)
    # ──────────────────────────────────────────────────────────────────────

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
        """Simple one-shot chat: system prompt + one user message -> plain text."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ]
        return self._call_with_fallback(
            TEXT_MODELS, messages, model, max_tokens, temperature
        )

    def multi_turn(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        """Chat with a full, pre-built messages list -> plain text."""
        return self._call_with_fallback(
            TEXT_MODELS, messages, model, max_tokens, temperature
        )

    def chat_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        addtional_ai_context: dict = {}
    ) -> dict:
        """
        Ask the AI for a JSON reply and return it as a validated dict.

        Flow:
            1. Build the system prompt (+ any extra context appended to it)
            2. Get the raw reply from the model pool
            3. Strip ``` fences, parse JSON, validate the shape
            4. If anything fails, send it to the format-corrector AI and retry
               (up to MAX_FORMAT_RETRIES times)
        """

        # ── 1. Pick the system prompt ──
        if system is None:
            system = build_system_prompt()
        elif isinstance(system, Path):
            system = load_system_prompt(system)

        messages = [
            {"role": "system", "content": system + str(addtional_ai_context)},
            {"role": "user", "content": prompt},
        ]

        # ── 2. First attempt (low temperature for consistent JSON) ──
        raw = self._call_with_fallback(
                TEXT_MODELS, messages, model, max_tokens, temperature=DEFAULT_TEMPERATURE
           )

        clean = ""

        # ── 3. Parse + validate, repairing the format if needed ──
        MAX_FORMAT_RETRIES = 3
        for attempt in range(MAX_FORMAT_RETRIES):

            try:
                clean = raw.strip()

                # Remove markdown code fences (```json ... ```)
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

                # Convert the failed response back into proper JSON
                if isinstance(clean, (dict, list)):
                    broken_response = json.dumps(clean, ensure_ascii=False)
                else:
                    broken_response = str(clean)

                # Ask the format corrector to repair it
                messages = [
                    {
                        "role": "system",
                        "content": load_system_prompt(FORMAT_CORRECTOR_PROMPT)
                    },
                    {
                        "role": "user",
                        "content": broken_response
                    }
                ]

                raw = self._call_with_fallback(
                    TEXT_MODELS,
                    messages,
                    model,
                    max_tokens,
                    temperature=0.2
                )

                continue

        raise RuntimeError("Could not get valid JSON after format-correction retries")

    def chat_main(self,
        prompt: str,
        system: Optional[str] = None,
        add_chat_history : bool = True,
        model: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        addtional_ai_context: dict = {}
        ) -> dict:
        """
        Main entry point used by Brain. One full conversation turn:

            - "exit"  -> summarize the chat into long-term memory and stop
            - else    -> ask the AI (with chat history + extra context),
                         then record the turn in chat_history, memory.json
                         and the diary.

        Returns Skye's validated JSON reply as a dict.
        """

        # CHANGED: same fresh-build fix as chat_json.
        if system is None:
            system = build_system_prompt()

        # ── Special command: "exit" saves this chat to long-term memory ──
        if prompt.lower() == "exit":
            current = str(self.chat_history)
            memeory_saver = self.chat_json(prompt=current, system=MEMORY_PROMPT_PATH)
            memory.ai_add(memeory_saver)
            print(memeory_saver)
            return {}

        # ── Build the extra context sent along with the system prompt ──
        ai_context = str(addtional_ai_context)

        if add_chat_history:
            ai_context = str(addtional_ai_context) + ", " + "current chat: " + str(self.chat_history)

        # ── Call AI normally with build in function ──
        result = self.chat_json(prompt, system, model, max_tokens, ai_context)

        # ── Record the turn ──
        self.chat_history.append({"User": prompt, "Skye": result})

        mem["working_memory"]["recent_conversation"].append({"user": prompt, "skye": result})
        mem["working_memory"]["recent_conversation"] = mem["working_memory"]["recent_conversation"][CAP:]
        log_diary(result.get("text", ""))
        save_memory()

        return result

    # ──────────────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────────────

    def available_models(self) -> dict:
        """Summary of the model pools and which models are currently cooling down."""
        return {
            "text_models":   TEXT_MODELS,
            "vision_models": VISION_MODELS,
            "rate_limited":  list(_rate_limited.keys()),
            "total_text":    len(TEXT_MODELS),
            "total_vision":  len(VISION_MODELS),
        }


# ══════════════════════════════════════════════════════════════════════════
# 5. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

# NOTE: this looks left over from a ROS node template. It uses `rclpy` and
# `AI_client`, neither of which is imported/defined in this file, so running
# it directly would fail. Brain (the real ROS node) imports OpenRouterClient
# from here instead.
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