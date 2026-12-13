# API call structure and fallbacks are from Faith Makes
"""
AI_client.py: Skye's connection to the LLM (via Groq).
"""

# ══════════════════════════════════════════════════════════════════════════
# 1. IMPORTS & SETUP
# ══════════════════════════════════════════════════════════════════════════

# ── Standard library ──
import json
import time
import logging
import os  # (was previously only available through the star import below)
from pathlib import Path
from typing import Optional

# ── Third party ──
from groq import Groq
from dotenv import load_dotenv

# ── Local modules ──
from .memory_manager import *
from .hybrid_memory import SkyeMemory
from .soul_exit_update import record_identity_proposal, update_soul_on_exit



# ── Logging ──
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("groq_client")

# ── Skye's long-term (hybrid) memory, used by recall_memory() and "exit" ──
memory = SkyeMemory()

# Groq API configuration is loaded from config/api_keys/api_keys.env.
GROQ_API_KEY = ""

# Groq requires a model identifier for each request. Keep the choice here
# so the rest of Skye does not need model-selection or fallback logic.
GROQ_MODEL = "openai/gpt-oss-120b"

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
SAFTEY_PROMPT = ROOT / "prompts" / "saftey.txt"
RESPONSE_RULES = ROOT / "prompts" / "response_rules.txt"
BODY_DYNAMIC = ROOT / "prompts" / "body_dynamic.txt" 
SOUL_MD = ROOT / "prompts" / "soul.md"
# ── Conversation cap: how many recent turns to keep in memory.json ──
# (negative because it's used as a slice: list[CAP:] keeps the last 8)
CAP = -8

# ── Request settings ──
DEFAULT_MAX_TOKENS = 3000
DEFAULT_TEMPERATURE = 0.7
MAX_RETRIES = 2
RETRY_DELAY = 3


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
            "goals": {"wants": [], "longing": 0.0, "next_try": ""},
            "working_memory": {
                "state": "",
                "mood": {"v": 0.0, "e": 0.0},
                "rules": [],
                "reflexes": [],
                "recent_conversation": []
            },
            "episodic_log": [],
            "pending_identity_proposals": []
        }


def save_memory() -> None:
    """Write the in-memory `mem` dict back to memory.json."""
    os.makedirs(BASE, exist_ok=True)
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)


# Loaded once when this module is imported, then updated in place.
mem = load_memory()

# Resets the working memory section in the json
def reset_working_memory() -> None:
    """Clear session-only working memory for a new session.

    Standing rules and reflexes are kept because they are meant to persist.
    Goals, diary, and pending identity proposals also persist.
    """
    wm = mem.setdefault("working_memory", {})
    wm["state"] = ""
    wm["mood"] = {"v": 0.0, "e": 0.0}
    wm["recent_conversation"] = []
    # Old fields from before soul.md / pending_identity_proposals took over.
    wm.pop("pending_identity_proposal", None)
    mem.pop("identity", None)
    save_memory()

# NEW: append-only diary write. episodic_log is the diary — dedup against
# recent lines so repeats don't spam it, cap it so it can't grow forever.
def log_diary(line: str) -> None:
    line = " ".join(line.split()).strip()[:240]   # collapse whitespace, keep it one line
    if not line:
        return
    log = mem["episodic_log"]
    if line in log[-20:]:                         # do not repeat a recent diary line
        return

    log.append(line)
    del log[:-200] 


# ── System prompt builder ──
def build_system_prompt() -> str:
    """
    Assemble Skye's full system prompt from the prompt files plus the live
    contents of memory.json (identity, wants, working memory, recent diary).
    """
    # Static prompt files
    body   = load_system_prompt(BODY_DYNAMIC)
    response_rules = load_system_prompt(RESPONSE_RULES)
    soul = load_system_prompt(SOUL_MD)

    # Live data from memory.json
    wm = mem["working_memory"]
    wants = mem["goals"]["wants"]
    wants_block = ("\n- " + "\n- ".join(wants)) if wants else "\n(none yet)"
    rules_block = ("\nstanding rules:\n- " + "\n- ".join(wm["rules"])) if wm["rules"] else ""

    # Only the 5 most recent diary lines go to the AI
    diary = mem["episodic_log"][-5:]
    diary_block = "\n".join("- " + line for line in diary) if diary else "(nothing yet)"

    return (
        "\n\n== YOUR BODY ==\n" + body
        + "\n\n== YOUR IDENTITY ==\n" + soul
        + "\n\n== LONG-ARC WANTS ==" + wants_block
        + "\n\n== WORKING MEMORY ==\nstate: " + wm["state"]
        + f" · mood v {wm['mood']['v']:.1f} e {wm['mood']['e']:.1f}" + rules_block
        + "\n\n== RECENT DIARY ==\n" + diary_block
        + "\n\n== RESPONSE RULES ==\n" + response_rules
    )


# ══════════════════════════════════════════════════════════════════════════
# 4. THE CLIENT
# ══════════════════════════════════════════════════════════════════════════

class GroqClient:

    def __init__(self) -> None:
        self.NEED_API = True
        self.api_key = self._load_api_key()
        self.model = GROQ_MODEL
        self.client = None

        # Current chat stored in memory for less delay
        self.chat_history = []
        self._memory_saved_until = 0 # How many times the curent chat has been saved, so no duplicates.
        reset_working_memory()     # Becuase new session

        # Kept for compatibility with the rest of Skye's code
        self.last_reasoning_details = None

        self.reload_api_key()

    # ──────────────────────────────────────────────────────────────────────
    # API KEY
    # ──────────────────────────────────────────────────────────────────────

    def _load_api_key(self) -> str:
        global GROQ_API_KEY

        # Shared API configuration path
        PROJECT_DIR = Path.home() / "ros2_arm"
        API_KEYS_DIR = PROJECT_DIR / "config" / "api_keys"
        API_KEYS_FILE = API_KEYS_DIR / "api_keys.env"

        # Create the folder and file if they do not exist
        API_KEYS_DIR.mkdir(parents=True, exist_ok=True)
        API_KEYS_FILE.touch(exist_ok=True)

        # Read the Groq API key
        load_dotenv(dotenv_path=API_KEYS_FILE, override=True)
        GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

        self.NEED_API = not bool(GROQ_API_KEY)
        return GROQ_API_KEY

    def reload_api_key(self) -> bool:
        """Reload the API key after it has been added or changed."""
        self.api_key = self._load_api_key()
        self.client = Groq(api_key=self.api_key) if self.api_key else None
        return self.client is not None

    # ──────────────────────────────────────────────────────────────────────
    # Low-level Groq API call
    # ──────────────────────────────────────────────────────────────────────

    def _call(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Optional[dict] = None,
    ) -> str:
        """Send a chat-completion request to Groq and return its text."""

        if not self.client:
            raise RuntimeError(
                "Groq API key is missing. Add GROQ_API_KEY to config/api_keys/api_keys.env."
            )

        request_args = {
            "model": GROQ_MODEL,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
        }

        if response_format:
            request_args["response_format"] = response_format

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(**request_args)
                content = response.choices[0].message.content

                if not content:
                    raise RuntimeError("Groq returned an empty response.")

                return content.strip()

            except Exception as e:
                logger.warning(
                    f"[Groq] Request failed (attempt {attempt}/{MAX_RETRIES}): {e}"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY)
                else:
                    raise RuntimeError(f"[Groq] API request failed: {e}") from e

        raise RuntimeError("[Groq] API request failed.")

    def _call_with_retry(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Optional[dict] = None,
    ) -> str:
        """Call Groq using the single configured model, with retries."""
        return self._call(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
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

    def _save_memories_on_exit(self):
        """Ask hybrid memory to extract/store memories from unsaved turns."""
        unsaved_chat = self.chat_history[self._memory_saved_until:]
        try:
            report = memory.save_session_on_exit(
                unsaved_chat,
                load_system_prompt(SOUL_MD),
                load_system_prompt(MEMORY_PROMPT_PATH),
                lambda messages: self._call_with_retry(
                    messages,
                    max_tokens=1800,
                    temperature=0.2,
                    response_format={"type": "json_object"},
                ),
            )
        except Exception:
            logger.exception("Long-term memory save on exit failed; will retry next exit")
            return None

        self._memory_saved_until = len(self.chat_history)
        print("Memory update:", report)
        return report


    def _update_soul_on_exit(self):
        """Let the editor AI minimally update soul.md from this session."""
        pending = mem.setdefault("pending_identity_proposals", [])
        try:
            report = update_soul_on_exit(
                SOUL_MD,
                pending,
                self.chat_history,
                lambda messages: self._call_with_retry(
                    messages,
                    max_tokens=1200,
                    temperature=0.2,
                    response_format={"type": "json_object"},
                ),
            )
        except Exception:
            logger.exception("Soul update on exit failed; proposals kept")
            return None

        pending.clear()
        save_memory()
        print("Soul update:", report)
        return report

    # ──────────────────────────────────────────────────────────────────────
    # Response validation
    # ──────────────────────────────────────────────────────────────────────

    def validate_response(self, data: dict) -> bool:
        """
        Check Skye's JSON reply. Only "text" is required.

        Optional fields are type-checked only when present. Unknown keys are
        logged and ignored. A goal or task, if sent, must still be complete,
        and so must "mood" (both v and e).
        """
        def fail(message):
            logger.warning(f"Validation failed: {message}")
            return False

        def check(obj, types, where, required=()):
            if not isinstance(obj, dict):
                return fail(f"{where} is {type(obj).__name__}, not a dict")
            missing = set(required) - obj.keys()
            if missing:
                return fail(f"{where} is missing {missing}")
            for key, value in obj.items():
                if key not in types:
                    logger.warning(f"Ignoring unknown key {where}.{key}")
                    continue
                # bool is a subclass of int, so rule it out explicitly
                if isinstance(value, bool) or not isinstance(value, types[key]):
                    return fail(f"{where}.{key} is {type(value).__name__}")
            return True

        top = {"text": str, "goals": list, "action_sequence": list,
                "abilities": str, "memory": dict,
                "identity_proposal": str, "memory_query": str}
        if not check(data, top, "reply", required=("text",)):
            return False

        memory = data.get("memory", {})
        if not check(memory, {"state": str, "mood": dict, "log": str, "rule": str}, "memory"):
            return False

        if "mood" in memory:
            number = (int, float)
            if not check(memory["mood"], {"v": number, "e": number},
                         "mood", required=("v", "e")):
                return False

        for goal in data.get("goals", []):
            if not check(goal, {"goal": str, "tasks": list},
                         "goal", required=("goal", "tasks")):
                return False
            for task in goal["tasks"]:
                if not check(task, {"name": str, "status": str, "notes": str},
                             "task", required=("name", "status", "notes")):
                    return False
                if task["status"] not in ("pending", "active", "done"):
                    return fail(f"bad status {task['status']!r}")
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
        model: Optional[str] = None,  # ignored; model is configured in api_keys.env
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        """Simple one-shot chat: system prompt + one user message -> plain text."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ]
        return self._call_with_retry(messages, max_tokens, temperature)

    def multi_turn(
        self,
        messages: list[dict],
        model: Optional[str] = None,  # ignored; model is configured in api_keys.env
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        """Chat with a full, pre-built messages list -> plain text."""
        return self._call_with_retry(messages, max_tokens, temperature)

    def chat_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        addtional_ai_context: dict = {}
    ) -> dict:
        """Ask Groq for JSON, validate it, and retry with the format prompt if needed."""

        # ── 1. Pick the system prompt ──
        if system is None:
            system = build_system_prompt()


        messages = [
            {"role": "system", "content": system + str(addtional_ai_context)},
            {"role": "user", "content": prompt},
        ]

        # ── 2. First attempt (low temperature for consistent JSON) ──
        raw = self._call_with_retry(
            messages, max_tokens, temperature=DEFAULT_TEMPERATURE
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

                raw = self._call_with_retry(
                    messages,
                    max_tokens,
                    temperature=0.2
                )

                continue

        raise RuntimeError("Could not get valid JSON after format-correction retries")

    def chat_main(self,
        prompt: str,
        system: Optional[str] = None,
        add_chat_history : bool = True,
        model: Optional[str] = None,  # ignored; model is configured in api_keys.env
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

        # ── Special command: "exit" saves this chat to long-term memory and update soul ──
        if prompt.lower() == "exit":
            self._update_soul_on_exit()
            self._save_memories_on_exit()
            return {"text": "Success"}

        # ── Build the extra context sent along with the system prompt ──
        ai_context = str(addtional_ai_context)

        if add_chat_history:
            ai_context = str(addtional_ai_context) + ", " + "current chat: " + str(self.chat_history)
        
        #print(system)
        print(f"Additonial contxt\n", ai_context)

        # ── Call AI normally with build in function ──
        result = self.chat_json(prompt, system=system, max_tokens=max_tokens, addtional_ai_context=ai_context)

        # ── Record the turn ──
        pending = mem.setdefault("pending_identity_proposals", [])
        record_identity_proposal(pending, result, prompt)

        self.chat_history.append({"User": prompt, "Skye": result})

        # Actually use the memory fields Skye sends back. Before this they
        # were checked, then quietly dropped.
        wm = mem.setdefault("working_memory", {})
        reply_memory = result.get("memory", {})
        if reply_memory.get("state"):
            wm["state"] = reply_memory["state"].strip()[:120]
        if isinstance(reply_memory.get("mood"), dict):
            mood = reply_memory["mood"]
            wm["mood"] = {
                "v": max(-1.0, min(1.0, float(mood.get("v", 0.0)))),
                "e": max(0.0, min(1.0, float(mood.get("e", 0.0)))),
            }
        rule = reply_memory.get("rule", "").strip()
        if rule and rule.lower() not in [r.lower() for r in wm.setdefault("rules", [])]:
            wm["rules"] = (wm["rules"] + [rule[:240]])[-30:]

        # Goals arrive as goal/task objects; memory.json keeps the simple
        # wants + next_try shape that build_system_prompt already reads.
        if isinstance(result.get("goals"), list):
            goals = mem.setdefault("goals", {"wants": [], "longing": 0.0, "next_try": ""})
            goals["wants"] = [g["goal"] for g in result["goals"] if g.get("goal")]
            goals["next_try"] = next(
                (t["name"] for g in result["goals"] for t in g.get("tasks", [])
                if t.get("status") != "done" and t.get("name")),
                "",
            )

        # Keep recent_conversation readable, and leave memory-query plumbing
        # out of it. The full turn still lives in chat_history for exit.
        if prompt != "Here is what you recalled." and not result.get("memory_query"):
            recent = wm.setdefault("recent_conversation", [])
            recent.append({"user": prompt, "skye": result.get("text", "")})
            wm["recent_conversation"] = recent[CAP:]

        # The diary is for memory.log, not every spoken line. That is what
        # stopped it filling up with "Hello." and half-finished sentences.
        if reply_memory.get("log"):
            log_diary(reply_memory["log"])
        save_memory()

        return result

    # ──────────────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────────────

    def available_models(self) -> dict:
        """Return the configured LLM provider information."""
        return {
            "provider": "Groq",
            "configured": bool(self.client and self.model),
        }


# Backwards-compatible name so existing Skye imports do not need changing.
OpenRouterClient = GroqClient


