"""
Skye's long-term memory: multiple categories, each with fields that suit
what they represent, unified under one hybrid (keyword + semantic) search.

Requires: pip install sentence-transformers
"""
import os

# For Hybrid-Memory, to make it stop alot of non-sense in the beginning
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import re
import json
import pickle
import tempfile
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path


BASE = str(Path(__file__).resolve().parent.parent / "memory")
MEMORY_PATH = os.path.join(BASE, "skye_memory.pkl")

# Which structured fields belong to each category. `text` and `time` are
# added automatically to every record regardless of category.
CATEGORY_FIELDS = {
    "event":       ["what", "outcome", "feeling"],
    "people":      ["name", "relation", "facts", "feeling"],
    "curiosities": ["question", "context", "feeling"],
    "procedures":  ["name", "steps", "feeling"],
    "reflections": ["insight", "related_to", "feeling"],
}



# ── Exit-time memory extraction ──────────────────────────────────────────
# Same pattern as soul_exit_update.py, but kept inside hybrid_memory.py:
# this file owns the prompt assembly, validation, dedupe, and storage.
# AI_client only passes a call_ai callback, because AI_client owns Groq,
# the API key, and the model choice.

class MemoryUpdateError(RuntimeError):
    """Raised when exit-time memory extraction cannot be safely applied."""


EXIT_CATEGORY_FIELDS = {
    "event": ("what", "outcome"),
    "people": ("name", "relation", "facts"),
    "curiosities": ("question", "context"),
    "procedures": ("name", "steps"),
    "reflections": ("insight", "related_to"),
}

MAX_MEMORIES_PER_EXIT = 8
MAX_TEXT_CHARS = 500
MAX_FIELD_CHARS = 500
MAX_EXISTING_MEMORIES_IN_PROMPT = 100


_PLUMBING_PROMPT_PREFIXES = (
    "here is what you recalled",
    "this is the last memory search you can do right now",
    "this search found nothing new",
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "he",
    "her", "him", "his", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "she", "that", "the", "their", "them", "they", "this", "to",
    "was", "were", "with", "you", "your",
}


def _is_plumbing_prompt(text: str) -> bool:
    lowered = " ".join(text.lower().split())
    return any(lowered.startswith(prefix) for prefix in _PLUMBING_PROMPT_PREFIXES)


def _clean_chat_history(chat_history: list) -> str:
    """Return a readable transcript without memory-query plumbing.

    Skye stores turns as {"User": prompt, "Skye": validated_reply_dict}.
    The extractor needs what was actually said, plus Skye's diary note and
    identity proposal when present. It does not need action sequences, mood
    numbers, recalled-memory plumbing, or raw JSON.
    """
    lines = []
    for entry in chat_history or []:
        if not isinstance(entry, dict):
            continue

        user = str(entry.get("User", entry.get("user", ""))).strip()
        skye = entry.get("Skye", entry.get("skye", ""))
        reply = skye if isinstance(skye, dict) else {}
        skye_text = str(reply.get("text", skye if isinstance(skye, str) else "")).strip()

        if _is_plumbing_prompt(user):
            # This turn is Brain feeding recalled memories back to Skye.
            # Saving it again would duplicate old memories as if they were new.
            continue

        if user:
            lines.append(f"User: {user}")
        if skye_text:
            lines.append(f"Skye: {skye_text}")

        memory = reply.get("memory") if isinstance(reply.get("memory"), dict) else {}
        log = memory.get("log") if isinstance(memory, dict) else None
        if isinstance(log, str) and log.strip() and log.strip() != skye_text:
            lines.append(f"Skye diary note: {log.strip()}")

        proposal = reply.get("identity_proposal")
        if isinstance(proposal, str) and proposal.strip():
            lines.append(f"Skye identity proposal: {proposal.strip()}")

    return "\n".join(lines)


def _existing_memory_block(existing_records: list) -> str:
    records = [r for r in (existing_records or []) if isinstance(r, dict)]
    if not records:
        return "(no long-term memories yet)"

    shown = records[-MAX_EXISTING_MEMORIES_IN_PROMPT:]
    lines = []
    if len(records) > len(shown):
        lines.append(
            f"(showing the most recent {len(shown)} of {len(records)} memories)"
        )
    for record in shown:
        category = str(record.get("category", "memory")).strip() or "memory"
        text = str(record.get("text", "")).strip()
        if text:
            lines.append(f"- [{category}] {text}")
    return "\n".join(lines) if lines else "(no long-term memories yet)"


def _build_memory_messages(
    system_prompt: str,
    soul: str,
    existing_records: list,
    chat_history: list,
) -> list:
    """Build extractor input: prompt + soul + existing memories + session."""
    transcript = _clean_chat_history(chat_history)
    user_content = (
        "CURRENT soul.md (who Skye is now; do not copy traits into memory):\n"
        "<soul>\n"
        f"{soul.strip()}\n"
        "</soul>\n\n"
        "EXISTING LONG-TERM MEMORIES (do not save duplicates of these):\n"
        "<existing_memories>\n"
        f"{_existing_memory_block(existing_records)}\n"
        "</existing_memories>\n\n"
        "SESSION TRANSCRIPT TO EXTRACT FROM:\n"
        "<transcript>\n"
        f"{transcript}\n"
        "</transcript>\n\n"
        "Return only the JSON object described in your instructions. "
        "Prefer fewer, stronger memories. Return an empty memories list if "
        "nothing from this session should still matter tomorrow."
    )
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_content},
    ]


def _parse_memory_response(raw) -> list:
    """Parse the extractor response into a raw memories list."""
    if isinstance(raw, (dict, list)):
        data = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            parts = text.split("```")
            text = parts[1].strip() if len(parts) > 1 else text
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MemoryUpdateError(f"memory extractor returned invalid JSON: {exc}") from exc
    else:
        raise MemoryUpdateError("memory extractor returned neither JSON text nor an object")

    if isinstance(data, list):
        memories = data
    elif isinstance(data, dict) and isinstance(data.get("memories"), list):
        memories = data["memories"]
    else:
        raise MemoryUpdateError(
            'memory extractor response must be {"memories": [...]}'
        )

    if len(memories) > MAX_MEMORIES_PER_EXIT:
        raise MemoryUpdateError(
            f"memory extractor returned {len(memories)} memories; "
            f"maximum is {MAX_MEMORIES_PER_EXIT}"
        )
    return memories


def _clean_memory_records(raw_records: list) -> list:
    """Drop one bad memory instead of losing the whole exit save."""
    cleaned = []
    for record in raw_records or []:
        if not isinstance(record, dict):
            continue
        record = dict(record)

        # The AI sometimes sends steps as a list. That is still usable.
        if isinstance(record.get("steps"), list):
            record["steps"] = "; ".join(
                str(step).strip() for step in record["steps"] if str(step).strip()
            )

        required = EXIT_CATEGORY_FIELDS.get(record.get("category"), ())
        if any(
            not isinstance(record.get(field), str) or not record[field].strip()
            for field in ("text", *required)
        ):
            print(f"Skipping incomplete memory: {record}")
            continue

        if "feeling" in record and (
            not isinstance(record["feeling"], str) or not record["feeling"].strip()
        ):
            record.pop("feeling")

        cleaned.append(record)
    return cleaned

def _validate_memory_records(raw_records: list) -> list:
    """Validate records against hybrid_memory's category/field schema."""
    validated: list = []

    for index, record in enumerate(raw_records or [], start=1):
        if not isinstance(record, dict):
            raise MemoryUpdateError(f"memory {index} is not an object")

        category = record.get("category")
        if category not in EXIT_CATEGORY_FIELDS:
            raise MemoryUpdateError(f"memory {index} has unknown category {category!r}")

        required = EXIT_CATEGORY_FIELDS[category]
        allowed = {"category", "text", "feeling", *required}
        extra = set(record) - allowed
        if extra:
            raise MemoryUpdateError(
                f"memory {index} ({category}) has unexpected fields {sorted(extra)}"
            )

        clean = {"category": category}
        for field in ("text", *required):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise MemoryUpdateError(
                    f"memory {index} ({category}) needs a non-empty {field} string"
                )
            value = " ".join(value.split()).strip()
            limit = MAX_TEXT_CHARS if field == "text" else MAX_FIELD_CHARS
            if len(value) > limit:
                raise MemoryUpdateError(
                    f"memory {index} ({category}) {field} is too long "
                    f"({len(value)} chars, maximum {limit})"
                )
            clean[field] = value

        feeling = record.get("feeling")
        if feeling is not None:
            if not isinstance(feeling, str) or not feeling.strip():
                raise MemoryUpdateError(
                    f"memory {index} ({category}) feeling must be a non-empty string"
                )
            clean["feeling"] = " ".join(feeling.split()).strip()[:MAX_FIELD_CHARS]

        validated.append(clean)

    return validated


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _tokens(text: str) -> set[str]:
    tokens = set()
    for word in _normalise(text).split():
        if word in _STOPWORDS:
            continue
        tokens.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return tokens


def _is_duplicate(candidate: dict, existing: dict) -> bool:
    if candidate.get("category") != existing.get("category"):
        return False
    candidate_text = candidate.get("text", "")
    existing_text = str(existing.get("text", ""))
    if _normalise(candidate_text) == _normalise(existing_text):
        return True

    candidate_tokens = _tokens(candidate_text)
    existing_tokens = _tokens(existing_text)
    if not candidate_tokens or not existing_tokens:
        return False
    overlap = len(candidate_tokens & existing_tokens)
    containment = overlap / min(len(candidate_tokens), len(existing_tokens))
    jaccard = overlap / len(candidate_tokens | existing_tokens)
    return max(containment, jaccard) >= 0.88


def _deduplicate_records(
    records: list,
    existing_records: list,
) -> tuple:
    """Split records into (new, duplicates) against existing + this batch."""
    existing = [r for r in (existing_records or []) if isinstance(r, dict)]
    new_records: list = []
    duplicates: list = []

    for record in records:
        if any(_is_duplicate(record, old) for old in existing + new_records):
            duplicates.append(record)
        else:
            new_records.append(record)

    return new_records, duplicates



class SkyeMemory:
    def __init__(self, save_path: str = MEMORY_PATH):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.save_path = save_path
        self.records = []
        self.embeddings = None
        self.load()

    def save(self):
        """Save atomically so a crash cannot leave a half-written pickle."""
        directory = os.path.dirname(self.save_path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=".skye_memory.", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump({"records": self.records, "embeddings": self.embeddings}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, self.save_path)
        except Exception:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
        print("Saved")

    def load(self):
        try:
            with open(self.save_path, "rb") as f:
                data = pickle.load(f)
            self.records = data["records"]
            self.embeddings = data["embeddings"]
        except FileNotFoundError:
            pass

    
    def ai_add(self, categorized_memory: list):
        """Store a validated batch of AI-extracted memory records."""
        return self.add_many(categorized_memory)

    def add_many(self, categorized_memory: list):
        """Add records as one batch: validate, dedupe, embed, save once.

        Exact duplicates in the same category are skipped. If embedding or
        saving fails, the in-memory records/embeddings are rolled back so a
        retry does not create partial duplicates.
        """
        if not isinstance(categorized_memory, list):
            raise ValueError("categorized_memory must be a list of memory records")

        def normalise(text):
            return re.sub(r"[^a-z0-9 ]", "", str(text).lower()).strip()

        existing_keys = {
            (record.get("category"), normalise(record.get("text", "")))
            for record in self.records
        }
        new_records = []
        skipped = []

        for memory in categorized_memory:
            try:
                if not isinstance(memory, dict):
                    raise ValueError("memory record is not a dict")
                category = memory["category"]
                text = memory["text"]
                if category not in CATEGORY_FIELDS:
                    raise ValueError(f"Unknown category '{category}'")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("memory text must be a non-empty string")
                extra_fields = {k: v for k, v in memory.items() if k not in ("category", "text")}
                allowed = set(CATEGORY_FIELDS[category])
                unexpected = set(extra_fields) - allowed
                if unexpected:
                    raise ValueError(f"'{category}' doesn't use fields {unexpected}. Allowed: {allowed}")
                key = (category, normalise(text))
                if key in existing_keys:
                    skipped.append({"memory": memory, "reason": "duplicate"})
                    continue
                existing_keys.add(key)
                new_records.append({
                    "category": category,
                    "text": text.strip(),
                    "time": time.time(),
                    **extra_fields,
                })
            except (KeyError, ValueError) as e:
                skipped.append({"memory": memory, "reason": str(e)})

        if new_records:
            old_records = self.records
            old_embeddings = self.embeddings
            try:
                vectors = self.model.encode([record["text"] for record in new_records])
                self.records = old_records + new_records
                self.embeddings = (
                    vectors if old_embeddings is None else np.vstack([old_embeddings, vectors])
                )
                self.save()
            except Exception:
                self.records = old_records
                self.embeddings = old_embeddings
                raise

        result = {
            "added_count": len(new_records),
            "skipped_count": len(skipped),
            "added": [
                {"category": record["category"], "text": record["text"]}
                for record in new_records
            ],
            "skipped": skipped,
        }
        for item in skipped:
            print(f"Skipped bad memory: {item['memory']} ({item['reason']})")
        return result

    def save_session_on_exit(self, chat_history, soul, system_prompt, call_ai):
        """Extract long-term memories from a finished session and store them.

        This is the hybrid-memory equivalent of update_soul_on_exit():
        it builds the memory-editor prompt, calls the AI through the
        call_ai(messages) callback supplied by AI_client, validates and
        dedupes the returned records against self.records, then stores the
        new ones with add_many().

        AI_client passes only the unsaved slice of chat_history, so typing
        exit twice does not save the same session twice.
        """
        if not _clean_chat_history(chat_history):
            return {
                "status": "skipped_no_chat",
                "extracted_count": 0,
                "added_count": 0,
                "duplicate_count": 0,
                "memories": [],
            }

        messages = _build_memory_messages(
            system_prompt,
            soul,
            self.records,
            chat_history,
        )
        raw_records = _parse_memory_response(call_ai(messages))
        validated = _validate_memory_records(_clean_memory_records(raw_records))
        new_records, duplicates = _deduplicate_records(validated, self.records)

        if not new_records:
            return {
                "status": "no_new_memories",
                "extracted_count": len(validated),
                "added_count": 0,
                "duplicate_count": len(duplicates),
                "memories": [],
            }

        store_report = self.add_many(new_records)
        return {
            "status": "saved",
            "extracted_count": len(validated),
            "added_count": store_report.get("added_count", len(new_records)),
            "duplicate_count": len(duplicates),
            "memories": new_records,
            "store_report": store_report,
        }

    def add(self, category: str, text: str = None, **fields):
        """
        category: one of "event", "people", "curiosities", "procedures", "reflections"
        fields: whichever structured fields belong to that category (see CATEGORY_FIELDS)
        text: free description for semantic search. Auto-built from fields if not given.
        """
        if category not in CATEGORY_FIELDS:
            raise ValueError(f"Unknown category '{category}'. Choose from {list(CATEGORY_FIELDS)}")

        allowed = set(CATEGORY_FIELDS[category])
        unexpected = set(fields) - allowed
        if unexpected:
            raise ValueError(f"'{category}' doesn't use fields {unexpected}. Allowed: {allowed}")

        if text is None:
            text = " ".join(str(v) for v in fields.values() if v)

        record = {"category": category, "text": text, "time": time.time(), **fields}
        self.records.append(record)

        vec = self.model.encode([text])[0]
        self.embeddings = vec.reshape(1, -1) if self.embeddings is None else np.vstack([self.embeddings, vec])
        self.save()

    def _keyword_score(self, query: str, record: dict) -> float:
        words = set(re.findall(r"[a-z]+", query.lower()))
        field_text = " ".join(str(v) for k, v in record.items() if k not in ("time", "text") and v).lower()
        return 1.0 if words & set(re.findall(r"[a-z]+", field_text)) else 0.0

    def _semantic_scores(self, query: str) -> np.ndarray:
        q_vec = self.model.encode([query])
        return cosine_similarity(q_vec, self.embeddings)[0]

    def recall(self, query: str, top_k: int = 5, category: str = None, keyword_weight: float = 0.6):
        """
        category: optionally restrict search to one category (e.g. only "people").
        Leave as None to search everything.
        """
        if not self.records or self.embeddings is None or len(self.embeddings) == 0:
            return []

        semantic = self._semantic_scores(query)

        combined = []
        for i, r in enumerate(self.records):
            if category and r["category"] != category:
                continue
            kw = self._keyword_score(query, r)
            score = keyword_weight * kw + (1 - keyword_weight) * semantic[i]
            combined.append((i, score, kw, semantic[i]))

        combined.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, score, kw, sem in combined[:top_k]:
            r = self.records[i]
            tag = f"[{r['category']}] combined={score:.2f} (kw={kw:.0f}, sem={sem:.2f})"
            results.append((r["text"], tag))
        return results


# Test 
if __name__ == "__main__":
    mem = SkyeMemory()

    mem.add("event", what="Grasped the mug on the first try", outcome="success")
    mem.add("people", name="Ali", relation="creator", facts="Built me, works on ROS2 arm projects")
    mem.add("curiosities", question="Why do soft objects need less grip force?", context="noticed during grasp attempts")
    mem.add("procedures", name="pick_and_place_mug", steps="approach, grip at 40% force, lift, move to target, release")
    mem.add("reflections", insight="I tend to drop objects when moving too fast after grasping", related_to="grasp failures")

    print("All memories:")
    for r in mem.records:
        print(" -", r["category"], "|", r["text"])

    print("\nQuery: 'who made me?'")
    for text, tag in mem.recall("who made me?"):
        print(f"  {tag} {text}")

    print("\nQuery: 'anything about dropping things?' (procedures + reflections only searched)")
    for text, tag in mem.recall("anything about dropping things?", category="reflections"):
        print(f"  {tag} {text}")