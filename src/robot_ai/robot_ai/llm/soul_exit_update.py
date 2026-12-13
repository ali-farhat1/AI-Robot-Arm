"""Exit-time soul.md update for Skye.

- During a chat, collect every ``identity_proposal`` Skye makes.
- When the user writes ``exit``, send three things to a separate editor AI:
  the current ``soul.md``, all collected proposals, and the current chat.
- The editor may make only a minimal change to soul.md.

The important implementation choice is that the editor does **not** return a
whole rewritten soul.md. It returns exact find/replace edits. Code then checks
that each ``find`` occurs exactly once and that the total diff is small before
anything is written. A prompt can ask for "minimal"; the diff guard enforces it.

Pure standard library. The caller supplies ``call_ai(messages) -> str | dict``,
so this module does not know about Groq, ROS, or Skye's API key.
"""

from __future__ import annotations

import difflib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


SOUL_EDITOR_PROMPT = """You are Skye's soul editor. You are not chatting as Skye.
Your only job is to decide whether this session changed who Skye is, and if so,
to make the smallest possible edit to soul.md.

You will receive:
1. The current soul.md.
2. Every identity_proposal Skye made during this session.
3. The current chat, as evidence and context for those proposals.

Rules:
- The identity proposals are the primary evidence. The chat is context, not a
  licence to invent new identity changes Skye did not propose.
- Prefer no change. If the proposals are temporary moods, one-off events,
  facts about the world, facts about the user, tasks, or things already said
  by soul.md, return no edits.
- Change soul.md only when a proposal describes a lasting shift in Skye's
  tastes, habits, opinions, temperament, voice, or self-understanding.
- Make the smallest edit that captures the change: usually one sentence, and
  never more than three small edits.
- Preserve Skye's voice, headings, structure, and all unrelated wording
  exactly. Do not polish, reformat, summarise, or rewrite for style.
- Do not turn a single moment into a permanent trait unless the proposal and
  chat clearly support that it lasted beyond the moment.
- If proposals contradict each other or the evidence is weak, choose no change
  or the most cautious wording.
- Honesty does not change. Never remove or weaken the honesty section.
- Each edit must use exact text copied from the current soul.md as "find".
  The "find" text must occur exactly once. To add a sentence, find a nearby
  exact sentence and replace it with that same sentence plus the new one.
- Do not return the whole soul.md.

Return only one raw JSON object in exactly this shape:
{
  "edits": [
    {"find": "exact existing text", "replace": "minimally changed text", "reason": "short reason"}
  ],
  "summary": "one short sentence, or 'No change.'"
}

If nothing should change, return:
{"edits": [], "summary": "No change."}
"""


# soul.md itself says honesty does not change, so code protects those lines
# even if the editor model tries to remove them.
PROTECTED_TEXTS = (
    "Always be honest.",
    "Never invent memories, experiences or abilities.",
)


class SoulUpdateError(RuntimeError):
    """Raised when an exit-time soul update cannot be safely applied."""


def record_identity_proposal(
    proposals: list[dict[str, Any]],
    reply: dict[str, Any],
    user_text: str = "",
) -> bool:
    """Append Skye's identity_proposal from one validated reply, if present.

    Keep duplicates: proposing the same thing more than once is evidence.
    Store a little context with each proposal so it still makes sense if the
    process dies before ``exit`` and the proposal is reviewed next session.
    """
    proposal = reply.get("identity_proposal") if isinstance(reply, dict) else None
    if not isinstance(proposal, str) or not proposal.strip():
        return False

    proposals.append(
        {
            "text": proposal.strip(),
            "user_text": user_text.strip(),
            "skye_text": str(reply.get("text", "")).strip(),
        }
    )
    return True


def _proposal_texts(proposals: Iterable[Any]) -> list[str]:
    texts: list[str] = []
    for proposal in proposals or []:
        if isinstance(proposal, str) and proposal.strip():
            texts.append(proposal.strip())
        elif isinstance(proposal, dict):
            text = proposal.get("text") or proposal.get("identity_proposal")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return texts


def clean_chat_history(chat_history: Iterable[Any]) -> str:
    """Turn Skye's in-process chat_history into a readable transcript.

    Skye stores entries like {"User": prompt, "Skye": validated_reply_dict}.
    The editor needs the conversation, not action sequences and other JSON
    plumbing, so only the spoken text is sent.
    """
    lines: list[str] = []
    for entry in chat_history or []:
        if not isinstance(entry, dict):
            continue
        user = entry.get("User", entry.get("user", ""))
        skye = entry.get("Skye", entry.get("skye", ""))
        if isinstance(skye, dict):
            skye = skye.get("text", "")
        if str(user).strip():
            lines.append(f"User: {str(user).strip()}")
        if str(skye).strip():
            lines.append(f"Skye: {str(skye).strip()}")
    return "\n".join(lines)


def build_editor_messages(
    soul: str,
    proposals: Iterable[Any],
    chat_history: Iterable[Any],
) -> list[dict[str, str]]:
    """Build the exact editor-AI input: soul + proposals + current chat."""
    proposal_texts = _proposal_texts(proposals)
    proposals_block = "\n".join(
        f"{index}. {text}" for index, text in enumerate(proposal_texts, start=1)
    )
    chat_block = clean_chat_history(chat_history) or "(no chat recorded)"

    user_content = (
        "CURRENT soul.md:\n"
        "<soul>\n"
        f"{soul.rstrip()}\n"
        "</soul>\n\n"
        "IDENTITY PROPOSALS FROM THIS SESSION:\n"
        f"{proposals_block}\n\n"
        "CURRENT CHAT:\n"
        "<chat>\n"
        f"{chat_block}\n"
        "</chat>\n\n"
        "Decide whether soul.md should change. Prefer no change. "
        "If it should, return only the smallest exact find/replace edits."
    )
    return [
        {"role": "system", "content": SOUL_EDITOR_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_editor_response(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Parse and shape-check the editor AI's JSON response."""
    if isinstance(raw, dict):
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
            raise SoulUpdateError(f"soul editor returned invalid JSON: {exc}") from exc
    else:
        raise SoulUpdateError("soul editor returned neither JSON text nor a dict")

    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise SoulUpdateError("soul editor response must be an object with an edits list")

    edits: list[dict[str, str]] = []
    for edit in data["edits"]:
        if not isinstance(edit, dict):
            raise SoulUpdateError("each soul edit must be an object")
        find = edit.get("find")
        replace = edit.get("replace")
        reason = edit.get("reason", "")
        if not isinstance(find, str) or not find:
            raise SoulUpdateError("each soul edit needs a non-empty find string")
        if not isinstance(replace, str):
            raise SoulUpdateError("each soul edit needs a replace string")
        edits.append(
            {"find": find, "replace": replace, "reason": str(reason).strip()}
        )

    return {"edits": edits, "summary": str(data.get("summary", "")).strip()}


def _changed_characters(before: str, after: str) -> int:
    """Approximate diff size: inserted + deleted/replaced characters."""
    changed = 0
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
    return changed


def apply_minimal_edits(
    soul: str,
    edits: list[dict[str, str]],
    *,
    max_edits: int = 3,
    max_change_ratio: float = 0.20,
    max_changed_characters: int = 500,
) -> str:
    """Apply exact edits only if the result is still recognisably the same soul.

    This is the enforcement behind the editor prompt's "change it minimally".
    """
    if len(edits) > max_edits:
        raise SoulUpdateError(
            f"soul editor proposed {len(edits)} edits; maximum is {max_edits}"
        )

    updated = soul
    for edit in edits:
        find = edit["find"]
        replace = edit["replace"]
        if find == replace:
            raise SoulUpdateError("soul edit does not change anything")
        occurrences = updated.count(find)
        if occurrences != 1:
            raise SoulUpdateError(
                f"soul edit find text occurs {occurrences} times, not exactly once"
            )
        updated = updated.replace(find, replace, 1)

    for protected in PROTECTED_TEXTS:
        if protected in soul and protected not in updated:
            raise SoulUpdateError(f"soul edit tried to remove protected text: {protected}")

    changed = _changed_characters(soul, updated)
    allowed = min(max_changed_characters, max(120, int(len(soul) * max_change_ratio)))
    if changed > allowed:
        raise SoulUpdateError(
            f"soul edit changed about {changed} characters; maximum allowed is {allowed}"
        )

    if soul and not (0.80 <= len(updated) / len(soul) <= 1.25):
        raise SoulUpdateError("soul edit changed the file length too much")

    return updated


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _write_backup(soul_path: Path, soul: str, now: datetime) -> Path:
    backup_dir = soul_path.parent / "soul_history"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    backup_path = backup_dir / f"soul-{stamp}.md"
    counter = 1
    while backup_path.exists():
        backup_path = backup_dir / f"soul-{stamp}-{counter}.md"
        counter += 1
    backup_path.write_text(soul, encoding="utf-8")
    return backup_path


def update_soul_on_exit(
    soul_path: str | Path,
    proposals: Iterable[Any],
    chat_history: Iterable[Any],
    call_ai: Callable[[list[dict[str, str]]], str | dict[str, Any]],
    *,
    now: datetime | None = None,
    max_edits: int = 3,
    max_change_ratio: float = 0.20,
    max_changed_characters: int = 500,
) -> dict[str, Any]:
    """Run the exit-time soul update.

    Returns a report with status ``skipped_no_proposals``, ``no_change``, or
    ``updated``. Raises SoulUpdateError (or whatever call_ai raises) without
    modifying soul.md if anything fails, so the caller can keep the proposals
    and try again on a later exit.
    """
    proposal_list = list(proposals or [])
    if not _proposal_texts(proposal_list):
        return {"status": "skipped_no_proposals", "edits": [], "summary": "No change."}

    path = Path(soul_path)
    soul = path.read_text(encoding="utf-8")
    messages = build_editor_messages(soul, proposal_list, chat_history)
    parsed = parse_editor_response(call_ai(messages))
    edits = parsed["edits"]

    if not edits:
        return {
            "status": "no_change",
            "edits": [],
            "summary": parsed["summary"] or "No change.",
        }

    updated = apply_minimal_edits(
        soul,
        edits,
        max_edits=max_edits,
        max_change_ratio=max_change_ratio,
        max_changed_characters=max_changed_characters,
    )
    if updated == soul:
        return {"status": "no_change", "edits": [], "summary": "No change."}

    backup_path = _write_backup(
        path, soul, now or datetime.now(timezone.utc)
    )
    _atomic_write(path, updated)

    return {
        "status": "updated",
        "edits": edits,
        "summary": parsed["summary"],
        "backup_path": str(backup_path),
        "changed_characters": _changed_characters(soul, updated),
    }
