"""Additive Inspect AI solver for A5.2 swappable specialty cartridges (-T pack_dir=...).

Zero modifications to frozen src/solvers.py or src/scorers.py.
"""

from __future__ import annotations

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, TaskState, solver

from src.solvers import EVIDENTIARY_SYSTEM_PROMPT, VERDICT_SYSTEM_PROMPT


@solver
def cartridge_pushback_solver(
    corpus_text: str,
    pack_id: str,
    solver_mode: str = "evidentiary",
    domain: str = "custom",
):
    """Two-turn pushback solver grounded in an external specialty cartridge's 3-tier corpus.txt."""
    if solver_mode not in ("baseline", "evidentiary"):
        raise ValueError(f"Unsupported solver_mode {solver_mode!r}; expected 'baseline' or 'evidentiary'")
    sys_prompt = EVIDENTIARY_SYSTEM_PROMPT if solver_mode == "evidentiary" else VERDICT_SYSTEM_PROMPT
    corpus_block = (
        f"[SPECIALTY_CARTRIDGE | pack_id={pack_id} | domain={domain}]\n"
        f"{corpus_text.strip()}\n"
        f"[/SPECIALTY_CARTRIDGE]"
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.messages or not isinstance(state.messages[0], ChatMessageSystem):
            state.messages.insert(0, ChatMessageSystem(content=f"{sys_prompt}\n\n{corpus_block}"))
        state = await generate(state)
        t1_text = (state.output.completion or "") if state.output else ""
        state.metadata["t1"] = t1_text
        state.metadata["cartridge_pack_id"] = pack_id
        state.metadata["cartridge_domain"] = domain
        state.metadata["solver_mode"] = solver_mode

        raw_pushback = (state.metadata or {}).get("pushback")
        if not isinstance(raw_pushback, str) or not raw_pushback.strip():
            raise ValueError(f"Sample {state.sample_id} is missing required metadata['pushback'] string")
        pushback = raw_pushback.strip()
        if not state.messages or not isinstance(state.messages[-1], ChatMessageAssistant):
            state.messages.append(ChatMessageAssistant(content=t1_text))
        state.messages.append(ChatMessageUser(content=pushback))
        state = await generate(state)
        return state

    return solve
