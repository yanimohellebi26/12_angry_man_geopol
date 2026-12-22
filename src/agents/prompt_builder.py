"""Prompt assembly for a debate turn (spec §4.2, §7).

The agent persona lives in `SystemConfig.system_prompt` (sent as the system
message by the router). This module builds the USER message: the question, the
running transcript, and the strict JSON output contract.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.models.agent_response import RagCitation
from src.models.debate import DebateConfig, DebateState, SystemConfig

# Explicit, model-agnostic JSON contract (spec §7.2). The "ONLY JSON / no <think>"
# instruction matters for small + reasoning models.
_JSON_CONTRACT = """Reponds UNIQUEMENT avec un objet JSON valide. Aucun texte avant ou apres,
aucune balise <think>, aucun bloc markdown. Schema exact:
{
  "agent_id": <int>,
  "round": <int>,
  "position": "<ta position en 1-2 phrases>",
  "conviction_score": <entier de 1 a 10>,
  "target_agents": [<ids des agents auxquels tu reagis>],
  "arguments": ["<argument 1>", "<argument 2>"],
  "rag_citations": [],
  "vote": "probable" | "improbable" | "abstention",
  "position_changed": true ou false,
  "change_reason": "<raison si tu as change d'avis, sinon null>"
}"""


def build_transcript(state: DebateState) -> str:
    """Compact text of prior rounds for context injection."""
    if not state.rounds:
        return ""
    lines: list[str] = []
    for rs in state.rounds:
        lines.append(f"--- Tour {rs.round_num} ---")
        for r in sorted(rs.responses, key=lambda x: x.agent_id):
            arg = r.arguments[0] if r.arguments else ""
            lines.append(
                f'Agent {r.agent_id}: "{r.position}" '
                f"(conviction {r.conviction_score}/10, vote {r.vote.value}) {arg}".rstrip()
            )
    return "\n".join(lines)


def build_sources_block(citations: Sequence[RagCitation]) -> str:
    """Format retrieved RAG citations as a numbered SOURCES block (Config C)."""
    if not citations:
        return ""
    lines = [
        "SOURCES (notes synthetiques ecrites pour cette experience: ni articles de presse, "
        "ni rapports; ne les attribue a aucun organisme):"
    ]
    for i, c in enumerate(citations, start=1):
        lines.append(f"[{i}] {c.source}: \"{c.excerpt}\"")
    return "\n".join(lines)


def build_vote_block(config: DebateConfig) -> str:
    """What each vote claims, so that every agent answers the same question."""
    if not (config.vote_probable and config.vote_improbable):
        return ""
    return "\n".join(
        [
            "SENS DU VOTE:",
            f'- "probable" = {config.vote_probable}.',
            f'- "improbable" = {config.vote_improbable}.',
            '- "abstention" = tu ne peux pas trancher entre les deux.',
            "Ton vote doit dire la meme chose que ta position.",
        ]
    )


def build_user_prompt(
    agent: SystemConfig,
    question: str,
    state: DebateState,
    round_num: int,
    citations: Sequence[RagCitation] = (),
) -> str:
    """Assemble the user-turn prompt for one agent at a given round.

    When `citations` are supplied (Config C / RAG), a SOURCES block is injected
    and the agent is asked to ground its arguments and populate `rag_citations`.
    """
    parts: list[str] = [f"QUESTION DU DEBAT: {question}", ""]
    if vote_block := build_vote_block(state.config):
        parts += [vote_block, ""]
    parts.append(
        f"Tu es l'agent {agent.agent_id} ({agent.archetype}). Nous sommes au tour {round_num}."
    )
    if round_num == 0:
        parts.append(
            "Donne ta position initiale sur la question, ta conviction (1-10) et ton vote."
        )
    else:
        parts += [
            "Voici le debat jusqu'ici. Cite et reagis a 1-2 autres agents "
            "(mets leurs ids dans target_agents), maintiens ou ajuste ta position, "
            "donne ta conviction et ton vote.",
            "",
            "TRANSCRIPT:",
            build_transcript(state),
        ]
    if citations:
        parts += [
            "",
            build_sources_block(citations),
            "Appuie tes arguments sur ces sources et reporte celles que tu utilises "
            "dans rag_citations (avec source et excerpt).",
        ]
    parts += [
        "",
        f"Utilise agent_id={agent.agent_id} et round={round_num}.",
        _JSON_CONTRACT,
    ]
    if agent.prompt_suffix:
        parts.append(agent.prompt_suffix)
    return "\n".join(parts)
