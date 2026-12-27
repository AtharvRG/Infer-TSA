"""LLM client for InferTSA supporting cascade models, retries, and token budgeting."""

import asyncio
import json
import logging
import random
from typing import Any, Dict, List, Optional, Tuple

import openai
from openai import AsyncOpenAI

from infertsa.config import settings
from infertsa.llm.budget import BudgetExhausted, Ledger
from infertsa.tools.schema import Action, extract_plain_text

logger = logging.getLogger(__name__)


class LLMClient:
    """Async OpenAI-compatible client wrapper for InferTSA with budget enforcement."""

    def __init__(
        self,
        ledger: Ledger,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.ledger = ledger
        self.client = client or AsyncOpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key or "sk-dummy-infertsa",
        )

    async def _call_with_retry(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: float = 0.7,
        max_retries: int = 3,
        node_id: Optional[str] = None,
        return_all_actions: bool = False,
    ) -> Tuple[Any, str, int, int]:
        """Execute chat completion with jittered exponential backoff and budget check."""
        # 1. Budget pre-check with dynamic estimate
        est_tokens = max(200, sum(len(str(m.get("content", "") or "")) for m in messages) // 4 + 100)
        if not self.ledger.can_spend(model, estimate=est_tokens):
            raise BudgetExhausted(f"Cannot spend estimated {est_tokens} on {model}: budget limits reached.")

        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                # Use standard completion call with stream=False for reliable usage accounting
                response = await self.client.chat.completions.create(**kwargs)

                prompt_tokens = 0
                completion_tokens = 0
                if hasattr(response, "usage") and response.usage:
                    prompt_tokens = response.usage.prompt_tokens or 0
                    completion_tokens = response.usage.completion_tokens or 0
                else:
                    # Fallback token estimation
                    prompt_tokens = sum(len(m.get("content", "") or "") for m in messages) // 4 + 100
                    completion_tokens = 100

                # Record spend in ledger
                self.ledger.spend(model, prompt_tokens, completion_tokens, node_id=node_id)

                message = response.choices[0].message
                content = extract_plain_text(message.content or "")

                parsed_actions: List[Action] = []

                # Parse all tool calls if present
                if message.tool_calls:
                    for tc in message.tool_calls:
                        name = tc.function.name
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        parsed_actions.append(Action(name=name, args=args, rationale=content))
                elif content.strip():
                    # Attempt JSON parse of content in case model output structured JSON directly
                    fallback = self._parse_fallback_action(content)
                    if fallback:
                        parsed_actions.append(fallback)

                primary_action = parsed_actions[0] if parsed_actions else None

                if return_all_actions:
                    return parsed_actions, content, prompt_tokens, completion_tokens
                return primary_action, content, prompt_tokens, completion_tokens

            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as e:
                last_error = e
                if attempt == max_retries:
                    break
                wait_time = (2 ** attempt) + random.uniform(0.1, 0.5)
                # Check for Retry-After header
                if hasattr(e, "response") and e.response is not None:
                    retry_header = e.response.headers.get("Retry-After")
                    if retry_header and retry_header.isdigit():
                        wait_time = float(retry_header)
                logger.warning(f"Retrying LLM call ({attempt + 1}/{max_retries}) after {wait_time:.1f}s: {e}")
                await asyncio.sleep(wait_time)
            except BudgetExhausted:
                raise
            except Exception as e:
                last_error = e
                logger.error(f"Unexpected error in LLM call: {e}")
                break

        if last_error:
            raise last_error
        raise RuntimeError("LLM call failed with no error captured.")

    def _parse_fallback_action(self, text: str) -> Optional[Action]:
        """Try parsing action from plain text / markdown JSON code blocks."""
        cleaned = text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

        import re
        match = re.search(r'\{[^{}]*"name"[^{}]*\}', cleaned, re.DOTALL)
        if match:
            candidate = match.group(0)
        else:
            candidate = cleaned

        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and "name" in data:
                return Action(name=data["name"], args=data.get("args", {}), rationale=text)
        except Exception:
            pass
        return None

    async def expand(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        k: int = 3,
        node_id: Optional[str] = None,
    ) -> List[Action]:
        """Generate K parallel candidate actions via the cheap expansion model.

        Args:
            messages: Conversation history leading to current state.
            tools: OpenAI tool definitions available to the agent.
            k: Number of candidate branches to sample.
            node_id: Tree node ID associated with this expansion.

        Returns:
            List[Action]: Deduplicated candidate actions.
        """
        tasks = [
            self._call_with_retry(
                model=settings.EXPAND_MODEL,
                messages=messages,
                tools=tools,
                temperature=0.7 + (i * 0.1),
                node_id=node_id,
                return_all_actions=True,
            )
            for i in range(k)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for res in results:
            if isinstance(res, BudgetExhausted):
                raise res

        actions: List[Action] = []
        seen = set()
        for res in results:
            if isinstance(res, Exception):
                logger.warning(f"Expansion call failed: {res}")
                continue
            cand_actions, _, _, _ = res
            if isinstance(cand_actions, list):
                for act in cand_actions:
                    if act is not None and act not in seen:
                        seen.add(act)
                        actions.append(act)
            elif cand_actions is not None and cand_actions not in seen:
                seen.add(cand_actions)
                actions.append(cand_actions)

        return actions

    async def finalize(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        node_id: Optional[str] = None,
    ) -> Tuple[Action, str]:
        """Invoke flagship model to finalize best path and provide one-paragraph rationale.

        Args:
            messages: Context and history for final path evaluation.
            tools: Optional tools available for final verification.
            node_id: Target search node ID.

        Returns:
            Tuple[Action, str]: Final verified action and rationale summary.
        """
        action, rationale, _, _ = await self._call_with_retry(
            model=settings.FINALIZE_MODEL,
            messages=messages,
            tools=tools,
            temperature=0.2,
            node_id=node_id,
        )

        if action is None:
            action = Action(name="submit", args={"summary": rationale or "Completed search trajectory."})

        return action, rationale

    async def critique(
        self,
        messages: List[Dict[str, Any]],
        rubric: str,
        node_id: Optional[str] = None,
    ) -> Tuple[float, str]:
        """Score state on 0-1 scale using self-critique rubric."""
        system_eval = {
            "role": "system",
            "content": (
                "You are an objective judge evaluating software agent progress. "
                "Assess whether the state solves the task. Respond with strict JSON:\n"
                '{"score": <float between 0.0 and 1.0>, "reason": "<one sentence>"}'
            ),
        }
        user_prompt = {
            "role": "user",
            "content": f"Rubric and state details:\n{rubric}\nProvide score between 0.0 and 1.0 in strict JSON.",
        }

        eval_messages = [system_eval] + [m for m in messages if m["role"] != "system"] + [user_prompt]

        try:
            _, text, _, _ = await self._call_with_retry(
                model=settings.EXPAND_MODEL,
                messages=eval_messages,
                tools=None,
                temperature=0.1,
                node_id=node_id,
            )

            # Extract JSON
            clean = text.strip()
            if "```json" in clean:
                clean = clean.split("```json", 1)[1].split("```", 1)[0].strip()
            elif "```" in clean:
                clean = clean.split("```", 1)[1].split("```", 1)[0].strip()

            import re
            match = re.search(r'\{[^{}]*"score"[^{}]*\}', clean, re.DOTALL)
            if not match:
                match = re.search(r'\{.*\}', clean, re.DOTALL)
            if match:
                clean = match.group(0)

            data = json.loads(clean)
            score = float(data.get("score", 0.0))
            score = max(0.0, min(1.0, score))
            return score, str(data.get("reason", ""))
        except Exception as e:
            logger.warning(f"Self-critique parse failed ({e}), defaulting to 0.0")
            return 0.0, f"Critique failed: {e}"
