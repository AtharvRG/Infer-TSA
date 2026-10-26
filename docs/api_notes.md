# API Notes & Model Verification

## Endpoint Details
- **Z.ai Base URL**: `https://api.z.ai/api/paas/v4`
- **Mistral Base URL**: `https://api.mistral.ai/v1`
- **Protocol**: OpenAI-compatible chat completions (`/chat/completions`), models listing (`/models`), and tool-calling support.
- **Authorization**: Bearer token via `Authorization: Bearer <API_KEY>`

## Model Discovery Command
To list accessible models on the active endpoint:
```bash
curl -s "${ZAI_BASE_URL:-https://api.z.ai/api/paas/v4}/models" \
     -H "Authorization: Bearer ${ZAI_API_KEY}"
```
Or when using the Mistral endpoint:
```bash
curl -s "${MISTRAL_BASE_URL:-https://api.mistral.ai/v1}/models" \
     -H "Authorization: Bearer ${MISTRAL_API_KEY}"
```

## Recommended Models

### Expansion Model (Flash tier / Candidate Generation)
- **Role**: Cheap, fast candidate action generation for MCTS tree node expansion (parallel $K$ actions).
- **Z.ai Model**: `glm-4-flash` (or `glm-4.5-flash`)
- **Mistral / Proxy Model**: `glm-4-flash` or `mistral-small-latest`
- **Pricing**: ~$0.0001 / 1K tokens ($0.0000001 / token)

### Finalization & Critique Model (Flagship tier / Verification)
- **Role**: High-capacity model used for state verification, self-critique rubric scoring, and final winning path selection.
- **Z.ai Model**: `glm-4-plus` (or `glm-4`)
- **Mistral / Proxy Model**: `glm-4-plus` or `mistral-large-latest`
- **Pricing**: ~$0.005 / 1K tokens ($0.000005 / token)

## Prompt Caching & System Prompts
- To maximize latency and cost savings (via prompt caching if supported by the provider), system prompts are kept byte-identical across calls in the same run.
- Usage tracking captures `response.usage.prompt_tokens` and `response.usage.completion_tokens` on every completion, streamed or unstreamed.
