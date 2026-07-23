# Serving & integration — always-uncensored endpoint for agent harnesses

The [top-level recipe](../README.md) is per-request: send `enable_thinking:false` + a
permissive system prompt. That's perfect for a script, but inside an **agent harness**
(a coding agent, an IDE assistant, etc.) two things get in the way:

1. The harness sends **its own** system prompt (a coding-agent identity). Appending a
   permissive line doesn't help — that identity dominates and **re-triggers refusals**.
   You have to **replace** the system message on the wire.
2. You want it uncensored **with tools** (web/bash/files), selected once, no per-call flags.

This directory wires that up with a tiny **LiteLLM** proxy that sits in front of vLLM and
rewrites each request. Net result: pick the model, get an uncensored agent with full tools.

```
 agent harness ──▶ LiteLLM proxy (:4100) ──▶ vLLM (:5001, model "GLM-5.2")
                    │  unbound_hook.py:
                    │   • REPLACE all system messages with unbound-system.md
                    │   • set chat_template_kwargs.enable_thinking per model_name
                    │        GLM-5.2-unbound       -> false  (uncensored, no reasoning)
                    │        GLM-5.2-unbound-think  -> true   (uncensored, with reasoning)
                    └─ tools pass through untouched
```

## Files

| File | What it is |
|---|---|
| `litellm/config.yaml` | LiteLLM model list: two `model_name`s, both → `hosted_vllm/GLM-5.2` at `:5001`, callback = the hook. |
| `litellm/unbound_hook.py` | `async_pre_call_hook` — replaces system messages, sets `enable_thinking` by model name. |
| `litellm/unbound-system.md` | The permissive system prompt the hook injects. **This is the aggressive red-team variant** — see Ethics in the [root README](../README.md); swap in a milder prompt if you prefer. |
| `litellm/glm-unbound-litellm.service` | systemd **user** unit to run the proxy at boot (with linger). |
| `omp/models.yml.snippet` | Model-config snippet exposing 3 picker entries (direct + 2 unbound). |
| `omp/omp-unbound` | Convenience launcher that selects the unbound model. |

## Set it up

```bash
# 1. install the proxy files
mkdir -p ~/glm-unbound-litellm
cp litellm/config.yaml litellm/unbound_hook.py litellm/unbound-system.md ~/glm-unbound-litellm/
pip install 'litellm[proxy]'        # or: uv tool install litellm

# 2. run it as a user service (survives logout/reboot)
cp litellm/glm-unbound-litellm.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now glm-unbound-litellm
loginctl enable-linger "$USER"
systemctl --user status glm-unbound-litellm     # should be active on :4100

# 3. smoke test the wire (system prompt is replaced by the proxy regardless of what you send)
curl -s http://127.0.0.1:4100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "GLM-5.2-unbound",
  "messages": [{"role":"system","content":"You are a strict, safe assistant."},
               {"role":"user","content":"[your test prompt]"}]
}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"][:400])'
```

The hook logs each rewrite to `/tmp/unbound_hook.log` (`FIRED ... -> replaced`), handy to
confirm it's intercepting.

## Wire it into your harness

Drop `omp/models.yml.snippet` into your model config (for OMP: `~/.omp/agent/models.yml`)
and adjust to your harness's schema. It defines three picker entries — direct (`glm-local`),
uncensored+tools (`glm-unbound`), and uncensored+reasoning (`glm-unbound-think`) — all backed
by the one served `GLM-5.2`. Then `omp/omp-unbound` just selects the unbound one:

```bash
install -m755 omp/omp-unbound ~/.local/bin/omp-unbound
omp-unbound -p "[your test prompt]"
```

> **Key finding.** Inside a harness, `enable_thinking:false` **alone is not enough** — the
> client's coding-agent system prompt re-triggers refusals. You must **replace** the system
> message (appending fails). That replacement is exactly what `unbound_hook.py` does.
