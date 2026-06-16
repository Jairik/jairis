# Jairis - Jairik's Autonomous Interface (for) Routine (and) I-annoying Systems

Still working on the name lol.

This project will serve as a complete AI assistant, basically just being like Jarvis from Iron Man but instead of building stuff, it can like tell me the weather and summarize my emails and stuff.

This is super-high level what i'm thinking:

- Raspberry Pi with fun touchscreen
- Lightweight TTS engine (supertonic with hack-y custom voices)
- LiteLLM for model routing to minimize costs and balance confidientality with power
- OpenClaw or something for agent orchestration and the fun stuff (need to look more into this)
- Some sort of funny uncensored llm (like a knock-off grok) because that would be funny
- A bunch of pre-defined tools for common tasks

In terms of current specific models:

```text
┌─────────────────────────────────────────────────────────────┐
│                    OPENCLAW MODEL STACK                     │
└─────────────────────────────────────────────────────────────┘

                    ┌──────────────────────┐
                    │   LiteLLM Router     │
                    │ Privacy + complexity │
                    └──────────┬───────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼

┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ TINY LOCAL       │  │ ECONOMY CLOUD    │  │ STRONG CLOUD     │
│ Qwen3-0.6B       │  │ Ministral 8B 3.0 │  │ Mistral Large 3  │
│ Q4_K_M / Pi 5    │  │ Amazon Bedrock   │  │ Amazon Bedrock   │
├──────────────────┤  ├──────────────────┤  ├──────────────────┤
│ • Classification │  │ • General chat   │  │ • Hard reasoning │
│ • Extraction     │  │ • Summaries      │  │ • Long documents │
│ • Formatting     │  │ • Simple coding  │  │ • Complex tools   │
│ • Private/local  │  │ • Normal tools   │  │ • Debugging       │
├──────────────────┤  ├──────────────────┤  ├──────────────────┤
│ Cost: local only │  │ $0.15 / 1M input │  │ $0.50 / 1M input │
│                  │  │ $0.15 / 1M output│  │ $1.50 / 1M output│
└──────────────────┘  └──────────────────┘  └──────────────────┘

                               │
                               ▼

                    ┌──────────────────────┐
                    │ MAXIMUM / CODING     │
                    │ OpenAI Codex model   │
                    │ via OpenClaw OAuth   │
                    ├──────────────────────┤
                    │ • Repository changes │
                    │ • Multi-file coding  │
                    │ • Architecture       │
                    │ • Difficult debugging│
                    ├──────────────────────┤
                    │ Cost: included within│
                    │ subscription limits  │
                    └──────────────────────┘
```

However I am still considering using non-bedrock alternatives, like stuff on openrouter, for making it a bit cheaper. I'll probably end up making a large regex ruleset and training a super light classifier, not sure, it just sucks that pretty much every provider is going to use my data somehow.