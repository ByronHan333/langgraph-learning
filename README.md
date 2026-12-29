# LangGraph chatbot

A small chatbot built while learning [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview). It comes in three versions, each adding one idea to the last. All of them can use Google Gemini or Alibaba Cloud's Qwen.

| Version | What it adds |
|---|---|
| [`chatbot.py`](src/chatbot.py) | A chat in the terminal, using a one-step LangGraph graph |
| [`chatbot_web.py`](src/chatbot_web.py) | A web page made with Gradio, with a model switch |
| [`chatbot_advanced.py`](src/chatbot_advanced.py) | Streaming: replies appear as they are written |

## Setup

You need Python 3.12 and an API key for one provider:

- **Gemini:** [Google AI Studio](https://aistudio.google.com/apikey)
- **Qwen:** [Alibaba Cloud Model Studio](https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key) (use the Beijing region)

On macOS or Linux:

```bash
git clone https://github.com/ByronHan333/langgraph-learning.git
cd langgraph-learning
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and add your key. Git ignores this file, so your key won't be committed.

## Run

```bash
python src/chatbot.py            # terminal
python src/chatbot_web.py        # web page
python src/chatbot_advanced.py   # web page with streaming
```

The web versions open in your browser and can only be reached from your own computer. Press `Ctrl+C` in the terminal to stop them.

## Settings

Set these in `.env`, then restart the chatbot.

| Setting | Purpose |
|---|---|
| `LLM_PROVIDER` | Provider to start with: `gemini` (default) or `qwen` |
| `GOOGLE_API_KEY` | Gemini key |
| `DASHSCOPE_API_KEY` | Qwen key |
| `GEMINI_MODEL` | Optional: use a different Gemini model |
| `QWEN_MODEL` | Optional: use a different Qwen model |

## How it works

```
START -> chat -> END
```

- **State** is the list of messages in the conversation.
- **The `chat` node** sends those messages to the model and adds its reply to the list.
- **Memory** comes from sending the whole conversation each time. It is not saved, so restarting the program or refreshing the page starts a new chat.

All three versions share this graph, which is built in `chatbot.py`. The provider setup is in [`llm.py`](src/llm.py).

## Troubleshooting

- **"API key not valid" (401):** check the key in `.env`, make sure it appears only once, then restart.
- **"Timed out":** the provider couldn't be reached in time. Try again, or switch providers.
- **"Access to model denied" from Qwen (403):** activate Model Studio by signing in to its console, and complete identity verification if asked.
