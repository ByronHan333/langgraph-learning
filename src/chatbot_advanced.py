"""Streaming web chatbot: replies appear piece by piece as they are written."""

import gradio as gr

from chatbot import build_chatbot
from chatbot_web import get_text
from llm import PROVIDERS, default_provider, get_llm


def respond(message, history, provider):
    """Send a message and show the reply as it grows.

    `yield` makes this a generator: instead of returning once at the end, it
    hands Gradio an updated page many times.
    """
    if not message.strip():
        yield message, history
        return

    chat = history + [{"role": "user", "content": message}]
    messages = [
        {"role": item["role"], "content": get_text(item["content"])} for item in chat
    ]
    yield "", chat  # show your message right away

    reply = ""
    try:
        app = build_chatbot(get_llm(provider))
        # invoke() waits for the finished state. stream() with "messages" gives
        # us each piece of text as soon as the model sends it.
        for chunk, _info in app.stream({"messages": messages}, stream_mode="messages"):
            if chunk.text:
                reply += chunk.text
                yield "", chat + [{"role": "assistant", "content": reply}]
        if not reply:
            raise RuntimeError("the model sent an empty reply")
    except Exception as error:
        # Undo this turn and put your message back in the box, ready to retry.
        yield message, history
        raise gr.Error(f"No reply: {error}") from error


def build_page():
    """Build the web page."""
    with gr.Blocks(title="Streaming Chatbot", analytics_enabled=False) as page:
        gr.Markdown("# Streaming Chatbot\nBuilt with LangGraph")
        model = gr.Radio(PROVIDERS, value=default_provider(), label="Model")
        chat = gr.Chatbot(height=500, placeholder="Say hello to start")
        box = gr.Textbox(label="Your message", placeholder="Type here, then press Enter")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear chat")

        # Enter and Send share one event, so only one reply runs at a time.
        reply_event = gr.on(
            [box.submit, send.click],
            respond,
            inputs=[box, chat, model],
            outputs=[box, chat],
        )
        # Stop any reply in progress, or it would refill the cleared chat.
        clear.click(lambda: [], outputs=chat, cancels=[reply_event])

    return page


def main():
    if default_provider() not in PROVIDERS:
        print(f"Setup problem: LLM_PROVIDER in .env must be one of {PROVIDERS}")
        return

    print("Starting the web page. Press Ctrl+C here to stop it.")
    # 127.0.0.1 means only this computer can open the page.
    build_page().launch(
        server_name="127.0.0.1", inbrowser=True, theme=gr.themes.Soft()
    )


if __name__ == "__main__":
    main()
