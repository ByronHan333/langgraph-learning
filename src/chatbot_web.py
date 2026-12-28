"""Web page chatbot: the same graph as chatbot.py, with a Gradio front end."""

import gradio as gr

from chatbot import build_chatbot
from llm import PROVIDERS, default_provider, get_llm


def get_text(content):
    """Gradio stores a message as a list of parts. Join the text parts."""
    if isinstance(content, str):
        return content
    return "".join(part["text"] for part in content if part.get("type") == "text")


def build_page():
    """Build the web page."""

    # Gradio calls this with the values of `inputs` and puts what it returns
    # into `outputs` (both are set where the events are connected, below).
    def respond(message, history, provider):
        if not message.strip():
            return message, history

        history = history + [{"role": "user", "content": message}]
        # LangChain turns role/content dicts into message objects for us.
        messages = [
            {"role": item["role"], "content": get_text(item["content"])}
            for item in history
        ]

        try:
            # Build the graph with whichever model is selected right now.
            app = build_chatbot(get_llm(provider))
            result = app.invoke({"messages": messages})
        except Exception as error:
            # Shows a pop-up. The page keeps your message so you can retry.
            raise gr.Error(f"No reply: {error}") from error

        reply = result["messages"][-1].text
        return "", history + [{"role": "assistant", "content": reply}]

    with gr.Blocks(title="LangGraph Chatbot", analytics_enabled=False) as page:
        gr.Markdown("# LangGraph Chatbot\nBuilt with LangGraph")
        model = gr.Radio(PROVIDERS, value=default_provider(), label="Model")
        chat = gr.Chatbot(height=500, placeholder="Say hello to start")
        box = gr.Textbox(label="Your message", placeholder="Type here, then press Enter")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear chat")

        # Pressing Enter and clicking Send do the same thing.
        box.submit(respond, inputs=[box, chat, model], outputs=[box, chat])
        send.click(respond, inputs=[box, chat, model], outputs=[box, chat])
        clear.click(lambda: [], outputs=chat)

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
