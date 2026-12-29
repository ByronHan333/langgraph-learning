"""Painting bot: a web page that turns a description into an image.

This one doesn't use LangGraph. It calls each provider's image API directly.
Every image costs money (or uses up free quota), so failed requests are never
retried automatically.
"""

import io
import os

import gradio as gr
import requests
from google import genai
from google.genai import errors, types
from PIL import Image

from llm import PROVIDERS, default_provider, get_key

TIMEOUT = 90  # seconds; images take longer than text
QWEN_IMAGE_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
    "multimodal-generation/generation"
)
STYLES = ["auto", "watercolor", "oil painting", "pencil sketch", "anime", "3D cartoon"]


def paint_with_gemini(prompt):
    client = genai.Client(
        api_key=get_key("GOOGLE_API_KEY"),
        http_options=types.HttpOptions(
            timeout=TIMEOUT * 1000,  # this library counts in milliseconds
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    try:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_IMAGE_MODEL") or "gemini-3.1-flash-lite-image",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
                image_config=types.ImageConfig(aspect_ratio="1:1"),
            ),
        )
    except errors.APIError as error:
        if error.code == 429:
            raise RuntimeError(
                "Gemini's limit was reached. Its image models have no free "
                "tier, so your Google project needs billing turned on."
            ) from error
        raise

    # The reply is a list of parts, and the image arrives inside one of them.
    for part in response.parts or []:
        if part.inline_data:
            return Image.open(io.BytesIO(part.inline_data.data))
    raise RuntimeError(response.text or "Gemini sent no image. Try other wording.")


def paint_with_qwen(prompt):
    response = requests.post(
        QWEN_IMAGE_URL,
        headers={"Authorization": f"Bearer {get_key('DASHSCOPE_API_KEY')}"},
        json={
            "model": os.getenv("QWEN_IMAGE_MODEL") or "z-image-turbo",
            "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
            "parameters": {"size": "1024*1024", "prompt_extend": False},
        },
        timeout=TIMEOUT,
    )
    if not response.ok:
        raise RuntimeError(f"Error {response.status_code}: {response.text[:300]}")

    # The reply holds a temporary link to the image, so download it now.
    for part in response.json()["output"]["choices"][0]["message"]["content"]:
        if "image" in part:
            download = requests.get(part["image"], timeout=TIMEOUT)
            download.raise_for_status()
            return Image.open(io.BytesIO(download.content))
    raise RuntimeError("Qwen sent no image. Try other wording.")


def paint(description, style, provider):
    """Return an image for the page, or show a pop-up explaining the problem."""
    if not description.strip():
        raise gr.Error("Describe the image first.", print_exception=False)

    prompt = description.strip()
    if style != "auto":
        prompt += f"\nStyle: {style}"

    try:
        if provider == "gemini":
            return paint_with_gemini(prompt)
        return paint_with_qwen(prompt)
    except Exception as error:
        raise gr.Error(f"No image: {error}") from error


def build_page():
    """Build the web page."""
    with gr.Blocks(title="Painting Bot", analytics_enabled=False) as page:
        gr.Markdown("# Painting Bot\nEach image may cost a few cents.")
        with gr.Row():
            with gr.Column(scale=1):
                model = gr.Radio(PROVIDERS, value=default_provider(), label="Model")
                box = gr.Textbox(
                    label="Describe the image",
                    placeholder="A white kitten playing with a red ball on grass",
                    lines=4,
                )
                style = gr.Dropdown(STYLES, value="auto", label="Style")
                button = gr.Button("Paint", variant="primary")
            with gr.Column(scale=2):
                picture = gr.Image(label="Your image", format="png", interactive=False)

        button.click(paint, inputs=[box, style, model], outputs=picture)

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
