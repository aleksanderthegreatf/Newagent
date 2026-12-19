import gradio as gr

from ai_agent.local_agent import LocalSearchAgent
from ai_agent.local_model import Transformer

MODEL_PATH = "checkpoints/model_v2"


def build_agent():
    model, tokenizer = Transformer.load(MODEL_PATH, context=8000)
    return LocalSearchAgent(model, tokenizer)


agent = build_agent()


def chat(message, history):
    try:
        return agent.run(message)
    except Exception as exc:
        return f"error: {exc}"


demo = gr.ChatInterface(
    chat,
    title="From-Scratch AI Agent",
    description=(
        "A language model trained from scratch in pure numpy (856K "
        "parameters), wrapped in an agent that computes exact arithmetic, "
        "searches the web when it needs to, and falls back to its own "
        "training corpus offline. Replies are capped at 100 tokens."
    ),
    examples=[
        "what is 12 times 12?",
        "who won the most recent super bowl?",
        "tell me about the Eiffel Tower",
    ],
)

if __name__ == "__main__":
    demo.launch()
