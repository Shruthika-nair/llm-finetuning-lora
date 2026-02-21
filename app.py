"""Gradio demo UI for the fine-tuned LoRA model."""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import config

# Global model references
model = None
tokenizer = None


def load_model():
    """Load model — tries LoRA adapter first, falls back to base model."""
    global model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME, torch_dtype=torch.float32, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, config.ADAPTER_DIR)
        model = model.merge_and_unload()
        print("Loaded fine-tuned LoRA model")
    except Exception:
        print("LoRA adapter not found — loading base model for demo")
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME, torch_dtype=torch.float32, device_map="auto"
        )

    model.eval()


def generate_response(instruction, input_text, max_tokens, temperature):
    """Generate a response for the given instruction."""
    if model is None:
        load_model()

    if input_text.strip():
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n"
        )
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=config.TOP_P,
            top_k=config.TOP_K,
            repetition_penalty=config.REPETITION_PENALTY,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()

    return response


# Build Gradio interface
with gr.Blocks(title="LoRA Fine-tuned LLM Demo") as demo:
    gr.Markdown("# LoRA Fine-tuned LLM Demo")
    gr.Markdown(
        f"Fine-tuned **{config.MODEL_NAME}** using LoRA (PEFT) on the Alpaca dataset. "
        "Enter an instruction and optionally provide context input."
    )

    with gr.Row():
        with gr.Column():
            instruction_input = gr.Textbox(
                label="Instruction",
                placeholder="e.g., Explain quantum computing in simple terms",
                lines=3,
            )
            context_input = gr.Textbox(
                label="Input (optional)",
                placeholder="Additional context for the instruction...",
                lines=2,
            )
            with gr.Row():
                max_tokens_slider = gr.Slider(
                    minimum=32, maximum=512, value=256, step=32, label="Max Tokens"
                )
                temp_slider = gr.Slider(
                    minimum=0.1, maximum=1.5, value=0.7, step=0.1, label="Temperature"
                )
            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(label="Response", lines=12, interactive=False)

    generate_btn.click(
        fn=generate_response,
        inputs=[instruction_input, context_input, max_tokens_slider, temp_slider],
        outputs=output_box,
    )

    gr.Examples(
        examples=[
            ["Explain the concept of machine learning in simple terms.", "", 256, 0.7],
            ["Write a Python function to reverse a linked list.", "", 300, 0.5],
            ["Summarize the following text.", "Artificial intelligence is transforming industries worldwide.", 200, 0.7],
        ],
        inputs=[instruction_input, context_input, max_tokens_slider, temp_slider],
    )


if __name__ == "__main__":
    load_model()
    demo.launch(share=False)
