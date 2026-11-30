"""
Entrypoint for Gradio, see https://gradio.app/
"""

import platform
import asyncio
import base64
import os
import io
import json
from datetime import datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import cast, Dict
from PIL import Image
from io import BytesIO

import gradio as gr
from anthropic import APIResponse
from anthropic.types import TextBlock
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock, BetaThinkingBlock
from anthropic.types.tool_use_block import ToolUseBlock

from screeninfo import get_monitors
from computer_use_demo.tools.logger import logger, truncate_string
from computer_use_demo.rpa_api import mask

logger.info("Starting the gradio app")

screens = get_monitors()
logger.info(f"Found {len(screens)} screens")

from computer_use_demo.loop import APIProvider, sampling_loop_sync, capture_screenshot_dhash, markov_actions_loop

from computer_use_demo.tools import ToolResult, FixActionTool, ComputerTool
from computer_use_demo.tools.computer import get_screen_details
from computer_use_demo.tools.fix_action import compute_hash
SCREEN_NAMES, SELECTED_SCREEN_INDEX = get_screen_details()

API_KEY_FILE = "./api_keys.json"

WARNING_TEXT = "⚠️ Security Alert: Do not provide access to sensitive accounts or data, as malicious web content can hijack Agent's behavior. Keep monitor on the Agent's actions."


import sys, pyautogui
# For Python ≥3.7: switch stdout/stderr to UTF-8
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
pyautogui.FAILSAFE = False

import pydantic

_original_model_dump = pydantic.BaseModel.model_dump

def _patched_model_dump(self, **kwargs):
    if 'by_alias' in kwargs and kwargs['by_alias'] is None:
        kwargs['by_alias'] = False
    return _original_model_dump(self, **kwargs)

pydantic.BaseModel.model_dump = _patched_model_dump


def get_resource_path(relative_path):
    """Get absolute path to resource, works for dev and PyInstaller."""
    if getattr(sys, 'frozen', False):
        # Running as compiled exe - files are in sys._MEIPASS
        base_path = sys._MEIPASS
    else:
        # Running as script
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)


def setup_state(state):

    if "messages" not in state:
        state["messages"] = []
    # -------------------------------
    if "planner_model" not in state:
        state["planner_model"] = "gpt-4o"  # default
        state["planner_model"] = "claude-3-5-sonnet-20241022"  # default
    if "actor_model" not in state:
        state["actor_model"] = "ShowUI"    # default
        state["actor_model"] = "claude-3-5-sonnet-20241022"    # default

    if "planner_provider" not in state:
        state["planner_provider"] = "openai"  # default
        state["planner_provider"] = "anthropic"  # default
    if "actor_provider" not in state:
        state["actor_provider"] = "local"    # default

     # Fetch API keys from environment variables
    if "openai_api_key" not in state: 
        state["openai_api_key"] = os.getenv("OPENAI_API_KEY", "")
    if "anthropic_api_key" not in state:
        state["anthropic_api_key"] = os.getenv("ANTHROPIC_API_KEY", "")    
    if "qwen_api_key" not in state:
        state["qwen_api_key"] = os.getenv("QWEN_API_KEY", "")
    if "ui_tars_url" not in state:
        state["ui_tars_url"] = ""
    if "gemini_api_key" not in state:
        state["gemini_api_key"] = os.getenv("GEMINI_API_KEY", "")    

    # Set the initial api_key based on the provider
    if "planner_api_key" not in state:
        if state["planner_provider"] == "openai":
            state["planner_api_key"] = state["openai_api_key"]
        elif state["planner_provider"] == "anthropic":
            state["planner_api_key"] = state["anthropic_api_key"]
        elif state["planner_provider"] == "qwen":
            state["planner_api_key"] = state["qwen_api_key"]
        else:
            state["planner_api_key"] = ""

    logger.info(f"loaded initial api_key for {state['planner_provider']}: {mask(state['planner_api_key'])}")

    if not state["planner_api_key"]:
        logger.warning("Planner API key not found. Please set it in the environment or paste in textbox.")


    if "selected_screen" not in state:
        state['selected_screen'] = SELECTED_SCREEN_INDEX if SCREEN_NAMES else 0

    if "auth_validated" not in state:
        state["auth_validated"] = False
    if "responses" not in state:
        state["responses"] = {}
    if "tools" not in state:
        state["tools"] = {}
    if "only_n_most_recent_images" not in state:
        state["only_n_most_recent_images"] = 10 # 10
    if "custom_system_prompt" not in state:
        state["custom_system_prompt"] = ""
        # remove if want to use default system prompt
        device_os_name = "Windows" if platform.system() == "Windows" else "Mac" if platform.system() == "Darwin" else "Linux"
        state["custom_system_prompt"] += f"\n\nNOTE: you are operating a {device_os_name} machine"
    if "hide_images" not in state:
        state["hide_images"] = False
    if 'chatbot_messages' not in state:
        state['chatbot_messages'] = []
        
    if "showui_config" not in state:
        state["showui_config"] = "Default"
    if "max_pixels" not in state:
        state["max_pixels"] = 1344
    if "awq_4bit" not in state:
        state["awq_4bit"] = False


async def main(state):
    """Render loop for Gradio"""
    setup_state(state)
    return "Setup completed"


def validate_auth(provider: APIProvider, api_key: str | None):
    if provider == APIProvider.ANTHROPIC:
        if not api_key:
            return "Enter your Anthropic API key to continue."
    if provider == APIProvider.BEDROCK:
        import boto3

        if not boto3.Session().get_credentials():
            return "You must have AWS credentials set up to use the Bedrock API."
    if provider == APIProvider.VERTEX:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError

        if not os.environ.get("CLOUD_ML_REGION"):
            return "Set the CLOUD_ML_REGION environment variable to use the Vertex API."
        try:
            google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except DefaultCredentialsError:
            return "Your google cloud credentials are not set up correctly."


def _api_response_callback(response: APIResponse[BetaMessage], response_state: dict):
    response_id = datetime.now().isoformat()
    response_state[response_id] = response


def _tool_output_callback(tool_output: ToolResult, tool_id: str, tool_state: dict):
    tool_state[tool_id] = tool_output


def chatbot_output_callback(message, chatbot_state, task_actions = [], tooluses = [], enable_tooluse_logs = False, hide_images=False, sender="bot"):
    
    def _render_message(message: str | BetaTextBlock | BetaToolUseBlock | ToolResult, hide_images=False):
    
        logger.info(f"_render_message: {str(message)[:100]}")

        if isinstance(message, str):
            return message
        
        is_tool_result = not isinstance(message, str) and (
            isinstance(message, ToolResult)
            or message.__class__.__name__ == "ToolResult"
            or message.__class__.__name__ == "CLIResult"
        )
        if not message or (
            is_tool_result
            and hide_images
            and not hasattr(message, "error")
            and not hasattr(message, "output")
        ):  # return None if hide_images is True
            return
        # render tool result
        if is_tool_result:
            message = cast(ToolResult, message)
            # if message.output:
            #     return message.output
            # if message.error:
            #     return f"Error: {message.error}"
            # if message.base64_image and not hide_images:
            #     # somehow can't display via gr.Image
            #     # image_data = base64.b64decode(message.base64_image)
            #     # return gr.Image(value=Image.open(io.BytesIO(image_data)))
            #     return f'<img src="data:image/png;base64,{message.base64_image}">'

            message_outputs = []
            if message.output:
                message_outputs.append(message.output)
            if message.error:
                message_outputs.append(f"Error: {message.error}")
            if message.base64_image and not hide_images:
                # somehow can't display via gr.Image
                # image_data = base64.b64decode(message.base64_image)
                # return gr.Image(value=Image.open(io.BytesIO(image_data)))
                message_outputs.append(f'<img src="data:image/png;base64,{message.base64_image}">')
                # message_outputs.append(f'<screenshot>')
            if message_outputs:
                return message_outputs

        elif isinstance(message, BetaTextBlock) or isinstance(message, TextBlock):
            return message.text
        elif isinstance(message, BetaThinkingBlock):
            return f"<thinking>{message.thinking}</thinking>"
        elif isinstance(message, BetaToolUseBlock) or isinstance(message, ToolUseBlock):
            task_actions.append(message.input)
            if enable_tooluse_logs:
                tooluses.append({message.name: message.input})
            # tooluses.append({message.name: message.input})
            return f"Tool Use: {message.name}\nInput: {message.input}"
        else:  
            return message


    # processing Anthropic messages
    message = _render_message(message, hide_images)
    
    if not isinstance(message, list):
        message = [message]

    for m in message:
        if sender == "bot":
            chatbot_state.append((None, m))
        else:
            chatbot_state.append((m, None))
    # if sender == "bot":
    #     chatbot_state.append((None, message))
    # else:
    #     chatbot_state.append((message, None))

    # Create a concise version of the chatbot state for logging
    concise_state = [(truncate_string(user_msg), truncate_string(bot_msg)) for user_msg, bot_msg in chatbot_state]
    logger.info(f"chatbot_output_callback chatbot_state: {concise_state} (truncated)")


def process_input(user_input, state):
    
    setup_state(state)
    task_actions = []
    
    # Append the user message to state["messages"]
    state["messages"].append(
            {
                "role": "user",
                "content": [TextBlock(type="text", text=user_input)],
            }
        )

    # Append the user's message to chatbot_messages with None for the assistant's reply
    state['chatbot_messages'].append((user_input, None))
    yield state['chatbot_messages'], []  # Yield to update the chatbot UI with the user's message
    
    # Run sampling_loop_sync with the chatbot_output_callback
    for loop_msg in sampling_loop_sync(
        system_prompt_suffix=state["custom_system_prompt"],
        planner_model=state["planner_model"],
        planner_provider=state["planner_provider"],
        actor_model=state["actor_model"],
        actor_provider=state["actor_provider"],
        messages=state["messages"],
        output_callback=partial(chatbot_output_callback, chatbot_state=state['chatbot_messages'], task_actions=task_actions, hide_images=state["hide_images"]),
        tool_output_callback=partial(_tool_output_callback, tool_state=state["tools"]),
        api_response_callback=partial(_api_response_callback, response_state=state["responses"]),
        api_key=state["planner_api_key"],
        only_n_most_recent_images=state["only_n_most_recent_images"],
        selected_screen=state['selected_screen'],
        showui_max_pixels=state['max_pixels'],
        showui_awq_4bit=state['awq_4bit'],
        max_loop_count=100,
    ):  
        if loop_msg is None:
            yield state['chatbot_messages'], task_actions
            logger.info("End of task. Close the loop.")
            break
            
        yield state['chatbot_messages'], task_actions  # Yield the updated chatbot_messages to update the chatbot UI

        

def process_execute_input(user_input_json, state):
    
    setup_state(state)
    
    # print('user_input', json.loads(user_input_json))
    user_input_dict = json.loads(user_input_json)
    
    embedded_image_algo = user_input_dict.pop("embedded_image_algo", "dhash")
    tools = user_input_dict.pop("tools", [])
    image_pool = {}
    for tool in tools:
        image_pool[tool["name"]] = tool.get("embedded_images", [])
    # image_pool = [{tool["name"]: tool.get("embedded_images", [])} for tool in tools]
    additional_tool_collections = [FixActionTool(embedded_image_algo=embedded_image_algo, image_pool=image_pool, **tool) for tool in tools]
    # additional_tool_collections = cast(list[FixActionTool], user_input_dict.pop("tools", []))
    # print('additional_tool_collections', additional_tool_collections)

    # Append the user message to state["messages"]
    user_input = user_input_dict.pop("user_message", "")
    state["messages"].append(
            {
                "role": "user",
                "content": [TextBlock(type="text", text=user_input)],
            }
        )

    # Append the user's message to chatbot_messages with None for the assistant's reply
    state['chatbot_messages'].append((user_input, None))
    yield state['chatbot_messages']  # Yield to update the chatbot UI with the user's message

    # Run sampling_loop_sync with the chatbot_output_callback
    for loop_msg in sampling_loop_sync(
        system_prompt_suffix=state["custom_system_prompt"],
        planner_model=state["planner_model"],
        planner_provider=state["planner_provider"],
        actor_model=state["actor_model"],
        actor_provider=state["actor_provider"],
        messages=state["messages"],
        output_callback=partial(chatbot_output_callback, chatbot_state=state['chatbot_messages'], hide_images=state["hide_images"]),
        tool_output_callback=partial(_tool_output_callback, tool_state=state["tools"]),
        api_response_callback=partial(_api_response_callback, response_state=state["responses"]),
        api_key=state["planner_api_key"],
        only_n_most_recent_images=state["only_n_most_recent_images"],
        selected_screen=state['selected_screen'],
        showui_max_pixels=state['max_pixels'],
        showui_awq_4bit=state['awq_4bit'],
        additional_tool_collections=additional_tool_collections,
        max_loop_count=100,
    ):  
        if loop_msg is None:
            yield state['chatbot_messages']
            logger.info("End of task. Close the loop.")
            break
            

        yield state['chatbot_messages']  # Yield the updated chatbot_messages to update the chatbot UI
        
        
def process_execute_input_v2(user_input_json, state):
    
    setup_state(state)
    tooluses = []
    
    # print('user_input', json.loads(user_input_json))
    user_input_dict = json.loads(user_input_json)
    
    execute_type = user_input_dict.pop("execute_type", None)
    if execute_type and execute_type.lower() == "markov":
        for res in process_markov_execute_input(user_input_json, state):
            yield res
        return
        
    enable_tooluse_logs = user_input_dict.pop("enable_tooluse_logs", False)
    embedded_image_algo = user_input_dict.pop("embedded_image_algo", "dhash")
    tools = user_input_dict.pop("tools", [])
    logger.info(f"tools: {len(tools)} fix-action tool(s), {sum(len(t.get('embedded_images', [])) for t in tools)} embedded image(s)")
    image_pool = {}
    for tool in tools:
        image_pool[tool["name"]] = tool.get("embedded_images", [])
    # image_pool = [{tool["name"]: tool.get("embedded_images", [])} for tool in tools]
    additional_tool_collections = [FixActionTool(embedded_image_algo=embedded_image_algo, image_pool=image_pool, **tool) for tool in tools]
    # additional_tool_collections = cast(list[FixActionTool], user_input_dict.pop("tools", []))
    # print('additional_tool_collections', additional_tool_collections)

    # Append the user message to state["messages"]
    user_input = user_input_dict.pop("user_message", "")
    state["messages"].append(
            {
                "role": "user",
                "content": [TextBlock(type="text", text=user_input)],
            }
        )

    # Append the user's message to chatbot_messages with None for the assistant's reply
    state['chatbot_messages'].append((user_input, None))
    yield state['chatbot_messages'], tooluses  # Yield to update the chatbot UI with the user's message

    # Run sampling_loop_sync with the chatbot_output_callback
    for loop_msg in sampling_loop_sync(
        system_prompt_suffix=state["custom_system_prompt"],
        planner_model=state["planner_model"],
        planner_provider=state["planner_provider"],
        actor_model=state["actor_model"],
        actor_provider=state["actor_provider"],
        messages=state["messages"],
        output_callback=partial(chatbot_output_callback, chatbot_state=state['chatbot_messages'], hide_images=state["hide_images"], tooluses=tooluses, enable_tooluse_logs=enable_tooluse_logs),
        tool_output_callback=partial(_tool_output_callback, tool_state=state["tools"]),
        api_response_callback=partial(_api_response_callback, response_state=state["responses"]),
        api_key=state["planner_api_key"],
        only_n_most_recent_images=state["only_n_most_recent_images"],
        selected_screen=state['selected_screen'],
        showui_max_pixels=state['max_pixels'],
        showui_awq_4bit=state['awq_4bit'],
        additional_tool_collections=additional_tool_collections,
        max_loop_count=100,
    ):  
        if loop_msg is None:
            yield state['chatbot_messages'], tooluses
            logger.info("End of task. Close the loop.")
            break
            

        yield state['chatbot_messages'], tooluses  # Yield the updated chatbot_messages to update the chatbot UI
        


def process_markov_execute_input(user_input_json, state):
    tooluses = []
    user_input_dict = json.loads(user_input_json)
    
    # Append the user's message to chatbot_messages with None for the assistant's reply
    state['chatbot_messages'].append(("start markov rpa", None))
    yield state['chatbot_messages'], tooluses  # Yield to update the chatbot UI with the user's message
    
    # print('user_input', user_input)
    
    for loop_msg in markov_actions_loop(
        markov_message=user_input_dict,
        actor_provider=state["actor_provider"],
        system_prompt_suffix=state["custom_system_prompt"],
        api_key=state["planner_api_key"],
        gemini_api_key=state["gemini_api_key"],
        output_callback=partial(chatbot_output_callback, chatbot_state=state['chatbot_messages'], hide_images=state["hide_images"], tooluses=tooluses),
        # tool_output_callback=partial(_tool_output_callback, tool_state=state["tools"]),
        api_response_callback=partial(_api_response_callback, response_state=state["responses"]),
    ):
        yield state['chatbot_messages'], tooluses


# delete Gradio cache files (screenshots returned as gr.Image) older than 1 h, checked every 10 min
with gr.Blocks(theme=gr.themes.Soft(), delete_cache=(600, 3600)) as demo:
    
    state = gr.State({})  # Use Gradio's state management
    setup_state(state.value)  # Initialize the state

    # Retrieve screen details
    gr.Markdown("# Computer Use OOTB")

    if not os.getenv("HIDE_WARNING", False):
        gr.Markdown(WARNING_TEXT)

    with gr.Accordion("Settings", open=True): 
        with gr.Row():
            with gr.Column():
                # --------------------------
                # Planner
                planner_model = gr.Dropdown(
                    label="Planner Model",
                    choices=["gpt-4o", 
                             "gpt-4o-mini", 
                             "qwen2-vl-max", 
                             "qwen2-vl-2b (local)", 
                             "qwen2-vl-7b (local)",
                             "qwen2-vl-2b (ssh)", 
                             "qwen2-vl-7b (ssh)",
                             "qwen2.5-vl-7b (ssh)", 
                             "claude-3-5-sonnet-20241022"],
                    value="gpt-4o",
                    interactive=True,
                )
            with gr.Column():
                planner_api_provider = gr.Dropdown(
                    label="API Provider",
                    choices=[option.value for option in APIProvider],
                    value="openai",
                    interactive=False,
                )
            with gr.Column():
                planner_api_key = gr.Textbox(
                    label="Planner API Key",
                    type="password",
                    value=state.value.get("planner_api_key", ""),
                    placeholder="Paste your planner model API key",
                    interactive=True,
                )

            with gr.Column():
                gemini_api_key = gr.Textbox(
                    label="Gemini API Key",
                    type="password",
                    value=state.value.get("gemini_api_key", ""),
                    placeholder="Paste your Gemini model API key",
                    interactive=True,
                )

            with gr.Column():
                actor_model = gr.Dropdown(
                    label="Actor Model",
                    choices=["ShowUI", "UI-TARS"],
                    value="ShowUI",
                    interactive=True,
                )

            with gr.Column():
                custom_prompt = gr.Textbox(
                    label="System Prompt Suffix",
                    value="",
                    interactive=True,
                )
            with gr.Column():
                screen_options, primary_index = get_screen_details()
                SCREEN_NAMES = screen_options
                SELECTED_SCREEN_INDEX = primary_index
                screen_selector = gr.Dropdown(
                    label="Select Screen",
                    choices=screen_options,
                    value=screen_options[primary_index] if screen_options else None,
                    interactive=True,
                )
            with gr.Column():
                only_n_images = gr.Slider(
                    label="N most recent screenshots",
                    minimum=0,
                    maximum=10,
                    step=1,
                    value=2,
                    interactive=True,
                )
    
    with gr.Accordion("ShowUI Advanced Settings", open=False):  
        
        gr.Markdown("""
                    **Note:** Adjust these settings to fine-tune the resource (**memory** and **infer time**) and performance trade-offs of ShowUI. \\
                    Quantization model requires additional download. Please refer to [Computer Use OOTB - #ShowUI Advanced Settings guide](https://github.com/showlab/computer_use_ootb?tab=readme-ov-file#showui-advanced-settings) for preparation for this feature.
                    """)

        # New configuration for ShowUI
        with gr.Row():
            with gr.Column():
                showui_config = gr.Dropdown(
                    label="ShowUI Preset Configuration",
                    choices=["Default (Maximum)", "Medium", "Minimal", "Custom"],
                    value="Default (Maximum)",
                    interactive=True,
                )
            with gr.Column():
                max_pixels = gr.Slider(
                    label="Max Visual Tokens",
                    minimum=720,
                    maximum=1344,
                    step=16,
                    value=1344,
                    interactive=False,
                )
            with gr.Column():
                awq_4bit = gr.Checkbox(
                    label="Enable AWQ-4bit Model",
                    value=False,
                    interactive=False
                )
            
    # Define the merged dictionary with task mappings
    merged_dict = json.load(open(get_resource_path("assets/examples/ootb_examples.json"), "r"))

    def update_only_n_images(only_n_images_value, state):
        state["only_n_most_recent_images"] = only_n_images_value
    
    # Callback to update the second dropdown based on the first selection
    def update_second_menu(selected_category):
        return gr.update(choices=list(merged_dict.get(selected_category, {}).keys()))

    # Callback to update the third dropdown based on the second selection
    def update_third_menu(selected_category, selected_option):
        return gr.update(choices=list(merged_dict.get(selected_category, {}).get(selected_option, {}).keys()))

    # Callback to update the textbox based on the third selection
    def update_textbox(selected_category, selected_option, selected_task):
        task_data = merged_dict.get(selected_category, {}).get(selected_option, {}).get(selected_task, {})
        prompt = task_data.get("prompt", "")
        preview_image = task_data.get("initial_state", "")
        task_hint = "Task Hint: " + task_data.get("hint", "")
        return prompt, preview_image, task_hint
    
    # Function to update the global variable when the dropdown changes
    def update_selected_screen(selected_screen_name, state):
        global SCREEN_NAMES
        global SELECTED_SCREEN_INDEX
        SELECTED_SCREEN_INDEX = SCREEN_NAMES.index(selected_screen_name)
        logger.info(f"Selected screen updated to: {SELECTED_SCREEN_INDEX}")
        state['selected_screen'] = SELECTED_SCREEN_INDEX


    def update_planner_model(model_selection, state):
        state["model"] = model_selection
        # Update planner_model
        state["planner_model"] = model_selection
        logger.info(f"Model updated to: {state['planner_model']}")
        
        if model_selection == "qwen2-vl-max":
            provider_choices = ["qwen"]
            provider_value = "qwen"
            provider_interactive = False
            api_key_interactive = True
            api_key_placeholder = "qwen API key"
            actor_model_choices = ["ShowUI", "UI-TARS"]
            actor_model_value = "ShowUI"
            actor_model_interactive = True
            api_key_type = "password"  # Display API key in password form
        
        elif model_selection == "qwen2-vl-2b (local)" or model_selection == "qwen2-vl-7b (local)":
            # Set provider to "openai", make it unchangeable
            provider_choices = ["local"]
            provider_value = "local"
            provider_interactive = False
            api_key_interactive = False
            api_key_placeholder = "not required"
            actor_model_choices = ["ShowUI", "UI-TARS"]
            actor_model_value = "ShowUI"
            actor_model_interactive = True
            api_key_type = "password"  # Maintain consistency

        elif "ssh" in model_selection:
            provider_choices = ["ssh"]
            provider_value = "ssh"
            provider_interactive = False
            api_key_interactive = True
            api_key_placeholder = "ssh host and port (e.g. localhost:8000)"
            actor_model_choices = ["ShowUI", "UI-TARS"]
            actor_model_value = "ShowUI"
            actor_model_interactive = True
            api_key_type = "text"  # Display SSH connection info in plain text
            # If SSH connection info already exists, keep it
            if "planner_api_key" in state and state["planner_api_key"]:
                state["api_key"] = state["planner_api_key"]
            else:
                state["api_key"] = ""

        elif model_selection == "gpt-4o" or model_selection == "gpt-4o-mini":
            # Set provider to "openai", make it unchangeable
            provider_choices = ["openai"]
            provider_value = "openai"
            provider_interactive = False
            api_key_interactive = True
            api_key_type = "password"  # Display API key in password form

            api_key_placeholder = "openai API key"
            actor_model_choices = ["ShowUI", "UI-TARS"]
            actor_model_value = "ShowUI"
            actor_model_interactive = True

        elif model_selection == "claude-3-5-sonnet-20241022":
            # Provider can be any of the current choices except 'openai'
            provider_choices = [option.value for option in APIProvider if option.value != "openai"]
            provider_value = "anthropic"  # Set default to 'anthropic'
            provider_interactive = True
            api_key_interactive = True
            api_key_placeholder = "claude API key"
            actor_model_choices = ["claude-3-5-sonnet-20241022"]
            actor_model_value = "claude-3-5-sonnet-20241022"
            actor_model_interactive = False
            api_key_type = "password"  # Display API key in password form

        else:
            raise ValueError(f"Model {model_selection} not supported")

        # Update the provider in state
        state["planner_api_provider"] = provider_value
        
        # Update api_key in state based on the provider
        if provider_value == "openai":
            state["api_key"] = state.get("openai_api_key", "")
        elif provider_value == "anthropic":
            state["api_key"] = state.get("anthropic_api_key", "")
        elif provider_value == "qwen":
            state["api_key"] = state.get("qwen_api_key", "")
        elif provider_value == "local":
            state["api_key"] = ""
        # SSH的情况已经在上面处理过了，这里不需要重复处理

        provider_update = gr.update(
            choices=provider_choices,
            value=provider_value,
            interactive=provider_interactive
        )

        # Update the API Key textbox
        api_key_update = gr.update(
            placeholder=api_key_placeholder,
            value=state["api_key"],
            interactive=api_key_interactive,
            type=api_key_type  # 添加 type 参数的更新
        )

        actor_model_update = gr.update(
            choices=actor_model_choices,
            value=actor_model_value,
            interactive=actor_model_interactive
        )

        logger.info(f"Updated state: model={state['planner_model']}, provider={state['planner_api_provider']}, api_key={mask(state.get('api_key'))}")
        return provider_update, api_key_update, actor_model_update
    
    def update_actor_model(actor_model_selection, state):
        state["actor_model"] = actor_model_selection
        logger.info(f"Actor model updated to: {state['actor_model']}")

    def update_api_key_placeholder(provider_value, model_selection):
        if model_selection == "claude-3-5-sonnet-20241022":

            if provider_value == "anthropic":
                return gr.update(placeholder="anthropic API key")
            elif provider_value == "bedrock":
                return gr.update(placeholder="bedrock API key")
            elif provider_value == "vertex":
                return gr.update(placeholder="vertex API key")
            else:
                return gr.update(placeholder="")
        elif model_selection == "gpt-4o + ShowUI":
            return gr.update(placeholder="openai API key")
        else:
            return gr.update(placeholder="")

    def update_system_prompt_suffix(system_prompt_suffix, state):
        state["custom_system_prompt"] = system_prompt_suffix
        
    # When showui_config changes, we set the max_pixels and awq_4bit accordingly.
    def handle_showui_config_change(showui_config_val, state):
        if showui_config_val == "Default (Maximum)":
            state["max_pixels"] = 1344
            state["awq_4bit"] = False
            return (
                gr.update(value=1344, interactive=False), 
                gr.update(value=False, interactive=False)
            )
        elif showui_config_val == "Medium":
            state["max_pixels"] = 1024
            state["awq_4bit"] = False
            return (
                gr.update(value=1024, interactive=False), 
                gr.update(value=False, interactive=False)
            )
        elif showui_config_val == "Minimal":
            state["max_pixels"] = 1024
            state["awq_4bit"] = True
            return (
                gr.update(value=1024, interactive=False), 
                gr.update(value=True, interactive=False)
            )
        elif showui_config_val == "Custom":
            # Do not overwrite the current user values, just make them interactive
            return (
                gr.update(interactive=True), 
                gr.update(interactive=True)
            )

    def update_api_key(api_key_value, state):
        """Handle API key updates"""
        state["planner_api_key"] = api_key_value
        if state["planner_provider"] == "ssh":
            state["api_key"] = api_key_value
        logger.info(f"API key updated: provider={state['planner_provider']}, api_key={mask(state.get('api_key'))}")
        
    def update_gemini_api_key(api_key_value, state):
        """Handle Gemini API key updates"""
        state["gemini_api_key"] = api_key_value
        logger.info(f"Gemini API key updated: gemini_api_key={mask(state['gemini_api_key'])}")
        

    with gr.Accordion("Quick Start Prompt", open=False):  # open=False 表示默认收
        # Initialize Gradio interface with the dropdowns
        with gr.Row():
            # Set initial values
            initial_category = "Game Play"
            initial_second_options = list(merged_dict[initial_category].keys())
            initial_third_options = list(merged_dict[initial_category][initial_second_options[0]].keys())
            initial_text_value = merged_dict[initial_category][initial_second_options[0]][initial_third_options[0]]

            with gr.Column(scale=2):
                # First dropdown for Task Category
                first_menu = gr.Dropdown(
                    choices=list(merged_dict.keys()), label="Task Category", interactive=True, value=initial_category
                )

                # Second dropdown for Software
                second_menu = gr.Dropdown(
                    choices=initial_second_options, label="Software", interactive=True, value=initial_second_options[0]
                )

                # Third dropdown for Task
                third_menu = gr.Dropdown(
                    choices=initial_third_options, label="Task", interactive=True, value=initial_third_options[0]
                    # choices=["Please select a task"]+initial_third_options, label="Task", interactive=True, value="Please select a task"
                )

            with gr.Column(scale=1):
                initial_image_value = "./assets/examples/init_states/honkai_star_rail_showui.png"  # default image path
                image_preview = gr.Image(value=initial_image_value, label="Reference Initial State", height=260-(318.75-280))
                hintbox = gr.Markdown("Task Hint: Selected options will appear here.")

        # Textbox for displaying the mapped value
        # textbox = gr.Textbox(value=initial_text_value, label="Action")

    # api_key.change(fn=lambda key: save_to_storage(API_KEY_FILE, key), inputs=api_key)

    with gr.Row():
        # submit_button = gr.Button("Submit")  # Add submit button
        with gr.Column(scale=8):
            chat_input = gr.Textbox(show_label=False, placeholder="Type a training message to send to Computer Use OOTB...", container=False)
        with gr.Column(scale=1, min_width=50):
            submit_button = gr.Button(value="Send", variant="primary")
    
    with gr.Row():
        # submit_button = gr.Button("Submit")  # Add submit button
        with gr.Column(scale=8):
            chat_execute_input = gr.TextArea(show_label=False, placeholder="Type a execution message to send to Computer Use OOTB...", container=False, lines=7)
            # chat_execute_input = gr.JSON(container=False, value={"k": "v"})
            
        with gr.Column(scale=1, min_width=50):
            with gr.Row(scale=1):
                submit_execute_button = gr.Button(value="Exucute", variant="primary")
            with gr.Row(scale=1):
                submit_execute_button_v2 = gr.Button(value="Exucute V2", variant="primary")
    
    with gr.Row():
        with gr.Column(scale=8):
            chat_markov_execute_input = gr.TextArea(show_label=False, placeholder="Type a markov execution message to send to Computer Use OOTB...", container=False, lines=7)
        with gr.Column(scale=1, min_width=50):
            with gr.Row(scale=1):
                markov_execute_button = gr.Button(value="Exucute Markov", variant="primary")

    chatbot = gr.Chatbot(label="Chatbot History", type="tuples", autoscroll=True, height=580)
    
    with gr.Row():
        # submit_button = gr.Button("Submit")  # Add submit button
        with gr.Column(scale=8):
            chat_action_output = gr.TextArea(show_label=False, placeholder="Action Output", container=False, lines=7)
            # chat_action_output = gr.JSON(container=False)
        with gr.Column(scale=8):
            chat_tool_output = gr.TextArea(show_label=False, placeholder="Tool Output", container=False, lines=7)

    with gr.Row():
        # submit_button = gr.Button("Submit")  # Add submit button
        with gr.Column(scale=8):
            screenshot_image = gr.Image(type="pil", label="Your Screenshot")
        with gr.Column(scale=8):
            screenshot_image_base64 = gr.TextArea(show_label=False, placeholder="base64 screenshot", container=False, lines=7)
        with gr.Column(scale=1):
            gr.Markdown("# Screenshot App")
            screenshot_button = gr.Button("Take Screenshot")
            
            
    # Bind the button's click event to the capture_screenshot function
    screenshot_button.click(fn=capture_screenshot_dhash, outputs=[screenshot_image, screenshot_image_base64])
    
    planner_model.change(fn=update_planner_model, inputs=[planner_model, state], outputs=[planner_api_provider, planner_api_key, actor_model])
    planner_api_provider.change(fn=update_api_key_placeholder, inputs=[planner_api_provider, planner_model], outputs=[planner_api_key])
    actor_model.change(fn=update_actor_model, inputs=[actor_model, state], outputs=None)

    screen_selector.change(fn=update_selected_screen, inputs=[screen_selector, state], outputs=None)
    only_n_images.change(fn=update_only_n_images, inputs=[only_n_images, state], outputs=None)
    
    # When showui_config changes, we update max_pixels and awq_4bit automatically.
    showui_config.change(fn=handle_showui_config_change, 
                         inputs=[showui_config, state], 
                         outputs=[max_pixels, awq_4bit])
    
    # Link callbacks to update dropdowns based on selections
    first_menu.change(fn=update_second_menu, inputs=first_menu, outputs=second_menu)
    second_menu.change(fn=update_third_menu, inputs=[first_menu, second_menu], outputs=third_menu)
    third_menu.change(fn=update_textbox, inputs=[first_menu, second_menu, third_menu], outputs=[chat_input, image_preview, hintbox])

    # chat_input.submit(process_input, [chat_input, state], chatbot)
    submit_button.click(process_input, [chat_input, state], [chatbot, chat_action_output])
    submit_execute_button.click(process_execute_input, [chat_execute_input, state], chatbot)
    submit_execute_button_v2.click(process_execute_input_v2, [chat_execute_input, state], [chatbot, chat_tool_output])
    markov_execute_button.click(process_markov_execute_input, [chat_markov_execute_input, state], [chatbot, chat_tool_output])

    planner_api_key.change(
        fn=update_api_key,
        inputs=[planner_api_key, state],
        outputs=None
    )
    
    gemini_api_key.change(
        fn=update_gemini_api_key,
        inputs=[gemini_api_key, state],
        outputs=None
    )
    
    def clear_chat(state):
        # Reset message-related state
        state["messages"] = []
        state["responses"] = {}
        state["tools"] = {}
        state['chatbot_messages'] = []
        return state['chatbot_messages']
    
    chatbot.clear(clear_chat, [state], [chatbot])
    
    

# demo.launch(
#             share=True,
#             # share=False,
#             # share_server_address="rpavialink.com",
#             share_server_address="rpavialink.com:7000",
#             share_server_protocol="https",
#             # share_server_tls_certificate="/etc/frp/cert.pem",
#             # share_server_tls_certificate="cert.pem",
#             # ssl_verify=False,
#             allowed_paths=["./"],
#             server_port=7888)  # TODO: allowed_paths



# ---------------------------------------------------------------- Manuel RPA API v1 (see computer_use_demo/rpa_api.py)
from computer_use_demo import rpa_api as _rpa_api
from computer_use_demo.loop import grab_screen as _grab_screen


def _run_step_v1(task: dict, keys: dict):
    """Execute one Manuel step exactly like /process_execute_input_v2, with a fresh per-step state."""
    st = {}
    setup_state(st)
    if keys.get("anthropic"):
        st["planner_api_key"] = st["anthropic_api_key"] = keys["anthropic"]
    if keys.get("gemini"):
        st["gemini_api_key"] = keys["gemini"]
    st["only_n_most_recent_images"] = int(keys.get("only_n_images", 1))
    chat, tooluses = [], []
    for chat, tooluses in process_execute_input_v2(json.dumps(task), st):
        pass
    return [list(m) for m in chat], str(tooluses)


def _dhash_v1():
    return str(compute_hash(_grab_screen()))


RPA_CONTROLLER = _rpa_api.RpaController(run_step_fn=_run_step_v1, dhash_fn=_dhash_v1)
RPA_APP_KWARGS = _rpa_api.build(RPA_CONTROLLER, screenshot_fn=_grab_screen)
_rpa_api.start_tmp_sweeper()

# Check if we should skip auto-launch (for app_packaged.py to customize launch settings)
_SKIP_LAUNCH = os.getenv("GRADIO_SKIP_LAUNCH", "").lower() in ("1", "true", "yes")

# For uvicorn: export the demo directly (Gradio Blocks is an ASGI app)
# Usage: uvicorn app:demo --host 127.0.0.1 --port 7888
# Note: uvicorn will handle the server, so we don't call demo.launch() when imported

if __name__ == "__main__" and not _SKIP_LAUNCH:
    # Running directly with `python app.py` - launch and block
    demo.launch(
        share=True,
        share_server_address="rpavialink.com:7000",
        share_server_protocol="https",
        app_kwargs=RPA_APP_KWARGS,      # /rpa/v1 routes + optional SHOWUI_API_TOKEN check
        server_port=7888)  # This blocks by default  (allowed_paths=['./'] removed: it served the whole app folder)

# queue = demo.queue()
# _, _, tunnel_adress = queue.launch(
#             # share=True,
#             share=False,
#             prevent_thread_lock=True,
#             allowed_paths=["./"],
#             server_port=7888)  # TODO: allowed_paths
# print(tunnel_adress)
# queue.block_thread()
# block forever so Python doesn’t exit
# import time
# while True:
#     time.sleep(60)


