"""
Agentic sampling loop that calls the Anthropic API and local implementation of computer use tools.
"""
import time
import json
from collections.abc import Callable
from enum import StrEnum

from anthropic import APIResponse
from anthropic.types.beta import BetaContentBlock, BetaMessage, BetaMessageParam, BetaToolUseBlock
from computer_use_demo.tools import (
    ToolResult, 
    FixActionTool,
    MarkovTool, MarkovState, MarkovRPA,
    
)


# import torch

from computer_use_demo.gui_agent.planner.anthropic_agent import AnthropicActor
from computer_use_demo.executor.anthropic_executor import AnthropicExecutor
# VLM planners moved to lazy imports (inside if blocks) to avoid torch/transformers dependency
# from computer_use_demo.gui_agent.planner.api_vlm_planner import APIVLMPlanner
# from computer_use_demo.gui_agent.planner.local_vlm_planner import LocalVLMPlanner
# from computer_use_demo.gui_agent.actor.showui_agent import ShowUIActor
from computer_use_demo.executor.showui_executor import ShowUIExecutor
# UITARS_Actor moved to lazy import (inside if block) to avoid openai dependency
# from computer_use_demo.gui_agent.actor.uitars_agent import UITARS_Actor
from computer_use_demo.tools.colorful_text import colorful_text_showui, colorful_text_vlm
from computer_use_demo.tools.screen_capture import get_screenshot
from computer_use_demo.gui_agent.llm_utils.oai import encode_image

from computer_use_demo.tools.logger import logger


from io import BytesIO
import base64
from PIL import Image
from computer_use_demo.tools import ToolResult, FixActionTool, ComputerTool, AnthropicExtractor, GeminiExtractor
from computer_use_demo.tools.fix_action import compute_hash
import asyncio


class APIProvider(StrEnum):
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    VERTEX = "vertex"
    OPENAI = "openai"
    QWEN = "qwen"
    SSH = "ssh"


PROVIDER_TO_DEFAULT_MODEL_NAME: dict[APIProvider, str] = {
    APIProvider.ANTHROPIC: "claude-3-5-sonnet-20241022",
    APIProvider.BEDROCK: "anthropic.claude-3-5-sonnet-20241022-v2:0",
    APIProvider.VERTEX: "claude-3-5-sonnet-v2@20241022",
    APIProvider.OPENAI: "gpt-4o",
    APIProvider.QWEN: "qwen2vl",
    APIProvider.SSH: "qwen2-vl-2b",
}


def sampling_loop_sync(
    *,
    planner_model: str,
    planner_provider: APIProvider | None,
    actor_model: str,
    actor_provider: APIProvider | None,
    system_prompt_suffix: str,
    messages: list[BetaMessageParam],
    output_callback: Callable[[BetaContentBlock], None],
    tool_output_callback: Callable[[ToolResult, str], None],
    api_response_callback: Callable[[APIResponse[BetaMessage]], None],
    api_key: str,
    only_n_most_recent_images: int | None = None,
    max_tokens: int = 4096,
    selected_screen: int = 0,
    showui_max_pixels: int = 1344,
    showui_awq_4bit: bool = False,
    ui_tars_url: str = "",
    max_loop_count: int = 10,
    additional_tool_collections: list[FixActionTool] = [],
):
    """
    Synchronous agentic sampling loop for the assistant/tool interaction of computer use.
    """

    # ---------------------------
    # Initialize Planner
    # ---------------------------
    if planner_model == "claude-3-5-sonnet-20241022":
        # Register Actor and Executor
        actor = AnthropicActor(
            model=planner_model, 
            provider=actor_provider, 
            system_prompt_suffix=system_prompt_suffix, 
            api_key=api_key, 
            api_response_callback=api_response_callback,
            max_tokens=max_tokens,
            only_n_most_recent_images=only_n_most_recent_images,
            selected_screen=selected_screen,
            additional_tool_collections=additional_tool_collections,
        )

        executor = AnthropicExecutor(
            output_callback=output_callback,
            tool_output_callback=tool_output_callback,
            selected_screen=selected_screen,
            additional_tool_collections=additional_tool_collections,
        )

        loop_mode = "unified"

    elif planner_model in ["gpt-4o", "gpt-4o-mini", "qwen2-vl-max"]:
        # Lazy imports to avoid torch/transformers dependency for API-only users
        import torch
        from computer_use_demo.gui_agent.planner.api_vlm_planner import APIVLMPlanner

        if torch.cuda.is_available(): device = torch.device("cuda")
        elif torch.backends.mps.is_available(): device = torch.device("mps")
        else: device = torch.device("cpu") # support: 'cpu', 'mps', 'cuda'
        logger.info(f"Model inited on device: {device}.")

        planner = APIVLMPlanner(
            model=planner_model,
            provider=planner_provider,
            system_prompt_suffix=system_prompt_suffix,
            api_key=api_key,
            api_response_callback=api_response_callback,
            selected_screen=selected_screen,
            output_callback=output_callback,
            device=device
        )
        loop_mode = "planner + actor"

    elif planner_model == "qwen2-vl-7b-instruct":
        # Lazy imports to avoid torch/transformers dependency for API-only users
        import torch
        from computer_use_demo.gui_agent.planner.local_vlm_planner import LocalVLMPlanner

        if torch.cuda.is_available(): device = torch.device("cuda")
        elif torch.backends.mps.is_available(): device = torch.device("mps")
        else: device = torch.device("cpu")
        logger.info(f"Model inited on device: {device}.")

        planner = LocalVLMPlanner(
            model=planner_model,
            provider=planner_provider,
            system_prompt_suffix=system_prompt_suffix,
            api_key=api_key,
            api_response_callback=api_response_callback,
            selected_screen=selected_screen,
            output_callback=output_callback,
            device=device
        )
        loop_mode = "planner + actor"
    elif "ssh" in planner_model:
        # Lazy imports to avoid torch/transformers dependency for API-only users
        import torch
        from computer_use_demo.gui_agent.planner.api_vlm_planner import APIVLMPlanner

        if torch.cuda.is_available(): device = torch.device("cuda")
        elif torch.backends.mps.is_available(): device = torch.device("mps")
        else: device = torch.device("cpu") # support: 'cpu', 'mps', 'cuda'
        logger.info(f"Model inited on device: {device}.")
        planner = APIVLMPlanner(
            model=planner_model,
            provider=planner_provider,
            system_prompt_suffix=system_prompt_suffix,
            api_key=api_key,
            api_response_callback=api_response_callback,
            selected_screen=selected_screen,
            output_callback=output_callback,
            device=device
        )
        loop_mode = "planner + actor"
    else:
        logger.error(f"Planner Model {planner_model} not supported")
        raise ValueError(f"Planner Model {planner_model} not supported")
        

    # ---------------------------
    # Initialize Actor
    # ---------------------------
    if actor_model == "ShowUI":
        # Lazy import to avoid torch/transformers dependency for API-only users
        from computer_use_demo.gui_agent.actor.showui_agent import ShowUIActor

        if showui_awq_4bit:
            showui_model_path = "./showui-2b-awq-4bit/"
        else:
            showui_model_path = "./showui-2b/"

        actor = ShowUIActor(
            model_path=showui_model_path,  
            device=device,  
            split='desktop',  # 'desktop' or 'phone'
            selected_screen=selected_screen,
            output_callback=output_callback,
            max_pixels=showui_max_pixels,
            awq_4bit=showui_awq_4bit
        )

        executor = ShowUIExecutor(
            output_callback=output_callback,
            tool_output_callback=tool_output_callback,
            selected_screen=selected_screen
        )
    elif actor_model == "UI-TARS":
        # Lazy import to avoid openai dependency for non-UITARS users
        from computer_use_demo.gui_agent.actor.uitars_agent import UITARS_Actor

        actor = UITARS_Actor(
            ui_tars_url=ui_tars_url,
            output_callback=output_callback,
            selected_screen=selected_screen
        )
        
    elif actor_model == "claude-3-5-sonnet-20241022":
        ...

    else:
        raise ValueError(f"Actor Model {actor_model} not supported")


    tool_result_content = None
    showui_loop_count = 0
    
    logger.info(f"Start the message loop. User messages: {messages}")

    if loop_mode == "unified":
        # ------------------------------
        # Unified loop: repeatedly call actor -> executor -> check tool_result -> maybe end
        # ------------------------------
        while True:
            # Call the actor with current messages
            response = actor(messages=messages)

            # Let the executor process that response, yielding any intermediate messages
            for message, tool_result_content in executor(response, messages):
                yield message

            # If executor didn't produce further content, we're done
            if not tool_result_content:
                return messages

            # If there is more tool content, treat that as user input
            messages.append({
                "content": tool_result_content,
                "role": "user"
            })
            
            showui_loop_count += 1
            if max_loop_count <= showui_loop_count:
                return messages

    elif loop_mode == "planner + actor":
        # ------------------------------------------------------
        # Planner + actor loop: 
        # 1) planner => get next_action
        # 2) If no next_action -> end 
        # 3) Otherwise actor => executor
        # 4) repeat
        # ------------------------------------------------------
        while True:
            # Step 1: Planner (VLM) response
            vlm_response = planner(messages=messages)

            # Step 2: Extract the "Next Action" from the planner output
            next_action = json.loads(vlm_response).get("Next Action")

            # Yield the next_action string, in case the UI or logs want to show it
            yield next_action

            # Step 3: Check if there are no further actions
            if not next_action or next_action in ("None", ""):
                final_sc, final_sc_path = get_screenshot(selected_screen=selected_screen)
                final_image_b64 = encode_image(str(final_sc_path))

                output_callback(
                    (
                        f"No more actions from {colorful_text_vlm}. End of task. Final State:\n"
                        f'<img src="data:image/png;base64,{final_image_b64}">'
                    ),
                    sender="bot"
                )
                yield None
                break

            # Step 4: Output an action message
            output_callback(
                f"{colorful_text_vlm} sending action to {colorful_text_showui}:\n{next_action}",
                sender="bot"
            )

            # Step 5: Actor response
            actor_response = actor(messages=next_action)
            yield actor_response

            # Step 6: Execute the actor response
            for message, tool_result_content in executor(actor_response, messages):
                time.sleep(0.5)  # optional small delay
                yield message

            # Step 7: Update conversation with embedding history of plan and actions
            messages.append({
                "role": "user",
                "content": [
                    "History plan:" + str(json.loads(vlm_response)),
                    "History actions:" + str(actor_response["content"])
                ]
            })

            logger.info(
                f"End of loop {showui_loop_count + 1}. "
                # f"Messages: {str(messages)[:100000]}. "
                f"Messages: {str(messages)[:100]}. "
                f"Total cost: $USD{planner.total_cost:.5f}"
            )


            # Increment loop counter
            showui_loop_count += 1


def actions_loop_sync(
    *,
    messages: list[BetaMessageParam],
    actions: list[BetaToolUseBlock],
    output_callback: Callable[[BetaContentBlock], None],
    tool_output_callback: Callable[[ToolResult, str], None],
    selected_screen: int = 0,
):
    """
    Synchronous agentic sampling loop for the assistant/tool interaction of computer use.
    """
    
    executor = AnthropicExecutor(
        output_callback=output_callback,
        tool_output_callback=tool_output_callback,
        selected_screen=selected_screen
    )
    
    while True:
        # Let the executor process that response, yielding any intermediate messages
        for message, tool_result_content in executor(actions, messages):
            yield message

        # If executor didn't produce further content, we're done
        if not tool_result_content:
            return messages

        # If there is more tool content, treat that as user input
        messages.append({
            "content": tool_result_content,
            "role": "user"
        })


def capture_screenshot_dhash():
    # Capture the screenshot. This returns a PIL Image.
    def base64_to_pil(base64_string: str) -> Image.Image:
        # Sometimes the base64 string may include metadata like "data:image/png;base64,"
        # We remove this header if it's present.
        if base64_string.startswith("data:"):
            base64_string = base64_string.split(",")[1]
        
        # Decode the base64 string into bytes
        image_data = base64.b64decode(base64_string)
        
        # Create a BytesIO stream from the bytes data
        image_bytes = BytesIO(image_data)
        
        # Open the image with PIL
        image = Image.open(image_bytes)
        return image
    pil_image = grab_screen()
    return pil_image, compute_hash(pil_image)


def grab_screen():
    """Current screen as a PIL image, same geometry as the agent sees; nothing written to disk."""
    computer = ComputerTool(selected_screen=0)
    computer.to_params()
    asyncio.run(computer.screenshot(settle_s=0))
    return computer.last_image


def markov_actions_loop(
    # *,
    markov_message: dict,
    # actions: list[BetaToolUseBlock],
    output_callback: Callable[[BetaContentBlock], None],
    # tool_output_callback: Callable[[ToolResult, str], None],
    actor_provider: APIProvider | None,
    system_prompt_suffix: str,
    api_key: str,
    gemini_api_key: str,
    api_response_callback: Callable[[APIResponse[BetaMessage]], None],
    max_tokens: int = 4096,
    # selected_screen: int = 0,
    max_iterations: int=100,
    timeout_seconds=None,
):
    
    # extractor = AnthropicExtractor(
    #     provider=actor_provider, 
    #     system_prompt_suffix=system_prompt_suffix, 
    #     api_key=api_key, 
    #     api_response_callback=api_response_callback,
    #     max_tokens=max_tokens,
    # )
    
    gemini_extractor = GeminiExtractor(
        google_api_key=gemini_api_key,
        system_prompt_suffix=system_prompt_suffix,
        api_response_callback=api_response_callback,
        max_tokens=max_tokens, 
    )
    
    # print(f'markov_message: {markov_message}')
    message = f'markov_message: {markov_message}'[:100]
    output_callback(message, sender="bot")
    yield message
    
    
    states = markov_message.pop('states')
    initial_state_name = markov_message.pop('initial_state_name')
    global_input = markov_message.pop('global_input', None)
    
    markov_states = []
    # Create MarkovState objects from the states
    for state in states:
        state_name = state.pop('name')
        tools = state.pop('tools', [])
        is_terminal = state.pop('is_terminal', False)
        markov_tools = []
        for tool in tools:
            tool_name = tool.pop('name')
            tool_description = tool.pop('description', None)
            embedded_images = tool.pop('embedded_images', None)
            input_type = tool.pop('input_type', "screenshot")
            input_schema = tool.pop('input_schema', {})
            actions = tool.pop('actions', None)
            target_state = tool.pop('target_state', None)
            tooluse_log = tool.pop('tooluse_log', False)
            markov_tool = MarkovTool(
                name=tool_name,
                description=tool_description,
                embedded_images=embedded_images,
                input_type=input_type,
                input_schema=input_schema,
                actions=actions,
                target_state=target_state,
                # extractor=extractor,
                extractor=gemini_extractor,
                output_callback=output_callback,
                tooluse_log=tooluse_log,
            )
            print(f'markov_tool: {markov_tool}')
            markov_tools.append(markov_tool)
        markov_state = MarkovState(
            name=state_name, 
            tools=markov_tools, 
            is_terminal=is_terminal,
            output_callback=output_callback
        )
        print(f'markov_state: {markov_state}')
        markov_states.append(markov_state)
    
    markov_rpa = MarkovRPA(
        initial_state_name=initial_state_name, 
        states=markov_states,
        output_callback=output_callback,
        global_input=global_input,
    )
    print(f'markov_rpa: {markov_rpa}')
    
    for loop_msp in markov_rpa.run(max_iterations=max_iterations, timeout_seconds=timeout_seconds):
        yield loop_msp
    
    
    