"""
Agentic sampling loop that calls the Anthropic API and local implementation of anthropic-defined computer use tools.
"""
import asyncio
import os
import re
import platform
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from typing import Any, cast

from anthropic import Anthropic, AnthropicBedrock, AnthropicVertex, APIResponse
from anthropic.types import (
    ToolResultBlockParam,
)
from anthropic.types.beta import (
    BetaContentBlock,
    BetaContentBlockParam,
    BetaImageBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolResultBlockParam,
)
from anthropic.types import TextBlock
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock

from computer_use_demo.tools import BashTool, ComputerTool, EditTool, ToolCollection, ToolResult, FixActionTool

from PIL import Image
from io import BytesIO
import gradio as gr
from typing import Dict


BETA_FLAG = "computer-use-2024-10-22"

DEFAULT_PLANNER_MODEL = "claude-sonnet-5-5"
COMPUTER_TOOLSET = "computer_toolset_20260801"
COMPUTER_BETA = {"computer_20251124": "computer-use-2025-11-24", "computer_20250124": "computer-use-2025-01-24"}


def computer_tool_version(model: str) -> str:
    """Which computer-use tool a model takes. Claude 5.x (and Fable/Mythos) accept only the toolset;
    Sonnet 4.6 / Opus 4.5-4.8 only computer_20251124; older models computer_20250124."""
    forced = os.getenv("SHOWUI_COMPUTER_TOOL")
    if forced:
        return forced
    m = model.lower()
    if "fable" in m or "mythos" in m:
        return COMPUTER_TOOLSET
    fam = re.search(r"claude-(opus|sonnet|haiku)-(\d+)(?:-(\d+))?", m)
    if fam:
        major, minor = int(fam.group(2)), int(fam.group(3) or 0)
        if major >= 5:
            return COMPUTER_TOOLSET
        if major == 4 and minor < 100 and ((fam.group(1) == "opus" and minor >= 5) or (fam.group(1) == "sonnet" and minor >= 6)):
            return "computer_20251124"
    return "computer_20250124"


class APIProvider(StrEnum):
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    VERTEX = "vertex"


PROVIDER_TO_DEFAULT_MODEL_NAME: dict[APIProvider, str] = {
    APIProvider.ANTHROPIC: "claude-3-5-sonnet-20241022",
    APIProvider.BEDROCK: "anthropic.claude-3-5-sonnet-20241022-v2:0",
    APIProvider.VERTEX: "claude-3-5-sonnet-v2@20241022",
}


# Check OS
SYSTEM_PROMPT = f"""<SYSTEM_CAPABILITY>
* You are utilizing a Windows system with internet access.
* The current date is {datetime.today().strftime('%A, %B %d, %Y')}.
</SYSTEM_CAPABILITY>
"""


class AnthropicActor:
    def __init__(
        self, 
        model: str, 
        provider: APIProvider, 
        system_prompt_suffix: str, 
        api_key: str,
        api_response_callback: Callable[[APIResponse[BetaMessage]], None],
        max_tokens: int = 4096,
        only_n_most_recent_images: int | None = None,
        selected_screen: int = 0,
        print_usage: bool = True,
        additional_tool_collections: list[FixActionTool] = [],
    ):
        self.model = model
        # claude-sonnet-4-5-20250929 retires 2026-11-30; overridable without a rebuild
        self.model = os.getenv("SHOWUI_PLANNER_MODEL", DEFAULT_PLANNER_MODEL)
        self.tool_version = computer_tool_version(self.model)
        
        self.provider = provider
        self.system_prompt_suffix = system_prompt_suffix
        self.api_key = api_key
        self.api_response_callback = api_response_callback
        self.max_tokens = max_tokens
        self.only_n_most_recent_images = only_n_most_recent_images
        self.selected_screen = selected_screen
        
        computer = ComputerTool(selected_screen=selected_screen)
        computer.api_type = self.tool_version
        self.tool_collection = ToolCollection(
            computer,
            BashTool(),
            EditTool(),
            # *additional_tool_collections,
        )
        if additional_tool_collections:
            self.tool_collection = ToolCollection(
                *additional_tool_collections,
            )
            

        self.system = (
            f"{SYSTEM_PROMPT}{' ' + system_prompt_suffix if system_prompt_suffix else ''}"
        )
        
        self.total_token_usage = 0
        self.total_cost = 0
        self.print_usage = print_usage

        # Instantiate the appropriate API client based on the provider
        if provider == APIProvider.ANTHROPIC:
            self.client = Anthropic(api_key=api_key)
        elif provider == APIProvider.VERTEX:
            self.client = AnthropicVertex()
        elif provider == APIProvider.BEDROCK:
            self.client = AnthropicBedrock()
        else:
            self.client = Anthropic(api_key=api_key)

    def __call__(
        self, 
        *,
        messages: list[BetaMessageParam]
    ):
        """
        Generate a response given history messages.
        """
        if self.only_n_most_recent_images:
            _maybe_filter_to_n_most_recent_images(messages, self.only_n_most_recent_images)

        # Call the API synchronously
        request = dict(
            max_tokens=self.max_tokens,
            messages=messages,
            model=self.model,
            system=self.system,
            tools=self.tool_collection.to_params(),
        )
        if self.tool_version == COMPUTER_TOOLSET:
            # Claude 5.x: no computer-use beta; budget_tokens is rejected, adaptive thinking is the mode.
            request["max_tokens"] = max(self.max_tokens, 16000)
            thinking = {"type": "adaptive"}
            if self.only_n_most_recent_images:
                # Old screenshots are pruned from earlier messages, which invalidates the thinking after them:
                # let the API drop those blocks instead of failing the request.
                thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
                request["betas"] = ["thinking-binding-controls-2026-08-01"]
            request["thinking"] = thinking
            request["extra_headers"] = {"anthropic-version": os.getenv("SHOWUI_ANTHROPIC_VERSION", "2026-10-21")}
        else:
            request["betas"] = [COMPUTER_BETA.get(self.tool_version, "computer-use-2025-01-24")]
            request["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        raw_response = self.client.beta.messages.with_raw_response.create(**request)

        self.api_response_callback(cast(APIResponse[BetaMessage], raw_response))

        response = raw_response.parse()
        print(f"AnthropicActor response: {response}")

        self.total_token_usage += response.usage.input_tokens + response.usage.output_tokens
        self.total_cost += (response.usage.input_tokens * 3 / 1000000 + response.usage.output_tokens * 15 / 1000000)
        
        if self.print_usage:
            print(f"Claude total token usage so far: {self.total_token_usage}, total cost so far: $USD{self.total_cost}")
        
        return response


def _maybe_filter_to_n_most_recent_images(
    messages: list[BetaMessageParam],
    images_to_keep: int,
    min_removal_threshold: int = 10,
):
    """
    With the assumption that images are screenshots that are of diminishing value as
    the conversation progresses, remove all but the final `images_to_keep` tool_result
    images in place, with a chunk of min_removal_threshold to reduce the amount we
    break the implicit prompt cache.
    """
    if images_to_keep is None:
        return messages

    tool_result_blocks = cast(
        list[ToolResultBlockParam],
        [
            item
            for message in messages
            for item in (
                message["content"] if isinstance(message["content"], list) else []
            )
            if isinstance(item, dict) and item.get("type") == "tool_result"
        ],
    )

    total_images = sum(
        1
        for tool_result in tool_result_blocks
        for content in tool_result.get("content", [])
        if isinstance(content, dict) and content.get("type") == "image"
    )

    images_to_remove = total_images - images_to_keep
    # for better cache behavior, we want to remove in chunks
    images_to_remove -= images_to_remove % min_removal_threshold

    for tool_result in tool_result_blocks:
        if isinstance(tool_result.get("content"), list):
            new_content = []
            for content in tool_result.get("content", []):
                if isinstance(content, dict) and content.get("type") == "image":
                    if images_to_remove > 0:
                        images_to_remove -= 1
                        continue
                new_content.append(content)
            tool_result["content"] = new_content
            
            

if __name__ == "__main__":
    pass
    # client = Anthropic(api_key="")
    # response = client.beta.messages.with_raw_response.create(
    #     max_tokens=4096,
    #     model="claude-3-5-sonnet-20241022",
    #     system=SYSTEM_PROMPT,
    #     # tools=ToolCollection(
    #     #     ComputerTool(selected_screen=0),
    #     #     BashTool(),
    #     #     EditTool(),
    #     # ).to_params(),
    #     betas=["computer-use-2024-10-22"],
    #     messages=[
    #         {"role": "user", "content": "click on (199, 199)."}
    #     ],
    # )
    
    # print(f"AnthropicActor response: {response.parse().usage.input_tokens+response.parse().usage.output_tokens}")