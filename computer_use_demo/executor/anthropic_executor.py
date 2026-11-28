import asyncio
from typing import Any, Dict, cast
from collections.abc import Callable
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
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock, BetaThinkingBlock
from ..tools import BashTool, ComputerTool, EditTool, ToolCollection, ToolResult, FixActionTool
from ..tools.base import ToolFailure

TOOLSET_HALT_TEXT = "Not executed: an earlier computer action in this turn failed."


def _legacy_view(block):
    """A toolset block (name=member, toolset_name='computer') as the legacy computer tool call:
    chat, tool-use logs and Manuel keep seeing {'computer': {'action': ..., ...}}."""
    return BetaToolUseBlock.model_construct(id=block.id, type='tool_use', name='computer',
                                            input={'action': block.name, **dict(block.input or {})})


class AnthropicExecutor:
    def __init__(
        self, 
        output_callback: Callable[[BetaContentBlockParam], None], 
        tool_output_callback: Callable[[Any, str], None],
        selected_screen: int = 0,
        additional_tool_collections: list[FixActionTool] = [],
    ):
        self.tool_collection = ToolCollection(
            ComputerTool(selected_screen=selected_screen),
            BashTool(),
            EditTool(),
            *additional_tool_collections,
        )
        self.output_callback = output_callback
        self.tool_output_callback = tool_output_callback

    def __call__(self, response: BetaMessage, messages: list[BetaMessageParam]):
        new_message = {
            "role": "assistant",
            "content": cast(list[BetaContentBlockParam], response.content),
        }
        if new_message not in messages:
            messages.append(new_message)
        else:
            print("new_message already in messages, there are duplicates.")
        
        tool_result_content: list[BetaToolResultBlockParam] = []
        toolset_halted = False
        toolset_last = None          # (result, tool_result) of the last computer-toolset block
        for content_block in cast(list[BetaContentBlock], response.content):

            # self.output_callback(content_block, sender="bot")
            # Execute the tool
            if content_block.type == "tool_use":
                toolset_name = getattr(content_block, "toolset_name", None)
                if toolset_name == "computer":
                    # computer_toolset_20260801: one block per action, run in order, halt at the first failure
                    shown = _legacy_view(content_block)
                    if toolset_halted:
                        result = ToolFailure(error=TOOLSET_HALT_TEXT)
                    else:
                        try:
                            result = asyncio.run(self.tool_collection.run(
                                name="computer",
                                tool_input={**dict(shown.input), "_toolset": True},
                            ))
                        except Exception as e:      # every block must be answered
                            result = ToolFailure(error=f"Error: {e}")
                        toolset_halted = bool(result.error)
                else:
                    shown = content_block
                    # Run the asynchronous tool execution in a synchronous context
                    result = asyncio.run(self.tool_collection.run(
                        name=content_block.name,
                        tool_input=cast(dict[str, Any], content_block.input),
                    ))
                self.output_callback(shown, enable_tooluse_logs=result.tooluse_log, sender="bot")

                self.output_callback(result, sender="bot")

                api_result = _make_api_tool_result(result, content_block.id, toolset_name)
                tool_result_content.append(api_result)
                if toolset_name == "computer":
                    toolset_last = (result, api_result)
                self.tool_output_callback(result, content_block.id)
            else:
                self.output_callback(content_block, sender="bot")

            # Craft messages based on the content_block
            # Note: to display the messages in the gradio, you should organize the messages in the following way (user message, bot message)
            
            display_messages = _message_display_callback(messages)
            # display_messages = []
            
            # Send the messages to the gradio
            for user_msg, bot_msg in display_messages:
                yield [user_msg, bot_msg], tool_result_content

        if toolset_last is not None and not toolset_halted and not toolset_last[0].base64_image:
            # a batch that does not end with a screenshot gets one on its last result
            shot = asyncio.run(self.tool_collection.run(name="computer", tool_input={"action": "screenshot"}))
            if shot.base64_image:
                content = toolset_last[1]["content"]
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}] if content else []
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                            "data": shot.base64_image}})
                toolset_last[1]["content"] = content

        if not tool_result_content:
            return messages

        return tool_result_content

def _message_display_callback(messages):
    display_messages = []
    for msg in messages:
        try:
            if isinstance(msg["content"][0], TextBlock):
                display_messages.append((msg["content"][0].text, None))  # User message
            elif isinstance(msg["content"][0], BetaTextBlock):
                display_messages.append((None, msg["content"][0].text))  # Bot message
            elif isinstance(msg["content"][0], BetaThinkingBlock):
                display_messages.append((None, f'<thinking>{msg["content"][0].thinking}</thinking>'))  # Bot message
            elif isinstance(msg["content"][0], BetaToolUseBlock):
                display_messages.append((None, f"Tool Use: {msg['content'][0].name}\nInput: {msg['content'][0].input}"))  # Bot message
            elif isinstance(msg["content"][0], Dict) and msg["content"][0]["content"][-1]["type"] == "image":
                display_messages.append((None, f'<img src="data:image/png;base64,{msg["content"][0]["content"][-1]["source"]["data"]}">'))  # Bot message
            else:
                print(msg["content"][0])
        except Exception as e:
            print("error", e)
            pass
    return display_messages

def _make_api_tool_result(
    result: ToolResult, tool_use_id: str, toolset_name: str | None = None
) -> BetaToolResultBlockParam:
    """Convert an agent ToolResult to an API ToolResultBlockParam."""
    tool_result_content: list[BetaTextBlockParam | BetaImageBlockParam] | str = []
    is_error = False
    if result.error:
        is_error = True
        tool_result_content = _maybe_prepend_system_tool_result(result, result.error)
    else:
        if result.output:
            tool_result_content.append(
                {
                    "type": "text",
                    "text": _maybe_prepend_system_tool_result(result, result.output),
                }
            )
        if result.base64_image:
            tool_result_content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": result.base64_image,
                    },
                }
            )
    api_result = {
        "type": "tool_result",
        "content": tool_result_content,
        "tool_use_id": tool_use_id,
        "is_error": is_error,
    }
    if toolset_name:
        api_result["toolset_name"] = toolset_name     # the toolset requires the echo
    return api_result


def _maybe_prepend_system_tool_result(result: ToolResult, result_text: str):
    if result.system:
        result_text = f"<system>{result.system}</system>\n{result_text}"
    return result_text