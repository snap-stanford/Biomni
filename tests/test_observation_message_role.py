"""Offline regression tests for the message roles A1 sends to Claude models (#284)."""

import unittest
from tempfile import TemporaryDirectory
from typing import Any

from biomni.agent import A1
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

EXECUTE = "<execute>print(1)</execute>"
OBSERVATION = "<observation>1\n</observation>"
SOLUTION = "<solution>done</solution>"


class RecordingModel(BaseChatModel):
    """Replays scripted responses and records the messages of every call."""

    model: str
    responses: list[str]
    calls: list[list[Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-test-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        message = AIMessage(content=self.responses[len(self.calls) - 1])
        return ChatResult(generations=[ChatGeneration(message=message)])


def _run_agent(model_name, responses):
    """Run A1's graph without A1.__init__, which would download the data lake."""
    with TemporaryDirectory(prefix="biomni-test-") as directory:
        agent = A1.__new__(A1)
        agent.path = directory
        agent.module2api = {}
        agent.data_lake_dict = {}
        agent.library_content_dict = {}
        agent.timeout_seconds = 30
        agent.llm = RecordingModel(model=model_name, responses=responses)
        agent.configure()
        state = agent.app.invoke(
            {"messages": [HumanMessage(content="task")], "next_step": None},
            config={"recursion_limit": 15, "configurable": {"thread_id": 42}},
        )
    return agent.llm.calls, state["messages"]


def _roles(messages):
    return [(m.type, m.content) for m in messages]


class ObservationMessageRoleTest(unittest.TestCase):
    def test_claude_receives_observations_as_user_messages(self):
        for model_name in ["claude-sonnet-4-6", "us.anthropic.claude-sonnet-4-6"]:
            with self.subTest(model=model_name):
                calls, stored = _run_agent(model_name, [EXECUTE, EXECUTE, SOLUTION])
                self.assertEqual([call[-1].type for call in calls], ["human"] * 3)
                turn = [("ai", EXECUTE), ("human", OBSERVATION)]
                self.assertEqual(_roles(calls[2][1:]), [("human", "task"), *turn, *turn])
                # Logs, exports and the Gradio UI rely on the stored observation being an AIMessage.
                turn = [("ai", EXECUTE), ("ai", OBSERVATION)]
                self.assertEqual(_roles(stored), [("human", "task"), *turn, *turn, ("ai", SOLUTION)])

    def test_claude_is_asked_to_continue_after_a_think_only_reply(self):
        think = "<think>plan</think>"
        calls, stored = _run_agent("claude-sonnet-4-6", [think, SOLUTION])
        self.assertEqual(_roles(calls[1][1:3]), [("human", "task"), ("ai", think)])
        self.assertEqual(calls[1][-1].type, "human")
        self.assertEqual(_roles(stored), [("human", "task"), ("ai", think), ("ai", SOLUTION)])

    def test_other_models_receive_the_stored_messages(self):
        calls, _ = _run_agent("biomni-r0", [EXECUTE, SOLUTION])
        self.assertEqual(_roles(calls[1][1:]), [("human", "task"), ("ai", EXECUTE), ("ai", OBSERVATION)])


if __name__ == "__main__":
    unittest.main()
