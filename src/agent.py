import json
import logging
import os
from typing import Any, Dict, List

from a2a.server.tasks import TaskUpdater
from a2a.types import Message, TaskState
from a2a.utils import get_message_text, new_agent_text_message

from messenger import Messenger


logger = logging.getLogger("ecoagent_white_naive")
logging.basicConfig(level=logging.INFO)


class Agent:
    def __init__(self) -> None:
        self.messenger = Messenger()
        self.green_url = os.environ.get("GREEN_AGENT_URL", "http://localhost:9009")
        logger.info(f"[WHITE] Using GREEN_AGENT_URL={self.green_url}")

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        input_text = get_message_text(message) or ""
        logger.info(f"[WHITE] Received input: {input_text[:200]}...")

        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                "Running naive last value evaluation against EcoAgent environment..."
            ),
        )

        try:
            await self._send_env_command({"action": "reset", "args": {}})
            describe_raw = await self._send_env_command(
                {"action": "describe", "args": {}}
            )
            info = json.loads(describe_raw)
            horizon = int(info.get("horizon", 0))
            if horizon <= 0:
                raise ValueError(f"Invalid horizon from describe(): {info}")

            ds_raw = await self._send_env_command(
                {
                    "action": "request_dataset",
                    "args": {"ds_id": "target", "split": "train"},
                }
            )
            last_value = self._get_last_target_value(ds_raw)

            y_pred = [last_value] * horizon

            eval_raw = await self._send_env_command(
                {
                    "action": "evaluate_predictions",
                    "args": {"y_pred": y_pred},
                }
            )

            await updater.complete(new_agent_text_message(eval_raw))

        except Exception as e:
            logger.exception("[WHITE] Error during naive last value evaluation")
            await updater.failed(
                new_agent_text_message(f"Naive last value agent error: {e}")
            )

    async def _send_env_command(self, command: Dict[str, Any]) -> str:
        cmd_text = json.dumps(command)
        logger.info(f"[WHITE] >>> SENDING TO GREEN: {cmd_text}")
        response = await self.messenger.talk_to_agent(
            cmd_text,
            url=self.green_url,
            new_conversation=False,
        )
        logger.info(f"[WHITE] <<< RECEIVED FROM GREEN: {response[:200]}...")
        return response

    def _get_last_target_value(self, dataset_json: str) -> float:
        obj = json.loads(dataset_json)
        columns: List[str] = obj.get("columns", [])
        data: List[List[Any]] = obj.get("data", [])

        if not columns or not data:
            raise ValueError("Empty dataset from green agent")

        try:
            target_idx = next(
                i for i, col in enumerate(columns) if col != "Year"
            )
        except StopIteration:
            raise ValueError("No non-Year column found in dataset")

        last_row = data[-1]
        if target_idx >= len(last_row):
            raise ValueError(
                f"Target column index {target_idx} out of range for last row"
            )

        last_val = last_row[target_idx]
        try:
            return float(last_val)
        except (TypeError, ValueError):
            raise ValueError(f"Last target value not numeric: {last_val!r}")