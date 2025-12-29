"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation."""

import os
import platform
import re
import subprocess
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from jinja2 import Template

from minisweagent import Environment, Model


@dataclass
class AgentConfig:
    # The default settings are the bare minimum to run the agent. Take a look at the config files for improved settings.
    system_template: str = "You are a helpful assistant that can do anything."
    instance_template: str = (
        "Your task: {{task}}. Please reply with a single shell command in triple backticks. "
        "To finish, the first line of the output of the shell command must be 'MINI_SWE_AGENT_FINAL_OUTPUT'."
    )
    timeout_template: str = (
        "The last command <command>{{action['action']}}</command> timed out and has been killed.\n"
        "The output of the command was:\n <output>\n{{output}}\n</output>\n"
        "Please try another command and make sure to avoid those requiring interactive input."
    )
    format_error_template: str = "Please always provide EXACTLY ONE action in triple backticks."
    action_observation_template: str = "Observation: {{output}}"
    collapse_template: str = (
        "The last {{collapse_limit}} commands you generated were identical: '{{repeated_command}}'. "
        "This suggests you may be stuck in a loop. Please try a different approach or command."
    )
    step_limit: int = 0
    cost_limit: float = 3.0
    collapse_limit: int = 0
    continue_on_truncate: bool = False


class NonTerminatingException(Exception):
    """Raised for conditions that can be handled by the agent."""


class FormatError(NonTerminatingException):
    """Raised when the LM's output is not in the expected format."""


class ExecutionTimeoutError(NonTerminatingException):
    """Raised when the action execution timed out."""


class TerminatingException(Exception):
    """Raised for conditions that terminate the agent."""


class Submitted(TerminatingException):
    """Raised when the LM declares that the agent has finished its task."""


class LimitsExceeded(TerminatingException):
    """Raised when the agent has reached its cost or step limit."""


class CollapseDetected(NonTerminatingException):
    """Raised when the agent generates the same output repeatedly."""


class CollapseContinued(TerminatingException):
    """Raised when the agent continues to collapse after being warned."""


class RolloutAborted(TerminatingException):
    """Raised when the model generation is aborted by the server."""


class RolloutTruncated(TerminatingException):
    """Raised when the model generation is truncated due to length limit."""


class DefaultAgent:
    def __init__(
        self,
        model: Model,
        env: Environment,
        responses_create_params: dict[str, Any] | None,
        sampling_params: dict[str, Any] | None = None,
        *,
        config_class: Callable = AgentConfig,
        **kwargs,
    ):
        self.config = config_class(**kwargs)
        self.responses_create_params = responses_create_params
        self.sampling_params = sampling_params or {}
        self.messages: list[dict] = []
        self.responses: list[dict] = []
        self.model = model
        self.env = env
        self.recent_outputs: deque[str] = deque(maxlen=self.config.collapse_limit)
        self.collapse_warnings: int = 0
        self.truncated: bool = False
        self.metrics: dict = {}

    def _init_metrics(self):
        """Initialize metrics tracking"""
        return {
            "turns": 0,
            "model_query_times": [],
            "env_execution_times": [],
            "total_start_time": None,
        }

    def _compute_final_metrics(self) -> dict:
        """Compute final metrics from collected data"""
        import time
        agent_run_time = time.time() - self.metrics["total_start_time"]
        model_time_sum = sum(self.metrics["model_query_times"])
        env_time_sum = sum(self.metrics["env_execution_times"])
        
        return {
            "turns": self.metrics["turns"],
            "tool_calls": len(self.metrics["env_execution_times"]),
            "agent_run_time": agent_run_time,  # Time without eval
            "model_query_time_sum": model_time_sum,
            "env_execution_time_sum": env_time_sum,
            "time_per_turn": agent_run_time / max(self.metrics["turns"], 1),
            "model_query_time_avg": model_time_sum / max(len(self.metrics["model_query_times"]), 1),
            "env_execution_time_avg": env_time_sum / max(len(self.metrics["env_execution_times"]), 1),
        }

    def render_template(self, template: str, **kwargs) -> str:
        cs = asdict(self.config) | asdict(self.env.config) | asdict(self.model.config) | platform.uname()._asdict()
        return Template(template).render(**kwargs, **cs, **os.environ)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def check_collapse(self, content: str):
        """Check if the model has generated the same output repeatedly."""
        if self.config.collapse_limit <= 0:
            return

        self.recent_outputs.append(content)

        if len(self.recent_outputs) == self.config.collapse_limit and len(set(self.recent_outputs)) == 1:
            self.collapse_warnings += 1
            print(f"DEBUG collapse detected: Command {content} repeated {self.collapse_warnings} times")
            if self.collapse_warnings >= 2:
                raise CollapseContinued(
                    f"Agent continued to generate the same output '{content}' after being warned. Terminating due to persistent collapse."
                )
            message = self.render_template(self.config.collapse_template, repeated_command=content)
            raise CollapseDetected(message)
        else:
            self.collapse_warnings = 0

    def run(self, task: str) -> tuple[str, str, dict]:
        """Run step() until agent is finished. Return exit status, message, and metrics"""
        import time
        self.messages = []
        self.collapse_warnings = 0
        self.truncated = False
        self.metrics = self._init_metrics()
        self.metrics["total_start_time"] = time.time()
        if (
            self.responses_create_params
            and "input" in self.responses_create_params
            and len(self.responses_create_params["input"]) > 0
        ):
            messages = self.responses_create_params["input"]
            for message in messages:
                self.add_message(message["role"], message["content"])
        else:
            self.add_message("system", self.render_template(self.config.system_template))
            self.add_message("user", self.render_template(self.config.instance_template, task=task))
        while True:
            try:
                self.step()
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except TerminatingException as e:
                self.add_message("user", str(e))
                final_metrics = self._compute_final_metrics()
                if self.truncated:
                    return "RolloutTruncated", str(e), final_metrics
                return type(e).__name__, str(e), final_metrics

    def step(self) -> dict:
        """Query the LM, execute the action, return the observation."""
        return self.get_observation(self.query())

    def query(self) -> dict:
        """Query the model and return the response."""
        import time
        if 0 < self.config.step_limit <= self.model.n_calls or 0 < self.config.cost_limit <= self.model.cost:
            raise LimitsExceeded()

        # Track model query time
        query_start = time.time()
        response = self.model.query(
            self.messages, 
            self.responses, 
            sampling_params=self.sampling_params
        )
        query_time = time.time() - query_start
        
        self.metrics["model_query_times"].append(query_time)
        self.metrics["turns"] += 1

        meta_info = response.get("response_obj", {}).get("meta_info", {})
        finish_reason_type = meta_info.get("finish_reason", {}).get("type")
        
        self.add_message("assistant", response["content"])
        self.responses.append(response["response_obj"])
        
        if finish_reason_type == "abort":
            raise RolloutAborted("Rollout was aborted by the server")
        
        if finish_reason_type == "length":
            self.truncated = True
            if not self.config.continue_on_truncate:
                raise RolloutTruncated("Rollout was truncated due to length limit")
        
        return response

    def get_observation(self, response: dict) -> dict:
        """Execute the action and return the observation."""
        output = self.execute_action(self.parse_action(response))
        observation = self.render_template(self.config.action_observation_template, output=output)
        self.add_message("user", observation)
        return output

    def parse_action(self, response: dict) -> dict:
        """Parse the action from the message. Returns the action."""
        actions = re.findall(r"```bash\s*\n(.*?)\n```", response["content"], re.DOTALL)
        if len(actions) == 1:
            action = actions[0].strip()
            self.check_collapse(action)  # Check collapse on the parsed command
            return {"action": action, **response}
        raise FormatError(self.render_template(self.config.format_error_template, actions=actions))

    def execute_action(self, action: dict) -> dict:
        import time
        exec_start = time.time()
        
        try:
            output = self.env.execute(action["action"])
        except subprocess.TimeoutExpired as e:
            exec_time = time.time() - exec_start
            self.metrics["env_execution_times"].append(exec_time)
            output = e.output.decode("utf-8", errors="replace") if e.output else ""
            raise ExecutionTimeoutError(
                self.render_template(self.config.timeout_template, action=action, output=output)
            )
        except TimeoutError:
            exec_time = time.time() - exec_start
            self.metrics["env_execution_times"].append(exec_time)
            raise ExecutionTimeoutError(self.render_template(self.config.timeout_template, action=action, output=""))
        
        exec_time = time.time() - exec_start
        self.metrics["env_execution_times"].append(exec_time)

        if output.get("output", None):
            lines = output.get("output", "").lstrip().splitlines()
            # (hack) Skip all the lines due to singulaity exec info/warning
            exec_output_only = []
            for line in lines:
                # print(f"DEBUB action result:", line)
                if "/etc/singularity/ exists" in line or "Ignoring invalid max threads value" in line:
                    continue
                exec_output_only.append(line)
            output["output"] = "\n".join(exec_output_only)

        lines = output.get("output", "").lstrip().splitlines()
        print("DEBUG command", action["action"])
        self.has_finished(output)
        return output

    def has_finished(self, output: dict[str, str]):
        """Raises Submitted exception with final output if the agent has finished its task."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() in ["MINI_SWE_AGENT_FINAL_OUTPUT", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]:
            raise Submitted("".join(lines[1:]))
