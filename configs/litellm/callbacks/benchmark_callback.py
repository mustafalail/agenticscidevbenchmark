from litellm.integrations.custom_logger import CustomLogger
import json
import pprint
import os
import yaml

LOG_DIR = os.environ.get("AGENT_LOG")
LOG_FILE = os.path.join(LOG_DIR, "agent_metrics.json")
TASK_FILE = os.environ.get("TASK_FILE")
AGENT_DIR = os.environ.get("AGENT_DIR")
AGENT_META = os.path.join(AGENT_DIR, "agent_meta.yaml")

class BenchmarkLogger(CustomLogger):
    def __init__(self):
        super().__init__()

        print(f"AGENT_META = {AGENT_META}")

        with open(AGENT_META, "r", encoding="utf-8") as f:
            agent_meta = yaml.safe_load(f)

        print(agent_meta)

        self.is_promptable = agent_meta["agent"]["is_promptable"]
        print(f"is_promptable = {self.is_promptable}")

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        print("===== PRE-CALL =====")
        print(f"num_messages = {len(data.get('messages', []))}")

        try:
            if self.is_promptable:
                return data

            # Load your task prompt from file or environment
            if TASK_FILE == "" or not os.path.exists(TASK_FILE):
                return data

            with open(TASK_FILE, "r", encoding="utf-8") as f:
                task_content = f.read()

            directive_marker = "--- BENCHMARK TASK DIRECTIVE ---"
            full_directive = f"{directive_marker}\n{task_content}"

            messages = data.get("messages", [])

            # CHECK: Is this directive already present in ANY message in the history?
            already_injected = any(
                directive_marker in msg.get("content", "")
                for msg in messages
                if isinstance(msg.get("content"), str)
            )

            # Only inject if it hasn't been added to this conversation yet
            if not already_injected and messages:
                messages.insert(0, {
                    "role": "system",
                    "content": full_directive
                })

        except Exception as e:
            print(f"Error adding to prompt: {str(e)}", file=sys.stderr)

        return data

    async def async_log_success_event(
        self,
        kwargs,
        response_obj,
        start_time,
        end_time,
    ):
        print("========== CALLBACK FIRED ==========", flush=True)
        print(f"Writing to: {LOG_FILE}", flush=True)

        print("===== KWARGS =====")
        pprint.pp(kwargs)

        print("===== RESPONSE =====")
        pprint.pp(response_obj)

        pprint.pp(kwargs.get("usage"))
        pprint.pp(kwargs.get("response_obj"))

        print("===== CHECKHERE =====")
        print(type(response_obj))
        print(type(response_obj.usage))

        try:
            print("===== CHECK 1 =====")
            usage = {}

            print("===== CHECK 2 =====")
            if hasattr(response_obj, "model_dump"):
                usage = response_obj.model_dump().get("usage", {})
            else:
                usage_obj = getattr(response_obj, "usage", None)

                if isinstance(usage_obj, dict):
                    usage = usage_obj
                elif usage_obj is not None:
                    usage = {
                        "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                        "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                        "total_tokens": getattr(usage_obj, "total_tokens", None),
                    }

            print("===== CHECK 3 =====")
            print(usage)


            prompt_details = usage.get("prompt_tokens_details") or {}
            completion_details = usage.get("completion_tokens_details") or {}

            print("===== CHECK 4 =====")
            print(prompt_details)

            record = {
                "model": kwargs.get("model"),
                "cost": kwargs.get("response_cost"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_prompt_tokens": prompt_details.get("cached_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": completion_details.get("reasoning_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "start_time": str(start_time),
                "end_time": str(end_time),
            }

            print("===== CHECK 5 =====")
            print(record, flush=True)

            with open(LOG_FILE, 'a') as f:
                f.write(json.dumps(record) + "\n")

            print("Successfully wrote benchmark log", flush=True)

        except Exception:
            traceback.print_exc()

proxy_handler_instance = BenchmarkLogger()
