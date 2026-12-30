import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from claw_eval import cli
from claw_eval.models.content import TextBlock
from claw_eval.models.message import Message
from claw_eval.models.tool import ToolSpec
from claw_eval.runner import loop
from claw_eval.runner.providers.openai_compat import OpenAICompatProvider

from delegation.expert import API_KEY, BASE_URLS, MODEL, ORCHESTRATOR_PROMPT, TOOL_SPEC, calls_expert

EXPERT_TOOL = ToolSpec(
    name="expert",
    description=TOOL_SPEC["function"]["description"],
    input_schema=TOOL_SPEC["function"]["parameters"],
)
MODE = os.environ.get("CLAW_MODE", "delegate")
ESCALATED = {}


class Delegator:
    def __init__(self, orchestrator, expert):
        self.orchestrator, self.expert = orchestrator, expert
        self.model_id = orchestrator.model_id
        self.escalated = False

    def chat(self, messages, tools=None):
        if not self.escalated:
            system = Message(role="system", content=[TextBlock(text=ORCHESTRATOR_PROMPT + "\n\n" + messages[0].content[0].text)])
            response, usage = self.orchestrator.chat([system, *messages[1:]], tools=[EXPERT_TOOL, *(tools or [])])
            self.escalated = any(
                block.name == "expert" if block.type == "tool_use" else block.type == "text" and calls_expert(block.text)
                for block in response.content
            )
            if not self.escalated:
                return response, usage
        return self.expert.chat(messages, tools=tools)


def make_expert():
    return OpenAICompatProvider(
        model_id=MODEL,
        base_url=BASE_URLS[0],
        api_key=API_KEY,
        temperature=1.0,
        reasoning_effort=os.environ.get("EXPERT_REASONING_EFFORT", "medium"),
    )


def run_task(task, provider, *args, **kwargs):
    if MODE == "expert":
        provider = make_expert()
    elif MODE == "delegate":
        provider = Delegator(provider, make_expert())
    try:
        return original_run_task(task, provider, *args, **kwargs)
    finally:
        ESCALATED[task.task_id] = MODE == "expert" or getattr(provider, "escalated", False)


original_run_task, loop.run_task = loop.run_task, run_task


def init_worker(slots):
    global PORT_OFFSET
    PORT_OFFSET = 50 * slots.get()


def run_one(task_dir, config, out):
    result = cli._run_single_task(
        task_dir=task_dir, config_path=config, model=None, api_key=None, base_url=None, trace_dir=out,
        port_offset=PORT_OFFSET, no_judge=False, judge_model=None, trials=1,
    )
    return result | {"escalated": ESCALATED.get(result["task_id"], False)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claw-eval-dir", required=True)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--out", default="claw_outputs")
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()

    tasks = [str(d) for d in sorted((Path(args.claw_eval_dir).resolve() / "tasks").glob("[TC]*"))]
    slots = multiprocessing.Queue()
    for i in range(args.parallel):
        slots.put(i)
    with ProcessPoolExecutor(args.parallel, initializer=init_worker, initargs=(slots,)) as pool:
        results = list(pool.map(partial(run_one, config=args.config, out=args.out), tasks))

    scores = [r["avg_score"] for r in results]
    summary = {
        "tasks": len(scores),
        "pass": sum(s >= 0.75 for s in scores) / len(scores),
        "acc": sum(s >= 0.5 for s in scores) / len(scores),
        "mean": sum(scores) / len(scores),
        "delegation_rate": sum(r["escalated"] for r in results) / len(results),
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps({"summary": summary, "tasks": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
