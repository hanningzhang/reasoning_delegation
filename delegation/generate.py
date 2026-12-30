import os

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

from delegation.expert import ORCHESTRATOR_PROMPT, TOOL_SPEC, ask_expert, calls_expert

MAX_TURNS = 4
USE_EXPERT = os.environ.get("USE_EXPERT", "1") == "1"


def tool_response(text):
    return f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{text}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"


async def generate(args, sample, sampling_params, evaluation=False):
    state = GenerateState(args)
    tokenizer = state.tokenizer
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    if USE_EXPERT:
        messages = [{"role": "system", "content": ORCHESTRATOR_PROMPT}, *sample.prompt]
        prompt = tokenizer.apply_chat_template(messages, tools=[TOOL_SPEC], tokenize=False, add_generation_prompt=True)
        params = dict(sampling_params, stop=["</tool_call>"])
    else:
        prompt = tokenizer.apply_chat_template(sample.prompt, tokenize=False, add_generation_prompt=True)
        params = dict(sampling_params)

    sample.tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    own_text, expert_text, tool_calls = "", "", 0

    for turn in range(MAX_TURNS):
        budget = args.sglang_context_length - len(sample.tokens) - 16
        params["max_new_tokens"] = min(sampling_params["max_new_tokens"], budget)
        if budget <= 0:
            sample.status = Sample.Status.TRUNCATED
            break
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            break

        output = await post(url, {"input_ids": sample.tokens, "sampling_params": params, "return_logprob": True})
        finish = output["meta_info"]["finish_reason"]["type"]
        if finish == "abort":
            sample.status = Sample.Status.ABORTED
            break

        items = output["meta_info"]["output_token_logprobs"]
        sample.append_response_tokens(
            args,
            tokens=[item[1] for item in items],
            log_probs=[item[0] for item in items],
            meta_info=output["meta_info"],
            text=output["text"],
        )
        own_text += output["text"]

        if not USE_EXPERT or finish == "length" or turn == MAX_TURNS - 1 or not calls_expert(output["text"]):
            break

        expert_text = await ask_expert(sample.prompt)
        delta = tool_response(expert_text)
        tool_calls += 1
        delta_tokens = tokenizer(delta, add_special_tokens=False)["input_ids"]
        sample.append_response_tokens(args, tokens=delta_tokens, trainable=False, text=delta)

    sample.metadata.update(own_text=own_text, expert_text=expert_text, tool_calls=tool_calls)
    return sample
