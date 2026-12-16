"""Render testdata/chat/cases.json with the reference Jinja templates.

The server renders chat templates natively; these files are what the Jinja
sources shipped in the LFM3, Qwen4 and Inkling-2 GGUFs produce, and the Odin tests in
src/chat compare against them. Regenerate after changing a case:

    uv run --with jinja2 python testdata/chat/render_golden.py

The environment matches Hugging Face transformers' chat template rendering:
trim_blocks, lstrip_blocks, loop controls, a pass-through {% generation %}
block and a tojson that keeps non-ASCII text.
"""

import json
import pathlib

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = pathlib.Path(__file__).parent
BOS = {"lfm3": "<|startoftext|>", "qwen4": "", "inkling2": ""}


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def normalize(messages):
    # The server decodes JSON-text tool arguments before rendering.
    for message in messages:
        for call in message.get("tool_calls") or []:
            arguments = call["function"].get("arguments")
            if isinstance(arguments, str):
                text = arguments.strip()
                call["function"]["arguments"] = json.loads(text) if text not in ("", "{}", "null") else {}
    return messages


def inkling2_request(messages, kwargs):
    # The Inkling-2 template knows no developer role and no enable_thinking;
    # the server reads developer as system and enable_thinking false as
    # reasoning_effort none, so the reference input does the same.
    for message in messages:
        if message["role"] == "developer":
            message["role"] = "system"
    if kwargs.pop("enable_thinking", None) is False and "reasoning_effort" not in kwargs:
        kwargs["reasoning_effort"] = "none"
    kwargs.pop("preserve_thinking", None)
    return messages, kwargs


def main():
    cases = json.loads((HERE / "cases.json").read_text())
    env = environment()
    for family in ("qwen4", "lfm3", "inkling2"):
        template = env.from_string((HERE / f"{family}.jinja").read_text())
        for case in cases:
            request = case["request"]
            kwargs = dict(request.get("chat_template_kwargs") or {})
            for key in ("enable_thinking", "preserve_thinking", "reasoning_effort"):
                if key in request:
                    kwargs[key] = request[key]
            messages = normalize(json.loads(json.dumps(request["messages"])))
            if family == "inkling2":
                messages, kwargs = inkling2_request(messages, kwargs)
            text = template.render(
                messages=messages,
                tools=request.get("tools"),
                add_generation_prompt=True,
                bos_token=BOS[family],
                **kwargs,
            )
            (HERE / f"{family}_{case['name']}.txt").write_text(text)


if __name__ == "__main__":
    main()
