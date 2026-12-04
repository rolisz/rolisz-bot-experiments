import tempfile
import unittest
from pathlib import Path

from rolisz_bot.template_patch import patch_template, patch_model


class TemplatePatchTests(unittest.TestCase):
    def test_patch_aligns_non_thinking_generation_with_the_assistant_target(self):
        from jinja2 import Environment
        text = """{%- set enable_thinking = enable_thinking | default(false) -%}
{{- bos_token -}}
{%- set ns_turn = namespace(last_user_idx=0) -%}
{%- for message in messages -%}
{%- set role = 'model' if message.role == 'assistant' else message.role -%}
{{- '<|turn>' + role + '\\n' -}}
{%- set thinking_text = message.get('reasoning') -%}
{%- if thinking_text and loop.index0 > ns_turn.last_user_idx -%}
{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
{%- endif -%}
{{- message.content -}}{{- '<turn|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|turn>model\\n<|channel>thought\\n<channel|>' -}}
{%- endif -%}"""
        patched = patch_template(text, "gemma")
        template = Environment().from_string(patched)
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        full = template.render(messages=messages, bos_token="", enable_thinking=True)
        prefix = template.render(messages=messages[:-1], bos_token="", add_generation_prompt=True,
                                 enable_thinking=False)
        self.assertTrue(full.startswith(prefix + "Hello"))
        self.assertEqual(patch_template(patched, "gemma"), patched)

    def test_backup_is_retained_and_unknown_templates_fail(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            original = "{%- if enable_thinking is undefined or enable_thinking is true %}a{% endif %}" \
                       "{%- if enable_thinking is defined and enable_thinking is false %}b{% endif %}"
            path.write_text(original)
            self.assertTrue(patch_model(Path(d), "qwen"))
            self.assertFalse(patch_model(Path(d), "qwen"))
            self.assertEqual(path.with_suffix(".original.jinja").read_text(), original)
        with self.assertRaises(ValueError):
            patch_template("unrelated template", "gemma")
