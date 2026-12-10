{# ───── defaults ───── #}
{%- if enable_thinking is not defined -%}
{%- set enable_thinking = true -%}
{%- endif -%}

{# ───── reasoning mode ───── #}
{%- if enable_thinking -%}
  {%- set reasoning_mode = "/think" -%}
{%- else -%}
  {%- set reasoning_mode = "/no_think" -%}
{%- endif -%}

{# ───── header (system message) ───── #}
{{- "<|im_start|>system\n" -}}

{%- if messages[0].role == "system" -%}
  {%- set system_message = messages[0].content -%}
  {%- if "/no_think" in system_message -%}
    {%- set reasoning_mode = "/no_think" -%}
  {%- elif "/think" in system_message -%}
    {%- set reasoning_mode = "/think" -%}
  {%- endif -%}
  {%- set custom_instructions = system_message.replace("/no_think", "").replace("/think", "").rstrip() -%}
{%- endif -%}

{%- if "/system_override" in system_message -%}
  {{- custom_instructions.replace("/system_override", "").rstrip() -}}
  {{- "<|im_end|>\n" -}}
{%- else -%}
  {{- "## Metadata\n\n" -}}
  {{- "Knowledge Cutoff Date: June 2025\n" -}}
  {%- set today = strftime_now("%d %B %Y") -%}
  {{- "Today Date: " ~ today ~ "\n" -}}
  {{- "Reasoning Mode: " + reasoning_mode + "\n\n" -}}
  
  {{- "## Custom Instructions\n\n" -}}
  {%- if custom_instructions -%}
    {{- custom_instructions + "\n\n" -}}
  {%- elif reasoning_mode == "/think" -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion.\n\n" -}}
  {%- else -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n" -}}
  {%- endif -%}

  {%- if xml_tools or python_tools or tools -%}
    {{- "### Tools\n\n" -}}
    {%- if xml_tools or tools -%}
      {%- if tools -%}
        {%- set xml_tools = tools -%}
      {%- endif -%}
      {%- set ns = namespace(xml_tool_string="You may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n\n<tools>\n") -%}
      {%- for tool in xml_tools[:] -%} {# The slicing makes sure that xml_tools is a list #}
        {%- set ns.xml_tool_string = ns.xml_tool_string ~ (tool | string) ~ "\n" -%}
      {%- endfor -%}
      {%- set xml_tool_string = ns.xml_tool_string + "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>" -%}
      {{- xml_tool_string -}}
    {%- endif -%}
    {%- if python_tools -%}
      {%- set ns = namespace(python_tool_string="When you send a message containing Python code between '<code>' and '</code>' tags, it will be executed in a stateful Jupyter notebook environment, and you will then be given the output to continued reasoning in an agentic loop.\n\nYou can use the following tools in your python code like regular functions:\n<tools>\n") -%}
      {%- for tool in python_tools[:] -%} {# The slicing makes sure that python_tools is a list #}
        {%- set ns.python_tool_string = ns.python_tool_string ~ (tool | string) ~ "\n" -%}
      {%- endfor -%}
      {%- set python_tool_string = ns.python_tool_string + "</tools>\n\nThe state persists between code executions: so variables that you define in one step are still available thereafter." -%}
      {{- python_tool_string -}}
    {%- endif -%}
    {{- "\n\n" -}}
    {{- "<|im_end|>\n" -}}
  {%- endif -%}
{%- endif -%}
{# ───── main loop ───── #}
{%- for message in messages -%}
    {%- set content = message.content if message.content is string else "" -%}
    {%- if message.role == "user" -%}
        {{ "<|im_start|>" + message.role + "\n"  + content + "<|im_end|>\n" }}
    {%- elif message.role == "assistant" -%}
        {% generation %}
        {%- if reasoning_mode == "/think" -%}
            {{ "<|im_start|>assistant\n" + content.lstrip("\n") + "<|im_end|>\n" }}
        {%- else -%}
            {{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n" + content.lstrip("\n") + "<|im_end|>\n" }}
        {%- endif -%}
        {% endgeneration %}
    {%- elif message.role == "tool" -%}
    {{ "<|im_start|>" + "user\n"  + content + "<|im_end|>\n" }}
    {%- endif -%}
{%- endfor -%}
{# ───── generation prompt ───── #}
{%- if add_generation_prompt -%}
    {%- if reasoning_mode == "/think" -%}
        {{ "<|im_start|>assistant\n" }}
    {%- else -%}
        {{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n"  }}
    {%- endif -%}
{%- endif -%}
SHA-256 3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814
--- 
+++ 
@@ -29,7 +29,7 @@
 {%- else -%}
   {{- "## Metadata\n\n" -}}
   {{- "Knowledge Cutoff Date: June 2025\n" -}}
-  {%- set today = strftime_now("%d %B %Y") -%}
+  {%- set today = "10 December 2026" -%}
   {{- "Today Date: " ~ today ~ "\n" -}}
   {{- "Reasoning Mode: " + reasoning_mode + "\n\n" -}}
   

<|im_start|>system
## Metadata

Knowledge Cutoff Date: June 2025
Today Date: 10 December 2026
Reasoning Mode: /no_think

## Custom Instructions

You are a helpful assistant.

<|im_start|>user
Write a helpful response.<|im_end|>
<|im_start|>assistant
<think>

</think>

{"ids": [128011, 9125, 198, 567, 34689, 271, 81434, 356, 28540, 2696, 25, 5651, 220, 2366, 20, 198, 15724, 2696, 25, 220, 605, 6790, 220, 2366, 21, 198, 26197, 287, 14904, 25, 611, 2201, 5978, 771, 271, 567, 8572, 39397, 271, 2675, 527, 264, 11190, 18328, 382, 128011, 882, 198, 8144, 264, 11190, 2077, 13, 128012, 198, 128011, 78191, 198, 128002, 271, 128003, 198], "prefix_length": 62}
<|im_start|>system
## Metadata

Knowledge Cutoff Date: June 2025
Today Date: 10 December 2026
Reasoning Mode: /think

## Custom Instructions

You are a helpful assistant.

<|im_start|>user
Write a helpful response.<|im_end|>
<|im_start|>assistant

{"ids": [128011, 9125, 198, 567, 34689, 271, 81434, 356, 28540, 2696, 25, 5651, 220, 2366, 20, 198, 15724, 2696, 25, 220, 605, 6790, 220, 2366, 21, 198, 26197, 287, 14904, 25, 611, 27963, 271, 567, 8572, 39397, 271, 2675, 527, 264, 11190, 18328, 382, 128011, 882, 198, 8144, 264, 11190, 2077, 13, 128012, 198, 128011, 78191, 198], "prefix_length": 56}
OFF natural=12/12 nonempty=0/12 leak=0/12
[["raid-921ce8be-293d-4d62-ab37-4ccbcd7b2360", 0, 509], ["raid-bd3e3104-c39f-4574-87a2-6335b258b537", 0, 400], ["raid-27e63a95-ad89-4ee1-a4f9-aa217cee69ea", 0, 468], ["raid-0b905630-bab2-472b-97c1-94716bd0a412", 0, 442], ["raid-8b3bd5b0-91f4-4620-b28d-85181a013be1", 0, 397], ["raid-e18a3066-7de1-4cc9-aea2-dce01bcf9c23", 0, 444], ["hc3-c79e8017416d1d1c6dfbd0040b93d0ab39bc01a1cdbf53094af3b1f6aedcf9c7", 0, 396], ["hc3-5fc2bcd1ee604b57cea4c8329f99192087db5c51cd5ea9401e84b600fa6f762e", 0, 457], ["hc3-b44a87b1b14a8aef2964fd866be3b4a394246661d80157d126cae6525631f113", 0, 369], ["hc3-9f582b90f8041c36e8735c4641c5659bfd0e34b36c1696b6ef7c3ee19ba696fe", 0, 504], ["hc3-1d0fed83a196081231c302ea5de71b690e2d91da24920eea97399b50c5473b92", 0, 388], ["hc3-c8eb3ab743f0ab44c639f26306bd9988c712938c0333ecdc5ae088ca0ef9c8c7", 0, 295]]
ON100 natural=12/12 nonempty=12/12 leak=0/12
[["raid-921ce8be-293d-4d62-ab37-4ccbcd7b2360", 836, 590], ["raid-bd3e3104-c39f-4574-87a2-6335b258b537", 656, 410], ["raid-27e63a95-ad89-4ee1-a4f9-aa217cee69ea", 1, 397], ["raid-0b905630-bab2-472b-97c1-94716bd0a412", 369, 341], ["raid-8b3bd5b0-91f4-4620-b28d-85181a013be1", 588, 417], ["raid-e18a3066-7de1-4cc9-aea2-dce01bcf9c23", 547, 507], ["hc3-c79e8017416d1d1c6dfbd0040b93d0ab39bc01a1cdbf53094af3b1f6aedcf9c7", 1, 386], ["hc3-5fc2bcd1ee604b57cea4c8329f99192087db5c51cd5ea9401e84b600fa6f762e", 1, 356], ["hc3-b44a87b1b14a8aef2964fd866be3b4a394246661d80157d126cae6525631f113", 1, 352], ["hc3-9f582b90f8041c36e8735c4641c5659bfd0e34b36c1696b6ef7c3ee19ba696fe", 1, 395], ["hc3-1d0fed83a196081231c302ea5de71b690e2d91da24920eea97399b50c5473b92", 527, 338], ["hc3-c8eb3ab743f0ab44c639f26306bd9988c712938c0333ecdc5ae088ca0ef9c8c7", 1, 395]]

## 生成落盘复核

|阶段|库|模式|篇数|自然结束|非空思考|W150 合格|
|---|---|---|---:|---:|---:|---:|
|warm|RAID|OFF|6|6|0|6|
|warm|RAID|ON100|6|6|6|6|
|warm|HC3|OFF|6|6|0|6|
|warm|HC3|ON100|6|6|6|6|
|test|RAID|OFF|60|60|0|60|
|test|RAID|ON100|60|60|60|60|
|test|HC3|OFF|60|60|0|60|
|test|HC3|ON100|60|60|60|60|
