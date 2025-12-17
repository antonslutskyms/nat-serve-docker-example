# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig

logger = logging.getLogger(__name__)

class LCSampleWorkflowConfig(FunctionBaseConfig, name="langchain"):
    llm_name: LLMRef = Field(description="The LLM model to use with the semantic kernel.")

@register_function(config_type=LCSampleWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.SEMANTIC_KERNEL])
async def langchain_sample_planning_workflow(config: LCSampleWorkflowConfig, builder: Builder):

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    # 1. Setup API Key (Replace with your actual key or set as environment variable)
    # os.environ["OPENAI_API_KEY"] = "sk-..."

    # 2. Initialize the Model
    # We use a NAT chat model here
    llm = await builder.get_llm(config.llm_name, wrapper_type=LLMFrameworkEnum.LANGCHAIN)

    # 3. Create the Prompt Template
    # This tells the LLM what role to play and how to handle the input
    prompt = ChatPromptTemplate.from_template(
        "You are a professional comedian. Tell me a short, funny joke about {topic}."
    )

    # 4. Define the Output Parser
    # This ensures we get a clean string back, rather than a raw message object
    parser = StrOutputParser()

    # 5. Build the Chain using LCEL (LangChain Expression Language)
    # The syntax is: prompt | model | output_parser
    chain = prompt | llm | parser

    # 6. Run the Workflow
    topic_input = "ice cream"
    print(f"Generating a joke about: {topic_input}...\n")

    async def _response_fn(input_message: str) -> str:

        responses = []
        for content in chain.invoke({"topic": input_message}):
            responses.append(content)

        if not responses:
            logging.error("No response was generated.")
            return {"output": "No response was generated. Please try again."}

        return str("".join(responses))

    def convert_dict_to_str(response: dict) -> str:
        return response["output"]

    try:
        yield FunctionInfo.create(single_fn=_response_fn, converters=[convert_dict_to_str])
    except GeneratorExit:
        logger.exception("Exited early!")
    finally:
        logger.debug("Cleaning up")