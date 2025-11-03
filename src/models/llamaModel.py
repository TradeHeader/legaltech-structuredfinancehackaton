# Copyright 2024 TradeHeader SL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from transformers import LlamaForCausalLM, LlamaTokenizer, GenerationConfig
import torch

class LlamaModel:
    def __init__(self, model_path):
        self.tokenizer = LlamaTokenizer.from_pretrained(model_path)
        self.model = LlamaForCausalLM.from_pretrained(model_path)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)

    def generate(self, input_text):
        inputs = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=2048).to(self.device)

        # Define generation configuration
        generation_config = GenerationConfig(
            max_length=512,  # The maximum length of the generated sequence
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.2
        )

        # Generate response
        outputs = self.model.generate(
            inputs['input_ids'],
            generation_config=generation_config,
            **inputs
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
