from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Running on CPU, Model Loading....")

# 1. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# 2. Load model on CPU
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float32, # float32 is for CPU and float16 is for GPU
    device_map="cpu" # for cpu set device_map to "cpu" and for GPU get device_map to "cuda"
)

# 3. Build Hugging Face text generation pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    temperature=0.7,
    do_sample=True,
    max_new_tokens=256
)

# 4. Wrap with LangChain
llm = HuggingFacePipeline(pipeline=pipe)
chat_model = ChatHuggingFace(llm=llm)

print("--------------------- Model Ready ---------------------")

# 5. Invoke LangChain ChatModel
response = chat_model.invoke("What is your name && what can you do for me?")
print(response.content)
