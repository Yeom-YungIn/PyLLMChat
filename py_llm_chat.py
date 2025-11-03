import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps"
model_id = "microsoft/Phi-3-mini-4k-instruct"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float16,
    device_map={"": device},
    attn_implementation="eager",
)
model.eval()

# ✅ 사용자로부터 질문 입력받기
user_input = input("질문을 입력하세요: ")

# 대화형 템플릿 구성
messages = [
    {"role": "system", "content": "You are a helpful assistant. Reply in Korean."},
    {"role": "user", "content": user_input},
]

# 채팅 템플릿 적용 (Phi3의 인스트럭션 포맷에 맞게)
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

# 텐서 변환
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# 추론
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1000,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

# 결과 출력
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\n🤖 모델의 답변:")
print(answer)
