import torch

# ---- 昇腾 NPU 适配 ----
# 本文件是独立入口，不 import train.py，所以拿不到那边的 transfer_to_npu，
# 必须自己再做一次，否则下面的 device 会是硬编码 "cuda"，在 NPU 上直接崩。
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
    IS_NPU = True
except Exception:
    IS_NPU = False

import transformers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from torchaudio.transforms import MelSpectrogram

from mimo_audio_train.models.mimo_audio import MimoAudioModel

# Path to the model and speech tokenizer
model_path = "XiaomiMiMo/MiMo-Audio-7B-Instruct"
lora_path = None
mimo_audio_tokenizer_path = "XiaomiMiMo/MiMo-Audio-Tokenizer"
# transfer_to_npu 会把 torch.cuda.* 映射到 npu，故这里统一用 cuda 命名即可；
# 两种设备都没有时退回 cpu，避免直接抛错。
device = "cuda" if torch.cuda.is_available() else "cpu"

model = MimoAudioModel(model_path, mimo_audio_tokenizer_path, lora_path, device)

# Spoken Dialogue
prompt_speech = "wav_files/prompt_speech.wav"
input_speech = "wav_files/input_speech.wav"
output_audio_path = "./output_audio.wav"

model.spoken_dialogue_sft(input_speech, output_audio_path, prompt_speech=prompt_speech)

# Speech Understanding
input_speech = "wav_files/input_speech.wav"
input_text = "What's the meaning reflected in the speech?"

return_text = model.audio_understanding_sft(input_speech, input_text, thinking=False)
print(return_text)