
import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

print("Loading Chatterbox...")
model = ChatterboxTTS.from_pretrained(device="cpu")

print("Generating speech...")
audio = model.generate(
    "Oh, you want candy? How terribly predictable. Go on, reach inside my head.",
    audio_prompt_path="you've-done-it-you-stupid-old-man-now-you-got-to-undo-it.wav",
    exaggeration=0.35,
    cfg_weight=0.7,
)

ta.save("pumpkin_test.wav", audio.cpu(), model.sr)

print("Done! Open pumpkin_test.wav to hear it.")
