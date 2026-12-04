
# # import os
# # import time

# # import numpy as np
# # import sounddevice as sd
# # import torch

# # from chatterbox.tts_turbo import ChatterboxTurboTTS

# # REFERENCE_AUDIO = os.path.join(
# #     os.path.dirname(__file__),
# #     "you've-done-it-you-stupid-old-man-now-you-got-to-undo-it.wav"
# # )

# # OUTPUT_DEVICE = None  # Windows default speaker

# # print("Loading pumpkin voice...")

# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"Chatterbox running on: {DEVICE}")

# # model = ChatterboxTurboTTS.from_pretrained(device=DEVICE)


# # def speak(text):
# #     text = text.strip()
# #     if not text:
# #         return

# #     if not os.path.isfile(REFERENCE_AUDIO):
# #         raise FileNotFoundError(REFERENCE_AUDIO)

# #     print("Generating pumpkin speech...")
# #     start = time.perf_counter()

# #     with torch.inference_mode():
# #         audio = model.generate(
# #             text,
# #             audio_prompt_path=REFERENCE_AUDIO
# #         )

# #     print(
# #         f"TTS generation: "
# #         f"{time.perf_counter() - start:.2f}s"
# #     )

# #     audio_np = (
# #         audio.detach()
# #         .cpu()
# #         .numpy()
# #         .squeeze()
# #         .astype(np.float32)
# #     )

# #     print("Pumpkin speaking...")

# #     sd.play(
# #         audio_np,
# #         samplerate=model.sr,
# #         device=OUTPUT_DEVICE
# #     )
# #     sd.wait()


import os
import time
import numpy as np
import sounddevice as sd
import torch

from pocket_tts import TTSModel

REFERENCE_AUDIO = os.path.join(
    os.path.dirname(__file__),
    "you've-done-it-you-stupid-old-man-now-you-got-to-undo-it.wav"
)

OUTPUT_DEVICE = None

# Load model once
print("Loading Pocket TTS...")
model = TTSModel.load_model()

# Prepare cloned voice once
print("Preparing pumpkin voice...")
start = time.perf_counter()

voice_state = model.get_state_for_audio_prompt(REFERENCE_AUDIO)
# voice_state = model.get_state_for_audio_prompt('fantine')

print(f"Voice preparation: {time.perf_counter() - start:.2f}s")


def speak(text):
    text = text.strip()
    if not text:
        return

    print("Streaming pumpkin speech...")
    start = time.perf_counter()
    first_chunk_time = None
    total_samples = 0

    stream = None

    try:
        for chunk in model.generate_audio_stream(
            model_state=voice_state,
            text_to_generate=text
        ):
            audio_np = (
                chunk.detach()
                .cpu()
                .numpy()
                .squeeze()
                .astype(np.float32)
            )

            if audio_np.size == 0:
                continue

            if first_chunk_time is None:
                first_chunk_time = time.perf_counter() - start
                print(f"Time to first audio: {first_chunk_time:.2f}s")

                stream = sd.OutputStream(
                    samplerate=model.sample_rate,
                    channels=1,
                    dtype="float32",
                    device=OUTPUT_DEVICE
                )
                stream.start()
                print("Pumpkin speaking!")

            total_samples += len(audio_np)

            # Play this chunk while the next is generated
            stream.write(audio_np)

    finally:
        if stream is not None:
            stream.stop()
            stream.close()

    elapsed = time.perf_counter() - start
    duration = total_samples / model.sample_rate

    print(f"Total streaming time: {elapsed:.2f}s")
    print(f"Audio duration: {duration:.2f}s")