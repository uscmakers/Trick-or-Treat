
import time
import re
from collections import deque

import numpy as np
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel


SAMPLE_RATE = 16000
BLOCK_SIZE = 1600

VOLUME_THRESHOLD = 0.02
SILENCE_DURATION = 0.65
MAX_RECORDING = 10.0
MIN_RECORDING = 0.4
PRE_ROLL = 0.3

DEBUG_AUDIO = True

print("Loading Whisper speech recognition...")

whisper = WhisperModel(
    "base.en",
    device="cpu",
    compute_type="int8",
    cpu_threads=4
)

print("Whisper ready!")


def is_repetitive(text):
    """Reject obvious repeated-phrase hallucinations."""

    words = re.findall(r"\b[\w']+\b", text.lower())

    if len(words) < 12:
        return False

    for phrase_length in range(1, 6):
        phrases = [
            tuple(words[i:i + phrase_length])
            for i in range(
                0,
                len(words) - phrase_length + 1,
                phrase_length
            )
        ]

        if len(phrases) >= 4:
            most_common = max(
                phrases.count(phrase)
                for phrase in set(phrases)
            )

            if most_common / len(phrases) >= 0.75:
                return True

    return False


def listen():
    print("\n🎤 Listening...")

    frames = []
    pre_buffer = deque(
        maxlen=max(
            1,
            int(PRE_ROLL * SAMPLE_RATE / BLOCK_SIZE)
        )
    )

    recording = False
    silence_start = None
    recording_start = None

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE
    ) as stream:

        while True:
            block, overflowed = stream.read(BLOCK_SIZE)

            if overflowed:
                print("⚠️ Microphone overflow detected")

            audio = block[:, 0].copy()

            volume = float(
                np.sqrt(np.mean(audio ** 2))
            )

            if not recording:
                pre_buffer.append(audio)

                if volume >= VOLUME_THRESHOLD:
                    recording = True
                    recording_start = time.monotonic()

                    frames.extend(pre_buffer)
                    pre_buffer.clear()

                    print("Voice detected!")

            else:
                frames.append(audio)

                if volume >= VOLUME_THRESHOLD:
                    silence_start = None

                elif silence_start is None:
                    silence_start = time.monotonic()

                elapsed = (
                    time.monotonic() - recording_start
                )

                if elapsed >= MAX_RECORDING:
                    print("Maximum recording duration reached.")
                    break

                if (
                    silence_start is not None
                    and time.monotonic() - silence_start
                    >= SILENCE_DURATION
                ):
                    break

    if not frames:
        return ""

    recording_audio = np.concatenate(frames)

    duration = len(recording_audio) / SAMPLE_RATE

    print(f"Recorded audio: {duration:.2f}s")

    if duration < MIN_RECORDING:
        print("Recording too short. Ignoring.")
        return ""

    peak = float(np.max(np.abs(recording_audio)))
    rms = float(
        np.sqrt(np.mean(recording_audio ** 2))
    )

    print(f"Audio peak: {peak:.4f}")
    print(f"Audio RMS: {rms:.4f}")

    if DEBUG_AUDIO:
        sf.write(
            "debug_recording.wav",
            recording_audio,
            SAMPLE_RATE
        )

        print("Saved debug_recording.wav")

    print("Transcribing speech...")

    start = time.perf_counter()

    segments, info = whisper.transcribe(
        recording_audio,
        language="en",
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 300
        },
        beam_size=3,
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.5,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.0,
        initial_prompt=(
            "A Halloween visitor is speaking "
            "to a sarcastic talking pumpkin."
        )
    )

    # Faster Whisper processes segments lazily,
    # so include iteration in the timing.
    segments = list(segments)

    elapsed = time.perf_counter() - start

    text = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    print(
        f"Whisper transcription time: "
        f"{elapsed:.2f}s"
    )

    if not text:
        print("No speech recognized.")
        return ""

    if is_repetitive(text):
        print(
            "⚠️ Repetitive transcription detected. "
            "Ignoring likely hallucination."
        )
        return ""

    print(f"Recognized: {text}")

    return text
