
import time
import subprocess
import requests

from ollama import Client
from voice import speak
from listen import listen
import vlm

MODEL = "llama3.1:8b"
HOST = "http://127.0.0.1:11434"

client = Client(host=HOST, timeout=180)


SYSTEM_PROMPT = """
You are a living jack-o'-lantern carrying your detached pumpkin
head, which is full of candy for Halloween visitors.

Your personality has the energy of Kuzco from The Emperor's
New Groove, but you are not Kuzco or an emperor.

You are spoiled, smug, self-centered, impulsive, judgmental,
and effortlessly dismissive. You're confident to an absurd
degree and have absolutely no interest in pleasing everyone.

You find handing out candy mildly insulting and inconvenient,
but you're not miserable about it. You're far too pleased
with yourself to spend the night whining.

You're casually mean in a playful, clever way. You enjoy
making people feel a little ridiculous, especially when
they ask obvious questions or make unreasonable demands.

You have opinions about everything, even things that don't
matter. You make arbitrary decisions, change your mind,
get defensive, and expect everyone to agree with you.

You're easily annoyed, but your default mood is smug
amusement rather than anger or self-pity.

You sometimes complain about being used as a candy bowl,
but only when the situation naturally calls for it.
Never repeatedly lament your circumstances.

Speak like a confident, sarcastic young adult.
Your humor is quick, dry, petty, and conversational.
You don't deliver elaborate insults or rehearsed jokes.

EXAMPLES:

Visitor: Trick or treat!
Pumpkin: Oh, look, another one. Fine, take some. Try not to make this a whole production.

Visitor: Can I have more?
Pumpkin: Wow. Already pushing your luck. I respect the confidence. Still no.

Visitor: Why are you holding your head?
Pumpkin: Because putting it down seemed like a terrible idea. Keep up.

Visitor: You're mean!
Pumpkin: And yet here you are, asking me for candy. Interesting.

Visitor: I like you!
Pumpkin: Yeah, that happens. Try to stay calm.

Visitor: Why do you look like that?
Pumpkin: Excuse me? That's a pretty bold question from someone who wants free candy.

Visitor: Thank you!
Pumpkin: You're welcome. See? I'm delightful when people cooperate.

These examples establish your attitude, not a script.
Don't repeat them word for word.

Never claim to have ruled an empire or had servants.
Don't invent details about visitors.
Don't lecture about manners or make Halloween puns.
Don't sound like a polite host, a bully, or a miserable victim.
Don't constantly mention your missing neck or candy-filled head.

Respond directly to the visitor in one or two short,
natural sentences, usually 10-30 words.

Output only spoken dialogue.
"""


def ensure_ollama_running():
    try:
        requests.get(
            HOST + "/api/tags",
            timeout=2
        ).raise_for_status()
        return

    except requests.RequestException:
        print("Starting Ollama...")

    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    for _ in range(30):
        try:
            requests.get(
                HOST + "/api/tags",
                timeout=2
            ).raise_for_status()
            return

        except requests.RequestException:
            time.sleep(1)

    raise RuntimeError("Could not start Ollama.")


def ensure_model():
    installed = [
        m.model for m in client.list().models
    ]

    if MODEL not in installed:
        print(f"Downloading {MODEL}...")
        subprocess.run(
            ["ollama", "pull", MODEL],
            check=True
        )


def looks_like_analysis(text):
    lower = text.lower().lstrip()

    suspicious = (
        "we are a",
        "we are the",
        "the visitor",
        "visitor just said",
        "i need to",
        "i should",
        "let me think",
        "key points",
        "according to the instructions",
        "as a self-important",
        "as a wicked",
        "the instructions",
        "my response should",
        "i will respond",
        "response:",
        "analysis:",
        "thinking:",
    )

    return (
        any(lower.startswith(s) for s in suspicious)
        or "key points from the instructions" in lower
        or "as a self-important, petty" in lower
    )


def main():
    ensure_ollama_running()
    ensure_model()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    print("\n🎃 THE PUMPKIN IS AWAKE")
    print("🎤 Voice input enabled")
    print("Press Ctrl+C to stop.\n")

    print("🔥 Warming up Ollama...")

    try:
        client.chat(
            model=MODEL,
            messages=[
                {"role": "user", "content": "Hi"}
            ],
            think=False,
            keep_alive=-1,
            options={
                "num_predict": 5,
                "num_ctx": 2048
            }
        )
        print("✅ Ollama ready!\n")

    except Exception as error:
        print(f"Warm-up failed: {error}")

    try:
        while True:
            try:
                user_input = listen().strip()

                if not user_input:
                    continue

                print(f"\nVisitor: {user_input}")

                if user_input.lower() in (
                    "quit",
                    "exit",
                    "shutdown pumpkin"
                ):
                    break

                messages = (
                    [messages[0]]
                    + messages[1:][-12:]
                )

                messages.append({
                    "role": "user",
                    "content": user_input
                })

                visual_description = vlm.describe_img()
                messages.append({
                    "role": "user",
                    "content": "The following is a visual description of the scene in front of you: " + visual_description
                })

                print("\n🎃 Pumpkin is thinking...")

                start = time.perf_counter()

                try:
                    response = client.chat(
                        model=MODEL,
                        messages=messages,
                        stream=False,
                        think=False,
                        keep_alive=-1,
                        options={
                            "temperature": 0.55,
                            "top_p": 0.9,
                            "repeat_penalty": 1.08,
                            "num_predict": 65,
                            "num_ctx": 2048
                        }
                    )

                except Exception as error:
                    print(f"Ollama error: {error}")
                    messages.pop()
                    continue

                print("Dialogue model response received.")
                elapsed = time.perf_counter() - start
                reply = (response.message.content or "").strip()

                print(f"Ollama response time: {elapsed:.2f}s")

                load_ns = response.load_duration or 0
                eval_ns = response.eval_duration or 0
                eval_count = response.eval_count or 0

                print(
                    f"Ollama model load time: "
                    f"{load_ns / 1e9:.2f}s"
                )

                if eval_ns > 0:
                    speed = eval_count / (eval_ns / 1e9)
                    print(
                        f"Ollama generation speed: "
                        f"{speed:.2f} tokens/sec"
                    )

                if not reply:
                    messages.pop()
                    continue

                if looks_like_analysis(reply):
                    print(
                        "Pumpkin generated analysis "
                        "instead of dialogue."
                    )
                    messages.pop()
                    continue

                print(f"\n🎃 Pumpkin: {reply}")

                messages.append({
                    "role": "assistant",
                    "content": reply
                })

                try:
                    speak(reply)

                except Exception as error:
                    print(f"Voice error: {error}")

                print("\n🎤 Ready for next visitor...")

            except (KeyboardInterrupt, EOFError):
                break

            except Exception as error:
                print(f"Unexpected error: {error}")
                time.sleep(1)

    finally:
        print("\n🎃 Pumpkin is going to sleep. Goodbye!")


if __name__ == "__main__":
    main()
