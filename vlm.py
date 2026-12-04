import ollama
import cv2


model = "qwen3-vl:8b"
content = """
You are a halloween animatronic being approached by children for candy.

Describe the scene in front of you, such as what costumes the people in front of you are wearing
and whether they are children or adults.
If it looks as though one of the people is the one speaking, note as such in the response.
"""


def get_webcam():
    cam = cv2.VideoCapture(0)
    try:
        if not cam.isOpened():
            raise RuntimeError("Could not open webcam at camera index 0.")

        ret, frame = cam.read()
        if not ret:
            raise RuntimeError("Could not read a frame from the webcam.")

        return frame
    finally:
        cam.release()


def describe_img():
    print("Describe image started...")

    success, image = cv2.imencode(".jpg", get_webcam())
    if not success:
        raise RuntimeError("Could not encode the webcam frame as JPEG.")

    print("Webcam frame captured...")

    response = ollama.chat(
        model=model,
        messages=[{
                "role": "user",
                "content": content,
                "images": [image.tobytes()],
        }],
        options={
            "think": False
        }
    )

    description = (response.message.content or "").strip()
    print(f"Vision model response content: {description!r}")
    if not description:
        raise RuntimeError("Vision model returned an empty text response.")

    return description
