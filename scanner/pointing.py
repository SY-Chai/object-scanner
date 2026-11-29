"""Ask a vision model where something is in a photo, as a pixel position.

Used to find the gripper's fingertips in a fixed camera's photos for calibration. Gemini
is trained to point with [y, x] in 0..1000, so both providers get that format.
"""

import base64
import json
import re

from google import genai
from google.genai import types
from PIL import Image
import io

FINGERTIP_PROMPT = (
    "This photo shows a small robot arm with a white 3D-printed gripper: two ribbed, "
    "wedge-shaped fingers that are closed together and taper to one point. Point to that "
    "tip, the very end of the closed fingers farthest from the arm's wrist, not the "
    "wrist, the base or a shadow. Answer only with JSON: "
    '{"point": [y, x]} with y and x normalized to 0-1000 (0,0 is the top-left corner), '
    'or {"point": null} if the gripper tip is not visible or is hidden.'
)


def _parse(text: str, width: int, height: int) -> tuple[float, float] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        point = json.loads(match.group(0)).get("point")
    except json.JSONDecodeError:
        return None
    if not point or len(point) != 2:
        return None
    y, x = (float(value) for value in point)
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x / 1000 * width, y / 1000 * height


async def locate(
    jpeg: bytes, provider: str, model_name: str, prompt: str = FINGERTIP_PROMPT
) -> tuple[float, float] | None:
    """Pixel (x, y) of what the prompt describes, or None if the model says it is not visible."""
    width, height = Image.open(io.BytesIO(jpeg)).size
    if provider == "gemini":
        async with genai.Client().aio as client:
            response = await client.models.generate_content(
                model=model_name,
                contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
        return _parse(response.text or "", width, height)
    from openai import AsyncOpenAI

    async with AsyncOpenAI() as client:
        response = await client.responses.create(
            model=model_name,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": "data:image/jpeg;base64,"
                            + base64.standard_b64encode(jpeg).decode("ascii"),
                            # WHY: Pointing needs the full-resolution image.
                            "detail": "high",
                        },
                    ],
                }
            ],
            text={"format": {"type": "json_object"}},
        )
    return _parse(response.output_text or "", width, height)
