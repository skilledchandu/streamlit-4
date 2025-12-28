import streamlit as st
import re

from google import genai
from google.genai import types

from PIL import Image
from io import BytesIO

import base64
import mimetypes

from config import GEMINI_API_KEY


# Initialize Gemini API client
client = genai.Client(api_key=GEMINI_API_KEY)


def is_prompt_safe(prompt: str) -> bool:
    """
    Basic filter to avoid generating harmful or restricted content.
    Extend this list based on your organization's content policy.
    """
    forbidden_keywords = [
        "violence", "weapon", "gun", "blood", "nude", "porn", "drugs", "hate", "racism", "sex",
        "terror", "bomb", "abuse", "kill", "death", "suicide", "self-harm", "hate speech"
    ]

    pattern = re.compile("|".join(forbidden_keywords), re.IGNORECASE)
    return not bool(pattern.search(prompt))


def generate_image(prompt: str):
    if not is_prompt_safe(prompt):
        return None, "⚠️ Your prompt contains restricted or unsafe content."

    try:
        result = client.models.generate_images(
            model="models/imagen-4.0-generate-001",
            prompt=prompt,
            config={
                "number_of_images": 1,
                "output_mime_type": "image/png",
                "aspect_ratio": "1:1",
                "image_size": "1K",
            },
        )

        if not result.generated_images:
            return None, "No image was generated."

        image = result.generated_images[0].image
        return image, None

    except Exception as e:
        return None, f"Error during image generation: {str(e)}"




def main():
    st.set_page_config(page_title="Safe AI Image Generator", layout="centered")

    st.title("🖼️ Safe AI Image Generator")

    st.write(
        "Enter a description to generate a safe and responsible AI image using Gemini 2.0 Flash.\n\n"
        "Examples: 'A serene sunset over a mountain lake', "
        "'A futuristic city skyline at night'"
    )

    st.info("This app uses Gemini 2.0 Flash Preview for image generation with streaming response.")

    with st.form(key="image_gen_form"):
        prompt = st.text_area(
            "Image Description:",
            height=120,
            placeholder="Describe the image you want to generate... Be specific for better results!"
        )

        submit = st.form_submit_button("Generate Image")

        if submit:
            if not prompt.strip():
                st.warning("⚠️ Please enter an image description.")
            else:
                with st.spinner("Generating image... This may take a few moments."):
                
                    image, error = generate_image(prompt.strip())

                if error:
                    st.error(error)
                elif image:
                    st.image(image, caption="Generated Image", use_container_width=True)
                    st.session_state.generated_image = image
                else:
                    st.error("Failed to generate image. Please try again with a different prompt.")

    # Download button outside the form
    if hasattr(st.session_state, "generated_image") and st.session_state.generated_image:
        buf = BytesIO()
        st.session_state.generated_image.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="⬇️ Download Generated Image",
            data=byte_im,
            file_name="ai_generated_image.png",
            mime="image/png",
            help="Click to download the generated image"
        )


if __name__ == "__main__":
    main()