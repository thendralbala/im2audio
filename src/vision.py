from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "Salesforce/blip-image-captioning-large"

print(f"Loading BLIP model ({MODEL_ID}) on {DEVICE}...")

processor = BlipProcessor.from_pretrained(MODEL_ID)
model = BlipForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE)

def get_caption(image_path):
    """
    Takes an image path, converts it to RGB and generates a text caption
    """

    try:
        raw_image = Image.open(image_path).convert('RGB')

        # move inputs to the same device as model
        inputs = processor(raw_image, return_tensors="pt").to(DEVICE)
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens = True)

        return caption
    
    except Exception as e:
        return f"Error processing image: {str(e)}"
    
if __name__ == "__main__":
    test_image = "test.jpg"
    
    try:
        print("Generated Caption:", get_caption(test_image))
    except Exception as e:
        print("Error loading image:", str(e))