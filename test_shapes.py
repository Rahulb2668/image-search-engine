import torch
from transformers import AutoModel
from PIL import Image
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(
    "jinaai/jina-clip-v2",
    trust_remote_code=True
).to(device)

text_emb = model.encode_text("dog")
print("text shape:", text_emb.shape)

img = Image.new('RGB', (224, 224), color = 'red')
img_emb = model.encode_image(img)
print("img shape:", img_emb.shape)
