import os
import uuid
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


COLLECTION_NAME = "images"
DATASET_PATH = "dataset"
DB_PATH = "image_store"


print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())



device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = AutoModel.from_pretrained(
    "jinaai/jina-clip-v2",
    trust_remote_code=True
).to(device)


client = QdrantClient(path=DB_PATH)


collections = client.get_collections().collections
collection_names = [c.name for c in collections]


if COLLECTION_NAME not in collection_names:
    print(" Creating collection and indexing images...")

    image_paths = [
        os.path.join(DATASET_PATH, f)
        for f in os.listdir(DATASET_PATH)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    embeddings = []
    successful_paths = []

    for path in image_paths:
        try:
            image = Image.open(path).convert("RGB")

            emb = model.encode_image(image)          
            emb = torch.tensor(emb)                 
            emb = F.normalize(emb, p=2, dim=-1)      
            embeddings.append(emb.numpy())          
            successful_paths.append(path)

            print(f"Indexed: {path}")

        except Exception as e:
            print(f"Error processing {path}: {e}")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={
                    "path": path,
                    "tags": os.path.splitext(os.path.basename(path))[0].replace("_", " ").replace("-", " ")
                }
            )
            for emb, path in zip(embeddings, successful_paths)
        ]
    )

    print("Indexing complete!")

else:
    print("Collection already exists. Skipping indexing.")

while True:
    search_query = input("\nEnter search query (or 'exit'): ")

    if search_query.lower() == "exit":
        break

    query_emb = model.encode_text(search_query)  
    query_emb = torch.tensor(query_emb)
    query_emb = F.normalize(query_emb, p=2, dim=-1)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
       query=query_emb.numpy().tolist(),
        limit=5,
        with_payload=True
    ).points

    print("\n Results:")
    for r in results:
        if r.payload:
            print(f"Score: {r.score:.4f} - {r.payload['path']}")
        else:
            print(f"Score: {r.score:.4f} - No payload")