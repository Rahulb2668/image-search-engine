import os
import uuid
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
from flask import Flask, render_template, request, flash

app = Flask(__name__, static_folder="dataset", static_url_path="/dataset")
app.secret_key = "super-secret-key"

COLLECTION_NAME = "images"
DATASET_PATH = "dataset"
DB_PATH = "image_store"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModel.from_pretrained(
    "jinaai/jina-clip-v2",
    trust_remote_code=True
).to(device)

client = QdrantClient(path=DB_PATH)


@app.route("/")
def index():
    return render_template('index.html')


@app.route("/upload_image", methods=["POST"])
def upload_image():
    file = request.files['image_file']
    tags = request.form.get('image_tag', '')

    if not file or not file.filename:
        return {'status': 'error', 'message': 'No file provided'}, 400

    image_path = os.path.join(DATASET_PATH, file.filename)
    file.save(image_path)

    try:
        image = Image.open(image_path).convert("RGB")
        emb = model.encode_image(image)
        emb = torch.tensor(emb)
        emb = F.normalize(emb, p=2, dim=-1)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=emb.numpy().tolist(),
                    payload={"path": image_path, 'tags': tags}
                )
            ]
        )
        return {'status': 'success', 'message': 'Image uploaded successfully'}

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return {'status': 'error', 'message': str(e)}, 500


@app.route("/search_query", methods=["POST"])
def search_query():
    query = request.form.get('search_query', '')

    if not query:
        return render_template("index.html", results=[])

    query_emb = model.encode_text(query)
    query_emb = torch.tensor(query_emb)
    query_emb = F.normalize(query_emb, p=2, dim=-1)

    tag_filter = Filter(must=[FieldCondition(
        key='tags', match=MatchValue(value=query)
    )])

    # First try to find by exact tag Match
    tag_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_emb.numpy().tolist(),
        limit=5,
        score_threshold=0.15,
        with_payload=True,
        query_filter=tag_filter
    ).points

    remaining = max(0, 5 - len(tag_results))

    if remaining > 0:
        # Fallback to pure semantic search for the remaining slots
        semantic_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_emb.numpy().tolist(),
            limit=remaining,
            score_threshold=0.15,
            with_payload=True
        ).points
    else:
        semantic_results = []

    final_results = list(tag_results)
    tag_ids = {r.id for r in tag_results}
    for r in semantic_results:
        if r.id not in tag_ids:
            final_results.append(r)

    paths = [
        r.payload['path']
        for r in final_results
        if r.payload is not None and 'path' in r.payload
    ]

    return render_template("index.html", results=paths)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False) 