from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

client = QdrantClient(":memory:")
client.recreate_collection(
    collection_name="test",
    vectors_config=VectorParams(size=2, distance=Distance.COSINE),
)

client.upsert(
    collection_name="test",
    points=[
        PointStruct(id=1, vector=[0.5, 0.5], payload={"student_id": 1}),
        PointStruct(id=2, vector=[0.9, 0.1], payload={"student_id": 2}),
    ]
)

print("Querying...")
res = client.query_points(
    collection_name="test",
    query=[0.5, 0.5],
    limit=2
)
print("Response:", res)
if hasattr(res, 'points'):
    print("Points:", res.points)
    print("Point 0 score:", res.points[0].score)
    print("Point 0 payload:", res.points[0].payload)
else:
    print("No points attribute.")
