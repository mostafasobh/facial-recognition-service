# DeepFace Embedding Service

HTTP service that receives an image and returns a facial embedding using ArcFace.

## Endpoints

POST /embed
- multipart/form-data
- field: file (image)

GET /health
