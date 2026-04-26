from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
import io
from infer import (
    classifier_vit,
    classifier_resnet_50,
    classifier_resnet_34
)

app = FastAPI(title="Image Classification API")


# helper function
async def process_image(file: UploadFile):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        return image
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# format prediction
def format_prediction(preds):
    return {
        "label": preds[0]["label"],
        "confidence": round(preds[0]["score"], 4)
    }


# ViT endpoint
@app.post("/vit")
async def predict_vit(file: UploadFile = File(...)):
    image = await process_image(file)
    preds = classifier_vit(image, top_k=1)

    return {
        "model": "vit",
        "prediction": format_prediction(preds)
    }


# ResNet-50 endpoint
@app.post("/resnet_50")
async def predict_resnet50(file: UploadFile = File(...)):
    image = await process_image(file)
    preds = classifier_resnet_50(image, top_k=1)

    return {
        "model": "resnet_50",
        "prediction": format_prediction(preds)
    }


# ResNet-34 endpoint
@app.post("/resnet_34")
async def predict_resnet34(file: UploadFile = File(...)):
    image = await process_image(file)
    preds = classifier_resnet_34(image, top_k=1)

    return {
        "model": "resnet_34",
        "prediction": format_prediction(preds)
    }