from PIL import Image, ImageOps


def fit_rgb(image):
    return ImageOps.fit(
        ImageOps.exif_transpose(image).convert("RGB"), (224, 224), Image.Resampling.LANCZOS
    )
