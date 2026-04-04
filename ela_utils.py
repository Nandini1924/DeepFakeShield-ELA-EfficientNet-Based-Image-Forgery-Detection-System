from PIL import Image, ImageChops, ImageEnhance
import os


def convert_to_ela_image(in_path, out_path, quality=90):
    image = Image.open(in_path).convert("RGB")

    # Save temporary JPEG
    temp_path = out_path + "_temp.jpg"
    image.save(temp_path, "JPEG", quality=quality)

    temp_image = Image.open(temp_path)
    ela_image = ImageChops.difference(image, temp_image)

    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])

    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

    ela_image.save(out_path)

    os.remove(temp_path)