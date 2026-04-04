from ela_utils import generate_ela_dataset

if __name__ == "__main__":
    generate_ela_dataset(
        input_root="data/CASIA2",
        output_root="ela_images",
        quality=90
    )