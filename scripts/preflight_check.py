import importlib
import sys


REQUIRED = [
    "torch",
    "torchvision",
    "tqdm",
    "einops",
    "boto3",
    "botocore",
    "PIL",
    "cv2",
    "open_clip",
    "ftfy",
    "regex",
    "timm",
    "huggingface_hub",
    "safetensors",
]


def main() -> int:
    missing = []
    for mod in REQUIRED:
        try:
            importlib.import_module(mod)
        except Exception as e:
            missing.append((mod, str(e)))
    if missing:
        print("Missing or broken dependencies:")
        for mod, err in missing:
            print(f" - {mod}: {err}")
        print("\nInstall with: pip install -r /home/ec2-user/ssl_training/requirements.txt")
        return 1
    print("All required dependencies are available.")
    return 0


if __name__ == "__main__":
    sys.exit(main())






