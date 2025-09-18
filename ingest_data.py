import argparse
import os
from app import ingest_file

def main():
    parser = argparse.ArgumentParser(description="Ingest a single file into the multimodal pipeline.")
    parser.add_argument("file_path", type=str, help="Path to the file to ingest (e.g., data/images/image1.jpg)")
    parser.add_argument("data_type", type=str, choices=["text", "audio", "image"], help="Type of data being ingested")

    args = parser.parse_args()
    
    if not os.path.exists(args.file_path):
        print(f"❌ Error: File not found at '{args.file_path}'")
        return

    ingest_file(args.file_path, args.data_type)


if __name__ == "__main__":
    main()