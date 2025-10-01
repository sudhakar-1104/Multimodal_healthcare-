import os
# argparse is no longer needed for automatic ingestion, but we'll remove it below
from app import ingest_file # Import the full pipeline function

def find_files_in_data(root_dir="data"):
    """
    Recursively finds all files in the specified root directory (data), 
    excluding directories and common system files.
    """
    file_paths = []
    # os.walk traverses the directory tree
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            # Exclude common system or temp files
            if filename.startswith('.') or filename.endswith('~') or filename == 'desktop.ini':
                continue
            
            # Construct the full, relative file path
            full_path = os.path.join(dirpath, filename)
            file_paths.append(full_path)
    return file_paths

def main():
    """
    Main function to ingest all data files automatically.
    """
    # Define the root directory for your data
    data_root_dir = "data" 
    
    if not os.path.isdir(data_root_dir):
        print(f"❌ Error: Data directory '{data_root_dir}' not found. Please create it.")
        return

    print(f"🚀 Starting automatic multimodal ingestion from '{data_root_dir}'...")
    
    # 1. Find all files
    files_to_ingest = find_files_in_data(data_root_dir)

    if not files_to_ingest:
        print(f"⚠️ No files found in '{data_root_dir}' to ingest.")
        return

    # 2. Ingest each file
    total_ingested = 0
    total_files = len(files_to_ingest)
    
    print(f"Found {total_files} potential files. Starting pipeline...")

    for i, file_path in enumerate(files_to_ingest):
        print(f"\n--- [{i+1}/{total_files}] Processing: {file_path} ---")
        try:
            # Pass only the file_path. 
            # The 'app.py' function 'preprocess_file' will automatically 
            # detect the file type (image, text, audio) based on its MIME type.
            ingest_file(file_path)
            total_ingested += 1
            
        except ValueError as e:
            # Catches errors like 'Could not detect file type' or 'Unsupported file type'
            print(f"❌ Skipping {file_path}. Error: {e}")
        except Exception as e:
            # Catches other unexpected errors (e.g., failed embedding, Qdrant error)
            print(f"🛑 An unexpected error occurred while processing {file_path}: {e}")

    print("\n" + "=" * 50)
    print(f"🎉 Ingestion Complete: Successfully processed {total_ingested} of {total_files} files.")
    print("=" * 50)


if __name__ == "__main__":
    main()