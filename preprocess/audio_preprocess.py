import requests
import time
import torchaudio
import noisereduce as nr
import torch
import tempfile
import os

from preprocess.text_preprocess import clean_text

ASSEMBLY_API = "3707ecc48b4d4e8c9726ccbf67b9b183"  # Use a global variable for your API key

def denoise_audio(path: str):
    """
    Apply noise reduction to audio before transcription.
    """
    try:
        # torchaudio.load returns a tensor
        waveform, sr = torchaudio.load(path)
        
        # Convert the tensor to a numpy array for noisereduce
        # Ensure it's a 1D array for single-channel audio
        y_numpy = waveform.mean(dim=0).numpy() if waveform.ndim > 1 else waveform.numpy().squeeze()
        
        reduced = nr.reduce_noise(y=y_numpy, sr=sr)
        
        # FIX: Convert the denoised numpy array back to a PyTorch tensor
        return torch.from_numpy(reduced).unsqueeze(0), sr
    except Exception as e:
        raise RuntimeError(f"❌ Denoising failed: {e}")

def transcribe_audio(path: str):
    """
    Upload and transcribe audio using AssemblyAI.
    Returns raw transcript text.
    """
    if ASSEMBLY_API == "YOUR_API_KEY_HERE" or not ASSEMBLY_API:
        raise ValueError("Please set your AssemblyAI API key.")
        
    headers = {"authorization": ASSEMBLY_API}
    
    # Upload file
    try:
        with open(path, "rb") as f:
            upload_res = requests.post(
                "https://api.assemblyai.com/v2/upload", headers=headers, data=f
            )
        upload_res.raise_for_status()
        audio_url = upload_res.json()["upload_url"]
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"❌ Failed to upload audio to AssemblyAI: {e}")

    # Request transcription
    try:
        json_data = {"audio_url": audio_url}
        trans_res = requests.post(
            "https://api.assemblyai.com/v2/transcript", json=json_data, headers=headers
        )
        trans_res.raise_for_status()
        transcript_id = trans_res.json()["id"]
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"❌ Failed to start transcription: {e}")

    # Poll for completion
    while True:
        try:
            status_res = requests.get(
                f"https://api.assemblyai.com/v2/transcript/{transcript_id}", headers=headers
            ).json()
            if status_res["status"] == "completed":
                return status_res["text"]
            elif status_res["status"] == "error":
                raise RuntimeError(status_res["error"])
            time.sleep(3)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"❌ Failed to poll transcription status: {e}")

def preprocess_audio(path: str):
    """
    Full pipeline:
    - Noise reduction
    - Transcription (AssemblyAI)
    - Healthcare text preprocessing
    """
    print(f"🔄 Starting audio processing for {path}...")
    
    # Use a temporary file to save the cleaned audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        clean_path = temp_file.name

    try:
        # Step 1: Denoise audio. The function now returns a tensor.
        denoised_tensor, sr = denoise_audio(path)
        
        # Step 2: Save the cleaned audio to the temporary file
        torchaudio.save(clean_path, denoised_tensor, sr)
        
        # Step 3: Transcribe the cleaned audio
        transcript = transcribe_audio(clean_path)
        
        # Step 4: Preprocess transcript text
        processed_text = clean_text(transcript)
        
        print("✅ Audio processing complete.")
        return processed_text

    finally:
        # Ensure the temporary file is deleted
        if os.path.exists(clean_path):
            os.remove(clean_path)