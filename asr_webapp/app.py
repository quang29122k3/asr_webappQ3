#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import time
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import librosa
import onnxruntime as ort
import unicodedata

# Import functions from your existing ASR code
from asr_dpu import (
    LABELS, BLANK_ID, u_nfc, make_logmel, ctc_decode_like_old,
    prepare_input_tensor, normalize_output_logits, create_vitisai_session
)

app = Flask(__name__)
CORS(app)

class ASRProcessor:
    def __init__(self, model_path='quan_quartz.onnx', vaip_config='/usr/bin/vaip_config.json'):
        self.model_path = model_path
        self.vaip_config = vaip_config
        self.session = None
        self.input_name = None
        self.load_model()
        
    def load_model(self):
        try:
            self.session = create_vitisai_session(self.model_path, self.vaip_config)
            inputs = self.session.get_inputs()
            self.input_name = inputs[0].name if inputs else 'input'
            print(f"✓ ASR Model loaded successfully. Input: {self.input_name}")
        except Exception as e:
            print(f"✗ Failed to load ASR model: {e}")
            self.session = None
    
    def process_audio(self, wav_file):
        if not self.session:
            return {"error": "Model not loaded"}
        
        try:
            # Create log-mel spectrogram
            mel = make_logmel(wav_file, target_sr=16000, n_mels=64)
            x = prepare_input_tensor(mel, 'NCT')
            
            # Run inference
            start_time = time.time()
            output = self.session.run(None, {self.input_name: x})[0]
            inference_time = time.time() - start_time
            
            # Decode CTC output
            logits = normalize_output_logits(output)
            text_raw = u_nfc(ctc_decode_like_old(logits, labels=LABELS))
            text_final = u_nfc(text_raw.upper())
            
            # Calculate audio duration
            audio_duration = mel.shape[2] * 0.01  # hop_ms = 0.01
            rtf = inference_time / audio_duration if audio_duration > 0 else 0
            
            return {
                "text": text_final,
                "inference_time": f"{inference_time:.3f}s",
                "audio_duration": f"{audio_duration:.3f}s",
                "rtf": f"{rtf:.3f}",
                "processing_speed": f"{1/rtf:.2f}x" if rtf > 0 else "N/A"
            }
            
        except Exception as e:
            return {"error": f"Processing failed: {str(e)}"}

# Global ASR processor
asr_processor = ASRProcessor()

def check_audio_device():
    """Check if audio recording device is available"""
    try:
        # Try to list audio devices
        result = subprocess.run(['arecord', '-l'], 
                              capture_output=True, text=True, timeout=5)
        return result.returncode == 0 and 'card' in result.stdout.lower()
    except Exception:
        return False

def record_audio(duration=5, sample_rate=16000, output_file="recorded_audio.wav"):
    """Record audio using arecord (ALSA)"""
    try:
        # Ưu tiên: USB Audio > Intel PCH > default
        device_priority = [
            'plughw:1,0',  # USB Audio
            'plughw:2,0',  # Intel PCH
            'default'      # System default
        ]
        
        # Test từng device để tìm device hoạt động
        working_device = None
        for test_device in device_priority:
            test_cmd = ['arecord', '-D', test_device, '-d', '1', '-f', 'S16_LE', 
                       '-r', str(sample_rate), '-c', '1', '/dev/null']
            try:
                result = subprocess.run(test_cmd, capture_output=True, 
                                      timeout=3, text=True)
                if result.returncode == 0:
                    working_device = test_device
                    print(f"✓ Selected audio device: {working_device}")
                    break
            except:
                continue
        
        if not working_device:
            working_device = 'default'
            print("⚠️  Using default device as fallback")
        
        cmd = [
            'arecord',
            '-D','plughw:1,0',
            '-f', 'S16_LE',
            '-r', str(sample_rate),
            '-c', '1',
            '-d', str(duration),
            output_file
        ]
        
        print(f"Recording {duration}s of audio...")
        print(f"Command: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, capture_output=True, text=True, 
                              timeout=duration+10)
        
        if result.returncode == 0:
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                expected_size = sample_rate * duration * 2  # 16-bit = 2 bytes per sample
                
                print(f"✓ Audio recorded: {output_file}")
                print(f"  File size: {file_size:,} bytes")
                print(f"  Expected: ~{expected_size:,} bytes")
                print(f"  Duration ratio: {file_size/expected_size*100:.1f}%")
                
                # Verify with librosa
                try:
                    y, sr = librosa.load(output_file, sr=None)
                    actual_duration = len(y) / sr
                    print(f"  Actual audio duration: {actual_duration:.2f}s")
                    
                    if actual_duration < duration * 0.8:  # Less than 80% expected
                        print(f"⚠️  WARNING: Audio is shorter than expected!")
                        return False
                        
                except Exception as e:
                    print(f"  Could not verify with librosa: {e}")
                
                return True
            else:
                print(f"✗ Output file not created")
                return False
        else:
            print(f"✗ Recording failed (exit code {result.returncode}):")
            print(f"  stderr: {result.stderr}")
            print(f"  stdout: {result.stdout}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"✗ Recording timeout after {duration+10}s")
        return False
    except Exception as e:
        print(f"✗ Recording error: {e}")
        import traceback
        traceback.print_exc()
        return False

def find_test_audio():
    """Find test audio file in common locations"""
    test_files = [
        'test.wav',
        './test.wav', 
        './test/test.wav',
        './audio/test.wav',
        '/home/root/test.wav',
        '/tmp/test.wav'
    ]
    
    for test_file in test_files:
        if os.path.exists(test_file):
            print(f"✓ Found test audio: {test_file}")
            return test_file
    
    return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/record', methods=['POST'])
def record_and_process():
    try:
        # Create temporary file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        wav_file = f"/home/petalinux/asr_webappQ3/asr_webapp/file_audio/recording_{timestamp}.wav"
        
        # Check if microphone is available
        has_mic = check_audio_device()
        
        if has_mic:
            # Try recording from microphone
            if record_audio(duration=5, output_file=wav_file):
                print("✓ Using microphone recording")
                source = "microphone"
            else:
                # Recording failed, fallback to test file
                test_file = find_test_audio()
                if test_file:
                    wav_file = test_file
                    print(f"✓ Fallback to test audio: {test_file}")
                    source = f"test_file ({os.path.basename(test_file)})"
                else:
                    return jsonify({"error": "No microphone and no test.wav file found"})
        else:
            # No microphone detected, use test file
            test_file = find_test_audio()
            if test_file:
                wav_file = test_file
                print(f"✓ No microphone detected, using test audio: {test_file}")
                source = f"test_file ({os.path.basename(test_file)})"
            else:
                return jsonify({
                    "error": "No microphone detected and no test.wav file found. Please connect a microphone or provide a test.wav file."
                })
        
        # Check if file exists
        if not os.path.exists(wav_file):
            return jsonify({"error": "Audio file not found"})
        
        # Process with ASR
        result = asr_processor.process_audio(wav_file)
        
        # Add source information
        result["audio_source"] = source
                
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"})

@app.route('/status')
def status():
    has_mic = check_audio_device()
    test_file = find_test_audio()
    
    return jsonify({
        "model_loaded": asr_processor.session is not None,
        "model_path": asr_processor.model_path,
        "input_name": asr_processor.input_name,
        "has_microphone": has_mic,
        "has_test_file": test_file is not None,
        "test_file_path": test_file,
        "audio_mode": "microphone" if has_mic else ("test_file" if test_file else "none")
    })

@app.route('/test-info')
def test_info():
    """Get information about available audio sources"""
    has_mic = check_audio_device()
    test_file = find_test_audio()
    
    info = {
        "microphone_available": has_mic,
        "test_file_available": test_file is not None,
        "test_file_path": test_file,
        "recommended_action": ""
    }
    
    if has_mic:
        info["recommended_action"] = "Microphone detected. Will record live audio."
    elif test_file:
        info["recommended_action"] = f"No microphone. Will use test file: {os.path.basename(test_file)}"
    else:
        info["recommended_action"] = "No audio source available. Please connect microphone or add test.wav file."
    
    return jsonify(info)

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = Path('templates')
    templates_dir.mkdir(exist_ok=True)
    
    print("Starting ASR Web Server on KV260...")
    
    # Check audio setup
    has_mic = check_audio_device()
    test_file = find_test_audio()
    
    if has_mic:
        print("✓ Microphone detected - will record live audio")
    elif test_file:
        print(f"⚠️  No microphone detected - will use test file: {test_file}")
    else:
        print("⚠️  No microphone or test.wav file found")
        print("   Please either:")
        print("   1. Connect a microphone/audio device, or")
        print("   2. Place a test.wav file in current directory")
    
    print("Access the interface at: http://<kv260-ip>:5000")
    
    # Run Flask server
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)