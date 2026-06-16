import os
import time
import numpy as np
import sounddevice as sd
import librosa
import json

# Phase 3 (Upgraded): The Expanded Songbook Repertoire
def get_chord_templates():
    # The 12 indices map to: [C, C#, D, D#, E, F, F#, G, G#, A, A#, B]
    return {
        # --- MAJOR CHORDS ---
        "C Major":  np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]),
        "C# Major": np.array([0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]),
        "D Major":  np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0]),
        "D# Major": np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]),
        "E Major":  np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1]),
        "F Major":  np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
        "F# Major": np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]),
        "G Major":  np.array([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]),
        "G# Major": np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0]),
        "A Major":  np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]),
        "A# Major": np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        "B Major":  np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1]),

        # --- MINOR CHORDS ---
        "C Minor":  np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]),
        "C# Minor": np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
        "D Minor":  np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
        "D# Minor": np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0]),
        "E Minor":  np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1]),
        "F Minor":  np.array([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]),
        "F# Minor": np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0]),
        "G Minor":  np.array([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0]),
        "G# Minor": np.array([0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1]),
        "A Minor":  np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]),
        "A# Minor": np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        "B Minor":  np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    }

# Phase 4: Cosine Similarity Classifier
def identify_chord(live_features, templates):
    best_match = "Noise / Silence"
    highest_score = 0.0
    
    # Noise threshold: if total energy is too low, don't classify
    if np.sum(live_features) < 4.0:
        return "Silence", 0.0

    for chord_name, template_vector in templates.items():
        dot_product = np.dot(live_features, template_vector)
        magnitude = np.linalg.norm(live_features) * np.linalg.norm(template_vector)
        
        if magnitude > 0:
            score = dot_product / magnitude
            if score > highest_score:
                highest_score = score
                best_match = chord_name
                
    # Threshold to eliminate weak random guesses
    if highest_score < 0.60:
        return "Unknown Chord", highest_score
        
    return best_match, highest_score

def clear_console():
    # Clears terminal window cleanly for a smooth visualization feel
    os.system('cls' if os.name == 'nt' else 'clear')

# Phase 1 & 5 (Combined): The Infinite Live Stream Loop
def live_prediction_loop():
    # 0.8 seconds is the sweet spot: fast updates without losing bass frequencies
    duration = 0.8  
    sample_rate = 22050
    templates = get_chord_templates()
    
    clear_console()
    print("=========================================")
    print("      LIVE GUITAR CHORD RECOGNIZER       ")
    print("   Strum away! Press Ctrl+C to exit.    ")
    print("=========================================\n")
    
    try:
        while True:
            # Capture a quick audio snapshot
            audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
            sd.wait()
            audio_flat = audio.flatten()
            
            # Phase 2: Compute Chroma Vector
            chroma = librosa.feature.chroma_stft(y=audio_flat, sr=sample_rate, n_fft=2048)
            chroma_mean = np.mean(chroma, axis=1)
            
            # Classify
            chord, confidence = identify_chord(chroma_mean, templates)

            # The Bridge: Write out to a JSON file for the frontend to read
            with open("current_chord.json", "w") as f:
                json.dump({"chord": chord, "confidence": float(confidence)}, f)
            
            # Print update using carriage return to keep terminal completely clean
            clear_console()
            print("=========================================")
            print("      LIVE GUITAR CHORD RECOGNIZER       ")
            print("=========================================\n")
            
            if chord in ["Silence", "Unknown Chord"]:
                print(f" Status: Listening... [{chord}]")
            else:
                # Generate a simple text-based visual loading bar for confidence
                bar_length = int(confidence * 20)
                visual_bar = "█" * bar_length + "░" * (20 - bar_length)
                print(f" Detected Chord :  {chord}")
                print(f" Match Strength:  [{visual_bar}] {confidence*100:.1f}%")
                
            print("\n=========================================")
            
            # Tiny nap for CPU stabilization
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("\n\nEngine stopped safely. Keep practicing!")

if __name__ == "__main__":
    live_prediction_loop()