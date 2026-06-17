import os
import time
import numpy as np
import sounddevice as sd
import librosa
import json
import random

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
import random
import time

def live_prediction_loop():
    duration = 0.8  
    sample_rate = 22050
    templates = get_chord_templates()
    available_chords = list(templates.keys())
    
    # --- GAME STATE VARIABLES ---
    score = 0
    target_chord = random.choice(available_chords)
    time_limit = 5.0  # You have 5 seconds to hit the chord
    round_start_time = time.time()
    
    clear_console()
    print("=========================================")
    print("        GUITAR HERO: LEARNING MODE       ")
    print("=========================================\n")
    
    try:
        while True:
            # 1. Capture & Process Audio
            audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
            sd.wait()
            chroma = librosa.feature.chroma_stft(y=audio.flatten(), sr=sample_rate, n_fft=2048)
            chroma_mean = np.mean(chroma, axis=1)
            
            # 2. Classify (Make sure your threshold is around 0.60)
            live_chord, confidence = identify_chord(chroma_mean, templates)
            
            # 3. GAME LOGIC: Time check
            elapsed_time = time.time() - round_start_time
            time_remaining = max(0, time_limit - elapsed_time)
            
            if time_remaining <= 0:
                # Time's up! Missed chord. 0 points. Pick a new one.
                target_chord = random.choice(available_chords)
                round_start_time = time.time()
                time_remaining = time_limit
            
            # 4. GAME LOGIC: Scoring
            elif live_chord == target_chord:
                # Hit! Faster time = more points. Max 100 per chord.
                points_awarded = int((time_remaining / time_limit) * 100)
                score += max(10, points_awarded) # At least 10 points for a correct hit
                
                # Pick a new target
                target_chord = random.choice(available_chords)
                round_start_time = time.time()
                time_remaining = time_limit

            # 5. The Bridge: Export the full game state
            game_state = {
                "target_chord": target_chord,
                "live_chord": live_chord,
                "confidence": float(confidence),
                "score": score,
                "time_remaining": round(time_remaining, 1)
            }
            
            with open("current_chord.json", "w") as f:
                json.dump(game_state, f)
            
            # Terminal Output (optional, since UI is better)
            clear_console()
            print(f" TARGET : {target_chord}  |  TIME: {time_remaining:.1f}s")
            print(f" PLAYING: {live_chord} [{confidence*100:.0f}%]")
            print(f" SCORE  : {score}")
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("\n\nGame Over! Keep practicing!")
if __name__ == "__main__":
    live_prediction_loop()