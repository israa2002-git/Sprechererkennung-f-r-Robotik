import argparse
import json
from typing import List, Dict, Set, Tuple

def load_events(file_path: str, key: str) -> List[dict]:
    """Lädt die Event-Liste aus einer JSON-Datei."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f).get(key, [])
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        exit(1)

def get_max_duration_ms(events_a: List[dict], events_b: List[dict]) -> int:
    """Findet den spätesten Zeitstempel in beiden Listen."""
    all_events = events_a + events_b
    return max([e.get("end_ms", 0) for e in all_events], default=0)

def build_timeline(events: List[dict], num_segments: int, segment_length: int, label_key: str) -> List[Set]:
    """
    Datenorientiertes Design: Erstellt ein flaches 1D-Array.
    Jeder Index repräsentiert ein Zeitfenster (z.B. 100ms) und hält ein Set der aktiven Labels/IDs.
    Vorteil: Extrem schneller O(1) Index-Zugriff und exzellente Cache-Locality (im Gegensatz zu Dicts).
    """
    timeline = [set() for _ in range(num_segments)]
    
    for event in events:
        if not event.get("onscreen", True):
            continue
            
        start_idx = event["start_ms"] // segment_length
        end_idx = (event["end_ms"] + segment_length - 1) // segment_length
        
        # Clip ans Array-Ende zur Sicherheit
        end_idx = min(end_idx, num_segments)
        
        label = event[label_key]
        for i in range(start_idx, end_idx):
            timeline[i].add(label)
            
    return timeline

def map_predictions_to_ground_truth(
    timeline_valid: List[Set[str]], 
    timeline_pred: List[Set[int]]
) -> Dict[int, str]:
    """
    Ordnet vorhergesagte Face-IDs den echten Sprecher-Labels zu (Tolerant N:1 Mutex).
    """
    num_segments = len(timeline_valid)
    
    # 1. Zähle Überlappungen
    overlap_counts: Dict[int, Dict[str, int]] = {}
    
    for i in range(num_segments):
        for p_id in timeline_pred[i]:
            if p_id not in overlap_counts:
                overlap_counts[p_id] = {}
            for v_label in timeline_valid[i]:
                overlap_counts[p_id][v_label] = overlap_counts[p_id].get(v_label, 0) + 1

    # 2. Sortiere Kandidaten nach Überlappungsdauer (längste zuerst)
    candidates: List[Tuple[int, int, str]] = []
    for p_id, v_dict in overlap_counts.items():
        for v_label, frames in v_dict.items():
            candidates.append((frames, p_id, v_label))
            
    candidates.sort(reverse=True, key=lambda x: x[0])

    # 3. Zuweisung mit Tolerant Mutex
    speaker_mapping: Dict[int, str] = {}
    claimed_frames: Dict[str, Set[int]] = {}
    
    # Hilfsfunktion: Hole alle Array-Indizes (Frames), in denen eine ID vorkommt
    def get_frames_for_id(target_id: int) -> Set[int]:
        return {i for i, p_ids in enumerate(timeline_pred) if target_id in p_ids}

    for _, p_id, v_label in candidates:
        if p_id in speaker_mapping:
            continue
            
        if v_label not in claimed_frames:
            claimed_frames[v_label] = set()

        pred_frames = get_frames_for_id(p_id)
        conflict_frames = pred_frames.intersection(claimed_frames[v_label])
        
        # Toleranz: Zuweisung erlauben, wenn weniger als 50% der eigenen Frames im Konflikt stehen
        if len(conflict_frames) < 0.5 * len(pred_frames):
            speaker_mapping[p_id] = v_label
            claimed_frames[v_label].update(pred_frames)

    return speaker_mapping

def evaluate_metrics(
    timeline_valid: List[Set[str]], 
    timeline_pred: List[Set[int]], 
    speaker_mapping: Dict[int, str],
    segment_length: int
) -> dict:
    """
    Berechnet die Metriken mittels Mengenlehre (Set Operations) über alle Frames.
    """
    metrics = {
        "total_valid_speech": 0, "correct": 0, "confusion": 0, "missed": 0, "false_alarm": 0
    }
    
    for i in range(len(timeline_valid)):
        valid_labels = timeline_valid[i]
        
        # Übersetze IDs zu Ground-Truth Labels
        mapped_pred_labels = set()
        for p_id in timeline_pred[i]:
            if p_id in speaker_mapping:
                mapped_pred_labels.add(speaker_mapping[p_id])
            else:
                mapped_pred_labels.add(f"Unmapped_{p_id}")

        metrics["total_valid_speech"] += len(valid_labels)
        
        # Set Operations für Diarization Logic
        correct_matches = valid_labels.intersection(mapped_pred_labels)
        missed = valid_labels - mapped_pred_labels
        false_alarms = mapped_pred_labels - valid_labels
        
        metrics["correct"] += len(correct_matches)
        
        # Confusion: Minimum aus verpassten und fälschlich erkannten Sprechern
        confusion_count = min(len(missed), len(false_alarms))
        metrics["confusion"] += confusion_count
        
        # Die übrig gebliebenen Misses/False Alarms
        pure_missed_count = len(missed) - confusion_count
        pure_fa_count = len(false_alarms) - confusion_count

        metrics["missed"] += pure_missed_count
        metrics["false_alarm"] += pure_fa_count

    # Frames zu Millisekunden konvertieren
    for k in metrics:
        metrics[k] *= segment_length

    # Diarization Error Rate berechnen
    der = 0.0
    speech_detection_rate = 0.0
    if metrics["total_valid_speech"] > 0:
        der = (metrics["confusion"] + metrics["missed"] + metrics["false_alarm"]) / metrics["total_valid_speech"]
        speech_detection_rate = metrics["correct"] / metrics["total_valid_speech"]
        
    metrics["der"] = der
    metrics["speech_detection_rate"] = speech_detection_rate
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate speaker diarization")
    parser.add_argument("--validation", required=True, help="Path to the validation JSON file")
    parser.add_argument("--prediction", required=True, help="Path to the prediction JSON file")
    parser.add_argument("--segment-length", type=int, default=100, help="Segment length in ms")
    args = parser.parse_args()

    # 1. Load Data
    val_events = load_events(args.validation, "speaking_events")
    pred_events = load_events(args.prediction, "prediction_events")

    # 2. Setup Timelines (1D Arrays)
    duration_ms = get_max_duration_ms(val_events, pred_events)
    num_segments = (duration_ms // args.segment_length) + 1

    tl_valid = build_timeline(val_events, num_segments, args.segment_length, "speaker_label")
    tl_pred = build_timeline(pred_events, num_segments, args.segment_length, "face_id")

    # 3. Process
    mapping = map_predictions_to_ground_truth(tl_valid, tl_pred)
    metrics = evaluate_metrics(tl_valid, tl_pred, mapping, args.segment_length)

    # 4. Report
    print(f"Speaker Mapping: {mapping}\n")
    print("--- Evaluation Report ---")
    print(f"Video Duration:       {duration_ms / 1000:7.2f} s")
    print(f"Total Valid Speech:   {metrics['total_valid_speech'] / 1000:7.2f} s")
    print(f"Correctly Identified: {metrics['correct'] / 1000:7.2f} s")
    print(f"Speaker Confusion:    {metrics['confusion'] / 1000:7.2f} s")
    print(f"Missed Speech:        {metrics['missed'] / 1000:7.2f} s")
    print(f"False Alarm:          {metrics['false_alarm'] / 1000:7.2f} s")
    print("-------------------------")
    print(f"DIARIZATION ERROR RATE: {metrics['der']:.4f}")
    print(f"SPEECH DETECTION RATE:  {metrics['speech_detection_rate']:.4f}")
    
    # 5. Save to JSON
    import pathlib
    project_root = pathlib.Path(__file__).resolve().parent.parent
    eval_dir = project_root / "resources" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    prefix = pathlib.Path(args.validation).stem[:2]
    out_path = eval_dir / f"{prefix}-eval.json"
    
    output_data = {
        "metadata": {
            "validation_file": args.validation,
            "prediction_file": args.prediction,
            "video_duration_ms": duration_ms
        },
        "speaker_mapping": mapping,
        "metrics": metrics
    }
    
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)
    print(f"\nSaved evaluation metrics to {out_path}")

if __name__ == "__main__":
    main()