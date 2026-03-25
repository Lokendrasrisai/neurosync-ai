def recommend_action(state: str, confidence: float) -> str:
    if state == 'Stressed':
        return 'High stress detected — recommend calming music, breathing exercise, and reduced cognitive load.'
    if state == 'Focused':
        return 'Focused state detected — maintain deep-work mode and minimize interruptions.'
    if state == 'Relaxed':
        return 'Recovery-friendly relaxed state detected — suitable for reflection or low-load tasks.'
    return 'State uncertain — collect more EEG windows before intervention.'
