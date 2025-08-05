"""Metadata management for participant data."""

import json
from config.paths import path_manager

def save_metadata(participant_id: str, **params):
    """Save participant metadata to JSON file."""
    metadata_path = path_manager.participant_data_dir / participant_id / 'metadata.json'
    metadata_path.parent.mkdir(exist_ok=True)
    
    with open(metadata_path, 'w') as f:
        json.dump(params, f, indent=2)

def load_metadata(participant_id: str) -> dict:
    """Load participant metadata from JSON file if it exists."""
    metadata_path = path_manager.participant_data_dir / participant_id / 'metadata.json'
    
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            return json.load(f)
    
    return {}

def get_params(participant_id: str, defaults: dict = None) -> dict:
    """Get parameters for participant, using defaults if no saved metadata."""
    existing = load_metadata(participant_id)
    
    if existing:
        return existing
    elif defaults:
        save_metadata(participant_id, **defaults)
        return defaults
    
    return {}