"""
Path configuration.
"""

from pathlib import Path

class PathManager:
    """Manages file paths for the research project."""
    
    def __init__(self, base_dir: Path = None):  # type: ignore
        """Initialize path manager.
        
        Args:
            base_dir: Base directory for the project. If None, uses current directory.
        """
        if base_dir is None:
            base_dir = Path(__file__).parent.parent
        
        self.base_dir = base_dir
        self._setup_paths()
    
    def _setup_paths(self):
        """Setup all project paths."""

        # Data paths
        self.data_dir = self.base_dir / 'data'
        self.participant_data_dir = self.base_dir / 'data/AFASCMR'
        # self.raw_data_dir = self.data_dir / 'raw'
        # self.processed_data_dir = self.data_dir / 'processed'
        # self.final_data_dir = self.data_dir / 'final'
    


# Global path manager instance
path_manager = PathManager() 