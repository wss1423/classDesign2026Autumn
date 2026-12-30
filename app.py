"""Local development entry point: python app.py, then open http://127.0.0.1:5000."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from title_sim.web import create_app

application = create_app()
app = application

if __name__ == "__main__":
    application.run(
        host=os.environ.get("TITLE_SIM_HOST", "127.0.0.1"),
        port=int(os.environ.get("TITLE_SIM_PORT", "5000")),
        debug=False,
        threaded=True,
        use_reloader=False,
    )
