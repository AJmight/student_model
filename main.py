import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))

from ingester.ingester import EWDashboard


if __name__ == "__main__":
    app = EWDashboard()
    app.mainloop()
