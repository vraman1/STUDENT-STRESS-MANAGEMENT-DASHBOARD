"""
run_dashboard.py
Launcher for Stress Visualization Dashboard
"""

import os
import socket
import webbrowser
import subprocess
import sys

# --- AUTO PORT FINDER ---
def get_available_port(start_port=8050, max_attempts=20):
    """Find the first free port for the dashboard."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("localhost", port)) != 0:
                return port
    raise RuntimeError("No free port found!")

def main():
    # Resolve dashboard path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(base_dir, "app", "stress_dashboard.py")

    if not os.path.exists(app_path):
        print("❌ Error: app/stress_dashboard.py not found!")
        sys.exit(1)

    port = get_available_port()
    print(f"🚀 Launching Stress Dashboard on http://127.0.0.1:{port}")

    # Open browser automatically after slight delay
    webbrowser.open_new_tab(f"http://127.0.0.1:{port}")

    # Run dashboard
    subprocess.run(["python", app_path, str(port)])

if __name__ == "__main__":
    main()
