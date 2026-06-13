# run.py
"""
Main entry point for Farmar Crop Care Flask Application
Run: python run.py
"""

from app import create_app

app = create_app()

if __name__ == '__main__':
    print("=" * 60)
    print("🌿 Farmar Crop Care - Starting Server")
    print("=" * 60)
    print("Open browser: http://127.0.0.1:5000")
    print("Press Ctrl+C to stop")
    print("=" * 60)

    app.run(debug=True, host='0.0.0.0', port=5000)
