# AquaGuard Backend

Backend for the **AquaGuard** project, handling sensor data collection, cloud storage, and API endpoints for the mobile app.

---

## Prerequisites

- Python   
- pip  
- Git  
- Supabase project access  
- ngrok (optional, for exposing local backend)

---

## Setup & Installation

1. **Clone the repository:**

```bash
git clone https://github.com/shimer99/AquaGuard-Backend.git
cd AquaGuard-Backend

Create and activate a virtual environment:
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate

Install dependencies:
pip install -r requirements.txt
Configuration
Create a .env file in the project root. Example:
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
SENSOR_API_KEY=your_sensor_key
NGROK_AUTH_TOKEN=your_ngrok_auth_token

⚠️ Use your own credentials; 

Ignored files/folders (not tracked by Git):
venv/ → recreate virtual environment
Logs/temporary files → auto-generated
.env → must be created manually
Running the Backend
Activate the virtual environment (if not already active).
Run FastAPI:
uvicorn main:app --reload
Optional: Expose backend with ngrok:
ngrok http 8000
Ngrok provides a public URL for testing the backend with the mobile app.
Notes
When cloning on a new machine, you must recreate the virtual environment and .env file.
Mobile app uses SQLite locally; backend APIs handle syncing sensor data.

---
