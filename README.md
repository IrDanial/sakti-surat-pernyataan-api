# Currency Extraction API

A FastAPI backend that fetches document images from Supabase URLs, runs layout detection using YOLOv10, and extracts nominal currency amounts using RapidOCR.

## Setup Instructions

1. Clone the repository:
   `git clone https://github.com/yourusername/your-repo-name.git`
2. Create and activate a virtual environment.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Run the server:
   `uvicorn main:app --reload`

## API Usage
Send a POST request to `/extract-currency/` with a JSON body containing the `image_url` of a Supabase file.