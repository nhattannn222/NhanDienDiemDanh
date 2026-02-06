# Simple Face Attendance App

A lightweight replacement for the old complex system.

## Setup
1. Open terminal in this folder.
2. Run: `pip install -r requirements.txt`

## Running
Double click **`start_app.cmd`** or run:
```bash
streamlit run app.py
```

## Features
- **Tab 1: Điểm Danh (Recognize)** - Use webcam or upload image to check attendance.
- **Tab 2: Thêm Mới (Register)** - Register a new person.
- **Tab 3: Dữ Liệu (Data)** - See registered list.

## Data storage
- Images are stored in `data/images/`.
- Database is a simple file: `data/embeddings.json`.
