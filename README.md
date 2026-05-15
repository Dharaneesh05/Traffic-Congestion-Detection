# Smart Traffic Congestion Detection System

An AI-powered traffic management system that uses computer vision and machine learning to detect vehicle congestion, analyze traffic patterns, and optimize traffic flow in real-time.

## Features

- **Real-time Vehicle Detection**: Uses YOLOv4 object detection to identify and track vehicles in video streams
- **Congestion Analysis**: Analyzes traffic density and identifies congestion patterns
- **Traffic Flow Optimization**: Provides intelligent traffic signal timing based on detected congestion
- **Live Dashboard**: Interactive web interface for monitoring traffic conditions
- **Recording & Playback**: Supports video recording and analysis of traffic patterns
- **Multi-stream Processing**: Handles multiple camera feeds simultaneously

## Tech Stack

### Backend
- **Python 3.x** - Core backend language
- **Flask** - Web framework for API
- **OpenCV** - Computer vision library
- **YOLOv4** - Object detection model
- **NumPy** - Numerical computing

### Frontend
- **React** - UI framework
- **Node.js** - Runtime environment
- **CSS/JavaScript** - Styling and interactivity

## Project Structure

```
├── backend/
│   ├── app.py                    # Flask application entry point
│   ├── algo.py                   # Traffic analysis algorithms
│   ├── smart_traffic.py          # Main traffic detection logic
│   ├── smart_traffic_full.py     # Extended traffic analysis
│   ├── yolov4.py                 # YOLOv4 detection implementation
│   ├── yolov4_Recording.py       # Video recording module
│   ├── yolov4-tiny.cfg           # YOLOv4-tiny model config
│   ├── yolov4-tiny.weights       # Pre-trained model weights
│   ├── classes.txt               # Object detection classes
│   └── requirements.txt          # Python dependencies
│
└── frontend/
    ├── src/                      # React components
    ├── public/                   # Static assets
    ├── package.json              # Node.js dependencies
    └── package-lock.json
```

## Installation

### Prerequisites
- Python 3.7 or higher
- Node.js 14.x or higher
- npm or yarn
- OpenCV compatible system

### Backend Setup

1. Navigate to the backend directory:
```bash
cd backend
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Run the Flask application:
```bash
python app.py
```

The API server will start on `http://localhost:5000`

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm start
```

The application will open at `http://localhost:3000`

## How It Works

1. **Video Input**: System accepts video streams from traffic cameras
2. **Object Detection**: YOLOv4 detects all vehicles in each frame
3. **Analysis**: Algorithms calculate congestion levels and traffic density
4. **Optimization**: Generates recommendations for traffic signal timing
5. **Visualization**: Results are displayed on the web dashboard
6. **Recording**: System can record and replay traffic analysis

## Supported Classes

The YOLOv4 model detects various vehicle types including:
- Cars
- Buses
- Trucks
- Motorcycles
- Other vehicles

See `backend/classes.txt` for the complete list of detectable objects.

## Usage

### Basic Video Processing
```python
from yolov4 import YOLO
detection = YOLO()
detection.process_video('traffic_video.mp4')
```

### Traffic Analysis
```python
from algo import TrafficAnalyzer
analyzer = TrafficAnalyzer()
congestion_level = analyzer.analyze_frame(frame)
```

## Key Modules

- **algo.py**: Core algorithms for congestion calculation
- **yolov4.py**: Vehicle detection and tracking
- **smart_traffic.py**: Main traffic management logic
- **app.py**: REST API endpoints

## Development

### Running Tests
```bash
# Backend tests
cd backend
python -m pytest

# Frontend tests
cd frontend
npm test
```

### Building for Production

**Backend**:
```bash
pip freeze > requirements.txt
```

**Frontend**:
```bash
npm run build
```

## Configuration

Edit configuration files as needed:
- YOLOv4 model parameters in `yolov4.py`
- Algorithm thresholds in `algo.py`
- Flask settings in `app.py`
