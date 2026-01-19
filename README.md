# Multimodal Emotion Recognition System

A comprehensive deep learning system for recognizing emotions from multimodal data (text, audio, and video). This project implements state-of-the-art fusion architectures combining pre-trained foundation models for improved emotion classification accuracy.

## Project Overview

The Emotions-Recognition system processes three modalities simultaneously:

- **Text**: Transcript analysis using RoBERTa pre-trained model
- **Audio**: Speech features extraction using Wav2Vec2
- **Video**: Facial expressions and gestures using ResNet3D

Two fusion architectures are implemented:

1. **Flat Fusion**: Concatenates all modality features for direct classification
2. **Hierarchical Fusion**: Uses gated attention mechanisms for intelligent feature weighting

## Project Structure

```
Emotions-Recognition/
├── training/                    # Model training and data processing
│   ├── main.py                # Primary training pipeline (recommended)
│   ├── multimodal_base.py      # Shared base classes and utilities
│   ├── train_flat.py           # Flat fusion model
│   ├── train_hierarchical.py   # Hierarchical fusion model
│   ├── worker.py               # Distributed task worker
├── models/                      # Trained model checkpoints (storage location)
├── api/                         # REST API services
│   ├── server.py               # Distributed queue-based inference API
│   ├── server_monolith.py      # Monolithic inference server
│   └── app.py                  # Training trigger API
├── client/                      # Client interfaces
│   └── demo_client.py          # Interactive CLI for testing predictions
├── requirements.txt            # Python dependencies
├── docker-compose.yml          # Docker multi-container orchestration
├── Dockerfile                  # Container configuration
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.0+ (for GPU support, recommended)
- Docker and Docker Compose (for containerized deployment)

### Local Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd Emotions-Recognition
```

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Docker Setup

Build and run all services with Docker Compose:

```bash
docker-compose up --build
```

This will start:

- FastAPI server on port 8000
- Redis queue on port 6379
- Distributed workers for inference

## Training

### Quick Start

The recommended entry point is `training/main.py` which uses pre-trained foundation models:

```bash
cd training
python main.py
```

### Training Configuration

Edit the CONFIG dictionary in `main.py` to customize:

- Model selections (text, audio, video backbones)
- Batch size and learning rate
- Number of epochs
- Input dimensions

Example configuration:

```python
CONFIG = {
    "text_model": "distilroberta-base",
    "audio_model": "facebook/wav2vec2-base-960h",
    "video_model": "r3d_18",
    "batch_size": 4,
    "epochs": 10,
    "lr": 1e-4
}
```

### Training Pipeline

1. Data loading and preprocessing
2. Vocabulary building for text
3. Audio feature extraction (MFCC)
4. Video frame sampling and resizing
5. Model training with validation
6. Best model checkpoint saving

Trained models are saved to `./data/` directory:

- `flat_model.pth` - Flat fusion model
- `hier_model.pth` - Hierarchical fusion model

## API Servers

### Training Trigger API (app.py)

Trigger training jobs through HTTP:

```bash
cd api
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /` - Server status
- `POST /train` - Trigger background training job

Example:

```bash
curl -X POST http://localhost:8000/train
```

### Inference API (server.py)

Distributed queue-based inference using Redis:

```bash
cd api
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `POST /predict` - Queue inference task

Request format:

```json
{
  "text": "I am very happy",
  "audio_url": "path/to/audio.wav",
  "video_url": "path/to/video.mp4"
}
```

### Monolithic API (server_monolith.py)

All-in-one server without external dependencies:

```bash
cd api
python -m uvicorn server_monolith:app --host 0.0.0.0 --port 8000
```

## Client Usage

Interactive CLI for testing predictions:

```bash
cd client
python demo_client.py
```

The client will prompt for:

1. Transcript text input
2. Video/audio file paths
3. Model selection (flat or hierarchical)
4. Submit request to running API server

## Data Format

### Input Data Requirements

The system expects data in CSV format with the following columns:

```csv
transcript_text,audio_path,video_path,label,label_idx
"I am happy","path/to/audio.wav","path/to/video.mp4","happy",0
"I am sad","path/to/audio.wav","path/to/video.mp4","sad",1
```

Column descriptions:

- `transcript_text`: Text from speech
- `audio_path`: Path to audio file (WAV format)
- `video_path`: Path to video file (MP4 format)
- `label`: Emotion label (text)
- `label_idx`: Emotion index (integer)

### Supported Emotions

Currently configured for:

- Happy
- Sad
- Angry
- Neutral
- (Expandable to other emotion categories)

## Model Architectures

### Flat Fusion Model

Simple concatenation of all modality features:

1. Extract features from each backbone
2. Project to common dimension (512-D)
3. Concatenate all projected features
4. Pass through MLP classifier

### Hierarchical Fusion Model

Intelligent fusion with gated attention:

1. Extract features from each backbone
2. Project to common dimension
3. Use gated attention fusion:
   - Text as primary modality
   - Audio fused into text with learned gate
   - Video fused into text+audio with learned gate
4. Pass through MLP classifier

The gated mechanism learns to weight contributions: `output = primary + (gate * auxiliary)`

## Performance Metrics

The system tracks:

- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1 across all emotion classes
- **Best Model**: Automatic checkpoint of best validation performance

## Dependencies

Key packages (see requirements.txt for full list):

- torch - Deep learning framework
- librosa - Audio processing
- opencv-python-headless - Video processing
- fastapi - REST API framework
- redis - Task queue
- transformers - Pre-trained models
- scikit-learn - Machine learning utilities

## Troubleshooting

### Out of Memory (OOM)

- Reduce `batch_size` in CONFIG
- Use smaller models (e.g., 'distilroberta-base' instead of 'roberta-base')
- Reduce `video_frames` or `audio_duration`

### GPU Not Detected

- Install CUDA toolkit matching your PyTorch version
- Verify GPU with: `python -c "import torch; print(torch.cuda.is_available())"`

### Missing Data Files

- Ensure CSV data paths exist and are accessible
- Audio files should be WAV format, video should be MP4
- Missing files are handled gracefully with zero-filled tensors

### Docker Issues

- Ensure Docker daemon is running
- Check Redis connectivity: `docker-compose logs redis`
- Verify port 8000 is not already in use

## Future Enhancements

- [ ] Support for additional languages
- [ ] Real-time streaming inference
- [ ] Model quantization for edge deployment
- [ ] Multi-GPU distributed training
- [ ] Additional emotion categories
- [ ] Fine-tuning on domain-specific data
- [ ] Explainability analysis (attention visualization)

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome. Please submit pull requests or open issues for bug reports and feature requests.

## Contact

For questions or support, please open an issue in the repository.
