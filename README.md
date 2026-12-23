# NeuroAssist-AI

Brain MRI classification, explainability (Grad-CAM), uncertainty flagging, and AI-assisted clinical summary generation platform.

## Project Structure

- `frontend/` - React + Vite web interface (Member 5)
- `backend/` - FastAPI backend API & database layer (Member 4)
- `dataset/` - Raw, processed, and split brain MRI datasets (Member 1)
- `data_pipeline/` - Extraction, cleaning, preprocessing, and validation pipeline (Member 1)
- `ml_model/` - CNN & ResNet training, inference, flagging, and Grad-CAM (Member 2)
- `generative_ai/` - Clinical summary generation, factual checks, and LLM judge (Member 3)
- `evaluation/` - Model, flagging, and summary evaluation suite (Members 3 & 4)
- `configs/` - Shared JSON configuration files
- `reports/` - Dataset, model, summary, and limitation reports
- `outputs/` - Generated predictions, heatmaps, and summaries
- `documentation/` - Project overview, architecture, API, and setup guides

## Getting Started

See [documentation/setup_guide.md](documentation/setup_guide.md) for setup instructions.